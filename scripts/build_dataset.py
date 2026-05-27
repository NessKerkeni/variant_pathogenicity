"""Process ClinVar VCF -> training-ready parquet + ESM-2 embedding cache.

Steps:
  1. Parse ClinVar VCF, filter by review-star, assign binary labels.
  2. (Optional) annotate with dbNSFP via tabix or VEP via REST.
  3. Resolve UniProt protein sequences for each variant's transcript.
  4. Build ref + alt protein windows and compute ESM-2 embeddings (cached on disk).
  5. Assign gene-aware splits and write `variants.parquet` + `esm_index.parquet`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from variant_pathogenicity.data.annotations import (
    annotate_indels_with_vep_rest,
    annotate_with_gnomad_rest,
)
from variant_pathogenicity.data.clinvar import parse_clinvar_to_dataframe, parse_hgvs_p
from variant_pathogenicity.data.protein import ProteinSequenceStore
from variant_pathogenicity.data.variant import (
    CODING_CONSEQUENCES,
    Consequence,
    Variant,
    extract_protein_context,
)
from variant_pathogenicity.features.esm_embeddings import EmbeddingConfig, ESM2Embedder
from variant_pathogenicity.utils.splits import SplitConfig, make_splits
from variant_pathogenicity.data.dataset import sequence_hash


def _load_cfg(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def _enrich_protein_fields(df: pd.DataFrame) -> pd.DataFrame:
    """For rows with HGVS.p, fill protein_pos / ref_aa / alt_aa."""
    if "hgvs_p" not in df.columns:
        df["hgvs_p"] = None
    pos, ref_aa, alt_aa = [], [], []
    for hp in df["hgvs_p"]:
        p, r, a = parse_hgvs_p(hp)
        pos.append(p); ref_aa.append(r); alt_aa.append(a)
    df["protein_pos"] = pos
    df["ref_aa"] = ref_aa
    df["alt_aa"] = alt_aa
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--smoke", action="store_true",
                    help="Process only the first 200 ClinVar records (end-to-end pipeline test)")
    ap.add_argument("--use-vep-rest", action="store_true",
                    help="Call Ensembl VEP REST for variants missing protein info (slow)")
    args = ap.parse_args()

    cfg = _load_cfg(args.config)
    raw_dir = Path(cfg["data"]["raw_dir"])
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    clinvar_vcf = raw_dir / "clinvar.vcf.gz"
    if not clinvar_vcf.exists():
        print(f"Missing {clinvar_vcf}. Run scripts/download_data.py first.")
        return 1

    print("[1/5] Parsing ClinVar VCF...")
    df = parse_clinvar_to_dataframe(
        clinvar_vcf,
        min_review_stars=cfg["data"]["min_review_stars"],
    )
    if args.smoke:
        df = df.sample(min(len(df), 200), random_state=0).reset_index(drop=True)
    print(f"       {len(df)} labeled variants after filtering")

    print("[2/5] Resolving protein context fields...")
    df = _enrich_protein_fields(df)
    if args.use_vep_rest:
        df = annotate_indels_with_vep_rest(df)

    # Drop rows that we cannot place in a protein window AND have no useful annotations.
    coding_mask = df["consequence"].isin([c.value for c in CODING_CONSEQUENCES])
    df = df[coding_mask | df["consequence"].isin([
        Consequence.SPLICE_DONOR.value, Consequence.SPLICE_ACCEPTOR.value,
        Consequence.SPLICE_REGION.value,
    ])].reset_index(drop=True)
    print(f"       {len(df)} kept (coding + splice)")

    print("[3/5] Fetching UniProt sequences for variants with uniprot_id...")
    seq_store = ProteinSequenceStore(Path(cfg["protein"]["uniprot_cache"]))
    if "uniprot_id" in df.columns:
        seq_store.fetch_missing(df["uniprot_id"].dropna().unique().tolist())

    print("[4/5] Computing ESM-2 embeddings for ref / alt protein windows...")
    emb_cfg = EmbeddingConfig(
        model_name=cfg["sequence_encoder"]["model"],
        layer=cfg["sequence_encoder"]["layer"],
        pool=cfg["sequence_encoder"]["pool"],
    )
    embedder = ESM2Embedder(emb_cfg, cache_dir=Path(cfg["sequence_encoder"]["cache_dir"]))

    index_rows: list[dict] = []
    sequences_to_embed: list[str] = []
    for _, r in df.iterrows():
        v = Variant(
            chrom=r["chrom"], pos=int(r["pos"]), ref=r["ref"], alt=r["alt"],
            gene=r.get("gene"), uniprot_id=r.get("uniprot_id"),
            consequence=Consequence(r["consequence"]),
            protein_pos=int(r["protein_pos"]) if pd.notna(r.get("protein_pos")) else None,
            ref_aa=r.get("ref_aa"), alt_aa=r.get("alt_aa"),
            hgvs_p=r.get("hgvs_p"),
        )
        protein_seq = seq_store.get(v.uniprot_id) if v.uniprot_id else None
        ref_h = alt_h = None
        has_ctx = False
        if protein_seq is not None:
            ctx = extract_protein_context(protein_seq, v, window=cfg["protein"]["window"])
            if ctx is not None:
                has_ctx = ctx.has_protein_context
                ref_h = sequence_hash(emb_cfg.model_name, emb_cfg.layer, emb_cfg.pool, ctx.ref_window)
                alt_h = sequence_hash(emb_cfg.model_name, emb_cfg.layer, emb_cfg.pool, ctx.alt_window)
                sequences_to_embed.append(ctx.ref_window)
                if ctx.alt_window != ctx.ref_window:
                    sequences_to_embed.append(ctx.alt_window)
        index_rows.append({
            "variant_key": v.key,
            "ref_hash": ref_h,
            "alt_hash": alt_h,
            "has_protein_context": int(has_ctx),
        })

    if sequences_to_embed:
        unique_seqs = sorted(set(sequences_to_embed))
        print(f"       embedding {len(unique_seqs)} unique protein windows with {emb_cfg.model_name}")
        embedder.embed_many(unique_seqs)

    df["variant_key"] = [r["variant_key"] for r in index_rows]
    splits = make_splits(df, SplitConfig(
        val_frac=cfg["split"]["val_frac"],
        test_frac=cfg["split"]["test_frac"],
        seed=cfg["split"]["seed"],
        strategy=cfg["split"]["strategy"],
    ))
    df["split"] = splits.values

    # Add empty annotation columns for cols listed in config so the dataset loader works
    # even when dbNSFP isn't downloaded yet. Real numeric values populate when annotations.py
    # has run.
    for c in cfg["annotation_encoder"]["numeric_features"]:
        if c not in df.columns:
            df[c] = pd.NA
    # Pre-compute encoded columns at dataset-build time so the DataLoader is cheap.
    from variant_pathogenicity.features.tabular import TabularEncoder, TabularEncoderConfig
    tcfg = TabularEncoderConfig(
        numeric_features=cfg["annotation_encoder"]["numeric_features"],
        log_features=cfg["annotation_encoder"]["log_features"],
        categorical_features=cfg["annotation_encoder"]["categorical_features"],
    )
    encoder = TabularEncoder(tcfg)
    encoder.fit(df[df["split"] == "train"])
    values, missing, cat = encoder.transform(df)
    numeric_cols = [f"_num_{c}" for c in tcfg.numeric_features]
    missing_cols = [f"_msk_{c}" for c in tcfg.numeric_features]
    cat_cols = []
    for col, levels in tcfg.categorical_features.items():
        cat_cols.extend([f"_cat_{col}_{lv}" for lv in levels] + [f"_cat_{col}_UNK"])
    for j, c in enumerate(numeric_cols): df[c] = values[:, j]
    for j, c in enumerate(missing_cols): df[c] = missing[:, j]
    for j, c in enumerate(cat_cols): df[c] = cat[:, j]

    df.to_parquet(proc_dir / "variants.parquet", index=False)
    pd.DataFrame(index_rows).to_parquet(proc_dir / "esm_index.parquet", index=False)

    meta = {
        "numeric_cols": numeric_cols,
        "missing_cols": missing_cols,
        "categorical_cols": cat_cols,
        "embed_dim": embedder.embed_dim,
        "tabular_dim": len(numeric_cols) + len(missing_cols) + len(cat_cols),
    }
    with open(proc_dir / "feature_meta.yaml", "w") as fh:
        yaml.safe_dump(meta, fh)

    print(f"[5/5] Wrote {proc_dir / 'variants.parquet'} ({len(df)} rows)")
    print(f"       splits: {df['split'].value_counts().to_dict()}")
    print(f"       label balance (train): {df[df.split=='train']['label'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
