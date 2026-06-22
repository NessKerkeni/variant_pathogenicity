from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

STANDARD_COLUMNS = [
    "sample_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "gene",
    "consequence",
    "impact",
    "af",
    "zygosity",
    "qual",
    "filter",
]

IMPACT_ORDER = ["HIGH", "MODERATE", "LOW", "MODIFIER"]
ZYGOSITY_VALUES = ["HET", "HOM_ALT", "HOM_REF"]

_CONSEQUENCE_TO_IMPACT = {
    "stop_gained": "HIGH",
    "stop_lost": "HIGH",
    "start_lost": "HIGH",
    "frameshift_variant": "HIGH",
    "splice_acceptor_variant": "HIGH",
    "splice_donor_variant": "HIGH",
    "missense_variant": "MODERATE",
    "inframe_insertion": "MODERATE",
    "inframe_deletion": "MODERATE",
    "protein_altering_variant": "MODERATE",
    "synonymous_variant": "LOW",
    "splice_region_variant": "LOW",
    "5_prime_UTR_variant": "MODIFIER",
    "3_prime_UTR_variant": "MODIFIER",
    "intron_variant": "MODIFIER",
    "intergenic_variant": "MODIFIER",
    "upstream_gene_variant": "MODIFIER",
    "downstream_gene_variant": "MODIFIER",
}


def _infer_impact(consequence: str) -> str:
    if pd.isna(consequence):
        return "MODIFIER"
    return _CONSEQUENCE_TO_IMPACT.get(str(consequence).strip(), "MODIFIER")


def _normalize_zygosity(value) -> str:
    if pd.isna(value):
        return "HET"
    s = str(value).strip().upper()
    if s in {"HET", "0/1", "1/0", "0|1", "1|0", "HETEROZYGOUS"}:
        return "HET"
    if s in {"HOM", "HOM_ALT", "1/1", "1|1", "HOMOZYGOUS"}:
        return "HOM_ALT"
    if s in {"HOM_REF", "0/0", "0|0", "REF"}:
        return "HOM_REF"
    return "HET"


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce an arbitrary variant table to the standard schema."""
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]

    aliases = {
        "sample": "sample_id",
        "patient": "sample_id",
        "patient_id": "sample_id",
        "chromosome": "chrom",
        "#chrom": "chrom",
        "chr": "chrom",
        "position": "pos",
        "start": "pos",
        "reference": "ref",
        "alternate": "alt",
        "allele_frequency": "af",
        "gnomad_af": "af",
        "gnomad_genome_af": "af",
        "annotation": "consequence",
        "effect": "consequence",
        "gene_symbol": "gene",
        "symbol": "gene",
        "gt": "zygosity",
        "genotype": "zygosity",
        "quality": "qual",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})

    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    if df["impact"].isna().all() and df["consequence"].notna().any():
        df["impact"] = df["consequence"].map(_infer_impact)
    df["impact"] = df["impact"].fillna("MODIFIER").astype(str).str.upper()
    df.loc[~df["impact"].isin(IMPACT_ORDER), "impact"] = "MODIFIER"

    df["zygosity"] = df["zygosity"].map(_normalize_zygosity)
    df["chrom"] = df["chrom"].astype(str).str.replace("^chr", "", regex=True)
    df["pos"] = pd.to_numeric(df["pos"], errors="coerce").astype("Int64")
    df["af"] = pd.to_numeric(df["af"], errors="coerce").clip(0, 1)
    df["qual"] = pd.to_numeric(df["qual"], errors="coerce")
    df["sample_id"] = df["sample_id"].fillna("UNKNOWN").astype(str)
    df["gene"] = df["gene"].fillna("INTERGENIC").astype(str)
    df["consequence"] = df["consequence"].fillna("unknown").astype(str)

    extra = [c for c in df.columns if c not in STANDARD_COLUMNS]
    return df[STANDARD_COLUMNS + extra]


def load_variants(source: str | Path | IO) -> pd.DataFrame:
    """Read a variant table from CSV / TSV / Parquet / VCF and standardize it."""
    if hasattr(source, "name"):
        name = source.name
    else:
        name = str(source)
    suffix = Path(name).suffix.lower()

    if suffix == ".parquet":
        df = pd.read_parquet(source)
    elif suffix in {".tsv", ".txt"}:
        df = pd.read_csv(source, sep="\t", comment="#")
    elif suffix in {".vcf", ".gz"} or name.endswith(".vcf.gz"):
        df = _read_vcf(source)
    else:
        df = pd.read_csv(source, comment="#")

    return standardize(df)


def _read_vcf(source) -> pd.DataFrame:
    """Light VCF reader. Uses cyvcf2 if available, else a minimal parser."""
    try:
        from cyvcf2 import VCF  # type: ignore
    except Exception:
        return _read_vcf_plain(source)

    path = source if isinstance(source, (str, Path)) else getattr(source, "name", None)
    if path is None:
        return _read_vcf_plain(source)

    rows: list[dict] = []
    vcf = VCF(str(path))
    samples = vcf.samples or ["SAMPLE1"]
    for v in vcf:
        ann = v.INFO.get("ANN") or v.INFO.get("CSQ") or ""
        gene, csq = _parse_ann(ann)
        af = v.INFO.get("AF")
        if isinstance(af, (list, tuple)):
            af = af[0] if af else None
        for i, sample in enumerate(samples):
            gt = v.gt_types[i] if v.gt_types is not None else 1
            zygo = {0: "HOM_REF", 1: "HET", 3: "HOM_ALT"}.get(int(gt), "HET")
            rows.append(
                {
                    "sample_id": sample,
                    "chrom": v.CHROM,
                    "pos": v.POS,
                    "ref": v.REF,
                    "alt": ",".join(v.ALT) if v.ALT else "",
                    "gene": gene,
                    "consequence": csq,
                    "af": af,
                    "zygosity": zygo,
                    "qual": v.QUAL,
                    "filter": v.FILTER or "PASS",
                }
            )
    return pd.DataFrame(rows)


def _read_vcf_plain(source) -> pd.DataFrame:
    """Bare-bones VCF text parser — no genotype decoding beyond GT field."""
    if isinstance(source, (str, Path)):
        handle = open(source, "rt")
        close = True
    else:
        handle = source
        close = False

    samples: list[str] = []
    rows: list[dict] = []
    try:
        for line in handle:
            if isinstance(line, bytes):
                line = line.decode()
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                fields = line.rstrip("\n").split("\t")
                samples = fields[9:] if len(fields) > 9 else ["SAMPLE1"]
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            chrom, pos, _id, ref, alt, qual, filt, info = parts[:8]
            info_d = dict(
                kv.split("=", 1) if "=" in kv else (kv, "") for kv in info.split(";") if kv
            )
            ann = info_d.get("ANN", info_d.get("CSQ", ""))
            gene, csq = _parse_ann(ann)
            af = info_d.get("AF")
            try:
                af = float(af.split(",")[0]) if af else None
            except ValueError:
                af = None

            sample_gts = parts[9:] if len(parts) > 9 else ["0/1"]
            for sample, gt_field in zip(samples or ["SAMPLE1"], sample_gts):
                gt = gt_field.split(":", 1)[0]
                zygo = _normalize_zygosity(gt)
                rows.append(
                    {
                        "sample_id": sample,
                        "chrom": chrom,
                        "pos": int(pos) if pos.isdigit() else None,
                        "ref": ref,
                        "alt": alt,
                        "gene": gene,
                        "consequence": csq,
                        "af": af,
                        "zygosity": zygo,
                        "qual": float(qual) if qual not in {".", ""} else None,
                        "filter": filt,
                    }
                )
    finally:
        if close:
            handle.close()
    return pd.DataFrame(rows)


def _parse_ann(ann: str) -> tuple[str, str]:
    if not ann:
        return ("INTERGENIC", "unknown")
    first = ann.split(",", 1)[0]
    parts = first.split("|")
    if len(parts) >= 4:
        return (parts[3] or "INTERGENIC", parts[1] or "unknown")
    return ("INTERGENIC", "unknown")


def load_demo_data(n_variants: int = 1500, n_patients: int = 12, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic cohort for demoing the dashboard."""
    rng = np.random.default_rng(seed)

    genes = [
        "BRCA1", "BRCA2", "TP53", "EGFR", "KRAS", "PTEN", "APC", "MLH1",
        "MSH2", "PIK3CA", "BRAF", "NRAS", "ATM", "CHEK2", "PALB2",
        "RB1", "VHL", "MEN1", "NF1", "CDKN2A", "STK11", "SMAD4",
    ]
    consequences = list(_CONSEQUENCE_TO_IMPACT.keys())
    chroms = [str(i) for i in range(1, 23)] + ["X", "Y"]

    sample_ids = [f"P{idx:03d}" for idx in range(1, n_patients + 1)]

    df = pd.DataFrame(
        {
            "sample_id": rng.choice(sample_ids, size=n_variants),
            "chrom": rng.choice(chroms, size=n_variants),
            "pos": rng.integers(10_000, 250_000_000, size=n_variants),
            "ref": rng.choice(list("ACGT"), size=n_variants),
            "alt": rng.choice(list("ACGT"), size=n_variants),
            "gene": rng.choice(genes, size=n_variants),
            "consequence": rng.choice(consequences, size=n_variants),
            "af": np.clip(rng.beta(0.5, 5.0, size=n_variants), 1e-6, 1.0),
            "zygosity": rng.choice(ZYGOSITY_VALUES, size=n_variants, p=[0.7, 0.25, 0.05]),
            "qual": rng.normal(60, 20, size=n_variants).clip(0, 200),
            "filter": rng.choice(["PASS", "LowQual"], size=n_variants, p=[0.92, 0.08]),
        }
    )
    df["impact"] = df["consequence"].map(_infer_impact)
    df["pred_score"] = np.clip(
        rng.beta(2, 5, size=n_variants) + (df["impact"] == "HIGH").astype(float) * 0.3,
        0,
        1,
    )
    return standardize(df)
