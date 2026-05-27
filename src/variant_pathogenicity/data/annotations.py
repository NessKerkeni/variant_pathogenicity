"""Tabular annotation enrichment.

Sources:
  - dbNSFP (precomputed missense annotations: CADD, REVEL, conservation, SpliceAI).
  - VEP (Ensembl Variant Effect Predictor) for indels via the JSON output of a
    local install (preferred) or the Ensembl REST endpoint as a fallback.
  - gnomAD allele frequencies (popmax + global) from the gnomAD VCF or REST.

The user runs `scripts/build_dataset.py` which calls into here; we do not
re-implement VEP. For dbNSFP we expect the user to download a position-indexed
chunk (per-chromosome) and we tabix-query it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests


DBNSFP_COLUMNS = [
    "phyloP100way_vertebrate",
    "phastCons100way_vertebrate",
    "GERP++_RS",
    "CADD_phred",
    "REVEL_score",
    "SpliceAI_pred_DS_AG",
    "SpliceAI_pred_DS_AL",
    "SpliceAI_pred_DS_DG",
    "SpliceAI_pred_DS_DL",
    "gnomAD_genomes_AF",
    "gnomAD_genomes_POPMAX_AF",
    "Uniprot_acc",
    "aapos",
    "aaref",
    "aaalt",
    "Ensembl_transcriptid",
]


def _safe_float(x) -> Optional[float]:
    if x in (None, "", ".", "NA"):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def annotate_with_dbnsfp(
    df: pd.DataFrame,
    dbnsfp_dir: Path,
    columns: Iterable[str] = DBNSFP_COLUMNS,
) -> pd.DataFrame:
    """Add dbNSFP columns by tabix lookup. dbnsfp_dir holds per-chrom bgzipped TSVs."""
    import pysam

    columns = list(columns)
    out: dict[str, list[Optional[float]]] = {c: [] for c in columns}
    # Cache one tabix handle per chromosome
    handles: dict[str, pysam.TabixFile] = {}

    def _open(chrom: str) -> Optional["pysam.TabixFile"]:
        if chrom in handles:
            return handles[chrom]
        path = dbnsfp_dir / f"dbNSFP_variant.chr{chrom.lstrip('chr')}.gz"
        if not path.exists():
            handles[chrom] = None
            return None
        handles[chrom] = pysam.TabixFile(str(path))
        return handles[chrom]

    header: Optional[list[str]] = None
    for row in df.itertuples(index=False):
        tabix = _open(row.chrom)
        match = None
        if tabix is not None:
            if header is None:
                with open(str(_first_header_line(dbnsfp_dir))) as fh:
                    header = fh.readline().lstrip("#").rstrip("\n").split("\t")
            try:
                for hit in tabix.fetch(row.chrom.lstrip("chr"), row.pos - 1, row.pos):
                    fields = hit.split("\t")
                    rec = dict(zip(header, fields))
                    if rec.get("ref") == row.ref and rec.get("alt") == row.alt:
                        match = rec
                        break
            except (ValueError, OSError):
                match = None
        for c in columns:
            out[c].append(_safe_float(match.get(c)) if match else None)

    annotated = df.copy()
    for c in columns:
        annotated[c] = out[c]
    return annotated


def _first_header_line(dbnsfp_dir: Path) -> Path:
    for p in sorted(dbnsfp_dir.glob("dbNSFP*.gz.header")):
        return p
    raise FileNotFoundError(f"No dbNSFP header file in {dbnsfp_dir}")


def annotate_with_gnomad_rest(df: pd.DataFrame, sleep: float = 0.05) -> pd.DataFrame:
    """Fallback: query gnomAD GraphQL for AF/AF_popmax. Slow; use only for small datasets."""
    url = "https://gnomad.broadinstitute.org/api"
    af, af_popmax = [], []
    for row in df.itertuples(index=False):
        if df.columns.contains("gnomAD_genomes_AF") and pd.notna(getattr(row, "gnomAD_genomes_AF", None)):
            af.append(getattr(row, "gnomAD_genomes_AF"))
            af_popmax.append(getattr(row, "gnomAD_genomes_POPMAX_AF", None))
            continue
        var_id = f"{row.chrom.lstrip('chr')}-{row.pos}-{row.ref}-{row.alt}"
        q = """
        query($id: String!) {
          variant(variantId: $id, dataset: gnomad_r4) {
            genome { af popmax { af } }
          }
        }"""
        try:
            r = requests.post(url, json={"query": q, "variables": {"id": var_id}}, timeout=10)
            data = r.json().get("data", {}).get("variant") or {}
            g = data.get("genome") or {}
            af.append(g.get("af"))
            af_popmax.append((g.get("popmax") or {}).get("af"))
        except Exception:
            af.append(None); af_popmax.append(None)
        time.sleep(sleep)
    out = df.copy()
    out["gnomAD_AF"] = af
    out["gnomAD_AF_popmax"] = af_popmax
    return out


def annotate_indels_with_vep_rest(df: pd.DataFrame, assembly: str = "GRCh38",
                                   sleep: float = 0.1) -> pd.DataFrame:
    """For variants missing protein_pos (typically indels), call Ensembl VEP REST."""
    url = f"https://rest.ensembl.org/vep/human/region"
    headers = {"Accept": "application/json"}

    needs = df["protein_pos"].isna() if "protein_pos" in df.columns else pd.Series([True] * len(df))
    out = df.copy()
    if "protein_pos" not in out.columns:
        out["protein_pos"] = None
        out["ref_aa"] = None
        out["alt_aa"] = None
        out["uniprot_id"] = None
        out["transcript_id"] = None
        out["hgvs_p"] = None

    for idx, row in out[needs].iterrows():
        region = f"{row.chrom.lstrip('chr')}:{row.pos}-{row.pos + len(row.ref) - 1}/{row.alt}"
        try:
            r = requests.get(f"{url}/{region}", headers=headers,
                             params={"uniprot": 1, "protein": 1}, timeout=15)
            data = r.json()
        except Exception:
            data = []
        time.sleep(sleep)
        if not data:
            continue
        # Pick canonical consequence in the first transcript_consequences block.
        tcs = (data[0].get("transcript_consequences") or [])
        chosen = next((t for t in tcs if t.get("canonical")), tcs[0] if tcs else None)
        if not chosen:
            continue
        out.at[idx, "transcript_id"] = chosen.get("transcript_id")
        out.at[idx, "uniprot_id"] = (chosen.get("uniprot_isoform") or [None])[0] \
            or (chosen.get("swissprot") or [None])[0]
        out.at[idx, "protein_pos"] = chosen.get("protein_start")
        out.at[idx, "hgvs_p"] = chosen.get("hgvsp")
    return out
