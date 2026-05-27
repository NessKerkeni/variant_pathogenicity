from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd

from .variant import Consequence, Variant, classify_variant_type

# Map of ClinVar/VEP-style SO terms to our internal Consequence enum.
SO_TO_CONSEQUENCE: dict[str, Consequence] = {
    "missense_variant": Consequence.MISSENSE,
    "synonymous_variant": Consequence.SYNONYMOUS,
    "stop_gained": Consequence.STOP_GAINED,
    "stop_lost": Consequence.STOP_LOST,
    "start_lost": Consequence.START_LOST,
    "initiator_codon_variant": Consequence.START_LOST,
    "frameshift_variant": Consequence.FRAMESHIFT,
    "inframe_insertion": Consequence.INFRAME_INSERTION,
    "inframe_deletion": Consequence.INFRAME_DELETION,
    "splice_donor_variant": Consequence.SPLICE_DONOR,
    "splice_acceptor_variant": Consequence.SPLICE_ACCEPTOR,
    "splice_region_variant": Consequence.SPLICE_REGION,
    "intron_variant": Consequence.INTRON,
    "5_prime_UTR_variant": Consequence.UTR_5,
    "3_prime_UTR_variant": Consequence.UTR_3,
}


def _so_to_consequence(mc_field: str) -> Consequence:
    """ClinVar's MC field looks like 'SO:0001583|missense_variant,SO:0001587|stop_gained'.
    Pick the most-deleterious term we recognise."""
    severity = [
        Consequence.STOP_GAINED, Consequence.FRAMESHIFT, Consequence.START_LOST,
        Consequence.STOP_LOST, Consequence.SPLICE_DONOR, Consequence.SPLICE_ACCEPTOR,
        Consequence.MISSENSE, Consequence.INFRAME_DELETION, Consequence.INFRAME_INSERTION,
        Consequence.SPLICE_REGION, Consequence.SYNONYMOUS, Consequence.UTR_5,
        Consequence.UTR_3, Consequence.INTRON,
    ]
    found = set()
    for token in mc_field.split(","):
        term = token.split("|")[-1].strip()
        if term in SO_TO_CONSEQUENCE:
            found.add(SO_TO_CONSEQUENCE[term])
    for c in severity:
        if c in found:
            return c
    return Consequence.OTHER


_HGVS_P_RE = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*|=|Ter|fs)?")
_AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*", "Sec": "U", "Pyl": "O",
}


def parse_hgvs_p(hgvs_p: Optional[str]) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """Return (protein_pos, ref_aa_1letter, alt_aa_1letter) from an HGVS.p string.
    For '*' / fs / =, alt_aa is None."""
    if not hgvs_p:
        return None, None, None
    m = _HGVS_P_RE.search(hgvs_p)
    if not m:
        return None, None, None
    ref3, pos_s, alt3 = m.group(1), m.group(2), m.group(3)
    pos = int(pos_s)
    ref_aa = _AA3_TO_1.get(ref3)
    if alt3 in (None, "=", "fs", "*", "Ter"):
        alt_aa = None
    else:
        alt_aa = _AA3_TO_1.get(alt3)
    return pos, ref_aa, alt_aa


def _label_from_clnsig(clnsig: str) -> Optional[int]:
    """Binary label: 1 = P/LP, 0 = B/LB, None = drop (VUS / conflicting)."""
    if not clnsig:
        return None
    tokens = {t.strip() for t in re.split(r"[,/|]", clnsig)}
    if tokens & {"Pathogenic", "Likely_pathogenic", "Pathogenic/Likely_pathogenic"}:
        if tokens & {"Benign", "Likely_benign", "Benign/Likely_benign"}:
            return None  # contradictory
        return 1
    if tokens & {"Benign", "Likely_benign", "Benign/Likely_benign"}:
        return 0
    return None


_STAR_TO_INT = {
    "no_assertion_provided": 0,
    "no_assertion_criteria_provided": 0,
    "no_classification_provided": 0,
    "criteria_provided,_single_submitter": 1,
    "criteria_provided,_conflicting_classifications": 1,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "reviewed_by_expert_panel": 3,
    "practice_guideline": 4,
}


def _stars_from_clnrevstat(clnrevstat: str) -> int:
    if not clnrevstat:
        return 0
    return _STAR_TO_INT.get(clnrevstat, 0)


def iter_clinvar_records(vcf_path: Path) -> Iterator[dict]:
    """Stream ClinVar records using cyvcf2 with INFO fields decoded."""
    from cyvcf2 import VCF

    vcf = VCF(str(vcf_path))
    for rec in vcf:
        info = dict(rec.INFO)
        yield {
            "chrom": rec.CHROM,
            "pos": rec.POS,
            "ref": rec.REF,
            "alt": rec.ALT[0] if rec.ALT else "",
            "rsid": rec.ID,
            "clnsig": info.get("CLNSIG", ""),
            "clnrevstat": info.get("CLNREVSTAT", ""),
            "geneinfo": info.get("GENEINFO", ""),
            "mc": info.get("MC", ""),
            "clnhgvs": info.get("CLNHGVS", ""),
            "clnvc": info.get("CLNVC", ""),
        }


def parse_clinvar_to_dataframe(
    vcf_path: Path,
    min_review_stars: int = 1,
    keep_chroms: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Parse ClinVar VCF -> DataFrame of labeled variants.

    Filters: review-star threshold, drop multi-allelic alts, drop unlabeled
    (VUS / contradictory), drop variants whose consequence is OTHER.
    """
    keep = set(keep_chroms) if keep_chroms else None
    rows: list[dict] = []
    for rec in iter_clinvar_records(vcf_path):
        if keep is not None and rec["chrom"] not in keep:
            continue
        if not rec["alt"]:
            continue
        label = _label_from_clnsig(rec["clnsig"])
        if label is None:
            continue
        stars = _stars_from_clnrevstat(rec["clnrevstat"])
        if stars < min_review_stars:
            continue
        consequence = _so_to_consequence(rec["mc"])
        gene = rec["geneinfo"].split(":")[0] if rec["geneinfo"] else None
        rows.append({
            "chrom": rec["chrom"],
            "pos": rec["pos"],
            "ref": rec["ref"],
            "alt": rec["alt"],
            "gene": gene,
            "consequence": consequence.value,
            "variant_type": classify_variant_type(rec["ref"], rec["alt"]).value,
            "label": label,
            "review_stars": stars,
            "clnsig": rec["clnsig"],
            "hgvs_g": rec["clnhgvs"],
        })
    df = pd.DataFrame(rows)
    return df


def variants_from_dataframe(df: pd.DataFrame) -> list[Variant]:
    out: list[Variant] = []
    for r in df.itertuples(index=False):
        out.append(Variant(
            chrom=r.chrom, pos=int(r.pos), ref=r.ref, alt=r.alt,
            gene=getattr(r, "gene", None),
            transcript_id=getattr(r, "transcript_id", None),
            uniprot_id=getattr(r, "uniprot_id", None),
            consequence=Consequence(getattr(r, "consequence", "other")),
            protein_pos=getattr(r, "protein_pos", None),
            ref_aa=getattr(r, "ref_aa", None),
            alt_aa=getattr(r, "alt_aa", None),
            hgvs_c=getattr(r, "hgvs_c", None),
            hgvs_p=getattr(r, "hgvs_p", None),
        ))
    return out
