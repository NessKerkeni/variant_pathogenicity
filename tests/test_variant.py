"""Unit tests for variant -> protein-window logic.

Tests use a synthetic 50-AA protein so they don't depend on any external data.
Run with: pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from variant_pathogenicity.data.clinvar import parse_hgvs_p
from variant_pathogenicity.data.variant import (
    Consequence,
    Variant,
    classify_variant_type,
    extract_protein_context,
)


PROTEIN = "MKTIIALSYIFCLVFADYKDDDDKAAARGSEFLNRSPQDHVGTLLISVIPLSSI"
UID = "P00000"


def _missense(ref_aa: str, alt_aa: str, pos: int) -> Variant:
    return Variant(
        chrom="1", pos=100, ref="A", alt="C",
        uniprot_id=UID, consequence=Consequence.MISSENSE,
        protein_pos=pos, ref_aa=ref_aa, alt_aa=alt_aa,
    )


def test_classify_variant_type():
    assert classify_variant_type("A", "C").value == "snv"
    assert classify_variant_type("A", "ACGT").value == "ins"
    assert classify_variant_type("ACGT", "A").value == "del"


def test_missense_window_changes_single_aa():
    v = _missense(ref_aa="L", alt_aa="P", pos=7)   # 1-based pos 7 -> PROTEIN[6] = "L"
    ctx = extract_protein_context(PROTEIN, v, window=5)
    assert ctx is not None
    assert ctx.ref_window[ctx.variant_pos_in_window] == "L"
    assert ctx.alt_window[ctx.variant_pos_in_window] == "P"
    assert ctx.ref_window != ctx.alt_window
    # Single-AA delta
    diffs = sum(a != b for a, b in zip(ctx.ref_window, ctx.alt_window))
    assert diffs == 1


def test_stop_gained_truncates_window():
    v = Variant(
        chrom="1", pos=100, ref="C", alt="A",
        uniprot_id=UID, consequence=Consequence.STOP_GAINED, protein_pos=10,
    )
    ctx = extract_protein_context(PROTEIN, v, window=5)
    assert ctx is not None and ctx.is_truncating
    assert len(ctx.alt_window) < len(ctx.ref_window)
    assert ctx.alt_window == ctx.ref_window[: ctx.variant_pos_in_window]


def test_inframe_deletion_removes_three_aas():
    # 9bp del -> 3 AAs removed at protein_pos.
    v = Variant(
        chrom="1", pos=100, ref="ACGTACGTACG", alt="AC",
        uniprot_id=UID, consequence=Consequence.INFRAME_DELETION, protein_pos=12,
    )
    ctx = extract_protein_context(PROTEIN, v, window=8)
    assert ctx is not None
    assert len(ctx.alt_window) == len(ctx.ref_window) - 3


def test_frameshift_marks_truncating():
    v = Variant(
        chrom="1", pos=100, ref="A", alt="AC",
        uniprot_id=UID, consequence=Consequence.FRAMESHIFT, protein_pos=20,
    )
    ctx = extract_protein_context(PROTEIN, v, window=6)
    assert ctx is not None and ctx.is_truncating


def test_splice_variant_has_no_protein_delta():
    v = Variant(
        chrom="1", pos=100, ref="G", alt="A",
        uniprot_id=UID, consequence=Consequence.SPLICE_DONOR, protein_pos=15,
    )
    ctx = extract_protein_context(PROTEIN, v, window=5)
    assert ctx is not None
    assert ctx.has_protein_context is False
    assert ctx.ref_window == ctx.alt_window


def test_hgvs_p_parsing():
    assert parse_hgvs_p("NP_000123.1:p.Arg117His") == (117, "R", "H")
    assert parse_hgvs_p("p.Trp42Ter") == (42, "W", None)
    pos, ref, alt = parse_hgvs_p("p.Leu858fs")
    assert pos == 858 and ref == "L" and alt is None
    assert parse_hgvs_p(None) == (None, None, None)
