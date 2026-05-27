from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Consequence(str, Enum):
    MISSENSE = "missense"
    SYNONYMOUS = "synonymous"
    STOP_GAINED = "stop_gained"
    STOP_LOST = "stop_lost"
    START_LOST = "start_lost"
    FRAMESHIFT = "frameshift"
    INFRAME_INSERTION = "inframe_insertion"
    INFRAME_DELETION = "inframe_deletion"
    SPLICE_DONOR = "splice_donor"
    SPLICE_ACCEPTOR = "splice_acceptor"
    SPLICE_REGION = "splice_region"
    INTRON = "intron"
    UTR_5 = "5_prime_utr"
    UTR_3 = "3_prime_utr"
    OTHER = "other"


# Consequences for which a protein context window is meaningful
CODING_CONSEQUENCES = frozenset({
    Consequence.MISSENSE,
    Consequence.SYNONYMOUS,
    Consequence.STOP_GAINED,
    Consequence.STOP_LOST,
    Consequence.START_LOST,
    Consequence.FRAMESHIFT,
    Consequence.INFRAME_INSERTION,
    Consequence.INFRAME_DELETION,
})


class VariantType(str, Enum):
    SNV = "snv"
    INS = "ins"
    DEL = "del"
    MNV = "mnv"


def classify_variant_type(ref: str, alt: str) -> VariantType:
    if len(ref) == 1 and len(alt) == 1:
        return VariantType.SNV
    if len(ref) < len(alt):
        return VariantType.INS
    if len(ref) > len(alt):
        return VariantType.DEL
    return VariantType.MNV


@dataclass(frozen=True)
class Variant:
    """A single germline variant on GRCh38, normalized (left-aligned, parsimonious)."""

    chrom: str
    pos: int                         # 1-based VCF position
    ref: str
    alt: str
    gene: Optional[str] = None
    transcript_id: Optional[str] = None
    uniprot_id: Optional[str] = None
    consequence: Consequence = Consequence.OTHER
    protein_pos: Optional[int] = None        # 1-based AA position of first affected residue
    ref_aa: Optional[str] = None             # single-letter ref AA at protein_pos
    alt_aa: Optional[str] = None             # single-letter alt AA at protein_pos (None for indels)
    hgvs_c: Optional[str] = None
    hgvs_p: Optional[str] = None

    @property
    def variant_type(self) -> VariantType:
        return classify_variant_type(self.ref, self.alt)

    @property
    def key(self) -> str:
        return f"{self.chrom}:{self.pos}:{self.ref}>{self.alt}"


@dataclass
class ProteinContext:
    """Reference and alternate protein windows for a variant.

    For missense: alt differs from ref by a single AA at the window center.
    For in-frame indels: alt has length = len(ref) +/- indel_aa_length.
    For frameshift / stop-gain: alt is truncated at the first downstream stop.
    """

    uniprot_id: str
    window_start: int        # 1-based protein position of window[0]
    window_end: int          # 1-based inclusive
    variant_pos_in_window: int   # 0-based index in the ref window
    ref_window: str
    alt_window: str
    is_truncating: bool = False
    has_protein_context: bool = True
    meta: dict = field(default_factory=dict)


def extract_protein_context(
    protein_seq: str,
    variant: Variant,
    window: int = 64,
    truncate_at_stop: bool = True,
) -> Optional[ProteinContext]:
    """Build ref/alt protein windows for a single variant.

    Window is `window` residues each side of `variant.protein_pos` (1-based).
    Returns None when protein_pos is missing or out of range.
    """
    if variant.protein_pos is None or variant.uniprot_id is None:
        return None
    seq_len = len(protein_seq)
    pos0 = variant.protein_pos - 1
    if pos0 < 0 or pos0 >= seq_len:
        return None

    start = max(0, pos0 - window)
    end = min(seq_len, pos0 + window + 1)
    ref_window = protein_seq[start:end]
    pos_in_window = pos0 - start

    cons = variant.consequence
    if cons == Consequence.MISSENSE and variant.alt_aa:
        alt_window = ref_window[:pos_in_window] + variant.alt_aa + ref_window[pos_in_window + 1:]
        is_trunc = False
    elif cons == Consequence.SYNONYMOUS:
        alt_window = ref_window
        is_trunc = False
    elif cons in (Consequence.STOP_GAINED, Consequence.START_LOST):
        alt_window = ref_window[:pos_in_window] if truncate_at_stop else ref_window
        is_trunc = True
    elif cons == Consequence.STOP_LOST:
        # Read-through: alt extends past the stop. Without 3'UTR translation we
        # use the prefix; downstream branch will fall back to annotations.
        alt_window = ref_window
        is_trunc = False
    elif cons == Consequence.FRAMESHIFT:
        # Frameshift produces a novel C-terminal sequence. Without re-translating
        # the mRNA we approximate as truncation at the variant position.
        alt_window = ref_window[:pos_in_window] if truncate_at_stop else ref_window
        is_trunc = True
    elif cons == Consequence.INFRAME_DELETION:
        n_aa = max(1, (len(variant.ref) - len(variant.alt)) // 3)
        alt_window = ref_window[:pos_in_window] + ref_window[pos_in_window + n_aa:]
        is_trunc = False
    elif cons == Consequence.INFRAME_INSERTION:
        n_aa = max(1, (len(variant.alt) - len(variant.ref)) // 3)
        inserted = (variant.alt_aa or "X") * n_aa if variant.alt_aa else "X" * n_aa
        alt_window = ref_window[:pos_in_window + 1] + inserted + ref_window[pos_in_window + 1:]
        is_trunc = False
    else:
        # Splice / intronic / UTR — no useful protein-context delta.
        return ProteinContext(
            uniprot_id=variant.uniprot_id,
            window_start=start + 1,
            window_end=end,
            variant_pos_in_window=pos_in_window,
            ref_window=ref_window,
            alt_window=ref_window,
            is_truncating=False,
            has_protein_context=False,
        )

    return ProteinContext(
        uniprot_id=variant.uniprot_id,
        window_start=start + 1,
        window_end=end,
        variant_pos_in_window=pos_in_window,
        ref_window=ref_window,
        alt_window=alt_window,
        is_truncating=is_trunc,
        has_protein_context=True,
    )
