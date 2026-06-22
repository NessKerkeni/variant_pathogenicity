from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

from .data_loader import IMPACT_ORDER, ZYGOSITY_VALUES


@dataclass
class FilterState:
    samples: list[str] = field(default_factory=list)
    genes: list[str] = field(default_factory=list)
    impacts: list[str] = field(default_factory=list)
    consequences: list[str] = field(default_factory=list)
    zygosities: list[str] = field(default_factory=list)
    af_range: tuple[float, float] = (0.0, 1.0)
    pass_only: bool = True
    only_with_pred: bool = False
    pred_min: float = 0.0


def render_sidebar_filters(df: pd.DataFrame) -> FilterState:
    st.sidebar.header("Filters")

    sample_options = sorted(df["sample_id"].dropna().unique().tolist())
    samples = st.sidebar.multiselect(
        "Patient / sample",
        sample_options,
        default=sample_options if len(sample_options) <= 5 else [],
        help="Empty = whole cohort",
    )

    gene_options = sorted(df["gene"].dropna().unique().tolist())
    genes = st.sidebar.multiselect("Gene", gene_options, default=[])

    impact_options = [i for i in IMPACT_ORDER if i in df["impact"].unique()]
    impacts = st.sidebar.multiselect(
        "Impact",
        impact_options,
        default=[i for i in ("HIGH", "MODERATE") if i in impact_options],
    )

    csq_options = sorted(df["consequence"].dropna().unique().tolist())
    consequences = st.sidebar.multiselect("Consequence", csq_options, default=[])

    zygo_options = [z for z in ZYGOSITY_VALUES if z in df["zygosity"].unique()]
    zygosities = st.sidebar.multiselect(
        "Zygosity", zygo_options, default=zygo_options
    )

    af_min, af_max = st.sidebar.slider(
        "Allele frequency (gnomAD)",
        min_value=0.0,
        max_value=1.0,
        value=(0.0, 0.05),
        step=0.001,
        format="%.3f",
        help="Lower the upper bound to keep rare variants only.",
    )

    pass_only = st.sidebar.checkbox("PASS variants only", value=True)

    only_with_pred = False
    pred_min = 0.0
    if "pred_score" in df.columns and df["pred_score"].notna().any():
        st.sidebar.divider()
        st.sidebar.caption("Pathogenicity score (from DL model)")
        only_with_pred = st.sidebar.checkbox("Only scored variants", value=False)
        pred_min = st.sidebar.slider(
            "Min pred_score", 0.0, 1.0, 0.0, 0.01,
        )

    return FilterState(
        samples=samples,
        genes=genes,
        impacts=impacts,
        consequences=consequences,
        zygosities=zygosities,
        af_range=(af_min, af_max),
        pass_only=pass_only,
        only_with_pred=only_with_pred,
        pred_min=pred_min,
    )


def apply_filters(df: pd.DataFrame, f: FilterState) -> pd.DataFrame:
    out = df
    if f.samples:
        out = out[out["sample_id"].isin(f.samples)]
    if f.genes:
        out = out[out["gene"].isin(f.genes)]
    if f.impacts:
        out = out[out["impact"].isin(f.impacts)]
    if f.consequences:
        out = out[out["consequence"].isin(f.consequences)]
    if f.zygosities:
        out = out[out["zygosity"].isin(f.zygosities)]

    lo, hi = f.af_range
    af_missing = out["af"].isna()
    out = out[(af_missing) | ((out["af"] >= lo) & (out["af"] <= hi))]

    if f.pass_only and "filter" in out.columns:
        out = out[out["filter"].fillna("PASS").str.upper().isin({"PASS", ".", ""})]

    if "pred_score" in out.columns:
        if f.only_with_pred:
            out = out[out["pred_score"].notna()]
        if f.pred_min > 0:
            out = out[out["pred_score"].fillna(0) >= f.pred_min]

    return out.reset_index(drop=True)
