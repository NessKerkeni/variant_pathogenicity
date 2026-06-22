"""Streamlit entrypoint — run with `streamlit run dashboard/app.py`."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .data_loader import load_demo_data, load_variants
from .filters import apply_filters, render_sidebar_filters
from .plots import (
    plot_af_histogram,
    plot_chromosome_distribution,
    plot_impact_distribution,
    plot_patient_heatmap,
    plot_pred_score,
    plot_top_genes,
    plot_zygosity_by_gene,
)

st.set_page_config(
    page_title="Variant Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _load_demo(n_variants: int, n_patients: int) -> pd.DataFrame:
    return load_demo_data(n_variants=n_variants, n_patients=n_patients)


@st.cache_data(show_spinner=True)
def _load_uploaded(name: str, payload: bytes) -> pd.DataFrame:
    import io

    suffix = Path(name).suffix.lower()
    buf: object
    if suffix == ".parquet":
        buf = io.BytesIO(payload)
    else:
        buf = io.StringIO(payload.decode("utf-8", errors="ignore"))
    buf.name = name  # type: ignore[attr-defined]
    return load_variants(buf)


def _source_selector() -> pd.DataFrame:
    st.sidebar.subheader("Data source")
    mode = st.sidebar.radio(
        "Source",
        ["Demo cohort", "Upload file", "Local path"],
        label_visibility="collapsed",
    )
    if mode == "Demo cohort":
        n_variants = st.sidebar.slider("# variants", 200, 5000, 1500, 100)
        n_patients = st.sidebar.slider("# patients", 1, 50, 12)
        return _load_demo(n_variants, n_patients)

    if mode == "Upload file":
        uploaded = st.sidebar.file_uploader(
            "CSV / TSV / Parquet / VCF",
            type=["csv", "tsv", "txt", "parquet", "vcf"],
        )
        if uploaded is None:
            st.info("Upload a variant file in the sidebar to begin.")
            st.stop()
        return _load_uploaded(uploaded.name, uploaded.getvalue())

    path = st.sidebar.text_input("Path to variant file", value="")
    if not path:
        st.info("Enter a local file path in the sidebar.")
        st.stop()
    p = Path(path)
    if not p.exists():
        st.error(f"File not found: {p}")
        st.stop()
    return load_variants(p)


def _summary_metrics(df: pd.DataFrame) -> None:
    cols = st.columns(5)
    cols[0].metric("Variants", f"{len(df):,}")
    cols[1].metric("Patients", df["sample_id"].nunique())
    cols[2].metric("Genes", df["gene"].nunique())
    high = int((df["impact"] == "HIGH").sum())
    cols[3].metric("HIGH impact", f"{high:,}")
    rare = int((df["af"].fillna(0) < 0.01).sum())
    cols[4].metric("Rare (AF<1%)", f"{rare:,}")


def main() -> None:
    st.title("Variant Exploration Dashboard")
    st.caption(
        "Interactive exploration of germline variants for a single patient or a cohort. "
        "Filter on the left, drill down on the right."
    )

    raw = _source_selector()
    if raw.empty:
        st.warning("No variants in the source.")
        st.stop()

    filters = render_sidebar_filters(raw)
    df = apply_filters(raw, filters)

    _summary_metrics(df)

    tab_overview, tab_genes, tab_cohort, tab_table = st.tabs(
        ["Overview", "Genes", "Cohort", "Table"]
    )

    with tab_overview:
        c1, c2 = st.columns(2)
        c1.plotly_chart(plot_impact_distribution(df), use_container_width=True)
        c2.plotly_chart(plot_af_histogram(df), use_container_width=True)
        st.plotly_chart(plot_chromosome_distribution(df), use_container_width=True)
        if "pred_score" in df.columns and df["pred_score"].notna().any():
            st.plotly_chart(plot_pred_score(df), use_container_width=True)

    with tab_genes:
        st.plotly_chart(plot_top_genes(df), use_container_width=True)
        st.plotly_chart(plot_zygosity_by_gene(df), use_container_width=True)

    with tab_cohort:
        st.plotly_chart(plot_patient_heatmap(df), use_container_width=True)
        per_patient = (
            df.groupby("sample_id")
            .agg(
                n_variants=("pos", "size"),
                n_genes=("gene", "nunique"),
                n_high=("impact", lambda s: int((s == "HIGH").sum())),
                median_af=("af", "median"),
            )
            .sort_values("n_high", ascending=False)
        )
        st.dataframe(per_patient, use_container_width=True)

    with tab_table:
        st.caption(f"{len(df):,} filtered variants")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered variants (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_variants.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
