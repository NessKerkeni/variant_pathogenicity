from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .data_loader import IMPACT_ORDER, ZYGOSITY_VALUES

IMPACT_COLORS = {
    "HIGH": "#c0392b",
    "MODERATE": "#e67e22",
    "LOW": "#f1c40f",
    "MODIFIER": "#95a5a6",
}

ZYGOSITY_COLORS = {
    "HOM_ALT": "#2c3e50",
    "HET": "#3498db",
    "HOM_REF": "#bdc3c7",
}


def _empty_fig(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
    )
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, height=300)
    return fig


def plot_impact_distribution(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return _empty_fig("No variants match the filters")
    counts = df["impact"].value_counts().reindex(IMPACT_ORDER).fillna(0).reset_index()
    counts.columns = ["impact", "count"]
    fig = px.bar(
        counts,
        x="impact",
        y="count",
        color="impact",
        color_discrete_map=IMPACT_COLORS,
        title="Variants by predicted impact",
    )
    fig.update_layout(showlegend=False, height=350)
    return fig


def plot_chromosome_distribution(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return _empty_fig("No variants match the filters")
    chrom_order = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]
    counts = (
        df.groupby(["chrom", "impact"]).size().reset_index(name="count")
    )
    counts["chrom"] = pd.Categorical(counts["chrom"], categories=chrom_order, ordered=True)
    counts = counts.sort_values("chrom")
    fig = px.bar(
        counts,
        x="chrom",
        y="count",
        color="impact",
        color_discrete_map=IMPACT_COLORS,
        category_orders={"impact": IMPACT_ORDER},
        title="Variants per chromosome",
    )
    fig.update_layout(height=380, xaxis_title="Chromosome")
    return fig


def plot_af_histogram(df: pd.DataFrame) -> go.Figure:
    af = df["af"].dropna()
    if af.empty:
        return _empty_fig("No allele-frequency data")
    fig = px.histogram(
        af,
        nbins=40,
        log_y=True,
        title="Allele-frequency distribution (gnomAD)",
        labels={"value": "AF"},
    )
    fig.update_layout(height=350, showlegend=False, xaxis_title="Allele frequency")
    return fig


def plot_zygosity_by_gene(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    if df.empty:
        return _empty_fig("No variants match the filters")
    top_genes = df["gene"].value_counts().head(top_n).index.tolist()
    sub = df[df["gene"].isin(top_genes)]
    counts = sub.groupby(["gene", "zygosity"]).size().reset_index(name="count")
    fig = px.bar(
        counts,
        x="gene",
        y="count",
        color="zygosity",
        color_discrete_map=ZYGOSITY_COLORS,
        category_orders={
            "gene": top_genes,
            "zygosity": ZYGOSITY_VALUES,
        },
        title=f"Zygosity per gene (top {top_n})",
    )
    fig.update_layout(height=400, barmode="stack", xaxis_title="")
    return fig


def plot_top_genes(df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    if df.empty:
        return _empty_fig("No variants match the filters")
    counts = (
        df.groupby(["gene", "impact"]).size().reset_index(name="count")
    )
    top_genes = (
        counts.groupby("gene")["count"].sum().sort_values(ascending=False).head(top_n).index
    )
    counts = counts[counts["gene"].isin(top_genes)]
    fig = px.bar(
        counts,
        y="gene",
        x="count",
        color="impact",
        color_discrete_map=IMPACT_COLORS,
        category_orders={
            "gene": list(top_genes)[::-1],
            "impact": IMPACT_ORDER,
        },
        orientation="h",
        title=f"Top {top_n} mutated genes",
    )
    fig.update_layout(height=500, yaxis_title="")
    return fig


def plot_patient_heatmap(df: pd.DataFrame, top_n: int = 25) -> go.Figure:
    if df.empty or df["sample_id"].nunique() < 2:
        return _empty_fig("Cohort view needs ≥2 samples")
    top_genes = df["gene"].value_counts().head(top_n).index.tolist()
    sub = df[df["gene"].isin(top_genes)]
    matrix = (
        sub.groupby(["gene", "sample_id"]).size().unstack(fill_value=0).reindex(top_genes)
    )
    fig = px.imshow(
        matrix.values,
        x=matrix.columns.tolist(),
        y=matrix.index.tolist(),
        aspect="auto",
        color_continuous_scale="Reds",
        title=f"Variants per gene × patient (top {top_n} genes)",
        labels={"x": "Patient", "y": "Gene", "color": "# variants"},
    )
    fig.update_layout(height=600)
    return fig


def plot_pred_score(df: pd.DataFrame) -> go.Figure:
    if "pred_score" not in df.columns or df["pred_score"].dropna().empty:
        return _empty_fig("No pathogenicity scores available")
    fig = px.histogram(
        df,
        x="pred_score",
        color="impact",
        color_discrete_map=IMPACT_COLORS,
        category_orders={"impact": IMPACT_ORDER},
        nbins=40,
        title="DL pathogenicity score distribution",
    )
    fig.update_layout(height=350, barmode="overlay")
    fig.update_traces(opacity=0.65)
    return fig
