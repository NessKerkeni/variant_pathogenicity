"""Gene-aware train/val/test splits.

A given gene appears in only one split, preventing the model from memorising
gene-specific patterns and inflating held-out metrics. Variants with no gene
annotation fall back to a per-variant random split.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SplitConfig:
    val_frac: float = 0.10
    test_frac: float = 0.15
    seed: int = 1337
    strategy: str = "gene_aware"      # gene_aware | random | chromosome


def make_splits(df: pd.DataFrame, config: SplitConfig) -> pd.Series:
    """Returns a pd.Series of {'train','val','test'} aligned with df.index."""
    rng = np.random.default_rng(config.seed)
    if config.strategy == "random":
        return _random_split(df, config, rng)
    if config.strategy == "chromosome":
        return _chrom_split(df, config)
    return _gene_aware_split(df, config, rng)


def _random_split(df: pd.DataFrame, config: SplitConfig, rng: np.random.Generator) -> pd.Series:
    n = len(df)
    perm = rng.permutation(n)
    n_test = int(n * config.test_frac)
    n_val = int(n * config.val_frac)
    out = np.array(["train"] * n, dtype=object)
    out[perm[:n_test]] = "test"
    out[perm[n_test:n_test + n_val]] = "val"
    return pd.Series(out, index=df.index, name="split")


def _gene_aware_split(df: pd.DataFrame, config: SplitConfig,
                       rng: np.random.Generator) -> pd.Series:
    has_gene = df["gene"].notna() & (df["gene"].astype(str) != "")
    out = pd.Series(["train"] * len(df), index=df.index, name="split")

    gene_counts = df.loc[has_gene, "gene"].value_counts().sort_values(ascending=False)
    genes = gene_counts.index.to_list()
    rng.shuffle(genes)

    total_with_gene = int(has_gene.sum())
    n_test_target = int(total_with_gene * config.test_frac)
    n_val_target = int(total_with_gene * config.val_frac)

    sizes = {"test": 0, "val": 0}
    assign: dict[str, str] = {}
    for g in genes:
        sz = int(gene_counts[g])
        if sizes["test"] + sz <= n_test_target * 1.1 and sizes["test"] < n_test_target:
            assign[g] = "test"; sizes["test"] += sz
        elif sizes["val"] + sz <= n_val_target * 1.1 and sizes["val"] < n_val_target:
            assign[g] = "val"; sizes["val"] += sz
        else:
            assign[g] = "train"

    mapped = df.loc[has_gene, "gene"].map(assign).fillna("train")
    out.loc[has_gene] = mapped

    # Variants without gene annotation: random split (cannot enforce gene leakage).
    no_gene_idx = df.index[~has_gene]
    if len(no_gene_idx):
        sub = _random_split(df.loc[no_gene_idx], config, rng)
        out.loc[no_gene_idx] = sub.values
    return out


def _chrom_split(df: pd.DataFrame, config: SplitConfig) -> pd.Series:
    # Reserve chr21+chr22 for test, chr19+chr20 for val (covers ~5-10% each by var count).
    test_chr = {"21", "22", "chr21", "chr22"}
    val_chr = {"19", "20", "chr19", "chr20"}
    chrom = df["chrom"].astype(str)
    out = np.where(chrom.isin(test_chr), "test",
            np.where(chrom.isin(val_chr), "val", "train"))
    return pd.Series(out, index=df.index, name="split")
