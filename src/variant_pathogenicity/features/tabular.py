"""Tabular feature encoding: numeric (z-score with missing-mask) + categorical (one-hot)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class TabularEncoderConfig:
    numeric_features: list[str]
    log_features: list[str] = field(default_factory=list)
    categorical_features: dict[str, list[str]] = field(default_factory=dict)
    epsilon: float = 1e-6


@dataclass
class TabularStats:
    means: dict[str, float]
    stds: dict[str, float]


class TabularEncoder:
    """Fits per-column z-score (computed on training set only) and one-hot maps."""

    def __init__(self, config: TabularEncoderConfig):
        self.config = config
        self.stats: Optional[TabularStats] = None

    def fit(self, df: pd.DataFrame) -> None:
        means, stds = {}, {}
        for c in self.config.numeric_features:
            x = pd.to_numeric(df[c], errors="coerce").astype(float)
            if c in self.config.log_features:
                x = np.log1p(x.clip(lower=0))
            means[c] = float(np.nanmean(x)) if x.notna().any() else 0.0
            stds[c] = float(np.nanstd(x)) if x.notna().any() else 1.0
            if stds[c] < self.config.epsilon:
                stds[c] = 1.0
        self.stats = TabularStats(means=means, stds=stds)

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (numeric_values, missing_mask, categorical_onehot) as float32 arrays."""
        assert self.stats is not None, "TabularEncoder must be fit before transform."
        nrows = len(df)

        n_cols = self.config.numeric_features
        values = np.zeros((nrows, len(n_cols)), dtype=np.float32)
        missing = np.zeros_like(values)
        for j, c in enumerate(n_cols):
            x = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
            if c in self.config.log_features:
                x = np.where(np.isnan(x), x, np.log1p(np.clip(x, a_min=0, a_max=None)))
            nan_mask = np.isnan(x)
            missing[:, j] = nan_mask.astype(np.float32)
            x = np.where(nan_mask, 0.0, (x - self.stats.means[c]) / self.stats.stds[c])
            values[:, j] = x.astype(np.float32)

        cat_blocks = []
        for col, levels in self.config.categorical_features.items():
            block = np.zeros((nrows, len(levels) + 1), dtype=np.float32)  # +1 = "unknown"
            col_vals = df[col].astype(str).to_numpy() if col in df.columns else np.array(["?"] * nrows)
            level_index = {lv: i for i, lv in enumerate(levels)}
            for i, v in enumerate(col_vals):
                block[i, level_index.get(v, len(levels))] = 1.0
            cat_blocks.append(block)
        categorical = np.concatenate(cat_blocks, axis=1) if cat_blocks else np.zeros((nrows, 0), np.float32)

        return values, missing, categorical

    @property
    def feature_dim(self) -> int:
        n = 2 * len(self.config.numeric_features)  # values + missing mask
        c = sum(len(lvs) + 1 for lvs in self.config.categorical_features.values())
        return n + c
