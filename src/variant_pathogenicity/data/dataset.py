"""PyTorch Dataset built around a pre-computed parquet of variants + embeddings.

The build_dataset.py script writes:
    processed/variants.parquet      (one row per variant; labels, gene, splits, tabular columns)
    processed/esm_index.parquet     (variant_key -> ref_seq_hash, alt_seq_hash, has_protein_context)
    processed/esm_cache/<hash[:2]>/<hash>.npy  (per-sequence ESM-2 embedding)

This file is responsible only for *loading* — not for computing embeddings, which
is expensive and done once upstream.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def sequence_hash(model_name: str, layer: int, pool: str, sequence: str) -> str:
    return hashlib.sha256(f"{model_name}|{layer}|{pool}|{sequence}".encode()).hexdigest()


@dataclass
class DatasetPaths:
    variants_parquet: Path
    esm_index_parquet: Path
    esm_cache_dir: Path


class VariantDataset(Dataset):
    def __init__(
        self,
        paths: DatasetPaths,
        split: str,
        numeric_cols: list[str],
        missing_cols: list[str],
        categorical_cols: list[str],
        embed_dim: int,
    ):
        df = pd.read_parquet(paths.variants_parquet)
        df = df[df["split"] == split].reset_index(drop=True)
        index = pd.read_parquet(paths.esm_index_parquet).set_index("variant_key")
        self.df = df.merge(index, left_on="variant_key", right_index=True, how="left")
        self.cache_dir = Path(paths.esm_cache_dir)
        self.numeric_cols = numeric_cols
        self.missing_cols = missing_cols
        self.categorical_cols = categorical_cols
        self.embed_dim = embed_dim

    def __len__(self) -> int:
        return len(self.df)

    def _load_embedding(self, h: Optional[str]) -> np.ndarray:
        if not h or (isinstance(h, float) and np.isnan(h)):
            return np.zeros(self.embed_dim, dtype=np.float32)
        path = self.cache_dir / f"{h[:2]}/{h}.npy"
        if not path.exists():
            return np.zeros(self.embed_dim, dtype=np.float32)
        return np.load(path).astype(np.float32)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        ref_emb = self._load_embedding(row.get("ref_hash"))
        alt_emb = self._load_embedding(row.get("alt_hash"))
        has_ctx = float(row.get("has_protein_context", 0))

        numeric = np.asarray([row[c] for c in self.numeric_cols], dtype=np.float32)
        missing = np.asarray([row[c] for c in self.missing_cols], dtype=np.float32)
        cat = np.asarray([row[c] for c in self.categorical_cols], dtype=np.float32)
        tabular = np.concatenate([numeric, missing, cat], axis=0)

        return {
            "ref_emb": torch.from_numpy(ref_emb),
            "alt_emb": torch.from_numpy(alt_emb),
            "has_protein_context": torch.tensor(has_ctx, dtype=torch.float32),
            "tabular": torch.from_numpy(tabular),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "variant_key": row["variant_key"],
            "gene": row.get("gene") or "",
        }
