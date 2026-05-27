"""ESM-2 embedding extraction for protein windows, with on-disk cache.

Cache key is a SHA256 of (model_name, layer, pool, sequence). This way the same
window from different variants reuses the same embedding, and ref/alt are cached
independently.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch


@dataclass
class EmbeddingConfig:
    model_name: str = "esm2_t6_8M_UR50D"
    layer: int = -1
    pool: str = "mean"          # mean | cls | none
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 16


class ESM2Embedder:
    """Lazy-loads the ESM-2 model from fair-esm; provides cached embeddings."""

    def __init__(self, config: EmbeddingConfig, cache_dir: Path):
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._alphabet = None
        self._batch_converter = None
        self._embed_dim: Optional[int] = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import esm
        model_fn = getattr(esm.pretrained, self.config.model_name)
        model, alphabet = model_fn()
        model.eval().to(self.config.device)
        self._model = model
        self._alphabet = alphabet
        self._batch_converter = alphabet.get_batch_converter()
        self._embed_dim = model.embed_dim

    @property
    def embed_dim(self) -> int:
        if self._embed_dim is None:
            self._load()
        return int(self._embed_dim)

    def _cache_path(self, sequence: str) -> Path:
        h = hashlib.sha256(
            f"{self.config.model_name}|{self.config.layer}|{self.config.pool}|{sequence}".encode()
        ).hexdigest()
        return self.cache_dir / f"{h[:2]}/{h}.npy"

    def _try_cache(self, sequence: str) -> Optional[np.ndarray]:
        p = self._cache_path(sequence)
        if p.exists():
            try:
                return np.load(p)
            except (OSError, ValueError):
                return None
        return None

    def _write_cache(self, sequence: str, vec: np.ndarray) -> None:
        p = self._cache_path(sequence)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, vec.astype(np.float32))

    @torch.inference_mode()
    def embed_many(self, sequences: Iterable[str]) -> np.ndarray:
        """Returns an (N, D) array of pooled embeddings in input order."""
        sequences = list(sequences)
        results: list[Optional[np.ndarray]] = [None] * len(sequences)

        # Pre-fill from cache
        to_compute_idx: list[int] = []
        to_compute_seq: list[str] = []
        for i, s in enumerate(sequences):
            cached = self._try_cache(s)
            if cached is not None:
                results[i] = cached
            else:
                to_compute_idx.append(i)
                to_compute_seq.append(s)

        if to_compute_seq:
            self._load()
            for start in range(0, len(to_compute_seq), self.config.batch_size):
                chunk_seqs = to_compute_seq[start:start + self.config.batch_size]
                chunk_idx = to_compute_idx[start:start + self.config.batch_size]
                batch = [(f"s{j}", s) for j, s in enumerate(chunk_seqs)]
                _, _, tokens = self._batch_converter(batch)
                tokens = tokens.to(self.config.device)
                layer = self.config.layer if self.config.layer >= 0 else self._model.num_layers
                out = self._model(tokens, repr_layers=[layer])
                reps = out["representations"][layer]  # (B, L, D)
                pooled = self._pool(reps, tokens)
                pooled_np = pooled.cpu().numpy().astype(np.float32)
                for idx, seq, vec in zip(chunk_idx, chunk_seqs, pooled_np):
                    results[idx] = vec
                    self._write_cache(seq, vec)

        return np.stack([r for r in results], axis=0)

    def _pool(self, reps: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        if self.config.pool == "cls":
            return reps[:, 0]
        pad_idx = self._alphabet.padding_idx
        mask = (tokens != pad_idx) & (tokens != self._alphabet.cls_idx) & (tokens != self._alphabet.eos_idx)
        mask_f = mask.unsqueeze(-1).float()
        summed = (reps * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        return summed / counts
