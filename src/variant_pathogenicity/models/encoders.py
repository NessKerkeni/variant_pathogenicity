from __future__ import annotations

import torch
import torch.nn as nn


class SequenceEncoder(nn.Module):
    """Encodes ref + alt ESM-2 embeddings + their delta into a shared latent."""

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.gate = nn.Linear(1, hidden_dim)

    def forward(self, ref_emb: torch.Tensor, alt_emb: torch.Tensor,
                has_context: torch.Tensor) -> torch.Tensor:
        delta = alt_emb - ref_emb
        x = torch.cat([ref_emb, alt_emb, delta], dim=-1)
        h = self.proj(x)
        # Zero out the sequence branch (multiplicatively) when no protein context exists,
        # so the model relies on the annotation branch for splice/intronic variants.
        gate = torch.sigmoid(self.gate(has_context.unsqueeze(-1)))
        return h * gate


class AnnotationEncoder(nn.Module):
    """MLP over tabular features."""

    def __init__(self, in_dim: int, hidden_dims: list[int], dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.LayerNorm(d))
        self.net = nn.Sequential(*layers)
        self.out_dim = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
