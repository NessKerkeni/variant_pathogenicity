from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    """Two-token cross-attention: sequence attends to annotation and vice-versa.

    Both modalities are projected into the same hidden dim, treated as length-1
    'sequences', and exchanged through a multi-head attention block. The output
    is the concatenation of the two attended tokens.
    """

    def __init__(self, seq_dim: int, anno_dim: int, hidden_dim: int,
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.seq_proj = nn.Linear(seq_dim, hidden_dim)
        self.anno_proj = nn.Linear(anno_dim, hidden_dim)
        self.attn_seq = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_anno = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_seq = nn.LayerNorm(hidden_dim)
        self.norm_anno = nn.LayerNorm(hidden_dim)
        self.out_dim = hidden_dim * 2

    def forward(self, seq: torch.Tensor, anno: torch.Tensor) -> torch.Tensor:
        s = self.seq_proj(seq).unsqueeze(1)    # (B, 1, H)
        a = self.anno_proj(anno).unsqueeze(1)  # (B, 1, H)
        s2, _ = self.attn_seq(s, a, a)
        a2, _ = self.attn_anno(a, s, s)
        s_out = self.norm_seq(s + s2).squeeze(1)
        a_out = self.norm_anno(a + a2).squeeze(1)
        return torch.cat([s_out, a_out], dim=-1)


class ConcatFusion(nn.Module):
    def __init__(self, seq_dim: int, anno_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(seq_dim + anno_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_dim = hidden_dim

    def forward(self, seq: torch.Tensor, anno: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([seq, anno], dim=-1))


def build_fusion(kind: str, seq_dim: int, anno_dim: int, hidden_dim: int,
                 num_heads: int, dropout: float) -> nn.Module:
    if kind == "concat":
        return ConcatFusion(seq_dim, anno_dim, hidden_dim, dropout)
    if kind == "cross_attention":
        return CrossAttentionFusion(seq_dim, anno_dim, hidden_dim, num_heads, dropout)
    raise ValueError(f"Unknown fusion type: {kind}")
