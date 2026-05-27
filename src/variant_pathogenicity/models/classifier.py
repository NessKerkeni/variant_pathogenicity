from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .encoders import AnnotationEncoder, SequenceEncoder
from .fusion import build_fusion


@dataclass
class PathogenicityModelConfig:
    esm_embed_dim: int
    tabular_dim: int
    seq_hidden: int = 256
    anno_hidden_dims: tuple[int, ...] = (256, 256)
    fusion_kind: str = "cross_attention"
    fusion_hidden: int = 256
    fusion_heads: int = 4
    fusion_dropout: float = 0.1
    classifier_hidden: int = 128
    num_classes: int = 1


class PathogenicityModel(nn.Module):
    def __init__(self, config: PathogenicityModelConfig):
        super().__init__()
        self.config = config
        self.seq_encoder = SequenceEncoder(
            embed_dim=config.esm_embed_dim,
            hidden_dim=config.seq_hidden,
            dropout=config.fusion_dropout,
        )
        self.anno_encoder = AnnotationEncoder(
            in_dim=config.tabular_dim,
            hidden_dims=list(config.anno_hidden_dims),
            dropout=0.2,
        )
        self.fusion = build_fusion(
            kind=config.fusion_kind,
            seq_dim=config.seq_hidden,
            anno_dim=self.anno_encoder.out_dim,
            hidden_dim=config.fusion_hidden,
            num_heads=config.fusion_heads,
            dropout=config.fusion_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(self.fusion.out_dim, config.classifier_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.classifier_hidden, config.num_classes),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        seq = self.seq_encoder(batch["ref_emb"], batch["alt_emb"], batch["has_protein_context"])
        anno = self.anno_encoder(batch["tabular"])
        fused = self.fusion(seq, anno)
        return self.head(fused).squeeze(-1)
