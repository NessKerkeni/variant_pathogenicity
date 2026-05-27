from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)


@dataclass
class EvalMetrics:
    auroc: float
    auprc: float
    mcc: float
    brier: float
    accuracy: float
    n: int
    n_pos: int

    def as_dict(self) -> dict[str, float]:
        return {
            "auroc": self.auroc,
            "auprc": self.auprc,
            "mcc": self.mcc,
            "brier": self.brier,
            "accuracy": self.accuracy,
            "n": self.n,
            "n_pos": self.n_pos,
        }


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor,
                    threshold: float = 0.5) -> EvalMetrics:
    probs = torch.sigmoid(logits).cpu().numpy()
    y = labels.cpu().numpy().astype(int)
    preds = (probs >= threshold).astype(int)

    if y.sum() in (0, len(y)):
        # AUROC/AUPRC undefined when only one class present.
        auroc = float("nan"); auprc = float("nan"); mcc = float("nan")
    else:
        auroc = roc_auc_score(y, probs)
        auprc = average_precision_score(y, probs)
        mcc = matthews_corrcoef(y, preds)
    brier = brier_score_loss(y, probs) if len(y) else float("nan")
    acc = float((preds == y).mean()) if len(y) else float("nan")
    return EvalMetrics(
        auroc=float(auroc), auprc=float(auprc), mcc=float(mcc),
        brier=float(brier), accuracy=acc, n=int(len(y)), n_pos=int(y.sum()),
    )
