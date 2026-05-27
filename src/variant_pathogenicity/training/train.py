from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .eval import EvalMetrics, compute_metrics
from .losses import FocalBCEWithLogits


@dataclass
class TrainConfig:
    max_epochs: int = 30
    lr: float = 2e-4
    weight_decay: float = 1e-5
    warmup_steps: int = 500
    grad_clip: float = 1.0
    early_stop_patience: int = 5
    monitor: str = "val_auprc"
    log_every_n_steps: int = 50
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    use_focal: bool = True


def _cosine_with_warmup(optimizer: torch.optim.Optimizer, warmup: int, total: int) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def _move(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> EvalMetrics:
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        batch = _move(batch, device)
        logits = model(batch)
        all_logits.append(logits.detach().cpu())
        all_labels.append(batch["label"].detach().cpu())
    return compute_metrics(torch.cat(all_logits), torch.cat(all_labels))


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
    artifact_dir: Path,
    checkpoint_name: str = "best.pt",
) -> dict:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    if config.use_focal:
        loss_fn = FocalBCEWithLogits(gamma=config.focal_gamma, alpha=config.focal_alpha)
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    optim = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = max(1, config.max_epochs * len(train_loader))
    sched = _cosine_with_warmup(optim, config.warmup_steps, total_steps)

    best: Optional[float] = None
    bad_epochs = 0
    history: list[dict] = []
    monitor_key = config.monitor.replace("val_", "")
    global_step = 0

    for epoch in range(config.max_epochs):
        model.train()
        running = 0.0
        n_batches = 0
        for batch in train_loader:
            batch = _move(batch, device)
            logits = model(batch)
            loss = loss_fn(logits, batch["label"])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optim.step()
            sched.step()
            running += float(loss.item())
            n_batches += 1
            global_step += 1
            if global_step % config.log_every_n_steps == 0:
                print(f"epoch={epoch} step={global_step} loss={running/n_batches:.4f} lr={sched.get_last_lr()[0]:.2e}")

        train_loss = running / max(1, n_batches)
        val_metrics = evaluate(model, val_loader, device)
        ep_record = {"epoch": epoch, "train_loss": train_loss, **val_metrics.as_dict()}
        history.append(ep_record)
        print(f"[epoch {epoch}] train_loss={train_loss:.4f} val={val_metrics.as_dict()}")

        score = ep_record.get(monitor_key, float("nan"))
        if best is None or (not math.isnan(score) and score > best):
            best = score
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "config": config.__dict__,
                        "metrics": val_metrics.as_dict(), "epoch": epoch},
                       artifact_dir / checkpoint_name)
        else:
            bad_epochs += 1
            if bad_epochs >= config.early_stop_patience:
                print(f"Early stopping at epoch {epoch}; best {monitor_key}={best:.4f}")
                break

    return {"history": history, "best_score": best}
