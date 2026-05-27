"""Training entrypoint. Loads built dataset and trains the multi-modal model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from variant_pathogenicity.data.dataset import DatasetPaths, VariantDataset
from variant_pathogenicity.models.classifier import PathogenicityModel, PathogenicityModelConfig
from variant_pathogenicity.training.train import TrainConfig, evaluate, train_loop


def _load(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = ap.parse_args()
    cfg = _load(args.config)

    proc_dir = Path(cfg["data"]["processed_dir"])
    meta = _load(proc_dir / "feature_meta.yaml")
    paths = DatasetPaths(
        variants_parquet=proc_dir / "variants.parquet",
        esm_index_parquet=proc_dir / "esm_index.parquet",
        esm_cache_dir=Path(cfg["sequence_encoder"]["cache_dir"]),
    )
    common = dict(
        paths=paths,
        numeric_cols=meta["numeric_cols"],
        missing_cols=meta["missing_cols"],
        categorical_cols=meta["categorical_cols"],
        embed_dim=meta["embed_dim"],
    )
    train_ds = VariantDataset(split="train", **common)
    val_ds = VariantDataset(split="val", **common)

    bs = cfg["training"]["batch_size"]
    nw = cfg["training"]["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    model_cfg = PathogenicityModelConfig(
        esm_embed_dim=meta["embed_dim"],
        tabular_dim=meta["tabular_dim"],
        seq_hidden=cfg["fusion"]["hidden_dim"],
        anno_hidden_dims=tuple(cfg["annotation_encoder"]["hidden_dims"]),
        fusion_kind=cfg["fusion"]["type"],
        fusion_hidden=cfg["fusion"]["hidden_dim"],
        fusion_heads=cfg["fusion"]["num_heads"],
        fusion_dropout=cfg["fusion"]["dropout"],
        classifier_hidden=cfg["classifier"]["hidden_dim"],
        num_classes=cfg["classifier"]["num_classes"],
    )
    model = PathogenicityModel(model_cfg)

    tcfg = TrainConfig(
        max_epochs=cfg["training"]["max_epochs"],
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        warmup_steps=cfg["training"]["warmup_steps"],
        grad_clip=cfg["training"]["grad_clip"],
        early_stop_patience=cfg["training"]["early_stop_patience"],
        monitor=cfg["training"]["monitor"],
        log_every_n_steps=cfg["output"]["log_every_n_steps"],
        focal_gamma=cfg["training"]["focal_loss"]["gamma"],
        focal_alpha=cfg["training"]["focal_loss"]["alpha"],
        use_focal=cfg["training"]["focal_loss"]["enabled"],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}; train={len(train_ds)} val={len(val_ds)}")

    train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=tcfg,
        device=device,
        artifact_dir=Path(cfg["output"]["artifact_dir"]),
        checkpoint_name=cfg["output"]["checkpoint_name"],
    )

    # Final eval on test
    test_ds = VariantDataset(split="test", **common)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)
    ckpt = torch.load(Path(cfg["output"]["artifact_dir"]) / cfg["output"]["checkpoint_name"],
                      map_location=device)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, test_loader, device)
    print(f"[test] {test_metrics.as_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
