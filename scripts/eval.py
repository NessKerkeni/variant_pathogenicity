"""Evaluate a trained checkpoint on the test split."""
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
from variant_pathogenicity.training.train import evaluate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    proc_dir = Path(cfg["data"]["processed_dir"])
    with open(proc_dir / "feature_meta.yaml") as fh:
        meta = yaml.safe_load(fh)

    paths = DatasetPaths(
        variants_parquet=proc_dir / "variants.parquet",
        esm_index_parquet=proc_dir / "esm_index.parquet",
        esm_cache_dir=Path(cfg["sequence_encoder"]["cache_dir"]),
    )
    ds = VariantDataset(
        paths=paths, split=args.split,
        numeric_cols=meta["numeric_cols"], missing_cols=meta["missing_cols"],
        categorical_cols=meta["categorical_cols"], embed_dim=meta["embed_dim"],
    )
    loader = DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=False)

    model_cfg = PathogenicityModelConfig(
        esm_embed_dim=meta["embed_dim"], tabular_dim=meta["tabular_dim"],
        fusion_kind=cfg["fusion"]["type"], fusion_hidden=cfg["fusion"]["hidden_dim"],
        fusion_heads=cfg["fusion"]["num_heads"], fusion_dropout=cfg["fusion"]["dropout"],
        anno_hidden_dims=tuple(cfg["annotation_encoder"]["hidden_dims"]),
        classifier_hidden=cfg["classifier"]["hidden_dim"],
        num_classes=cfg["classifier"]["num_classes"],
    )
    model = PathogenicityModel(model_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    metrics = evaluate(model, loader, device)
    print(f"[{args.split}] {metrics.as_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
