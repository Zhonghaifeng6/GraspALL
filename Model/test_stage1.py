#!/usr/bin/env python3
"""Evaluate Stage 1 on complete illumination sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from graspall.config import GraspALLConfig
from graspall.data import IlluminationSequenceDataset, discover_groups, split_groups
from graspall.model import load_stage1
from train_stages import _evaluate_stage1, _device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GraspALL Stage 1.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--data-roots", nargs="+", required=True)
    parser.add_argument("--split", choices=["train", "eval", "test", "full_test"], default="eval")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    raw = json.loads((Path(args.checkpoint_dir) / "config.json").read_text())
    cfg = GraspALLConfig()
    cfg.image_size = int(raw["image_size"])
    cfg.data_roots = tuple(Path(item) for item in args.data_roots)
    cfg.output_dir = Path(args.checkpoint_dir)
    device = _device(args.device)
    groups = discover_groups(cfg.data_roots, cfg.illumination_count)
    selected = split_groups(groups, args.split, int(raw["max_groups_per_scene"]), int(raw["train_groups_per_scene"]), int(raw.get("eval_groups_per_scene", 340)), int(raw.get("test_groups_per_scene", 0)))
    model = load_stage1(Path(args.checkpoint_dir) / "stage1" / "best", num_curves=cfg.num_curves, curve_nodes=cfg.curve_nodes, temperature=cfg.plc_temperature, base_channels=cfg.base_channels, encoder_levels=cfg.encoder_levels, library_alpha=cfg.library_alpha).to(device)
    loader = DataLoader(IlluminationSequenceDataset(selected, cfg.image_size), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(json.dumps({"stage": "stage1", "split": args.split, "groups": len(selected), "metrics": _evaluate_stage1(model, loader, cfg)}, indent=2))


if __name__ == "__main__":
    main()
