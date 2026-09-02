#!/usr/bin/env python3
"""Evaluate a saved MiT-native GraspALL Stage-3 checkpoint.

The checkpoint contains the SegMiF backbone, fusion adapter, Retinex module,
PLC, and calibrated MiT-native response libraries, so evaluation does not
need to access the original experiment directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_stage3 import (  # noqa: E402
    MultiScaleResponseLibrary,
    SegMiFNativeResidualModel,
    build_groups,
    device_from,
    make_loader,
)
from graspall.config import GraspALLConfig  # noqa: E402
from graspall.model import ParametricLuminanceCurve  # noqa: E402
from graspall.metrics import SegmentationMetricMeter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a GraspALL MiT-native Stage-3 checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="A checkpoint saved in stage3/top3 or stage3/final.")
    parser.add_argument("--data-roots", nargs="+", required=True)
    parser.add_argument("--split", choices=["eval", "test", "full_test"], default="full_test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=384)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = device_from(args.device)
    cfg = GraspALLConfig()
    cfg.data_roots = tuple(Path(item) for item in args.data_roots)
    cfg.image_size = args.image_size
    cfg.num_workers = args.num_workers
    cfg.batch_size = args.batch_size

    payload = torch.load(args.checkpoint, map_location="cpu")
    state = payload.get("model", payload)
    probe = ParametricLuminanceCurve(12, 256, 0.07)
    channels = [64, 128, 320, 512]
    light_library = MultiScaleResponseLibrary(12, channels).to(device)
    structural_library = MultiScaleResponseLibrary(12, channels).to(device)
    dummy = [torch.zeros(1, channel, 384 // (4 * (2**index)), 384 // (4 * (2**index)), device=device)
             for index, channel in enumerate(channels)]
    light_library.ensure_initialized(dummy)
    structural_library.ensure_initialized(dummy)
    model = SegMiFNativeResidualModel("mit_b3", 9, probe, light_library, structural_library).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    train_groups, eval_groups, full_test_groups = build_groups(argparse.Namespace(
        data_roots=args.data_roots,
        max_groups_per_scene=882,
        train_groups_per_scene=542,
        eval_groups_per_scene=340,
        test_groups_per_scene=0,
    ))
    groups = {"eval": eval_groups, "test": full_test_groups, "full_test": full_test_groups}[args.split]
    loader = make_loader(groups, argparse.Namespace(
        image_size=args.image_size,
        max_train_samples=0,
        max_eval_samples=0,
        max_test_samples=0,
        data_roots=args.data_roots,
        device=args.device,
        num_workers=args.num_workers,
    ), args.split, False, args.batch_size)

    meter = SegmentationMetricMeter(cfg.num_classes)
    scene_meters = {}
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            output = model(rgb, depth, True, True, 0.4)
            logits = F.interpolate(output["logits"], size=mask.shape[-2:], mode="bilinear", align_corners=False)
            meter.update(logits, mask)
            for index, scene in enumerate(batch["scene"]):
                scene_meters.setdefault(scene, SegmentationMetricMeter(cfg.num_classes)).update(
                    logits[index:index + 1], mask[index:index + 1]
                )
    metrics = meter.compute(cfg.class_names)
    for scene, scene_meter in scene_meters.items():
        metrics[f"{scene.lower()}_miou"] = scene_meter.compute(cfg.class_names)["foreground_miou"]
    print(json.dumps({"checkpoint": args.checkpoint, "split": args.split, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
