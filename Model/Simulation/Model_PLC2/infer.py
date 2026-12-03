from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from graspall.config import GraspALLConfig
from graspall.data import GraspALLFrameDataset, discover_groups, split_groups
from graspall.grasp import depth_optimal_grasp
from graspall.model import build_stage3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GraspALL semantic mask and grasp-point inference.")
    parser.add_argument("--data-root", default="/home/hanwenshuo/code/GraspALL/Reproduction/Data/Bed")
    parser.add_argument("--checkpoint-dir", default="/home/hanwenshuo/code/GraspALL/Reproduction/Model/checkpoints")
    parser.add_argument("--split", choices=["train", "eval", "test", "full_test", "all"], default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--top-k", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GraspALLConfig()
    cfg.data_roots = (Path(args.data_root),)
    cfg.output_dir = Path(args.checkpoint_dir)
    cfg.image_size = args.image_size
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")

    groups = discover_groups(cfg.data_roots, cfg.illumination_count)
    groups = split_groups(
        groups,
        args.split,
        cfg.max_groups_per_scene,
        cfg.train_groups_per_scene,
        cfg.eval_groups_per_scene,
        cfg.test_groups_per_scene,
    )
    dataset = GraspALLFrameDataset(groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
    sample = dataset[args.index]

    model = build_stage3(
        cfg.stage1_dir,
        cfg.stage2_dir,
        cfg.num_classes,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        library_alpha=cfg.library_alpha,
    )
    stage3_path = cfg.stage3_dir / "best" / "stage3_model.pt"
    if stage3_path.exists():
        model.load_state_dict(torch.load(stage3_path, map_location="cpu"), strict=False)
    model.to(device).eval()

    with torch.no_grad():
        rgb = sample["rgb"][None].to(device)
        depth = sample["depth"]
        out = model(rgb)
        mask = out["prediction"][0].cpu()
        grasps = depth_optimal_grasp(mask, depth, cfg.class_names, top_k=args.top_k)
    print(json.dumps({"scene": sample["scene"], "group_id": int(sample["group_id"]), "illumination_id": int(sample["illumination_id"]), "grasps": grasps}, indent=2))


if __name__ == "__main__":
    main()
