from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from graspall.config import GraspALLConfig
from graspall.data import GraspALLFrameDataset, discover_groups, split_groups
from graspall.metrics import SegmentationMetricMeter
from graspall.model import GraspALLModel, load_stage1, load_stage2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GraspALL Stage-3 with dataset-level confusion metrics.")
    parser.add_argument("--checkpoint-dir", default="/home/hanwenshuo/code/GraspALL/Reproduction/Model/checkpoints")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--split", choices=["eval", "test", "full_test"], default="test")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    return parser.parse_args()


def _device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate_loader(model: GraspALLModel, loader: DataLoader, cfg: GraspALLConfig, device: torch.device) -> dict[str, float]:
    model.eval()
    meter = SegmentationMetricMeter(cfg.num_classes)
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        out = model(rgb)
        meter.update(out["logits"], mask)
    return meter.compute(cfg.class_names)


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.checkpoint_dir)
    cfg_path = ckpt_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    cfg = GraspALLConfig()
    cfg.data_roots = tuple(Path(item) for item in raw_cfg["data_roots"])
    cfg.output_dir = ckpt_dir
    cfg.image_size = int(raw_cfg["image_size"])
    cfg.num_classes = int(raw_cfg["num_classes"])
    cfg.class_names = tuple(raw_cfg["class_names"])
    cfg.num_curves = int(raw_cfg["num_curves"])
    cfg.curve_nodes = int(raw_cfg["curve_nodes"])
    cfg.plc_temperature = float(raw_cfg["plc_temperature"])
    cfg.base_channels = int(raw_cfg["base_channels"])
    cfg.encoder_levels = int(raw_cfg["encoder_levels"])
    cfg.library_alpha = float(raw_cfg["library_alpha"])
    cfg.illumination_count = int(raw_cfg["illumination_count"])
    cfg.max_groups_per_scene = int(raw_cfg.get("max_groups_per_scene", cfg.max_groups_per_scene))
    cfg.train_groups_per_scene = int(raw_cfg["train_groups_per_scene"])
    cfg.eval_groups_per_scene = int(raw_cfg.get("eval_groups_per_scene", cfg.eval_groups_per_scene))
    cfg.test_groups_per_scene = int(raw_cfg.get("test_groups_per_scene", cfg.test_groups_per_scene))
    cfg.num_workers = int(args.num_workers)
    cfg.batch_size = int(args.batch_size)

    device = _device(args.device)

    stage1 = load_stage1(
        cfg.stage1_dir / "best",
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
    ).to(device)
    stage2 = load_stage2(
        cfg.stage2_dir / "best",
        stage1,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
    ).to(device)
    model = GraspALLModel(
        stage1.plc,
        stage1.luminance_library,
        stage2.structural_library,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
    ).to(device)
    model.load_state_dict(torch.load(cfg.stage3_dir / "best" / "stage3_model.pt", map_location=device))

    groups = discover_groups(cfg.data_roots, cfg.illumination_count)
    test_groups = split_groups(
        groups,
        args.split,
        cfg.max_groups_per_scene,
        cfg.train_groups_per_scene,
        cfg.eval_groups_per_scene,
        cfg.test_groups_per_scene,
    )
    test_data = GraspALLFrameDataset(test_groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
    test_loader = DataLoader(
        test_data,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    scene_loaders = {}
    for scene in sorted({group.scene for group in test_groups}):
        scene_groups = [group for group in test_groups if group.scene == scene]
        scene_data = GraspALLFrameDataset(scene_groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
        scene_loaders[scene] = DataLoader(
            scene_data,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
        )

    metrics = evaluate_loader(model, test_loader, cfg, device)
    for scene, loader in scene_loaders.items():
        metrics[f"{scene.lower()}_miou"] = evaluate_loader(model, loader, cfg, device)["foreground_miou"]

    payload = {
        "checkpoint": str(cfg.stage3_dir / "best" / "stage3_model.pt"),
        "device": str(device),
        "split": args.split,
        "num_test_groups": len(test_groups),
        "num_test_frames": len(test_data),
        "metrics": metrics,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
