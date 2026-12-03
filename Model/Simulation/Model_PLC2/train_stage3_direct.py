from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from graspall.config import GraspALLConfig
from graspall.data import GraspALLFrameDataset, discover_groups, split_groups
from graspall.metrics import SegmentationMetricMeter, dice_loss
from graspall.model import DirectStage3SegmentationModel
from graspall.training import append_metrics, save_stage3_visualization, save_stage_final, setup_run, update_topk_stage_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Stage-3-only segmentation baseline without Stage-1/Stage-2.")
    parser.add_argument("--data-roots", nargs="+", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=GraspALLConfig.lr)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-groups-per-scene", type=int, default=GraspALLConfig.max_groups_per_scene)
    parser.add_argument("--train-groups-per-scene", type=int, default=GraspALLConfig.train_groups_per_scene)
    parser.add_argument("--eval-groups-per-scene", type=int, default=GraspALLConfig.eval_groups_per_scene)
    parser.add_argument("--test-groups-per-scene", type=int, default=GraspALLConfig.test_groups_per_scene)
    parser.add_argument("--base-channels", type=int, default=GraspALLConfig.base_channels)
    parser.add_argument("--encoder-levels", type=int, default=GraspALLConfig.encoder_levels)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--vis-every", type=int, default=5)
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> GraspALLConfig:
    cfg = GraspALLConfig()
    if args.data_roots:
        cfg.data_roots = tuple(Path(item) for item in args.data_roots)
    cfg.output_dir = Path(args.output_dir)
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.image_size = args.image_size
    cfg.lr = args.lr
    cfg.seed = args.seed
    cfg.early_stop_patience = args.patience
    cfg.early_stop_min_delta = args.min_delta
    cfg.device = args.device
    cfg.num_workers = args.num_workers
    cfg.max_groups_per_scene = args.max_groups_per_scene
    cfg.train_groups_per_scene = args.train_groups_per_scene
    cfg.eval_groups_per_scene = args.eval_groups_per_scene
    cfg.test_groups_per_scene = args.test_groups_per_scene
    cfg.base_channels = args.base_channels
    cfg.encoder_levels = args.encoder_levels
    cfg.save_every = args.save_every
    cfg.vis_every = args.vis_every
    cfg.ensure_output()
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def device_from(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def optimizer_for(model: torch.nn.Module, cfg: GraspALLConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=1e-4)


def frame_loader(groups, cfg: GraspALLConfig, device: torch.device, shuffle: bool = False) -> DataLoader:
    return DataLoader(
        GraspALLFrameDataset(groups, cfg.image_size, cfg.class_names, cfg.class_aliases),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )


@torch.no_grad()
def evaluate(model: DirectStage3SegmentationModel, loader: DataLoader, cfg: GraspALLConfig, device: torch.device) -> dict[str, float]:
    model.eval()
    meter = SegmentationMetricMeter(cfg.num_classes)
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        out = model(rgb)
        meter.update(out["logits"], mask)
    return meter.compute(cfg.class_names)


def evaluate_groups(model: DirectStage3SegmentationModel, groups, cfg: GraspALLConfig, device: torch.device) -> tuple[dict[str, float], int]:
    loader = frame_loader(groups, cfg, device, shuffle=False)
    metrics = evaluate(model, loader, cfg, device)
    for scene in sorted({group.scene for group in groups}):
        scene_groups = [group for group in groups if group.scene == scene]
        scene_loader = frame_loader(scene_groups, cfg, device, shuffle=False)
        metrics[f"{scene.lower()}_miou"] = evaluate(model, scene_loader, cfg, device)["foreground_miou"]
    return metrics, len(loader.dataset)


def full_test_topk(model: DirectStage3SegmentationModel, cfg: GraspALLConfig, full_test_groups, device: torch.device) -> None:
    meta_path = cfg.stage3_dir / "top3.json"
    if not meta_path.exists():
        logging.warning("Skip full-test evaluation because no direct Stage-3 top3 metadata exists: %s", meta_path)
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    results = []
    for entry in meta.get("checkpoints", []):
        directory = entry["directory"]
        ckpt_path = cfg.stage3_dir / directory / "stage3_direct_model.pt"
        if not ckpt_path.exists():
            logging.warning("Skip missing direct Stage-3 checkpoint: %s", ckpt_path)
            continue
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        metrics, frame_count = evaluate_groups(model, full_test_groups, cfg, device)
        payload = {
            "rank": int(entry["rank"]),
            "directory": directory,
            "checkpoint": str(ckpt_path),
            "eval_epoch": int(entry["epoch"]),
            "eval_foreground_miou": float(entry["score"]),
            "full_test_groups": len(full_test_groups),
            "full_test_frames": frame_count,
            "metrics": metrics,
        }
        results.append(payload)
        append_metrics(
            cfg.output_dir,
            {
                "stage": f"stage3_direct_full_test_{directory}",
                "epoch": int(entry["epoch"]),
                **metrics,
            },
        )
        logging.info("Direct Stage-3 %s full-test metrics %s", directory, metrics)
    output = cfg.stage3_dir / "full_test_top3.json"
    output.write_text(json.dumps({"split": "full_test", "checkpoints": results}, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = make_config(args)
    set_seed(cfg.seed)
    setup_run(cfg.output_dir, cfg)

    groups = discover_groups(cfg.data_roots, cfg.illumination_count)
    train_groups = split_groups(
        groups,
        "train",
        cfg.max_groups_per_scene,
        cfg.train_groups_per_scene,
        cfg.eval_groups_per_scene,
        cfg.test_groups_per_scene,
    )
    eval_groups = split_groups(
        groups,
        "eval",
        cfg.max_groups_per_scene,
        cfg.train_groups_per_scene,
        cfg.eval_groups_per_scene,
        cfg.test_groups_per_scene,
    )
    test_groups = split_groups(
        groups,
        "test",
        cfg.max_groups_per_scene,
        cfg.train_groups_per_scene,
        cfg.eval_groups_per_scene,
        cfg.test_groups_per_scene,
    )
    logging.info(
        "Direct Stage-3 discovered %d complete groups; train=%d groups eval=%d groups test=%d groups",
        len(groups),
        len(train_groups),
        len(eval_groups),
        len(test_groups),
    )

    device = device_from(cfg.device)
    eval_groups_by_scene = {
        scene: [group for group in eval_groups if group.scene == scene]
        for scene in sorted({group.scene for group in eval_groups})
    }
    train_loader = frame_loader(train_groups, cfg, device, shuffle=True)
    eval_loader = frame_loader(eval_groups, cfg, device, shuffle=False)
    eval_loaders_by_scene = {
        scene: frame_loader(scene_groups, cfg, device, shuffle=False)
        for scene, scene_groups in eval_groups_by_scene.items()
    }

    model = DirectStage3SegmentationModel(cfg.num_classes, cfg.base_channels, cfg.encoder_levels).to(device)
    optimizer = optimizer_for(model, cfg)
    early_stop_best = -float("inf")
    bad_epochs = 0

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        ce_total = 0.0
        dice_total = 0.0
        last_rgb = None
        last_mask = None
        last_out = None
        for batch in tqdm(train_loader, desc=f"Direct Stage-3 epoch {epoch + 1}/{cfg.epochs}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            out = model(rgb, mask=mask)
            loss_dice = dice_loss(out["logits"], mask)
            loss = cfg.lambda_seg * out["loss_ce"] + cfg.lambda_dice * loss_dice
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total += float(loss.detach().cpu())
            ce_total += float(out["loss_ce"].detach().cpu())
            dice_total += float(loss_dice.detach().cpu())
            last_rgb = rgb.detach()
            last_mask = mask.detach()
            last_out = {key: value.detach() if torch.is_tensor(value) else value for key, value in out.items()}

        eval_metrics = evaluate(model, eval_loader, cfg, device)
        scene_mious = {
            f"{scene.lower()}_miou": evaluate(model, scene_loader, cfg, device)["foreground_miou"]
            for scene, scene_loader in eval_loaders_by_scene.items()
        }
        miou = eval_metrics["foreground_miou"]
        metrics = {
            "stage": "stage3_direct",
            "epoch": epoch + 1,
            "loss": total / max(1, len(train_loader)),
            "loss_ce": ce_total / max(1, len(train_loader)),
            "loss_dice": dice_total / max(1, len(train_loader)),
            **eval_metrics,
            **scene_mious,
            "lr": optimizer.param_groups[0]["lr"],
        }
        logging.info("Direct Stage-3 epoch %d metrics %s", epoch + 1, metrics)
        append_metrics(cfg.output_dir, metrics)

        update_topk_stage_artifacts(model, cfg.stage3_dir, epoch + 1, miou, metrics, k=3)
        if last_rgb is not None and last_mask is not None and last_out is not None and (epoch + 1) % cfg.vis_every == 0:
            save_stage3_visualization(cfg.output_dir, epoch + 1, last_rgb, last_mask, last_out)

        if miou > early_stop_best + cfg.early_stop_min_delta:
            early_stop_best = miou
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= cfg.early_stop_patience:
            logging.info(
                "Direct Stage-3 early stop at epoch %d; best foreground_miou %.6f with patience=%d min_delta=%.6f",
                epoch + 1,
                early_stop_best,
                cfg.early_stop_patience,
                cfg.early_stop_min_delta,
            )
            break
    save_stage_final(model, cfg.stage3_dir)
    full_test_groups = split_groups(
        groups,
        "full_test",
        cfg.max_groups_per_scene,
        cfg.train_groups_per_scene,
        cfg.eval_groups_per_scene,
        cfg.test_groups_per_scene,
    )
    full_test_topk(model, cfg, full_test_groups, device)


if __name__ == "__main__":
    main()
