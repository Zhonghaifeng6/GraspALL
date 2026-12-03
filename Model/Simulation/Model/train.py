from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from graspall.config import GraspALLConfig
from graspall.data import GraspALLFrameDataset, IlluminationSequenceDataset, discover_groups, split_groups
from graspall.metrics import SegmentationMetricMeter, dice_loss
from graspall.model import GraspALLModel, LuminanceFeatureModel, StructuralFeatureModel, load_stage1, load_stage2
from graspall.training import (
    append_metrics,
    save_stage1_visualization,
    save_stage2_visualization,
    save_stage3_visualization,
    save_stage_artifacts,
    save_stage_best,
    setup_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GraspALL in three paper-aligned stages.")
    parser.add_argument("--stage", choices=["stage1", "stage2", "stage3", "all"], required=True)
    parser.add_argument("--data-roots", nargs="+", default=None, help="Scene roots such as Data/Bed Data/Sofa.")
    parser.add_argument("--output-dir", default=str(GraspALLConfig.output_dir))
    parser.add_argument("--epochs", type=int, default=GraspALLConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=GraspALLConfig.batch_size)
    parser.add_argument("--image-size", type=int, default=GraspALLConfig.image_size)
    parser.add_argument("--lr", type=float, default=GraspALLConfig.lr)
    parser.add_argument("--device", default=GraspALLConfig.device)
    parser.add_argument("--num-workers", type=int, default=GraspALLConfig.num_workers)
    parser.add_argument("--train-groups-per-scene", type=int, default=GraspALLConfig.train_groups_per_scene)
    parser.add_argument("--test-groups-per-scene", type=int, default=GraspALLConfig.test_groups_per_scene)
    parser.add_argument("--base-channels", type=int, default=GraspALLConfig.base_channels)
    parser.add_argument("--encoder-levels", type=int, default=GraspALLConfig.encoder_levels)
    parser.add_argument("--save-every", type=int, default=1, help="Save epoch artifacts every N epochs.")
    parser.add_argument("--vis-every", type=int, default=1, help="Save visualization panels every N epochs.")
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
    cfg.device = args.device
    cfg.num_workers = args.num_workers
    cfg.train_groups_per_scene = args.train_groups_per_scene
    cfg.test_groups_per_scene = args.test_groups_per_scene
    cfg.base_channels = args.base_channels
    cfg.encoder_levels = args.encoder_levels
    cfg.save_every = args.save_every
    cfg.vis_every = args.vis_every
    cfg.ensure_output()
    return cfg


def _device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def _optimizer(model: torch.nn.Module, cfg: GraspALLConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=1e-4)


def train_stage1(cfg: GraspALLConfig, train_groups) -> None:
    device = _device(cfg.device)
    dataset = IlluminationSequenceDataset(train_groups, cfg.image_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    model = LuminanceFeatureModel(
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
    ).to(device)
    optimizer = _optimizer(model, cfg)
    best_loss = float("inf")

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        recon_total = 0.0
        sc_total = 0.0
        last_batch = None
        last_out = None
        for batch in tqdm(loader, desc=f"Stage-1 epoch {epoch + 1}/{cfg.epochs}"):
            rgb_sequence = batch["rgb_sequence"].to(device, non_blocking=True)
            out = model(rgb_sequence)
            loss = cfg.lambda_recon * out["loss_recon"] + cfg.lambda_sc * out["loss_sc"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if model.training:
                model.luminance_library.update_ema(out["features"].detach(), out["curve_weights"].detach())
            total += float(loss.detach().cpu())
            recon_total += float(out["loss_recon"].detach().cpu())
            sc_total += float(out["loss_sc"].detach().cpu())
            last_batch = rgb_sequence.detach()
            last_out = {key: value.detach() if torch.is_tensor(value) else value for key, value in out.items()}
        avg_loss = total / max(1, len(loader))
        metrics = {
            "stage": "stage1",
            "epoch": epoch + 1,
            "loss": avg_loss,
            "loss_recon": recon_total / max(1, len(loader)),
            "loss_sc": sc_total / max(1, len(loader)),
            "lr": optimizer.param_groups[0]["lr"],
        }
        logging.info("Stage-1 epoch %d metrics %s", epoch + 1, metrics)
        append_metrics(cfg.output_dir, metrics)
        if (epoch + 1) % cfg.save_every == 0:
            save_stage_artifacts(model, cfg.stage1_dir, epoch + 1)
        if avg_loss <= best_loss:
            best_loss = avg_loss
            save_stage_best(model, cfg.stage1_dir)
        if last_batch is not None and last_out is not None and (epoch + 1) % cfg.vis_every == 0:
            save_stage1_visualization(cfg.output_dir, epoch + 1, last_batch, last_out)


def train_stage2(cfg: GraspALLConfig, train_groups) -> None:
    device = _device(cfg.device)
    stage1 = load_stage1(
        cfg.stage1_dir,
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
    ).to(device)
    dataset = GraspALLFrameDataset(train_groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    model = StructuralFeatureModel(
        stage1.plc,
        stage1.luminance_library,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
    ).to(device)
    optimizer = _optimizer(model, cfg)
    best_loss = float("inf")

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        bce_total = 0.0
        sc_total = 0.0
        last_rgb = None
        last_depth = None
        last_out = None
        for batch in tqdm(loader, desc=f"Stage-2 epoch {epoch + 1}/{cfg.epochs}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            canny_rgb = batch["canny_rgb"].to(device, non_blocking=True)
            out = model(rgb, depth, canny_reference=canny_rgb)
            loss = cfg.lambda_bce * out["loss_bce"] + cfg.lambda_sc * out["loss_sc"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if model.training:
                model.structural_library.update_ema(out["structural_feature"].detach(), out["curve_weights"].detach())
            total += float(loss.detach().cpu())
            bce_total += float(out["loss_bce"].detach().cpu())
            sc_total += float(out["loss_sc"].detach().cpu())
            last_rgb = rgb.detach()
            last_depth = depth.detach()
            last_out = {key: value.detach() if torch.is_tensor(value) else value for key, value in out.items()}
        avg_loss = total / max(1, len(loader))
        metrics = {
            "stage": "stage2",
            "epoch": epoch + 1,
            "loss": avg_loss,
            "loss_bce": bce_total / max(1, len(loader)),
            "loss_sc": sc_total / max(1, len(loader)),
            "lr": optimizer.param_groups[0]["lr"],
        }
        logging.info("Stage-2 epoch %d metrics %s", epoch + 1, metrics)
        append_metrics(cfg.output_dir, metrics)
        if (epoch + 1) % cfg.save_every == 0:
            save_stage_artifacts(model, cfg.stage2_dir, epoch + 1)
        if avg_loss <= best_loss:
            best_loss = avg_loss
            save_stage_best(model, cfg.stage2_dir)
        if last_rgb is not None and last_depth is not None and last_out is not None and (epoch + 1) % cfg.vis_every == 0:
            save_stage2_visualization(cfg.output_dir, epoch + 1, last_rgb, last_depth, last_out)


def train_stage3(cfg: GraspALLConfig, train_groups, test_groups) -> None:
    device = _device(cfg.device)
    stage1 = load_stage1(
        cfg.stage1_dir,
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
    ).to(device)
    stage2 = load_stage2(cfg.stage2_dir, stage1, base_channels=cfg.base_channels, encoder_levels=cfg.encoder_levels).to(device)
    model = GraspALLModel(
        stage1.plc,
        stage1.luminance_library,
        stage2.structural_library,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
    ).to(device)

    train_data = GraspALLFrameDataset(train_groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
    test_data = GraspALLFrameDataset(test_groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
    test_groups_by_scene = {
        scene: [group for group in test_groups if group.scene == scene]
        for scene in sorted({group.scene for group in test_groups})
    }
    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    test_loaders_by_scene = {
        scene: DataLoader(
            GraspALLFrameDataset(groups, cfg.image_size, cfg.class_names, cfg.class_aliases),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
        )
        for scene, groups in test_groups_by_scene.items()
    }
    optimizer = _optimizer(model, cfg)
    best_miou = 0.0

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        ce_total = 0.0
        dice_total = 0.0
        last_rgb = None
        last_mask = None
        last_out = None
        for batch in tqdm(train_loader, desc=f"Stage-3 epoch {epoch + 1}/{cfg.epochs}"):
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
        eval_metrics = evaluate_stage3(model, test_loader, cfg, device)
        scene_mious = {
            f"{scene.lower()}_miou": evaluate_stage3(model, scene_loader, cfg, device)["foreground_miou"]
            for scene, scene_loader in test_loaders_by_scene.items()
        }
        miou = eval_metrics["foreground_miou"]
        metrics = {
            "stage": "stage3",
            "epoch": epoch + 1,
            "loss": total / max(1, len(train_loader)),
            "loss_ce": ce_total / max(1, len(train_loader)),
            "loss_dice": dice_total / max(1, len(train_loader)),
            **eval_metrics,
            **scene_mious,
            "lr": optimizer.param_groups[0]["lr"],
        }
        logging.info("Stage-3 epoch %d metrics %s", epoch + 1, metrics)
        append_metrics(cfg.output_dir, metrics)
        if (epoch + 1) % cfg.save_every == 0:
            save_stage_artifacts(model, cfg.stage3_dir, epoch + 1)
        if miou >= best_miou:
            best_miou = miou
            save_stage_best(model, cfg.stage3_dir)
        if last_rgb is not None and last_mask is not None and last_out is not None and (epoch + 1) % cfg.vis_every == 0:
            save_stage3_visualization(cfg.output_dir, epoch + 1, last_rgb, last_mask, last_out)


@torch.no_grad()
def evaluate_stage3(model: GraspALLModel, loader: DataLoader, cfg: GraspALLConfig, device: torch.device) -> dict[str, float]:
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
    cfg = make_config(args)
    setup_run(cfg.output_dir, cfg)
    groups = discover_groups(cfg.data_roots, cfg.illumination_count)
    train_groups = split_groups(groups, "train", cfg.train_groups_per_scene, cfg.test_groups_per_scene)
    test_groups = split_groups(groups, "test", cfg.train_groups_per_scene, cfg.test_groups_per_scene)
    logging.info("Discovered %d complete groups; train=%d groups test=%d groups", len(groups), len(train_groups), len(test_groups))

    if args.stage in {"stage1", "all"}:
        train_stage1(cfg, train_groups)
    if args.stage in {"stage2", "all"}:
        train_stage2(cfg, train_groups)
    if args.stage in {"stage3", "all"}:
        train_stage3(cfg, train_groups, test_groups)


if __name__ == "__main__":
    main()
