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
from graspall.data import GraspALLFrameDataset, IlluminationSequenceDataset, discover_groups, split_groups
from graspall.metrics import SegmentationMetricMeter, dice_loss
from graspall.model import GraspALLModel, LuminanceFeatureModel, StructuralFeatureModel, load_stage1, load_stage2
from graspall.training import (
    append_metrics,
    save_stage1_visualization,
    save_stage2_visualization,
    save_stage3_visualization,
    save_stage_final,
    save_stage_artifacts,
    save_stage_best,
    setup_run,
    update_topk_stage_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GraspALL in three paper-aligned stages.")
    parser.add_argument("--stage", choices=["stage1", "stage2", "stage3", "all"], required=True)
    parser.add_argument("--data-roots", nargs="+", default=None, help="Scene roots such as Data/Bed Data/Sofa.")
    parser.add_argument("--output-dir", default=str(GraspALLConfig.output_dir))
    parser.add_argument("--epochs", type=int, default=GraspALLConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=GraspALLConfig.batch_size)
    parser.add_argument("--stage1-epochs", type=int, default=GraspALLConfig.stage1_epochs)
    parser.add_argument("--stage2-epochs", type=int, default=GraspALLConfig.stage2_epochs)
    parser.add_argument("--stage3-epochs", type=int, default=GraspALLConfig.stage3_epochs)
    parser.add_argument("--stage1-batch-size", type=int, default=GraspALLConfig.stage1_batch_size)
    parser.add_argument("--stage2-batch-size", type=int, default=GraspALLConfig.stage2_batch_size)
    parser.add_argument("--stage3-batch-size", type=int, default=GraspALLConfig.stage3_batch_size)
    parser.add_argument("--image-size", type=int, default=GraspALLConfig.image_size)
    parser.add_argument("--lr", type=float, default=GraspALLConfig.lr)
    parser.add_argument("--seed", type=int, default=GraspALLConfig.seed)
    parser.add_argument("--patience", type=int, default=GraspALLConfig.early_stop_patience)
    parser.add_argument("--min-delta", type=float, default=GraspALLConfig.early_stop_min_delta)
    parser.add_argument("--device", default=GraspALLConfig.device)
    parser.add_argument("--num-workers", type=int, default=GraspALLConfig.num_workers)
    parser.add_argument("--max-groups-per-scene", type=int, default=GraspALLConfig.max_groups_per_scene)
    parser.add_argument("--train-groups-per-scene", type=int, default=GraspALLConfig.train_groups_per_scene)
    parser.add_argument("--eval-groups-per-scene", type=int, default=GraspALLConfig.eval_groups_per_scene)
    parser.add_argument("--test-groups-per-scene", type=int, default=GraspALLConfig.test_groups_per_scene)
    parser.add_argument("--base-channels", type=int, default=GraspALLConfig.base_channels)
    parser.add_argument("--encoder-levels", type=int, default=GraspALLConfig.encoder_levels)
    parser.add_argument("--lambda-plc-kmeans", type=float, default=GraspALLConfig.lambda_plc_kmeans)
    parser.add_argument("--lambda-plc-balance", type=float, default=GraspALLConfig.lambda_plc_balance)
    parser.add_argument("--lambda-plc-entropy", type=float, default=GraspALLConfig.lambda_plc_entropy)
    parser.add_argument("--lambda-plc-diversity", type=float, default=GraspALLConfig.lambda_plc_diversity)
    parser.add_argument("--lambda-edge-dice", type=float, default=GraspALLConfig.lambda_edge_dice)
    parser.add_argument("--lambda-retinex", type=float, default=GraspALLConfig.lambda_retinex)
    parser.add_argument("--oracle-routing", action="store_true", default=GraspALLConfig.oracle_routing)
    parser.add_argument("--stage1-checkpoint", choices=["root", "latest", "best"], default="best")
    parser.add_argument("--stage2-checkpoint", choices=["root", "latest", "best"], default="best")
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
    cfg.stage1_epochs = args.stage1_epochs
    cfg.stage2_epochs = args.stage2_epochs
    cfg.stage3_epochs = args.stage3_epochs
    cfg.stage1_batch_size = args.stage1_batch_size
    cfg.stage2_batch_size = args.stage2_batch_size
    cfg.stage3_batch_size = args.stage3_batch_size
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
    cfg.lambda_plc_kmeans = args.lambda_plc_kmeans
    cfg.lambda_plc_balance = args.lambda_plc_balance
    cfg.lambda_plc_entropy = args.lambda_plc_entropy
    cfg.lambda_plc_diversity = args.lambda_plc_diversity
    cfg.lambda_edge_dice = args.lambda_edge_dice
    cfg.lambda_retinex = args.lambda_retinex
    cfg.oracle_routing = args.oracle_routing
    cfg.stage1_checkpoint = args.stage1_checkpoint
    cfg.stage2_checkpoint = args.stage2_checkpoint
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


def _device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def _optimizer(model: torch.nn.Module, cfg: GraspALLConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=1e-4)


def _checkpoint_dir(stage_dir: Path, checkpoint: str) -> Path:
    return stage_dir if checkpoint == "root" else stage_dir / checkpoint


def _stage1_loss(out, cfg: GraspALLConfig) -> torch.Tensor:
    return (
        cfg.lambda_recon * out["loss_recon"]
        + cfg.lambda_sc * out["loss_sc"]
        + cfg.lambda_plc_kmeans * out["loss_plc_kmeans"]
        + cfg.lambda_plc_balance * out["loss_plc_balance"]
        + cfg.lambda_plc_entropy * out["loss_plc_entropy"]
        + cfg.lambda_plc_diversity * out["loss_plc_diversity"]
    )


@torch.no_grad()
def _evaluate_stage1(model, loader, cfg: GraspALLConfig) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "recon": 0.0, "sc": 0.0, "balance": 0.0}
    usage = torch.zeros(cfg.num_curves, device=next(model.parameters()).device)
    batches = 0
    for batch in loader:
        out = model(batch["rgb_sequence"].to(usage.device, non_blocking=True))
        totals["loss"] += float(_stage1_loss(out, cfg).cpu())
        totals["recon"] += float(out["loss_recon"].cpu())
        totals["sc"] += float(out["loss_sc"].cpu())
        totals["balance"] += float(out["loss_plc_balance"].cpu())
        usage += out["plc_usage"]
        batches += 1
    usage = usage / max(1, batches)
    positive = usage[usage > 0]
    ratio = float((usage.max() / positive.min().clamp_min(1e-8)).cpu()) if positive.numel() else 0.0
    return {
        "val_loss": totals["loss"] / max(1, batches),
        "val_loss_recon": totals["recon"] / max(1, batches),
        "val_loss_sc": totals["sc"] / max(1, batches),
        "val_loss_plc_balance": totals["balance"] / max(1, batches),
        "val_plc_usage_ratio": ratio,
        "val_plc_active_slots": float((usage > (0.01 / cfg.num_curves)).sum().cpu()),
    }


def train_stage1(cfg: GraspALLConfig, train_groups, eval_groups) -> None:
    device = _device(cfg.device)
    dataset = IlluminationSequenceDataset(train_groups, cfg.image_size)
    batch_size = getattr(cfg, "stage1_batch_size", cfg.batch_size)
    epochs = getattr(cfg, "stage1_epochs", cfg.epochs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    eval_dataset = IlluminationSequenceDataset(eval_groups or train_groups, cfg.image_size)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    model = LuminanceFeatureModel(
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
        oracle_routing=cfg.oracle_routing,
    ).to(device)
    optimizer = _optimizer(model, cfg)
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total = 0.0
        recon_total = 0.0
        sc_total = 0.0
        plc_kmeans_total = 0.0
        last_batch = None
        last_out = None
        for batch in tqdm(loader, desc=f"Stage-1 epoch {epoch + 1}/{epochs}"):
            rgb_sequence = batch["rgb_sequence"].to(device, non_blocking=True)
            out = model(rgb_sequence)
            loss = _stage1_loss(out, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if model.training:
                model.luminance_library.update_ema(out["features"].detach(), out["curve_weights"].detach())
            total += float(loss.detach().cpu())
            recon_total += float(out["loss_recon"].detach().cpu())
            sc_total += float(out["loss_sc"].detach().cpu())
            plc_kmeans_total += float(out["loss_plc_kmeans"].detach().cpu())
            last_batch = rgb_sequence.detach()
            last_out = {key: value.detach() if torch.is_tensor(value) else value for key, value in out.items()}
        avg_loss = total / max(1, len(loader))
        val_metrics = _evaluate_stage1(model, eval_loader, cfg)
        metrics = {
            "stage": "stage1",
            "epoch": epoch + 1,
            "loss": avg_loss,
            "loss_recon": recon_total / max(1, len(loader)),
            "loss_sc": sc_total / max(1, len(loader)),
            "loss_plc_kmeans": plc_kmeans_total / max(1, len(loader)),
            "lr": optimizer.param_groups[0]["lr"],
            **val_metrics,
        }
        logging.info("Stage-1 epoch %d metrics %s", epoch + 1, metrics)
        append_metrics(cfg.output_dir, metrics)
        if (epoch + 1) % cfg.save_every == 0:
            save_stage_artifacts(model, cfg.stage1_dir, epoch + 1)
        if val_metrics["val_loss"] <= best_loss:
            best_loss = val_metrics["val_loss"]
            save_stage_best(model, cfg.stage1_dir)
        if last_batch is not None and last_out is not None and (epoch + 1) % cfg.vis_every == 0:
            save_stage1_visualization(cfg.output_dir, epoch + 1, last_batch, last_out)


@torch.no_grad()
def _evaluate_stage2(model, loader, cfg: GraspALLConfig) -> dict[str, float]:
    model.eval()
    loss_total = bce_total = dice_total = tp = fp = fn = 0.0
    batches = 0
    device = next(model.parameters()).device
    for batch in loader:
        out = model(
            batch["rgb"].to(device, non_blocking=True),
            batch["depth"].to(device, non_blocking=True),
            canny_reference=batch["canny_rgb"].to(device, non_blocking=True),
            illumination_id=batch["illumination_id"].to(device, non_blocking=True),
        )
        loss = cfg.lambda_bce * out["loss_bce"] + cfg.lambda_edge_dice * out["loss_edge_dice"] + cfg.lambda_sc * out["loss_sc"]
        pred = torch.sigmoid(out["structural_logits"]) >= 0.5
        target = out["structural_target"] >= 0.5
        tp += float((pred & target).sum().cpu())
        fp += float((pred & ~target).sum().cpu())
        fn += float((~pred & target).sum().cpu())
        loss_total += float(loss.cpu())
        bce_total += float(out["loss_bce"].cpu())
        dice_total += float(out["loss_edge_dice"].cpu())
        batches += 1
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    return {
        "val_loss": loss_total / max(1, batches),
        "val_loss_bce": bce_total / max(1, batches),
        "val_loss_edge_dice": dice_total / max(1, batches),
        "val_edge_precision": precision,
        "val_edge_recall": recall,
        "val_edge_f1": 2.0 * precision * recall / max(1e-8, precision + recall),
        "val_edge_iou": tp / max(1.0, tp + fp + fn),
    }


def train_stage2(cfg: GraspALLConfig, train_groups, eval_groups) -> None:
    device = _device(cfg.device)
    stage1 = load_stage1(
        _checkpoint_dir(cfg.stage1_dir, getattr(cfg, "stage1_checkpoint", "root")),
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
        oracle_routing=cfg.oracle_routing,
    ).to(device)
    dataset = GraspALLFrameDataset(train_groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
    batch_size = getattr(cfg, "stage2_batch_size", cfg.batch_size)
    epochs = getattr(cfg, "stage2_epochs", cfg.epochs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    eval_dataset = GraspALLFrameDataset(eval_groups or train_groups, cfg.image_size, cfg.class_names, cfg.class_aliases)
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    model = StructuralFeatureModel(
        stage1.plc,
        stage1.luminance_library,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
    ).to(device)
    optimizer = _optimizer(model, cfg)
    best_score = -float("inf")

    for epoch in range(epochs):
        model.train()
        total = 0.0
        bce_total = 0.0
        sc_total = 0.0
        last_rgb = None
        last_depth = None
        last_out = None
        for batch in tqdm(loader, desc=f"Stage-2 epoch {epoch + 1}/{epochs}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            depth = batch["depth"].to(device, non_blocking=True)
            canny_rgb = batch["canny_rgb"].to(device, non_blocking=True)
            illum_id = batch["illumination_id"].to(device, non_blocking=True)
            out = model(rgb, depth, canny_reference=canny_rgb, illumination_id=illum_id)
            loss = cfg.lambda_bce * out["loss_bce"] + cfg.lambda_edge_dice * out["loss_edge_dice"] + cfg.lambda_sc * out["loss_sc"]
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
        val_metrics = _evaluate_stage2(model, eval_loader, cfg)
        metrics = {
            "stage": "stage2",
            "epoch": epoch + 1,
            "loss": avg_loss,
            "loss_bce": bce_total / max(1, len(loader)),
            "loss_sc": sc_total / max(1, len(loader)),
            "lr": optimizer.param_groups[0]["lr"],
            **val_metrics,
        }
        logging.info("Stage-2 epoch %d metrics %s", epoch + 1, metrics)
        append_metrics(cfg.output_dir, metrics)
        if (epoch + 1) % cfg.save_every == 0:
            save_stage_artifacts(model, cfg.stage2_dir, epoch + 1)
        if val_metrics["val_edge_f1"] >= best_score:
            best_score = val_metrics["val_edge_f1"]
            save_stage_best(model, cfg.stage2_dir)
        if last_rgb is not None and last_depth is not None and last_out is not None and (epoch + 1) % cfg.vis_every == 0:
            save_stage2_visualization(cfg.output_dir, epoch + 1, last_rgb, last_depth, last_out)


def _frame_loader(groups, cfg: GraspALLConfig, device: torch.device, shuffle: bool = False) -> DataLoader:
    return DataLoader(
        GraspALLFrameDataset(groups, cfg.image_size, cfg.class_names, cfg.class_aliases),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )


def _evaluate_stage3_groups(model: GraspALLModel, groups, cfg: GraspALLConfig, device: torch.device) -> tuple[dict[str, float], int]:
    loader = _frame_loader(groups, cfg, device, shuffle=False)
    metrics = evaluate_stage3(model, loader, cfg, device)
    for scene in sorted({group.scene for group in groups}):
        scene_groups = [group for group in groups if group.scene == scene]
        scene_loader = _frame_loader(scene_groups, cfg, device, shuffle=False)
        metrics[f"{scene.lower()}_miou"] = evaluate_stage3(model, scene_loader, cfg, device)["foreground_miou"]
    return metrics, len(loader.dataset)


def _full_test_stage3_topk(model: GraspALLModel, cfg: GraspALLConfig, full_test_groups, device: torch.device) -> None:
    meta_path = cfg.stage3_dir / "top3.json"
    if not meta_path.exists():
        logging.warning("Skip full-test evaluation because no Stage-3 top3 metadata exists: %s", meta_path)
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    results = []
    for entry in meta.get("checkpoints", []):
        directory = entry["directory"]
        ckpt_path = cfg.stage3_dir / directory / "stage3_model.pt"
        if not ckpt_path.exists():
            logging.warning("Skip missing Stage-3 checkpoint: %s", ckpt_path)
            continue
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        metrics, frame_count = _evaluate_stage3_groups(model, full_test_groups, cfg, device)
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
                "stage": f"stage3_full_test_{directory}",
                "epoch": int(entry["epoch"]),
                **metrics,
            },
        )
        logging.info("Stage-3 %s full-test metrics %s", directory, metrics)
    output = cfg.stage3_dir / "full_test_top3.json"
    output.write_text(json.dumps({"split": "full_test", "checkpoints": results}, indent=2, sort_keys=True), encoding="utf-8")


def train_stage3(cfg: GraspALLConfig, train_groups, eval_groups, full_test_groups) -> None:
    device = _device(cfg.device)
    stage1 = load_stage1(
        _checkpoint_dir(cfg.stage1_dir, getattr(cfg, "stage1_checkpoint", "root")),
        num_curves=cfg.num_curves,
        curve_nodes=cfg.curve_nodes,
        temperature=cfg.plc_temperature,
        base_channels=cfg.base_channels,
        encoder_levels=cfg.encoder_levels,
        library_alpha=cfg.library_alpha,
    ).to(device)
    stage2 = load_stage2(
        _checkpoint_dir(cfg.stage2_dir, getattr(cfg, "stage2_checkpoint", "root")),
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

    eval_groups_by_scene = {
        scene: [group for group in eval_groups if group.scene == scene]
        for scene in sorted({group.scene for group in eval_groups})
    }
    batch_size = getattr(cfg, "stage3_batch_size", cfg.batch_size)
    epochs = getattr(cfg, "stage3_epochs", cfg.epochs)
    train_loader = DataLoader(
        GraspALLFrameDataset(train_groups, cfg.image_size, cfg.class_names, cfg.class_aliases),
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    eval_loader = _frame_loader(eval_groups, cfg, device, shuffle=False)
    eval_loaders_by_scene = {
        scene: _frame_loader(groups, cfg, device, shuffle=False)
        for scene, groups in eval_groups_by_scene.items()
    }
    optimizer = _optimizer(model, cfg)
    early_stop_best = -float("inf")
    bad_epochs = 0

    for epoch in range(epochs):
        model.train()
        total = 0.0
        ce_total = 0.0
        dice_total = 0.0
        last_rgb = None
        last_mask = None
        last_out = None
        for batch in tqdm(train_loader, desc=f"Stage-3 epoch {epoch + 1}/{epochs}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            out = model(rgb, mask=mask)
            loss_dice = dice_loss(out["logits"], mask)
            loss = cfg.lambda_seg * out["loss_ce"] + cfg.lambda_dice * loss_dice + cfg.lambda_retinex * out.get("loss_retinex", 0.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
            ce_total += float(out["loss_ce"].detach().cpu())
            dice_total += float(loss_dice.detach().cpu())
            last_rgb = rgb.detach()
            last_mask = mask.detach()
            last_out = {key: value.detach() if torch.is_tensor(value) else value for key, value in out.items()}
        eval_metrics = evaluate_stage3(model, eval_loader, cfg, device)
        scene_mious = {
            f"{scene.lower()}_miou": evaluate_stage3(model, scene_loader, cfg, device)["foreground_miou"]
            for scene, scene_loader in eval_loaders_by_scene.items()
        }
        model_eval_metrics = {f"model_{key}": value for key, value in eval_metrics.items()}
        model_scene_mious = {f"model_{key}": value for key, value in scene_mious.items()}
        miou = eval_metrics["foreground_miou"]
        metrics = {
            "stage": "stage3",
            "epoch": epoch + 1,
            "loss": total / max(1, len(train_loader)),
            "loss_ce": ce_total / max(1, len(train_loader)),
            "loss_dice": dice_total / max(1, len(train_loader)),
            **eval_metrics,
            **scene_mious,
            **model_eval_metrics,
            **model_scene_mious,
            "lr": optimizer.param_groups[0]["lr"],
        }
        logging.info("Stage-3 epoch %d metrics %s", epoch + 1, metrics)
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
                "Stage-3 early stop at epoch %d; best foreground_miou %.6f with patience=%d min_delta=%.6f",
                epoch + 1,
                early_stop_best,
                cfg.early_stop_patience,
                cfg.early_stop_min_delta,
            )
            break
    save_stage_final(model, cfg.stage3_dir)
    _full_test_stage3_topk(model, cfg, full_test_groups, device)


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
    full_test_groups = split_groups(
        groups,
        "full_test",
        cfg.max_groups_per_scene,
        cfg.train_groups_per_scene,
        cfg.eval_groups_per_scene,
        cfg.test_groups_per_scene,
    )
    logging.info(
        "Discovered %d complete groups; train=%d groups eval=%d groups test=%d groups full_test=%d groups",
        len(groups),
        len(train_groups),
        len(eval_groups),
        len(test_groups),
        len(full_test_groups),
    )

    if args.stage in {"stage1", "all"}:
        train_stage1(cfg, train_groups, eval_groups)
        if args.stage == "all":
            cfg.stage1_checkpoint = "best"
    if args.stage in {"stage2", "all"}:
        train_stage2(cfg, train_groups, eval_groups)
        if args.stage == "all":
            cfg.stage2_checkpoint = "best"
    if args.stage in {"stage3", "all"}:
        train_stage3(cfg, train_groups, eval_groups, full_test_groups)


if __name__ == "__main__":
    main()
