from __future__ import annotations

import csv
import json
import logging
import shutil
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import torch

try:
    from PIL import Image, ImageDraw
except ImportError as exc:
    raise ImportError("Pillow is required for GraspALL training visualization.") from exc


CLASS_COLORS = np.array(
    [
        [0, 0, 0],
        [230, 65, 85],
        [60, 150, 230],
        [80, 190, 120],
        [235, 180, 70],
        [155, 95, 210],
        [60, 200, 210],
        [225, 120, 65],
        [180, 180, 185],
    ],
    dtype=np.uint8,
)

METRIC_COLUMNS = (
    "stage",
    "epoch",
    "loss",
    "loss_recon",
    "loss_bce",
    "loss_ce",
    "loss_dice",
    "loss_sc",
    "loss_plc_kmeans",
    "miou",
    "pixel_accuracy",
    "foreground_pixel_accuracy",
    "mean_pixel_accuracy_no_background",
    "foreground_miou",
    "overall_miou",
    "bed_miou",
    "sofa_miou",
    "lr",
)


def setup_run(output_dir: Path, cfg) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "visualizations").mkdir(parents=True, exist_ok=True)
    _setup_logging(output_dir / "train.log")
    save_config(cfg, output_dir / "config.json")


def _setup_logging(log_path: Path) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(stream)
    root.addHandler(file_handler)


def save_config(cfg, path: Path) -> None:
    if is_dataclass(cfg):
        raw = asdict(cfg)
    else:
        raw = dict(vars(cfg))
    serializable = _json_ready(raw)
    path.write_text(json.dumps(serializable, indent=2, sort_keys=True), encoding="utf-8")


def _json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    return value


def append_metrics(output_dir: Path, row: Mapping[str, object]) -> None:
    path = output_dir / "metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    extra_keys = [key for key in row.keys() if key not in METRIC_COLUMNS]
    fieldnames = list(METRIC_COLUMNS)
    rows = []
    exists = path.exists()
    if exists:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                for key in reader.fieldnames:
                    if key not in fieldnames:
                        fieldnames.append(key)
                rows = list(reader)
    for key in extra_keys:
        if key not in fieldnames:
            fieldnames.append(key)
    rows.append({key: row.get(key, "") for key in fieldnames})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in rows:
            writer.writerow({key: item.get(key, "") for key in fieldnames})


def save_stage_artifacts(model, stage_dir: Path, epoch: int) -> None:
    latest_dir = stage_dir / "latest"
    epoch_dir = stage_dir / "epochs" / f"epoch_{epoch:03d}"
    model.save_artifacts(stage_dir)
    model.save_artifacts(latest_dir)
    model.save_artifacts(epoch_dir)


def save_stage_best(model, stage_dir: Path) -> None:
    model.save_artifacts(stage_dir / "best")


def save_stage_final(model, stage_dir: Path) -> None:
    model.save_artifacts(stage_dir / "final")


def update_topk_stage_artifacts(model, stage_dir: Path, epoch: int, score: float, metrics: Mapping[str, object], k: int = 3) -> None:
    """Keep only top-k checkpoints ranked by validation score."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    meta_path = stage_dir / "top3.json"
    if meta_path.exists():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        entries = list(payload.get("checkpoints", []))
    else:
        entries = []

    score = float(score)
    if len(entries) >= k and score <= min(float(item["score"]) for item in entries):
        return

    timestamp = f"{int(time.time())}_{epoch}"
    candidate_tmp = stage_dir / f".candidate_epoch_{epoch:03d}_{timestamp}"
    model.save_artifacts(candidate_tmp)

    old_temps = {}
    for entry in entries:
        directory = entry.get("directory")
        if not directory:
            continue
        src = stage_dir / directory
        if not src.exists():
            continue
        tmp = stage_dir / f".{directory}_{timestamp}"
        shutil.move(str(src), str(tmp))
        old_temps[directory] = tmp

    candidates = [
        {
            "epoch": int(epoch),
            "score": score,
            "metrics": _json_ready(dict(metrics)),
            "source": "__candidate__",
        }
    ]
    for entry in entries:
        item = dict(entry)
        item["source"] = item.get("directory")
        candidates.append(item)
    selected = sorted(candidates, key=lambda item: float(item["score"]), reverse=True)[:k]

    checkpoint_entries = []
    used_sources = set()
    for rank, entry in enumerate(selected, start=1):
        target_name = f"top{rank}"
        target = stage_dir / target_name
        source = entry.get("source")
        if source == "__candidate__":
            shutil.move(str(candidate_tmp), str(target))
            used_sources.add("__candidate__")
        else:
            tmp = old_temps.get(str(source))
            if tmp and tmp.exists():
                shutil.move(str(tmp), str(target))
                used_sources.add(str(source))
            else:
                continue
        checkpoint_entries.append(
            {
                "rank": rank,
                "directory": target_name,
                "epoch": int(entry["epoch"]),
                "score": float(entry["score"]),
                "metrics": entry.get("metrics", {}),
            }
        )

    if "__candidate__" not in used_sources and candidate_tmp.exists():
        shutil.rmtree(candidate_tmp)
    for source, tmp in old_temps.items():
        if source not in used_sources and tmp.exists():
            shutil.rmtree(tmp)

    meta_path.write_text(json.dumps({"metric": "foreground_miou", "checkpoints": checkpoint_entries}, indent=2, sort_keys=True), encoding="utf-8")


@torch.no_grad()
def save_stage1_visualization(output_dir: Path, epoch: int, rgb_sequence: torch.Tensor, out: Mapping[str, torch.Tensor]) -> None:
    rgb = rgb_sequence.detach().cpu()
    reconstruction = out["reconstruction"].detach().cpu()
    reference = out["reference"].detach().cpu()
    panels = [
        ("input", tensor_to_image(rgb[0, 0])),
        ("reconstruction", tensor_to_image(reconstruction[0])),
        ("reference", tensor_to_image(reference[0])),
    ]
    save_panel_grid(panels, output_dir / "visualizations" / "stage1" / f"epoch_{epoch:03d}.png")


@torch.no_grad()
def save_stage2_visualization(output_dir: Path, epoch: int, rgb: torch.Tensor, depth: torch.Tensor, out: Mapping[str, torch.Tensor]) -> None:
    panels = [
        ("rgb", tensor_to_image(rgb.detach().cpu()[0])),
        ("depth", tensor_to_image(depth.detach().cpu()[0].repeat(3, 1, 1))),
        ("target", tensor_to_image(out["structural_target"].detach().cpu()[0].repeat(3, 1, 1))),
        ("prediction", tensor_to_image(torch.sigmoid(out["structural_logits"].detach().cpu()[0]).repeat(3, 1, 1))),
    ]
    save_panel_grid(panels, output_dir / "visualizations" / "stage2" / f"epoch_{epoch:03d}.png")


@torch.no_grad()
def save_stage3_visualization(output_dir: Path, epoch: int, rgb: torch.Tensor, mask: torch.Tensor, out: Mapping[str, torch.Tensor]) -> None:
    prediction = out["prediction"].detach().cpu()[0]
    panels = [
        ("rgb", tensor_to_image(rgb.detach().cpu()[0])),
        ("target", colorize_mask(mask.detach().cpu()[0])),
        ("prediction", colorize_mask(prediction)),
    ]
    if "illumination" in out:
        panels.append(("illumination", tensor_to_image(out["illumination"].detach().cpu()[0])))
    if "structure" in out:
        panels.append(("structure", tensor_to_image(out["structure"].detach().cpu()[0].repeat(3, 1, 1))))
    save_panel_grid(panels, output_dir / "visualizations" / "stage3" / f"epoch_{epoch:03d}.png")


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    x = tensor.detach().float().cpu()
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.size(0) == 1:
        x = x.repeat(3, 1, 1)
    x = x[:3].clamp(0.0, 1.0)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def colorize_mask(mask: torch.Tensor, colors: np.ndarray = CLASS_COLORS) -> Image.Image:
    m = mask.detach().cpu().long().numpy()
    out = colors[np.clip(m, 0, len(colors) - 1)]
    return Image.fromarray(out.astype(np.uint8), mode="RGB")


def save_panel_grid(panels: Sequence[tuple[str, Image.Image]], path: Path) -> None:
    if not panels:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    label_h = 22
    padding = 8
    images = [(label, image.convert("RGB")) for label, image in panels]
    h = max(image.height for _, image in images)
    w = sum(image.width for _, image in images) + padding * (len(images) - 1)
    canvas = Image.new("RGB", (w, h + label_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for label, image in images:
        canvas.paste(image, (x, label_h))
        draw.text((x + 4, 4), label, fill=(0, 0, 0))
        x += image.width + padding
    canvas.save(path)


def mean_dict(values: Iterable[Dict[str, float]]) -> Dict[str, float]:
    values = list(values)
    if not values:
        return {}
    keys = sorted({key for item in values for key in item})
    return {key: float(sum(item.get(key, 0.0) for item in values) / len(values)) for key in keys}
