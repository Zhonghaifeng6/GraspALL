#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np


DEFAULT_CLASSES = (
    "background",
    "hat",
    "scarf",
    "sock",
    "tie",
    "top",
    "trousers",
    "underpants",
    "glove",
)

DEFAULT_ALIASES = {
    "background": "background",
    "unlabelled": "background",
    "unlabeled": "background",
    "socks": "sock",
    "sock": "sock",
    "brief": "underpants",
    "underpants": "underpants",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert per-frame colored masks and JSON color mappings into class-index label PNGs."
    )
    parser.add_argument("--scene-root", required=True, help="Scene root, for example /home/.../Data/Bed.")
    parser.add_argument("--rgb-dir-name", default="RGB", help="RGB image folder name.")
    parser.add_argument("--depth-dir-name", default="Depth", help="Depth image folder name.")
    parser.add_argument("--mask-dir-name", default="Mask", help="Input colored mask folder name.")
    parser.add_argument("--json-dir-name", default="Json", help="Input JSON folder name.")
    parser.add_argument("--output-dir-name", default="Label", help="Output class-index label folder name.")
    parser.add_argument("--illumination-count", type=int, default=12, help="Required consecutive illumination IDs.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output labels.")
    parser.add_argument("--clean-output", action="store_true", help="Remove existing output labels before conversion.")
    return parser.parse_args()


def class_mapping() -> Dict[str, int]:
    mapping = {name: idx for idx, name in enumerate(DEFAULT_CLASSES)}
    for src, dst in DEFAULT_ALIASES.items():
        mapping[src] = mapping.get(dst, 0)
    return mapping


def load_json_mapping(path: Path) -> Dict[Tuple[int, int, int, int], str]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    mapping = {}
    for key, value in raw.items():
        try:
            rgba = tuple(int(v) for v in ast.literal_eval(key))
        except (ValueError, SyntaxError):
            continue
        if len(rgba) != 4:
            continue
        mapping[rgba] = str(value.get("class", "background")).strip().lower()
    return mapping


def has_valid_json_mapping(path: Path) -> bool:
    try:
        load_json_mapping(path)
    except (OSError, json.JSONDecodeError):
        return False
    return True


def convert_one(mask_path: Path, json_path: Path, output_path: Path, name_to_id: Dict[str, int]) -> None:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Unable to read mask: {mask_path}")

    if mask.ndim == 2:
        rgba_mask = np.repeat(mask[..., None], 4, axis=2)
        rgba_mask[..., 3] = 255
    elif mask.shape[2] == 3:
        rgba_mask = np.empty((*mask.shape[:2], 4), dtype=np.uint8)
        rgba_mask[..., :3] = mask[..., ::-1]
        rgba_mask[..., 3] = 255
    elif mask.shape[2] == 4:
        rgba_mask = mask[..., [2, 1, 0, 3]]
    else:
        raise ValueError(f"Unsupported mask shape {mask.shape} for {mask_path}")

    label = np.zeros(rgba_mask.shape[:2], dtype=np.uint8)

    for rgba, class_name in load_json_mapping(json_path).items():
        class_id = name_to_id.get(class_name, 0)
        color = np.array(rgba, dtype=np.uint8).reshape(1, 1, 4)
        label[np.all(rgba_mask == color, axis=-1)] = class_id

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), label):
        raise RuntimeError(f"Unable to write label: {output_path}")


def parse_label_name(path: Path) -> Tuple[int, int] | None:
    parts = path.stem.split("_")
    if len(parts) != 3 or parts[0] != "label":
        return None
    try:
        return int(parts[1]), int(parts[2])
    except ValueError:
        return None


def main() -> None:
    args = parse_args()
    scene_root = Path(args.scene_root)
    rgb_dir = scene_root / args.rgb_dir_name
    depth_dir = scene_root / args.depth_dir_name
    mask_dir = scene_root / args.mask_dir_name
    json_dir = scene_root / args.json_dir_name
    output_dir = scene_root / args.output_dir_name

    if not rgb_dir.exists():
        raise FileNotFoundError(f"RGB directory not found: {rgb_dir}")
    if not depth_dir.exists():
        raise FileNotFoundError(f"Depth directory not found: {depth_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
    if not json_dir.exists():
        raise FileNotFoundError(f"JSON directory not found: {json_dir}")
    if args.clean_output and output_dir.exists():
        for old_label in output_dir.glob("label_*_*.png"):
            old_label.unlink()

    name_to_id = class_mapping()
    converted = 0
    skipped = 0
    missing_modalities = 0
    invalid_json = 0
    incomplete = 0

    required = set(range(1, args.illumination_count + 1))
    by_group = {}
    for rgb_path in sorted(rgb_dir.glob("rgb_*_*.png")):
        parsed = parse_label_name(Path(f"label{rgb_path.stem.removeprefix('rgb')}"))
        if parsed is None:
            continue
        illumination_id, group_id = parsed
        if illumination_id not in required:
            continue
        suffix = f"{illumination_id}_{group_id}"
        mask_path = mask_dir / f"label_{suffix}.png"
        json_path = json_dir / f"json_{suffix}.json"
        depth_path = depth_dir / f"depth_{suffix}.png"
        if mask_path.exists() and json_path.exists() and depth_path.exists():
            if not has_valid_json_mapping(json_path):
                invalid_json += 1
                continue
            by_group.setdefault(group_id, {})[illumination_id] = (mask_path, json_path)
        else:
            missing_modalities += 1

    for group_id, frames in sorted(by_group.items()):
        if set(frames) != required:
            incomplete += 1
            missing_modalities += len(required - set(frames))
            continue
        for illumination_id in range(1, args.illumination_count + 1):
            mask_path, json_path = frames[illumination_id]
            output_path = output_dir / mask_path.name
            if output_path.exists() and not args.overwrite:
                skipped += 1
                continue
            convert_one(mask_path, json_path, output_path, name_to_id)
            converted += 1

    print(
        f"converted={converted} skipped={skipped} incomplete_groups={incomplete} missing_required_modalities={missing_modalities} "
        f"invalid_json={invalid_json} "
        f"output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()
