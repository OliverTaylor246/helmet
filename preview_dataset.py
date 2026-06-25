#!/usr/bin/env python3
"""Create a labeled contact sheet for the SFCHD helmet dataset."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml


COLORS = {
    "person": (80, 180, 255),
    "helmet": (60, 220, 80),
    "head": (50, 80, 255),
    "self_clothes": (220, 170, 60),
    "safety_clothes": (180, 80, 220),
    "blur_head": (120, 120, 120),
    "blur_clothes": (160, 160, 160),
}


def load_data_yaml(path: Path) -> tuple[Path, dict[int, str], dict[str, Path]]:
    data = yaml.safe_load(path.read_text())
    root = Path(data["path"])
    names = {int(k): str(v) for k, v in data["names"].items()}
    splits = {}
    for split in ("train", "val", "test"):
        split_path = Path(data.get(split, f"{split}.txt"))
        if not split_path.is_absolute():
            split_path = root / split_path
        splits[split] = split_path
    return root, names, splits


def image_paths(split_file: Path) -> list[Path]:
    return [Path(line.strip()) for line in split_file.read_text().splitlines() if line.strip()]


def label_path(root: Path, image_path: Path) -> Path:
    return root / "labels" / f"{image_path.stem}.txt"


def draw_labels(image, labels_file: Path, names: dict[int, str]) -> None:
    height, width = image.shape[:2]
    if not labels_file.exists():
        return

    for line in labels_file.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        x_center, y_center, box_w, box_h = (float(value) for value in parts[1:])
        x1 = int((x_center - box_w / 2) * width)
        y1 = int((y_center - box_h / 2) * height)
        x2 = int((x_center + box_w / 2) * width)
        y2 = int((y_center + box_h / 2) * height)
        label = names.get(cls_id, str(cls_id))
        color = COLORS.get(label, (255, 255, 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)


def make_tile(image_path: Path, root: Path, names: dict[int, str], size: int) -> tuple[object, int]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    draw_labels(image, label_path(root, image_path), names)
    original_h, original_w = image.shape[:2]
    scale = min(size / original_w, size / original_h)
    new_w = max(1, int(original_w * scale))
    new_h = max(1, int(original_h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    tile = 255 * (resized[:1, :1] * 0 + 1)
    tile = cv2.copyMakeBorder(
        resized,
        0,
        size - new_h,
        0,
        size - new_w,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )
    cv2.putText(tile, image_path.name[:34], (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1)
    return tile, len(label_path(root, image_path).read_text().splitlines()) if label_path(root, image_path).exists() else 0


def create_contact_sheet(args: argparse.Namespace) -> None:
    data_yaml = Path(args.data)
    root, names, splits = load_data_yaml(data_yaml)
    paths = image_paths(splits[args.split])
    if args.seed is not None:
        random.seed(args.seed)
    sample = random.sample(paths, min(args.count, len(paths)))

    tiles = []
    label_count = 0
    for image_path in sample:
        tile, count = make_tile(image_path, root, names, args.tile_size)
        tiles.append(tile)
        label_count += count

    rows = []
    for row_start in range(0, len(tiles), args.cols):
        row_tiles = tiles[row_start : row_start + args.cols]
        while len(row_tiles) < args.cols:
            row_tiles.append(0 * tiles[0])
        rows.append(cv2.hconcat(row_tiles))
    sheet = cv2.vconcat(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError(f"Could not write preview: {output}")

    print(f"wrote {output}")
    print(f"images={len(sample)} labels={label_count} split={args.split}")
    print("classes=" + ", ".join(f"{k}:{v}" for k, v in names.items()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a dataset contact sheet with YOLO boxes.")
    parser.add_argument("--data", default="datasets/SFCHD/data.yaml")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--tile-size", type=int, default=360)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="dataset_preview.jpg")
    return parser.parse_args()


if __name__ == "__main__":
    create_contact_sheet(parse_args())
