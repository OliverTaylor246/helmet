#!/usr/bin/env python3
"""Train a YOLO helmet detector on the local SFCHD split."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO helmet/no-helmet detector.")
    parser.add_argument("--data", default="data.sfchd.helmet.yaml", help="YOLO dataset YAML")
    parser.add_argument("--model", default="models/yolo11n.pt", help="Base model or checkpoint")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps", help="Use mps on Apple Silicon, cpu as fallback")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction for smoke tests")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="sfchd-yolo11n")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def resolve_path(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str((Path.cwd() / candidate).resolve())


def main() -> int:
    args = parse_args()
    model = YOLO(resolve_path(args.model))
    model.train(
        data=resolve_path(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        workers=args.workers,
        project=resolve_path(args.project),
        name=args.name,
        patience=args.patience,
        resume=args.resume,
        exist_ok=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
