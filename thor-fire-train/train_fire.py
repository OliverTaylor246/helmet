#!/usr/bin/env python3
"""Train a small YOLO fire detector on Brilliant Craft."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value in (None, "") else int(value)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value in (None, "") else float(value)


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def mark(logs: Path, message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with (logs / "boot.txt").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def main() -> int:
    logs = Path("/data/logs")
    project = Path(os.environ.get("PROJECT", "/data/runs")).resolve()
    logs.mkdir(parents=True, exist_ok=True)
    project.mkdir(parents=True, exist_ok=True)

    mark(logs, "fire training starting")
    import torch
    from ultralytics import YOLO

    model_path = os.environ.get("MODEL", "/app/models/yolo11n.pt")
    run_name = os.environ.get("RUN_NAME", f"datacluster-fire-yolo11n-{time.strftime('%Y%m%d-%H%M%S')}")
    epochs = env_int("EPOCHS", 80)
    batch = env_int("BATCH", 8)
    imgsz = env_int("IMGSZ", 640)
    workers = env_int("WORKERS", 0)
    patience = env_int("PATIENCE", 20)

    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}", flush=True)
    print(f"model={model_path}", flush=True)
    print(f"run_name={run_name}", flush=True)
    print(f"project={project}", flush=True)
    print(f"disk_free_data={shutil.disk_usage('/data').free}", flush=True)
    print(
        f"epochs={epochs} batch={batch} imgsz={imgsz} workers={workers} "
        f"patience={patience}",
        flush=True,
    )

    model = YOLO(model_path)
    model.train(
        data="/app/data.fire.yaml",
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=os.environ.get("DEVICE", "0"),
        workers=workers,
        project=str(project),
        name=run_name,
        patience=patience,
        fraction=env_float("FRACTION", 1.0),
        val=env_bool("VAL", True),
        plots=env_bool("PLOTS", True),
        save_period=env_int("SAVE_PERIOD", -1),
        exist_ok=True,
    )
    mark(logs, "fire training complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
