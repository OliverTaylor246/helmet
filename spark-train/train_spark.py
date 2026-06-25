#!/usr/bin/env python3
"""Train the SFCHD helmet detector inside a Wendy GPU container."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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


def train_one_epoch(logs: Path) -> int:
    mark(logs, "child importing torch")
    import torch

    mark(logs, "child importing ultralytics")
    from ultralytics import YOLO

    model_path = os.environ["MODEL_PATH"]
    run_name = os.environ["RUN_NAME"]
    project = Path(os.environ.get("PROJECT", "/data/runs")).resolve()
    mark(logs, f"child loading model path={model_path}")
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}", flush=True)

    model = YOLO(model_path)
    mark(logs, "child starting one epoch")
    model.train(
        data="/app/data.sfchd.spark.yaml",
        epochs=1,
        imgsz=env_int("IMGSZ", 640),
        batch=env_int("BATCH", 16),
        device=os.environ.get("DEVICE", "0"),
        workers=env_int("WORKERS", 0),
        project=str(project),
        name=run_name,
        patience=0,
        fraction=env_float("FRACTION", 1.0),
        val=env_bool("VAL", False),
        plots=env_bool("PLOTS", False),
        save_period=-1,
        exist_ok=True,
    )
    mark(logs, "child one epoch complete")
    return 0


def main() -> int:
    run_name = os.environ.get("RUN_NAME", f"spark-yolo11s-{time.strftime('%Y%m%d-%H%M%S')}")
    project = Path(os.environ.get("PROJECT", "/data/runs")).resolve()
    logs = Path("/data/logs")
    logs.mkdir(parents=True, exist_ok=True)
    project.mkdir(parents=True, exist_ok=True)
    if env_bool("HELMET_CHILD", False):
        return train_one_epoch(logs)

    mark(logs, "process started")

    mark(logs, "importing torch")
    import torch

    requested_model = os.environ.get("MODEL", "yolo11s.pt")
    local_models = {
        "yolo11s.pt": Path("/app/models/yolo11s.pt"),
        "yolo11n.pt": Path("/app/models/yolo11n.pt"),
        "local-yolo11n": Path("/app/models/yolo11n.pt"),
    }
    model_name = str(local_models.get(requested_model, requested_model))
    if model_name.startswith("/app/") and not Path(model_name).exists():
        model_name = str(Path("/app/models/yolo11n.pt"))

    mark(logs, "helmet-sfchd-train starting")
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}", flush=True)
    print(f"model={model_name}", flush=True)
    print(f"run_name={run_name}", flush=True)
    print(f"project={project}", flush=True)
    print(f"ultralytics_cache={os.environ.get('YOLO_CONFIG_DIR')}", flush=True)
    print(f"disk_free_data={shutil.disk_usage('/data').free}", flush=True)

    epochs = env_int("EPOCHS", 200)
    batch = env_int("BATCH", 16)
    workers = env_int("WORKERS", 0)
    validate = env_bool("VAL", False)
    plots = env_bool("PLOTS", False)
    save_period = env_int("SAVE_PERIOD", 5)
    timeout_s = env_int("CHUNK_TIMEOUT", 900)
    mark(
        logs,
        f"train config epochs={epochs} batch={batch} workers={workers} "
        f"val={validate} plots={plots} save_period={save_period} chunk_timeout={timeout_s}",
    )

    run_dir = project / run_name
    weights_dir = run_dir / "weights"
    progress = logs / f"{run_name}.progress.tsv"
    child_log = logs / f"{run_name}.child.log"
    model_path = model_name

    for epoch_index in range(1, epochs + 1):
        last_pt = weights_dir / "last.pt"
        if last_pt.exists():
            model_path = str(last_pt)

        before_mtime = last_pt.stat().st_mtime if last_pt.exists() else 0
        mark(logs, f"epoch {epoch_index}/{epochs} launch model={model_path}")
        env = os.environ.copy()
        env.update(
            {
                "HELMET_CHILD": "1",
                "MODEL_PATH": model_path,
                "RUN_NAME": run_name,
                "PROJECT": str(project),
                "WORKERS": str(workers),
                "BATCH": str(batch),
                "VAL": "1" if validate else "0",
                "PLOTS": "1" if plots else "0",
            }
        )
        with child_log.open("ab") as output:
            proc = subprocess.Popen([sys.executable, __file__], env=env, stdout=output, stderr=subprocess.STDOUT)
            try:
                code = proc.wait(timeout=timeout_s)
                mark(logs, f"epoch {epoch_index}/{epochs} child exit code={code}")
            except subprocess.TimeoutExpired:
                mark(logs, f"epoch {epoch_index}/{epochs} child timeout; killing child")
                proc.kill()
                code = proc.wait(timeout=60)
                mark(logs, f"epoch {epoch_index}/{epochs} child killed code={code}")

        after_mtime = last_pt.stat().st_mtime if last_pt.exists() else 0
        completed = after_mtime > before_mtime
        with progress.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{epoch_index}\t{code}\t{completed}\t{last_pt}\n")
        mark(logs, f"epoch {epoch_index}/{epochs} checkpoint_updated={completed}")
        if not completed and code != 0:
            mark(logs, f"epoch {epoch_index}/{epochs} failed before checkpoint; stopping supervisor")
            return code if code else 1

    mark(logs, "train complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
