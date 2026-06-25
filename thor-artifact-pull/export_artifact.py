#!/usr/bin/env python3
"""Print a trained artifact from /data with delimiters for local extraction."""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path


def main() -> int:
    source = Path(
        os.environ.get(
            "SOURCE",
            "/data/runs/datacluster-fire-yolo11n-20260625-175202/weights/best.pt",
        )
    )
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    print(f"ARTIFACT_SOURCE={source}", flush=True)
    print(f"ARTIFACT_BYTES={len(data)}", flush=True)
    print(f"ARTIFACT_SHA256={digest}", flush=True)
    print("ARTIFACT_BASE64_BEGIN", flush=True)
    encoded = base64.b64encode(data).decode("ascii")
    for index in range(0, len(encoded), 76):
        print(encoded[index : index + 76], flush=True)
    print("ARTIFACT_BASE64_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
