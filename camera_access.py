#!/usr/bin/env python3
"""Probe and capture frames from the Marquis IPC-XD400 camera."""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2


STREAM_PATHS = {
    "main": "/media/live/1/1",
    "sub": "/media/live/1/2",
}


@dataclass(frozen=True)
class CameraConfig:
    host: str
    user: str
    password: str
    rtsp_port: int = 554
    http_port: int = 80

    @classmethod
    def from_env(cls) -> "CameraConfig":
        return cls(
            host=os.getenv("HELMET_CAMERA_HOST", "192.168.50.2"),
            user=os.getenv("HELMET_CAMERA_USER", "admin"),
            password=os.getenv("HELMET_CAMERA_PASSWORD", ""),
            rtsp_port=int(os.getenv("HELMET_CAMERA_RTSP_PORT", "554")),
            http_port=int(os.getenv("HELMET_CAMERA_HTTP_PORT", "80")),
        )

    def http_url(self) -> str:
        return f"http://{self.host}:{self.http_port}/"

    def rtsp_url(self, stream: str, include_password: bool = True) -> str:
        path = STREAM_PATHS[stream]
        password = self.password if include_password else "<password>"
        return f"rtsp://{self.user}:{password}@{self.host}:{self.rtsp_port}{path}"


def check_http(config: CameraConfig, timeout: float) -> bool:
    request = urllib.request.Request(config.http_url(), method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status == 200


def open_capture(config: CameraConfig, stream: str, timeout_seconds: float) -> cv2.VideoCapture:
    url = config.rtsp_url(stream)
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if cap.isOpened():
            return cap
        time.sleep(0.1)
    cap.release()
    raise RuntimeError(f"Could not open RTSP stream: {config.rtsp_url(stream, include_password=False)}")


def read_frame(config: CameraConfig, stream: str, timeout_seconds: float):
    cap = open_capture(config, stream, timeout_seconds)
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
            time.sleep(0.05)
    finally:
        cap.release()
    raise RuntimeError("RTSP opened, but no frame was received before timeout")


def cmd_urls(config: CameraConfig, _args: argparse.Namespace) -> int:
    print(f"Web UI: {config.http_url()}")
    print(f"Main RTSP: {config.rtsp_url('main', include_password=False)}")
    print(f"Sub RTSP:  {config.rtsp_url('sub', include_password=False)}")
    return 0


def cmd_probe(config: CameraConfig, args: argparse.Namespace) -> int:
    print(f"Camera host: {config.host}")
    print(f"Web UI: {config.http_url()}")
    print(f"Main RTSP: {config.rtsp_url('main', include_password=False)}")
    print(f"Sub RTSP:  {config.rtsp_url('sub', include_password=False)}")

    try:
        print("HTTP:", "ok" if check_http(config, args.timeout) else "failed")
    except Exception as exc:
        print(f"HTTP: failed ({exc})")

    for stream in ("main", "sub"):
        try:
            frame = read_frame(config, stream, args.timeout)
            height, width = frame.shape[:2]
            print(f"RTSP {stream}: ok ({width}x{height})")
        except Exception as exc:
            print(f"RTSP {stream}: failed ({exc})")
    return 0


def cmd_snapshot(config: CameraConfig, args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = read_frame(config, args.stream, args.timeout)
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f"Could not write snapshot: {output}")
    print(output)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Access the Marquis IPC-XD400 camera.")
    sub = parser.add_subparsers(dest="command", required=True)

    urls = sub.add_parser("urls", help="Print camera URLs without exposing the password")
    urls.set_defaults(func=cmd_urls)

    probe = sub.add_parser("probe", help="Check HTTP and RTSP access")
    probe.add_argument("--timeout", type=float, default=5.0)
    probe.set_defaults(func=cmd_probe)

    snapshot = sub.add_parser("snapshot", help="Save one frame from the camera")
    snapshot.add_argument("--stream", choices=sorted(STREAM_PATHS), default=os.getenv("HELMET_CAMERA_STREAM", "sub"))
    snapshot.add_argument("--output", default="snapshots/camera.jpg")
    snapshot.add_argument("--timeout", type=float, default=8.0)
    snapshot.set_defaults(func=cmd_snapshot)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = CameraConfig.from_env()
    if not config.password:
        print("Set HELMET_CAMERA_PASSWORD before opening RTSP.", file=sys.stderr)
        return 2
    return args.func(config, args)


if __name__ == "__main__":
    raise SystemExit(main())
