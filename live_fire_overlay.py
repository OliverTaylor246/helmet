#!/usr/bin/env python3
"""Stream Marquis camera frames with YOLO fire boxes over HTTP."""

from __future__ import annotations

import argparse
import base64
import html
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
from ultralytics import YOLO

from camera_access import CameraConfig, STREAM_PATHS


DEFAULT_MODEL = "artifacts/datacluster-fire-yolo11n-best.pt"


@dataclass
class SharedFrame:
    jpeg: bytes | None = None
    status: str = "starting"
    frame_count: int = 0
    detection_count: int = 0
    fps: float = 0.0


class FireOverlay:
    def __init__(
        self,
        *,
        camera: CameraConfig,
        stream: str,
        model_path: Path,
        conf: float,
        imgsz: int,
        device: str | None,
        vid_stride: int,
        jpeg_quality: int,
    ) -> None:
        self.camera = camera
        self.stream = stream
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.vid_stride = max(1, vid_stride)
        self.jpeg_quality = jpeg_quality
        self.shared = SharedFrame()
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def snapshot(self, output: Path) -> None:
        frame = self._read_one_annotated_frame()
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), frame):
            raise RuntimeError(f"Could not write {output}")

    def run(self) -> None:
        model = YOLO(str(self.model_path))
        cap = self._open_capture()
        frame_index = 0
        last_report = time.monotonic()
        report_frames = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._set_status("camera read failed; reconnecting")
                    cap.release()
                    time.sleep(0.5)
                    cap = self._open_capture()
                    continue

                frame_index += 1
                if frame_index % self.vid_stride != 0:
                    continue

                annotated, detection_count = self._annotate(model, frame)
                ok, encoded = cv2.imencode(
                    ".jpg",
                    annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                )
                if not ok:
                    self._set_status("jpeg encode failed")
                    continue

                report_frames += 1
                now = time.monotonic()
                elapsed = max(0.001, now - last_report)
                fps = report_frames / elapsed
                if elapsed >= 2.0:
                    last_report = now
                    report_frames = 0

                with self.lock:
                    self.shared.jpeg = encoded.tobytes()
                    self.shared.status = "ok"
                    self.shared.frame_count += 1
                    self.shared.detection_count = detection_count
                    self.shared.fps = fps
        finally:
            cap.release()

    def _read_one_annotated_frame(self):
        model = YOLO(str(self.model_path))
        cap = self._open_capture()
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None:
                    annotated, _detection_count = self._annotate(model, frame)
                    return annotated
            raise RuntimeError("RTSP opened, but no frame was received before timeout")
        finally:
            cap.release()

    def _open_capture(self):
        url = self.camera.rtsp_url(self.stream)
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if cap.isOpened():
                self._set_status("camera open")
                return cap
            time.sleep(0.1)
        cap.release()
        raise RuntimeError(f"Could not open RTSP stream: {self.camera.rtsp_url(self.stream, include_password=False)}")

    def _annotate(self, model: YOLO, frame):
        kwargs: dict[str, object] = {
            "conf": self.conf,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device
        results = model.predict(frame, **kwargs)
        result = results[0]
        detection_count = 0 if result.boxes is None else len(result.boxes)
        annotated = result.plot(conf=True, labels=True, line_width=2)
        color = (0, 0, 255) if detection_count else (0, 180, 0)
        label = f"fire detections: {detection_count}"
        cv2.rectangle(annotated, (8, 8), (300, 46), (0, 0, 0), -1)
        cv2.putText(annotated, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        return annotated, detection_count

    def _set_status(self, status: str) -> None:
        with self.lock:
            self.shared.status = status


class OverlayRequestHandler(BaseHTTPRequestHandler):
    overlay: FireOverlay

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            self._send_index()
        elif path == "/frame.jpg":
            self._send_frame()
        elif path == "/stream.mjpg":
            self._send_stream()
        elif path == "/status":
            self._send_status()
        else:
            self.send_error(404)

    def log_message(self, format: str, *args: object) -> None:
        print(format % args, flush=True)

    def _send_index(self) -> None:
        title = "Marquis Fire Overlay"
        with self.overlay.lock:
            jpeg = self.overlay.shared.jpeg
            shared = self.overlay.shared
            status = (
                f"{html.escape(shared.status)} | {shared.frame_count} frames | "
                f"{shared.fps:.2f} fps | {shared.detection_count} detections"
            )
        initial_src = (
            f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode('ascii')}"
            if jpeg
            else "/frame.jpg"
        )
        body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    html, body {{ margin: 0; background: #111; color: #eee; font-family: system-ui, sans-serif; }}
    header {{ height: 44px; display: flex; align-items: center; gap: 18px; padding: 0 14px; background: #181818; }}
    img {{ display: block; max-width: 100vw; max-height: calc(100vh - 44px); width: auto; height: auto; margin: 0 auto; }}
    #status {{ margin-left: auto; color: #b8f7c4; font-variant-numeric: tabular-nums; }}
    code {{ color: #ffd166; }}
  </style>
</head>
<body>
  <header><strong>{title}</strong><span>model: <code>{html.escape(str(self.overlay.model_path))}</code></span><span id="status">{status}</span></header>
  <img id="feed" src="{initial_src}" alt="Live camera feed with fire bounding boxes">
  <script>
    const feed = document.getElementById("feed");
    const statusEl = document.getElementById("status");
    let framePending = false;

    function refreshFrame() {{
      if (framePending) return;
      framePending = true;
      const next = new Image();
      next.onload = () => {{ feed.src = next.src; framePending = false; }};
      next.onerror = () => {{ framePending = false; }};
      next.src = `/frame.jpg?t=${{Date.now()}}`;
    }}

    async function refreshStatus() {{
      try {{
        const response = await fetch(`/status?t=${{Date.now()}}`, {{ cache: "no-store" }});
        const text = await response.text();
        const values = Object.fromEntries(text.trim().split("\\n").map((line) => line.split("=")));
        statusEl.textContent = `${{values.status || "unknown"}} | ${{values.frames || 0}} frames | ${{values.fps || "0.00"}} fps | ${{values.detections || 0}} detections`;
      }} catch (_error) {{
        statusEl.textContent = "offline";
      }}
    }}

    setInterval(refreshFrame, 1000);
    setInterval(refreshStatus, 1000);
    refreshFrame();
    refreshStatus();
  </script>
</body>
</html>
"""
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_frame(self) -> None:
        with self.overlay.lock:
            jpeg = self.overlay.shared.jpeg
        if jpeg is None:
            self.send_response(503)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b"frame not ready")
            return

        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(jpeg)

    def _send_status(self) -> None:
        with self.overlay.lock:
            data = (
                f"status={self.overlay.shared.status}\n"
                f"frames={self.overlay.shared.frame_count}\n"
                f"detections={self.overlay.shared.detection_count}\n"
                f"fps={self.overlay.shared.fps:.2f}\n"
            ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_stream(self) -> None:
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        last_jpeg: bytes | None = None
        while not self.overlay.stop_event.is_set():
            with self.overlay.lock:
                jpeg = self.overlay.shared.jpeg
            if jpeg is None or jpeg is last_jpeg:
                time.sleep(0.05)
                continue
            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                last_jpeg = jpeg
            except (BrokenPipeError, ConnectionResetError):
                return
            time.sleep(0.1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve Marquis camera with YOLO fire boxes.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--stream", choices=sorted(STREAM_PATHS), default=os.getenv("HELMET_CAMERA_STREAM", "sub"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=os.getenv("HELMET_YOLO_DEVICE", ""))
    parser.add_argument("--vid-stride", type=int, default=1)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--snapshot", help="Write one annotated frame instead of serving HTTP")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    camera = CameraConfig.from_env()

    overlay = FireOverlay(
        camera=camera,
        stream=args.stream,
        model_path=Path(args.model).resolve(),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device or None,
        vid_stride=args.vid_stride,
        jpeg_quality=args.jpeg_quality,
    )

    if args.snapshot:
        overlay.snapshot(Path(args.snapshot))
        print(args.snapshot)
        return 0

    OverlayRequestHandler.overlay = overlay
    server = ThreadingHTTPServer((args.host, args.port), OverlayRequestHandler)
    worker = threading.Thread(target=overlay.run, daemon=True)
    worker.start()

    def shutdown(_signum, _frame) -> None:
        overlay.stop()
        server.shutdown()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    print(f"Serving fire overlay at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        overlay.stop()
        worker.join(timeout=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
