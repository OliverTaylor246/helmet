# Helmet Camera Access

Small local project for accessing the Marquis IPC-XD400 camera and preparing
helmet detection.

## Current Camera

The camera was verified on the direct Ethernet link:

```text
IP: 192.168.50.2
MAC: f4:00:00:06:aa:0b
Web UI: http://192.168.50.2/
RTSP main: rtsp://admin:<password>@192.168.50.2:554/media/live/1/1
RTSP sub:  rtsp://admin:<password>@192.168.50.2:554/media/live/1/2
```

The main stream is `2560x1440` HEVC at 30 fps. The substream is `640x360` HEVC
at 30 fps and is the better input for live detection.

## Setup

```sh
cd /Users/smile/helmet
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export HELMET_CAMERA_HOST=192.168.50.2
export HELMET_CAMERA_USER=admin
export HELMET_CAMERA_PASSWORD='change-me'
```

## Probe the Camera

```sh
python camera_access.py urls
python camera_access.py probe
```

Save one frame:

```sh
python camera_access.py snapshot --stream sub --output snapshots/sub.jpg
python camera_access.py snapshot --stream main --output snapshots/main.jpg
```

## Live Fire Boxes

After training or copying a fire model into `artifacts/`, run a local browser
stream with YOLO boxes and confidence labels:

```sh
cd /Users/smile/helmet
export HELMET_CAMERA_PASSWORD='change-me'
/Users/smile/WendyOS/hat/.venv-train/bin/python live_fire_overlay.py \
  --model artifacts/datacluster-fire-yolo11n-best.pt \
  --stream sub \
  --conf 0.25 \
  --port 8090
```

Open:

```text
http://127.0.0.1:8090/
```

For a one-frame check:

```sh
/Users/smile/WendyOS/hat/.venv-train/bin/python live_fire_overlay.py \
  --snapshot snapshots/fire-overlay-check.jpg \
  --stream sub
```

## If the Camera Is Directly Plugged Into the Mac

This Marquis camera asks for DHCP by default. If it is plugged straight into the
Mac instead of a PoE/router network, give it a temporary lease:

```sh
cd /Users/smile/helmet
sudo python3 direct_link_dhcp.py --interface en10
```

If it does not respond, power-cycle the camera and run the command again while
it boots. After the lease, the camera should be reachable at `192.168.50.2`.

## Dataset

See `DATASETS.md`. Short version: use the already-installed SFCHD dataset first:

```text
/Users/smile/helmet/datasets/SFCHD/data.yaml
```

It has `person`, `helmet`, and `head`, which is exactly what we need for
helmet/no-helmet logic.

## Train YOLO Locally

The base model is stored here:

```text
models/yolo11n.pt
```

Smoke test:

```sh
cd /Users/smile/helmet
/Users/smile/WendyOS/hat/.venv-train/bin/python train_yolo.py \
  --epochs 1 \
  --fraction 0.02 \
  --name smoke-mps
```

Full local training:

```sh
cd /Users/smile/helmet
/Users/smile/WendyOS/hat/.venv-train/bin/python train_yolo.py \
  --data data.sfchd.helmet.yaml \
  --model models/yolo11n.pt \
  --epochs 80 \
  --imgsz 640 \
  --batch 8 \
  --device mps \
  --name sfchd-yolo11n
```

The trained weights will land under:

```text
runs/sfchd-yolo11n/weights/best.pt
runs/sfchd-yolo11n/weights/last.pt
```
