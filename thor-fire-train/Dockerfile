FROM ultralytics/ultralytics:latest-nvidia-arm64@sha256:11efb55390f5c1c9befc0779f38a5d5658554743df1a51d6a7d0649f9db60e5e

ENV PYTHONUNBUFFERED=1
ENV YOLO_CONFIG_DIR=/data/ultralytics
ENV MPLCONFIGDIR=/data/matplotlib

WORKDIR /app
COPY data.fire.yaml /app/data.fire.yaml
COPY images /app/images
COPY labels /app/labels
COPY splits /app/splits
COPY models /app/models
COPY train_fire.py /app/train_fire.py

ENTRYPOINT ["python3", "/app/train_fire.py"]
