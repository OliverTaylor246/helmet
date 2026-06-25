FROM ultralytics/ultralytics:latest-nvidia-arm64@sha256:11efb55390f5c1c9befc0779f38a5d5658554743df1a51d6a7d0649f9db60e5e

ENV PYTHONUNBUFFERED=1
ENV YOLO_CONFIG_DIR=/data/ultralytics
ENV MPLCONFIGDIR=/data/matplotlib

WORKDIR /app
COPY data.sfchd.spark.yaml /app/data.sfchd.spark.yaml
COPY splits /app/splits
COPY models /app/models
ADD https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt /app/models/yolo11s.pt
COPY datasets/SFCHD/images /app/datasets/SFCHD/images
COPY datasets/SFCHD/labels /app/datasets/SFCHD/labels
COPY train_spark.py /app/train_spark.py

ENTRYPOINT ["python3", "/app/train_spark.py"]
