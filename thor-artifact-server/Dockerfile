FROM ultralytics/ultralytics:latest-nvidia-arm64@sha256:11efb55390f5c1c9befc0779f38a5d5658554743df1a51d6a7d0649f9db60e5e

ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY serve_artifact.py /app/serve_artifact.py

ENTRYPOINT ["python3", "/app/serve_artifact.py"]
