FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    FEAR_MAMBA_CHECKPOINT=/app/checkpoints/best_val.pt

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python

WORKDIR /app

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir \
      torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 && \
    python -m pip install --no-cache-dir \
      "numpy>=1.26,<2.3" \
      "transformers==4.57.3" \
      "peft==0.19.1" \
      "bitsandbytes==0.51.0" \
      "accelerate>=1.0.0" \
      "huggingface-hub>=0.26.0" \
      "safetensors>=0.4.5" \
      "einops>=0.8.0" \
      "grpcio==1.76.0" \
      "protobuf>=5.29.0"

COPY robofinals/__init__.py /app/robofinals/__init__.py
COPY robofinals/distributed/__init__.py /app/robofinals/distributed/__init__.py
COPY robofinals/distributed/chamber_schema.py /app/robofinals/distributed/chamber_schema.py
COPY robofinals/distributed/grpc_policy.py /app/robofinals/distributed/grpc_policy.py
COPY robofinals/distributed/policy_v1_pb2.py /app/robofinals/distributed/policy_v1_pb2.py
COPY model_pi05_bagel.py /app/model_pi05_bagel.py
COPY policy_entrypoint.py /app/policy_entrypoint.py
COPY checkpoints/best_val.pt /app/checkpoints/best_val.pt

# Pre-download HuggingFace backbones into the image so runtime requires zero internet access
RUN python -c "from huggingface_hub import snapshot_download, hf_hub_download; \
    snapshot_download('facebook/dinov2-with-registers-giant'); \
    snapshot_download('ByteDance-Seed/BAGEL-7B-MoT'); \
    hf_hub_download('lerobot/pi05_base', 'model.safetensors')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

ENTRYPOINT ["python", "-u", "/app/policy_entrypoint.py"]
