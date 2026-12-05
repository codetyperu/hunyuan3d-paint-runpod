# Optimized Runpod Serverless worker for Tencent Hunyuan3D-PaintPBR-v2.1
# Re-textures / paints any existing 3D mesh (.glb/.stl/.obj) with 2K-4K multi-view PBR materials
# Built specifically for NVIDIA RTX 5090 (Blackwell sm_120, CUDA 12.8)
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    MAX_JOBS=2 \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_XET_HIGH_PERFORMANCE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    git \
    git-lfs \
    wget \
    curl \
    build-essential \
    ninja-build \
    cmake \
    pkg-config \
    libjpeg-turbo8-dev \
    libpng-dev \
    libgl1 \
    libglib2.0-0 \
    libegl1 \
    libgles2 \
    libgomp1 \
    libxrender1 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

RUN python3 -m pip install --upgrade pip setuptools wheel packaging pybind11==2.13.6 ninja

# PyTorch 2.8.0 with native CUDA 12.8 (Blackwell sm_120)
RUN python3 -m pip install \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Core dependencies for Hunyuan3D-PaintPBR-v2.1 (headless, no Gradio/Blender bloat)
RUN python3 -m pip install \
    "numpy<2" \
    scipy \
    einops \
    pandas \
    pillow \
    opencv-python-headless \
    imageio \
    scikit-image \
    transformers==4.49.0 \
    diffusers==0.32.2 \
    accelerate==1.4.0 \
    huggingface_hub \
    hf_transfer \
    safetensors \
    omegaconf \
    pyyaml \
    configargparse \
    tqdm \
    psutil \
    timm \
    trimesh==4.6.4 \
    fast-simplification \
    pymeshlab \
    pygltflib \
    xatlas==0.0.9 \
    realesrgan==0.3.0 \
    basicsr==1.4.2 \
    runpod \
    boto3 \
    requests

# Clone official Tencent Hunyuan3D-2.1 repository and compile CUDA custom_rasterizer + C++ mesh_inpaint_processor
WORKDIR /opt
RUN git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /opt/Hunyuan3D-2.1 \
    && cd /opt/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer \
    && python3 -m pip install --no-build-isolation . \
    && cd /opt/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer \
    && bash compile_mesh_painter.sh \
    && mkdir -p /opt/Hunyuan3D-2.1/hy3dpaint/ckpt \
    && wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
       -O /opt/Hunyuan3D-2.1/hy3dpaint/ckpt/RealESRGAN_x4plus.pth

ENV PYTHONPATH="/opt/Hunyuan3D-2.1:/opt/Hunyuan3D-2.1/hy3dpaint:/opt/Hunyuan3D-2.1/hy3dshape"

# Missing runtime modules (pytorch-lightning for HunyuanPaint import) + baked fp16 DINOv2-giant (~2.15 GB, zero HF download on cold boot)
RUN python3 -m pip install --no-deps pytorch-lightning lightning-utilities torchmetrics \
    && python3 -c "import torch; from transformers import AutoImageProcessor, AutoModel; p = AutoImageProcessor.from_pretrained('facebook/dinov2-giant'); p.save_pretrained('/opt/models/dinov2-giant'); m = AutoModel.from_pretrained('facebook/dinov2-giant', torch_dtype=torch.float16); m.save_pretrained('/opt/models/dinov2-giant', safe_serialization=True); print('Baked fp16 dinov2-giant ok')"

WORKDIR /opt/Hunyuan3D-2.1
COPY handler.py /opt/Hunyuan3D-2.1/handler.py

CMD ["python3", "-u", "/opt/Hunyuan3D-2.1/handler.py"]
