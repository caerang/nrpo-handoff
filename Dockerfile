# PyTorch 2.4.0 + CUDA 12.4 + cuDNN9 이미지를 베이스로 사용
# (로컬에 이미 있는 이미지: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel)
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# ── 시스템 패키지 ─────────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
        wget \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        libsdl2-dev \
        libsdl2-image-dev \
        libsdl2-mixer-dev \
        libsdl2-ttf-dev \
        swig \
    && rm -rf /var/lib/apt/lists/*

# pip 업그레이드
RUN pip install --upgrade pip setuptools wheel

# ── 나머지 의존성 ─────────────────────────────────────────────────────────────
WORKDIR /workspace
COPY requirements.txt .
RUN pip install -r requirements.txt

# 환경변수: matplotlib 비대화형 백엔드 (헤드리스 서버)
ENV MPLBACKEND=Agg

CMD ["bash"]
