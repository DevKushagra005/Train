# Use PyTorch base image with CUDA 11.8 and development tools
FROM pytorch/pytorch:2.2.2-cuda11.8-cudnn8-devel

# Set environment variables
ENV PYTHONDONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9" \
    CUDA_VISIBLE_DEVICES=0 \
    HF_HOME="/cache/huggingface" \
    TRANSFORMERS_CACHE="/cache/huggingface/transformers" \
    HF_DATASETS_CACHE="/cache/huggingface/datasets"

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    wget \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libopenmpi-dev \
    vim \
    htop \
    tmux \
    screen \
    ncdu \
    nvtop \
    && rm -rf /var/lib/apt/lists/*

# Install nvitop via pip
RUN pip install --no-cache-dir nvitop

# Build and install llama.cpp with CUDA support
WORKDIR /tmp
RUN git clone https://github.com/ggml-org/llama.cpp && \
    cd llama.cpp && \
    mkdir build && \
    cd build && \
    cmake .. -DLLAMA_CUBLAS=ON -DCMAKE_CUDA_ARCHITECTURES="80;86;89" && \
    cmake --build . --config Release -j $(nproc) && \
    cmake --install . --prefix /usr/local && \
    cd /tmp && \
    rm -rf /tmp/llama.cpp

# Install Python bindings for llama-cpp
RUN pip install --no-cache-dir llama-cpp-python --no-binary :all: \
    --extra-index-url https://jllllll.github.io/llama-cpp-python-cuBLAS-wheels/AVX2/cu118

# Set working directory back to app
WORKDIR /workspace

# Copy test scripts first (for better layer caching)
COPY test_llama.py test_llama_cli.sh ./
RUN chmod +x test_llama_cli.sh

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install additional ML tools
RUN pip install --no-cache-dir \
    wandb \
    tensorboard \
    ipython \
    jupyter \
    ipywidgets \
    jupyter_contrib_nbextensions

# Copy training scripts
COPY *.py ./

# Set up working directory structure
RUN mkdir -p /workspace/data /workspace/models /workspace/outputs /cache/huggingface

# Set environment variables and entrypoint
RUN echo '#!/bin/bash\n\
# Set environment variables\n\
export WANDB_API_KEY=${WANDB_API_KEY:-}\n\
export HF_TOKEN=${HF_TOKEN:-}\n\
# Special test command\nif [ "$1" = "test-llama" ]; then\n    shift\n    ./test_llama_cli.sh "$@"\n    exit $?\nfi\n\
# Default: execute the command\nexec "$@"' > /entrypoint.sh \
    && chmod +x /entrypoint.sh

# Default command (can be overridden)
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
