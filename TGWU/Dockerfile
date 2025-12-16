# ============================================
# Stage 1: Base image with system dependencies
# ============================================
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies (this layer changes rarely)
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip (cached unless Python version changes)
RUN pip3 install --upgrade pip setuptools wheel

# ============================================
# Stage 2: Python dependencies layer
# ============================================
FROM base AS dependencies

WORKDIR /app

# Copy ONLY requirements first (best caching - changes rarely)
COPY requirements.txt .

# Install core Python dependencies (cached unless requirements.txt changes)
RUN pip3 install --no-cache-dir \
    fastapi==0.109.0 \
    uvicorn[standard]==0.27.0 \
    pydantic==2.5.3 \
    python-multipart==0.0.6

# Install PyTorch separately (largest dependency, cache it)
RUN pip3 install --no-cache-dir torch==2.1.2

# Install transformers and accelerate (cache separately)
RUN pip3 install --no-cache-dir \
    transformers==4.38.1 \
    accelerate==0.27.0 \
    bitsandbytes==0.42.0

# Install image processing dependencies
RUN pip3 install --no-cache-dir \
    Pillow==10.2.0 \
    httpx==0.26.0 \
    aiofiles==23.2.1

# Install vision model dependencies (optional, can be removed if not using image captioning)
RUN pip3 install --no-cache-dir \
    timm==0.9.12 \
    einops==0.7.0

# Install utilities
RUN pip3 install --no-cache-dir python-dotenv==1.0.0

# ============================================
# Stage 3: vLLM installation (separate for easier version changes)
# ============================================
FROM dependencies AS vllm-install

# Install vLLM (separate layer for easy version updates)
# Using 0.5.4 which is more stable with bitsandbytes
RUN pip3 install --no-cache-dir vllm==0.5.4

# ============================================
# Stage 4: Final application layer
# ============================================
FROM vllm-install AS final

WORKDIR /app

# Copy application code (changes most frequently, so last)
COPY vllm_server.py .
COPY function_calling.py .
COPY image_caption.py .

# Create directory for models
RUN mkdir -p /models

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the server
CMD ["python3", "vllm_server.py"]


