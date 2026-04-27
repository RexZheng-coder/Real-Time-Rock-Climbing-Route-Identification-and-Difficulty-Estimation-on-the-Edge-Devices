# Dockerfile for RCRI - Jetson Nano Deployment
# Build: docker build -t rcri:jetson .
# Run: docker run --rm -it --runtime nvidia -p 8501:8501 -p 8888:8888 -v $(pwd)/outputs:/workspace/outputs rcri:jetson
#
# Base image: NVIDIA L4T ML container for JetPack 4.6.x (includes PyTorch, OpenCV, CUDA)

FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3

LABEL maintainer="RCRI Team"
LABEL description="RCRI - Route Recognition and Difficulty Inference System for Jetson Nano"

WORKDIR /workspace

# Install system dependencies
# Note: libjasper removed - not available in Ubuntu 18.04+ repos
# Note: l4t-ml base image already includes opencv, libatlas, libtiff
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev \
    libharfbuzz0b \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# Install Python dependencies
# Note: opencv-python and torch are pre-installed in l4t-ml base
# Note: ultralytics may not work on Python 3.6 (Jetson default) - use bare ONNX inference instead
RUN python3 -m pip install --no-cache-dir \
    pyyaml \
    pillow \
    onnxruntime \
    streamlit

# Copy project files
COPY app.py /workspace/
COPY app_video.py /workspace/
COPY scripts/ /workspace/scripts/
COPY config/ /workspace/config/
COPY weights/ /workspace/weights/

# Create outputs directory
RUN mkdir -p /workspace/outputs

# Expose ports
EXPOSE 8501 8888

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Default: run Streamlit app
# For Jetson lite inference: docker run ... rcri:jetson python3 scripts/jetson_inference_lite.py --source 0
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
