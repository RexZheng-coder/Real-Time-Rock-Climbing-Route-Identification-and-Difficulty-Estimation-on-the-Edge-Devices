# Dockerfile for RCRI on Jetson Nano (JetPack 4.6 / Python 3.6)
#
# Build:
#   docker build -t rcri:jetson .
#
# Run Jupyter:
#   docker run --rm -it --runtime nvidia -p 8888:8888 \
#     -v $(pwd):/workspace/rcri -w /workspace/rcri \
#     rcri:jetson
#
# Run ONNX-only realtime inference:
#   docker run --rm -it --runtime nvidia --device /dev/video0:/dev/video0 \
#     -v $(pwd):/workspace/rcri -w /workspace/rcri \
#     rcri:jetson python3 scripts/jetson_inference_lite.py \
#     --source 0 --model weights/jetson/hold_n_320.onnx
#
# Run browser WebUI:
#   docker run --rm -it --runtime nvidia -p 5001:5001 --device /dev/video0 \
#     -v $(pwd):/workspace/rcri -w /workspace/rcri \
#     rcri:jetson python3 jetson_webui/app.py

FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3

LABEL maintainer="RCRI Team"
LABEL description="RCRI - Route Recognition and Difficulty Inference System for Jetson Nano"

WORKDIR /workspace

# Install system dependencies
# Note: l4t-ml already provides CUDA, OpenCV, PyTorch and notebook tooling.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev \
    libharfbuzz0b \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Ensure UTF-8 locale so pip can unpack packages with non-ASCII paths on Python 3.6.
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV PYTHONIOENCODING=UTF-8
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV CUDA_HOME=/usr/local/cuda
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Upgrade pip
RUN python3 -m pip install --upgrade "pip==21.3.1" setuptools wheel

# Install Python dependencies for Jetson-safe workflows.
# We intentionally avoid ultralytics here because this base image is Python 3.6.
RUN python3 -m pip install --no-cache-dir \
    pyyaml \
    pillow \
    "onnxruntime==1.10.0" \
    "streamlit==1.10.0" \
    "Flask==2.0.3" \
    "Werkzeug==2.0.3"

# Copy project files
COPY app.py /workspace/
COPY app_video.py /workspace/
COPY scripts/ /workspace/scripts/
COPY config/ /workspace/config/
COPY utils/ /workspace/utils/
COPY weights/ /workspace/weights/
COPY notebooks/ /workspace/notebooks/
COPY jetson_webui/ /workspace/jetson_webui/
COPY pose_feedback/ /workspace/pose_feedback/

# Create outputs directory and a generic ONNX alias used by Jetson helper scripts.
RUN mkdir -p /workspace/outputs && \
    chmod +x /workspace/scripts/start_jupyter.sh && \
    if [ -f /workspace/weights/models/yolov8n_fast/best.onnx ] && [ ! -e /workspace/weights/best.onnx ]; then \
        ln -s models/yolov8n_fast/best.onnx /workspace/weights/best.onnx; \
    fi

# Expose ports
EXPOSE 8888
EXPOSE 5001

# Default to a Jupyter environment, since the full Streamlit UI depends on
# ultralytics and Python >= 3.8, which this Jetson base image does not provide.
CMD ["/bin/bash", "-lc", "if [ -d /workspace/rcri ]; then cd /workspace/rcri; else cd /workspace; fi; if command -v jupyter-lab >/dev/null 2>&1; then exec jupyter-lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token= --NotebookApp.password= --NotebookApp.allow_origin='*'; else exec jupyter-notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token= --NotebookApp.password= --NotebookApp.allow_origin='*'; fi"]
