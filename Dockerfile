# Dockerfile for RCRI - Jetson Nano Deployment
# Build: docker build -t rcri:jetson .
# Run: docker run --rm -it --runtime nvidia -p 8888:8888 -p 5000:5000 -v $(pwd)/outputs:/workspace/outputs rcri:jetson

FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3

LABEL maintainer="RCRI Team"
LABEL description="RCRI - Route Recognition and Difficulty Inference System for Jetson Nano"

WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-dev \
    libatlas-base-dev \
    libjasper-dev \
    libtiff5 \
    libjasper1 \
    libharfbuzz0b \
    libwebp6 \
    libtiff5 \
    libjasper1 \
    libharfbuzz0b \
    libwebp6 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# Install Python dependencies
RUN python3 -m pip install --no-cache-dir \
    numpy \
    opencv-python \
    pyyaml \
    onnxruntime \
    jupyter \
    jupyterlab \
    ipywidgets

# Copy project files
COPY scripts/ /workspace/scripts/
COPY config/ /workspace/config/
COPY weights/ /workspace/weights/
COPY *.ipynb /workspace/
COPY rcri_realtime_inference.ipynb /workspace/

# Create outputs directory
RUN mkdir -p /workspace/outputs

# Expose ports
EXPOSE 8888 5000

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Default command: Start Jupyter Lab
CMD ["/usr/local/bin/jupyter-lab", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--allow-root", \
     "--NotebookApp.token=''", \
     "--NotebookApp.password=''"]
