#!/bin/bash
# Start Jupyter on Jetson Nano with the current RCRI project directory.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PROJECT_DIR"

echo "Starting Jupyter..."
echo ""
echo "Access at: http://<jetson-ip>:8888"
echo ""
echo "Initializing... (may take 10-30 seconds)"
echo ""

if command -v jupyter-lab >/dev/null 2>&1; then
  exec jupyter-lab \
      --ip=0.0.0.0 \
      --port=8888 \
      --no-browser \
      --allow-root \
      --NotebookApp.token='' \
      --NotebookApp.password='' \
      --NotebookApp.allow_origin='*'
else
  exec jupyter-notebook \
      --ip=0.0.0.0 \
      --port=8888 \
      --no-browser \
      --allow-root \
      --NotebookApp.token='' \
      --NotebookApp.password='' \
      --NotebookApp.allow_origin='*'
fi
