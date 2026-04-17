#!/bin/bash
# Start Jupyter Notebook on Jetson Nano with RCRI project

cd ~/rcri_project

echo "🚀 Starting Jupyter Notebook (v6.4.10)..."
echo ""
echo "📢 Access at: http://192.168.55.1:8888"
echo ""
echo "⏳ Initializing... (may take 10-30 seconds)"
echo ""

# Start Jupyter using full path with correct settings
/home/yj2923/.local/bin/jupyter-notebook \
    --ip=0.0.0.0 \
    --port=8888 \
    --no-browser \
    --allow-root \
    --NotebookApp.token='' \
    --NotebookApp.password='' \
    --NotebookApp.allow_origin='*' \
    2>&1

echo ""
echo "✅ Jupyter stopped"
