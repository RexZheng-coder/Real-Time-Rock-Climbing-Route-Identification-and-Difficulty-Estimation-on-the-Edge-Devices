#!/bin/bash
# RCRI Training Startup Script for GCP VM
# Run this after project files are uploaded

set -e

echo "=================================================="
echo "🚀 RCRI YOLOv8n Training on GCP"
echo "=================================================="
echo ""

# Setup environment
echo "⚙️  Setting up environment..."
cd ~

# Activate virtual environment
echo "   Activating venv..."
source ~/venv/bin/activate

# Verify Python and key packages
echo ""
echo "📦 Checking dependencies..."
python --version
python -c "import torch; print(f'   ✅ PyTorch: {torch.__version__}')"
python -c "import ultralytics; print(f'   ✅ ultralytics: {ultralytics.__version__}')"
python -c "import yaml; print('   ✅ PyYAML available')"
python -c "import cv2; print(f'   ✅ OpenCV: {cv2.__version__}')"

# Verify data exists
echo ""
echo "📊 Verifying dataset..."
TRAIN_COUNT=$(find ~/data/images/train -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)
VAL_COUNT=$(find ~/data/images/val -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)
TEST_COUNT=$(find ~/data/images/test -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)

echo "   Train images: $TRAIN_COUNT"
echo "   Val images: $VAL_COUNT"
echo "   Test images: $TEST_COUNT"

if [ "$TRAIN_COUNT" -lt 100 ]; then
    echo "❌ ERROR: Not enough training images found!"
    exit 1
fi

echo "   ✅ Dataset verified!"

# Verify config
echo ""
echo "⚙️  Verifying config file..."
if [ ! -f ~/config/data.yaml ]; then
    echo "❌ ERROR: config/data.yaml not found!"
    exit 1
fi
echo "   ✅ config/data.yaml found"

# Start training
echo ""
echo "=================================================="
echo "⏳ Starting YOLOv8n training (50 epochs)..."
echo "   This will take 8-12 hours"
echo "=================================================="
echo ""

cd ~
python ~/scripts/train.py --config ~/config/data.yaml --output ~/runs/detect

echo ""
echo "=================================================="
echo "✅ Training started successfully!"
echo "=================================================="
