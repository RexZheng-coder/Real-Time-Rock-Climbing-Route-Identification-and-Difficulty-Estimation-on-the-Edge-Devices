#!/usr/bin/env bash
# One-shot Jetson Nano setup for RCRI.
# Run this ON THE NANO after `git pull`.
#
# What it does:
#   1. Verify swap >= 8GB (Nano OOMs without it)
#   2. Lock max clocks (jetson_clocks)
#   3. Sanity-check the ONNX models load and run
#   4. Optionally convert ONNX -> TensorRT FP16 engines (faster but device-tied)
#   5. Run a smoke test on a sample image
#
# Usage:
#   bash scripts/jetson_setup.sh           # interactive (asks before TRT conversion)
#   bash scripts/jetson_setup.sh --no-trt  # skip TRT conversion
#   bash scripts/jetson_setup.sh --trt     # do TRT conversion non-interactively

set -e

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { printf "${GREEN}[OK]${NC} %s\n" "$*"; }
warn() { printf "${YELLOW}[!]${NC} %s\n" "$*"; }
err()  { printf "${RED}[X]${NC} %s\n" "$*"; }
step() { printf "\n${GREEN}==>${NC} %s\n" "$*"; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ----------------------------------------------------------------------------
# 1. Confirm we're actually on a Jetson
# ----------------------------------------------------------------------------
step "1/5  Checking host"
if [[ ! -f /etc/nv_tegra_release ]]; then
    warn "This doesn't look like a Jetson (no /etc/nv_tegra_release)."
    warn "Continuing anyway — but TRT conversion will be skipped."
    IS_JETSON=0
else
    IS_JETSON=1
    grep '^# R' /etc/nv_tegra_release | head -1
fi

# ----------------------------------------------------------------------------
# 2. Swap check (Nano has 4GB RAM — model loading OOMs without swap)
# ----------------------------------------------------------------------------
step "2/5  Checking swap"
SWAP_KB=$(free | awk '/^Swap:/ {print $2}')
SWAP_GB=$((SWAP_KB / 1024 / 1024))
if (( SWAP_GB < 8 )); then
    warn "Swap is only ${SWAP_GB}GB — recommend >=8GB to avoid OOM."
    warn "To add 16GB swap:"
    warn "    sudo fallocate -l 16G /swapfile && sudo chmod 600 /swapfile"
    warn "    sudo mkswap /swapfile && sudo swapon /swapfile"
    warn "    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab"
else
    ok "Swap: ${SWAP_GB}GB"
fi

# ----------------------------------------------------------------------------
# 3. Lock max clocks
# ----------------------------------------------------------------------------
if (( IS_JETSON == 1 )); then
    step "3/5  Locking max performance"
    if command -v nvpmodel >/dev/null && command -v jetson_clocks >/dev/null; then
        sudo nvpmodel -m 0 >/dev/null && ok "nvpmodel: max power mode"
        sudo jetson_clocks         && ok "jetson_clocks: max frequencies"
    else
        warn "nvpmodel/jetson_clocks not found — skipping"
    fi
else
    step "3/5  Skipping clock lock (not on Jetson)"
fi

# ----------------------------------------------------------------------------
# 4. ONNX sanity + optional TRT conversion
# ----------------------------------------------------------------------------
step "4/5  Verifying ONNX models"
# class6 is the 6-class classifier (Crimp/Jug/Pinch/Pocket/Sloper/Volume).
# class_n_320.onnx is the older 5-class model and is optional (kept for back-compat).
for f in weights/jetson/hold_n_320.onnx weights/jetson/class6_n_320.onnx; do
    if [[ -f "$f" ]]; then
        ok "$f ($(du -h "$f" | cut -f1))"
    else
        err "Missing: $f  (did you git pull?)"
        exit 1
    fi
done

python3 -c "
import onnxruntime as ort
import numpy as np
for p in ['weights/jetson/hold_n_320.onnx', 'weights/jetson/class6_n_320.onnx']:
    s = ort.InferenceSession(p, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    print(f'  {p}: {s.get_providers()[0]}')
    y = s.run(None, {s.get_inputs()[0].name: np.zeros([1,3,320,320], np.float32)})[0]
    nc = y.shape[1] - 4
    print(f'    output shape: {y.shape}  (nc={nc})')
"
ok "ONNX models load and run"

# Optional TRT conversion
if (( IS_JETSON == 1 )) && [[ "${1:-}" != "--no-trt" ]]; then
    DO_TRT=0
    if [[ "${1:-}" == "--trt" ]]; then
        DO_TRT=1
    else
        read -p "Convert to TensorRT FP16 engines? (~5 min, ~3x faster) [y/N] " -n 1 ans
        echo
        [[ "$ans" =~ [yY] ]] && DO_TRT=1
    fi
    if (( DO_TRT == 1 )); then
        step "  Converting ONNX -> TensorRT"
        bash scripts/jetson_export_trt.sh
    else
        ok "Skipping TRT conversion (use ONNX runtime)"
    fi
fi

# ----------------------------------------------------------------------------
# 5. Smoke test on a sample image (any .jpg in myowntest/ or data/)
# ----------------------------------------------------------------------------
step "5/5  Smoke test"
SAMPLE="$(ls myowntest/*.jpg myowntest/*.jpeg data/images/*.jpg 2>/dev/null | head -1)"
if [[ -z "$SAMPLE" ]]; then
    warn "No sample image found (myowntest/*.jpg or data/images/*.jpg). Skipping smoke test."
else
    ok "Using sample: $SAMPLE"
    python3 scripts/jetson_inference_lite.py \
        --model weights/jetson/hold_n_320.onnx \
        --source "$SAMPLE" \
        --output /tmp/rcri_smoke.jpg \
        --conf 0.2 || { err "Smoke test failed"; exit 1; }
    ok "Smoke test result saved to /tmp/rcri_smoke.jpg"
fi

# ----------------------------------------------------------------------------
echo
echo "========================================"
echo "  Setup complete. Run live inference:"
echo "    # webcam, 6-class classifier (best for the demo)"
echo "    python3 scripts/jetson_inference_lite.py \\"
echo "        --model weights/jetson/class6_n_320.onnx \\"
echo "        --source 0 --conf 0.25"
echo
echo "    # or the hold-only detector (max recall)"
echo "    python3 scripts/jetson_inference_lite.py \\"
echo "        --model weights/jetson/hold_n_320.onnx \\"
echo "        --source 0 --conf 0.2"
echo "========================================"
