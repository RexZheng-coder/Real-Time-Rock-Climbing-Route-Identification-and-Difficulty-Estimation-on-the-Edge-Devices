#!/usr/bin/env bash
# Convert ONNX -> TensorRT engine on a Jetson Nano.
# Run this script ON THE NANO after copying weights/jetson/*.onnx onto it.
#
# Usage:
#   bash scripts/jetson_export_trt.sh                 # converts both hold + class
#   bash scripts/jetson_export_trt.sh hold            # hold only
#   bash scripts/jetson_export_trt.sh class           # class only
#   bash scripts/jetson_export_trt.sh hold fp32       # disable fp16

set -e

TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights/jetson}"
WORKSPACE_MB="${WORKSPACE_MB:-1024}"

if [[ ! -x "$TRTEXEC" ]]; then
    echo "trtexec not found at $TRTEXEC"
    echo "JetPack ships it at /usr/src/tensorrt/bin/trtexec — check your install."
    exit 1
fi

PRECISION_FLAG="--fp16"
if [[ "${2:-}" == "fp32" ]]; then PRECISION_FLAG=""; fi

convert () {
    local name="$1"
    # "class" is shorthand for the 6-class file shipped in weights/jetson.
    local stem="${name}_n_320"
    [[ "$name" == "class" ]] && stem="class6_n_320"
    local onnx="$WEIGHTS_DIR/${stem}.onnx"
    local engine="$WEIGHTS_DIR/${stem}.engine"
    if [[ ! -f "$onnx" ]]; then
        echo "skip $name: $onnx not found"
        return
    fi
    echo "=== $name : $onnx -> $engine ==="
    "$TRTEXEC" \
        --onnx="$onnx" \
        --saveEngine="$engine" \
        $PRECISION_FLAG \
        --workspace="$WORKSPACE_MB" \
        --verbose 2>&1 | tail -20
    echo "Wrote $engine ($(du -h "$engine" | cut -f1))"
}

case "${1:-all}" in
    hold)  convert hold ;;
    class) convert class ;;
    all|"") convert hold; convert class ;;
    *) echo "unknown target: $1"; exit 1 ;;
esac

echo "Done. Engines are tied to this Jetson's GPU + TensorRT version — don't copy across devices."
