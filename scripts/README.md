# Scripts Directory

This directory contains the project's core algorithms, inference scripts, training scripts, and debugging utilities.

## Active Core Pipeline

These files form the main end-to-end route analysis path:

| File | Purpose |
| --- | --- |
| `hold_detector.py` | Loads YOLOv8 `.pt` or `.onnx` models and detects climbing holds |
| `color_recognizer.py` | Assigns route colors to detected holds using HSV thresholds |
| `route_aggregator.py` | Groups same-color holds into candidate climbing routes |
| `difficulty_estimator.py` | Estimates route difficulty from detected/clustered holds |
| `image_leveler.py` | Checks and optionally corrects image tilt based on hold layout |
| `pipeline.py` | Connects hold detection, color recognition, route grouping, and difficulty estimation |

For the current color-recognition and route-generation focus, prioritize `color_recognizer.py`, `route_aggregator.py`, and `route_visualizer.py`.

## Visualization And Route Analysis

| File | Purpose |
| --- | --- |
| `route_visualizer.py` | Draws routes, boxes, labels, and route sequence markers |
| `route_recognizer.py` | Older/alternate color-based route recognizer |
| `route_difficulty.py` | Alternate route difficulty estimator |
| `route_pipeline.py` | Alternate full route pipeline |
| `analyze_route.py` | Command-line route analysis helper |
| `color_route_demo.py` | Focused CLI demo for color recognition, route grouping, and annotated output |

## ONNX And Inference Utilities

| File | Purpose |
| --- | --- |
| `onnx_postprocess_fixed.py` | Current ONNX post-processing implementation for exported YOLO output |
| `onnx_yolo_postprocess.py` | Alternate ONNX post-processing implementation |
| `simple_onnx_postprocess.py` | Simpler experimental ONNX post-processing |
| `jetson_inference.py` | Jetson-oriented ONNX realtime inference |
| `realtime_inference.py` | Camera/video/image-directory inference |
| `pytorch_direct_inference.py` | Direct PyTorch inference experiment |
| `torch_hold_detector.py` | PyTorch detector without the Ultralytics wrapper |
| `pipeline_torch.py` | Alternate PyTorch-based full pipeline |

## Training And Export

| File | Purpose |
| --- | --- |
| `train.py` | YOLOv8n training script |
| `retrain_without_flip.py` | YOLOv8s retraining script without horizontal flip augmentation |
| `export_onnx.py` | ONNX export helper |
| `export_onnx_proper.py` | Preferred ONNX export helper using YOLO export |
| `monitor_training.py` | Training progress monitor |
| `merge_mixed_dataset.py` | Mixed dataset merge helper |
| `check_training.sh` | Training check shell helper |
| `start_training.sh` | Training launch shell helper |

## Debugging

| File | Purpose |
| --- | --- |
| `debug_detection.py` | Debugs detection and post-processing behavior |
| `debug_onnx_format.py` | Inspects ONNX output format |
| `diagnose_onnx.py` | Deeper ONNX output diagnosis |
| `analyze_model_output.py` | Prints ONNX model output value ranges |
| `integration_test.py` | Runs a small end-to-end pipeline check |
| `detect_holds.py` | Minimal command-line hold detection script |

## Recommended Cleanup

Split this directory after the final pipeline stabilizes:

```text
scripts/
├── core/
├── train/
├── inference/
├── debug/
└── legacy/
```

Until then, treat `pipeline.py` as the main integration path and avoid adding new parallel pipelines unless they are clearly experimental.

## Color Route Demo

Use this command while tuning color thresholds:

```bash
python scripts/color_route_demo.py \
  --image assets/sample_images/<image>.jpg \
  --model weights/yolov8s_final/best.pt \
  --output outputs/color_route_demo
```

The script writes an annotated image plus hold, route, and summary JSON files.
It also writes `<image>_color_debug.jpg`, which labels every detected hold with
the recognized color, confidence, and second-best color score.
