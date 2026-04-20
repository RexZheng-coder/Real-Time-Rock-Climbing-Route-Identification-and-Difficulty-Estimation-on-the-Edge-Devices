# Config Directory

This directory stores project configuration files. Configuration should describe paths, dataset metadata, color thresholds, and model choices without hard-coding machine-specific assumptions in Python scripts.

## Files

| File | Purpose |
| --- | --- |
| `colors.yaml` | HSV color ranges and parameters used by `scripts/color_recognizer.py` |
| `data.yaml` | YOLOv8 dataset configuration for the main 5-class hold dataset |
| `data_mac.yaml` | Alternate local dataset configuration |
| `data_mixed.yaml` | Dataset configuration for mixed/unknown hold experiments |
| `model_paths.yaml` | Central registry for default PyTorch, ONNX, and pretrained model paths |

## Important Notes

- Dataset configs should use relative paths from the repository root, for example `path: data`.
- Color recognition work should primarily update `colors.yaml`.

## Recommended Cleanup

- Make `app.py`, tests, and command-line scripts read from `model_paths.yaml`.
- Replace local absolute dataset paths with relative paths.
- Keep color-recognition tuning in `colors.yaml` instead of embedding thresholds in Python code.
