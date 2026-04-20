# Weights Directory

This directory stores trained model artifacts used for detection and deployment.

## Files And Folders

| Path | Purpose |
| --- | --- |
| `yolov8s_final/best.pt` | Final PyTorch YOLOv8s model, useful for accurate local inference |
| `yolov8s_final/best.onnx` | Final ONNX YOLOv8s model, useful for portable inference |
| `models/yolov8n_fast/best.onnx` | Faster YOLOv8n ONNX model |
| `models/yolov8n_fast/info.json` | Metadata and metrics for the fast model |
| `models/yolov8s_balanced/best.onnx` | Balanced YOLOv8s ONNX model |
| `models/yolov8s_balanced/info.json` | Metadata and metrics for the balanced model |
| `models/yolov8m_accurate/best.onnx` | Larger YOLOv8m ONNX model |
| `models/yolov8m_accurate/info.json` | Metadata and metrics for the accurate model |
| `models/best.onnx` | Compatibility/default ONNX model |
| `pretrained/yolov8n.pt` | YOLOv8n base pretrained weight |
| `pretrained/yolov8s.pt` | YOLOv8s base pretrained weight |
| `pretrained/yolov8m.pt` | YOLOv8m base pretrained weight |

## Recommended Model Path Policy

Use `weights/yolov8s_final/best.pt` as the default PyTorch model and `weights/yolov8s_final/best.onnx` as the default ONNX model unless benchmarking shows another model is better for a specific demo.

## Recommended Cleanup

- Make all scripts read model paths from `config/model_paths.yaml`.
- Avoid hard-coded references to `weights/best.pt` and `weights/best.onnx` unless those files actually exist.
- Store large model files externally if repository size becomes a submission issue.
- Keep `info.json` files next to each model so model choice is explainable in the report.
