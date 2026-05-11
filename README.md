# RCRI: Real-time Climbing Route Identification and Difficulty Estimation

RCRI is an edge-deployable computer vision system for indoor rock climbing walls. Given a wall image or live camera stream, it detects climbing holds, classifies hold types, recognizes hold colors, groups holds into routes, and estimates a per-route V-grade difficulty score. The project is designed around a Jetson Nano deployment path while also supporting local development on macOS/Linux.

The system combines three YOLOv8-based perception stages with classical color analysis and rule-based route difficulty estimation:

1. Hold detection: locate all climbing holds.
2. Hold type classification: classify holds as `Crimp`, `Jug`, `Pinch`, `Pocket`, `Sloper`, or `Volume`.
3. Route grouping: recognize hold colors and group same-color holds into routes.
4. Difficulty estimation: compute route features such as hold type, spacing, count, lateral span, continuity, and size variation.
5. Visualization: show detections, route overlays, route summaries, and realtime camera output in a browser UI or notebook.

## Highlights

- Runs on NVIDIA Jetson Nano with JetPack 4.6 / L4T-ML.
- Includes local Streamlit UI, Jetson-safe Flask WebUI, CLI inference scripts, and Jupyter notebooks.
- Supports `.pt` models for local development and `.onnx` / TensorRT `.engine` models for Jetson deployment.
- Includes trained YOLOv8 model weights under `weights/`.
- Provides image upload analysis and realtime camera inference.
- Estimates route difficulty with interpretable sub-scores rather than only returning detections.
- Reported Jetson performance: 12 FPS for single-stage hold detection and 5 FPS for the full merged 6-class pipeline.

## Project Artifacts

- Final report PDF: `report/rcri_final_report.pdf`
- Final presentation: https://docs.google.com/presentation/d/1Ae_dAR2c1O4BLgVYorfgZia2ZfCD8xdA/edit?usp=sharing&ouid=112903415367030104619&rtpof=true&sd=true

## Repository Structure

```text
.
|-- app.py                         # Local Streamlit dashboard
|-- app_video.py                   # Video-oriented Streamlit / demo interface
|-- Dockerfile                     # Jetson Nano Docker image
|-- docker-compose.yml             # Optional Jetson Docker Compose setup
|-- requirements.txt               # Local Python dependencies
|-- config/
|   |-- colors.yaml                # HSV color thresholds
|   |-- data.yaml                  # 5-class hold type dataset config
|   |-- data_6class.yaml           # 6-class hold + volume dataset config
|   |-- data_holdonly.yaml         # Hold-only detection dataset config
|   `-- data_volume.yaml           # Volume detector dataset config
|-- docs/
|   |-- ARCHITECTURE.md            # Pipeline architecture notes
|   |-- DATASET_ANALYSIS.md        # Dataset notes
|   `-- proposal artifacts
|-- jetson_webui/
|   |-- app.py                     # Flask WebUI for Jetson-safe inference
|   |-- templates/                 # Browser UI templates
|   |-- static/                    # Browser UI styles
|   `-- runtime/                   # Upload/result runtime folders
|-- notebooks/
|   |-- rcri_realtime_inference.ipynb
|   `-- difficulty_analysis.ipynb
|-- report/
|   `-- rcri_final_report.pdf       # Final project report
|-- scripts/
|   |-- jetson_inference_lite.py   # ONNX/TensorRT Jetson inference runner
|   |-- pipeline.py                # End-to-end image pipeline
|   |-- hold_detector.py           # Hold detector wrapper
|   |-- color_recognizer.py        # HSV color recognition
|   |-- route_aggregator.py        # Color-based route grouping
|   |-- route_visualizer.py        # Route overlay rendering
|   |-- difficulty_estimator.py    # Difficulty score and V-grade mapping
|   |-- realtime_inference.py      # Local camera/video/image-dir runner
|   |-- train_stage1_hold.py       # Hold-only training script
|   |-- train_stage2_6class.py     # 6-class training script
|   |-- train_volume_all.py        # Volume detector training script
|   |-- jetson_export_trt.sh       # TensorRT export helper
|   `-- integration_test.py        # Basic integration test
|-- utils/
|   `-- data_utils.py
`-- weights/
    |-- *.pt                       # Local PyTorch/Ultralytics models
    |-- jetson/*.onnx              # Jetson-ready ONNX models
    `-- models/*/best.onnx         # Additional ONNX exports
```

## Model Files

The repository includes both local-development and Jetson-deployment weights.

### Local `.pt` models

These are used by the Streamlit dashboard when `ultralytics` is available:

| File | Purpose |
| --- | --- |
| `weights/best_hold_n.pt` | Fast hold detector |
| `weights/best_hold_s.pt` | Balanced hold detector |
| `weights/best_hold_m.pt` | Accurate hold detector |
| `weights/best_class_n.pt` | Fast 5-class hold type classifier |
| `weights/best_class_s.pt` | Balanced 5-class hold type classifier |
| `weights/best_class_m.pt` | Accurate 5-class hold type classifier |
| `weights/best_6class_n.pt` | Fast 6-class classifier including Volume |
| `weights/best_6class_s.pt` | Balanced 6-class classifier including Volume |
| `weights/best_6class_m.pt` | Accurate 6-class classifier including Volume |
| `weights/best_volume_n.pt` | Fast volume detector |
| `weights/best_volume_s.pt` | Balanced volume detector |

### Jetson `.onnx` models

These are preferred on Jetson Nano because JetPack 4.6 uses Python 3.6, while modern Ultralytics releases target newer Python versions.

| File | Purpose |
| --- | --- |
| `weights/jetson/hold_n_320.onnx` | Fast hold detector at 320 input size |
| `weights/jetson/hold_n_416.onnx` | Fast hold detector at 416 input size |
| `weights/jetson/hold_s_416.onnx` | Balanced hold detector at 416 input size |
| `weights/jetson/class_n_320.onnx` | Fast 5-class hold type classifier |
| `weights/jetson/class_n_416.onnx` | Fast 5-class hold type classifier |
| `weights/jetson/class6_n_320.onnx` | Fast 6-class classifier |
| `weights/jetson/class6_n_416.onnx` | Fast 6-class classifier |
| `weights/jetson/volume_n_416.onnx` | Fast volume detector |

TensorRT `.engine` files can also be used by `scripts/jetson_inference_lite.py` if generated locally on the target Jetson.

## Reported Results

The following values summarize the final report results and are useful checkpoints when comparing new runs or retrained models.

### Dataset Summary

| Stage | Images | Source / Classes |
| --- | ---: | --- |
| Stage 1: Hold detection | 5,341 | CHV + CHD, remapped to one `Hold` class |
| Stage 2: 5-class classification | 1,040 | CHD; `Crimp`, `Jug`, `Pinch`, `Pocket`, `Sloper` |
| Stage 2: 6-class classification | 2,182 | CHV + CHD; 5 hold classes + `Volume` |
| Stage 3: Volume detection | 2,182 | CHV; volume-focused detection |

### Per-model Accuracy and Latency

| Task | Backbone | Train Images | mAP50 | mAP50-95 | Size | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hold detection | YOLOv8n | 5,341 | 0.789 | 0.574 | 6 MB | 12 ms |
| Hold detection, deployed | YOLOv8s | 5,341 | 0.825 | 0.580 | 22 MB | 22 ms |
| Hold detection | YOLOv8m | 5,341 | 0.835 | 0.589 | 50 MB | 33 ms |
| 5-class classification, deployed | YOLOv8n | 1,040 | 0.790 | 0.516 | 6 MB | 12 ms |
| 5-class classification | YOLOv8s | 1,040 | 0.763 | 0.494 | 22 MB | 22 ms |
| 5-class classification | YOLOv8m | 1,040 | 0.796 | 0.505 | 50 MB | 33 ms |
| Volume detection | YOLOv8n | 2,182 | 0.683 | 0.459 | 6 MB | 12 ms |

### Jetson Nano Realtime Benchmark

| Pipeline | Models | Input | Output | mAP50 | Latency / Frame | Live FPS | Peak Memory | Power |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1: Hold detection | YOLOv8s | 416 x 416 | 1 class: Hold | 0.825 | 83 ms | 12 FPS | 0.7 GB | 5 W |
| T2: 6-class merged | YOLOv8s + YOLOv8n class6 | 416 x 416 | 6 classes | 0.71 | 200 ms | 5 FPS | 1.0 GB | 5 W |

### Difficulty Scoring Weights

| Feature | Weight | Intuition |
| --- | ---: | --- |
| Hold type | 0.32 | Grip type difficulty |
| Spacing | 0.25 | Reach distance between holds |
| Continuity | 0.15 | Direction changes and zig-zag motion |
| Lateral span | 0.13 | Horizontal traversal extent |
| Hold count | 0.10 | Fewer holds usually means harder movement |
| Size variation | 0.05 | Diversity of grip sizes |

## Installation

### Local Development

Use this path for the Streamlit UI, local image testing, and training scripts.

```bash
cd /path/to/e6792-2026Spring-FinalProject-RCRI-hz3078-yj2923
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

If you use Conda instead:

```bash
conda create -n rcri python=3.10 -y
conda activate rcri
python3 -m pip install -r requirements.txt
```

### Jetson Nano Docker Environment

Use this path for Jetson Nano / JetPack 4.6 deployment.

```bash
cd /path/to/e6792-2026Spring-FinalProject-RCRI-hz3078-yj2923
sudo docker build -t rcri:jetson .
```

The Docker image is based on:

```text
nvcr.io/nvidia/l4t-ml:r32.7.1-py3
```

It includes CUDA, cuDNN, TensorRT, OpenCV, PyTorch, Jupyter tooling, Flask, and ONNX Runtime-compatible dependencies for the Jetson workflow.

## How to Run

### 1. Local Streamlit Dashboard

The main local UI is `app.py`.

```bash
streamlit run app.py
```

This dashboard supports:

- Hold detection
- Hold type classification
- Color recognition
- Route grouping
- Difficulty analysis
- Model selection among fast/balanced/accurate `.pt` weights

### 2. Jetson Browser WebUI

The Jetson WebUI is an isolated Flask app under `jetson_webui/`. It is designed to avoid breaking the original Streamlit app and notebook workflows.

Run inside the Jetson Docker image:

```bash
sudo docker run --rm -it --name rcri-webui --runtime nvidia -p 5001:5001 --device /dev/video0 -v $(pwd):/workspace/rcri -w /workspace/rcri rcri:jetson python3 jetson_webui/app.py
```

Open the browser at:

```text
http://<jetson-ip>:5001
```

For a local machine:

```bash
python3 -m pip install -r jetson_webui/requirements.txt
python3 jetson_webui/app.py
```

Then open:

```text
http://localhost:5001
```

The WebUI supports:

- Image upload analysis
- Route visualization
- Difficulty score display
- Model catalog scanning for `weights/*.pt` and `weights/jetson/*.{onnx,engine}`
- Realtime camera stream
- Camera stop/release endpoint to avoid locking `/dev/video0`

### 3. Jetson Jupyter Notebook

Start the Docker container in Jupyter mode:

```bash
sudo docker run --rm -it --name rcri-jetson --runtime nvidia -p 8888:8888 -v $(pwd):/workspace/rcri -w /workspace/rcri rcri:jetson
```

Open:

```text
http://<jetson-ip>:8888
```

Then run:

```text
notebooks/rcri_realtime_inference.ipynb
```

The notebook contains a Jetson-focused workflow with model fallback, image inference, camera inference, output viewing, and 6-class merged pipeline cells.

### 4. Jetson CLI Inference

Run a single ONNX model from camera:

```bash
sudo docker run --rm -it --runtime nvidia --device /dev/video0:/dev/video0 -v $(pwd):/workspace/rcri -w /workspace/rcri rcri:jetson python3 scripts/jetson_inference_lite.py --source 0 --model weights/jetson/hold_n_320.onnx
```

Run on an image:

```bash
python3 scripts/jetson_inference_lite.py --source path/to/image.jpg --model weights/jetson/hold_n_416.onnx --output outputs/result.jpg --no-display
```

Run on a video:

```bash
python3 scripts/jetson_inference_lite.py --source input.mp4 --model weights/jetson/hold_n_416.onnx --output outputs/result.mp4 --no-display
```

### 5. Local Realtime Runner

For a local camera/video/image directory workflow:

```bash
python3 scripts/realtime_inference.py --camera 0 --model weights/best_hold_s.pt
python3 scripts/realtime_inference.py --video input.mp4 --model weights/best_hold_s.pt --output outputs/out.mp4
python3 scripts/realtime_inference.py --image-dir myowntest --model weights/best_hold_s.pt --output-dir outputs
```

## Training

Training uses Ultralytics YOLOv8. Before training, update the dataset paths in `config/*.yaml` to match your local data layout.

Train a hold-only detector:

```bash
python3 scripts/train_stage1_hold.py
python3 scripts/train_stage1_hold.py s
python3 scripts/train_stage1_hold.py m
```

Train the 6-class hold classifier:

```bash
python3 scripts/train_stage2_6class.py
python3 scripts/train_stage2_6class.py s
python3 scripts/train_stage2_6class.py m
```

Train the volume detector:

```bash
python3 scripts/train_volume_all.py
```

Generic training entry:

```bash
python3 scripts/train.py --config config/data.yaml --model yolov8n --output runs/detect
```

The main dataset configurations are:

| Config | Classes |
| --- | --- |
| `config/data_holdonly.yaml` | `Hold` |
| `config/data.yaml` | `Crimp`, `Jug`, `Pinch`, `Pocket`, `Sloper` |
| `config/data_6class.yaml` | `Crimp`, `Jug`, `Pinch`, `Pocket`, `Sloper`, `Volume` |
| `config/data_volume.yaml` | `Hold`, `Volume` |

## Exporting to ONNX and TensorRT

Ultralytics export example:

```python
from ultralytics import YOLO

model = YOLO("weights/best_hold_s.pt")
model.export(format="onnx", imgsz=416, opset=12, simplify=True)
```

On Jetson, TensorRT engines should be built on the target device:

```bash
bash scripts/jetson_export_trt.sh
```

The inference runner can load either `.onnx` or `.engine` files:

```bash
python3 scripts/jetson_inference_lite.py --source 0 --model weights/jetson/hold_s_416.engine
```

## Pipeline Details

### Detection and Classification

The model stack supports multiple configurations:

- Hold-only detection for fast realtime use.
- 5-class hold classification for grip-type recognition.
- 6-class classification with Volume.
- Separate Volume detector with size filtering.

The Jetson-safe inference path is implemented in `scripts/jetson_inference_lite.py`. It avoids a dependency on modern Ultralytics at runtime and performs ONNX/TensorRT inference plus YOLOv8 post-processing directly.

### Color Recognition

`scripts/color_recognizer.py` converts each detected hold crop to HSV and applies configured color ranges from `config/colors.yaml`. It uses foreground masking, optional white-balance correction in the UI, and color-confidence thresholds to reduce wall-background noise.

### Route Grouping

`scripts/route_aggregator.py` groups detections by color and spatial continuity. Same-color holds are clustered into routes, short routes are filtered out, and orphan volumes can be attached to nearby routes.

### Difficulty Estimation

`scripts/difficulty_estimator.py` estimates route difficulty using interpretable features:

- Hold type
- Hold spacing
- Route continuity
- Lateral span
- Hold count
- Size variation

The output includes a numeric difficulty score and a mapped V-grade.

## Outputs

Typical outputs include:

- Detection overlays
- Color-debug images
- Route overlays with route arrows
- Per-route score cards
- Realtime MJPEG camera stream in the Flask UI
- Saved images/videos under `outputs/`
- WebUI runtime uploads/results under `jetson_webui/runtime/`

## Troubleshooting

### Flask import error involving Werkzeug

Use the pinned WebUI dependencies:

```bash
python3 -m pip install -r jetson_webui/requirements.txt
```

The Jetson Dockerfile pins:

```text
Flask==2.0.3
Werkzeug==2.0.3
```

### Camera device is busy

If `/dev/video0` is already held by an old container or process:

```bash
sudo docker ps
sudo docker stop <container_id_or_name>
```

The WebUI also exposes a stop/release action for the realtime camera stream.

### Container name already exists

Use a different name or stop the old container:

```bash
sudo docker stop rcri-jetson
sudo docker rm rcri-jetson
```

Then run again.

### Jetson cannot run modern Ultralytics

JetPack 4.6 uses Python 3.6. Prefer `weights/jetson/*.onnx` or generated TensorRT `.engine` files on Jetson. Use `.pt` files mainly for local development with Python 3.8+.

## Relevant Papers and Technical References

- YOLOv8 by Ultralytics: https://github.com/ultralytics/ultralytics
- YOLOv4: Optimal Speed and Accuracy of Object Detection: https://arxiv.org/abs/2004.10934
- NVIDIA TensorRT Developer Guide: https://docs.nvidia.com/deeplearning/tensorrt/
- ONNX: Open Neural Network Exchange: https://onnx.ai/
- SGDR: Stochastic Gradient Descent with Warm Restarts: https://arxiv.org/abs/1608.03983
- Decoupled Weight Decay Regularization: https://arxiv.org/abs/1711.05101
- ArUco fiducial marker detection paper: https://www.sciencedirect.com/science/article/pii/S0031320314000235

## Relevant Datasets and GitHub Projects

- ClimbingCrux hold detector with ArUco-based calibration: https://github.com/MysticDoll/climbingcrux_model
- Climbing Holds and Volumes dataset on Roboflow Universe: https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes
- Climbing Hold Detection dataset on Roboflow Universe: https://universe.roboflow.com/climbing-wall/climbingholddetection
- UCSD computer vision based indoor rock climbing analysis: https://kastner.ucsd.edu/ryan/wp-content/uploads/sites/5/2022/06/admin/rock-climbing-coach.pdf
- AI-driven route mapping for indoor climbing: https://ieeexplore.ieee.org/abstract/document/11404880

## Notes

- The included dataset YAML files may contain machine-specific paths from training. Update `path:` before retraining.
- Runtime folders such as `outputs/` and `jetson_webui/runtime/` are generated during inference.
- For Jetson CSI ribbon cameras, a more permissive Docker run command may be needed:

```bash
sudo docker run --rm -it --name rcri-webui --runtime nvidia --network host --privileged -v /tmp/argus_socket:/tmp/argus_socket -v $(pwd):/workspace/rcri -w /workspace/rcri rcri:jetson python3 jetson_webui/app.py
```
