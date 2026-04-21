# RCRI: Climbing Hold Recognition and Route Intelligence

RCRI is a computer-vision project for indoor climbing route analysis. The system detects climbing holds from wall images or videos, recognizes hold colors, groups same-color holds into candidate routes, and estimates route difficulty from spatial and hold-type features.

This repository is for Columbia EECS E6792 Spring 2026 final project work.

## Core Features

- YOLOv8-based climbing hold detection.
- Support for PyTorch `.pt` and ONNX `.onnx` model inference.
- HSV-based hold color recognition.
- Same-color route grouping and path generation.
- Difficulty scoring and V-grade mapping.
- Streamlit image demo.
- Jetson/ONNX-oriented deployment experiments.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit demo:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

Run a simple detection test:

```bash
python test_detection.py
```

Run the color recognition and route grouping demo:

```bash
python scripts/color_route_demo.py \
  --image assets/sample_images/<image>.jpg \
  --model weights/yolov8s_final/best.pt \
  --output outputs/color_route_demo
```

## Recommended Model

The current default model artifacts are:

| Format | Path |
| --- | --- |
| PyTorch | `weights/yolov8s_final/best.pt` |
| ONNX | `weights/yolov8s_final/best.onnx` |

Additional model variants are documented in `weights/README.md` and registered in `config/model_paths.yaml`.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit demo entry point |
| `scripts/` | Detection, color recognition, route grouping, inference, training, and debugging scripts |
| `config/` | Dataset, color, and model path configuration |
| `weights/` | Trained model artifacts and model metadata |
| `data/` | Dataset metadata and local dataset backups |
| `assets/` | Source demo videos and sample images |
| `outputs/` | Generated videos, images, and JSON outputs |
| `notebooks/` | Exploratory notebooks |
| `docs/` | Architecture, model, proposal, and project notes |
| `utils/` | Shared helper utilities |

See `DIRECTORY_ORGANIZATION.md` for a detailed structure explanation and cleanup roadmap.

## Color Recognition And Route Generation

The active route-analysis path is:

```text
image
-> hold detection
-> color recognition
-> route grouping
-> route/path visualization
-> difficulty estimation
```

The main files for this work are:

| File | Role |
| --- | --- |
| `scripts/color_recognizer.py` | Assign route colors to detected holds |
| `config/colors.yaml` | HSV thresholds and recognition parameters |
| `scripts/route_aggregator.py` | Group same-color holds into route candidates |
| `scripts/route_visualizer.py` | Draw route boxes, lines, and sequence labels |
| `scripts/pipeline.py` | End-to-end image analysis pipeline |

## Documentation

Key supporting documents:

- `docs/ARCHITECTURE.md`
- `docs/PROJECT_STRUCTURE.md`
- `docs/MODEL_MANAGEMENT.md`
- `docs/MODELS_QUICK_REFERENCE.md`
- `docs/OPTIMIZATION_GUIDE.md`

## Notes

- Some older notes in `docs/` may still contain historical paths from development logs. New code should prefer `config/model_paths.yaml` and relative paths.
- Large datasets and generated outputs should be kept out of source control when possible.
