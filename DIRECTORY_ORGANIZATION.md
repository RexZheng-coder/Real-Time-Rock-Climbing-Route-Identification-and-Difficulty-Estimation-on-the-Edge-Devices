# Project Directory Organization

This document explains the current repository layout and proposes a cleaner target structure for the RCRI project.

## Current Top-Level Layout

| Path | Purpose | Current status |
| --- | --- | --- |
| `app.py` | Streamlit demo entry point for image upload and hold detection | Active demo entry, but model paths need cleanup |
| `scripts/` | Core algorithms, training helpers, debugging tools, route analysis modules | Active, kept in place to preserve imports |
| `config/` | Dataset, model, and color-recognition configuration files | Active, includes central model path registry |
| `data/` | Dataset metadata and backup image/label folders | Large data area; should stay separated from code |
| `weights/` | Trained YOLOv8 weights and model metadata | Active; should be the single source of model paths |
| `outputs/` | Generated videos, JSON outputs, visualizations | Generated artifacts; should not be mixed with source |
| `utils/` | Shared utility helpers | Small helper area |
| `notebooks/` | Exploratory notebooks and realtime inference demos | Organized from previous root-level notebooks |
| `docs/` | Project notes, architecture docs, model notes, proposal PDFs | Organized from previous root-level docs |
| `assets/` | Source videos and sample images for demos/manual tests | Organized from previous root-level media |

## Recommended Target Layout

```text
RCRI/
├── README.md
├── DIRECTORY_ORGANIZATION.md
├── requirements.txt
├── app.py
├── config/
│   ├── README.md
│   ├── colors.yaml
│   ├── data.yaml
│   └── model_paths.yaml
├── scripts/
│   ├── README.md
│   ├── hold_detector.py
│   ├── color_recognizer.py
│   ├── route_aggregator.py
│   ├── route_visualizer.py
│   ├── difficulty_estimator.py
│   ├── pipeline.py
│   ├── train/
│   ├── debug/
│   └── legacy/
├── utils/
│   ├── README.md
│   └── data_utils.py
├── data/
│   ├── README.md
│   ├── data.yaml
│   ├── images/
│   └── labels/
├── weights/
│   ├── README.md
│   ├── yolov8s_final/
│   ├── models/
│   └── pretrained/
├── outputs/
│   └── README.md
├── notebooks/
│   ├── README.md
│   ├── rcri_realtime_inference.ipynb
│   └── difficulty_analysis.ipynb
├── assets/
│   ├── README.md
│   ├── videos/
│   └── sample_images/
└── docs/
    ├── README.md
    ├── ARCHITECTURE.md
    ├── PROJECT_STRUCTURE.md
    ├── MODEL_MANAGEMENT.md
    └── OPTIMIZATION_GUIDE.md
```

## Remaining Cleanup Priorities

1. Split `scripts/` into active modules, training scripts, debugging scripts, and legacy experiments only after imports are stabilized.
2. Keep generated files under `outputs/` and avoid committing unnecessary generated artifacts.
3. Add a small route-generation demo script that outputs annotated images and JSON to `outputs/`.
4. Review older documents in `docs/` and update historical paths only if they are used in the final report.

## Suggested Ownership For Color Recognition And Route Generation

For the current project focus, the most important files are:

| File | Role |
| --- | --- |
| `scripts/color_recognizer.py` | Assigns route color labels to detected holds |
| `config/colors.yaml` | Defines HSV color thresholds and recognition parameters |
| `scripts/route_aggregator.py` | Groups same-color holds into candidate routes |
| `scripts/route_visualizer.py` | Draws boxes, route lines, and sequence numbers |
| `scripts/pipeline.py` | Connects detection, color recognition, grouping, and difficulty estimation |
| `app.py` | User-facing demo that should eventually show full route results |

These files should be treated as the active route-generation path. Older alternatives such as `route_recognizer.py`, `route_pipeline.py`, and `pipeline_torch.py` can remain for reference, but should be marked as legacy or experimental after the final pipeline is chosen.
