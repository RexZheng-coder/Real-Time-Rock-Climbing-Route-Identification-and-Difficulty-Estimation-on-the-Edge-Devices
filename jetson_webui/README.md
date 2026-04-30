# Jetson Browser UI

This directory contains an isolated Flask front end for the Jetson-safe inference path.

It does not modify the original:

- `app.py`
- `app_video.py`
- `notebooks/`

## What it uses

- `scripts/jetson_inference_lite.py`
- `scripts/color_recognizer.py`
- `scripts/route_aggregator.py`
- `scripts/route_visualizer.py`
- `scripts/difficulty_estimator.py`

## Install

On Jetson or inside the existing Jetson Docker image:

```bash
python3 -m pip install -r jetson_webui/requirements.txt
```

## Run

From the repo root:

```bash
python3 jetson_webui/app.py
```

Then open:

```text
http://<jetson-ip>:5001
```

## Notes

- Uploads are stored under `jetson_webui/runtime/uploads/`
- Analysis outputs are stored under `jetson_webui/runtime/results/`
- The UI prefers `weights/jetson/class6_n_320.*` or `class_n_320.*` for route and difficulty analysis
- `hold_n_320.*` still works, but route difficulty will be less informative because hold type labels are unavailable
