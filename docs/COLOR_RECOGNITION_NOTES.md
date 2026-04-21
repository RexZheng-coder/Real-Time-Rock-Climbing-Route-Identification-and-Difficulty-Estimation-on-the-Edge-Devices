# Color Recognition Notes

This document tracks the current color-recognition and route-generation design. It is meant to support development, debugging, and final-report writing.

## Current Scope

The color module assumes hold detection has already produced bounding boxes. The active flow is:

```text
image
-> hold bbox detections
-> HSV color recognition per bbox
-> same-color route grouping
-> route path ordering and visualization
```

The hold detector can be replaced later when the team finishes the new model. The color-recognition code should remain model-agnostic as long as it receives `bbox`, `class_name`, and `confidence`.

## Main Files

| File | Role |
| --- | --- |
| `scripts/color_recognizer.py` | Assigns color labels and color-confidence scores to detected holds |
| `config/colors.yaml` | Stores HSV thresholds and foreground-filtering parameters |
| `scripts/route_aggregator.py` | Groups same-color holds into route candidates and produces path points |
| `scripts/route_visualizer.py` | Draws route paths and sequence labels |
| `scripts/color_route_demo.py` | CLI tool for debugging color recognition and route grouping |

## Recognition Strategy

For each detected hold bbox:

1. Clip the bbox to the image bounds.
2. Crop the center portion of the bbox using `center_crop_ratio`.
3. Apply an ellipse mask to reduce wall/background pixels near bbox corners.
4. Filter foreground pixels using saturation and value thresholds.
5. Score each configured HSV color range by valid-pixel coverage.
6. Return the highest-scoring color if it passes `color_confidence_threshold`; otherwise return `unknown`.

The output for each hold includes:

```json
{
  "bbox": [100, 200, 150, 250],
  "center": [125, 225],
  "color": "blue",
  "color_confidence": 0.64,
  "color_scores": {
    "blue": 0.64,
    "purple": 0.12,
    "white": 0.03
  }
}
```

## Debug Workflow

Run:

```bash
python scripts/color_route_demo.py \
  --image assets/sample_images/<image>.jpg \
  --model weights/yolov8s_final/best.pt \
  --output outputs/color_route_demo
```

The demo writes:

| Output | Purpose |
| --- | --- |
| `<image>_color_debug.jpg` | Shows every detected hold with color confidence and second-best color |
| `<image>_color_routes.jpg` | Shows grouped routes and route paths |
| `<image>_holds.json` | Per-hold bbox, center, color scores, and confidence |
| `<image>_routes.json` | Route groups, ordered holds, and path points |
| `<image>_summary.json` | Counts, color distribution, and output paths |

Use `color_debug.jpg` first when tuning thresholds. If hold colors look wrong there, tune `config/colors.yaml`. If hold colors look correct but route paths look wrong, tune `RouteAggregator` thresholds.

## Parameters To Tune

| Parameter | File | Effect |
| --- | --- | --- |
| `center_crop_ratio` | `config/colors.yaml` | Smaller values ignore more bbox edges/background |
| `use_ellipse_mask` | `config/colors.yaml` | Helps avoid bbox corners when holds are round/irregular |
| `min_saturation` | `config/colors.yaml` | Higher values reject gray/white wall pixels more aggressively |
| `min_value` | `config/colors.yaml` | Higher values reject shadow pixels |
| `max_value` | `config/colors.yaml` | Lower values reject overexposed pixels |
| `color_confidence_threshold` | `config/colors.yaml` | Higher values produce fewer but more confident colors |
| `--color-conf` | `color_route_demo.py` | Route grouping filter for recognized colors |
| `--max-horizontal-gap` | `color_route_demo.py` | Splits same-color holds into separate route candidates |

## Known Risks

- White and black holds are difficult because walls, chalk, shadows, and overexposure can look similar.
- Very small bboxes may not contain enough foreground pixels for stable color recognition.
- Strong colored lighting can shift HSV values.
- If the detector bbox is too loose, wall pixels may dominate despite center crop and ellipse masking.
- If the detector misses holds, route grouping can look fragmented even when color recognition is correct.

## Next Improvements

1. Add `--detections-json` support to `color_route_demo.py` so color recognition can be tuned with manual or cached boxes while the final detector is still training.
2. Collect a small set of representative wall images and save their debug outputs.
3. Record common color confusions and adjust HSV thresholds.
4. Consider Lab color distance or K-means dominant-color extraction if HSV thresholds are not stable enough.
5. Add small unit tests for known synthetic colors and route grouping edge cases.
