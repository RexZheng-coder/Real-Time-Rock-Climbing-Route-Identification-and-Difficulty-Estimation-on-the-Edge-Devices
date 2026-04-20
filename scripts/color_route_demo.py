#!/usr/bin/env python3
"""
Color route demo.

Runs hold detection, color recognition, same-color route grouping, and route
visualization on one image. This script is intended for fast iteration on
`config/colors.yaml` and route grouping thresholds.

Example:
  python scripts/color_route_demo.py \
    --image assets/sample_images/example.jpg \
    --model weights/yolov8s_final/best.pt \
    --output outputs/color_route_demo
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))

from hold_detector import HoldDetector
from color_recognizer import ColorRecognizer
from route_aggregator import RouteAggregator
from route_visualizer import RouteVisualizer


def _count_by_color(detections):
    counts = {}
    for det in detections:
        color = det.color or "unknown"
        counts[color] = counts.get(color, 0) + 1
    return counts


def run_color_route_demo(args):
    image_path = Path(args.image)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    detector = HoldDetector(args.model, conf_threshold=args.conf)
    recognizer = ColorRecognizer(args.colors)
    aggregator = RouteAggregator(
        min_holds_per_route=args.min_holds,
        color_confidence_threshold=args.color_conf,
        max_horizontal_gap=args.max_horizontal_gap,
    )
    visualizer = RouteVisualizer()

    detections = detector.detect(str(image_path), conf=args.conf)
    colored_detections = recognizer.recognize(image, detections)
    routes = aggregator.group_by_color(colored_detections, image_width=image.shape[1])

    annotated = visualizer.visualize_routes(
        image,
        routes,
        show_sequence=True,
        show_difficulty=False,
    )

    annotated_path = output_dir / f"{image_path.stem}_color_routes.jpg"
    holds_path = output_dir / f"{image_path.stem}_holds.json"
    routes_path = output_dir / f"{image_path.stem}_routes.json"
    summary_path = output_dir / f"{image_path.stem}_summary.json"

    cv2.imwrite(str(annotated_path), annotated)

    holds_json = [det.to_dict() for det in colored_detections]
    routes_json = {route_id: route.to_dict() for route_id, route in routes.items()}
    summary_json = {
        "image": str(image_path),
        "model": args.model,
        "num_detections": len(detections),
        "num_colored_holds": len(colored_detections),
        "num_routes": len(routes),
        "color_distribution": _count_by_color(colored_detections),
        "outputs": {
            "annotated": str(annotated_path),
            "holds": str(holds_path),
            "routes": str(routes_path),
        },
    }

    holds_path.write_text(json.dumps(holds_json, indent=2), encoding="utf-8")
    routes_path.write_text(json.dumps(routes_json, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    print(json.dumps(summary_json, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Run color recognition and route grouping on one image.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--model", default="weights/yolov8s_final/best.pt", help="YOLO model path.")
    parser.add_argument("--colors", default="config/colors.yaml", help="Color config path.")
    parser.add_argument("--output", default="outputs/color_route_demo", help="Output directory.")
    parser.add_argument("--conf", type=float, default=0.05, help="Hold detection confidence threshold.")
    parser.add_argument("--color-conf", type=float, default=0.25, help="Color confidence threshold.")
    parser.add_argument("--min-holds", type=int, default=2, help="Minimum holds per route.")
    parser.add_argument("--max-horizontal-gap", type=float, default=0.4, help="Max route horizontal span as image-width ratio.")
    return parser.parse_args()


if __name__ == "__main__":
    run_color_route_demo(parse_args())
