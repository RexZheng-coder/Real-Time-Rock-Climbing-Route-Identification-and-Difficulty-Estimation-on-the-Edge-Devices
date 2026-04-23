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


COLOR_PALETTE = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "yellow": (0, 255, 255),
    "orange": (0, 165, 255),
    "purple": (255, 0, 255),
    "cyan": (255, 255, 0),
    "black": (80, 80, 80),
    "white": (255, 255, 255),
    "unknown": (160, 160, 160),
}


def _count_by_color(detections):
    counts = {}
    for det in detections:
        color = det.color or "unknown"
        counts[color] = counts.get(color, 0) + 1
    return counts


def _top_color_scores(color_scores, limit=2):
    if not color_scores:
        return []
    return sorted(color_scores.items(), key=lambda item: item[1], reverse=True)[:limit]


def _label_color(color_name):
    return COLOR_PALETTE.get((color_name or "unknown").lower(), COLOR_PALETTE["unknown"])


def draw_color_debug(image, detections, color_conf_threshold):
    """
    Draw every detected hold with color confidence and second-best color.
    """
    debug = image.copy()

    for idx, det in enumerate(detections, 1):
        det_dict = det.to_dict() if hasattr(det, "to_dict") else dict(det)
        x1, y1, x2, y2 = det_dict["bbox"]
        color = det_dict.get("color") or "unknown"
        color_conf = float(det_dict.get("color_confidence", 0.0))
        color_scores = det_dict.get("color_scores", {})
        top_scores = _top_color_scores(color_scores)

        draw_color = _label_color(color)
        if color == "unknown" or color_conf < color_conf_threshold:
            draw_color = COLOR_PALETTE["unknown"]

        thickness = 3 if color_conf >= color_conf_threshold else 1
        cv2.rectangle(debug, (x1, y1), (x2, y2), draw_color, thickness)

        label = f"{idx}: {color} {color_conf:.2f}"
        if len(top_scores) > 1:
            label += f" | {top_scores[1][0]} {top_scores[1][1]:.2f}"

        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        label_y = max(0, y1 - label_size[1] - 8)
        label_x2 = min(debug.shape[1] - 1, x1 + label_size[0] + 6)
        cv2.rectangle(
            debug,
            (x1, label_y),
            (label_x2, label_y + label_size[1] + 8),
            draw_color,
            -1,
        )

        text_color = (0, 0, 0) if color == "white" else (255, 255, 255)
        cv2.putText(
            debug,
            label,
            (x1 + 3, label_y + label_size[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
            cv2.LINE_AA,
        )

    return debug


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

    color_debug = draw_color_debug(image, colored_detections, args.color_conf)
    annotated = visualizer.visualize_routes(
        image,
        routes,
        show_sequence=True,
        show_difficulty=False,
    )

    annotated_path = output_dir / f"{image_path.stem}_color_routes.jpg"
    color_debug_path = output_dir / f"{image_path.stem}_color_debug.jpg"
    holds_path = output_dir / f"{image_path.stem}_holds.json"
    routes_path = output_dir / f"{image_path.stem}_routes.json"
    summary_path = output_dir / f"{image_path.stem}_summary.json"

    cv2.imwrite(str(annotated_path), annotated)
    cv2.imwrite(str(color_debug_path), color_debug)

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
            "color_debug": str(color_debug_path),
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
