from __future__ import annotations

import base64
import copy
import json
import sys
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename


APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
RUNTIME_ROOT = APP_ROOT / "runtime"
UPLOAD_ROOT = RUNTIME_ROOT / "uploads"
RESULT_ROOT = RUNTIME_ROOT / "results"

for directory in (UPLOAD_ROOT, RESULT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "scripts"))

from color_recognizer import ColorRecognizer  # noqa: E402
from difficulty_estimator import DifficultyEstimator, GradeMapper, WALL_ANGLE_OPTIONS  # noqa: E402
from jetson_inference_lite import make_engine  # noqa: E402
from route_aggregator import RouteAggregator  # noqa: E402
from route_visualizer import RouteVisualizer  # noqa: E402


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLOR_PALETTE = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "yellow": (0, 255, 255),
    "orange": (0, 165, 255),
    "purple": (255, 0, 255),
    "cyan": (255, 255, 0),
    "black": (90, 90, 90),
    "white": (255, 255, 255),
    "unknown": (160, 160, 160),
}
FEATURE_LABELS = {
    "hold_type": "Hold Type",
    "hold_size_ratio": "Size Variation",
    "spacing": "Spacing",
    "hold_count": "Hold Count",
    "lateral_span": "Lateral Span",
    "continuity": "Continuity",
}


def discover_models() -> Dict[str, Dict[str, str]]:
    candidates = [
        ("class6_engine", "6-Class TensorRT", "weights/jetson/class6_n_320.engine", "Best for route + difficulty if exported on Jetson."),
        ("class6_onnx", "6-Class ONNX", "weights/jetson/class6_n_320.onnx", "Recommended default for route + difficulty."),
        ("class_engine", "5-Class TensorRT", "weights/jetson/class_n_320.engine", "Fast route analysis without Volume class."),
        ("class_onnx", "5-Class ONNX", "weights/jetson/class_n_320.onnx", "Good fallback when 6-class is unavailable."),
        ("hold_engine", "Hold-Only TensorRT", "weights/jetson/hold_n_320.engine", "Fastest detection-only mode."),
        ("hold_onnx", "Hold-Only ONNX", "weights/jetson/hold_n_320.onnx", "Detection-only fallback."),
    ]
    available = {}
    for key, label, rel_path, description in candidates:
        full_path = REPO_ROOT / rel_path
        if full_path.exists():
            available[key] = {
                "label": label,
                "path": rel_path,
                "description": description,
            }
    return available


MODEL_OPTIONS = discover_models()
DEFAULT_MODEL_KEY = next(
    (
        key
        for key in ("class6_engine", "class6_onnx", "class_engine", "class_onnx", "hold_engine", "hold_onnx")
        if key in MODEL_OPTIONS
    ),
    next(iter(MODEL_OPTIONS), ""),
)


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    @app.route("/", methods=["GET", "POST"])
    def index():
        form_data = default_form_data()
        analysis = None
        error = None

        if request.method == "POST":
            form_data = extract_form_data(request)
            upload = request.files.get("image")

            try:
                if not MODEL_OPTIONS:
                    raise RuntimeError("No Jetson ONNX or TensorRT models were found under weights/jetson/.")
                if upload is None or not upload.filename:
                    raise ValueError("Please choose an image to analyze.")
                if Path(upload.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                    raise ValueError("Unsupported file type. Use jpg, jpeg, png, bmp, or webp.")

                analysis = analyze_upload(upload, form_data)
            except Exception as exc:
                error = str(exc)

        return render_template(
            "index.html",
            model_options=MODEL_OPTIONS,
            wall_angles=list(WALL_ANGLE_OPTIONS.keys()),
            default_model_key=DEFAULT_MODEL_KEY,
            form_data=form_data,
            analysis=analysis,
            error=error,
        )

    return app


def default_form_data() -> Dict[str, object]:
    return {
        "model_key": DEFAULT_MODEL_KEY,
        "conf": 0.20,
        "color_conf": 0.25,
        "min_holds": 3,
        "max_gap_pct": 30,
        "wall_angle": "Vertical (90)",
        "white_balance": True,
    }


def extract_form_data(req) -> Dict[str, object]:
    data = default_form_data()
    data["model_key"] = req.form.get("model_key", DEFAULT_MODEL_KEY)
    data["conf"] = clamp_float(req.form.get("conf"), 0.20, 0.01, 0.90)
    data["color_conf"] = clamp_float(req.form.get("color_conf"), 0.25, 0.01, 0.99)
    data["min_holds"] = int(clamp_float(req.form.get("min_holds"), 3, 1, 20))
    data["max_gap_pct"] = clamp_float(req.form.get("max_gap_pct"), 30, 5, 80)
    data["wall_angle"] = req.form.get("wall_angle", "Vertical (90)")
    if data["wall_angle"] not in WALL_ANGLE_OPTIONS:
        data["wall_angle"] = "Vertical (90)"
    data["white_balance"] = req.form.get("white_balance") == "on"
    return data


def clamp_float(raw_value, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def analyze_upload(upload, form_data: Dict[str, object]) -> Dict[str, object]:
    model_key = form_data["model_key"]
    if model_key not in MODEL_OPTIONS:
        raise ValueError("Selected model is not available on this machine.")

    filename = secure_filename(upload.filename) or "upload.jpg"
    image_bytes = upload.read()
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the uploaded image.")

    run_id = uuid.uuid4().hex[:10]
    run_dir = RESULT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    upload_path = UPLOAD_ROOT / f"{run_id}_{filename}"
    upload_path.write_bytes(image_bytes)

    model_info = MODEL_OPTIONS[model_key]
    engine = load_engine(model_info["path"])
    engine.conf = float(form_data["conf"])

    detections = engine.detect(image)
    recognizer = build_color_recognizer(bool(form_data["white_balance"]), float(form_data["color_conf"]))
    colored_detections = recognizer.recognize(image, detections)

    aggregator = RouteAggregator(
        min_holds_per_route=int(form_data["min_holds"]),
        color_confidence_threshold=float(form_data["color_conf"]),
        max_horizontal_gap=float(form_data["max_gap_pct"]) / 100.0,
    )
    routes = aggregator.group_by_color(colored_detections, image_width=image.shape[1])

    estimator = DifficultyEstimator()
    difficulty_scores = {}
    route_cards = []

    for route_id, route in routes.items():
        route_payload = route.to_dict()
        score, features = estimator.estimate_from_detections(
            route_payload["holds"],
            image.shape[:2],
            wall_angle=form_data["wall_angle"],
        )
        grade = GradeMapper.score_to_grade(score)
        difficulty_scores[route_id] = score
        type_counts = Counter(hold.get("class_name", "Unknown") for hold in route_payload["holds"])
        route_cards.append(
            {
                "route_id": route_id,
                "color": route.color,
                "num_holds": route.num_holds,
                "score": round(score, 2),
                "grade": grade,
                "description": GradeMapper.get_grade_description(grade),
                "color_badge": color_chip(route.color),
                "feature_rows": build_feature_rows(features),
                "type_counts": dict(type_counts),
            }
        )

    route_cards.sort(key=lambda item: item["score"], reverse=True)

    visualizer = RouteVisualizer(
        line_thickness=max(2, min(image.shape[:2]) // 260),
        font_scale=max(0.45, min(image.shape[:2]) / 1500.0),
        font_thickness=max(1, min(image.shape[:2]) // 900),
    )
    annotated = visualizer.visualize_routes(
        image,
        routes,
        show_sequence=True,
        show_difficulty=True,
        difficulty_scores=difficulty_scores,
    )
    color_debug = draw_color_debug(image, colored_detections, float(form_data["color_conf"]))

    original_path = run_dir / "original.jpg"
    routes_path = run_dir / "routes.jpg"
    debug_path = run_dir / "color_debug.jpg"
    cv2.imwrite(str(original_path), image)
    cv2.imwrite(str(routes_path), annotated)
    cv2.imwrite(str(debug_path), color_debug)

    payload = {
        "run_id": run_id,
        "file_name": filename,
        "model": model_info,
        "image_shape": {"height": int(image.shape[0]), "width": int(image.shape[1])},
        "settings": form_data,
        "num_detections": len(detections),
        "num_routes": len(route_cards),
        "routes": route_cards,
        "detections": [normalize_detection(det) for det in colored_detections],
    }
    (run_dir / "analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "run_id": run_id,
        "file_name": filename,
        "model_label": model_info["label"],
        "model_path": model_info["path"],
        "summary_cards": build_summary_cards(image, detections, route_cards),
        "route_cards": route_cards,
        "routes_image": image_to_data_uri(annotated),
        "debug_image": image_to_data_uri(color_debug),
        "original_image": image_to_data_uri(image),
        "color_counts": build_color_counts(colored_detections),
        "note": build_analysis_note(model_info["path"], len(route_cards)),
    }


def build_summary_cards(image: np.ndarray, detections: List[Dict], route_cards: List[Dict]) -> List[Dict[str, str]]:
    scores = [route["score"] for route in route_cards]
    grades = [route["grade"] for route in route_cards]
    return [
        {"label": "Image Size", "value": f"{image.shape[1]} x {image.shape[0]}"},
        {"label": "Detections", "value": str(len(detections))},
        {"label": "Routes", "value": str(len(route_cards))},
        {"label": "Hardest Grade", "value": grades[0] if grades else "N/A"},
        {"label": "Avg Difficulty", "value": f"{np.mean(scores):.2f}/10" if scores else "N/A"},
    ]


def build_analysis_note(model_path: str, route_count: int) -> str:
    if "hold_n" in model_path:
        return "Hold-only models can still visualize colored routes, but difficulty is less informative because hold type labels are unavailable."
    if route_count == 0:
        return "No routes passed the current grouping thresholds. Try lowering color confidence or reducing the minimum holds per route."
    return "This view is isolated under jetson_webui/ and does not modify the original Streamlit or notebook workflow."


def build_color_counts(colored_detections) -> List[Dict[str, object]]:
    counts = Counter((det.color or "unknown") for det in colored_detections)
    total = max(1, sum(counts.values()))
    rows = []
    for color_name, count in counts.most_common():
        rows.append(
            {
                "name": color_name,
                "count": count,
                "pct": round(100.0 * count / total, 1),
                "swatch": color_chip(color_name),
            }
        )
    return rows


def build_feature_rows(features: Dict[str, float]) -> List[Dict[str, object]]:
    rows = []
    for key in ("hold_type", "hold_size_ratio", "spacing", "hold_count", "lateral_span", "continuity"):
        value = float(features.get(key, 0.0))
        rows.append(
            {
                "label": FEATURE_LABELS[key],
                "value": round(value, 2),
                "width_pct": max(4, min(100, int(round(value * 10)))),
            }
        )
    return rows


def normalize_detection(det) -> Dict[str, object]:
    det_dict = det.to_dict() if hasattr(det, "to_dict") else dict(det)
    return {
        "class_name": det_dict.get("class_name", "Unknown"),
        "confidence": float(det_dict.get("confidence", 0.0)),
        "bbox": [int(v) for v in det_dict.get("bbox", [0, 0, 0, 0])],
        "color": det_dict.get("color", "unknown"),
        "color_confidence": float(det_dict.get("color_confidence", 0.0)),
    }


def build_color_recognizer(white_balance: bool, color_conf: float) -> ColorRecognizer:
    recognizer = ColorRecognizer(str(REPO_ROOT / "config/colors.yaml"))
    recognizer.params = copy.deepcopy(recognizer.params)
    recognizer.params.setdefault("preprocessing", {})
    recognizer.params["preprocessing"]["white_balance"] = white_balance
    recognizer.params["color_confidence_threshold"] = color_conf
    return recognizer


@lru_cache(maxsize=6)
def load_engine(model_rel_path: str):
    return make_engine(str(REPO_ROOT / model_rel_path), conf=0.20)


def image_to_data_uri(image_bgr: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Could not encode image for browser preview.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def color_chip(color_name: str) -> str:
    bgr = COLOR_PALETTE.get((color_name or "unknown").lower(), COLOR_PALETTE["unknown"])
    return f"rgb({bgr[2]}, {bgr[1]}, {bgr[0]})"


def top_color_scores(color_scores: Dict[str, float], limit: int = 2) -> List[Tuple[str, float]]:
    if not color_scores:
        return []
    return sorted(color_scores.items(), key=lambda item: item[1], reverse=True)[:limit]


def draw_color_debug(image: np.ndarray, detections, threshold: float) -> np.ndarray:
    debug = image.copy()
    for idx, det in enumerate(detections, 1):
        det_dict = det.to_dict() if hasattr(det, "to_dict") else dict(det)
        x1, y1, x2, y2 = det_dict["bbox"]
        color_name = det_dict.get("color") or "unknown"
        confidence = float(det_dict.get("color_confidence", 0.0))
        top_scores = top_color_scores(det_dict.get("color_scores", {}))

        draw_color = COLOR_PALETTE.get(color_name.lower(), COLOR_PALETTE["unknown"])
        if color_name == "unknown" or confidence < threshold:
            draw_color = COLOR_PALETTE["unknown"]

        thickness = 3 if confidence >= threshold else 1
        cv2.rectangle(debug, (x1, y1), (x2, y2), draw_color, thickness)

        label = f"{idx}: {color_name} {confidence:.2f}"
        if len(top_scores) > 1:
            label += f" | {top_scores[1][0]} {top_scores[1][1]:.2f}"

        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        label_y = max(0, y1 - label_size[1] - 8)
        cv2.rectangle(
            debug,
            (x1, label_y),
            (min(debug.shape[1] - 1, x1 + label_size[0] + 8), label_y + label_size[1] + 8),
            draw_color,
            -1,
        )
        text_color = (0, 0, 0) if color_name == "white" else (255, 255, 255)
        cv2.putText(
            debug,
            label,
            (x1 + 4, label_y + label_size[1] + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            text_color,
            1,
            cv2.LINE_AA,
        )
    return debug


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
