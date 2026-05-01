import base64
import copy
import importlib.util
import json
import re
import sys
import threading
import time
import uuid
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, Response, render_template, request, stream_with_context
from werkzeug.utils import secure_filename


APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
RUNTIME_ROOT = APP_ROOT / "runtime"
UPLOAD_ROOT = RUNTIME_ROOT / "uploads"
RESULT_ROOT = RUNTIME_ROOT / "results"

for directory in (UPLOAD_ROOT, RESULT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import jetson_inference_lite as jetson_lite  # noqa: E402
from color_recognizer import ColorRecognizer  # noqa: E402
from difficulty_estimator import DifficultyEstimator, GradeMapper, WALL_ANGLE_OPTIONS  # noqa: E402
from jetson_inference_lite import MergedEngine, _ORT_AVAILABLE, _TRT_AVAILABLE, make_engine  # noqa: E402
from pose_feedback.pipeline import analyze_pose_snapshot as run_pose_snapshot  # noqa: E402
from route_aggregator import RouteAggregator  # noqa: E402
from route_visualizer import RouteVisualizer  # noqa: E402


_TORCH_YOLO_AVAILABLE = importlib.util.find_spec("ultralytics") is not None
_REALTIME_LOCK = threading.Lock()
_ACTIVE_REALTIME_STOP = None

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
FAMILY_META = {
    "merged": {
        "title": "Merged Pipelines",
        "subtitle": "Volume-aware stacks that combine a hold+volume detector with a 5-class classifier.",
    },
    "full": {
        "title": "Full Route Models",
        "subtitle": "Single-pass route models, including Jetson exports and root-level training .pt weights.",
    },
    "classifier": {
        "title": "Classifier Models",
        "subtitle": "5-class hold classifiers for Crimp / Jug / Pinch / Pocket / Sloper labeling.",
    },
    "primary": {
        "title": "Primary Detectors",
        "subtitle": "Hold-only or Hold+Volume detectors for quick overlays and merged pipeline inputs.",
    },
    "legacy": {
        "title": "Other Weights",
        "subtitle": "Compatible root-level weights that do not match the standard RCRI naming pattern.",
    },
}
FAMILY_ORDER = {
    "merged": 0,
    "full": 1,
    "classifier": 2,
    "primary": 3,
    "legacy": 4,
}


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    @app.route("/", methods=["GET", "POST"])
    def index():
        model_registry, model_sections = get_model_catalog()
        default_key = choose_default_model_key(model_registry)
        form_data = default_form_data(default_key)
        realtime_form = extract_realtime_data(request.args, default_key)
        pose_form = default_pose_data(default_key)
        analysis = None
        error = None

        if request.method == "POST":
            form_data = extract_form_data(request, default_key)
            upload = request.files.get("image")

            try:
                if not model_registry:
                    raise RuntimeError("No compatible models were found for jetson_webui.")
                if upload is None or not upload.filename:
                    raise ValueError("Please choose an image to analyze.")
                if Path(upload.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                    raise ValueError("Unsupported file type. Use jpg, jpeg, png, bmp, or webp.")
                analysis = analyze_upload(upload, form_data, model_registry)
            except Exception as exc:
                error = str(exc)

        return render_template(
            "index.html",
            model_registry=model_registry,
            model_sections=model_sections,
            pose_models=get_pose_model_catalog(),
            wall_angles=list(WALL_ANGLE_OPTIONS.keys()),
            default_model_key=default_key,
            form_data=form_data,
            analysis=analysis,
            error=error,
            pose_form=pose_form,
            pose_result=None,
            pose_error=None,
            active_mode="image",
            runtime_summary=build_runtime_summary(model_registry),
            realtime_form=realtime_form,
        )

    @app.route("/pose/analyze", methods=["POST"])
    def pose_analyze():
        model_registry, model_sections = get_model_catalog()
        default_key = choose_default_model_key(model_registry)
        pose_form = extract_pose_data(request, default_key)
        pose_result = None
        pose_error = None

        try:
            pose_result = analyze_pose_request(request, pose_form, model_registry)
        except Exception as exc:
            pose_error = str(exc)

        return render_template(
            "index.html",
            model_registry=model_registry,
            model_sections=model_sections,
            pose_models=get_pose_model_catalog(),
            wall_angles=list(WALL_ANGLE_OPTIONS.keys()),
            default_model_key=default_key,
            form_data=default_form_data(default_key),
            analysis=None,
            error=None,
            pose_form=pose_form,
            pose_result=pose_result,
            pose_error=pose_error,
            active_mode="pose",
            runtime_summary=build_runtime_summary(model_registry),
            realtime_form=default_realtime_data(default_key),
        )

    @app.route("/realtime/feed")
    def video_feed():
        model_registry, _ = get_model_catalog()
        default_key = choose_default_model_key(model_registry)
        realtime_form = extract_realtime_data(request.args, default_key)

        return Response(
            stream_with_context(generate_realtime_stream(realtime_form, model_registry)),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @app.route("/realtime/stop", methods=["POST"])
    def stop_realtime():
        stop_active_realtime_stream()
        return Response(status=204)

    return app


def default_form_data(default_key: str) -> Dict[str, object]:
    return {
        "model_key": default_key,
        "conf": 0.20,
        "color_conf": 0.25,
        "min_holds": 3,
        "max_gap_pct": 30,
        "wall_angle": "Vertical (90)",
        "white_balance": True,
    }


def extract_form_data(req, default_key: str) -> Dict[str, object]:
    data = default_form_data(default_key)
    data["model_key"] = req.form.get("model_key", default_key)
    data["conf"] = clamp_float(req.form.get("conf"), 0.20, 0.01, 0.90)
    data["color_conf"] = clamp_float(req.form.get("color_conf"), 0.25, 0.01, 0.99)
    data["min_holds"] = int(clamp_float(req.form.get("min_holds"), 3, 1, 20))
    data["max_gap_pct"] = clamp_float(req.form.get("max_gap_pct"), 30, 5, 80)
    data["wall_angle"] = req.form.get("wall_angle", "Vertical (90)")
    if data["wall_angle"] not in WALL_ANGLE_OPTIONS:
        data["wall_angle"] = "Vertical (90)"
    data["white_balance"] = req.form.get("white_balance") == "on"
    return data


def default_realtime_data(default_key: str) -> Dict[str, object]:
    return {
        "model_key": default_key,
        "conf": 0.20,
        "camera_mode": "auto",
        "camera_id": 0,
        "width": 640,
        "height": 480,
        "max_fps": 8,
    }


def extract_realtime_data(req_args, default_key: str) -> Dict[str, object]:
    data = default_realtime_data(default_key)
    data["model_key"] = req_args.get("model_key", default_key)
    data["conf"] = clamp_float(req_args.get("conf"), 0.20, 0.01, 0.90)
    data["camera_mode"] = req_args.get("camera_mode", "auto")
    if data["camera_mode"] not in {"auto", "usb", "csi"}:
        data["camera_mode"] = "auto"
    data["camera_id"] = int(clamp_float(req_args.get("camera_id"), 0, 0, 8))
    data["width"] = int(clamp_float(req_args.get("width"), 640, 320, 1920))
    data["height"] = int(clamp_float(req_args.get("height"), 480, 240, 1080))
    data["max_fps"] = clamp_float(req_args.get("max_fps"), 8, 1, 30)
    return data


def default_pose_data(default_key: str) -> Dict[str, object]:
    pose_models = get_pose_model_catalog()
    return {
        "pose_model": pose_models[0]["rel_path"] if pose_models else "weights/pose/yolov8n_pose_416.onnx",
        "hold_model_key": default_key,
        "pose_conf": 0.25,
        "keypoint_conf": 0.25,
        "hold_conf": 0.20,
        "match_distance_px": 90,
        "camera_mode": "auto",
        "camera_id": 0,
        "width": 640,
        "height": 480,
    }


def extract_pose_data(req, default_key: str) -> Dict[str, object]:
    data = default_pose_data(default_key)
    data["pose_model"] = req.form.get("pose_model", data["pose_model"])
    data["hold_model_key"] = req.form.get("hold_model_key", default_key)
    data["pose_conf"] = clamp_float(req.form.get("pose_conf"), 0.25, 0.01, 0.90)
    data["keypoint_conf"] = clamp_float(req.form.get("keypoint_conf"), 0.25, 0.01, 0.90)
    data["hold_conf"] = clamp_float(req.form.get("hold_conf"), 0.20, 0.01, 0.90)
    data["match_distance_px"] = int(clamp_float(req.form.get("match_distance_px"), 90, 10, 400))
    data["camera_mode"] = req.form.get("camera_mode", "auto")
    if data["camera_mode"] not in {"auto", "usb", "csi"}:
        data["camera_mode"] = "auto"
    data["camera_id"] = int(clamp_float(req.form.get("camera_id"), 0, 0, 8))
    data["width"] = int(clamp_float(req.form.get("width"), 640, 320, 1920))
    data["height"] = int(clamp_float(req.form.get("height"), 480, 240, 1080))
    data["input_source"] = req.form.get("input_source", "upload")
    if data["input_source"] not in {"upload", "camera"}:
        data["input_source"] = "upload"
    return data


def clamp_float(raw_value, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def build_runtime_summary(model_registry: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    families = Counter(spec["family"] for spec in model_registry.values())
    return {
        "onnx": sum(1 for spec in model_registry.values() if spec["backend"] == "ONNX"),
        "trt": sum(1 for spec in model_registry.values() if spec["backend"] == "TensorRT"),
        "pt": sum(1 for spec in model_registry.values() if spec["backend"] == "PyTorch"),
        "merged": families.get("merged", 0),
        "total": len(model_registry),
        "torch_ready": _TORCH_YOLO_AVAILABLE,
    }


def choose_default_model_key(model_registry: Dict[str, Dict[str, object]]) -> str:
    if not model_registry:
        return ""

    loadable_specs = [spec for spec in model_registry.values() if spec.get("is_loadable", True)]
    candidate_specs = loadable_specs or list(model_registry.values())
    preferred_families = [
        ("merged", "416"),
        ("full", "416"),
        ("merged", "320"),
        ("full", "320"),
        ("classifier", "416"),
        ("primary", "416"),
    ]

    for family, resolution in preferred_families:
        for spec in sorted(candidate_specs, key=model_sort_key):
            if spec["family"] == family and spec["resolution"] == resolution:
                return spec["key"]

    return sorted(candidate_specs, key=model_sort_key)[0]["key"]


@lru_cache(maxsize=1)
def get_model_catalog() -> Tuple[Dict[str, Dict[str, object]], List[Dict[str, object]]]:
    single_specs = [spec for spec in (build_single_model_spec(path) for path in iter_model_paths()) if spec]
    merged_specs = build_merged_specs(single_specs)
    all_specs = single_specs + merged_specs
    all_specs.sort(key=model_sort_key)

    registry = {spec["key"]: spec for spec in all_specs}
    sections = build_model_sections(all_specs)
    return registry, sections


def get_pose_model_catalog() -> List[Dict[str, object]]:
    """Discover deployable pose models without mixing them into hold catalog."""
    pose_root = REPO_ROOT / "weights" / "pose"
    if not pose_root.exists():
        return []
    models = []
    for path in sorted(pose_root.glob("*.onnx")):
        rel_path = path.relative_to(REPO_ROOT).as_posix()
        stem = path.stem.lower()
        models.append(
            {
                "rel_path": rel_path,
                "title": path.stem.replace("_", " ").title(),
                "backend": "ONNX",
                "is_loadable": _ORT_AVAILABLE,
                "resolution": detect_resolution(stem, {}),
            }
        )
    return models


def iter_model_paths() -> Iterable[str]:
    patterns = [
        "weights/jetson/*.onnx",
        "weights/jetson/*.engine",
        "weights/*.pt",
    ]
    seen = set()
    for pattern in patterns:
        for path in sorted(REPO_ROOT.glob(pattern)):
            rel_path = path.relative_to(REPO_ROOT).as_posix()
            if rel_path in seen:
                continue
            seen.add(rel_path)
            yield rel_path


def build_single_model_spec(rel_path: str) -> Optional[Dict[str, object]]:
    path = REPO_ROOT / rel_path
    suffix = path.suffix.lower()
    if suffix == ".engine" and not _TRT_AVAILABLE:
        return None
    if suffix == ".onnx" and not _ORT_AVAILABLE:
        return None
    if suffix not in (".onnx", ".engine", ".pt"):
        return None

    info = read_model_info(path)
    stem = path.stem.lower()
    resolution = detect_resolution(stem, info)
    size_code = detect_size_code(stem, info)
    backend = detect_backend(suffix)
    source = detect_source(rel_path, suffix)
    is_loadable = suffix != ".pt" or _TORCH_YOLO_AVAILABLE
    family, headline, capability, family_label = classify_model(stem, rel_path, info)
    detail = build_model_description(family, backend, resolution, source, info, rel_path)

    title_bits = [headline]
    if size_code:
        title_bits.append(size_code.upper())
    if resolution != "?":
        title_bits.append(f"{resolution}px")
    title_bits.append(backend)

    badges = [family_label, backend]
    if resolution != "?":
        badges.append(f"{resolution}px")
    if source != "Jetson":
        badges.append(source)
    if size_code:
        badges.append(size_code.upper())
    if suffix == ".pt" and not _TORCH_YOLO_AVAILABLE:
        badges.append("Needs ultralytics")
    if info and info.get("metrics", {}).get("mAP50") is not None:
        badges.append(f"mAP50 {info['metrics']['mAP50']:.2f}")

    return {
        "key": "single__" + slugify(rel_path),
        "kind": "single",
        "title": " · ".join(title_bits),
        "headline": headline,
        "family": family,
        "family_label": family_label,
        "capability": capability,
        "backend": backend,
        "resolution": resolution,
        "size_code": size_code or "",
        "source": source,
        "is_loadable": is_loadable,
        "rel_path": rel_path,
        "description": detail,
        "badges": badges,
        "sort_hint": rel_path,
    }


def build_merged_specs(single_specs: List[Dict[str, object]]) -> List[Dict[str, object]]:
    specs = []
    primaries = [spec for spec in single_specs if spec["family"] == "primary" and "volume" in spec["rel_path"]]
    classifiers = [spec for spec in single_specs if spec["family"] == "classifier"]

    for primary in primaries:
        for secondary in classifiers:
            if primary["backend"] != secondary["backend"]:
                continue
            if not compatible_resolution(primary["resolution"], secondary["resolution"]):
                continue
            if primary["size_code"] and secondary["size_code"] and primary["size_code"] != secondary["size_code"]:
                continue

            resolution = primary["resolution"]
            backend = primary["backend"]
            size_code = primary["size_code"] or secondary["size_code"]
            source = primary["source"] if primary["source"] == secondary["source"] else "Mixed"
            title_bits = ["Merged Route Stack"]
            if size_code:
                title_bits.append(size_code.upper())
            if resolution != "?":
                title_bits.append(f"{resolution}px")
            title_bits.append(backend)

            specs.append(
                {
                    "key": "merged__" + slugify(primary["rel_path"] + "__" + secondary["rel_path"]),
                    "kind": "merged",
                    "family": "merged",
                    "family_label": "Merged",
                    "headline": "Merged Route Stack",
                    "title": " · ".join(title_bits),
                    "capability": "Hold+Volume primary with 5-class relabeling",
                    "backend": backend,
                    "resolution": resolution,
                    "size_code": size_code,
                    "source": source,
                    "is_loadable": primary.get("is_loadable", True) and secondary.get("is_loadable", True),
                    "primary_path": primary["rel_path"],
                    "secondary_path": secondary["rel_path"],
                    "description": (
                        "Primary boxes come from the Hold+Volume detector, then any generic Hold box is relabeled with "
                        "the best-overlap class from the 5-class classifier. This is the most complete route mode when "
                        "you have separate volume and class models."
                    ),
                    "badges": build_merged_badges(backend, resolution, source, size_code),
                    "sort_hint": primary["rel_path"] + secondary["rel_path"],
                }
            )

    return specs


def build_model_sections(all_specs: List[Dict[str, object]]) -> List[Dict[str, object]]:
    sections = []
    for family in ("merged", "full", "classifier", "primary", "legacy"):
        items = [spec for spec in all_specs if spec["family"] == family]
        if not items:
            continue
        sections.append(
            {
                "family": family,
                "title": FAMILY_META[family]["title"],
                "subtitle": FAMILY_META[family]["subtitle"],
                "models": items,
            }
        )
    return sections


def detect_backend(suffix: str) -> str:
    if suffix == ".engine":
        return "TensorRT"
    if suffix == ".pt":
        return "PyTorch"
    return "ONNX"


def detect_source(rel_path: str, suffix: str) -> str:
    if rel_path.startswith("weights/jetson/"):
        return "Jetson"
    if suffix == ".pt" and Path(rel_path).parent.as_posix() == "weights":
        return "Training PT"
    return "Archive"


def compatible_resolution(left: str, right: str) -> bool:
    if left == right:
        return True
    return left == "?" and right == "?"


def build_merged_badges(backend: str, resolution: str, source: str, size_code: str) -> List[str]:
    badges = ["Merged", backend, "Volume-aware"]
    if resolution != "?":
        badges.insert(2, f"{resolution}px")
    if source != "Jetson":
        badges.append(source)
    if size_code:
        badges.append(size_code.upper())
    if backend == "PyTorch" and not _TORCH_YOLO_AVAILABLE:
        badges.append("Needs ultralytics")
    return badges


def classify_model(stem: str, rel_path: str, info: Dict[str, object]) -> Tuple[str, str, str, str]:
    if stem.startswith("class6_") or stem.startswith("best_6class_"):
        return "full", "6-Class Route Model", "Full route labeling with Volume support", "Full"
    if stem.startswith("class_") or stem.startswith("best_class_"):
        return "classifier", "5-Class Classifier", "Crimp / Jug / Pinch / Pocket / Sloper", "Classifier"
    if stem.startswith("volume_") or stem.startswith("best_volume_"):
        return "primary", "Hold + Volume Detector", "Primary detector for merged route mode", "Primary"
    if stem.startswith("hold_") or stem.startswith("best_hold_"):
        return "primary", "Hold Detector", "Hold-only fast detection", "Primary"

    if rel_path.endswith(".pt") and Path(rel_path).parent.as_posix() == "weights":
        return "legacy", path_title_from_rel(rel_path), "Root-level PyTorch training weight", "PT Weight"

    if rel_path.startswith("weights/yolov8s_final/"):
        model_type = info.get("model_type") if info else None
        headline = model_type or path_title_from_rel(rel_path)
        capability = info.get("use_case") if info else "Legacy ONNX archive model"
        return "legacy", headline, capability, "Archive"

    return "legacy", path_title_from_rel(rel_path), "Legacy ONNX archive model", "Archive"


def build_model_description(
    family: str,
    backend: str,
    resolution: str,
    source: str,
    info: Dict[str, object],
    rel_path: str,
) -> str:
    if info:
        parts = [info.get("description", "").strip(), info.get("use_case", "").strip()]
        parts = [part for part in parts if part]
        if parts:
            return " ".join(parts)

    if family == "full":
        return "Single-pass route model with typed holds. Best default when you want route grouping and difficulty in one run."
    if family == "classifier":
        return "Typed hold classifier without explicit volume support. Good for route analysis when volume features are not critical."
    if family == "primary" and "volume" in rel_path:
        return "Detects generic Hold plus Volume. Pair this with a 5-class classifier in merged mode for the richest output."
    if family == "primary":
        return "Fastest detector-only mode. Great for smoke tests and overlays, but difficulty is less informative."
    if backend == "PyTorch":
        return "Root-level PyTorch training weight. Use this locally with ultralytics installed; prefer ONNX or TensorRT on Jetson Nano."
    return f"{source} {backend} model discovered at {rel_path}."


def detect_resolution(stem: str, info: Dict[str, object]) -> str:
    match = re.search(r"_(\d{3,4})(?:$|[^0-9])", stem + "_")
    if match:
        return match.group(1)
    inference_metrics = (info or {}).get("inference_metrics", {})
    image_size = inference_metrics.get("image_size")
    if image_size:
        return str(image_size)
    return "?"


def detect_size_code(stem: str, info: Dict[str, object]) -> str:
    match = re.search(r"_(n|s|m|l|x)(?:_|$)", stem)
    if match:
        return match.group(1)
    model_type = ((info or {}).get("model_type") or "").lower()
    for code in ("n", "s", "m", "l", "x"):
        if model_type.endswith(code):
            return code
    return ""


def read_model_info(path: Path) -> Dict[str, object]:
    if path.parent.name != "weights":
        info_path = path.parent / "info.json"
        if info_path.exists():
            try:
                return json.loads(info_path.read_text())
            except Exception:
                return {}
    return {}


def model_sort_key(spec: Dict[str, object]) -> Tuple[object, ...]:
    resolution_rank = {"416": 0, "320": 1, "?": 2}.get(spec["resolution"], 3)
    backend_rank = {"TensorRT": 0, "ONNX": 1, "PyTorch": 2}.get(spec["backend"], 9)
    source_rank = {"Jetson": 0, "Training PT": 1, "Mixed": 2}.get(spec["source"], 3)
    size_rank = {"n": 0, "s": 1, "m": 2, "l": 3, "x": 4, "": 5}.get(spec["size_code"], 5)
    return (
        FAMILY_ORDER.get(spec["family"], 9),
        resolution_rank,
        backend_rank,
        source_rank,
        size_rank,
        spec["sort_hint"],
    )


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def path_title_from_rel(rel_path: str) -> str:
    return Path(rel_path).parent.name.replace("_", " ").title()


def analyze_upload(upload, form_data: Dict[str, object], model_registry: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    model_key = form_data["model_key"]
    if model_key not in model_registry:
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

    model_info = model_registry[model_key]
    engine = load_model_instance(model_key)
    set_engine_conf(engine, float(form_data["conf"]))
    sync_engine_class_names(engine)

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
                "score_pct": max(6, min(100, int(round(score * 10)))),
                "grade": grade,
                "description": GradeMapper.get_grade_description(grade),
                "color_badge": color_chip(route.color),
                "feature_rows": build_feature_rows(features),
                "type_counts": dict(type_counts),
            }
        )
    route_cards.sort(key=lambda item: item["score"], reverse=True)

    visualizer = RouteVisualizer(
        line_thickness=max(2, min(image.shape[:2]) // 250),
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
    detection_overlay = engine.draw(image, detections)

    cv2.imwrite(str(run_dir / "original.jpg"), image)
    cv2.imwrite(str(run_dir / "routes.jpg"), annotated)
    cv2.imwrite(str(run_dir / "color_debug.jpg"), color_debug)
    cv2.imwrite(str(run_dir / "detections.jpg"), detection_overlay)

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
        "model": model_info,
        "summary_cards": build_summary_cards(image, detections, route_cards, model_info),
        "route_cards": route_cards,
        "routes_image": image_to_data_uri(annotated),
        "debug_image": image_to_data_uri(color_debug),
        "detection_image": image_to_data_uri(detection_overlay),
        "original_image": image_to_data_uri(image),
        "class_counts": build_class_counts(detections),
        "color_counts": build_color_counts(colored_detections),
        "note": build_analysis_note(model_info, len(route_cards)),
    }


def analyze_pose_request(req, pose_form: Dict[str, object], model_registry: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    pose_model_path = REPO_ROOT / str(pose_form["pose_model"])
    if not pose_model_path.exists():
        raise FileNotFoundError(
            "Pose model is missing. Export YOLOv8n-pose ONNX to weights/pose/yolov8n_pose_416.onnx first."
        )

    image, source_label = load_pose_input_image(req, pose_form)
    hold_detections = []
    hold_model_info = None
    hold_error = None

    hold_key = pose_form.get("hold_model_key")
    if hold_key:
        try:
            if hold_key not in model_registry:
                raise ValueError("Selected hold model is not available.")
            hold_model_info = model_registry[hold_key]
            if not hold_model_info.get("is_loadable", True):
                raise ValueError("Selected hold model is not loadable in this environment.")
            hold_engine = load_model_instance(hold_key)
            set_engine_conf(hold_engine, float(pose_form["hold_conf"]))
            sync_engine_class_names(hold_engine)
            hold_detections = hold_engine.detect(image)
        except Exception as exc:
            hold_error = str(exc)
            hold_detections = []

    result = run_pose_snapshot(
        image,
        str(pose_model_path),
        pose_conf=float(pose_form["pose_conf"]),
        keypoint_conf=float(pose_form["keypoint_conf"]),
        hold_detections=hold_detections,
        match_distance_px=int(pose_form["match_distance_px"]),
    )

    metrics = []
    for metric in result["metrics"]:
        score = metric.get("score")
        metrics.append(
            {
                **metric,
                "score_label": "N/A" if score is None else "{}/100".format(score),
                "score_pct": 0 if score is None else max(4, min(100, int(score))),
            }
        )

    return {
        "source_label": source_label,
        "pose_model": pose_form["pose_model"],
        "pose_found": result["pose_found"],
        "score": result["posture_efficiency_score"],
        "score_pct": max(4, min(100, int(result["posture_efficiency_score"]))),
        "metrics": metrics,
        "feedback": result["feedback"],
        "hold_matches": build_hold_match_rows(result["hold_matches"]),
        "hold_count": len(hold_detections),
        "hold_model": hold_model_info,
        "hold_error": hold_error,
        "confidence_note": result["confidence_note"],
        "overlay_image": image_to_data_uri(result["overlay"]),
        "original_image": image_to_data_uri(image),
    }


def load_pose_input_image(req, pose_form: Dict[str, object]) -> Tuple[np.ndarray, str]:
    if pose_form.get("input_source") == "camera":
        cap, camera_label = open_camera(pose_form)
        if not cap or not cap.isOpened():
            raise RuntimeError("Could not open camera: {}".format(camera_label))
        try:
            frame = None
            for _ in range(5):
                ok, candidate = cap.read()
                if ok and candidate is not None:
                    frame = candidate
            if frame is None:
                raise RuntimeError("Could not capture a frame from: {}".format(camera_label))
            return frame, camera_label
        finally:
            cap.release()

    upload = req.files.get("pose_image")
    if upload is None or not upload.filename:
        raise ValueError("Choose an image or use Capture From Camera.")
    if Path(upload.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Use jpg, jpeg, png, bmp, or webp.")
    image_bytes = upload.read()
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the uploaded pose image.")
    return image, secure_filename(upload.filename) or "pose_upload.jpg"


def build_hold_match_rows(matches: Dict[str, Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for key in ("left_wrist", "right_wrist", "left_ankle", "right_ankle"):
        match = matches.get(key, {})
        hold = match.get("hold") or {}
        status = match.get("status", "missing")
        if hold:
            hold_label = "{} {:.0%}".format(hold.get("class_name", "Hold"), hold.get("confidence", 0.0))
            distance = "{} px".format(match.get("edge_distance_px", match.get("distance_px", 0)))
            bbox = hold.get("bbox", [])
        else:
            hold_label = "No nearby hold"
            distance = "N/A"
            bbox = []
        rows.append(
            {
                "key": key,
                "label": match.get("label", key.replace("_", " ").title()),
                "status": status.title(),
                "hold_label": hold_label,
                "distance": distance,
                "bbox": bbox,
                "color": hold.get("color", "unknown"),
            }
        )
    return rows


def build_summary_cards(
    image: np.ndarray,
    detections: List[Dict],
    route_cards: List[Dict],
    model_info: Dict[str, object],
) -> List[Dict[str, str]]:
    scores = [route["score"] for route in route_cards]
    hardest = route_cards[0]["grade"] if route_cards else "N/A"
    return [
        {"label": "Canvas", "value": f"{image.shape[1]} x {image.shape[0]}"},
        {"label": "Model Family", "value": model_info["family_label"]},
        {"label": "Detections", "value": str(len(detections))},
        {"label": "Routes", "value": str(len(route_cards))},
        {"label": "Hardest Grade", "value": hardest},
        {"label": "Avg Difficulty", "value": f"{np.mean(scores):.2f}/10" if scores else "N/A"},
    ]


def build_analysis_note(model_info: Dict[str, object], route_count: int) -> str:
    family = model_info["family"]
    if family == "merged":
        return "Merged mode keeps Volume from the primary detector and relabels generic holds with the 5-class classifier for a richer route view."
    if family == "full":
        return "This full route model is the cleanest single-pass path for route grouping and difficulty estimation."
    if family == "classifier":
        return "Classifier-only models do not include a dedicated volume detector, so routes may undercount large structural features."
    if family == "primary" and "volume" in model_info.get("rel_path", ""):
        return "Hold+Volume primary models are useful for route structure, but hold difficulty labels stay coarse unless you use merged mode."
    if family == "primary":
        return "Hold-only models are great for pure detection, but difficulty is less informative because hold type labels are unavailable."
    if route_count == 0:
        return "No routes passed the current grouping thresholds. Try lowering color confidence or reducing minimum holds per route."
    return "Archive models are supported here too, but they are less tightly aligned with the newer Jetson route pipeline."


def build_class_counts(detections: List[Dict]) -> List[Dict[str, object]]:
    counts = Counter(det.get("class_name", "Unknown") for det in detections)
    total = max(1, sum(counts.values()))
    rows = []
    for class_name, count in counts.most_common():
        rows.append(
            {
                "name": class_name,
                "count": count,
                "pct": round(100.0 * count / total, 1),
                "swatch": color_chip(class_name.lower()),
            }
        )
    return rows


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


def register_realtime_stream():
    global _ACTIVE_REALTIME_STOP
    stop_event = threading.Event()
    with _REALTIME_LOCK:
        if _ACTIVE_REALTIME_STOP is not None:
            _ACTIVE_REALTIME_STOP.set()
        _ACTIVE_REALTIME_STOP = stop_event
    return stop_event


def stop_active_realtime_stream():
    with _REALTIME_LOCK:
        if _ACTIVE_REALTIME_STOP is not None:
            _ACTIVE_REALTIME_STOP.set()


def unregister_realtime_stream(stop_event):
    global _ACTIVE_REALTIME_STOP
    with _REALTIME_LOCK:
        if _ACTIVE_REALTIME_STOP is stop_event:
            _ACTIVE_REALTIME_STOP = None


def generate_realtime_stream(config: Dict[str, object], model_registry: Dict[str, Dict[str, object]]):
    stop_event = register_realtime_stream()
    try:
        for frame in generate_realtime_frames(config, model_registry, stop_event):
            yield frame
    finally:
        unregister_realtime_stream(stop_event)


def generate_realtime_frames(
    config: Dict[str, object],
    model_registry: Dict[str, Dict[str, object]],
    stop_event,
):
    model_key = config["model_key"]
    width = int(config["width"])
    height = int(config["height"])

    if model_key not in model_registry:
        yield mjpeg_frame(draw_status_frame("Selected realtime model is not available.", width, height, is_error=True))
        return

    model_info = model_registry[model_key]
    if not model_info.get("is_loadable", True):
        yield mjpeg_frame(
            draw_status_frame(
                "This .pt model needs ultralytics. Use ONNX/engine on Jetson, or install ultralytics locally.",
                width,
                height,
                is_error=True,
            )
        )
        return

    try:
        engine = load_model_instance(model_key)
        set_engine_conf(engine, float(config["conf"]))
        sync_engine_class_names(engine)
    except Exception as exc:
        yield mjpeg_frame(draw_status_frame(f"Model load failed: {exc}", width, height, is_error=True))
        return

    cap, camera_label = open_camera(config)
    if not cap or not cap.isOpened():
        yield mjpeg_frame(draw_status_frame(f"Could not open camera: {camera_label}", width, height, is_error=True))
        return

    fps_history = deque(maxlen=20)
    min_frame_interval = 1.0 / max(1.0, float(config["max_fps"]))

    try:
        while not stop_event.is_set():
            started_at = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                yield mjpeg_frame(draw_status_frame(f"Camera read failed: {camera_label}", width, height, is_error=True))
                break

            try:
                detections = engine.detect(frame)
                elapsed = time.time() - started_at
                fps_history.append(1.0 / max(elapsed, 1e-3))
                avg_fps = float(np.mean(fps_history)) if fps_history else 0.0
                output = engine.draw(frame, detections, fps=avg_fps)
                output = draw_realtime_hud(output, model_info, detections, camera_label, avg_fps)
            except Exception as exc:
                output = draw_status_frame(f"Realtime inference failed: {exc}", width, height, is_error=True)

            yield mjpeg_frame(output)

            elapsed = time.time() - started_at
            if elapsed < min_frame_interval:
                time.sleep(min_frame_interval - elapsed)
    finally:
        cap.release()


def open_camera(config: Dict[str, object]):
    mode = str(config["camera_mode"])
    camera_id = int(config["camera_id"])
    width = int(config["width"])
    height = int(config["height"])

    if mode == "csi":
        label = f"Jetson CSI sensor {camera_id} ({width}x{height})"
        return cv2.VideoCapture(jetson_csi_pipeline(camera_id, width, height), cv2.CAP_GSTREAMER), label

    label = f"Camera index {camera_id} ({width}x{height})"
    cap = cv2.VideoCapture(camera_id)
    configure_capture(cap, width, height)

    if mode == "auto" and (not cap.isOpened()) and is_jetson_runtime():
        cap.release()
        label = f"Jetson CSI fallback sensor {camera_id} ({width}x{height})"
        cap = cv2.VideoCapture(jetson_csi_pipeline(camera_id, width, height), cv2.CAP_GSTREAMER)

    return cap, label


def configure_capture(cap, width: int, height: int):
    if not cap:
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)


def is_jetson_runtime() -> bool:
    return Path("/etc/nv_tegra_release").exists()


def jetson_csi_pipeline(sensor_id: int, width: int, height: int) -> str:
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, framerate=30/1 ! "
        "nvvidconv flip-method=0 ! "
        f"video/x-raw, width={width}, height={height}, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! appsink drop=1 sync=false"
    )


def mjpeg_frame(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        encoded = np.frombuffer(b"", dtype=np.uint8)
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"


def draw_status_frame(message: str, width: int, height: int, is_error: bool = False) -> np.ndarray:
    canvas = np.zeros((max(240, height), max(320, width), 3), dtype=np.uint8)
    canvas[:] = (31, 37, 41) if is_error else (24, 48, 54)
    title = "Realtime stream error" if is_error else "Realtime stream"
    color = (82, 168, 255) if not is_error else (96, 96, 255)
    cv2.putText(canvas, title, (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    for idx, line in enumerate(wrap_text(message, 56)[:6]):
        cv2.putText(canvas, line, (28, 92 + idx * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 247, 250), 1, cv2.LINE_AA)
    return canvas


def wrap_text(text: str, width: int) -> List[str]:
    words = str(text).split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def draw_realtime_hud(
    frame: np.ndarray,
    model_info: Dict[str, object],
    detections: List[Dict[str, object]],
    camera_label: str,
    fps: float,
) -> np.ndarray:
    output = frame.copy()
    h, w = output.shape[:2]
    bar_h = 74
    y0 = max(0, h - bar_h)
    overlay = output.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), (12, 24, 28), -1)
    cv2.addWeighted(overlay, 0.78, output, 0.22, 0, output)

    class_counts = Counter(det.get("class_name", "Unknown") for det in detections)
    top_classes = ", ".join(f"{name}:{count}" for name, count in class_counts.most_common(4)) or "none"
    title = f"{model_info['headline']} | {model_info['backend']} | {len(detections)} detections | {fps:.1f} FPS"
    subtitle = f"{camera_label} | {top_classes}"
    cv2.putText(output, title[:110], (16, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(output, subtitle[:125], (16, y0 + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (191, 224, 221), 1, cv2.LINE_AA)
    return output


class TorchYoloEngine:
    """Ultralytics-backed adapter with the same interface as LiteInference."""

    draw = jetson_lite.LiteInference.draw
    run = jetson_lite.LiteInference.run

    def __init__(self, model_path: Path, conf: float = 0.25, imgsz: int = 416, class_names: Optional[List[str]] = None):
        if not _TORCH_YOLO_AVAILABLE:
            raise ImportError(
                "Selected PyTorch .pt model requires ultralytics. "
                "For local testing install it with: python3 -m pip install ultralytics. "
                "On Jetson Nano / JetPack 4, prefer weights/jetson/*.onnx or *.engine instead."
            )

        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise ImportError(
                "Selected PyTorch .pt model requires a working ultralytics installation. "
                "For local testing install or repair it with: python3 -m pip install -U ultralytics. "
                "On Jetson Nano / JetPack 4, choose weights/jetson/*.onnx or *.engine instead."
            ) from exc

        self.model_path = Path(model_path)
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.imgsz = imgsz
        self.class_names = class_names or normalize_yolo_names(getattr(self.model, "names", None))

    def detect(self, frame: np.ndarray) -> List[Dict[str, object]]:
        results = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return []

        detections = []
        for box in boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy()
            cls_id = int(box.cls[0].detach().cpu().item())
            confidence = float(box.conf[0].detach().cpu().item())
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"Class_{cls_id}"
            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "class_id": cls_id,
                    "class_name": class_name,
                }
            )
        return detections


def normalize_yolo_names(raw_names) -> List[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names[idx]) for idx in sorted(raw_names)]
    if raw_names:
        return [str(name) for name in raw_names]
    return []


def expected_class_names_for_path(rel_path: str) -> Optional[List[str]]:
    stem = Path(rel_path).stem.lower()
    presets = jetson_lite.CLASS_NAME_PRESETS
    if stem.startswith("class6_") or stem.startswith("best_6class_"):
        return list(presets[6])
    if stem.startswith("class_") or stem.startswith("best_class_"):
        return list(presets[5])
    if stem.startswith("volume_") or stem.startswith("best_volume_"):
        return list(presets[2])
    if stem.startswith("hold_") or stem.startswith("best_hold_"):
        return list(presets[1])
    return None


def infer_imgsz_for_path(rel_path: str) -> int:
    path = REPO_ROOT / rel_path
    resolution = detect_resolution(path.stem.lower(), read_model_info(path))
    return int(resolution) if resolution.isdigit() else 416


def make_webui_engine(rel_path: str, conf: float):
    path = REPO_ROOT / rel_path
    if path.suffix.lower() == ".pt":
        return TorchYoloEngine(
            path,
            conf=conf,
            imgsz=infer_imgsz_for_path(rel_path),
            class_names=expected_class_names_for_path(rel_path),
        )
    return make_engine(str(path), conf=conf)


@lru_cache(maxsize=32)
def load_model_instance(model_key: str):
    model_registry, _ = get_model_catalog()
    spec = model_registry[model_key]
    if spec["kind"] == "single":
        return make_webui_engine(spec["rel_path"], conf=0.20)

    primary = make_webui_engine(spec["primary_path"], conf=0.20)
    secondary = make_webui_engine(spec["secondary_path"], conf=0.20)
    return MergedEngine(primary, secondary, iou_threshold=0.30, keep_classes=("Volume",), relabel_class="Hold", unknown_label="Unknown")


def set_engine_conf(engine, conf: float):
    engine.conf = conf
    if hasattr(engine, "primary"):
        engine.primary.conf = conf
    if hasattr(engine, "secondary"):
        engine.secondary.conf = conf


def sync_engine_class_names(engine):
    if hasattr(engine, "class_names"):
        jetson_lite.CLASS_NAMES = list(engine.class_names)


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
