"""
RCRI Streamlit interface.

Usage:
  streamlit run app.py
"""

import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import yaml
from PIL import Image


ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "scripts"))

from color_recognizer import ColorRecognizer
from color_route_demo import draw_color_debug
from hold_detector import HoldDetector
from route_aggregator import RouteAggregator
from route_visualizer import RouteVisualizer


def load_model_options(config_path="config/model_paths.yaml"):
    path = ROOT / config_path
    if not path.exists():
        return {"YOLOv8s final PyTorch": "weights/yolov8s_final/best.pt"}

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    options = {}
    for model_name, model_info in config.get("models", {}).items():
        description = model_info.get("description", "")
        for fmt in ("pt", "onnx"):
            model_path = model_info.get(fmt)
            if not model_path:
                continue
            label = f"{model_name} [{fmt.upper()}]"
            if description:
                label += f" - {description}"
            options[label] = model_path

    return options


def bgr_to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def image_to_png_bytes(image_bgr):
    buf = io.BytesIO()
    Image.fromarray(bgr_to_rgb(image_bgr)).save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def make_download_json(data):
    return json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")


@st.cache_resource(show_spinner=False)
def load_detector(model_path, conf_threshold):
    return HoldDetector(model_path, conf_threshold=conf_threshold)


@st.cache_resource(show_spinner=False)
def load_color_recognizer(config_path):
    return ColorRecognizer(config_path)


def color_distribution(detections):
    counts = {}
    for det in detections:
        color = det.color or "unknown"
        counts[color] = counts.get(color, 0) + 1
    return counts


def route_summary(routes):
    return {
        "num_routes": len(routes),
        "total_route_holds": sum(route.num_holds for route in routes.values()),
        "routes": {
            route_id: {
                "color": route.color,
                "num_holds": route.num_holds,
                "path_points": route.path_points,
            }
            for route_id, route in routes.items()
        },
    }


st.set_page_config(
    page_title="RCRI Route Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("RCRI Climbing Route Analysis")

st.sidebar.header("Model")
model_paths = load_model_options()
model_choice = st.sidebar.selectbox("Hold detector", list(model_paths.keys()), index=0)
model_rel_path = model_paths[model_choice]
model_path = str(ROOT / model_rel_path)

if not Path(model_path).exists():
    st.sidebar.error(f"Model file not found: {model_rel_path}")
    st.stop()

st.sidebar.header("Detection")
conf_threshold = st.sidebar.slider(
    "Hold confidence",
    min_value=0.01,
    max_value=0.50,
    value=0.05,
    step=0.01,
)

st.sidebar.header("Color & Routes")
color_conf_threshold = st.sidebar.slider(
    "Color confidence",
    min_value=0.05,
    max_value=0.80,
    value=0.25,
    step=0.05,
)
min_holds = st.sidebar.number_input(
    "Minimum holds per route",
    min_value=1,
    max_value=10,
    value=2,
    step=1,
)
max_horizontal_gap = st.sidebar.slider(
    "Max horizontal route span",
    min_value=0.10,
    max_value=1.00,
    value=0.40,
    step=0.05,
    help="Relative to image width. Lower values split same-color holds into more routes.",
)
show_original = st.sidebar.checkbox("Show original image tab", value=True)

uploaded_file = st.file_uploader(
    "Upload a climbing wall image",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded_file is None:
    st.info("Upload an image to run hold detection, color recognition, and route grouping.")
    st.markdown(
        """
        **Workflow:** current hold detector -> HSV color recognition -> same-color route grouping -> route path visualization.

        This page can use the old YOLOv8s hold detector while the team trains the next detector.
        """
    )
    st.stop()

image_data = uploaded_file.read()
image_array = np.frombuffer(image_data, np.uint8)
image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

if image is None:
    st.error("Failed to read image.")
    st.stop()

height, width = image.shape[:2]
st.caption(f"Image size: {width} x {height}px")

temp_path = Path("/tmp/rcri_streamlit_input.jpg")
cv2.imwrite(str(temp_path), image)

progress = st.progress(0)
status = st.empty()

try:
    status.write("Loading hold detector...")
    detector = load_detector(model_path, conf_threshold)
    recognizer = load_color_recognizer("config/colors.yaml")
    aggregator = RouteAggregator(
        min_holds_per_route=int(min_holds),
        color_confidence_threshold=color_conf_threshold,
        max_horizontal_gap=max_horizontal_gap,
    )
    visualizer = RouteVisualizer()

    progress.progress(20)
    status.write("Detecting holds...")
    detections = detector.detect(str(temp_path), conf=conf_threshold)

    progress.progress(50)
    status.write("Recognizing hold colors...")
    colored_detections = recognizer.recognize(image, detections)

    progress.progress(70)
    status.write("Grouping routes...")
    routes = aggregator.group_by_color(colored_detections, image_width=width)

    progress.progress(85)
    status.write("Rendering visualizations...")
    color_debug = draw_color_debug(image, colored_detections, color_conf_threshold)
    route_vis = visualizer.visualize_routes(
        image,
        routes,
        show_sequence=True,
        show_difficulty=False,
    )

    progress.progress(100)
    status.empty()
except Exception as exc:
    progress.empty()
    st.error(f"Analysis failed: {exc}")
    st.exception(exc)
    st.stop()

holds_json = [det.to_dict() for det in colored_detections]
routes_json = {route_id: route.to_dict() for route_id, route in routes.items()}
summary_json = {
    "image_name": uploaded_file.name,
    "image_size": {"width": width, "height": height},
    "model": model_rel_path,
    "hold_confidence_threshold": conf_threshold,
    "color_confidence_threshold": color_conf_threshold,
    "num_detections": len(detections),
    "num_routes": len(routes),
    "color_distribution": color_distribution(colored_detections),
    "route_summary": route_summary(routes),
}

metric_cols = st.columns(4)
metric_cols[0].metric("Detected Holds", len(detections))
metric_cols[1].metric("Route Holds", summary_json["route_summary"]["total_route_holds"])
metric_cols[2].metric("Routes", len(routes))
metric_cols[3].metric(
    "Colors",
    len([color for color in summary_json["color_distribution"] if color != "unknown"]),
)

tabs = ["Color Debug", "Routes", "Tables", "Downloads"]
if show_original:
    tabs.append("Original")
tab_map = dict(zip(tabs, st.tabs(tabs)))

with tab_map["Color Debug"]:
    st.image(
        bgr_to_rgb(color_debug),
        caption="Per-hold color labels. Gray boxes indicate unknown or low-confidence colors.",
        use_container_width=True,
    )

with tab_map["Routes"]:
    if routes:
        st.image(
            bgr_to_rgb(route_vis),
            caption="Grouped routes. Sequence numbers follow bottom-to-top path order.",
            use_container_width=True,
        )
    else:
        st.warning("No route candidates formed. Try lowering color confidence or minimum holds.")
        st.image(bgr_to_rgb(color_debug), use_container_width=True)

with tab_map["Tables"]:
    st.subheader("Color Distribution")
    st.dataframe(
        [{"Color": color, "Count": count} for color, count in sorted(summary_json["color_distribution"].items())],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Routes")
    st.dataframe(
        [
            {
                "Route ID": route_id,
                "Color": route.color,
                "Holds": route.num_holds,
                "Path Points": route.path_points,
            }
            for route_id, route in routes.items()
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Holds")
    st.dataframe(
        [
            {
                "ID": idx,
                "Type": det_dict["class_name"],
                "Detection Conf": f"{det_dict['confidence']:.2%}",
                "Color": det_dict["color"],
                "Color Conf": f"{det_dict['color_confidence']:.2%}",
                "BBox": det_dict["bbox"],
                "Center": det_dict["center"],
            }
            for idx, det_dict in enumerate(holds_json, 1)
        ],
        use_container_width=True,
        hide_index=True,
    )

with tab_map["Downloads"]:
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(
            "Download color debug image",
            data=image_to_png_bytes(color_debug),
            file_name="rcri_color_debug.png",
            mime="image/png",
            use_container_width=True,
        )
        st.download_button(
            "Download holds JSON",
            data=make_download_json(holds_json),
            file_name="rcri_holds.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_b:
        st.download_button(
            "Download route image",
            data=image_to_png_bytes(route_vis),
            file_name="rcri_routes.png",
            mime="image/png",
            use_container_width=True,
        )
        st.download_button(
            "Download routes JSON",
            data=make_download_json(routes_json),
            file_name="rcri_routes.json",
            mime="application/json",
            use_container_width=True,
        )

    st.download_button(
        "Download summary JSON",
        data=make_download_json(summary_json),
        file_name="rcri_summary.json",
        mime="application/json",
        use_container_width=True,
    )

if show_original:
    with tab_map["Original"]:
        st.image(bgr_to_rgb(image), caption="Uploaded image", use_container_width=True)

st.markdown("---")
st.caption("RCRI Climbing Route Analysis | Columbia University E6792")
