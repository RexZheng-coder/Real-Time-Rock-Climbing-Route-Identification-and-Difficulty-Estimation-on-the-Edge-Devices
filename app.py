"""
RCRI Climbing Hold Detection Interface - Full Pipeline

Tab 1: Hold Detection (all holds)
Tab 2: Hold Classification (5 types + Unknown)
Tab 3: Color & Routes (color recognition + route grouping)
Tab 4: Difficulty Analysis (V-grade estimation)

Usage: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import sys
import io
import json
import time
import tempfile
from PIL import Image
from collections import defaultdict
from ultralytics import YOLO

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "scripts"))

from color_recognizer import ColorRecognizer, Detection
from route_aggregator import RouteAggregator
from route_visualizer import RouteVisualizer
from difficulty_estimator import DifficultyEstimator, GradeMapper, WALL_ANGLE_OPTIONS

st.set_page_config(
    page_title="RCRI Hold Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("RCRI Climbing Hold Detection System")
st.markdown("---")

# ============================================================
# Sidebar
# ============================================================
st.sidebar.header("Models")

model_choice = st.sidebar.selectbox(
    "Hold Detector (Stage 1)",
    options=["Fast (YOLOv8n)", "Balanced (YOLOv8s)", "Accurate (YOLOv8m)"],
    help="Fast: Real-time | Balanced: General purpose | Accurate: Offline analysis"
)

hold_model_paths = {
    "Fast (YOLOv8n)": "weights/best_hold_n.pt",
    "Balanced (YOLOv8s)": "weights/best_hold_s.pt",
    "Accurate (YOLOv8m)": "weights/best_hold_m.pt",
}

classifier_choice = st.sidebar.selectbox(
    "Classifier (Stage 2)",
    options=["Fast (YOLOv8n)", "Balanced (YOLOv8s)", "Accurate (YOLOv8m)"],
    help="Classifies detected holds into specific types"
)

class_model_paths = {
    "Fast (YOLOv8n)": "weights/best_class_n.pt",
    "Balanced (YOLOv8s)": "weights/best_class_s.pt",
    "Accurate (YOLOv8m)": "weights/best_class_m.pt",
}

volume_choice = st.sidebar.selectbox(
    "Volume Detector (Stage 3)",
    options=["None", "Fast (YOLOv8n)", "Balanced (YOLOv8s)"],
    index=0,
    help="Optional volume detector (separate model)"
)

volume_model_paths = {
    "None": None,
    "Fast (YOLOv8n)": "weights/best_volume_n.pt",
    "Balanced (YOLOv8s)": "weights/best_volume_s.pt",
}

# Resolve with fallbacks
hold_model_path = hold_model_paths[model_choice]
if not Path(hold_model_path).exists():
    for p in ["weights/best_hold_m.pt", "weights/best_hold_s.pt", "weights/best_hold_n.pt"]:
        if Path(p).exists():
            hold_model_path = p
            break
    else:
        hold_model_path = None

class_model_path = class_model_paths[classifier_choice]
if not Path(class_model_path).exists():
    for p in ["weights/best_class_m.pt", "weights/best_class_s.pt", "weights/best_class_n.pt", "weights/best.pt"]:
        if Path(p).exists():
            class_model_path = p
            break
    else:
        class_model_path = None

volume_model_path = volume_model_paths.get(volume_choice)
if volume_model_path and not Path(volume_model_path).exists():
    volume_model_path = None

st.sidebar.markdown("---")
st.sidebar.header("Detection")

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.01, 0.5, 0.1, 0.01)
iou_threshold = st.sidebar.slider(
    "IoU Threshold (Unknown matching)", 0.1, 0.8, 0.3, 0.05,
    help="Stage 1 detections overlapping with Stage 2 above this IoU are classified; otherwise Unknown"
)

st.sidebar.markdown("---")
st.sidebar.header("Color & Routes")

color_conf_threshold = st.sidebar.slider("Color Confidence", 0.1, 0.9, 0.25, 0.05)
min_holds = st.sidebar.number_input("Min holds per route", 1, 20, 3)
max_gap_pct = st.sidebar.slider(
    "Max route gap (% image width)", 5, 60, 30, 1,
    help="Same-colour holds within this fraction of image width get linked into one route. "
         "Use larger values for sparse routes; smaller to split adjacent same-colour routes."
)
volume_min_ratio = st.sidebar.slider(
    "Volume min size (× median hold)", 1.0, 4.0, 1.8, 0.1,
    help="Reject 'Volume' detections smaller than this multiple of the median hold size. "
         "Real volumes are large — this filters out small holds wrongly classified as Volume."
)
white_balance = st.sidebar.checkbox(
    "White-balance correction", value=True,
    help="Stretches each channel to neutralise warm/cool gym lighting before colour recognition."
)

show_info = st.sidebar.checkbox("Show Details", value=True)

# Model status
st.sidebar.markdown("---")
st.sidebar.markdown("### Model Status")
if hold_model_path and Path(hold_model_path).exists():
    st.sidebar.success(f"Hold: {Path(hold_model_path).name}")
else:
    st.sidebar.error("Hold model not found")
if class_model_path and Path(class_model_path).exists():
    st.sidebar.success(f"Class: {Path(class_model_path).name}")
else:
    st.sidebar.error("Classification model not found")
if volume_model_path:
    st.sidebar.success(f"Volume: {Path(volume_model_path).name}")
else:
    st.sidebar.info("Volume detector: disabled")

# ============================================================
# Constants & Helpers
# ============================================================
COLORS_BGR = {
    'Hold': (0, 200, 0), 'Crimp': (0, 128, 255), 'Jug': (255, 128, 0),
    'Pinch': (0, 0, 255), 'Pocket': (0, 200, 0), 'Sloper': (255, 0, 180),
    'Volume': (0, 200, 200), 'Unknown': (160, 160, 160),
}

COLORS_RGB_CSS = {
    'Crimp': 'rgb(255,128,0)', 'Jug': 'rgb(0,128,255)', 'Pinch': 'rgb(255,0,0)',
    'Pocket': 'rgb(0,200,0)', 'Sloper': 'rgb(180,0,255)', 'Volume': 'rgb(0,200,200)',
    'Unknown': 'rgb(160,160,160)',
}


@st.cache_resource
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_resource
def load_color_recognizer():
    return ColorRecognizer("config/colors.yaml")


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def draw_detections(image, detections, color_map):
    vis = image.copy()
    h, w = vis.shape[:2]
    font_scale = max(0.4, min(h, w) / 1200.0)
    thickness = max(1, int(font_scale * 2))
    box_thickness = max(1, int(font_scale * 2.5))

    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        name = det['class_name']
        conf = det['confidence']
        color = color_map.get(name, (160, 160, 160))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, box_thickness)
        label = f"{name} {conf:.0%}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        cv2.rectangle(vis, (x1, y1 - label_size[1] - 10), (x1 + label_size[0] + 6, y1), color, -1)
        cv2.putText(vis, label, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    return vis


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def image_to_png_bytes(img_bgr):
    buf = io.BytesIO()
    Image.fromarray(bgr_to_rgb(img_bgr)).save(buf, format="PNG")
    return buf.getvalue()


# ============================================================
# Upload
# ============================================================
col_upload, col_result = st.columns(2)

with col_upload:
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader("Select a climbing wall image", type=["jpg", "jpeg", "png", "bmp"])

with col_result:
    st.subheader("Results")
    result_placeholder = st.empty()

if uploaded_file is not None:
    image_data = uploaded_file.read()
    image = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        st.error("Failed to read image")
    else:
        h, w = image.shape[:2]
        with col_upload:
            st.info(f"Image size: {w} x {h} px")

        temp_path = "/tmp/rcri_temp_image.jpg"
        cv2.imwrite(temp_path, image)

        # ==================================================
        # Stage 1: Hold Detection
        # ==================================================
        hold_dets = []
        if hold_model_path and Path(hold_model_path).exists():
            hold_model = load_model(hold_model_path)
            results = hold_model(temp_path, conf=conf_threshold, imgsz=416, verbose=False)
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                hold_dets.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(box.conf),
                    'class_name': 'Hold',
                })

        # ==================================================
        # Stage 2: Classification
        # ==================================================
        class_dets = []
        if class_model_path and Path(class_model_path).exists():
            class_model = load_model(class_model_path)
            nc = class_model.model.nc if hasattr(class_model.model, 'nc') else 5
            class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper'] if nc == 5 else \
                          ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper', 'Volume']

            results = class_model(temp_path, conf=conf_threshold, imgsz=416, verbose=False)
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls)
                class_dets.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(box.conf),
                    'class_name': class_names[cls_id] if cls_id < len(class_names) else f"Class_{cls_id}",
                })

        # ==================================================
        # Stage 3: Volume Detection (optional)
        # ==================================================
        # Compute median hold size from Stage 1 — used to filter out small false-positive Volumes
        if hold_dets:
            _hold_dims = [min(d['bbox'][2] - d['bbox'][0], d['bbox'][3] - d['bbox'][1]) for d in hold_dets]
            median_hold_dim = float(np.median(_hold_dims))
        else:
            median_hold_dim = max(20.0, min(h, w) * 0.02)
        volume_min_dim = max(median_hold_dim * volume_min_ratio, min(h, w) * 0.04)

        volume_dets = []
        if volume_model_path and Path(volume_model_path).exists():
            volume_model = load_model(volume_model_path)
            results = volume_model(temp_path, conf=conf_threshold, imgsz=416, verbose=False)
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls)
                # Volume model classes: 0=Hold, 1=Volume - only keep Volume detections
                if cls_id != 1:
                    continue
                bbox_min_dim = min(x2 - x1, y2 - y1)
                if bbox_min_dim < volume_min_dim:
                    continue  # too small to be a real volume
                volume_dets.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(box.conf),
                    'class_name': 'Volume',
                })

        # ==================================================
        # Merge: combine classification + volume detection
        # ==================================================
        merged_dets = []
        for hdet in hold_dets:
            # First check if it matches a Volume detection
            best_vol_iou = 0
            best_vol = None
            for vdet in volume_dets:
                iou = compute_iou(hdet['bbox'], vdet['bbox'])
                if iou > best_vol_iou:
                    best_vol_iou = iou
                    best_vol = vdet

            # Then check 5-class classification
            best_iou = 0
            best_cdet = None
            for cdet in class_dets:
                iou = compute_iou(hdet['bbox'], cdet['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_cdet = cdet

            # Priority: Volume > Classification > Unknown
            if best_vol_iou >= iou_threshold and best_vol is not None:
                merged_dets.append({
                    'bbox': hdet['bbox'],
                    'confidence': best_vol['confidence'],
                    'class_name': 'Volume',
                })
            elif best_iou >= iou_threshold and best_cdet is not None:
                merged_dets.append({
                    'bbox': hdet['bbox'],
                    'confidence': best_cdet['confidence'],
                    'class_name': best_cdet['class_name'],
                })
            else:
                merged_dets.append({
                    'bbox': hdet['bbox'],
                    'confidence': hdet['confidence'],
                    'class_name': 'Unknown',
                })

        # ==================================================
        # Color Recognition & Route Grouping
        # ==================================================
        # Convert merged_dets to Detection objects for color recognizer
        detection_objects = []
        for i, d in enumerate(merged_dets):
            detection_objects.append(Detection(
                class_id=i, class_name=d['class_name'],
                confidence=d['confidence'], bbox=d['bbox']
            ))

        color_recognizer = load_color_recognizer()
        color_recognizer.params['color_confidence_threshold'] = color_conf_threshold
        color_recognizer.params.setdefault('preprocessing', {})['white_balance'] = bool(white_balance)
        colored_detections = color_recognizer.recognize(image, detection_objects)

        # Assign global ID to each colored detection
        for idx, det in enumerate(colored_detections):
            det.global_id = idx + 1  # 1-based numbering

        # Route grouping (gap is now % of image width — resolution-independent)
        aggregator = RouteAggregator(min_holds_per_route=min_holds, max_horizontal_gap=max_gap_pct / 100.0)
        routes_dict = aggregator.group_by_color(colored_detections, image_width=w)
        routes = list(routes_dict.values())

        # Build hold ID lookup (bbox tuple -> global_id)
        hold_id_map = {}
        for det in colored_detections:
            hold_id_map[tuple(det.bbox)] = det.global_id

        # Route visualization. Line thickness scales with image width so high-res images
        # don't end up with hair-thin route lines after streamlit's downscale.
        route_line_thickness = max(3, w // 350)
        route_label_scale = max(0.6, w / 2200.0)
        visualizer = RouteVisualizer(
            line_thickness=route_line_thickness,
            font_scale=route_label_scale,
            font_thickness=max(2, int(route_label_scale * 2)),
        )

        # Compute adaptive sizing once per image so numbers are legible across resolutions.
        # Strategy: size text to fit the median hold, with a min size proportional to image
        # width so that streamlit's downscale keeps it readable.
        if colored_detections:
            hold_dims = [min(d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1])
                         for d in colored_detections]
            median_dim = int(np.median(hold_dims))
        else:
            median_dim = 30
        gid_target_h = max(14, w // 110)  # target glyph height in source pixels
        gid_target_h = min(gid_target_h, max(14, int(median_dim * 0.55)))
        gid_font_scale = max(0.5, gid_target_h / 22.0)
        gid_thickness = max(2, int(round(gid_font_scale * 2.2)))
        gid_stroke = gid_thickness + max(2, int(round(gid_font_scale * 2)))  # black outline

        def overlay_global_ids(vis, detections, id_map):
            # No filled circle — black-stroked white text keeps the hold visible underneath.
            for det in detections:
                bbox = det.bbox
                gid = id_map.get(tuple(bbox), 0)
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
                label = str(gid)
                sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, gid_font_scale, gid_thickness)[0]
                tx = cx - sz[0] // 2
                ty = cy + sz[1] // 2
                # Black stroke first (legible on bright holds)
                cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            gid_font_scale, (0, 0, 0), gid_stroke, cv2.LINE_AA)
                # White fill on top
                cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                            gid_font_scale, (255, 255, 255), gid_thickness, cv2.LINE_AA)
            return vis

        # ==================================================
        # Difficulty Estimation
        # ==================================================
        difficulty_estimator = DifficultyEstimator()

        # Overall difficulty (uses Vertical as default)
        overall_score, overall_features = difficulty_estimator.estimate_from_detections(
            detection_objects, (h, w), wall_angle='Vertical (90)'
        )
        overall_grade = GradeMapper.score_to_grade(overall_score)

        # Initialize route editing vars (populated in tab3)
        edited_routes_dict = {}
        route_angles = {}

        # ==================================================
        # Results Summary
        # ==================================================
        with col_result:
            classified = sum(1 for d in merged_dets if d['class_name'] != 'Unknown')
            unknown = len(hold_dets) - classified
            result_placeholder.success(
                f"**{len(hold_dets)}** holds | "
                f"**{classified}** classified | "
                f"**{len(routes)}** routes | "
                f"Grade: **{overall_grade}** ({overall_score:.1f}/10)"
            )

        # ==================================================
        # Tabs
        # ==================================================
        st.markdown("---")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Hold Detection",
            "Classification",
            "Color & Routes",
            "Difficulty",
            "Beta",
        ])

        # --- Tab 1: Hold Detection ---
        with tab1:
            st.subheader(f"All Holds ({len(hold_dets)})")
            c1, c2 = st.columns(2)
            with c1:
                vis1 = draw_detections(image, hold_dets, COLORS_BGR)
                st.image(bgr_to_rgb(vis1), use_container_width=True)
                st.download_button("Download", image_to_png_bytes(vis1),
                                   "hold_detection.png", "image/png", use_container_width=True)
            with c2:
                st.subheader(f"Classification ({len(merged_dets)})")
                vis2 = draw_detections(image, merged_dets, COLORS_BGR)
                st.image(bgr_to_rgb(vis2), use_container_width=True)
                st.download_button("Download", image_to_png_bytes(vis2),
                                   "classification.png", "image/png", use_container_width=True,
                                   key="dl_class")

            # Legend
            legend_cols = st.columns(7)
            for i, (name, css_color) in enumerate(COLORS_RGB_CSS.items()):
                count = sum(1 for d in merged_dets if d['class_name'] == name)
                with legend_cols[i]:
                    st.markdown(
                        f"<div style='text-align:center'>"
                        f"<span style='color:{css_color};font-size:16px'><b>{name}</b></span><br>"
                        f"<span style='font-size:22px'><b>{count}</b></span></div>",
                        unsafe_allow_html=True)

        # --- Tab 2: Classification Details ---
        with tab2:
            st.subheader("Classification Details")

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Holds", len(hold_dets))
            s2.metric("Classified", classified)
            s3.metric("Unknown", unknown)
            avg_conf = np.mean([d['confidence'] for d in hold_dets]) if hold_dets else 0
            s4.metric("Avg Confidence", f"{avg_conf:.0%}")

            by_class = defaultdict(list)
            for i, det in enumerate(merged_dets, 1):
                by_class[det['class_name']].append((i, det))

            for class_name in sorted(by_class.keys()):
                with st.expander(f"{class_name} ({len(by_class[class_name])})"):
                    for idx, det in by_class[class_name]:
                        x1, y1, x2, y2 = det['bbox']
                        st.markdown(
                            f"**[{idx}]** {det['class_name']} "
                            f"| Conf: `{det['confidence']:.0%}` "
                            f"| Pos: `({x1},{y1})-({x2},{y2})` "
                            f"| Size: `{x2-x1}x{y2-y1}px`"
                        )

        # --- Tab 3: Color & Routes ---
        with tab3:
            from route_aggregator import Route

            route_keys = list(routes_dict.keys())
            route_labels = [
                f"Route {i+1}: {routes_dict[k].color} ({routes_dict[k].num_holds} holds)"
                for i, k in enumerate(route_keys)
            ]

            # --- Collect unassigned holds ---
            assigned_hold_ids = set()
            for route in routes:
                for hold in route.holds:
                    assigned_hold_ids.add(tuple(hold.bbox if hasattr(hold, 'bbox') else [0,0,0,0]))
            unassigned_holds = [d for d in colored_detections if tuple(d.bbox) not in assigned_hold_ids]

            # --- Route Editor (right column, process first so we can update image) ---
            # Build edited routes from session state
            edited_routes_dict = {}
            route_angles = {}

            col_img, col_edit = st.columns([3, 2])

            with col_edit:
                st.subheader("Color Distribution")
                color_counts = defaultdict(int)
                for det in colored_detections:
                    color_counts[det.color or 'unknown'] += 1
                for color_name, count in sorted(color_counts.items(), key=lambda x: -x[1]):
                    st.markdown(f"**{color_name}**: {count} holds")

                st.markdown("---")
                st.subheader("Route Editor")

                for i, (key, route) in enumerate(routes_dict.items()):
                    with st.expander(f"Route {i+1}: {route.color} ({route.num_holds} holds)"):
                        # Wall angle per route
                        r_angle = st.selectbox(
                            "Wall angle", list(WALL_ANGLE_OPTIONS.keys()),
                            index=1, key=f"angle_{i}"
                        )
                        route_angles[key] = r_angle

                        # Current holds
                        st.markdown("**Holds** (uncheck to remove):")
                        kept_holds = []
                        for j, hold in enumerate(route.ordered_holds):
                            gid = hold_id_map.get(tuple(hold.bbox), 0) if hasattr(hold, 'bbox') else 0
                            name = hold.class_name if hasattr(hold, 'class_name') else '?'
                            clr = hold.color if hasattr(hold, 'color') else '?'
                            if st.checkbox(f"#{gid} {name} ({clr})", value=True, key=f"k_{i}_{j}"):
                                kept_holds.append(hold)

                        # Add unassigned
                        if unassigned_holds:
                            add_opts = [
                                f"#{hold_id_map.get(tuple(u.bbox),0)} {u.class_name} ({u.color or '?'})"
                                for u in unassigned_holds
                            ]
                            adds = st.multiselect("Add holds", add_opts, [], key=f"a_{i}")
                            for sel in adds:
                                kept_holds.append(unassigned_holds[add_opts.index(sel)])

                        if kept_holds:
                            edited_routes_dict[key] = Route(color=route.color, holds=kept_holds)

                        # Difficulty for this route
                        if kept_holds and len(kept_holds) >= 2:
                            rs, rf = difficulty_estimator.estimate_from_detections(
                                kept_holds, (h, w), wall_angle=r_angle
                            )
                            rg = GradeMapper.score_to_grade(rs)
                            st.metric("Difficulty", f"{rg} ({rs:.1f}/10)")
                        elif kept_holds:
                            st.info("Need 2+ holds for difficulty")

            # --- Route Image (left column, uses edited routes) ---
            with col_img:
                # Route filter
                show_all = st.checkbox("Show all routes", value=True, key="show_all_routes")
                if show_all:
                    display_dict = edited_routes_dict if edited_routes_dict else routes_dict
                else:
                    selected = st.multiselect("Select routes", route_labels, [], key="route_sel")
                    if selected:
                        sel_idx = [route_labels.index(s) for s in selected]
                        src = edited_routes_dict if edited_routes_dict else routes_dict
                        display_dict = {route_keys[i]: src[route_keys[i]] for i in sel_idx if route_keys[i] in src}
                    else:
                        display_dict = {}

                # Draw routes (sequence numbers off — overlay shows global IDs at adaptive size)
                if display_dict:
                    vis_routes = visualizer.visualize_routes(image, display_dict, show_sequence=False)
                else:
                    vis_routes = image.copy()

                vis_routes = overlay_global_ids(vis_routes, colored_detections, hold_id_map)

                st.image(bgr_to_rgb(vis_routes), use_container_width=True)
                st.download_button("Download Routes", image_to_png_bytes(vis_routes),
                                   "routes.png", "image/png", use_container_width=True)

        # --- Tab 4: Difficulty ---
        with tab4:
            st.subheader("Difficulty Analysis")

            d1, d2, d3 = st.columns(3)
            d1.metric("Overall Grade", overall_grade)
            d2.metric("Overall Score", f"{overall_score:.1f} / 10")
            d3.metric("Routes", len(edited_routes_dict) if edited_routes_dict else len(routes))

            # Per-route difficulty using edited routes and per-route angles
            src_routes = edited_routes_dict if edited_routes_dict else routes_dict
            if src_routes:
                st.markdown("### Per-Route Difficulty")
                for i, (key, rt) in enumerate(src_routes.items()):
                    if rt.holds and len(rt.holds) >= 2:
                        r_angle = route_angles.get(key, 'Vertical (90)')
                        rs, rf = difficulty_estimator.estimate_from_detections(
                            rt.holds, (h, w), wall_angle=r_angle
                        )
                        rg = GradeMapper.score_to_grade(rs)
                        with st.expander(f"Route {i+1}: {rt.color} | **{rg}** ({rs:.1f}/10) | {rt.num_holds} holds | {r_angle.split('(')[0].strip()}"):
                            fc1, fc2, fc3 = st.columns(3)
                            fc1.markdown(f"Hold Type: **{rf.get('hold_type', 0):.1f}**")
                            fc2.markdown(f"Size Var: **{rf.get('hold_size_ratio', 0):.1f}**")
                            fc3.markdown(f"Spacing: **{rf.get('spacing', 0):.1f}**")
                            fc4, fc5, fc6 = st.columns(3)
                            fc4.markdown(f"Count: **{rf.get('hold_count', 0):.1f}**")
                            fc5.markdown(f"Span: **{rf.get('lateral_span', 0):.1f}**")
                            fc6.markdown(f"Continuity: **{rf.get('continuity', 0):.1f}**")
                            st.markdown(f"Wall angle: **{r_angle}** (x{rf.get('wall_angle_multiplier', 1):.2f})")

            st.markdown("---")
            st.markdown("### Scoring Formula & References")
            st.markdown(DifficultyEstimator.get_formula_text())

            # Export JSON
            export_data = {
                'overall': {'score': overall_score, 'grade': overall_grade,
                            'features': {k: float(v) for k, v in overall_features.items()}},
                'holds': len(hold_dets),
                'classified': classified,
                'detections': [d for d in merged_dets],
            }
            st.download_button(
                "Export Analysis (JSON)",
                json.dumps(export_data, indent=2, ensure_ascii=False).encode('utf-8'),
                "rcri_analysis.json", "application/json", use_container_width=True
            )

        # --- Tab 5: Beta Recommendation ---
        with tab5:
            from beta_recommender import (
                recommend_beta, draw_beta, beta_summary_text,
                path_to_stances, render_stance, make_beta_animation,
            )
            st.subheader("Recommended Climbing Sequence")
            st.caption(
                "A* search over the route's holds with reach budget keyed off "
                "median hold size. Hands alternate L/R; Volumes are tagged as "
                "foot-friendly. Single image is enough — no video needed."
            )

            beta_src_routes = edited_routes_dict if edited_routes_dict else routes_dict
            if not beta_src_routes:
                st.info("No routes detected. Try lowering colour confidence or "
                        "uploading a clearer image.")
            else:
                route_labels = []
                route_keys = []
                for key, rt in beta_src_routes.items():
                    if rt.holds and len(rt.holds) >= 2:
                        route_labels.append(f"Route {len(route_labels)+1}: {rt.color} ({rt.num_holds} holds)")
                        route_keys.append(key)

                if not route_labels:
                    st.info("No route has enough holds (min 2) to recommend a beta.")
                else:
                    chosen_idx = st.selectbox("Pick a route", range(len(route_labels)),
                                              format_func=lambda i: route_labels[i],
                                              key="beta_route_pick")
                    bc1, bc2 = st.columns(2)
                    reach_units = bc1.slider(
                        "Reach budget (× median hold size)", 3.0, 12.0, 6.0, 0.5,
                        key="beta_reach",
                        help="Larger = climber can span bigger gaps.",
                    )
                    sideways_pen = bc2.slider(
                        "Sideways penalty", 0.0, 2.0, 0.5, 0.1,
                        key="beta_side_pen",
                        help="Higher = path prefers going straight up.",
                    )

                    chosen_route = beta_src_routes[route_keys[chosen_idx]]
                    # Each hold object has .to_dict()
                    route_dets = [
                        h.to_dict() if hasattr(h, "to_dict") else dict(h)
                        for h in chosen_route.holds
                    ]
                    steps, beta_holds = recommend_beta(
                        route_dets, reach_units=reach_units,
                        sideways_penalty=sideways_pen,
                    )

                    if not steps:
                        st.warning(
                            "Couldn't connect a path. Increase the reach budget — "
                            "the holds on this route are likely further apart "
                            "than the current budget allows."
                        )
                    else:
                        beta_vis = draw_beta(image, steps, all_route_holds=beta_holds)
                        st.image(bgr_to_rgb(beta_vis), use_container_width=True)
                        st.download_button(
                            "Download annotated beta",
                            image_to_png_bytes(beta_vis),
                            file_name=f"rcri_beta_{chosen_route.color}.png",
                            mime="image/png",
                            use_container_width=True,
                        )

                        bm1, bm2, bm3 = st.columns(3)
                        bm1.metric("Moves", len(steps))
                        # crude path length
                        plen = sum(
                            ((steps[i+1].cx - steps[i].cx) ** 2 +
                             (steps[i+1].cy - steps[i].cy) ** 2) ** 0.5
                            for i in range(len(steps) - 1)
                        )
                        bm2.metric("Path length (px)", f"{plen:.0f}")
                        # vertical gain
                        gain = steps[0].cy - steps[-1].cy
                        bm3.metric("Vertical gain (px)", f"{gain:.0f}")

                        with st.expander("Move-by-move", expanded=False):
                            st.text(beta_summary_text(steps))

                        # ----- 4-limb stance + animation -----
                        st.markdown("### Stance per Step (4 limbs + CoG)")
                        stances = path_to_stances(steps, image.shape)
                        if not stances:
                            st.info("Need at least 2 path holds to build a stance.")
                        else:
                            from beta_recommender import _estimate_route_climber_height
                            consistent_body_h = _estimate_route_climber_height(stances)
                            scale_pct = st.slider(
                                "Climber size (% of auto-fit)", 50, 200, 100, 10,
                                key=f"beta_stance_scale_{chosen_idx}",
                                help="Tune the figure size if it looks too big or too small.",
                            )
                            consistent_body_h *= (scale_pct / 100.0)

                            stance_idx = st.slider(
                                "Step", 0, len(stances) - 1, 0,
                                key=f"beta_stance_idx_{chosen_idx}",
                                help="Drag to scrub through the climbing sequence.",
                            )

                            # Render mode: geometric stick figure (default) or
                            # retrieval from real-climber pose library.
                            library_path = ROOT / "data/way_up/stance_library.npz"
                            render_mode = st.radio(
                                "Render mode",
                                ["Geometric (anatomical model)",
                                 "Retrieval (real climber pose)" if library_path.exists()
                                 else "Retrieval (build library first)"],
                                horizontal=True,
                                key=f"beta_render_mode_{chosen_idx}",
                            )

                            cur = stances[stance_idx]
                            if render_mode.startswith("Retrieval") and library_path.exists():
                                from stance_retrieval import (StanceRetriever,
                                                                render_retrieved_pose)
                                retriever = StanceRetriever(str(library_path))
                                hits = retriever.query(
                                    cur.left_hand, cur.right_hand,
                                    cur.left_foot, cur.right_foot,
                                    k=1,
                                )
                                if hits:
                                    h0 = hits[0]
                                    status = (f"Step {cur.step}/{stances[-1].step}  "
                                              f"matched {h0.source.get('video','?')}#"
                                              f"{h0.source.get('frame','?')}  "
                                              f"d={h0.distance:.3f}")
                                    stance_vis = render_retrieved_pose(
                                        image, h0,
                                        all_route_holds=beta_holds,
                                        target_limbs={
                                            "LH": cur.left_hand, "RH": cur.right_hand,
                                            "LF": cur.left_foot, "RF": cur.right_foot,
                                        },
                                        status_text=status,
                                    )
                                else:
                                    st.warning("library is empty — falling back to geometric")
                                    stance_vis = render_stance(
                                        image, cur, all_route_holds=beta_holds,
                                        total_steps=stances[-1].step,
                                        body_height=consistent_body_h,
                                    )
                            else:
                                stance_vis = render_stance(
                                    image, cur, all_route_holds=beta_holds,
                                    total_steps=stances[-1].step,
                                    body_height=consistent_body_h,
                                )
                                if not library_path.exists():
                                    st.caption(
                                        "Tip: build the retrieval library "
                                        "(`scripts/build_pose_dataset.py`) to use "
                                        "real climber poses instead of the "
                                        "geometric model."
                                    )
                            st.image(bgr_to_rgb(stance_vis), use_container_width=True)

                            ac1, ac2, ac3 = st.columns(3)
                            anim_fps = ac1.slider(
                                "Animation fps", 10, 30, 20, 5, key="beta_anim_fps")
                            anim_step_ms = ac2.slider(
                                "Time per move (ms)", 300, 2000, 1000, 100,
                                key="beta_anim_step_ms")
                            gen_anim = ac3.button(
                                "Generate animation", type="primary",
                                key="beta_gen_anim",
                                use_container_width=True,
                            )

                            if gen_anim:
                                frames_per_step = max(2, int(anim_fps * anim_step_ms / 1000))
                                anim_path = ROOT / "outputs" / f"beta_{chosen_route.color}_{int(time.time())}.mp4"
                                anim_path.parent.mkdir(parents=True, exist_ok=True)
                                # If user picked Retrieval mode and library exists,
                                # produce real-pose animation; otherwise geometric.
                                anim_retriever = None
                                if (render_mode.startswith("Retrieval")
                                        and library_path.exists()):
                                    from stance_retrieval import StanceRetriever
                                    anim_retriever = StanceRetriever(str(library_path))
                                with st.spinner(f"Rendering {len(stances)} stances..."):
                                    n = make_beta_animation(
                                        image, stances, anim_path,
                                        fps=anim_fps,
                                        frames_per_step=frames_per_step,
                                        all_route_holds=beta_holds,
                                        body_height=consistent_body_h,
                                        retriever=anim_retriever,
                                    )
                                st.success(f"Wrote {n} frames -> `{anim_path.name}`")
                                st.video(str(anim_path))
                                st.download_button(
                                    "Download beta animation",
                                    anim_path.read_bytes(),
                                    file_name=anim_path.name,
                                    mime="video/mp4",
                                    use_container_width=True,
                                )

else:
    st.info("Upload an image to start detection")

    st.markdown("---")
    st.subheader("Full Analysis Pipeline")
    st.markdown("""
    1. **Hold Detection** - Detect all holds using models trained on 5000+ images
    2. **Classification** - Classify each hold (Crimp, Jug, Pinch, Pocket, Sloper, Volume)
    3. **Color Recognition** - Identify hold colors and group into routes
    4. **Difficulty Estimation** - Estimate route difficulty (V0-V10 scale)
    """)

    st.subheader("Hold Types")
    type_cols = st.columns(7)
    types_info = [
        ("Crimp", "Small edge"), ("Jug", "Large handle"), ("Pinch", "Pinch grip"),
        ("Pocket", "Hole grip"), ("Sloper", "Sloping"), ("Volume", "Geometric"),
        ("Unknown", "Unclassified"),
    ]
    for i, (name, desc) in enumerate(types_info):
        css = COLORS_RGB_CSS.get(name, 'rgb(160,160,160)')
        with type_cols[i]:
            st.markdown(
                f"<div style='text-align:center'>"
                f"<span style='color:{css};font-size:16px'><b>{name}</b></span><br>"
                f"<span style='font-size:12px'>{desc}</span></div>",
                unsafe_allow_html=True)

st.markdown("---")

# ============================================================
# Pose & Beta Analysis (Video)
# ============================================================
st.subheader("Pose & Beta Analysis (Video)")
st.caption(
    "Upload a climbing video; YOLOv8n-pose locates the climber and overlays "
    "a 17-keypoint skeleton on every frame. Optionally also runs the hold "
    "detector to set up beta extraction (which hold each wrist/ankle is on)."
)

video_col_left, video_col_right = st.columns([2, 3])

with video_col_left:
    pose_video_file = st.file_uploader(
        "Climbing video", type=["mp4", "mov", "avi", "mkv"], key="pose_video_upload",
    )
    suggest_videos = sorted((ROOT / "outputs").glob("jetson_run_*/camera_output*.mp4"))
    suggest_choice = None
    if suggest_videos:
        labels = ["(none)"] + [str(p.relative_to(ROOT)) for p in suggest_videos]
        picked = st.selectbox("...or pick a Jetson recording", labels, index=0,
                              key="pose_video_pick")
        if picked != "(none)":
            suggest_choice = ROOT / picked

    overlay_holds = st.checkbox("Also overlay hold detections", value=False,
                                 help="Adds a second model pass per frame; ~2x slower.")
    pose_max_frames = st.number_input("Max frames (0 = full)", 0, 100000, 600, 30,
                                       key="pose_max_frames")
    pose_conf = st.slider("Pose confidence", 0.05, 0.9, 0.25, 0.05, key="pose_conf")

with video_col_right:
    pose_status = st.empty()
    pose_video_holder = st.empty()

run_pose = st.button("Run pose analysis", type="primary",
                      disabled=(pose_video_file is None and suggest_choice is None))

if run_pose:
    # Resolve input source
    if pose_video_file is not None:
        in_path = Path(tempfile.gettempdir()) / f"rcri_pose_in_{int(time.time())}.mp4"
        in_path.write_bytes(pose_video_file.read())
    else:
        in_path = suggest_choice

    out_path = Path("outputs") / f"pose_{in_path.stem}_{int(time.time())}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        st.error(f"Could not open video: {in_path}")
    else:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 20
        w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_frames = total_frames if pose_max_frames == 0 else min(total_frames, int(pose_max_frames))

        pose_status.info(f"Source: {w_in}×{h_in} @ {fps_in:.0f}fps, {total_frames} frames "
                          f"→ processing {target_frames}")

        pose_model = YOLO("yolov8n-pose.pt")  # ultralytics auto-downloads if missing
        hold_model_for_video = None
        if overlay_holds and hold_model_path and Path(hold_model_path).exists():
            hold_model_for_video = load_model(hold_model_path)

        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w_in, h_in)
        )

        # COCO 17-keypoint skeleton
        SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
                    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
                    (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]

        progress = st.progress(0.0)
        per_frame_counts = []
        frame_idx = 0
        while frame_idx < target_frames:
            ret, frame = cap.read()
            if not ret:
                break

            r = pose_model(frame, imgsz=416, conf=pose_conf, verbose=False)[0]
            vis = frame.copy()
            persons = 0
            if r.keypoints is not None and r.boxes is not None:
                for box, kpts in zip(r.boxes, r.keypoints):
                    persons += 1
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    kp = kpts.data[0].cpu().numpy()  # [17, 3]
                    for a, b in SKELETON:
                        if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                            cv2.line(vis, (int(kp[a, 0]), int(kp[a, 1])),
                                     (int(kp[b, 0]), int(kp[b, 1])), (0, 255, 0), 2)
                    for x, y, c in kp:
                        if c > 0.3:
                            cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)

            holds_n = 0
            if hold_model_for_video is not None:
                hr = hold_model_for_video(frame, imgsz=416, conf=conf_threshold,
                                          verbose=False)[0]
                holds_n = len(hr.boxes)
                for hb in hr.boxes:
                    hx1, hy1, hx2, hy2 = hb.xyxy[0].cpu().numpy().astype(int)
                    cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), (255, 128, 0), 1)

            cv2.rectangle(vis, (0, 0), (260, 26), (0, 0, 0), -1)
            cv2.putText(vis, f"frame {frame_idx + 1}/{target_frames}  persons:{persons}  holds:{holds_n}",
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            writer.write(vis)
            per_frame_counts.append((persons, holds_n))
            frame_idx += 1

            if frame_idx % 10 == 0 or frame_idx == target_frames:
                progress.progress(frame_idx / max(target_frames, 1))
                pose_status.info(f"frame {frame_idx}/{target_frames}  "
                                 f"persons:{persons}  holds:{holds_n}")

        cap.release()
        writer.release()

        total_persons = sum(c[0] for c in per_frame_counts)
        frames_with_person = sum(1 for c in per_frame_counts if c[0] > 0)
        pose_status.success(
            f"Done. {len(per_frame_counts)} frames processed, "
            f"{frames_with_person} had a climber, total persons emitted: {total_persons}. "
            f"Saved to `{out_path}`."
        )
        with pose_video_holder.container():
            st.video(str(out_path))
            st.download_button(
                "Download annotated video",
                out_path.read_bytes(),
                file_name=out_path.name,
                mime="video/mp4",
            )

st.markdown("---")
st.markdown("<div style='text-align:center'><p>RCRI Climbing Hold Detection | Columbia University E6792</p></div>",
            unsafe_allow_html=True)
