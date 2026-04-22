"""
RCRI Climbing Hold Detection Interface - Two-Stage Pipeline

View 1: Hold Detection (all holds)
View 2: Hold Classification (6 types + Unknown)

Usage: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import sys
import io
from PIL import Image
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent / "scripts"))

st.set_page_config(
    page_title="RCRI Hold Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("RCRI Climbing Hold Detection System")
st.markdown("---")

# --- Sidebar ---
st.sidebar.header("Configuration")

model_choice = st.sidebar.selectbox(
    "Hold Detector (Stage 1)",
    options=[
        "Fast (YOLOv8n)",
        "Balanced (YOLOv8s)",
        "Accurate (YOLOv8m)",
    ],
    help="Fast: Real-time | Balanced: General purpose | Accurate: Offline analysis"
)

hold_model_paths = {
    "Fast (YOLOv8n)": "weights/best_hold_n.pt",         # mAP50=0.789
    "Balanced (YOLOv8s)": "weights/best_hold_s.pt",      # mAP50=0.825
    "Accurate (YOLOv8m)": "weights/best_hold_m.pt",      # mAP50=0.835
}

classifier_choice = st.sidebar.selectbox(
    "Classifier (Stage 2)",
    options=[
        "Fast (YOLOv8n)",
        "Balanced (YOLOv8s)",
        "Accurate (YOLOv8m)",
    ],
    help="Classifies detected holds into specific types"
)

class_model_paths = {
    "Fast (YOLOv8n)": "weights/best_class_n.pt",         # 5-class mAP50=0.781
    "Balanced (YOLOv8s)": "weights/best_class_s.pt",      # 5-class mAP50=0.763
    "Accurate (YOLOv8m)": "weights/best_class_m.pt",      # 5-class mAP50=0.796
}

# Resolve model paths with fallbacks
hold_model_path = hold_model_paths[model_choice]
if not Path(hold_model_path).exists():
    # Try any available hold model
    for p in ["weights/best_hold_m.pt", "weights/best_hold_s.pt", "weights/best_hold_n.pt"]:
        if Path(p).exists():
            hold_model_path = p
            break
    else:
        hold_model_path = None

class_model_path = class_model_paths[classifier_choice]
if not Path(class_model_path).exists():
    # Try any 6class model, then fallback to original 5-class
    for p in ["weights/best_6class_m.pt", "weights/best_6class_s.pt", "weights/best_6class_n.pt", "weights/best.pt"]:
        if Path(p).exists():
            class_model_path = p
            break
    else:
        class_model_path = None

st.sidebar.markdown("---")

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.01,
    max_value=0.5,
    value=0.1,
    step=0.01,
)

iou_threshold = st.sidebar.slider(
    "IoU Threshold (Unknown matching)",
    min_value=0.1,
    max_value=0.8,
    value=0.3,
    step=0.05,
    help="Stage 1 detections overlapping with Stage 2 above this IoU are classified; otherwise Unknown"
)

show_info = st.sidebar.checkbox("Show Details", value=True)

# Show model status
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

# --- Colors ---
COLORS_BGR = {
    'Hold': (0, 200, 0),
    'Crimp': (0, 128, 255),     # Orange in BGR
    'Jug': (255, 128, 0),       # Blue in BGR
    'Pinch': (0, 0, 255),       # Red in BGR
    'Pocket': (0, 200, 0),      # Green in BGR
    'Sloper': (255, 0, 180),    # Purple in BGR
    'Volume': (0, 200, 200),    # Yellow in BGR
    'Unknown': (160, 160, 160), # Gray
}

COLORS_RGB_CSS = {
    'Crimp': 'rgb(255, 128, 0)',
    'Jug': 'rgb(0, 128, 255)',
    'Pinch': 'rgb(255, 0, 0)',
    'Pocket': 'rgb(0, 200, 0)',
    'Sloper': 'rgb(180, 0, 255)',
    'Volume': 'rgb(0, 200, 200)',
    'Unknown': 'rgb(160, 160, 160)',
}


@st.cache_resource
def load_model(path):
    """Load a YOLO model"""
    from ultralytics import YOLO
    return YOLO(path)


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1,y1,x2,y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0


def draw_detections(image, detections, color_map):
    """Draw bounding boxes on image with large readable labels"""
    vis = image.copy()
    h, w = vis.shape[:2]

    # Scale font based on image size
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

        # Background for label
        cv2.rectangle(
            vis,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0] + 6, y1),
            color, -1
        )
        cv2.putText(
            vis, label,
            (x1 + 3, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (255, 255, 255), thickness
        )

    return vis


# --- Upload ---
col_upload, col_result = st.columns(2)

with col_upload:
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader(
        "Select a climbing wall image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supported formats: JPG, PNG, BMP"
    )

with col_result:
    st.subheader("Detection Results")
    result_placeholder = st.empty()

if uploaded_file is not None:
    image_data = uploaded_file.read()
    image_array = np.frombuffer(image_data, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Failed to read image")
    else:
        h, w = image.shape[:2]
        with col_upload:
            st.info(f"Image size: {w} x {h} px")

        temp_path = "/tmp/rcri_temp_image.jpg"
        cv2.imwrite(temp_path, image)

        # --- Stage 1: Hold Detection ---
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

        # --- Stage 2: Classification ---
        class_dets = []
        if class_model_path and Path(class_model_path).exists():
            class_model = load_model(class_model_path)
            # Detect number of classes from model
            nc = class_model.model.nc if hasattr(class_model.model, 'nc') else 5
            if nc == 5:
                class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']
            else:
                class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper', 'Volume']

            results = class_model(temp_path, conf=conf_threshold, imgsz=416, verbose=False)
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls)
                class_dets.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(box.conf),
                    'class_name': class_names[cls_id] if cls_id < len(class_names) else f"Class_{cls_id}",
                })

        # --- Merge: classify hold detections ---
        merged_dets = []
        for hdet in hold_dets:
            best_iou = 0
            best_cdet = None
            for cdet in class_dets:
                iou = compute_iou(hdet['bbox'], cdet['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_cdet = cdet

            if best_iou >= iou_threshold and best_cdet is not None:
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

        # --- Results Summary ---
        with col_result:
            classified = sum(1 for d in merged_dets if d['class_name'] != 'Unknown')
            unknown = len(hold_dets) - classified
            result_placeholder.success(
                f"Found **{len(hold_dets)}** holds: "
                f"**{classified}** classified, **{unknown}** unknown"
            )

        # --- Two Views ---
        st.markdown("---")

        view_col1, view_col2 = st.columns(2)

        with view_col1:
            st.subheader(f"Hold Detection ({len(hold_dets)} holds)")
            vis1 = draw_detections(image, hold_dets, COLORS_BGR)
            vis1_rgb = cv2.cvtColor(vis1, cv2.COLOR_BGR2RGB)
            st.image(vis1_rgb, use_container_width=True)

            # Download button
            buf1 = io.BytesIO()
            Image.fromarray(vis1_rgb).save(buf1, format="PNG")
            st.download_button("Download Hold Detection", buf1.getvalue(),
                               "hold_detection.png", "image/png", use_container_width=True)

        with view_col2:
            st.subheader(f"Classification ({len(merged_dets)} holds)")
            vis2 = draw_detections(image, merged_dets, COLORS_BGR)
            vis2_rgb = cv2.cvtColor(vis2, cv2.COLOR_BGR2RGB)
            st.image(vis2_rgb, use_container_width=True)

            # Download button
            buf2 = io.BytesIO()
            Image.fromarray(vis2_rgb).save(buf2, format="PNG")
            st.download_button("Download Classification", buf2.getvalue(),
                               "classification.png", "image/png", use_container_width=True)

        # --- Legend ---
        st.markdown("---")
        legend_cols = st.columns(7)
        for i, (name, css_color) in enumerate(COLORS_RGB_CSS.items()):
            count = sum(1 for d in merged_dets if d['class_name'] == name)
            with legend_cols[i]:
                st.markdown(
                    f"<div style='text-align:center'>"
                    f"<span style='color:{css_color}; font-size:18px'><b>{name}</b></span><br>"
                    f"<span style='font-size:24px'><b>{count}</b></span></div>",
                    unsafe_allow_html=True
                )

        # --- Statistics ---
        if show_info:
            st.markdown("---")
            st.subheader("Statistics")

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Holds", len(hold_dets))
            s2.metric("Classified", classified)
            s3.metric("Unknown", unknown)
            avg_conf = np.mean([d['confidence'] for d in hold_dets]) if hold_dets else 0
            s4.metric("Avg Confidence", f"{avg_conf:.0%}")

            # Detection list by class
            st.markdown("### Detection List")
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

else:
    st.info("Upload an image to start detection")

    st.markdown("---")
    st.subheader("Two-Stage Detection Pipeline")
    st.markdown("""
    - **Stage 1** - Detect all holds using a hold detector trained on 5000+ images
    - **Stage 2** - Classify each detected hold into specific types
    - Unclassified holds are marked as **Unknown**
    """)

    st.subheader("Hold Types")
    type_cols = st.columns(7)
    types_info = [
        ("Crimp", "Small edge grip"),
        ("Jug", "Large handle"),
        ("Pinch", "Pinching motion"),
        ("Pocket", "Hole grip"),
        ("Sloper", "Sloping surface"),
        ("Volume", "Large geometric"),
        ("Unknown", "Unclassified"),
    ]
    for i, (name, desc) in enumerate(types_info):
        css = COLORS_RGB_CSS.get(name, 'rgb(160,160,160)')
        with type_cols[i]:
            st.markdown(
                f"<div style='text-align:center'>"
                f"<span style='color:{css}; font-size:16px'><b>{name}</b></span><br>"
                f"<span style='font-size:12px'>{desc}</span></div>",
                unsafe_allow_html=True
            )

st.markdown("---")
st.markdown(
    "<div style='text-align: center'>"
    "<p>RCRI Climbing Hold Detection | Columbia University E6792</p>"
    "</div>",
    unsafe_allow_html=True
)
