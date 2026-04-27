"""
RCRI Real-Time Climbing Hold Detection - Video Demo

Processes video frame-by-frame with YOLOv8 detection + classification.
Supports: uploaded video, webcam, or demo video.

Usage: streamlit run app_video.py
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
from pathlib import Path
import sys
import io
import time
from collections import defaultdict, Counter
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "scripts"))

st.set_page_config(page_title="RCRI Video Detection", layout="wide")
st.title("RCRI Real-Time Hold Detection - Video")
st.markdown("---")

# --- Sidebar ---
st.sidebar.header("Model")
model_choice = st.sidebar.selectbox(
    "Detection Model",
    ["Fast (YOLOv8n)", "Balanced (YOLOv8s)", "Accurate (YOLOv8m)"],
    index=2,
)

model_paths = {
    "Fast (YOLOv8n)": "weights/best_class_n.pt",
    "Balanced (YOLOv8s)": "weights/best_class_s.pt",
    "Accurate (YOLOv8m)": "weights/best_class_m.pt",
}

# Fallback
model_path = model_paths[model_choice]
if not Path(model_path).exists():
    for p in ["weights/best_class_m.pt", "weights/best_class_s.pt", "weights/best_class_n.pt", "weights/best.pt"]:
        if Path(p).exists():
            model_path = p
            break

st.sidebar.markdown("---")
st.sidebar.header("Detection")
conf_threshold = st.sidebar.slider("Confidence", 0.05, 0.8, 0.25, 0.05)
process_every_n = st.sidebar.slider("Process every N frames", 1, 10, 1,
                                     help="Skip frames for faster processing. 1=every frame, 5=every 5th frame")

st.sidebar.markdown("---")
st.sidebar.header("Display")
show_fps = st.sidebar.checkbox("Show FPS", value=True)
show_stats = st.sidebar.checkbox("Show Stats Panel", value=True)
show_trails = st.sidebar.checkbox("Show Detection Trails", value=False,
                                   help="Show recent detection positions as fading dots")

st.sidebar.markdown("---")
if Path(model_path).exists():
    st.sidebar.success(f"Model: {Path(model_path).name}")
else:
    st.sidebar.error("No model found!")

# --- Colors ---
CLASS_NAMES = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']
COLORS_BGR = {
    'Crimp': (0, 128, 255),
    'Jug': (255, 128, 0),
    'Pinch': (0, 0, 255),
    'Pocket': (0, 200, 0),
    'Sloper': (255, 0, 180),
}
COLORS_RGB = {k: (v[2], v[1], v[0]) for k, v in COLORS_BGR.items()}


@st.cache_resource
def load_model(path):
    from ultralytics import YOLO
    model = YOLO(path)
    # Warmup
    dummy = np.zeros((416, 416, 3), dtype=np.uint8)
    model(dummy, imgsz=416, verbose=False)
    return model


def draw_detections_on_frame(frame, boxes, font_scale=0.5, thickness=2):
    """Draw detections on a video frame"""
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        name = box['class_name']
        conf = box['confidence']
        color = COLORS_BGR.get(name, (0, 255, 0))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = f"{name} {conf:.0%}"
        sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        cv2.rectangle(frame, (x1, y1 - sz[1] - 8), (x1 + sz[0] + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    return frame


def draw_stats_overlay(frame, detections, fps, frame_idx):
    """Draw semi-transparent stats panel on frame"""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Stats panel background
    panel_w, panel_h = 220, 160
    cv2.rectangle(overlay, (w - panel_w - 10, 10), (w - 10, panel_h + 10), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    # Text
    x0 = w - panel_w
    y0 = 30
    cv2.putText(frame, f"FPS: {fps:.1f}", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    counts = Counter(d['class_name'] for d in detections)
    total = len(detections)
    cv2.putText(frame, f"Holds: {total}", (x0, y0 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    y = y0 + 50
    for name in CLASS_NAMES:
        count = counts.get(name, 0)
        color = COLORS_BGR.get(name, (255, 255, 255))
        cv2.putText(frame, f"{name}: {count}", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        y += 20

    return frame


# --- Video Source ---
st.subheader("Video Source")

demo_videos = {
    "Indoor Gym (30s)": "outputs/indoor_climb_demo.mp4",
    "Tokyo Bobat Gym (30s)": "outputs/tokyo_gym_demo.mp4",
}
available_demos = {k: v for k, v in demo_videos.items() if Path(v).exists()}

source = st.radio(
    "Select source",
    ["Upload Video"] + list(available_demos.keys()),
    horizontal=True,
)

video_path = None

if source == "Upload Video":
    uploaded = st.file_uploader("Upload a climbing video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp.write(uploaded.read())
        tmp.flush()
        video_path = tmp.name
elif source in available_demos:
    video_path = available_demos[source]

# --- Process Video ---
if video_path and Path(video_path).exists():
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / video_fps

    st.info(f"Video: {vid_w}x{vid_h}, {video_fps:.0f}fps, {duration:.1f}s ({total_frames} frames)")

    # Load model
    model = load_model(model_path)
    nc = model.model.nc if hasattr(model.model, 'nc') else 5
    names = CLASS_NAMES[:nc]

    col_video, col_stats = st.columns([3, 1])

    with col_stats:
        st.markdown("### Live Stats")
        stats_total = st.empty()
        stats_breakdown = st.empty()
        stats_fps = st.empty()
        progress = st.progress(0)

    with col_video:
        frame_display = st.empty()

    # Process button
    if st.button("Start Detection", type="primary", use_container_width=True):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        last_detections = []
        all_detections_count = Counter()
        fps_history = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            t_start = time.time()

            # Run detection on selected frames
            if frame_idx % process_every_n == 0:
                results = model(frame, conf=conf_threshold, imgsz=416, verbose=False)
                last_detections = []
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls)
                    det = {
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(box.conf),
                        'class_name': names[cls_id] if cls_id < len(names) else f'Class_{cls_id}',
                    }
                    last_detections.append(det)
                    all_detections_count[det['class_name']] += 1

            # Draw on frame
            vis_frame = draw_detections_on_frame(frame.copy(), last_detections)

            t_end = time.time()
            current_fps = 1.0 / max(t_end - t_start, 0.001)
            fps_history.append(current_fps)
            avg_fps = np.mean(fps_history[-30:])

            if show_stats:
                vis_frame = draw_stats_overlay(vis_frame, last_detections, avg_fps, frame_idx)

            # Display
            frame_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
            frame_display.image(frame_rgb, use_container_width=True)

            # Update stats
            progress.progress(min(1.0, frame_idx / max(total_frames - 1, 1)))

            with col_stats:
                stats_total.metric("Total Holds", len(last_detections))
                stats_fps.metric("FPS", f"{avg_fps:.1f}")

                breakdown_text = ""
                for name in names:
                    count = sum(1 for d in last_detections if d['class_name'] == name)
                    r, g, b = COLORS_RGB.get(name, (255, 255, 255))
                    breakdown_text += f"<span style='color:rgb({r},{g},{b})'><b>{name}: {count}</b></span><br>"
                stats_breakdown.markdown(breakdown_text, unsafe_allow_html=True)

            frame_idx += 1

        cap.release()
        progress.progress(1.0)

        # Final summary
        st.markdown("---")
        st.subheader("Detection Summary")
        s1, s2, s3 = st.columns(3)
        s1.metric("Total Frames", frame_idx)
        s2.metric("Avg FPS", f"{np.mean(fps_history):.1f}")
        s3.metric("Total Detections", sum(all_detections_count.values()))

        st.markdown("### Class Distribution (cumulative)")
        for name in names:
            count = all_detections_count.get(name, 0)
            r, g, b = COLORS_RGB.get(name, (255, 255, 255))
            st.markdown(f"<span style='color:rgb({r},{g},{b});font-size:18px'><b>{name}: {count}</b></span>",
                        unsafe_allow_html=True)

    cap.release()

else:
    if source == "Upload Video":
        st.info("Upload a video to start real-time detection")
    st.markdown("""
    ### Features
    - Real-time hold detection and classification on video
    - Adjustable confidence threshold and frame skip
    - Live FPS counter and detection statistics
    - Supports uploaded videos and demo clip

    ### Hold Types
    - **Crimp** - Small edge grip
    - **Jug** - Large handle
    - **Pinch** - Pinch grip
    - **Pocket** - Hole grip
    - **Sloper** - Sloping surface
    """)

st.markdown("---")
st.markdown("<div style='text-align:center'><p>RCRI Video Detection | Columbia University E6792</p></div>",
            unsafe_allow_html=True)
