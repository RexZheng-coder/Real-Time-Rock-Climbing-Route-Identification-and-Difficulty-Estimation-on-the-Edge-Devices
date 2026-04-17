"""
RCRI Climbing Hold Detection Interface

Usage: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import sys
import io

sys.path.insert(0, str(Path(__file__).parent / "scripts"))

if 'detector_loaded' not in st.session_state:
    st.session_state.detector_loaded = False
    st.session_state.current_detector = None

from hold_detector import HoldDetector


st.set_page_config(
    page_title="RCRI Hold Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("RCRI Climbing Hold Detection System")
st.markdown("---")

st.sidebar.header("Configuration")

model_choice = st.sidebar.selectbox(
    "Model",
    options=[
        "Fast (YOLOv8n)",
        "Balanced (YOLOv8s)",
        "Accurate (YOLOv8m)",
    ],
    help="Fast: Jetson real-time | Balanced: General purpose | Accurate: Offline analysis"
)

model_paths = {
    "Fast (YOLOv8n)": "weights/models/yolov8n_fast/best.onnx",
    "Balanced (YOLOv8s)": "weights/models/yolov8s_balanced/best.onnx",
    "Accurate (YOLOv8m)": "weights/models/yolov8m_accurate/best.onnx",
}

model_path = model_paths[model_choice]

if not Path(model_path).exists():
    st.sidebar.warning(f"Model not found: {model_path}\nUsing default: weights/best.onnx")
    model_path = "weights/best.onnx"

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.01,
    max_value=0.2,
    value=0.05,
    step=0.01,
    help="Only show detections above this confidence"
)

show_info = st.sidebar.checkbox("Show Details", value=True)

def get_detector(model_path_arg, conf_threshold_val):
    """Load or retrieve detector instance"""
    cache_key = (model_path_arg, conf_threshold_val)

    if (st.session_state.current_detector is None or
        not hasattr(st.session_state, 'detector_key') or
        st.session_state.detector_key != cache_key):

        try:
            print(f"Loading detector: {model_path_arg}")
            detector = HoldDetector(model_path_arg, conf_threshold=conf_threshold_val)
            st.session_state.current_detector = detector
            st.session_state.detector_key = cache_key
            st.sidebar.success("ONNX model loaded")
            return detector
        except Exception as e:
            st.sidebar.error(f"Load failed: {str(e)[:100]}")
            import traceback
            traceback.print_exc()
            return None

    return st.session_state.current_detector


col1, col2 = st.columns(2)

with col1:
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader(
        "Select an image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supported formats: JPG, PNG, BMP"
    )

with col2:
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

        with col1:
            st.info(f"Image size: {w}x{h} px")

        detector = get_detector(model_path, conf_threshold)
        if detector is None:
            st.stop()

        st.markdown("---")
        st.subheader("Running Detection...")
        progress_bar = st.progress(0)

        temp_path = "/tmp/rcri_temp_image.jpg"
        cv2.imwrite(temp_path, image)

        try:
            progress_bar.progress(25)
            progress_bar.progress(50)
            detections = detector.detect(temp_path, conf=conf_threshold)
            progress_bar.progress(100)

            st.success(f"Detection complete! Found {len(detections)} holds")
        except Exception as e:
            st.error(f"Detection failed: {e}")
            import traceback
            traceback.print_exc()
            detections = []

        if len(detections) > 0:
            image_vis = image.copy()

            for det in detections:
                x1, y1, x2, y2 = det.bbox

                colors = {
                    'Crimp': (255, 0, 0),
                    'Jug': (0, 255, 0),
                    'Pinch': (0, 0, 255),
                    'Pocket': (255, 255, 0),
                    'Sloper': (255, 0, 255)
                }
                color = colors.get(det.class_name, (0, 255, 0))

                cv2.rectangle(image_vis, (x1, y1), (x2, y2), color, 2)

                label = f"{det.class_name} {det.confidence:.2%}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

                cv2.rectangle(
                    image_vis,
                    (x1, y1 - label_size[1] - 8),
                    (x1 + label_size[0] + 4, y1),
                    color,
                    -1
                )

                cv2.putText(
                    image_vis,
                    label,
                    (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            image_vis_rgb = cv2.cvtColor(image_vis, cv2.COLOR_BGR2RGB)

            st.markdown("---")
            st.subheader("Detection Results")

            col_img, col_info = st.columns([2, 1])

            with col_img:
                st.image(image_vis_rgb, caption="Detection Result")

                buf = io.BytesIO()
                image_pil = cv2.cvtColor(image_vis, cv2.COLOR_BGR2RGB)
                from PIL import Image
                Image.fromarray(image_pil).save(buf, format="PNG")
                buf.seek(0)

                st.download_button(
                    label="Download Result",
                    data=buf.getvalue(),
                    file_name="detection_result.png",
                    mime="image/png",
                    use_container_width=True
                )

            with col_info:
                st.markdown("### Detection List")

                from collections import defaultdict
                by_class = defaultdict(list)
                for i, det in enumerate(detections, 1):
                    by_class[det.class_name].append((i, det))

                for class_name in sorted(by_class.keys()):
                    with st.expander(f"{class_name} ({len(by_class[class_name])})"):
                        for idx, det in by_class[class_name]:
                            x1, y1, x2, y2 = det.bbox
                            st.markdown(f"""
                            **[{idx}]** {det.class_name}
                            - Confidence: `{det.confidence:.2%}`
                            - Position: `({x1}, {y1}) -> ({x2}, {y2})`
                            - Size: `{x2-x1}x{y2-y1} px`
                            """)

            if show_info:
                st.markdown("---")
                st.subheader("Statistics")

                stats_col1, stats_col2, stats_col3 = st.columns(3)

                with stats_col1:
                    st.metric("Total Holds", len(detections))

                with stats_col2:
                    avg_conf = np.mean([det.confidence for det in detections])
                    st.metric("Avg Confidence", f"{avg_conf:.2%}")

                with stats_col3:
                    class_count = len(set(det.class_name for det in detections))
                    st.metric("Hold Types", class_count)

                st.markdown("### Detection Details")
                data = [
                    {
                        "ID": i,
                        "Type": det.class_name,
                        "Confidence": f"{det.confidence:.2%}",
                        "X1": det.bbox[0],
                        "Y1": det.bbox[1],
                        "X2": det.bbox[2],
                        "Y2": det.bbox[3],
                    }
                    for i, det in enumerate(detections, 1)
                ]
                st.dataframe(data, use_container_width=True, hide_index=True)

        else:
            st.warning("No holds detected")

else:
    st.info("Upload an image to start detection")

    st.markdown("---")
    st.subheader("Supported Formats")
    st.markdown("""
    - JPG / JPEG
    - PNG
    - BMP
    """)

    st.subheader("Hold Types")
    st.markdown("""
    The system recognizes 5 hold types:
    - **Crimp** - Small edge grip
    - **Jug** - Large handle
    - **Pinch** - Pinching motion
    - **Pocket** - Hole grip
    - **Sloper** - Sloping surface
    """)

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>RCRI Climbing Hold Detection | Columbia University E6792</p>
</div>
""", unsafe_allow_html=True)
