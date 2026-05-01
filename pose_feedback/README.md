# Pose-Assisted Climbing Feedback

This module adds an isolated snapshot-based posture feedback layer for the
Jetson WebUI. It does not modify the original Streamlit app, video app, or
notebook pipelines.

## MVP backend

The first backend is YOLOv8 pose exported to ONNX. The WebUI expects a model at:

```text
weights/pose/yolov8n_pose_416.onnx
```

Export it on a Mac or another machine with a modern Python environment:

```bash
python3 -m pip install ultralytics onnx
yolo export model=yolov8n-pose.pt format=onnx imgsz=416 opset=12 simplify=False
mkdir -p weights/pose
mv yolov8n-pose.onnx weights/pose/yolov8n_pose_416.onnx
```

The Jetson Docker image does not need `ultralytics` for inference. It only needs
the exported ONNX file plus the existing `onnxruntime` dependency.

## What it computes

- Skeleton overlay from 17 COCO keypoints.
- Arm extension from shoulder-elbow-wrist angle.
- Hip/body centering from hip position relative to visible hands/feet.
- Stance width and compactness from ankle/body spread.
- A 0-100 posture efficiency score.
- 1-3 short feedback messages.
- Optional wrist/ankle to hold matching using the existing hold detector boxes.

## WebUI flow

Open the existing Jetson WebUI and choose the `Pose Snapshot` tab.

```bash
python3 jetson_webui/app.py
```

Inside Docker with a USB camera:

```bash
sudo docker run --rm -it --name rcri-webui --runtime nvidia -p 5001:5001 --device /dev/video0 -v $(pwd):/workspace/rcri -w /workspace/rcri rcri:jetson python3 jetson_webui/app.py
```

For a snapshot, use either:

- `Analyze Upload`: analyze a selected image.
- `Capture Frame`: open the configured camera, grab one frame, release the camera, then run pose.

This intentionally does not run pose on every video frame.

