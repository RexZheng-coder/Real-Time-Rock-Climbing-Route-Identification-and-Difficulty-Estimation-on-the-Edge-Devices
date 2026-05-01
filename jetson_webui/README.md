# Jetson Browser UI

This directory contains an isolated Flask front end for the Jetson-safe inference path.

It does not modify the original:

- `app.py`
- `app_video.py`
- `notebooks/`

## What it uses

- `scripts/jetson_inference_lite.py`
- `scripts/color_recognizer.py`
- `scripts/route_aggregator.py`
- `scripts/route_visualizer.py`
- `scripts/difficulty_estimator.py`

## Install

On Jetson or inside the existing Jetson Docker image:

```bash
python3 -m pip install -r jetson_webui/requirements.txt
```

## Run

From the repo root:

```bash
python3 jetson_webui/app.py
```

Then open:

```text
http://<jetson-ip>:5001
```

## Realtime camera

The browser UI includes a `Realtime Camera` tab.

- Mac built-in or USB camera: choose `Auto / Mac / USB`, camera ID `0`
- Jetson Nano USB camera: choose `USB / V4L2 Index`, camera ID `0`
- Jetson Nano CSI ribbon camera: choose `Jetson CSI Camera`, sensor ID `0`

If you run inside Docker and want a USB camera, expose the camera device:

```bash
sudo docker run --rm -it --name rcri-jetson --runtime nvidia -p 5001:5001 --device /dev/video0 -v $(pwd):/workspace/rcri -w /workspace/rcri rcri:jetson python3 jetson_webui/app.py
```

For a Jetson CSI ribbon camera, Argus/GStreamer usually needs a more permissive container:

```bash
sudo docker run --rm -it --name rcri-jetson --runtime nvidia --network host --privileged -v /tmp/argus_socket:/tmp/argus_socket -v $(pwd):/workspace/rcri -w /workspace/rcri rcri:jetson python3 jetson_webui/app.py
```

## Notes

- Uploads are stored under `jetson_webui/runtime/uploads/`
- Analysis outputs are stored under `jetson_webui/runtime/results/`
- The model catalog scans `weights/*.pt` and deployable `weights/jetson/*.{onnx,engine}` only
- Root-level `.pt` models are supported for local testing when `ultralytics` is installed
- On Jetson Nano / JetPack 4, prefer `weights/jetson/*.onnx` or TensorRT `.engine` files because modern `ultralytics` does not target Python 3.6
- The UI prefers full route models or merged Hold+Volume + 5-class stacks for route and difficulty analysis
- `hold_n_320.*` still works, but route difficulty will be less informative because hold type labels are unavailable

## Pose Snapshot

The browser UI also includes a `Pose Snapshot` tab for pose-assisted climbing
feedback. It is snapshot-based by design: upload one image or capture one camera
frame, then run pose estimation and optional wrist/ankle-to-hold matching.

The MVP backend expects a YOLOv8 pose ONNX export at:

```text
weights/pose/yolov8n_pose_416.onnx
```

Export it outside the Jetson Python 3.6 image:

```bash
python3 -m pip install ultralytics onnx
yolo export model=yolov8n-pose.pt format=onnx imgsz=416 opset=12 simplify=False
mkdir -p weights/pose
mv yolov8n-pose.onnx weights/pose/yolov8n_pose_416.onnx
```

No Docker rebuild is needed after adding only this model file because the
project directory is mounted into the container at runtime.
