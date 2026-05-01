# Pose Model Files

Place exported pose models here.

Recommended MVP file:

```text
yolov8n_pose_416.onnx
```

Export command from a modern local environment:

```bash
python3 -m pip install ultralytics onnx
yolo export model=yolov8n-pose.pt format=onnx imgsz=416 opset=12 simplify=False
mv yolov8n-pose.onnx weights/pose/yolov8n_pose_416.onnx
```

Do not export on the Jetson Nano Docker image unless you intentionally add a
new Python environment; JetPack 4 uses Python 3.6 and modern Ultralytics is not
targeted there.

