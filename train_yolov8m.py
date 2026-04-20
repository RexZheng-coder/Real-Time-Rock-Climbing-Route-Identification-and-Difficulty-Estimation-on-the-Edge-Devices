#!/usr/bin/env python3
"""Train only YOLOv8m model"""

from pathlib import Path
from ultralytics import YOLO
import torch

model_name = 'yolov8m'
epochs = 100
batch_size = 8
output_dir = 'runs/detect'

print("\n" + "=" * 70)
print(f" Starting training: {model_name.upper()}")
print("=" * 70)

print(f"\n Loading {model_name} pretrained model...")
model = YOLO(f'weights/pretrained/{model_name}.pt')

# Device selection
if torch.backends.mps.is_available():
    device = 'mps'
elif torch.cuda.is_available():
    device = 0
else:
    device = 'cpu'

train_params = {
    'data': 'config/data.yaml',
    'epochs': epochs,
    'imgsz': 416,
    'batch': batch_size,
    'patience': 10,
    'device': device,
    'save': True,
    'project': output_dir,
    'name': f'train_{model_name}',
    'verbose': True,
    'augment': True,
    'mosaic': 1.0,
}

print(f"\n Training parameters:")
for k, v in train_params.items():
    print(f"   {k}: {v}")

device_name = "MPS (Mac GPU)" if device == 'mps' else ("CUDA (NVIDIA GPU)" if device == 0 else "CPU")
print(f"   Using device: {device_name}")

print(f"\n Training in progress...")
print("-" * 70)

results = model.train(**train_params)

print("-" * 70)
print(f"\n {model_name.upper()} training complete!")

best_pt = Path(results.save_dir) / "weights" / "best.pt"
print(f"    Best model: {best_pt}")

print(f"\n Exporting as ONNX...")
model = YOLO(str(best_pt))
onnx_path = model.export(format='onnx', imgsz=416)
print(f"    ONNX export complete: {onnx_path}")

print("\n" + "=" * 70)
