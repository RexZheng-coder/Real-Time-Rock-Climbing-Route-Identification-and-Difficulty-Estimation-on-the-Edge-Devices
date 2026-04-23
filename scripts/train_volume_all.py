#!/usr/bin/env python3
from ultralytics import YOLO

for size in ['n', 's', 'm']:
    print("=" * 70)
    print(f"Training YOLOv8{size} Volume Detector")
    print("=" * 70)

    import os
    last_pt = f'runs/detect/runs/detect/train_volume_{size}/weights/last.pt'
    if os.path.exists(last_pt):
        print(f"Resuming from {last_pt}")
        model = YOLO(last_pt)
        model.train(resume=True)
    else:
        model = YOLO(f'yolov8{size}.pt')
        model.train(
            data='config/data_volume.yaml',
            epochs=100, imgsz=416, batch=8, device='mps', workers=0,
            patience=20, save=True, save_period=10,
            project='runs/detect', name=f'train_volume_{size}', exist_ok=False,
            pretrained=True, mosaic=0.0, fliplr=0.5, scale=0.5, translate=0.1, close_mosaic=10,
        )
    print(f"YOLOv8{size} Volume DONE")

print("=" * 70)
print("ALL VOLUME TRAINING COMPLETE")
print("=" * 70)
