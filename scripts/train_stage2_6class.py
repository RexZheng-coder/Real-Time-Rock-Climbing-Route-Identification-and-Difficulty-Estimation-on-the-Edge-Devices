#!/usr/bin/env python3
"""
Stage 2: Train 6-class classifier (Crimp, Jug, Pinch, Pocket, Sloper, Volume)
Uses original 5-class data + Volume data from mixed dataset
Trains YOLOv8n/s/m models for 100 epochs each
"""

from ultralytics import YOLO
import sys

def train_6class(model_size='n'):
    """Train 6-class classifier"""

    model_name = f'yolov8{model_size}'
    run_name = f'train_6class_{model_size}'

    print(f"\n{'='*70}")
    print(f"Stage 2: Training {model_name} 6-class classifier")
    print(f"{'='*70}")

    model = YOLO(f'{model_name}.pt')

    results = model.train(
        data='config/data_6class.yaml',
        epochs=100,
        imgsz=416,
        batch=16,
        device='mps',
        workers=0,
        patience=20,
        save=True,
        save_period=10,
        project='runs/detect',
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer='auto',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        close_mosaic=10,
        mosaic=1.0,
        flipud=0.0,
        fliplr=0.5,
        scale=0.5,
        translate=0.1,
    )

    print(f"\n{'='*70}")
    print(f"{model_name} training complete!")
    print(f"{'='*70}")

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    return results

if __name__ == '__main__':
    size = sys.argv[1] if len(sys.argv) > 1 else 'n'
    train_6class(size)
