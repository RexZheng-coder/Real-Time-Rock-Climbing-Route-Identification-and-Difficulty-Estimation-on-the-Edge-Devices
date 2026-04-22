#!/usr/bin/env python3
"""
阶段1：训练通用Hold检测器（1类：Hold）
使用 images_mixed_backup 全部数据，所有岩点统一为 Hold
训练 YOLOv8n/s/m 三个模型，各100 epochs
"""

from ultralytics import YOLO
import sys

def train_hold_detector(model_size='n'):
    """训练Hold检测器"""

    model_name = f'yolov8{model_size}'
    run_name = f'train_hold_{model_size}'

    print(f"\n{'='*70}")
    print(f"阶段1：训练 {model_name} Hold检测器")
    print(f"{'='*70}")

    model = YOLO(f'{model_name}.pt')

    results = model.train(
        data='config/data_holdonly.yaml',
        epochs=100,
        imgsz=416,
        batch=8,
        device='mps',
        workers=0,
        patience=20,
        save=True,
        save_period=10,
        project='runs/detect',
        name=run_name,
        exist_ok=False,
        pretrained=True,
        optimizer='auto',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        close_mosaic=10,
        mosaic=0.0,
        flipud=0.0,
        fliplr=0.5,
        scale=0.5,
        translate=0.1,
    )

    print(f"\n{'='*70}")
    print(f"{model_name} 训练完成！")
    print(f"{'='*70}")

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    return results

if __name__ == '__main__':
    size = sys.argv[1] if len(sys.argv) > 1 else 'n'
    train_hold_detector(size)
