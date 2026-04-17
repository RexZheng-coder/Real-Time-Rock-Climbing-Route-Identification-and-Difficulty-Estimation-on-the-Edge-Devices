#!/usr/bin/env python3
"""
使用合并后的数据集重新训练 YOLOv8 模型（6个类别）
"""

from ultralytics import YOLO
from pathlib import Path

def train_with_mixed():
    """训练包含Unknown类别的模型"""

    print("="*70)
    print("训练 YOLOv8 模型（6个类别：Crimp, Jug, Pinch, Pocket, Sloper, Unknown）")
    print("="*70)

    # 创建数据配置
    data_yaml = """
path: /Users/jyj/Desktop/RCRI_PROJECT/data
train: images/train
val: images/val
test: images/test

nc: 6
names: ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper', 'Unknown']
"""

    # 保存配置
    config_file = Path("/Users/jyj/Desktop/RCRI_PROJECT/config/data_mixed.yaml")
    config_file.parent.mkdir(parents=True, exist_ok=True)
    with open(config_file, 'w') as f:
        f.write(data_yaml)

    print(f"\n✅ 数据配置已保存: {config_file}")

    # 加载预训练模型
    print("\n加载 YOLOv8n 预训练模型...")
    model = YOLO('yolov8n.pt')

    # 训练参数
    training_params = {
        'data': str(config_file),
        'epochs': 100,
        'imgsz': 416,
        'batch': 16,
        'device': 0,  # CPU or GPU
        'workers': 0,
        'patience': 20,  # Early stopping
        'save': True,
        'save_period': 10,
        'project': 'runs/detect',
        'name': 'train_yolov8n_mixed',
        'exist_ok': False,
        'pretrained': True,
        'optimizer': 'auto',
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'fl_gamma': 0.0,
        'label_smoothing': 0.0,
        'nbs': 64,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'perspective': 0.0,
        'close_mosaic': 10,
    }

    print(f"\n训练参数:")
    print(f"  epochs: {training_params['epochs']}")
    print(f"  batch: {training_params['batch']}")
    print(f"  imgsz: {training_params['imgsz']}")
    print(f"  device: {'GPU' if training_params['device'] else 'CPU'}")

    # 开始训练
    print(f"\n{'='*70}")
    print("开始训练...")
    print(f"{'='*70}\n")

    results = model.train(**training_params)

    print(f"\n{'='*70}")
    print("训练完成！")
    print(f"{'='*70}")

    # 评估模型
    print("\n评估模型...")
    metrics = model.val()

    print(f"\n评估结果:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")

    # 导出模型
    print(f"\n导出模型为不同格式...")
    model.export(format='pt', imgsz=416)
    model.export(format='onnx', imgsz=416, simplify=True)

    print(f"\n✅ 训练完成！模型已保存到 runs/detect/train_yolov8n_mixed/")

if __name__ == "__main__":
    train_with_mixed()
