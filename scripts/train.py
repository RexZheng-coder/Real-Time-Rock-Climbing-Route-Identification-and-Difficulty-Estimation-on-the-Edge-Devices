#!/usr/bin/env python3
"""
RCRI 项目 - YOLOv8n 模型训练脚本
================================================
功能: 在 GCP 上训练 YOLOv8 nano 模型用于攀岩把手检测
运行: python scripts/train.py --config config/data.yaml

关键参数（必须与 GCP 和 Jetson 一致）:
  - imgsz = 416  (所有阶段保持一致!)
  - batch = 32   (GCP 可用，Jetson 用小 batch)
  - epochs = 50
  - patience = 10
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import yaml


def load_data_config(config_path):
    """
    加载 data.yaml 配置文件

    Args:
        config_path (str): data.yaml 的路径

    Returns:
        dict: 数据配置字典，包含 path, train, val, test, nc, names
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print(f"✅ 数据配置已加载: {config_path}")
    print(f"   - 类别数: {config['nc']}")
    print(f"   - 类别名: {config['names']}")
    return config


def train_yolov8n(data_config_path, output_dir='runs/detect', model_name='yolov8n'):
    """
    训练 YOLOv8n 模型

    参数说明:
    - imgsz=416: 图像大小（必须与导出和推理时一致！）
    - batch=32: 批大小（GCP 可以用较大的，Jetson 需要用较小的）
    - epochs=50: 训练轮数
    - patience=10: 早停耐心值（10 个 epoch 无改进则停止）
    - device=0: GPU 设备（0 为第一块 GPU）
    - save=True: 保存最优模型
    - project: 输出目录（包含日志、权重等）
    - name: 实验名称

    Args:
        data_config_path (str): data.yaml 配置文件路径
        output_dir (str): 输出目录
        model_name (str): 模型大小（yolov8n, yolov8s 等）
    """

    print("\n" + "="*60)
    print("🚀 开始 YOLOv8n 训练")
    print("="*60)

    # 验证配置文件存在
    config_path = Path(data_config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"❌ 数据配置文件不存在: {data_config_path}")

    # 加载配置
    config = load_data_config(data_config_path)

    # 加载预训练模型
    print(f"\n📦 加载预训练 {model_name} 模型...")
    model = YOLO(f'{model_name}.pt')

    # 训练参数
    train_params = {
        'data': str(config_path),  # 数据配置文件
        'epochs': 50,              # 训练轮数
        'imgsz': 416,              # 图像大小（关键！必须是 416）
        'batch': 32,               # 批大小（GCP 可以用 32）
        'patience': 10,            # 早停耐心值
        'device': 0,               # GPU 设备
        'save': True,              # 保存检查点
        'project': output_dir,     # 输出目录
        'name': 'train',           # 实验名称
        'verbose': True,           # 详细输出
    }

    print("\n⚙️  训练参数:")
    for key, value in train_params.items():
        print(f"   - {key}: {value}")

    # 开始训练
    print("\n⏳ 开始训练（这可能需要几小时）...")
    results = model.train(**train_params)

    # 训练完成
    print("\n✅ 训练完成！")
    print(f"📊 最优模型: {results.save_dir}/weights/best.pt")
    print(f"📈 最后一个检查点: {results.save_dir}/weights/last.pt")

    return results


def main():
    parser = argparse.ArgumentParser(description='RCRI YOLOv8n 训练脚本')
    parser.add_argument(
        '--config',
        type=str,
        default='config/data.yaml',
        help='数据配置文件路径 (默认: config/data.yaml)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='runs/detect',
        help='输出目录 (默认: runs/detect)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolov8n',
        help='模型大小 (默认: yolov8n)'
    )

    args = parser.parse_args()

    # 运行训练
    results = train_yolov8n(
        data_config_path=args.config,
        output_dir=args.output,
        model_name=args.model
    )


if __name__ == '__main__':
    main()
