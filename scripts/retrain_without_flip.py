#!/usr/bin/env python3
"""
RCRI 重新训练脚本 - YOLOv8s (不做水平翻转)
================================================

背景:
  原始数据增强包含 50% 水平翻转，导致模型不依赖把手的绝对位置。
  这破坏了我们的"垂直连接性"路线分组逻辑。

解决方案:
  重新训练 YOLOv8s，移除水平翻转，保留旋转增强。

关键参数:
  - imgsz = 416 (必须与推理一致)
  - batch = 32
  - epochs = 50
  - patience = 10
  - 数据增强: 仅旋转 (-15 到 +15°)，无水平翻转
"""

from ultralytics import YOLO
import yaml


def train_yolov8s_no_flip():
    """
    训练 YOLOv8s 模型，不使用水平翻转
    """

    print("\n" + "="*70)
    print(" RCRI YOLOv8s 重新训练 (无水平翻转)")
    print("="*70)

    # 加载预训练模型
    print("\n 加载预训练 YOLOv8s 模型...")
    model = YOLO('weights/pretrained/yolov8s.pt')

    # 训练参数
    train_params = {
        # 数据配置
        'data': 'config/data.yaml',

        # 模型参数
        'imgsz': 416,              #  关键：必须是 416
        'batch': 32,               # GCP T4 可以支持
        'epochs': 50,              # 50 轮训练
        'patience': 10,            # 早停

        # 硬件设置
        'device': 0,               # GPU 0
        'workers': 8,              # 数据加载线程

        # 保存和输出
        'save': True,
        'project': 'runs/detect',
        'name': 'train_yolov8s_no_flip',
        'verbose': True,

        # 关键：数据增强配置
        'hsv_h': 0.015,            # HSV 色调增强
        'hsv_s': 0.7,              # HSV 饱和度增强
        'hsv_v': 0.4,              # HSV 明度增强
        'degrees': 15,             # 旋转 ±15°
        'translate': 0.1,          # 平移 10%
        'scale': 0.5,              # 缩放 50-150%
        'flipud': 0.0,             #  禁用竖直翻转
        'fliplr': 0.0,             #  禁用水平翻转 (关键！)
        'mosaic': 1.0,             # Mosaic 增强
        'mixup': 0.0,              # Mixup 增强
        'copy_paste': 0.0,         # Copy-paste 增强

        # 优化器和学习率
        'optimizer': 'SGD',        # 或 'Adam'
        'lr0': 0.01,               # 初始学习率
        'lrf': 0.01,               # 最终学习率
        'momentum': 0.937,
        'weight_decay': 0.0005,

        # 损失权重
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,

        # 其他
        'warmup_epochs': 3.0,
        'close_mosaic': 10,
    }

    print("\n  关键参数:")
    print(f"   - imgsz: {train_params['imgsz']} (必须与推理一致)")
    print(f"   - batch: {train_params['batch']}")
    print(f"   - epochs: {train_params['epochs']}")
    print(f"   - 旋转: ±{train_params['degrees']}°")
    print(f"   - 水平翻转: {' 禁用' if train_params['fliplr'] == 0.0 else ' 启用'}")
    print(f"   - 竖直翻转: {' 禁用' if train_params['flipud'] == 0.0 else ' 启用'}")

    print("\n 开始训练...")
    print("   预计耗时: ~25-30 分钟 (T4 GPU)")

    # 开始训练
    results = model.train(**train_params)

    print("\n" + "="*70)
    print(" 训练完成！")
    print("="*70)
    print(f"\n 训练结果:")
    print(f"   - 最优模型: {results.save_dir}/weights/best.pt")
    print(f"   - 最后模型: {results.save_dir}/weights/last.pt")
    print(f"   - 日志目录: {results.save_dir}")

    # 显示最终指标
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"\n📈 最终指标:")
        print(f"   - mAP50: {metrics.get('metrics/mAP50(B)', 'N/A')}")
        print(f"   - mAP50-95: {metrics.get('metrics/mAP50-95(B)', 'N/A')}")

    return results


def export_onnx(model_path):
    """
    导出 ONNX 模型

    Args:
        model_path: best.pt 模型路径
    """
    print("\n 导出 ONNX 模型...")

    model = YOLO(model_path)
    onnx_path = model.export(
        format='onnx',
        imgsz=416,
        opset=12,
        simplify=True
    )

    print(f" ONNX 导出完成: {onnx_path}")
    return onnx_path


if __name__ == '__main__':
    import sys

    # 训练
    results = train_yolov8s_no_flip()

    # 导出 ONNX
    model_path = f"{results.save_dir}/weights/best.pt"
    export_onnx(model_path)

    print("\n💾 训练完成！下一步:")
    print("   1. 下载 best.pt 和 best.onnx")
    print("   2. 上传到 Jetson Nano")
    print("   3. 测试路线分组")
