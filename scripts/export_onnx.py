#!/usr/bin/env python3
"""
RCRI 项目 - ONNX 导出脚本
================================================
功能: 将训练好的 PyTorch 模型导出为 ONNX 格式
运行: python scripts/export_onnx.py --weights runs/detect/train/weights/best.pt

ONNX 作用:
  - 跨平台兼容的模型格式
  - 可以在 Jetson 上进一步转换为 TensorRT
  - 相比 PyTorch 模型更轻量

关键参数:
  - imgsz = 416  (必须与训练时一致!)
  - opset = 12   (ONNX 操作集版本，兼容性好)
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def export_to_onnx(weights_path, output_dir='weights', imgsz=416, opset=12):
    """
    将 YOLOv8 模型导出为 ONNX 格式

    参数说明:
    - imgsz=416: 导出模型的输入图像大小
                  必须与训练时的 imgsz 一致！
    - opset=12: ONNX 操作集版本
                12 提供较好的兼容性和性能

    Args:
        weights_path (str): 训练好的权重文件路径 (.pt)
        output_dir (str): 输出目录
        imgsz (int): 导出模型的输入大小 (必须是 416!)
        opset (int): ONNX opset 版本

    Returns:
        str: 导出的 ONNX 模型路径
    """

    print("\n" + "="*60)
    print("🔄 开始导出 ONNX 模型")
    print("="*60)

    # 验证权重文件存在
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"❌ 权重文件不存在: {weights_path}")

    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📦 加载模型: {weights_path}")
    model = YOLO(str(weights_path))

    # 导出参数
    export_params = {
        'format': 'onnx',      # 导出格式
        'imgsz': imgsz,        # 输入图像大小（关键！必须 416）
        'opset': opset,        # ONNX opset 版本（推荐 12）
        'simplify': True,      # 简化 ONNX 图
        'half': False,         # 不转为 float16（保持精度）
    }

    print("\n⚙️  导出参数:")
    for key, value in export_params.items():
        print(f"   - {key}: {value}")

    # 执行导出
    print("\n⏳ 导出中（通常需要 1-2 分钟）...")
    exported_model = model.export(**export_params)

    # 导出完成
    onnx_path = Path(exported_model)
    output_onnx = output_dir / onnx_path.name
    onnx_path.rename(output_onnx)

    print("\n✅ ONNX 导出完成！")
    print(f"📁 模型路径: {output_onnx}")
    print(f"📊 模型大小: {output_onnx.stat().st_size / 1e6:.1f} MB")

    return str(output_onnx)


def main():
    parser = argparse.ArgumentParser(description='RCRI ONNX 导出脚本')
    parser.add_argument(
        '--weights',
        type=str,
        default='runs/detect/train/weights/best.pt',
        help='权重文件路径 (默认: runs/detect/train/weights/best.pt)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='weights',
        help='输出目录 (默认: weights)'
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=416,
        help='输入图像大小 (默认: 416，不要改!)'
    )
    parser.add_argument(
        '--opset',
        type=int,
        default=12,
        help='ONNX opset 版本 (默认: 12)'
    )

    args = parser.parse_args()

    # 验证 imgsz
    if args.imgsz != 416:
        print("⚠️  警告: imgsz 不是 416，可能导致推理出错！")
        print("   建议改为: --imgsz 416")

    # 执行导出
    onnx_path = export_to_onnx(
        weights_path=args.weights,
        output_dir=args.output,
        imgsz=args.imgsz,
        opset=args.opset
    )

    print(f"\n💾 可以现在下载到本地: {onnx_path}")
    print("   然后上传到 Jetson 进行 TensorRT 转换")


if __name__ == '__main__':
    main()
