#!/usr/bin/env python3
"""
正确导出 ONNX 模型 - 包含完整的检测头

关键: 使用 YOLOv8 的 export() 方法，它会自动处理后处理逻辑
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

def export_to_onnx_proper(weights_path, output_dir='weights'):
    """
    导出完整的 YOLOv8 ONNX 模型（包含检测头）

    Args:
        weights_path: PyTorch 权重文件 (.pt)
        output_dir: 输出目录
    """

    print("="*70)
    print("导出完整 ONNX 模型（包含检测头）")
    print("="*70)

    # 加载模型
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")

    print(f"\n加载模型: {weights_path}")
    model = YOLO(str(weights_path))

    # 导出参数
    export_params = {
        'format': 'onnx',      # ONNX 格式
        'imgsz': 416,          # 输入尺寸（关键！）
        'opset': 12,           # ONNX opset 版本
        'simplify': True,      # 简化图
        'half': False,         # 保持 float32 精度
        'dynamic': False,      # 不使用动态批次
        'batch': 1,            # 固定批次大小为 1
    }

    print(f"\n导出参数:")
    for k, v in export_params.items():
        print(f"  {k}: {v}")

    # 执行导出
    print(f"\n导出 ONNX 模型...")
    try:
        exported_path = model.export(**export_params)
        print(f"✓ 导出成功: {exported_path}")

        # 验证导出的模型
        print(f"\n验证导出的模型...")
        import onnxruntime as ort
        import numpy as np
        import cv2

        session = ort.InferenceSession(exported_path)

        # 打印输入/输出信息
        print(f"  输入:")
        for inp in session.get_inputs():
            print(f"    - {inp.name}: {inp.shape}")

        print(f"  输出:")
        for i, out in enumerate(session.get_outputs()):
            print(f"    - [{i}] {out.name}: {out.shape}")

        # 测试推理
        print(f"\n  测试推理...")
        test_image = cv2.imread("data/images/test/20231009_133237_jpg.rf.8bae0bd7a957a5b571e3a7130f0f1ce7.jpg")
        test_image_resized = cv2.resize(test_image, (416, 416))
        test_input = test_image_resized.astype(np.float32) / 255.0
        test_input = np.transpose(test_input, (2, 0, 1))
        test_input = np.expand_dims(test_input, 0)

        input_name = session.get_inputs()[0].name
        output_names = [o.name for o in session.get_outputs()]

        outputs = session.run(output_names, {input_name: test_input})

        for i, output in enumerate(outputs):
            print(f"    输出[{i}] 形状: {output.shape}, 值域: [{output.min():.2f}, {output.max():.2f}]")

        print(f"\n✓ 验证成功")

    except Exception as e:
        print(f"✗ 导出失败: {e}")
        import traceback
        traceback.print_exc()
        return None

    return exported_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出 ONNX 模型")
    parser.add_argument(
        "--weights",
        default="weights/yolov8s_final/best.pt",
        help="权重文件路径"
    )
    parser.add_argument(
        "--output",
        default="weights",
        help="输出目录"
    )

    args = parser.parse_args()

    export_to_onnx_proper(args.weights, args.output)
