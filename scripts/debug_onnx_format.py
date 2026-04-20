"""
调试 ONNX 模型输出格式

运行这个脚本以理解你的 ONNX 模型实际输出什么
"""

import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))

try:
    import onnxruntime as ort
except ImportError:
    print("onnxruntime not installed")
    sys.exit(1)


def debug_onnx_output(model_path='weights/yolov8s_final/best.onnx',
                      image_path='test_images/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg'):
    """
    调试 ONNX 模型输出
    """
    print("="*60)
    print("ONNX 模型输出调试")
    print("="*60)

    # 加载模型
    print(f"\n加载模型: {model_path}")
    session = ort.InferenceSession(model_path)

    # 打印模型信息
    print(f"\n输入信息:")
    for inp in session.get_inputs():
        print(f"  名称: {inp.name}")
        print(f"  形状: {inp.shape}")
        print(f"  类型: {inp.type}")

    print(f"\n输出信息:")
    for i, outp in enumerate(session.get_outputs()):
        print(f"  [{i}] 名称: {outp.name}")
        print(f"  [{i}] 形状: {outp.shape}")
        print(f"  [{i}] 类型: {outp.type}")

    # 读取图像
    print(f"\n读取图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"  错误: 无法读取图像")
        return

    h_orig, w_orig = image.shape[:2]
    print(f"  原始尺寸: {w_orig}x{h_orig}")

    # 预处理
    input_size = 416
    print(f"\n预处理 (resize to {input_size}x{input_size})...")

    image_resized = cv2.resize(image, (input_size, input_size))
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    image_norm = image_rgb.astype(np.float32) / 255.0
    image_chw = np.transpose(image_norm, (2, 0, 1))
    input_data = np.expand_dims(image_chw, 0)

    print(f"  输入数据形状: {input_data.shape}")
    print(f"  输入数据 dtype: {input_data.dtype}")
    print(f"  输入数据范围: [{input_data.min():.3f}, {input_data.max():.3f}]")

    # 推理
    print(f"\n运行推理...")
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]

    outputs = session.run(output_names, {input_name: input_data})

    # 分析输出
    print(f"\n推理结果:")
    for i, output in enumerate(outputs):
        print(f"\n  [{i}] 输出 '{output_names[i]}':")
        print(f"      形状: {output.shape}")
        print(f"      dtype: {output.dtype}")
        print(f"      值域: [{output.min():.3f}, {output.max():.3f}]")

        # 打印前几个值
        print(f"      前 5 个元素（压平后）:")
        flat = output.flatten()
        for j in range(min(5, len(flat))):
            print(f"        [{j}] = {flat[j]:.6f}")

        # 如果形状合理，尝试解析
        if len(output.shape) == 3 and output.shape[1] < 1000:
            print(f"      看起来像 [batch, num_detections, features]")
            print(f"      batch={output.shape[0]}, num_detections={output.shape[1]}, features={output.shape[2]}")

            # 打印第一个检测的值
            if output.shape[0] > 0 and output.shape[1] > 0:
                print(f"      第一个检测的所有值:")
                first_det = output[0, 0, :]
                for j, val in enumerate(first_det):
                    print(f"        [{j}] = {val:.6f}")

    # 尝试理解 (9, 3549) 的含义
    print(f"\n"+"="*60)
    print("尝试理解输出形状的含义")
    print("="*60)

    for i, output in enumerate(outputs):
        if output.shape == (9, 3549):
            print(f"\n发现 (9, 3549) 形状的输出 [{i}]:")
            print(f"  9 = ? (可能是 9 个输出头或特征图)")
            print(f"  3549 = 格子数 × 每个格子的预测数")
            print(f"  可能的分解:")

            # 尝试各种可能性
            possibilities = [
                (9, 416, "9 头输出，每头 416 个值"),
                (9, 3, 1183, "9 头，3 种尺度，每尺度 1183"),
                (9, 52*52, "9 头，52x52 格子 = 2704"),
                (9, 26*26, "9 头，26x26 格子 = 6084"),
                (9, 13*13, "9 头，13x13 格子 = 1521"),
            ]

            for p in possibilities:
                try:
                    if len(p) == 3 and p[0] * p[1] == 3549:
                        print(f"     {p[2]}")
                    elif len(p) == 4 and p[0] * p[1] * p[2] == 3549:
                        print(f"     {p[3]}")
                except:
                    pass

            print(f"\n  最可能的情况: 原始特征图，未经 NMS 处理")
            print(f"  需要实现 YOLOv8 的完整解码和 NMS")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='调试 ONNX 模型输出')
    parser.add_argument('--model', type=str, default='weights/yolov8s_final/best.onnx',
                        help='ONNX 模型路径')
    parser.add_argument('--image', type=str,
                        default='test_images/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg',
                        help='测试图像路径')

    args = parser.parse_args()

    debug_onnx_output(args.model, args.image)
