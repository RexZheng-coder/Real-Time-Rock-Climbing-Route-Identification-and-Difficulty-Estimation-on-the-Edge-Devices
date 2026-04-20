#!/usr/bin/env python3
"""
分析 ONNX 模型输出以理解格式和数值范围
"""

import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))

def analyze(image_path):
    """分析模型输出"""

    print("="*70)
    print("ONNX 模型输出格式分析")
    print("="*70)

    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取: {image_path}")
        return

    h_orig, w_orig = image.shape[:2]
    print(f"\n原始图像: {w_orig}×{h_orig}")

    # 加载模型
    try:
        import onnxruntime as ort
        session = ort.InferenceSession("weights/yolov8s_final/best.onnx")
    except Exception as e:
        print(f"加载失败: {e}")
        return

    # 预处理
    input_size = 416
    image_resized = cv2.resize(image, (input_size, input_size))
    image_norm = image_resized.astype(np.float32) / 255.0
    image_chw = np.transpose(image_norm, (2, 0, 1))
    image_batch = np.expand_dims(image_chw, 0)

    # 推理
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    outputs = session.run(output_names, {input_name: image_batch})
    output = outputs[0]

    if output.ndim == 3:
        output = output[0]

    print(f"\n输出形状: {output.shape}")
    print(f"总值域: [{output.min():.4f}, {output.max():.4f}]")

    # 分析每个通道
    print(f"\n{'通道':>4} {'最小值':>10} {'最大值':>10} {'平均值':>10} {'中位数':>10} {'描述':>20}")
    print("-" * 75)

    for ch in range(output.shape[0]):
        ch_data = output[ch]
        print(f"{ch:4d} {ch_data.min():10.4f} {ch_data.max():10.4f} {ch_data.mean():10.4f} {np.median(ch_data):10.4f}", end="")

        # 推测通道含义
        min_val = ch_data.min()
        max_val = ch_data.max()

        if 0 <= min_val <= 1 and 0 <= max_val <= 1:
            print(" [可能是概率]")
        elif ch in range(0, 4):
            print(" [可能是坐标 x,y,w,h]")
        elif ch == 4:
            print(" [可能是 objectness]")
        elif ch in range(5, 10):
            print(" [可能是类别分数]")
        else:
            print(" [未知]")

    # 分析前几个检测
    print(f"\n分析前 5 个最可能的检测（按 channel 4 的值）:")
    print("-" * 70)

    if output.shape[0] >= 5:
        obj_scores = output[4]
        top_indices = np.argsort(obj_scores)[-5:][::-1]

        for rank, cell_idx in enumerate(top_indices, 1):
            pred = output[:, cell_idx]
            print(f"\n检测 #{rank} (格子 {cell_idx}):")
            for ch in range(output.shape[0]):
                val = float(pred[ch])
                print(f"  通道[{ch}]: {val:10.4f}", end="")

                # 应用 sigmoid 看看
                if val < 0:
                    sig_val = 1.0 / (1.0 + np.exp(-np.clip(val, -20, 20)))
                    print(f" -> sigmoid: {sig_val:.4f}")
                else:
                    print()

    # 分析是否有 NaN 或 inf
    print(f"\n数值统计:")
    print(f"  NaN 数: {np.isnan(output).sum()}")
    print(f"  Inf 数: {np.isinf(output).sum()}")
    print(f"  零值数: {(output == 0).sum()}")

    # 尝试理解格式
    print(f"\n格式推测:")
    if output.shape == (9, 3549):
        print("  ✓ 形状 [9, 3549] 表示 9 个特征通道，3549 个格子")
        print("    3549 = 52×52(2704) + 26×26(676) + 13×13(169)")
        print("\n  可能的通道排列：")
        print("    [0-3]: x, y, w, h (坐标，范围 0-500)")
        print("    [4]:   objectness (范围 0-500 或已sigmoid)")
        print("    [5-8]: 类别分数（应该是 5 个，但这里只有 9 个通道...）")

if __name__ == "__main__":
    image_path = "data/images/test/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg"
    analyze(image_path)
