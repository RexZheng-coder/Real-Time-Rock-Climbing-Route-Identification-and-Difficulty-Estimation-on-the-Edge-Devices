"""
深度诊断 ONNX 输出格式

打印详细信息以理解 [1, 9, 3549] 真正意味着什么
"""

import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))


def diagnose_onnx(image_path):
    """诊断 ONNX 模型输出"""

    print("="*70)
    print("ONNX 模型深度诊断")
    print("="*70)

    # 读取图像（任意尺寸）
    image = cv2.imread(image_path)
    if image is None:
        print(f" 无法读取: {image_path}")
        return

    h_orig, w_orig = image.shape[:2]
    print(f"\n 原始图像尺寸: {w_orig}×{h_orig}")

    # 加载 ONNX 模型
    try:
        import onnxruntime as ort
        session = ort.InferenceSession("weights/yolov8s_final/best.onnx")
        input_name = session.get_inputs()[0].name
        output_names = [o.name for o in session.get_outputs()]
    except Exception as e:
        print(f" 无法加载 ONNX: {e}")
        return

    print(f"\n🔧 模型输入:")
    for inp in session.get_inputs():
        print(f"   名称: {inp.name}")
        print(f"   期望形状: {inp.shape}")

    print(f"\n 模型输出:")
    for i, out in enumerate(session.get_outputs()):
        print(f"   [{i}] 名称: {out.name}")
        print(f"   [{i}] 期望形状: {out.shape}")

    # 预处理：标准 YOLO 416x416
    input_size = 416
    print(f"\n  预处理:")
    print(f"   输入尺寸: {input_size}×{input_size}")

    image_resized = cv2.resize(image, (input_size, input_size))
    image_norm = image_resized.astype(np.float32) / 255.0
    image_chw = np.transpose(image_norm, (2, 0, 1))
    image_batch = np.expand_dims(image_chw, 0)

    print(f"   预处理后形状: {image_batch.shape}")
    print(f"   值域: [{image_batch.min():.4f}, {image_batch.max():.4f}]")

    # 运行推理
    print(f"\n 运行推理...")
    outputs = session.run(output_names, {input_name: image_batch})
    print(f"    推理成功")

    # 详细分析输出
    for out_idx, output in enumerate(outputs):
        print(f"\n{'='*70}")
        print(f"输出[{out_idx}] 详细分析")
        print(f"{'='*70}")

        print(f"\n【基本信息】")
        print(f"  形状: {output.shape}")
        print(f"  dtype: {output.dtype}")
        print(f"  值域: [{output.min():.6f}, {output.max():.6f}]")
        print(f"  总元素数: {output.size}")

        # 形状分析
        shape = output.shape
        print(f"\n【形状分析】")
        if len(shape) == 3:
            b, d1, d2 = shape
            print(f"  3D 张量: batch={b}, dim1={d1}, dim2={d2}")
            print(f"  d1×d2 = {d1*d2}")
            print(f"  3549 = 52×52({52*52}) + 26×26({26*26}) + 13×13({13*13})")

            if d2 == 3549:
                print(f"   d2 == 3549！")
                print(f"    d1={d1} 很可能是: 输出头数 或 每个格子的特征")

            if d1 == 9:
                print(f"   d1 == 9！")
                print(f"    可能含义:")
                print(f"      - 3 个尺度 × 3 个 anchor")
                print(f"      - 或 9 个输出通道")

        elif len(shape) == 2:
            r, c = shape
            print(f"  2D 矩阵: {r}×{c}")

            # 尝试分解
            print(f"\n  尝试分解 3549:")
            for scale_h, scale_w in [(52, 52), (26, 26), (13, 13)]:
                grid_size = scale_h * scale_w
                if 3549 % grid_size == 0:
                    print(f"     3549 / {grid_size} = {3549 // grid_size}")

        # 打印前几个值的详细信息
        print(f"\n【样本数据】")
        flat = output.flatten()
        print(f"  前 50 个值:")
        for i in range(min(50, len(flat))):
            print(f"    [{i:2d}] = {flat[i]:10.6f}", end="")
            if (i + 1) % 5 == 0:
                print()
            else:
                print(" | ", end="")
        print()

        # 统计分析
        print(f"\n【统计信息】")
        print(f"  均值: {output.mean():.6f}")
        print(f"  标准差: {output.std():.6f}")
        print(f"  中位数: {np.median(output):.6f}")

        # 值的分布
        zero_count = np.sum(output == 0)
        print(f"  零值数: {zero_count} ({100*zero_count/output.size:.1f}%)")

        # 尝试重组成不同形状看看
        if len(shape) == 3 and shape[1] == 9 and shape[2] == 3549:
            print(f"\n【尝试重组】")
            print(f"  原始: [1, 9, 3549]")

            # 方式 1: reshape 为 [9, 3549]
            reshaped1 = output[0]  # [9, 3549]
            print(f"  方式1: output[0] -> shape {reshaped1.shape}")

            # 方式 2: 转置
            transposed = np.transpose(output, (0, 2, 1))  # [1, 3549, 9]
            print(f"  方式2: transpose(0,2,1) -> shape {transposed.shape}")

            # 方式 3: reshape 为 1D 然后每 85 个一组
            flat = output.flatten()
            if len(flat) % 85 == 0:
                num_85 = len(flat) // 85
                print(f"  方式3: 展平后可分成 {num_85} 个 85-组")
            elif len(flat) % 9 == 0:
                num_9 = len(flat) // 9
                print(f"  方式4: 展平后可分成 {num_9} 个 9-组")

            # 打印前 9 个格子（或尝试重组后的前几个检测）
            print(f"\n  前 3 个 9-value 组:")
            reshaped_9 = reshaped1.reshape(-1, 9)
            for i in range(min(3, len(reshaped_9))):
                vals = reshaped_9[i]
                print(f"    [{i}] {vals}")

    print(f"\n{'='*70}")
    print("诊断完成！")
    print(f"{'='*70}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python3 diagnose_onnx.py <image_path>")
        print("\n示例:")
        print("  python3 diagnose_onnx.py data/images/test/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg")
        sys.exit(1)

    diagnose_onnx(sys.argv[1])
