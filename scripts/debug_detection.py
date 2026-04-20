"""
调试检测逻辑 - 看看 ONNX 输出和后处理发生了什么
"""

import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))

from hold_detector import HoldDetector
from onnx_yolo_postprocess import _parse_yolo_output, _postprocess_yolo


def debug_detection(image_path):
    """调试一张图片的检测过程"""

    print("="*60)
    print("ONNX 检测调试")
    print("="*60)

    # 读取图像
    print(f"\n1. 读取图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(" 无法读取图像")
        return

    h, w = image.shape[:2]
    print(f"   图像尺寸: {w}×{h}")

    # 初始化检测器
    print(f"\n2. 初始化检测器...")
    detector = HoldDetector("weights/yolov8s_final/best.onnx")

    # 预处理
    print(f"\n3. 预处理...")
    input_size = 416
    image_resized = cv2.resize(image, (input_size, input_size))
    image_normalized = image_resized.astype(np.float32) / 255.0
    image_chw = np.transpose(image_normalized, (2, 0, 1))
    image_batch = np.expand_dims(image_chw, 0)
    print(f"   输入数据形状: {image_batch.shape}")

    # 推理
    print(f"\n4. 运行推理...")
    try:
        outputs = detector.session.run(
            detector.output_names,
            {detector.input_name: image_batch}
        )
        print(f"    推理成功")
        print(f"   输出个数: {len(outputs)}")
    except Exception as e:
        print(f"    推理失败: {e}")
        return

    # 分析输出
    for i, output in enumerate(outputs):
        print(f"\n5.{i} 分析输出[{i}]")
        print(f"   形状: {output.shape}")
        print(f"   dtype: {output.dtype}")
        print(f"   值域: [{output.min():.4f}, {output.max():.4f}]")

        # 打印前几个值
        flat = output.flatten()
        print(f"   前 20 个值: {flat[:20]}")

        # 尝试解析
        print(f"\n   尝试解析...")
        output_raw = output

        # 如果是 3D，取第一个 batch
        if output_raw.ndim == 3:
            print(f"   - 3D 输出，形状 {output_raw.shape}")
            output_raw = output_raw[0]
            print(f"   - 取 batch[0] 后形状: {output_raw.shape}")

        # 打印形状分析
        if output_raw.ndim == 2:
            rows, cols = output_raw.shape
            print(f"   - 2D 数组: {rows}×{cols}")
            print(f"   - 3549 = 52×52({52*52}) + 26×26({26*26}) + 13×13({13*13})")

            # 尝试各种可能的解析
            if cols % 85 == 0:
                print(f"    cols % 85 == 0，可能是标准 YOLO 格式")
                num_preds = cols // 85
                print(f"     每行有 {num_preds} 个预测（85 值/预测）")

            if cols % 9 == 0:
                print(f"    cols % 9 == 0，可能是 9-value 格式")
                num_cells = cols // 9
                print(f"     每行有 {num_cells} 个格子（9 值/格子）")

            if rows % 9 == 0 and cols % 100 == 0:
                print(f"    rows % 9 == 0，cols % 100 ≈ 0")
                print(f"     可能需要重组...")

        # 实际调用后处理看看
        print(f"\n   调用后处理...")
        try:
            boxes, confidences, class_ids = _postprocess_yolo(
                output,
                img_w=w,
                img_h=h,
                input_size=416,
                conf_th=0.3,
                nms_threshold=0.45
            )

            print(f"    后处理成功")
            print(f"   - 检测到 {len(boxes)} 个框")

            if len(boxes) > 0:
                print(f"   - 第一个框: {boxes[0]}")
                print(f"   - 第一个信心度: {confidences[0]:.4f}")
                print(f"   - 第一个类别: {class_ids[0]}")

        except Exception as e:
            print(f"    后处理失败: {e}")
            import traceback
            traceback.print_exc()

    # 最后用 HoldDetector 检测一遍
    print(f"\n6. 用 HoldDetector 检测...")

    # 临时保存图片
    temp_path = "/tmp/debug_image.jpg"
    cv2.imwrite(temp_path, image)

    try:
        detections = detector.detect(temp_path, conf=0.3)
        print(f"    检测完成: {len(detections)} 个把手")

        for i, det in enumerate(detections[:5]):  # 只显示前 5 个
            print(f"     [{i+1}] {det.class_name} @ {det.bbox}, conf={det.confidence:.2f}")

    except Exception as e:
        print(f"    检测失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python3 debug_detection.py <image_path>")
        print("示例: python3 debug_detection.py data/images/test/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    debug_detection(image_path)
