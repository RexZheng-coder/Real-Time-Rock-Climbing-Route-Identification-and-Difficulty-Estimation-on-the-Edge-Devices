"""
简单的把手检测脚本

用法:
  python3 detect_holds.py <image_path>

输出所有检测到的 hold 的 bounding box
"""

import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from hold_detector import HoldDetector


def main():
    if len(sys.argv) < 2:
        print("用法: python3 detect_holds.py <image_path>")
        print("示例: python3 detect_holds.py data/images/test/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg")
        print("\n可用的测试图片:")
        print("  data/images/test/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg")
        print("  data/images/test/20231009_133003_jpg.rf.9ab12e40aabbdd5f0d4971ecd4769978.jpg")
        print("  data/images/test/20231009_133120_jpg.rf.255f7f397f36df359c772dd179408820.jpg")
        print("  ... 等等")
        sys.exit(1)

    image_path = sys.argv[1]

    # 读取图像
    print(f"读取图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误: 无法读取图像 {image_path}")
        sys.exit(1)

    h, w = image.shape[:2]
    print(f"图像尺寸: {w}x{h}")

    # 初始化检测器
    print("\n初始化检测器...")
    try:
        detector = HoldDetector("weights/yolov8s_final/best.onnx", conf_threshold=0.3)
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)

    # 检测
    print("\n运行检测...")
    try:
        detections = detector.detect(image_path)
    except Exception as e:
        print(f"检测失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 输出结果
    print(f"\n{'='*60}")
    print(f"检测结果: {len(detections)} 个把手")
    print(f"{'='*60}")

    if len(detections) == 0:
        print("未检测到任何把手")
        return

    # 打印每个检测
    for i, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det.bbox
        print(f"\n[{i}] {det.class_name}")
        print(f"    BBox: ({x1}, {y1}) -> ({x2}, {y2})")
        print(f"    信心度: {det.confidence:.2%}")
        print(f"    宽度: {x2-x1}px, 高度: {y2-y1}px")

    # 保存标注图像
    print(f"\n{'='*60}")
    print("生成标注图像...")
    image_vis = image.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox

        # 绘制矩形框
        color = (0, 255, 0)  # 绿色
        cv2.rectangle(image_vis, (x1, y1), (x2, y2), color, 2)

        # 绘制标签
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(image_vis, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 保存结果
    output_path = Path(image_path).stem + "_detected.jpg"
    cv2.imwrite(output_path, image_vis)
    print(f"标注图像已保存: {output_path}")

    # 打印 JSON 格式的结果（便于后续处理）
    print(f"\n{'='*60}")
    print("JSON 格式结果:")
    print(f"{'='*60}")

    import json
    result = {
        "image_path": str(image_path),
        "image_size": {"width": w, "height": h},
        "num_detections": len(detections),
        "detections": [
            {
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": float(det.confidence),
                "bbox": {
                    "x1": det.bbox[0],
                    "y1": det.bbox[1],
                    "x2": det.bbox[2],
                    "y2": det.bbox[3],
                    "width": det.bbox[2] - det.bbox[0],
                    "height": det.bbox[3] - det.bbox[1]
                }
            }
            for det in detections
        ]
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
