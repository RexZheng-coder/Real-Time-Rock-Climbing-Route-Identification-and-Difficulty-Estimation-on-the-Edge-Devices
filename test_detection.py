#!/usr/bin/env python3
"""
完整检测流程测试脚本
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "scripts"))

import cv2
from hold_detector import HoldDetector

def test_detection(image_path, conf_threshold=0.05):
    """测试单个图像的检测"""
    print(f"\n{'='*60}")
    print(f"测试: {Path(image_path).name}")
    print(f"{'='*60}")

    # 检查文件
    if not Path(image_path).exists():
        print(f" 文件不存在: {image_path}")
        return False

    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f" 无法读取图像")
        return False

    h, w = image.shape[:2]
    print(f" 图像尺寸: {w}×{h}")

    # 加载检测器 (使用 PyTorch 模型)
    print(f" 加载检测器 (conf_threshold={conf_threshold})")
    detector = HoldDetector("weights/yolov8s_final/best.pt", conf_threshold=conf_threshold)

    # 运行检测
    try:
        detections = detector.detect(image_path, conf=conf_threshold)
        print(f"\n 检测成功: {len(detections)} 个把手")

        if len(detections) == 0:
            print("  警告: 未检测到任何把手")
        else:
            print("\n检测结果:")
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = det.bbox
                size = f"{x2-x1}×{y2-y1}"
                print(f"  [{i+1:2d}] {det.class_name:8s} conf={det.confidence:.4f} size={size:8s} @ ({x1}, {y1})")

            # 保存可视化
            image_vis = image.copy()
            colors = {
                'Crimp': (255, 0, 0),
                'Jug': (0, 255, 0),
                'Pinch': (0, 0, 255),
                'Pocket': (255, 255, 0),
                'Sloper': (255, 0, 255)
            }

            for det in detections:
                x1, y1, x2, y2 = det.bbox
                color = colors.get(det.class_name, (0, 255, 0))
                cv2.rectangle(image_vis, (x1, y1), (x2, y2), color, 2)
                label = f"{det.class_name} {det.confidence:.3f}"
                cv2.putText(image_vis, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            output_path = f"/tmp/test_{Path(image_path).stem}.jpg"
            cv2.imwrite(output_path, image_vis)
            print(f"\n 保存可视化: {output_path}")

        return True

    except Exception as e:
        print(f"\n 检测失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    test_images = [
        "data/images/test/20231009_133237_jpg.rf.8bae0bd7a957a5b571e3a7130f0f1ce7.jpg",
        "data/images/test/20231009_133300_jpg.rf.693e46d5198ae3b8dfce3045e395bde7.jpg",
        "data/images/test/20240219_175936_jpg.rf.cf08c6f92a52bf79d069b845886dd663.jpg",
    ]

    print("RCRI 把手检测 - 完整测试")
    print("="*60)

    success_count = 0
    for img_path in test_images:
        if test_detection(img_path, conf_threshold=0.05):
            success_count += 1

    print(f"\n\n{'='*60}")
    print(f"总结: {success_count}/{len(test_images)} 个图像检测成功")
    print(f"{'='*60}")
