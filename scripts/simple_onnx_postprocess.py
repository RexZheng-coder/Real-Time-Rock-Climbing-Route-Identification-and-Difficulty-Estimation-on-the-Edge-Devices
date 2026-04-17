"""
简化的 ONNX 后处理 - 处理 [1, 9, 3549] 格式

直接粗暴但有效的方法
"""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from color_recognizer import Detection


def simple_postprocess_onnx(outputs, img_h, img_w, conf_threshold=0.3):
    """
    简单粗暴的 ONNX 后处理

    处理 [1, 9, 3549] 格式的输出
    假设: 数据被组织为 9 个输出头，每个头有 3549 个预测
    """

    if isinstance(outputs, (list, tuple)):
        output = outputs[0]
    else:
        output = outputs

    # 去掉 batch 维度
    if output.ndim == 3:
        output = output[0]  # [9, 3549]

    print(f"[ONNX] 处理形状: {output.shape}")

    detections = []
    class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']

    # 遍历所有 9 个头
    for head_idx in range(output.shape[0]):
        head_data = output[head_idx]  # [3549]

        # 尝试将其解释为预测序列
        # 假设每个预测 = [x, y, w, h, obj, cls0, cls1, cls2, cls3, ...]

        # 方案：每 85 个值一个预测（标准 YOLO）
        if len(head_data) % 85 == 0:
            for pred_idx in range(0, len(head_data), 85):
                if pred_idx + 5 > len(head_data):
                    break

                x = float(head_data[pred_idx + 0])
                y = float(head_data[pred_idx + 1])
                w = float(head_data[pred_idx + 2])
                h = float(head_data[pred_idx + 3])
                obj_conf = float(head_data[pred_idx + 4])

                # 检查是否在 [0,1] 范围
                if 0 <= x <= 1 and 0 <= y <= 1:
                    x *= 416
                    y *= 416
                    w *= 416
                    h *= 416

                if obj_conf < conf_threshold:
                    continue

                # 类别
                if pred_idx + 10 <= len(head_data):
                    class_probs = head_data[pred_idx + 5:pred_idx + 10]
                    class_id = int(np.argmax(class_probs))
                    class_conf = float(class_probs[class_id])
                else:
                    class_id = 0
                    class_conf = 1.0

                if class_conf < conf_threshold:
                    continue

                # 缩放到原始图像
                scale_h = img_h / 416
                scale_w = img_w / 416

                x *= scale_w
                y *= scale_h
                w *= scale_w
                h *= scale_h

                x1 = int(max(0, x - w/2))
                y1 = int(max(0, y - h/2))
                x2 = int(min(img_w, x + w/2))
                y2 = int(min(img_h, y + h/2))

                if x1 < x2 and y1 < y2:
                    det = Detection(
                        class_id=class_id,
                        class_name=class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}",
                        confidence=float(obj_conf * class_conf),
                        bbox=[x1, y1, x2, y2]
                    )
                    detections.append(det)

    print(f"[ONNX] 检测到 {len(detections)} 个把手（NMS前）")

    # 简单的重复过滤 (而不是完整 NMS)
    if len(detections) > 0:
        # 按信心度排序
        detections.sort(key=lambda d: d.confidence, reverse=True)

        # 移除接近的重复框
        filtered = []
        for det in detections:
            is_duplicate = False
            for existing in filtered:
                # 计算 IOU
                x1_i, y1_i, x2_i, y2_i = det.bbox
                x1_e, y1_e, x2_e, y2_e = existing.bbox

                inter_x1 = max(x1_i, x1_e)
                inter_y1 = max(y1_i, y1_e)
                inter_x2 = min(x2_i, x2_e)
                inter_y2 = min(y2_i, y2_e)

                if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    area_i = (x2_i - x1_i) * (y2_i - y1_i)
                    area_e = (x2_e - x1_e) * (y2_e - y1_e)
                    union_area = area_i + area_e - inter_area

                    iou = inter_area / union_area if union_area > 0 else 0
                    if iou > 0.5:
                        is_duplicate = True
                        break

            if not is_duplicate:
                filtered.append(det)

        detections = filtered

    print(f"[ONNX] 最终 {len(detections)} 个把手（NMS后）")
    return detections
