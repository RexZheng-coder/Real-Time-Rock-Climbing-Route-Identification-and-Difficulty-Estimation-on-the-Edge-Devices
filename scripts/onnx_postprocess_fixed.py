"""
修复的 ONNX 后处理 - 处理 [9, 3549] 格式

输出格式: [9, 3549]
- Feature 0-3: x, y, w, h (raw coordinates, NOT normalized)
- Feature 4: objectness confidence
- Feature 5-9: class scores (5 classes)
"""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from color_recognizer import Detection


def onnx_postprocess_fixed(outputs, img_h, img_w, conf_threshold=0.3):
    """
    处理 [1, 9, 3549] 格式的 ONNX 输出

    输出已被重新组织为 [9 feature maps, 3549 grid cells]
    """

    if isinstance(outputs, (list, tuple)):
        output = outputs[0]
    else:
        output = outputs

    # 移除 batch 维度
    if output.ndim == 3:
        output = output[0]  # [9, 3549]

    print(f"[ONNX] 处理形状: {output.shape}")
    print(f"[ONNX] Feature 4 (confidence) 范围: [{output[4].min():.4f}, {output[4].max():.4f}]")

    detections = []
    class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']

    # 提取各个特征
    xs = output[0]        # [3549]
    ys = output[1]        # [3549]
    ws = output[2]        # [3549]
    hs = output[3]        # [3549]
    obj_confs_raw = output[4] # [3549]
    class_scores_raw = output[5:10]  # [5, 3549]

    # 应用sigmoid激活（修复ONNX导出问题）
    # 原始模型应该有sigmoid，但ONNX导出时可能丢失了
    obj_confs = 1.0 / (1.0 + np.exp(-np.clip(obj_confs_raw, -20, 20)))
    class_scores = 1.0 / (1.0 + np.exp(-np.clip(class_scores_raw, -20, 20)))

    print(f"[ONNX] x 范围: [{xs.min():.4f}, {xs.max():.4f}]")
    print(f"[ONNX] y 范围: [{ys.min():.4f}, {ys.max():.4f}]")
    print(f"[ONNX] w 范围: [{ws.min():.4f}, {ws.max():.4f}]")
    print(f"[ONNX] h 范围: [{hs.min():.4f}, {hs.max():.4f}]")

    # 坐标缩放因子（从 416×416 到原始尺寸）
    scale_x = img_w / 416.0
    scale_y = img_h / 416.0

    # 遍历所有 3549 个格子
    for cell_idx in range(3549):
        obj_conf_raw = float(obj_confs_raw[cell_idx])
        obj_conf = float(obj_confs[cell_idx])

        # 先用原始值过滤（避免处理所有3549个格子）
        # 降低到0.02以捕捉更多可能的检测
        if obj_conf_raw < 0.02:
            continue

        # 再用sigmoid后的值过滤
        if obj_conf < conf_threshold:
            continue

        # 获取类别分数
        cell_class_scores = class_scores[:, cell_idx]
        class_id = int(np.argmax(cell_class_scores))
        class_conf = float(cell_class_scores[class_id])

        # 跳过低类别置信度
        # 降低类别阈值：取conf_threshold或0.2之间较小的
        class_threshold = min(conf_threshold, 0.2)
        if class_conf < class_threshold:
            continue

        # 获取坐标（在 416×416 空间中）
        x = float(xs[cell_idx])
        y = float(ys[cell_idx])
        w = float(ws[cell_idx])
        h = float(hs[cell_idx])

        # 缩放到原始图像尺寸
        x *= scale_x
        y *= scale_y
        w *= scale_x
        h *= scale_y

        # 这些坐标格式需要验证
        # 假设: x,y 是中心点，w,h 是宽高（像素坐标）
        x1 = int(max(0, x - w/2))
        y1 = int(max(0, y - h/2))
        x2 = int(min(img_w, x + w/2))
        y2 = int(min(img_h, y + h/2))

        if x1 < x2 and y1 < y2:
            # 置信度融合：加权平均（而不是取最大值）
            # 权重: 70% objectness + 30% class confidence
            # 因为objectness更可信，class_conf作为辅助
            final_conf = 0.7 * obj_conf + 0.3 * class_conf

            det = Detection(
                class_id=class_id,
                class_name=class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}",
                confidence=float(final_conf),
                bbox=[x1, y1, x2, y2]
            )
            detections.append(det)

    print(f"[ONNX] 检测到 {len(detections)} 个把手（NMS前）")

    # 应用 NMS
    if len(detections) > 0:
        # 按置信度排序
        detections.sort(key=lambda d: d.confidence, reverse=True)

        # 简单的 IOU 过滤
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
                    if iou > 0.3:  # 从0.5改成0.3，更激进的NMS
                        is_duplicate = True
                        break

            if not is_duplicate:
                filtered.append(det)

        detections = filtered

    print(f"[ONNX] 最终 {len(detections)} 个把手（NMS后）")
    return detections
