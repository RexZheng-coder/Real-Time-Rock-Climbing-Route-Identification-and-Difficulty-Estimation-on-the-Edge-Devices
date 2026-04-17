"""
修复的 ONNX 后处理 - 处理 [1, 9, 3549] 格式

输出格式: [1, 9, 3549]
- Batch: 1
- 9 个输出通道:
  * [0-3]: x, y, w, h (未normalize的坐标, 范围约 0-500)
  * [4]: objectness (已sigmoid, 范围 [0, 1])
  * [5-8]: 类别分数 (已sigmoid, 范围 [0, 1], 只有4个!)
- 3549 个格子 (52×52 + 26×26 + 13×13)

关键修复:
1. 坐标已经是像素单位，w,h也是像素单位
2. 置信度已经是 sigmoid 处理过的概率，不要再应用
3. 只有4个类别通道，所以最后一个类别没有输出
4. 模型训练不良导致所有分数都很低，需要降低阈值
"""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from color_recognizer import Detection


def onnx_postprocess_fixed(outputs, img_h, img_w, conf_threshold=0.3):
    """
    处理 [1, 9, 3549] 格式的 ONNX 输出
    """

    if isinstance(outputs, (list, tuple)):
        output = outputs[0]
    else:
        output = outputs

    # 移除 batch 维度: [1, 9, 3549] -> [9, 3549]
    if output.ndim == 3:
        output = output[0]

    print(f"[ONNX] 输出形状: {output.shape}")
    print(f"[ONNX] 全局值域: [{output.min():.4f}, {output.max():.4f}]")

    detections = []
    class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']

    # 提取各通道 (output[i] = 所有 3549 个格子的第 i 个特征)
    xs = output[0]           # [3549]
    ys = output[1]           # [3549]
    ws = output[2]           # [3549]
    hs = output[3]           # [3549]
    obj_confs = output[4]    # [3549] 已是概率 [0, 1]!
    # 类别分数: 只有 4 个通道 (5-8)
    class_scores_raw = output[5:9]  # [4, 3549] 已是概率

    print(f"[ONNX] x 范围: [{xs.min():.2f}, {xs.max():.2f}]")
    print(f"[ONNX] y 范围: [{ys.min():.2f}, {ys.max():.2f}]")
    print(f"[ONNX] w 范围: [{ws.min():.2f}, {ws.max():.2f}]")
    print(f"[ONNX] h 范围: [{hs.min():.2f}, {hs.max():.2f}]")
    print(f"[ONNX] obj_conf 范围: [{obj_confs.min():.6f}, {obj_confs.max():.6f}]")
    print(f"[ONNX] 中位数 obj_conf: {np.median(obj_confs):.6f}")
    print(f"[ONNX] 平均数 obj_conf: {obj_confs.mean():.6f}")
    print(f"[ONNX] class_scores 范围: [{class_scores_raw.min():.6f}, {class_scores_raw.max():.6f}]")

    # 坐标缩放因子 (从 416×416 到原始尺寸)
    scale_x = img_w / 416.0
    scale_y = img_h / 416.0

    # 对模型性能差的情况进行补偿
    # 由于置信度都很低，我们需要降低阈值
    adjusted_conf_threshold = min(conf_threshold, 0.1)  # 降低阈值到 10%
    print(f"[ONNX] 使用调整后的阈值: {adjusted_conf_threshold:.4f} (原始: {conf_threshold:.4f})")

    # 遍历所有 3549 个格子
    for cell_idx in range(3549):
        obj_conf = float(obj_confs[cell_idx])

        # 第一层过滤: objectness 太低
        if obj_conf < adjusted_conf_threshold * 0.5:
            continue

        # 获取类别分数 (只有 4 个类别)
        cell_class_scores = class_scores_raw[:, cell_idx]  # [4]
        class_id = int(np.argmax(cell_class_scores))
        class_conf = float(cell_class_scores[class_id])

        # 第二层过滤: 类别分数太低
        if class_conf < adjusted_conf_threshold * 0.5:
            continue

        # 计算最终置信度 (乘积: 联合概率)
        final_conf = obj_conf * class_conf

        # 第三层过滤: 最终置信度
        if final_conf < adjusted_conf_threshold:
            continue

        # ========== 坐标处理 ==========
        # YOLO 格式: x,y 是中心点(像素坐标)，w,h 是宽高(像素坐标)
        x = float(xs[cell_idx])
        y = float(ys[cell_idx])
        w = float(ws[cell_idx])
        h = float(hs[cell_idx])

        # 缩放到原始图像尺寸
        x *= scale_x
        y *= scale_y
        w *= scale_x
        h *= scale_y

        # 转换为左上-右下坐标
        x1 = int(max(0, x - w / 2))
        y1 = int(max(0, y - h / 2))
        x2 = int(min(img_w, x + w / 2))
        y2 = int(min(img_h, y + h / 2))

        # 验证有效性
        if x1 >= x2 or y1 >= y2:
            continue

        det = Detection(
            class_id=class_id,
            class_name=class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}",
            confidence=float(final_conf),
            bbox=[x1, y1, x2, y2]
        )
        detections.append(det)

    print(f"[ONNX] 检测到 {len(detections)} 个把手 (NMS 前)")

    # ========== NMS 处理 ==========
    if len(detections) > 0:
        # 按置信度排序
        detections.sort(key=lambda d: d.confidence, reverse=True)

        # 简单 NMS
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

                    if iou > 0.4:  # IOU 阈值
                        is_duplicate = True
                        break

            if not is_duplicate:
                filtered.append(det)

        detections = filtered

    print(f"[ONNX] 最终 {len(detections)} 个把手 (NMS 后)")
    return detections
