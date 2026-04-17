"""
YOLOv8 ONNX 后处理模块

参考 assign5 的模块化风格:
  - _preprocess_yolo(): 图像预处理
  - _nms_boxes(): NMS 算法
  - _postprocess_yolo(): 输出后处理
"""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from color_recognizer import Detection


def _nms_boxes(detections, nms_threshold):
    """
    Non-Maximum Suppression (NMS)

    从 assign5 yoloTRT.py 直接复制

    params:
        detections: Nx7 numpy array [[x, y, w, h, box_confidence, class_id, class_prob], ...]
        nms_threshold: IOU 阈值

    returns:
        keep: 保留的索引数组
    """
    if len(detections) == 0:
        return np.array([])

    x_coord = detections[:, 0]
    y_coord = detections[:, 1]
    width = detections[:, 2]
    height = detections[:, 3]
    box_confidences = detections[:, 4] * detections[:, 6]

    areas = width * height
    ordered = box_confidences.argsort()[::-1]

    keep = list()
    while ordered.size > 0:
        i = ordered[0]
        keep.append(i)
        if len(ordered) == 1:
            break

        xx1 = np.maximum(x_coord[i], x_coord[ordered[1:]])
        yy1 = np.maximum(y_coord[i], y_coord[ordered[1:]])
        xx2 = np.minimum(x_coord[i] + width[i], x_coord[ordered[1:]] + width[ordered[1:]])
        yy2 = np.minimum(y_coord[i] + height[i], y_coord[ordered[1:]] + height[ordered[1:]])

        width1 = np.maximum(0.0, xx2 - xx1 + 1)
        height1 = np.maximum(0.0, yy2 - yy1 + 1)
        intersection = width1 * height1
        union = (areas[i] + areas[ordered[1:]] - intersection)
        iou = intersection / union
        indexes = np.where(iou <= nms_threshold)[0]
        ordered = ordered[indexes + 1]

    return np.array(keep)


def _parse_yolo_output(output_raw, input_size=416):
    """
    解析 YOLO 原始输出为标准格式

    处理 [9, 3549]、[3549, 85]、[1, 9, 3549] 等各种格式
    转换为 [N, 7] 标准检测格式

    params:
        output_raw: ONNX 模型输出
        input_size: 模型输入尺寸

    returns:
        detections_raw: [N, 7] 数组，每行 [x, y, w, h, obj_conf, class_id, class_conf]
    """

    detections_raw = []

    # 处理 3D 输出 [batch, channels, ...]
    if output_raw.ndim == 3:
        # 尝试找到最合理的维度组织
        b, d1, d2 = output_raw.shape

        # 情况 1: [batch, 9, 3549] - 取所有数据并展平
        if d1 == 9 and d2 == 3549:
            print(f"[PARSE] 检测到 [batch, 9, 3549] 格式")
            # 对每个 batch 处理（通常只有 1 个）
            for batch_idx in range(b):
                batch_data = output_raw[batch_idx]  # [9, 3549]
                # 尝试不同的重组方式
                # 方式 1: 每 9 个值一组
                flat = batch_data.flatten()
                for pred_idx in range(0, len(flat), 9):
                    if pred_idx + 9 <= len(flat):
                        pred = flat[pred_idx:pred_idx + 9]
                        _parse_9value_detection(pred, detections_raw, input_size)

        # 情况 2: [batch, 3549, 85] - 标准格式
        elif d2 >= 85:
            print(f"[PARSE] 检测到 [batch, num_dets, {d2}] 格式")
            for batch_idx in range(b):
                for pred_idx in range(d1):
                    offset = pred_idx * d2
                    _parse_single_detection(output_raw[batch_idx], detections_raw,
                                           offset, input_size)

    # 处理 2D 输出
    elif output_raw.ndim == 2:
        rows, cols = output_raw.shape

        # 尝试理解格式
        # 情况 1: 每个格子 85 个值 (标准 YOLO)
        if cols >= 85 and cols % 85 == 0:
            print(f"[PARSE] 检测到 [rows, 85*k] 格式")
            num_predictions = cols // 85
            for pred_idx in range(num_predictions):
                offset = pred_idx * 85
                for row_idx in range(rows):
                    _parse_single_detection(output_raw[row_idx], detections_raw,
                                           offset, input_size)

        # 情况 2: 每个格子 9 个值
        elif cols >= 9 and cols % 9 == 0:
            print(f"[PARSE] 检测到 [rows, 9*k] 格式")
            # 重组为 [num_cells, 9]
            predictions = output_raw.reshape(-1, 9)
            for pred in predictions:
                _parse_9value_detection(pred, detections_raw, input_size)

        # 情况 3: [3549, 85] - 转置的标准格式
        elif rows == 3549 or cols == 3549:
            print(f"[PARSE] 检测到 3549 相关的格式")
            # 尝试作为 [N, 85]
            if cols >= 85:
                for row_idx in range(rows):
                    offset = 0
                    _parse_single_detection(output_raw, detections_raw,
                                           row_idx * cols, input_size)

    # 处理 1D 输出
    elif output_raw.ndim == 1:
        print(f"[PARSE] 检测到 1D 格式")
        size = len(output_raw)
        if size % 85 == 0:
            num_predictions = size // 85
            for pred_idx in range(num_predictions):
                offset = pred_idx * 85
                _parse_single_detection(output_raw, detections_raw,
                                       offset, input_size)
        elif size % 9 == 0:
            predictions = output_raw.reshape(-1, 9)
            for pred in predictions:
                _parse_9value_detection(pred, detections_raw, input_size)

    return np.array(detections_raw) if detections_raw else np.zeros((0, 7))


def _parse_single_detection(data, detections_list, offset, input_size):
    """
    从数据中提取单个检测 (85 值格式)

    params:
        data: 源数据
        detections_list: 累积检测列表
        offset: 检测在数据中的偏移量
        input_size: 模型输入尺寸
    """
    x = float(data[offset + 0])
    y = float(data[offset + 1])
    w = float(data[offset + 2])
    h = float(data[offset + 3])
    obj_conf = float(data[offset + 4])

    # 如果坐标在 [0, 1] 范围，转换到 [0, input_size]
    if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1:
        x *= input_size
        y *= input_size
        w *= input_size
        h *= input_size

    # 取前 5 个类
    class_probs = data[offset + 5:offset + 10]
    if len(class_probs) == 0:
        return

    class_id = int(np.argmax(class_probs))
    class_conf = float(class_probs[class_id])

    detections_list.append([x, y, w, h, obj_conf, float(class_id), class_conf])


def _parse_9value_detection(pred, detections_list, input_size):
    """
    从 9 值检测中提取信息

    假设格式: [x, y, w, h, obj, cls0, cls1, cls2, cls3]
    """
    if len(pred) < 5:
        return

    x = float(pred[0])
    y = float(pred[1])
    w = float(pred[2])
    h = float(pred[3])
    obj_conf = float(pred[4])

    # 类别概率
    if len(pred) > 5:
        class_probs = pred[5:]
        class_id = int(np.argmax(class_probs))
        class_conf = float(class_probs[class_id])
    else:
        class_id = 0
        class_conf = 1.0

    detections_list.append([x, y, w, h, obj_conf, float(class_id), class_conf])


def _postprocess_yolo(output_raw, img_w, img_h, input_size=416,
                      conf_th=0.3, nms_threshold=0.45):
    """
    YOLO 输出后处理 (参考 assign5 风格)

    params:
        output_raw: ONNX 模型原始输出 (任意格式)
        img_w, img_h: 原始图像尺寸
        input_size: 模型输入尺寸 (416)
        conf_th: 置信度阈值
        nms_threshold: NMS 阈值

    returns:
        boxes: [N, 4] 数组，每行 [x1, y1, x2, y2]
        confidences: [N] 置信度数组
        class_ids: [N] 类别 ID 数组
    """

    # 第一步: 解析原始输出为标准格式
    detections = _parse_yolo_output(output_raw, input_size)

    # 第二步: 过滤低置信度
    if len(detections) == 0:
        return (np.zeros((0, 4), dtype=np.int32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int32))

    # 信心分数 = objectness * class_confidence
    scores = detections[:, 4] * detections[:, 6]
    valid_mask = scores >= conf_th
    detections = detections[valid_mask]

    if len(detections) == 0:
        return (np.zeros((0, 4), dtype=np.int32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int32))

    # 第三步: 坐标缩放 (从 [0, input_size] 到 [0, img_size])
    scale_x = img_w / input_size
    scale_y = img_h / input_size
    detections[:, 0] *= scale_x  # x
    detections[:, 1] *= scale_y  # y
    detections[:, 2] *= scale_x  # w
    detections[:, 3] *= scale_y  # h

    # 第四步: 应用 NMS (按类别分别进行)
    nms_detections = np.zeros((0, 7), dtype=detections.dtype)
    for class_id in set(detections[:, 5].astype(int)):
        idxs = np.where(detections[:, 5] == class_id)[0]
        cls_detections = detections[idxs]
        keep = _nms_boxes(cls_detections, nms_threshold)
        nms_detections = np.concatenate([nms_detections, cls_detections[keep]], axis=0)

    # 第五步: 转换为 [x1, y1, x2, y2] 格式
    xx = nms_detections[:, 0]  # x_center
    yy = nms_detections[:, 1]  # y_center
    ww = nms_detections[:, 2]  # width
    hh = nms_detections[:, 3]  # height

    x1 = (xx - ww/2).astype(np.int32)
    y1 = (yy - hh/2).astype(np.int32)
    x2 = (xx + ww/2).astype(np.int32)
    y2 = (yy + hh/2).astype(np.int32)

    # 确保在图像范围内
    x1 = np.maximum(0, np.minimum(x1, img_w))
    y1 = np.maximum(0, np.minimum(y1, img_h))
    x2 = np.maximum(0, np.minimum(x2, img_w))
    y2 = np.maximum(0, np.minimum(y2, img_h))

    boxes = np.column_stack([x1, y1, x2, y2])
    confidences = (nms_detections[:, 4] * nms_detections[:, 6]).astype(np.float32)
    class_ids = nms_detections[:, 5].astype(np.int32)

    return boxes, confidences, class_ids


def onnx_detect_to_detection_objects(boxes, confidences, class_ids):
    """
    将后处理结果转换为 Detection 对象列表

    params:
        boxes: [N, 4] [x1, y1, x2, y2]
        confidences: [N] 置信度
        class_ids: [N] 类别 ID

    returns:
        detections: Detection 对象列表
    """
    class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']
    detections = []

    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        conf = confidences[i]
        cls_id = class_ids[i]

        detection = Detection(
            class_id=int(cls_id),
            class_name=class_names[cls_id] if cls_id < len(class_names) else f"Class_{cls_id}",
            confidence=float(conf),
            bbox=[int(x1), int(y1), int(x2), int(y2)]
        )
        detections.append(detection)

    return detections
