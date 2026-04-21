"""
Generic YOLOv8 ONNX post-processing for RCRI hold detection.

This parser supports the common Ultralytics detection tensor layouts:

- [1, 4 + nc, N]  -> xywh + class scores
- [1, 5 + nc, N]  -> xywh + objectness + class scores
- [1, N, 4 + nc]
- [1, N, 5 + nc]

The RCRI detector currently uses 5 hold classes:
Crimp, Jug, Pinch, Pocket, Sloper.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from color_recognizer import Detection


CLASS_NAMES = ["Crimp", "Jug", "Pinch", "Pocket", "Sloper"]


def _sigmoid_if_needed(values):
    values = values.astype(np.float32)
    if values.size and (values.min() < 0.0 or values.max() > 1.0):
        values = 1.0 / (1.0 + np.exp(-values))
    return values


def _to_candidate_rows(output, num_classes):
    """
    Convert ONNX output into [N, C] rows.
    """
    if isinstance(output, (list, tuple)):
        output = output[0]

    output = np.asarray(output)
    if output.ndim == 3 and output.shape[0] == 1:
        output = output[0]

    if output.ndim != 2:
        raise ValueError(f"Unsupported ONNX output shape: {output.shape}")

    min_channels = 4 + num_classes

    # Layout [C, N], common for YOLOv8 exports.
    if output.shape[0] in (min_channels, min_channels + 1):
        return output.T

    # Layout [N, C].
    if output.shape[1] in (min_channels, min_channels + 1):
        return output

    # Fall back to the smaller dimension as channels when possible.
    if output.shape[0] < output.shape[1] and output.shape[0] >= min_channels:
        return output.T
    if output.shape[1] >= min_channels:
        return output

    raise ValueError(f"Cannot infer YOLO output layout from shape: {output.shape}")


def _xywh_to_xyxy(row, img_h, img_w, input_size):
    x, y, w, h = [float(v) for v in row[:4]]

    scale_x = img_w / float(input_size)
    scale_y = img_h / float(input_size)

    x *= scale_x
    y *= scale_y
    w *= scale_x
    h *= scale_y

    x1 = int(max(0, x - w / 2))
    y1 = int(max(0, y - h / 2))
    x2 = int(min(img_w, x + w / 2))
    y2 = int(min(img_h, y + h / 2))

    return [x1, y1, x2, y2]


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union else 0.0


def _nms(detections, iou_threshold):
    detections = sorted(detections, key=lambda det: det.confidence, reverse=True)
    kept = []

    for det in detections:
        duplicate = False
        for existing in kept:
            if det.class_id == existing.class_id and _iou(det.bbox, existing.bbox) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)

    return kept


def onnx_postprocess_fixed(
    outputs,
    img_h,
    img_w,
    conf_threshold=0.3,
    input_size=416,
    class_names=None,
    nms_threshold=0.45,
):
    """
    Convert YOLOv8 ONNX output into Detection objects.
    """
    class_names = class_names or CLASS_NAMES
    num_classes = len(class_names)
    rows = _to_candidate_rows(outputs, num_classes)

    detections = []
    min_no_obj_channels = 4 + num_classes
    has_objectness = rows.shape[1] >= min_no_obj_channels + 1

    for row in rows:
        if has_objectness:
            objectness = _sigmoid_if_needed(np.array([row[4]], dtype=np.float32))[0]
            class_scores = _sigmoid_if_needed(row[5:5 + num_classes])
            class_id = int(np.argmax(class_scores))
            confidence = float(objectness * class_scores[class_id])
        else:
            class_scores = _sigmoid_if_needed(row[4:4 + num_classes])
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])

        if confidence < conf_threshold:
            continue

        bbox = _xywh_to_xyxy(row, img_h, img_w, input_size)
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            continue

        detections.append(
            Detection(
                class_id=class_id,
                class_name=class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}",
                confidence=confidence,
                bbox=bbox,
            )
        )

    return _nms(detections, nms_threshold)
