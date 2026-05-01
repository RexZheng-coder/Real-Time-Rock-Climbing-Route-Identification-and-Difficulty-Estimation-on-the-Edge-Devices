"""YOLOv8 pose ONNX backend.

The implementation mirrors the lightweight YOLO detection path already used by
RCRI, but decodes COCO keypoints from a pose model output shaped like
``[1, 56, N]`` or ``[1, N, 56]``:

    4 box channels + 1 person confidence + 17 * (x, y, confidence).
"""

from pathlib import Path

import cv2
import numpy as np

from pose_feedback.schema import COCO_KEYPOINTS

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - handled at runtime in the WebUI.
    ort = None


def letterbox(img, new_size=416, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(float(new_size) / h, float(new_size) / w)
    new_h, new_w = int(round(h * r)), int(round(w * r))
    pad_h = (new_size - new_h) // 2
    pad_w = (new_size - new_w) // 2
    resized = cv2.resize(img, (new_w, new_h))
    padded = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
    return padded, r, (pad_w, pad_h)


def nms(boxes, scores, iou_threshold=0.45):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-9
        iou = inter / union
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep


class YoloPoseOnnxBackend:
    """Single-person snapshot pose detector using a YOLOv8 pose ONNX export."""

    def __init__(self, model_path, conf=0.25, keypoint_conf=0.25):
        if ort is None:
            raise ImportError("onnxruntime is not installed; install it or add a TensorRT pose backend.")
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                "Pose model not found: {}. Export yolov8n-pose to ONNX and place it there.".format(self.model_path)
            )
        self.conf = float(conf)
        self.keypoint_conf = float(keypoint_conf)
        providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.imgsz = self._infer_imgsz()

    def _infer_imgsz(self):
        shape = self.session.get_inputs()[0].shape
        for dim in reversed(shape):
            if isinstance(dim, int) and dim > 0:
                return int(dim)
        return 416

    def detect(self, image_bgr):
        img, scale, pad = letterbox(image_bgr, self.imgsz)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        img_chw = np.transpose(img_norm, (2, 0, 1))[np.newaxis, ...]
        outputs = self.session.run(self.output_names, {self.input_name: img_chw})
        people = self._postprocess(outputs[0], image_bgr.shape[:2], scale, pad)
        if not people:
            return None
        people.sort(key=lambda item: item["score"], reverse=True)
        return people[0]

    def _postprocess(self, output, orig_shape, scale, pad):
        pred = np.asarray(output)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] in (56, 57):
            pred = pred.T
        if pred.ndim != 2 or pred.shape[1] < 56:
            raise RuntimeError("Unsupported pose ONNX output shape: {}".format(output.shape))

        box_xywh = pred[:, :4]
        scores = pred[:, 4]
        kpts = pred[:, 5:56].reshape((-1, 17, 3))
        mask = scores >= self.conf
        box_xywh = box_xywh[mask]
        scores = scores[mask]
        kpts = kpts[mask]
        if len(scores) == 0:
            return []

        boxes = np.zeros_like(box_xywh)
        boxes[:, 0] = box_xywh[:, 0] - box_xywh[:, 2] / 2.0
        boxes[:, 1] = box_xywh[:, 1] - box_xywh[:, 3] / 2.0
        boxes[:, 2] = box_xywh[:, 0] + box_xywh[:, 2] / 2.0
        boxes[:, 3] = box_xywh[:, 1] + box_xywh[:, 3] / 2.0
        keep = nms(boxes, scores, 0.45)
        boxes = boxes[keep]
        scores = scores[keep]
        kpts = kpts[keep]

        pad_w, pad_h = pad
        h_orig, w_orig = orig_shape
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w_orig)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h_orig)
        kpts[:, :, 0] = ((kpts[:, :, 0] - pad_w) / scale).clip(0, w_orig)
        kpts[:, :, 1] = ((kpts[:, :, 1] - pad_h) / scale).clip(0, h_orig)

        people = []
        for box, score, person_kpts in zip(boxes, scores, kpts):
            keypoints = {}
            for name, raw in zip(COCO_KEYPOINTS, person_kpts):
                keypoints[name] = {
                    "x": float(raw[0]),
                    "y": float(raw[1]),
                    "score": float(raw[2]),
                }
            people.append(
                {
                    "backend": "YOLOv8 Pose ONNX",
                    "model_path": self.model_path.as_posix(),
                    "score": float(score),
                    "bbox": [int(round(v)) for v in box.tolist()],
                    "keypoints": keypoints,
                }
            )
        return people

