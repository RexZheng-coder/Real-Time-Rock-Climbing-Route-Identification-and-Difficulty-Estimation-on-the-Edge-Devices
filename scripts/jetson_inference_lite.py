"""
Lightweight Jetson inference - ONNX only, no ultralytics/torch needed

Works with YOLOv8 ONNX models exported via:
    model.export(format='onnx', imgsz=416)

Usage:
    python3 jetson_inference_lite.py --source 0
    python3 jetson_inference_lite.py --source video.mp4 --output out.mp4
    python3 jetson_inference_lite.py --source image.jpg --output result.jpg
"""

import cv2
import time
import argparse
import sys
from pathlib import Path
from collections import Counter

import numpy as np

# Both backends are optional. ONNX Runtime is needed for .onnx; TensorRT for .engine.
# A container set up for one path may not have the other — only fail when actually used.
try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:
    ort = None
    _ORT_AVAILABLE = False

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401  -- creates and manages a CUDA context
    _TRT_AVAILABLE = True
except ImportError:
    _TRT_AVAILABLE = False


# Class name presets, picked by output channel count (4 bbox + nc).
CLASS_NAME_PRESETS = {
    1: ['Hold'],                                          # hold_n model
    5: ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper'],     # class_n model
    6: ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper', 'Volume'],  # 6class model
    2: ['Hold', 'Volume'],                                # volume detector
}

HOLD_COLORS = {
    'Hold':   (0, 200, 0),
    'Crimp':  (0, 128, 255),
    'Jug':    (255, 128, 0),
    'Pinch':  (0, 0, 255),
    'Pocket': (0, 200, 0),
    'Sloper': (255, 0, 180),
    'Volume': (0, 200, 200),
}

# Filled lazily once the ONNX session is built — see LiteInference.__init__
CLASS_NAMES = []


def letterbox(img, new_size=416, color=(114, 114, 114)):
    """Resize image with aspect ratio preserved (YOLOv8 style)."""
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    new_h, new_w = int(round(h * r)), int(round(w * r))
    pad_h = (new_size - new_h) // 2
    pad_w = (new_size - new_w) // 2

    resized = cv2.resize(img, (new_w, new_h))
    padded = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    return padded, r, (pad_w, pad_h)


def nms(boxes, scores, iou_threshold=0.45):
    """Non-Maximum Suppression. boxes: [N,4] xyxy, scores: [N]"""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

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

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def postprocess_yolov8(output, orig_shape, scale, pad, conf_threshold=0.25, iou_threshold=0.45, class_names=None):
    """
    YOLOv8 ONNX postprocess.
    output: numpy array [1, 4+nc, N]  (e.g. [1, 9, 3549] for 5 classes)
    Returns list of detections with bbox in original image coords.

    `class_names` is the per-engine list. Pass it explicitly when running
    multiple engines side by side; falls back to the module-level CLASS_NAMES
    for backward compat.
    """
    names = class_names if class_names is not None else CLASS_NAMES
    pred = output[0]  # [4+nc, N]
    pred = pred.T     # [N, 4+nc]

    # Class confidence = max class probability (no objectness in YOLOv8)
    box_xywh = pred[:, :4]      # cx, cy, w, h
    class_probs = pred[:, 4:]    # [N, nc]
    class_ids = class_probs.argmax(axis=1)
    confidences = class_probs.max(axis=1)

    # Filter by confidence
    mask = confidences >= conf_threshold
    box_xywh = box_xywh[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]

    if len(box_xywh) == 0:
        return []

    # xywh -> xyxy
    boxes = np.zeros_like(box_xywh)
    boxes[:, 0] = box_xywh[:, 0] - box_xywh[:, 2] / 2
    boxes[:, 1] = box_xywh[:, 1] - box_xywh[:, 3] / 2
    boxes[:, 2] = box_xywh[:, 0] + box_xywh[:, 2] / 2
    boxes[:, 3] = box_xywh[:, 1] + box_xywh[:, 3] / 2

    # NMS
    keep = nms(boxes, confidences, iou_threshold)
    boxes = boxes[keep]
    class_ids = class_ids[keep]
    confidences = confidences[keep]

    # Undo letterbox: subtract padding, divide by scale
    pad_w, pad_h = pad
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / scale

    h_orig, w_orig = orig_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w_orig)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h_orig)

    detections = []
    for box, cls_id, conf in zip(boxes, class_ids, confidences):
        x1, y1, x2, y2 = box.astype(int)
        name = names[cls_id] if cls_id < len(names) else f'Class_{cls_id}'
        detections.append({
            'bbox': [int(x1), int(y1), int(x2), int(y2)],
            'confidence': float(conf),
            'class_id': int(cls_id),
            'class_name': name,
        })

    return detections


class TRTInference:
    """TensorRT FP16 inference. ~14x faster than ONNX-CPU on Jetson Nano.

    Loads a .engine file built by `trtexec --onnx=... --saveEngine=... --fp16`
    (see scripts/jetson_export_trt.sh). Same .detect() interface as LiteInference
    so the rest of the script doesn't care which backend is used.
    """

    def __init__(self, engine_path, conf=0.25, imgsz=320):
        if not _TRT_AVAILABLE:
            raise ImportError(
                "TensorRT/pycuda not available. Install on Jetson: "
                "tensorrt comes with JetPack; pycuda via 'pip3 install --user pycuda'."
            )
        print(f"Loading TensorRT engine: {engine_path}")
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to load engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.conf = conf

        # Allocate paired host/device buffers for every binding once
        self.bindings = []
        self.host_in = self.host_out = None
        self.dev_in = self.dev_out = None
        self.input_shape = self.output_shape = None

        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = np.empty(int(np.prod(shape)), dtype=dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            if self.engine.binding_is_input(i):
                self.host_in, self.dev_in = host, dev
                self.input_shape = shape
            else:
                self.host_out, self.dev_out = host, dev
                self.output_shape = shape

        # Image size = last dim of input (NCHW)
        self.imgsz = int(self.input_shape[-1])

        # Detect class layout from output channels (NCHW: [1, 4+nc, N])
        nc = int(self.output_shape[1]) - 4
        global CLASS_NAMES
        CLASS_NAMES = CLASS_NAME_PRESETS.get(nc, [f'cls_{i}' for i in range(nc)])
        self.class_names = CLASS_NAMES
        print(f"  input: {self.input_shape}  output: {self.output_shape}")
        print(f"  classes ({nc}): {self.class_names}")

        # Warmup
        dummy = np.zeros(self.input_shape, dtype=np.float32).ravel()
        for _ in range(3):
            np.copyto(self.host_in, dummy)
            cuda.memcpy_htod_async(self.dev_in, self.host_in, self.stream)
            self.context.execute_async_v2(self.bindings, self.stream.handle)
            cuda.memcpy_dtoh_async(self.host_out, self.dev_out, self.stream)
            self.stream.synchronize()
        print(f"TRT engine ready, input size: {self.imgsz}")

    def detect(self, frame):
        """Run detection on a single BGR frame. Same return shape as LiteInference."""
        img, scale, pad = letterbox(frame, self.imgsz)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        img_chw = np.transpose(img_norm, (2, 0, 1)).ravel()

        np.copyto(self.host_in, img_chw)
        cuda.memcpy_htod_async(self.dev_in, self.host_in, self.stream)
        self.context.execute_async_v2(self.bindings, self.stream.handle)
        cuda.memcpy_dtoh_async(self.host_out, self.dev_out, self.stream)
        self.stream.synchronize()

        output = self.host_out.reshape(self.output_shape)
        return postprocess_yolov8(output, frame.shape[:2], scale, pad, self.conf,
                                  class_names=self.class_names)

    # Re-use draw + run from LiteInference (assigned after class definition below)


def make_engine(model_path, conf):
    """Pick the right backend by file extension."""
    if str(model_path).endswith('.engine'):
        return TRTInference(model_path, conf=conf)
    return LiteInference(model_path, conf=conf)


# COCO 17-keypoint skeleton edges for visualisation (pairs of indices).
COCO_SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),     # shoulders + arms
    (5, 11), (6, 12), (11, 12),                  # torso
    (11, 13), (13, 15), (12, 14), (14, 16),      # legs
    (0, 1), (0, 2), (1, 3), (2, 4),              # head
]
COCO_KPT_NAMES = [
    'nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear',
    'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
    'l_wrist', 'r_wrist', 'l_hip', 'r_hip',
    'l_knee', 'r_knee', 'l_ankle', 'r_ankle',
]


def postprocess_pose(output, orig_shape, scale, pad,
                     conf_threshold=0.25, iou_threshold=0.45):
    """YOLOv8-pose postprocess.

    output: numpy array [1, 56, N]  (4 bbox + 1 person-conf + 17*3 kpts)
    Returns list of dicts:
        {'bbox': [x1,y1,x2,y2], 'confidence': float,
         'keypoints': [(x, y, conf), ...] (17 entries)}
    """
    pred = output[0].T  # [N, 56]
    box_xywh = pred[:, :4]
    conf = pred[:, 4]
    kpts = pred[:, 5:].reshape(-1, 17, 3)  # [N, 17, (x, y, vis)]

    mask = conf >= conf_threshold
    box_xywh = box_xywh[mask]
    conf = conf[mask]
    kpts = kpts[mask]
    if len(box_xywh) == 0:
        return []

    boxes = np.zeros_like(box_xywh)
    boxes[:, 0] = box_xywh[:, 0] - box_xywh[:, 2] / 2
    boxes[:, 1] = box_xywh[:, 1] - box_xywh[:, 3] / 2
    boxes[:, 2] = box_xywh[:, 0] + box_xywh[:, 2] / 2
    boxes[:, 3] = box_xywh[:, 1] + box_xywh[:, 3] / 2

    keep = nms(boxes, conf, iou_threshold)
    boxes = boxes[keep]
    conf = conf[keep]
    kpts = kpts[keep]

    pad_w, pad_h = pad
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / scale
    h_orig, w_orig = orig_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w_orig)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h_orig)
    # keypoints: same letterbox transform, x and y separately
    kpts[..., 0] = (kpts[..., 0] - pad_w) / scale
    kpts[..., 1] = (kpts[..., 1] - pad_h) / scale

    out = []
    for box, c, kp in zip(boxes, conf, kpts):
        x1, y1, x2, y2 = box.astype(int)
        out.append({
            'bbox': [int(x1), int(y1), int(x2), int(y2)],
            'confidence': float(c),
            'keypoints': [(float(p[0]), float(p[1]), float(p[2])) for p in kp],
        })
    return out


class PoseInference:
    """YOLOv8-pose runner. Same backend selection as detection (.onnx via
    onnxruntime, .engine via TensorRT). Output: list of person dicts with
    bbox + 17 COCO keypoints.
    """

    def __init__(self, model_path, conf=0.25):
        self.conf = conf
        if str(model_path).endswith('.engine'):
            if not _TRT_AVAILABLE:
                raise ImportError("TensorRT/pycuda not available.")
            self._init_trt(model_path)
            self._backend = 'trt'
        else:
            if not _ORT_AVAILABLE:
                raise ImportError("onnxruntime not installed.")
            self._init_ort(model_path)
            self._backend = 'ort'
        # Class names = "person" only (COCO pose is single-class)
        self.class_names = ['person']

    def _init_ort(self, p):
        print(f"Loading pose ONNX: {p}")
        providers = [pp for pp in ['CUDAExecutionProvider', 'CPUExecutionProvider']
                     if pp in ort.get_available_providers()]
        self.session = ort.InferenceSession(p, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        shape = self.session.get_inputs()[0].shape
        self.imgsz = next((d for d in reversed(shape) if isinstance(d, int) and d > 0), 416)
        # Warmup
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        for _ in range(3):
            self.session.run(self.output_names, {self.input_name: dummy})
        print(f"  pose ready, imgsz={self.imgsz}")

    def _init_trt(self, p):
        print(f"Loading pose TRT engine: {p}")
        logger = trt.Logger(trt.Logger.WARNING)
        with open(p, 'rb') as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings = []
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = np.empty(int(np.prod(shape)), dtype=dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            if self.engine.binding_is_input(i):
                self.host_in, self.dev_in = host, dev
                self.input_shape = shape
            else:
                self.host_out, self.dev_out = host, dev
                self.output_shape = shape
        self.imgsz = int(self.input_shape[-1])
        # Warmup
        dummy = np.zeros(self.input_shape, dtype=np.float32).ravel()
        for _ in range(3):
            np.copyto(self.host_in, dummy)
            cuda.memcpy_htod_async(self.dev_in, self.host_in, self.stream)
            self.context.execute_async_v2(self.bindings, self.stream.handle)
            cuda.memcpy_dtoh_async(self.host_out, self.dev_out, self.stream)
            self.stream.synchronize()
        print(f"  pose TRT ready, imgsz={self.imgsz}")

    def detect(self, frame):
        img, scale, pad = letterbox(frame, self.imgsz)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_n = img_rgb.astype(np.float32) / 255.0
        img_chw = np.transpose(img_n, (2, 0, 1))[np.newaxis, ...]

        if self._backend == 'ort':
            out = self.session.run(self.output_names, {self.input_name: img_chw})[0]
        else:
            np.copyto(self.host_in, img_chw.ravel())
            cuda.memcpy_htod_async(self.dev_in, self.host_in, self.stream)
            self.context.execute_async_v2(self.bindings, self.stream.handle)
            cuda.memcpy_dtoh_async(self.host_out, self.dev_out, self.stream)
            self.stream.synchronize()
            out = self.host_out.reshape(self.output_shape)
        return postprocess_pose(out, frame.shape[:2], scale, pad, self.conf)

    def draw(self, frame, persons, fps=0):
        """Draw bbox + skeleton on the frame."""
        vis = frame.copy()
        for p in persons:
            x1, y1, x2, y2 = p['bbox']
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(vis, f"person {p['confidence']:.0%}", (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            kpts = p['keypoints']
            # skeleton edges
            for a, b in COCO_SKELETON:
                xa, ya, ca = kpts[a]
                xb, yb, cb = kpts[b]
                if ca > 0.3 and cb > 0.3:
                    cv2.line(vis, (int(xa), int(ya)), (int(xb), int(yb)),
                             (0, 255, 0), 2)
            # keypoints
            for (x, y, c) in kpts:
                if c > 0.3:
                    cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.rectangle(vis, (0, 0), (180, 30), (0, 0, 0), -1)
        cv2.putText(vis, f"FPS:{fps:.1f} persons:{len(persons)}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        return vis


def _iou_xyxy(a, b):
    """IoU between two [x1,y1,x2,y2] boxes."""
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


class MergedEngine:
    """Combine a primary detector with a secondary classifier-detector.

    Use case (the climbing pipeline): the primary is a Hold+Volume detector
    that finds boxes reliably; the secondary is a 5-class detector
    (Crimp/Jug/Pinch/Pocket/Sloper) that gives finer labels but suffers from
    class imbalance. We keep boxes from primary, relabel "Hold" using the
    best-IoU match from secondary, and tag any unmatched primary box as
    `unknown_label`. Volume (or any class in `keep_classes`) from primary is
    passed through untouched.

    Two forward passes per frame; on Nano FP16 the n-sized models add up to
    ~30 ms of GPU time.
    """

    def __init__(self, primary, secondary, iou_threshold=0.3,
                 keep_classes=('Volume',), relabel_class='Hold',
                 unknown_label='Unknown'):
        self.primary = primary
        self.secondary = secondary
        self.iou_threshold = iou_threshold
        self.keep_classes = set(keep_classes)
        self.relabel_class = relabel_class
        self.unknown_label = unknown_label
        # Flatten the union of class names so the visualiser can colour them.
        self.class_names = list(dict.fromkeys(
            [c for c in primary.class_names if c not in (relabel_class,)]
            + list(secondary.class_names)
            + [unknown_label]
        ))
        self.imgsz = max(getattr(primary, 'imgsz', 416), getattr(secondary, 'imgsz', 416))
        self.conf = primary.conf

    def detect(self, frame):
        """Union of both detectors with cross-NMS."""
        prim = self.primary.detect(frame)
        sec = self.secondary.detect(frame)
        candidates = list(sec)
        for p in prim:
            if p['class_name'] in self.keep_classes:
                candidates.append(p)
            elif p['class_name'] == self.relabel_class:
                if not any(_iou_xyxy(p['bbox'], s['bbox']) >= self.iou_threshold for s in sec):
                    candidates.append({**p, 'class_name': self.unknown_label, 'class_id': -1})
            else:
                candidates.append(p)
        candidates.sort(key=lambda d: -d['confidence'])
        kept = []
        for c in candidates:
            if not any(_iou_xyxy(c['bbox'], k['bbox']) > 0.5 for k in kept):
                kept.append(c)
        return kept


class TwoStageEngine:
    """3-stage merge that mirrors app.py:
      Stage 1 = hold detector (1-class) -> all hold boxes
      Stage 2 = 5-class classifier      -> Crimp/Jug/Pinch/Pocket/Sloper boxes
      Stage 3 = volume detector         -> Volume boxes (filtered by size)

    For each Stage 1 box, look up the best-IoU box in Stage 3 first, then
    Stage 2; fall back to "Unknown" if neither matches.

    Volume size filter (key for camera scenes): a small Volume detection from
    the volume model is almost always a false positive. We compute the median
    Stage 1 hold size and only keep Volume boxes whose shorter side is at
    least `volume_min_ratio` x that median (and at least 4% of the frame's
    short side).
    """

    def __init__(self, stage1, classifier, volume_detector, iou_threshold=0.3,
                 volume_min_ratio=2.0, volume_class_name='Volume',
                 unknown_label='Unknown'):
        self.stage1 = stage1
        self.classifier = classifier
        self.volume_detector = volume_detector
        self.iou_threshold = iou_threshold
        self.volume_min_ratio = volume_min_ratio
        self.volume_class_name = volume_class_name
        self.unknown_label = unknown_label
        self.conf = stage1.conf
        self.imgsz = getattr(stage1, 'imgsz', 416)
        names = list(classifier.class_names) + [volume_class_name, unknown_label]
        self.class_names = list(dict.fromkeys(names))

    def detect(self, frame):
        h, w = frame.shape[:2]
        hold_dets = self.stage1.detect(frame)
        class_dets = self.classifier.detect(frame)
        volume_raw = self.volume_detector.detect(frame)

        # Volume size threshold: keyed off Stage 1 median hold size.
        if hold_dets:
            dims = [min(d['bbox'][2] - d['bbox'][0], d['bbox'][3] - d['bbox'][1])
                    for d in hold_dets]
            median_hold = float(np.median(dims))
        else:
            median_hold = max(20.0, min(h, w) * 0.02)
        volume_min_dim = max(median_hold * self.volume_min_ratio,
                             min(h, w) * 0.04)

        volume_dets = []
        for v in volume_raw:
            if v['class_name'] != self.volume_class_name:
                continue
            bb = v['bbox']
            if min(bb[2] - bb[0], bb[3] - bb[1]) < volume_min_dim:
                continue
            volume_dets.append(v)

        merged = []
        for hdet in hold_dets:
            # Best Volume match
            best_vol_iou, best_vol = 0.0, None
            for v in volume_dets:
                iou = _iou_xyxy(hdet['bbox'], v['bbox'])
                if iou > best_vol_iou:
                    best_vol_iou, best_vol = iou, v
            # Best 5-class match
            best_cls_iou, best_cls = 0.0, None
            for c in class_dets:
                iou = _iou_xyxy(hdet['bbox'], c['bbox'])
                if iou > best_cls_iou:
                    best_cls_iou, best_cls = iou, c

            # Priority: Volume > 5-class > Unknown
            if best_vol_iou >= self.iou_threshold and best_vol is not None:
                merged.append({**hdet, 'class_name': self.volume_class_name,
                               'confidence': best_vol['confidence'],
                               'class_id': best_vol.get('class_id', -1)})
            elif best_cls_iou >= self.iou_threshold and best_cls is not None:
                merged.append({**hdet, 'class_name': best_cls['class_name'],
                               'confidence': best_cls['confidence'],
                               'class_id': best_cls['class_id']})
            else:
                merged.append({**hdet, 'class_name': self.unknown_label,
                               'class_id': -1})
        return merged

    # Reuse the LiteInference draw/run methods so the rest of the script
    # treats MergedEngine like any other engine.
    draw = None  # set after LiteInference is defined; see end of file
    run = None


class LiteInference:
    """Lightweight ONNX-only inference for Jetson."""

    def __init__(self, model_path="weights/best.onnx", conf=0.25, imgsz=416):
        if not _ORT_AVAILABLE:
            raise ImportError(
                "onnxruntime not installed. Use a .engine model with TensorRT instead, "
                "or install onnxruntime: pip3 install --user onnxruntime"
            )
        print(f"Loading ONNX model: {model_path}")
        # Prefer CUDA on Jetson, fall back to CPU silently
        providers = [p for p in ['CUDAExecutionProvider', 'CPUExecutionProvider']
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(model_path, providers=providers)
        print(f"  providers: {self.session.get_providers()}")
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Infer input size
        input_shape = self.session.get_inputs()[0].shape
        for dim in reversed(input_shape):
            if isinstance(dim, int) and dim > 0:
                imgsz = dim
                break
        self.imgsz = imgsz
        self.conf = conf

        # Detect class layout from output channel count (4 bbox + nc).
        out_shape = self.session.get_outputs()[0].shape
        try:
            nc = int(out_shape[1]) - 4
        except (TypeError, ValueError):
            nc = 5
        global CLASS_NAMES
        CLASS_NAMES = CLASS_NAME_PRESETS.get(nc, [f'cls_{i}' for i in range(nc)])
        self.class_names = CLASS_NAMES
        print(f"  classes ({nc}): {self.class_names}")

        # Warmup
        dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
        for _ in range(3):
            self.session.run(self.output_names, {self.input_name: dummy})
        print(f"Model loaded, input size: {imgsz}")

    def detect(self, frame):
        """Run detection on a single BGR frame."""
        # Letterbox preprocessing
        img, scale, pad = letterbox(frame, self.imgsz)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        img_chw = np.transpose(img_norm, (2, 0, 1))[np.newaxis, ...]

        # Inference
        output = self.session.run(self.output_names, {self.input_name: img_chw})[0]

        # Postprocess
        return postprocess_yolov8(output, frame.shape[:2], scale, pad, self.conf,
                                  class_names=self.class_names)

    def draw(self, frame, detections, fps=0):
        vis = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = HOLD_COLORS.get(det['class_name'], (0, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class_name']} {det['confidence']:.0%}"
            sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.rectangle(vis, (x1, y1 - sz[1] - 5), (x1 + sz[0] + 3, y1), color, -1)
            cv2.putText(vis, label, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1)

        # Stats panel
        counts = Counter(d['class_name'] for d in detections)
        lines = [f"FPS: {fps:.1f}  Holds: {len(detections)}"]
        for n in CLASS_NAMES:
            c = counts.get(n, 0)
            if c > 0:
                lines.append(f"  {n}: {c}")

        panel_h = 12 + len(lines) * 18
        cv2.rectangle(vis, (0, 0), (220, panel_h), (0, 0, 0), -1)
        for i, line in enumerate(lines):
            cv2.putText(vis, line, (8, 18 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        return vis

    def run(self, source, output_path=None, display=True, max_frames=None):
        """Run on camera (int) or video file (path)."""
        # Single image case
        if str(source).lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img = cv2.imread(source)
            if img is None:
                print(f"Cannot read: {source}")
                return
            t0 = time.time()
            dets = self.detect(img)
            dt = time.time() - t0
            vis = self.draw(img, dets, fps=1.0 / dt)
            if output_path:
                cv2.imwrite(output_path, vis)
                print(f"Saved: {output_path}")
            print(f"Detections: {len(dets)}, latency: {dt*1000:.1f}ms")
            return

        # Video / camera
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            print(f"Cannot open: {source}")
            return

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Source: {source}, {w}x{h} @ {fps_in:.0f}fps")

        writer = None
        if output_path:
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps_in, (w, h))

        fps_hist = []
        frame_count = 0
        has_display = display

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                t0 = time.time()
                dets = self.detect(frame)
                dt = time.time() - t0
                fps_hist.append(1.0 / max(dt, 1e-3))
                avg_fps = np.mean(fps_hist[-20:])

                vis = self.draw(frame, dets, fps=avg_fps)

                if writer:
                    writer.write(vis)
                if has_display:
                    try:
                        cv2.imshow("RCRI Lite", vis)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except cv2.error:
                        has_display = False

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"  frame {frame_count}, FPS: {avg_fps:.1f}")
                if max_frames and frame_count >= max_frames:
                    break
        finally:
            cap.release()
            if writer:
                writer.release()
            if has_display:
                cv2.destroyAllWindows()

        if fps_hist:
            print(f"\nDone. {frame_count} frames, avg FPS: {np.mean(fps_hist):.1f}, "
                  f"latency: {1000/np.mean(fps_hist):.1f}ms")


# TRTInference and LiteInference share the draw/run plumbing — only the inner
# detect() differs. Bind the methods after both classes are defined so the
# TRT path doesn't have to reimplement them.
TRTInference.draw = LiteInference.draw
TRTInference.run = LiteInference.run
MergedEngine.draw = LiteInference.draw
MergedEngine.run = LiteInference.run
TwoStageEngine.draw = LiteInference.draw
TwoStageEngine.run = LiteInference.run
MergedEngine.run = LiteInference.run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='0',
                        help='Camera ID, video file, or image file')
    parser.add_argument('--model', type=str, default='weights/best.onnx',
                        help='Model file: .onnx (ONNX Runtime) or .engine (TensorRT FP16)')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--no-display', action='store_true')
    parser.add_argument('--max-frames', type=int, default=None)
    args = parser.parse_args()

    engine = make_engine(args.model, args.conf)
    engine.run(args.source, args.output, not args.no_display, args.max_frames)


if __name__ == "__main__":
    main()
