"""
直接 PyTorch 推理 - 不依赖 ultralytics 框架

使用 torch.load() 直接加载模型，然后推理
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from color_recognizer import Detection


def pytorch_detect(model, image, conf_threshold=0.3):
    """
    使用 PyTorch 模型检测

    假设模型已经加载，直接进行推理
    """
    h_orig, w_orig = image.shape[:2]
    input_size = 416

    # 预处理
    image_resized = cv2.resize(image, (input_size, input_size))
    image_norm = image_resized.astype(np.float32) / 255.0
    image_rgb = cv2.cvtColor(image_norm, cv2.COLOR_BGR2RGB)
    image_chw = np.transpose(image_rgb, (2, 0, 1))
    image_batch = np.expand_dims(image_chw, 0)

    # 转为 torch 张量
    input_tensor = torch.from_numpy(image_batch).float()

    # 推理
    with torch.no_grad():
        try:
            # 尝试作为 nn.Module
            if hasattr(model, '__call__'):
                output = model(input_tensor)
            else:
                raise ValueError("模型类型不支持")
        except Exception as e:
            print(f"推理失败: {e}")
            return []

    # 处理输出
    if isinstance(output, torch.Tensor):
        output = output.cpu().numpy()
    elif isinstance(output, (list, tuple)):
        output = output[0]
        if isinstance(output, torch.Tensor):
            output = output.cpu().numpy()

    print(f"[PyTorch] 输出形状: {output.shape}")

    # 解析输出
    detections = []
    class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']

    # 处理 3D 输出 [batch, num_dets, features]
    if output.ndim == 3:
        output = output[0]  # 取第一个 batch

    # 现在应该是 2D: [num_dets, 85] 或类似
    if output.ndim == 2:
        num_preds, num_features = output.shape

        # 标准 YOLO 格式: [x, y, w, h, obj, cls0, cls1, cls2, cls3, ...]
        for pred_idx in range(num_preds):
            pred = output[pred_idx]

            if num_features >= 85:
                # 标准 85 特征格式
                x = float(pred[0])
                y = float(pred[1])
                w = float(pred[2])
                h = float(pred[3])
                obj_conf = float(pred[4])

                # 类别
                class_probs = pred[5:10]
                class_id = int(np.argmax(class_probs))
                class_conf = float(class_probs[class_id])

                if obj_conf < conf_threshold or class_conf < conf_threshold:
                    continue

                # 坐标缩放
                if 0 <= x <= 1:
                    x *= input_size
                if 0 <= y <= 1:
                    y *= input_size
                if 0 <= w <= 1:
                    w *= input_size
                if 0 <= h <= 1:
                    h *= input_size

                scale_h = h_orig / input_size
                scale_w = w_orig / input_size

                x *= scale_w
                y *= scale_h
                w *= scale_w
                h *= scale_h

                x1 = int(max(0, x - w/2))
                y1 = int(max(0, y - h/2))
                x2 = int(min(w_orig, x + w/2))
                y2 = int(min(h_orig, y + h/2))

                if x1 < x2 and y1 < y2:
                    det = Detection(
                        class_id=class_id,
                        class_name=class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}",
                        confidence=float(obj_conf * class_conf),
                        bbox=[x1, y1, x2, y2]
                    )
                    detections.append(det)

            elif num_features >= 10:
                # 简化格式
                x = float(pred[0])
                y = float(pred[1])
                w = float(pred[2])
                h = float(pred[3])
                obj_conf = float(pred[4])

                class_probs = pred[5:10]
                class_id = int(np.argmax(class_probs))
                class_conf = float(class_probs[class_id])

                if obj_conf < conf_threshold or class_conf < conf_threshold:
                    continue

                # 坐标处理（同上）
                if 0 <= x <= 1:
                    x *= input_size
                    y *= input_size
                    w *= input_size
                    h *= input_size

                scale_h = h_orig / input_size
                scale_w = w_orig / input_size

                x *= scale_w
                y *= scale_h
                w *= scale_w
                h *= scale_h

                x1 = int(max(0, x - w/2))
                y1 = int(max(0, y - h/2))
                x2 = int(min(w_orig, x + w/2))
                y2 = int(min(h_orig, y + h/2))

                if x1 < x2 and y1 < y2:
                    det = Detection(
                        class_id=class_id,
                        class_name=class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}",
                        confidence=float(obj_conf * class_conf),
                        bbox=[x1, y1, x2, y2]
                    )
                    detections.append(det)

    print(f"[PyTorch] 检测到 {len(detections)} 个把手")
    return detections
