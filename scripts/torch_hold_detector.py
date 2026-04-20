"""
PyTorch-based hold detector (no ultralytics dependency)
直接使用 torch.load() 加载模型，无需 ultralytics 框架

用于 Jetson/Python 3.6+ 环境
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from color_recognizer import Detection


class TorchHoldDetector:
    """使用 PyTorch 直接加载模型的检测器"""

    def __init__(self, model_path: str = "weights/yolov8s_final/best.pt", conf_threshold: float = 0.3):
        """
        初始化检测器

        Args:
            model_path: PyTorch 模型路径 (.pt)
            conf_threshold: 置信度阈值
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"Loading PyTorch model from {model_path}")
        print(f"Using device: {self.device}")

        # 直接加载模型
        self.model = torch.load(model_path, map_location=self.device)

        # 如果模型有 eval() 方法，设置为评估模式
        if hasattr(self.model, 'eval'):
            self.model.eval()

        self.class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']

    def detect(self, image_path: str, conf: float = None) -> list:
        """
        检测图像中的把手

        Args:
            image_path: 图像路径
            conf: 置信度阈值 (覆盖初始化时的阈值)

        Returns:
            Detection 对象列表
        """
        conf_threshold = conf if conf is not None else self.conf_threshold

        image = cv2.imread(image_path)
        if image is None:
            return []

        h_orig, w_orig = image.shape[:2]

        # 预处理
        input_size = 416
        image_resized = cv2.resize(image, (input_size, input_size))
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        image_norm = image_rgb.astype(np.float32) / 255.0
        image_chw = np.transpose(image_norm, (2, 0, 1))
        image_batch = np.expand_dims(image_chw, 0)

        # 转换为 torch 张量
        input_tensor = torch.from_numpy(image_batch).to(self.device)

        # 推理
        with torch.no_grad():
            try:
                output = self.model(input_tensor)
            except Exception as e:
                print(f"Inference error: {e}")
                return []

        # 解析输出
        # YOLOv8 输出格式: [batch, num_detections, 85]
        # 其中 85 = [x, y, w, h, objectness, class_0_prob, ..., class_4_prob]

        detections = []

        # 处理输出
        if isinstance(output, torch.Tensor):
            predictions = output.cpu().numpy()
        else:
            # 如果是列表或其他格式，尝试获取第一个输出
            if isinstance(output, (list, tuple)):
                predictions = output[0].cpu().numpy() if hasattr(output[0], 'cpu') else output[0]
            else:
                return []

        # 确保是 3D 数组
        if predictions.ndim == 2:
            predictions = np.expand_dims(predictions, 0)

        # 获取第一个 batch 的预测
        if predictions.shape[0] > 0:
            preds = predictions[0]  # [num_detections, 85]
        else:
            return []

        # 缩放因子
        scale_h = h_orig / input_size
        scale_w = w_orig / input_size

        # 解析每个预测
        for pred in preds:
            # 检查是否有足够的元素
            if len(pred) < 5:
                continue

            objectness = float(pred[4])
            if objectness < conf_threshold:
                continue

            # 获取类别
            if len(pred) >= 10:  # 至少要有 5 个类别概率
                class_probs = pred[5:10]
                class_id = int(np.argmax(class_probs))
                class_conf = float(class_probs[class_id])
            else:
                class_probs = pred[5:]
                if len(class_probs) == 0:
                    continue
                class_id = int(np.argmax(class_probs))
                class_conf = float(class_probs[class_id])

            if class_conf < conf_threshold:
                continue

            # 获取边界框坐标
            x_center = float(pred[0]) * scale_w
            y_center = float(pred[1]) * scale_h
            bbox_w = float(pred[2]) * scale_w
            bbox_h = float(pred[3]) * scale_h

            # 转换为 xyxy 格式
            x1 = int(max(0, x_center - bbox_w / 2))
            y1 = int(max(0, y_center - bbox_h / 2))
            x2 = int(min(w_orig, x_center + bbox_w / 2))
            y2 = int(min(h_orig, y_center + bbox_h / 2))

            # 创建检测对象
            detection = Detection(
                class_id=class_id,
                class_name=self.class_names[class_id] if class_id < len(self.class_names) else f"Class_{class_id}",
                confidence=float(objectness * class_conf),
                bbox=[x1, y1, x2, y2]
            )
            detections.append(detection)

        return detections


if __name__ == "__main__":
    detector = TorchHoldDetector("weights/yolov8s_final/best.pt")

    # 测试
    test_image = "test_images/20231009_132947_jpg.rf.3efbc254f393279eb709d352589d53a8.jpg"
    dets = detector.detect(test_image)
    print(f"Detected {len(dets)} holds")
    for d in dets:
        print(f"  {d.class_name}: {d.bbox}, conf={d.confidence:.2f}")
