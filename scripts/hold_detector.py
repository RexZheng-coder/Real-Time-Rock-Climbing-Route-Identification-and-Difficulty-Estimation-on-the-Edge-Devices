"""
把手检测模块 - 支持 PyTorch 和 ONNX 格式的 YOLOv8 模型检测爬行把手

支持格式:
  - .pt: PyTorch 格式 (推荐，性能更好)
  - .onnx: ONNX 格式 (用于 Jetson TensorRT 转换)

输入: 图像路径
输出: 把手检测结果列表 (Detection 对象)
"""

from typing import List
from pathlib import Path
from color_recognizer import Detection


class HoldDetector:
    """使用 YOLOv8 模型检测爬行把手"""

    def __init__(self, model_path: str = "weights/yolov8s_final/best.pt", conf_threshold: float = 0.05):
        """
        初始化把手检测器

        Args:
            model_path: 模型路径 (.pt 或 .onnx)
            conf_threshold: 置信度阈值 (默认 0.05)
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.model_type = None

        # 检查文件扩展名并初始化相应的推理引擎
        if model_path.endswith('.pt'):
            self.model_type = 'pytorch'
            self._init_pytorch()
        elif model_path.endswith('.onnx'):
            self.model_type = 'onnx'
            self._init_onnx()
        else:
            raise ValueError(f"不支持的模型格式: {model_path}（支持 .pt 或 .onnx）")

    def _init_pytorch(self):
        """初始化 PyTorch 推理引擎"""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            print(f" PyTorch 模型加载成功: {self.model_path}")
        except ImportError:
            raise ImportError("ultralytics 未安装\n安装命令: pip install ultralytics")
        except Exception as e:
            raise RuntimeError(f"无法加载 PyTorch 模型: {e}\n文件: {self.model_path}")

    def _init_onnx(self):
        """初始化 ONNX 推理引擎"""
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(self.model_path)
            input_info = self.session.get_inputs()[0]
            self.input_name = input_info.name
            self.input_size = self._infer_input_size(input_info.shape)
            self.output_names = [o.name for o in self.session.get_outputs()]
            print(f" ONNX 模型加载成功: {self.model_path}")
        except ImportError:
            raise ImportError("onnxruntime 未安装\n安装命令: pip install onnxruntime")
        except Exception as e:
            raise RuntimeError(f"无法加载 ONNX 模型: {e}\n文件: {self.model_path}")

    @staticmethod
    def _infer_input_size(input_shape):
        """
        Infer square input size from common NCHW ONNX shapes.
        """
        for dim in reversed(input_shape):
            if isinstance(dim, int) and dim > 0:
                return dim
        return 416

    def detect(self, image_path: str, conf: float = None) -> List[Detection]:
        """
        检测图像中的把手

        Args:
            image_path: 图像路径
            conf: 置信度阈值 (覆盖初始化时的阈值)

        Returns:
            Detection 对象列表
        """
        conf_threshold = conf if conf is not None else self.conf_threshold

        if self.model_type == 'pytorch':
            return self._detect_pytorch(image_path, conf_threshold)
        else:
            return self._detect_onnx(image_path, conf_threshold)

    def _detect_pytorch(self, image_path: str, conf_threshold: float) -> List[Detection]:
        """使用 PyTorch 模型进行检测"""
        results = self.model(image_path, conf=conf_threshold, imgsz=416, verbose=False)
        result = results[0]

        detections = []
        class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf)
            cls_id = int(box.cls)

            det = Detection(
                class_id=cls_id,
                class_name=class_names[cls_id] if cls_id < len(class_names) else f"Class_{cls_id}",
                confidence=conf,
                bbox=[int(x1), int(y1), int(x2), int(y2)]
            )
            detections.append(det)

        return detections

    def _detect_onnx(self, image_path: str, conf_threshold: float) -> List[Detection]:
        """使用 ONNX 模型进行检测"""
        import cv2
        import numpy as np
        from onnx_postprocess_fixed import onnx_postprocess_fixed

        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        h_orig, w_orig = image.shape[:2]
        input_size = getattr(self, 'input_size', 416)

        # 预处理
        image_resized = cv2.resize(image, (input_size, input_size))
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        image_norm = image_rgb.astype(np.float32) / 255.0
        image_chw = np.transpose(image_norm, (2, 0, 1))
        image_batch = np.expand_dims(image_chw, 0)

        # 推理
        try:
            outputs = self.session.run(self.output_names, {self.input_name: image_batch})
        except Exception as e:
            raise RuntimeError(f"ONNX 推理失败: {e}")

        # 后处理
        detections = onnx_postprocess_fixed(
            outputs,
            img_h=h_orig,
            img_w=w_orig,
            conf_threshold=conf_threshold,
            input_size=input_size,
        )

        return detections


def test_hold_detector():
    """测试把手检测器"""
    test_image = "data/images/test/20231009_133237_jpg.rf.8bae0bd7a957a5b571e3a7130f0f1ce7.jpg"

    # 使用 ONNX 模型
    detector = HoldDetector("weights/yolov8s_final/best.onnx")

    if Path(test_image).exists():
        print(f"🧪 测试把手检测")
        print(f" 图像: {test_image}")

        detections = detector.detect(test_image)
        print(f"\n 检测到 {len(detections)} 个把手:")
        for d in detections:
            print(f"  - {d.class_name} (confidence: {d.confidence:.2f}) @ {d.bbox}")

        return detections
    else:
        print(f"  测试图像不存在: {test_image}")
        return []


if __name__ == "__main__":
    test_hold_detector()
