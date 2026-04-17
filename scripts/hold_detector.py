"""
把手检测模块 - 使用 ONNX 格式的 YOLOv8 模型检测爬行把手

仅支持 ONNX 模型（.onnx 格式）
输入: 图像路径
输出: 把手检测结果列表 (Detection 对象)
"""

from typing import List
from pathlib import Path
from color_recognizer import Detection


class HoldDetector:
    """使用 ONNX 模型检测爬行把手"""

    def __init__(self, model_path: str = "weights/best.onnx", conf_threshold: float = 0.05):
        """
        初始化把手检测器

        Args:
            model_path: ONNX 模型路径 (.onnx)
            conf_threshold: 置信度阈值 (默认 0.05)
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold

        # 检查文件扩展名
        if not model_path.endswith('.onnx'):
            raise ValueError(f"仅支持 ONNX 模型，请提供 .onnx 文件。得到: {model_path}")

        # 初始化 ONNX 推理
        self._init_onnx()

    def _init_onnx(self):
        """初始化 ONNX 推理引擎"""
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(self.model_path)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
            print(f"✓ ONNX 模型加载成功: {self.model_path}")
        except ImportError:
            raise ImportError(
                "onnxruntime 未安装\n"
                "安装命令: pip install onnxruntime"
            )
        except Exception as e:
            raise RuntimeError(f"无法加载 ONNX 模型: {e}\n文件: {self.model_path}")

    def detect(self, image_path: str, conf: float = None) -> List[Detection]:
        """
        检测图像中的把手

        Args:
            image_path: 图像路径
            conf: 置信度阈值 (覆盖初始化时的阈值)

        Returns:
            Detection 对象列表
        """
        import cv2
        import numpy as np
        from onnx_postprocess_fixed import onnx_postprocess_fixed

        conf_threshold = conf if conf is not None else self.conf_threshold

        # 读取图像（任意尺寸）
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        h_orig, w_orig = image.shape[:2]
        input_size = 416

        # 预处理
        image_resized = cv2.resize(image, (input_size, input_size))
        image_norm = image_resized.astype(np.float32) / 255.0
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
            conf_threshold=conf_threshold
        )

        return detections


def test_hold_detector():
    """测试把手检测器"""
    test_image = "data/images/test/20231009_133237_jpg.rf.8bae0bd7a957a5b571e3a7130f0f1ce7.jpg"

    # 使用 ONNX 模型
    detector = HoldDetector("weights/best.onnx")

    if Path(test_image).exists():
        print(f"🧪 测试把手检测")
        print(f"📸 图像: {test_image}")

        detections = detector.detect(test_image)
        print(f"\n✅ 检测到 {len(detections)} 个把手:")
        for d in detections:
            print(f"  - {d.class_name} (confidence: {d.confidence:.2f}) @ {d.bbox}")

        return detections
    else:
        print(f"⚠️  测试图像不存在: {test_image}")
        return []


if __name__ == "__main__":
    test_hold_detector()
