"""
色识别模块 - 识别爬行把手的颜色
用 HSV 颜色空间进行稳健的颜色识别

输入: 原始图像 + 把手检测结果 (bboxes)
输出: 把手 + 颜色标签
"""

import cv2
import numpy as np
import yaml
from pathlib import Path
from typing import List, Dict, Tuple, Optional


class Detection:
    """把手检测结果数据类"""
    def __init__(self, class_id: int, class_name: str, confidence: float,
                 bbox: List[int], color: str = None, color_confidence: float = 0.0):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.color = color
        self.color_confidence = color_confidence

    def to_dict(self):
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': float(self.confidence),
            'bbox': list(self.bbox),
            'color': self.color,
            'color_confidence': float(self.color_confidence),
        }


class ColorRecognizer:
    """
    使用 HSV 颜色空间识别爬行把手颜色
    """

    def __init__(self, config_path: str = "config/colors.yaml"):
        """
        初始化颜色识别器

        Args:
            config_path: 颜色配置文件路径
        """
        self.config = self._load_config(config_path)
        self.colors_def = self.config['colors']
        self.params = self.config['recognition_params']

    @staticmethod
    def _load_config(config_path: str) -> Dict:
        """加载 YAML 配置文件"""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def recognize(self, image: np.ndarray, detections: List) -> List[Detection]:
        """
        识别图像中把手的颜色

        Args:
            image: OpenCV 图像 (BGR 格式)
            detections: 把手检测结果列表
                每个 detection 可以是 Detection 对象或字典
                包含: class_id, class_name, confidence, bbox

        Returns:
            带有颜色标签的检测结果列表
        """
        # 转换到 HSV
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        results = []
        for det in detections:
            # 兼容 Detection 对象和字典
            if isinstance(det, dict):
                bbox = det['bbox']
                class_id = det['class_id']
                class_name = det['class_name']
                confidence = det['confidence']
            else:
                # Detection 对象
                bbox = det.bbox
                class_id = det.class_id
                class_name = det.class_name
                confidence = det.confidence

            # 提取 bbox 区域
            x1, y1, x2, y2 = bbox
            bbox_region = hsv_image[y1:y2, x1:x2]

            # 识别颜色
            color_name, color_conf = self._detect_color(bbox_region)

            # 创建结果
            result = Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=bbox,
                color=color_name,
                color_confidence=color_conf
            )
            results.append(result)

        return results

    def _detect_color(self, hsv_region: np.ndarray) -> Tuple[str, float]:
        """
        检测 HSV 区域内的主色

        Args:
            hsv_region: HSV 颜色空间的图像区域

        Returns:
            (颜色名, 置信度)
        """
        if hsv_region.size == 0:
            return "unknown", 0.0

        # 预处理
        if self.params['preprocessing']['blur']:
            kernel = self.params['preprocessing']['blur_kernel']
            hsv_region = cv2.GaussianBlur(hsv_region, (kernel, kernel), 0)

        # 采样像素
        sample_rate = self.params['sample_rate']
        if sample_rate < 1.0:
            h, w = hsv_region.shape[:2]
            mask = np.random.rand(h, w) < sample_rate
            h_values = hsv_region[mask, 0]
            s_values = hsv_region[mask, 1]
            v_values = hsv_region[mask, 2]
        else:
            h_values = hsv_region[:, :, 0].flatten()
            s_values = hsv_region[:, :, 1].flatten()
            v_values = hsv_region[:, :, 2].flatten()

        # 对每个定义的颜色进行匹配
        scores = {}
        for color_name, color_def in self.colors_def.items():
            score = self._match_color(h_values, s_values, v_values, color_def)
            scores[color_name] = score

        # 忽略背景颜色
        if self.params['preprocessing'].get('ignore_background', True):
            for bg_color in ['white', 'black']:
                if bg_color in scores:
                    scores[bg_color] *= 0.5

        # 找最高分的颜色
        if not scores or max(scores.values()) < self.params['color_confidence_threshold']:
            return "unknown", 0.0

        best_color = max(scores, key=scores.get)
        best_score = scores[best_color]

        return best_color, float(best_score)

    @staticmethod
    def _match_color(h_values: np.ndarray, s_values: np.ndarray, v_values: np.ndarray,
                     color_def: Dict) -> float:
        """
        计算像素值与颜色定义的匹配度

        Args:
            h_values, s_values, v_values: HSV 通道的像素值数组
            color_def: 颜色定义 (含 h_ranges, s_min, v_min 等)

        Returns:
            匹配度分数 (0-1)
        """
        # H 通道匹配
        h_match = np.zeros_like(h_values, dtype=bool)
        for h_range in color_def.get('h_ranges', [[0, 180]]):
            h_min, h_max = h_range
            h_match |= (h_values >= h_min) & (h_values <= h_max)

        # S 通道匹配
        s_min = color_def.get('s_min', 0)
        s_max = color_def.get('s_max', 255)
        s_match = (s_values >= s_min) & (s_values <= s_max)

        # V 通道匹配
        v_min = color_def.get('v_min', 0)
        v_max = color_def.get('v_max', 255)
        v_match = (v_values >= v_min) & (v_values <= v_max)

        # 综合匹配
        match = h_match & s_match & v_match
        score = np.mean(match.astype(float))

        return score

    def recognize_from_file(self, image_path: str,
                           detections: List[Dict]) -> List[Detection]:
        """
        从文件读取图像并识别颜色

        Args:
            image_path: 图像文件路径
            detections: 检测结果

        Returns:
            带颜色标签的检测结果
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        return self.recognize(image, detections)


def test_color_recognizer():
    """测试颜色识别器"""
    # 创建测试图像
    img = np.ones((480, 640, 3), dtype=np.uint8)

    # 添加彩色方块
    # 红色
    img[50:100, 50:100] = [0, 0, 255]  # BGR
    # 蓝色
    img[50:100, 150:200] = [255, 0, 0]  # BGR
    # 绿色
    img[50:100, 250:300] = [0, 255, 0]  # BGR
    # 黄色
    img[50:100, 350:400] = [0, 255, 255]  # BGR

    # 模拟检测结果
    detections = [
        {'class_id': 0, 'class_name': 'Crimp', 'confidence': 0.9, 'bbox': [50, 50, 100, 100]},
        {'class_id': 1, 'class_name': 'Jug', 'confidence': 0.85, 'bbox': [150, 50, 200, 100]},
        {'class_id': 0, 'class_name': 'Crimp', 'confidence': 0.88, 'bbox': [250, 50, 300, 100]},
        {'class_id': 2, 'class_name': 'Pinch', 'confidence': 0.82, 'bbox': [350, 50, 400, 100]},
    ]

    # 测试
    recognizer = ColorRecognizer("config/colors.yaml")
    results = recognizer.recognize(img, detections)

    print("✅ 颜色识别测试:")
    for i, result in enumerate(results):
        print(f"  {i+1}. {result.class_name}: {result.color} (conf: {result.color_confidence:.2f})")

    return results


if __name__ == "__main__":
    test_color_recognizer()
