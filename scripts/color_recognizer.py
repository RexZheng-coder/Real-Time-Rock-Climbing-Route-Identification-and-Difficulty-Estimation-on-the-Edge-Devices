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
                 bbox: List[int], color: str = None, color_confidence: float = 0.0,
                 color_scores: Dict[str, float] = None):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.color = color
        self.color_confidence = color_confidence
        self.color_scores = color_scores or {}

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return [(x1 + x2) // 2, (y1 + y2) // 2]

    @property
    def area(self):
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    def to_dict(self):
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': float(self.confidence),
            'bbox': list(self.bbox),
            'center': self.center,
            'area': int(self.area),
            'color': self.color,
            'color_confidence': float(self.color_confidence),
            'color_scores': {k: float(v) for k, v in self.color_scores.items()},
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

    @staticmethod
    def apply_white_balance(image: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
        """Percentile-stretch white balance — neutralises colour casts from warm/cool gym lights.

        Stretches each BGR channel so the low_pct percentile maps to 0 and high_pct to 255.
        More robust than gray-world on non-gray scenes (climbing walls).
        """
        out = image.astype(np.float32)
        for c in range(3):
            ch = out[:, :, c]
            lo, hi = np.percentile(ch, [low_pct, high_pct])
            if hi > lo + 1e-3:
                out[:, :, c] = np.clip((ch - lo) * (255.0 / (hi - lo)), 0, 255)
        return out.astype(np.uint8)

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
        # 可选白平衡矫正（消除色偏后再做颜色识别）
        if self.params.get('preprocessing', {}).get('white_balance', False):
            image = self.apply_white_balance(
                image,
                low_pct=float(self.params['preprocessing'].get('white_balance_low_pct', 1.0)),
                high_pct=float(self.params['preprocessing'].get('white_balance_high_pct', 99.0)),
            )

        # 转换到 HSV
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        img_h, img_w = hsv_image.shape[:2]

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

            # 提取 bbox 区域，并限制在图像范围内
            x1, y1, x2, y2 = bbox
            x1 = max(0, min(int(x1), img_w - 1))
            y1 = max(0, min(int(y1), img_h - 1))
            x2 = max(x1 + 1, min(int(x2), img_w))
            y2 = max(y1 + 1, min(int(y2), img_h))
            bbox = [x1, y1, x2, y2]
            bbox_region = hsv_image[y1:y2, x1:x2]

            # 识别颜色
            color_name, color_conf, color_scores = self._detect_color(bbox_region)

            # 创建结果
            result = Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=bbox,
                color=color_name,
                color_confidence=color_conf,
                color_scores=color_scores,
            )
            results.append(result)

        return results

    def _detect_color(self, hsv_region: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        检测 HSV 区域内的主色

        Args:
            hsv_region: HSV 颜色空间的图像区域

        Returns:
            (颜色名, 置信度, 所有颜色分数)
        """
        if hsv_region.size == 0:
            return "unknown", 0.0, {}

        # 预处理
        if self.params['preprocessing']['blur']:
            kernel = self.params['preprocessing']['blur_kernel']
            hsv_region = cv2.GaussianBlur(hsv_region, (kernel, kernel), 0)

        hsv_region, region_mask = self._focus_region(hsv_region)
        valid_mask = self._foreground_mask(hsv_region, region_mask)

        if not np.any(valid_mask):
            return "unknown", 0.0, {}

        # 采样像素
        sample_rate = self.params['sample_rate']
        if 0 < sample_rate < 1.0:
            h, w = hsv_region.shape[:2]
            sample_mask = np.random.default_rng(0).random((h, w)) < sample_rate
            valid_mask = valid_mask & sample_mask

        h_values = hsv_region[valid_mask, 0]
        s_values = hsv_region[valid_mask, 1]
        v_values = hsv_region[valid_mask, 2]

        if h_values.size == 0:
            return "unknown", 0.0, {}

        # 计算颜色分数。两种模式：
        #  - exclusive_pixel_match=True: 每个像素只投给一种颜色（按 priority 排序），消除黄/绿等重叠
        #  - 否则: 每个像素可同时匹配多种颜色（旧行为）
        if self.params.get('exclusive_pixel_match', True):
            scores = self._score_colors_exclusive(h_values, s_values, v_values)
        else:
            scores = {}
            for color_name, color_def in self.colors_def.items():
                scores[color_name] = self._match_color(h_values, s_values, v_values, color_def)

        # 忽略背景颜色
        if self.params.get('ignore_background', True):
            for bg_color in ['white', 'black']:
                if bg_color in scores:
                    scores[bg_color] *= 0.5

        # 找最高分的颜色
        if not scores or max(scores.values()) < self.params['color_confidence_threshold']:
            return "unknown", 0.0, scores

        best_color = max(scores, key=scores.get)
        best_score = scores[best_color]

        return best_color, float(best_score), scores

    def _focus_region(self, hsv_region: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        只关注 bbox 中心区域，并用椭圆 mask 减少边缘墙面背景影响。
        """
        h, w = hsv_region.shape[:2]
        crop_ratio = float(self.params.get('center_crop_ratio', 1.0))
        crop_ratio = min(1.0, max(0.2, crop_ratio))

        if crop_ratio < 1.0:
            crop_w = max(1, int(w * crop_ratio))
            crop_h = max(1, int(h * crop_ratio))
            x1 = max(0, (w - crop_w) // 2)
            y1 = max(0, (h - crop_h) // 2)
            hsv_region = hsv_region[y1:y1 + crop_h, x1:x1 + crop_w]
            h, w = hsv_region.shape[:2]

        mask = np.ones((h, w), dtype=bool)
        if self.params.get('use_ellipse_mask', True) and h > 2 and w > 2:
            ellipse = np.zeros((h, w), dtype=np.uint8)
            center = (w // 2, h // 2)
            axes = (max(1, int(w * 0.45)), max(1, int(h * 0.45)))
            cv2.ellipse(ellipse, center, axes, 0, 0, 360, 255, -1)
            mask = ellipse.astype(bool)

        return hsv_region, mask

    def _foreground_mask(self, hsv_region: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
        """
        过滤墙面、阴影和过曝区域，留下更可能属于把手主体的像素。
        """
        s_values = hsv_region[:, :, 1]
        v_values = hsv_region[:, :, 2]

        min_saturation = int(self.params.get('min_saturation', 45))
        min_value = int(self.params.get('min_value', 40))
        max_value = int(self.params.get('max_value', 245))

        mask = (
            region_mask &
            (s_values >= min_saturation) &
            (v_values >= min_value) &
            (v_values <= max_value)
        )

        min_valid_ratio = float(self.params.get('min_valid_pixel_ratio', 0.03))
        if np.mean(mask.astype(float)) < min_valid_ratio:
            # 如果过滤太狠，保留中心区域里非极暗像素，避免整块把手被误丢。
            mask = region_mask & (v_values >= min_value)

        return mask

    def _score_colors_exclusive(self, h_values: np.ndarray, s_values: np.ndarray,
                                 v_values: np.ndarray) -> Dict[str, float]:
        """Each pixel votes for exactly one colour (highest priority match wins).

        Eliminates overlap-based false matches (e.g. a yellow-green pixel double-counting
        as both yellow and green). Score = fraction of pixels assigned to that colour.
        """
        n = h_values.size
        winner = np.full(n, '', dtype=object)
        unassigned = np.ones(n, dtype=bool)

        # Sort by priority (lower number = higher priority), then by name for determinism
        items = sorted(self.colors_def.items(),
                       key=lambda kv: (kv[1].get('priority', 99), kv[0]))

        for color_name, color_def in items:
            if not unassigned.any():
                break
            h_match = np.zeros(n, dtype=bool)
            for h_min, h_max in color_def.get('h_ranges', [[0, 180]]):
                h_match |= (h_values >= h_min) & (h_values <= h_max)
            s_match = (s_values >= color_def.get('s_min', 0)) & (s_values <= color_def.get('s_max', 255))
            v_match = (v_values >= color_def.get('v_min', 0)) & (v_values <= color_def.get('v_max', 255))
            assign = h_match & s_match & v_match & unassigned
            winner[assign] = color_name
            unassigned &= ~assign

        scores = {name: 0.0 for name in self.colors_def.keys()}
        for color_name in self.colors_def.keys():
            scores[color_name] = float(np.sum(winner == color_name)) / n
        return scores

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

    print(" 颜色识别测试:")
    for i, result in enumerate(results):
        print(f"  {i+1}. {result.class_name}: {result.color} (conf: {result.color_confidence:.2f})")

    return results


if __name__ == "__main__":
    test_color_recognizer()
