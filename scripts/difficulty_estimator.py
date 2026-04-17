"""
climbing route difficulty estimator
Based on 5 key features:
1. Hold count (more holds = easier for beginners)
2. Vertical spacing (large spacing = harder)
3. Vertical linearity (deviation from vertical = harder)
4. Hold density (crowded = harder)
5. Hold type weights (sloper/pinch = harder than crimp/jug)
"""

import numpy as np
from collections import Counter


class GradeMapper:
    """
    将难度分数 (0-10) 映射到 V 级分类 (V0-V10)

    基于真实攀岩分级标准：
    - V0: 初学者 (basic)
    - V1-V4: 中级 (intermediate)
    - V5-V6: 进阶 (advanced)
    - V7-V10: 专业级 (expert)

    映射基于现有数据分布，可根据更多数据更新
    """

    # 映射规则：difficulty_score -> V_grade
    GRADE_BOUNDARIES = {
        'V0': (0.0, 2.0),      # 初学者
        'V1': (2.0, 2.8),      # 容易
        'V2': (2.8, 3.5),      # 简单
        'V3': (3.5, 4.2),      # 中等
        'V4': (4.2, 5.0),      # 困难
        'V5': (5.0, 6.0),      # 很难
        'V6': (6.0, 7.0),      # 困难很多
        'V7': (7.0, 7.8),      # 专业级
        'V8': (7.8, 8.6),      # 精英级
        'V9': (8.6, 9.3),      # 大师级
        'V10': (9.3, 10.0),    # 顶级
    }

    @classmethod
    def score_to_grade(cls, score: float) -> str:
        """
        将难度分数转换为 V 级

        Args:
            score: 难度分数 (0-10)

        Returns:
            V 级字符串 (V0-V10)
        """
        score = max(0.0, min(10.0, score))  # 限制在 0-10 范围

        for grade, (low, high) in cls.GRADE_BOUNDARIES.items():
            if low <= score < high or (grade == 'V10' and score >= high):
                return grade

        return 'V10'  # 默认返回最高级

    @classmethod
    def get_grade_description(cls, grade: str) -> str:
        """获取 V 级的中文描述"""
        descriptions = {
            'V0': '初学者 - 基本动作',
            'V1': '容易 - 简单技巧',
            'V2': '简单 - 基础组合',
            'V3': '中等 - 需要力量',
            'V4': '困难 - 需要技巧',
            'V5': '很难 - 需要专业技巧',
            'V6': '困难很多 - 高阶技巧',
            'V7': '专业级 - 精英水平',
            'V8': '精英级 - 大师候选',
            'V9': '大师级 - 顶尖选手',
            'V10': '顶级 - 世界级',
        }
        return descriptions.get(grade, '未知')


class DifficultyEstimator:
    """estimate climbing route difficulty from detected holds"""

    # Hold type difficulty weights (0-10 scale)
    HOLD_TYPE_WEIGHTS = {
        "Crimp": 2.0,      # easiest
        "Jug": 1.5,        # very easy
        "Pocket": 4.0,     # medium
        "Pinch": 6.0,      # harder
        "Sloper": 7.5,     # hardest
    }

    # Reference: training dataset mAP50 = 0.703 (confident detections)
    CONFIDENCE_THRESHOLD = 0.3

    def __init__(self):
        self.feature_weights = {
            'hold_count': 0.15,
            'vertical_spacing': 0.25,
            'vertical_linearity': 0.20,
            'hold_density': 0.20,
            'type_difficulty': 0.20,
        }

    @staticmethod
    def _normalize_detections(detections):
        """
        Convert Detection objects to dict format if needed

        Handles both Detection objects and dict formats
        """
        normalized = []
        for d in detections:
            if hasattr(d, 'to_dict'):
                # Detection object
                normalized.append(d.to_dict())
            elif isinstance(d, dict):
                # Already a dict
                normalized.append(d)
            else:
                # Try to access as object attributes
                normalized.append({
                    'class_id': getattr(d, 'class_id', d.get('class_id')),
                    'class_name': getattr(d, 'class_name', d.get('class_name', 'Unknown')),
                    'confidence': getattr(d, 'confidence', d.get('confidence', d.get('conf', 0))),
                    'bbox': getattr(d, 'bbox', d.get('bbox')),
                })
        return normalized

    def estimate_from_detections(self, detections, image_shape):
        """
        estimate difficulty from YOLOv8 detections

        Args:
            detections: list of dicts or Detection objects with keys:
                - 'class_id' or .class_id: int (0-4, corresponding to 5 hold types)
                - 'confidence' or .confidence: float (confidence 0-1)
                - 'bbox' or .bbox: [x1, y1, x2, y2] (pixel coordinates)
            image_shape: (height, width)

        Returns:
            estimated_difficulty: float (0-10 scale)
            feature_breakdown: dict of individual features
        """

        if not detections or len(detections) < 2:
            return 0, {"note": "insufficient detections"}

        # Convert Detection objects to dicts if needed
        detections = self._normalize_detections(detections)

        # filter by confidence threshold
        detections = [d for d in detections if d.get('confidence', d.get('conf', 0)) >= self.CONFIDENCE_THRESHOLD]

        if len(detections) < 2:
            return 0, {"note": "insufficient high-confidence detections"}

        # calculate features
        features = {}

        features['hold_count'] = self._estimate_hold_count(detections)
        features['vertical_spacing'] = self._estimate_vertical_spacing(detections, image_shape)
        features['vertical_linearity'] = self._estimate_vertical_linearity(detections)
        features['hold_density'] = self._estimate_hold_density(detections, image_shape)
        features['type_difficulty'] = self._estimate_type_difficulty(detections)

        # weighted combination
        difficulty = sum(
            features[key] * self.feature_weights[key]
            for key in features
        )

        return difficulty, features

    def _estimate_hold_count(self, detections):
        """
        feature 1: hold count (more = easier = lower difficulty)

        reference: typical climbing wall has 10-40 holds
        - < 10 holds: very hard (difficulty +3)
        - 10-20 holds: medium (difficulty -1 to 0)
        - 20-30 holds: easier (difficulty -2)
        - 30+ holds: very easy (difficulty -3)
        """
        count = len(detections)

        # map to difficulty contribution (0-10 scale)
        if count < 10:
            return 8.0  # very few holds = harder
        elif count < 15:
            return 6.0
        elif count < 20:
            return 4.0
        elif count < 30:
            return 2.0
        else:
            return 0.0  # many holds = easier

    def _estimate_vertical_spacing(self, detections, image_shape):
        """
        feature 2: vertical spacing between holds

        larger spacing = harder (longer reaches needed)
        calculate using y-coordinates (height in image)
        """
        height = image_shape[0]

        # get y-coordinates of hold centers
        y_coords = sorted([
            ((bbox[1] + bbox[3]) / 2) for bbox in [d['bbox'] for d in detections]
        ])

        if len(y_coords) < 2:
            return 5.0  # unknown

        # calculate spacing between consecutive holds
        spacings = [y_coords[i+1] - y_coords[i] for i in range(len(y_coords)-1)]
        avg_spacing = np.mean(spacings)
        max_spacing = np.max(spacings)

        # normalize by image height
        avg_spacing_pct = avg_spacing / height
        max_spacing_pct = max_spacing / height

        # difficulty increases with larger spacing
        # typical: 5-15% of image height between holds
        # > 20% = very hard
        # < 5% = very easy

        difficulty_from_avg = min(10, max(0, avg_spacing_pct * 100 - 5))
        difficulty_from_max = min(10, max(0, max_spacing_pct * 100 - 10))

        return (difficulty_from_avg * 0.6 + difficulty_from_max * 0.4)

    def _estimate_vertical_linearity(self, detections):
        """
        feature 3: how aligned holds are vertically

        straight vertical line = easier (less horizontal traversal)
        deviation from vertical = harder (more technique needed)
        """

        # get (x, y) coordinates of hold centers
        holds = [
            ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            for bbox in [d['bbox'] for d in detections]
        ]

        if len(holds) < 2:
            return 5.0

        # sort by y (top to bottom)
        holds = sorted(holds, key=lambda h: h[1])

        # fit line to holds
        x_coords = np.array([h[0] for h in holds])
        y_coords = np.array([h[1] for h in holds])

        # polyfit degree 1 = straight line
        if len(holds) >= 2:
            coeffs = np.polyfit(y_coords, x_coords, 1)
            predicted_x = np.polyval(coeffs, y_coords)

            # calculate residuals (deviation from line)
            residuals = np.abs(x_coords - predicted_x)
            avg_deviation = np.mean(residuals)
            max_deviation = np.max(residuals)
        else:
            avg_deviation = 0
            max_deviation = 0

        # difficulty increases with deviation
        # < 10 px = good alignment (difficulty 0-2)
        # 10-30 px = moderate (difficulty 3-6)
        # > 30 px = poor alignment (difficulty 7-10)

        difficulty = min(10, max(0, (avg_deviation + max_deviation) / 8))

        return difficulty

    def _estimate_hold_density(self, detections, image_shape):
        """
        feature 4: hold density (crowding)

        crowded holds = harder (requires precision)
        sparse holds = easier
        """
        height, width = image_shape
        area = height * width

        # get bounding box areas
        bbox_areas = [
            (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            for bbox in [d['bbox'] for d in detections]
        ]

        total_hold_area = sum(bbox_areas)
        hold_density = total_hold_area / area  # percentage of image covered by holds

        # difficulty increases with density (harder to reach individual holds)
        # < 1% = sparse (difficulty 0-2)
        # 1-3% = normal (difficulty 2-4)
        # > 3% = crowded (difficulty 5-10)

        density_pct = hold_density * 100

        if density_pct < 1:
            return 1.0  # very sparse
        elif density_pct < 3:
            return 3.0  # normal
        elif density_pct < 5:
            return 6.0  # crowded
        else:
            return 9.0  # very crowded

    def _estimate_type_difficulty(self, detections):
        """
        feature 5: hold type difficulty

        average difficulty based on hold type distribution
        """
        # Get hold type names - try class_name field first, then map from class_id
        hold_types = []
        class_id_map = ["Crimp", "Jug", "Pinch", "Pocket", "Sloper"]

        for d in detections:
            if 'class_name' in d and d['class_name']:
                hold_types.append(d['class_name'])
            else:
                class_id = d.get('class_id', 0)
                if 0 <= class_id < len(class_id_map):
                    hold_types.append(class_id_map[class_id])
                else:
                    hold_types.append('Unknown')

        # calculate weighted average difficulty
        type_difficulties = [
            self.HOLD_TYPE_WEIGHTS.get(hold_type, 4.0)
            for hold_type in hold_types
        ]

        avg_difficulty = np.mean(type_difficulties)

        # normalize to 0-10 scale (weights are already 0-10)
        return avg_difficulty

    def get_feature_explanation(self, features):
        """generate human-readable explanation of difficulty estimate"""
        explanations = []

        hold_count = features.get('hold_count', 0)
        if hold_count > 7:
            explanations.append("⚠️ very few holds (very hard)")
        elif hold_count > 4:
            explanations.append("few holds (harder)")
        elif hold_count < 1:
            explanations.append("✅ many holds (easier)")

        spacing = features.get('vertical_spacing', 5)
        if spacing > 7:
            explanations.append("⚠️ large vertical spacing (needs long reaches)")
        elif spacing < 2:
            explanations.append("✅ small spacing (shorter reaches)")

        linearity = features.get('vertical_linearity', 5)
        if linearity > 7:
            explanations.append("⚠️ poor vertical alignment (complex route)")
        elif linearity < 2:
            explanations.append("✅ straight vertical line (direct climbing)")

        density = features.get('hold_density', 3)
        if density > 7:
            explanations.append("⚠️ crowded holds (requires precision)")
        elif density < 2:
            explanations.append("✅ sparse holds (more comfortable)")

        type_diff = features.get('type_difficulty', 4)
        if type_diff > 6:
            explanations.append("⚠️ hard holds (sloper/pinch dominant)")
        elif type_diff < 3:
            explanations.append("✅ easy holds (crimp/jug dominant)")

        return explanations


if __name__ == "__main__":
    # example usage
    estimator = DifficultyEstimator()

    # mock detections from a climbing wall image
    mock_detections = [
        {'class_id': 0, 'conf': 0.85, 'bbox': [100, 50, 150, 100]},   # Crimp
        {'class_id': 1, 'conf': 0.78, 'bbox': [200, 120, 250, 170]},  # Jug
        {'class_id': 2, 'conf': 0.72, 'bbox': [150, 200, 200, 250]},  # Pinch
        {'class_id': 4, 'conf': 0.81, 'bbox': [250, 280, 300, 330]},  # Sloper
    ]

    image_shape = (480, 640)  # height, width

    difficulty, features = estimator.estimate_from_detections(mock_detections, image_shape)

    print(f"📊 difficulty estimate: {difficulty:.1f}/10.0")
    print(f"\n📋 feature breakdown:")
    for feature, value in features.items():
        print(f"  {feature:20s}: {value:5.2f}")

    print(f"\n💡 interpretation:")
    explanations = estimator.get_feature_explanation(features)
    for exp in explanations:
        print(f"  {exp}")
