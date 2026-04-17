"""
图像水平仪 - 检测和纠正图像的倾斜角度

基于检测到的把手分布，找出主要的竖直方向
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional


class ImageLeveler:
    """
    检测图像倾斜并纠正把手坐标
    """

    def __init__(self, verbose: bool = False):
        """
        初始化水平仪

        Args:
            verbose: 是否打印调试信息
        """
        self.verbose = verbose

    def estimate_tilt(self, detections: List[Dict]) -> Tuple[float, str]:
        """
        估计图像的倾斜角度

        基于检测到的把手的竖直分布特性：
        - 爬行墙的把手应该形成相对竖直的列
        - 如果图像倾斜，把手的 x 坐标与 y 坐标的关系会显示出倾斜

        Args:
            detections: 把手检测结果列表
                每个 detection 包含: bbox [x1, y1, x2, y2]

        Returns:
            (倾斜角度, 置信度描述)
            倾斜角度: 从竖直方向的偏差（度）
                 正数 = 顺时针倾斜
                 负数 = 逆时针倾斜
                 0 = 竖直
        """

        if len(detections) < 3:
            return 0.0, "insufficient_detections"

        # 提取把手中心坐标
        centers = []
        for det in detections:
            # 兼容 Detection 对象和字典
            if isinstance(det, dict):
                bbox = det.get('bbox') or det.get('box')
            else:
                # Detection 对象
                bbox = det.bbox

            x1, y1, x2, y2 = bbox
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            centers.append((x_center, y_center))

        centers = np.array(centers)
        x_coords = centers[:, 0]
        y_coords = centers[:, 1]

        # 方法 1: 线性拟合
        # 假设把手沿着一条线排列，计算这条线与竖直线的夹角
        if len(centers) >= 2:
            # polyfit: 拟合 x = a*y + b
            # 竖直线应该有很大的斜率（x 几乎不变）
            coeffs = np.polyfit(y_coords, x_coords, 1)
            slope = coeffs[0]  # dx/dy

            # 角度: arctan(dx/dy)
            # 如果 slope ≈ 0，说明 x 基本不变，线是竖直的
            angle_rad = np.arctan(slope)
            angle_deg = np.degrees(angle_rad)

            if self.verbose:
                print(f"  📐 线性拟合: slope={slope:.4f}, angle={angle_deg:.2f}°")

            return angle_deg, "fitted"
        else:
            return 0.0, "insufficient_detections"

    def correct_detections(self, detections: List[Dict],
                          image_shape: Tuple[int, int],
                          tilt_angle: float) -> List[Dict]:
        """
        根据倾斜角度纠正把手坐标

        Args:
            detections: 原始检测结果
            image_shape: 图像大小 (height, width)
            tilt_angle: 倾斜角度（度）

        Returns:
            纠正后的检测结果
        """

        if abs(tilt_angle) < 0.5:  # 误差范围内
            return detections

        height, width = image_shape
        center_x = width / 2
        center_y = height / 2

        # 转换为弧度
        angle_rad = np.radians(-tilt_angle)  # 负号：我们要逆向旋转

        corrected = []
        for det in detections:
            # 兼容 Detection 对象和字典
            if isinstance(det, dict):
                det_copy = det.copy()
                bbox = det_copy.get('bbox') or det_copy.get('box')
                is_dict = True
            else:
                # Detection 对象
                from copy import deepcopy
                det_copy = deepcopy(det)
                bbox = det_copy.bbox
                is_dict = False

            x1, y1, x2, y2 = bbox

            # 旋转 4 个角点
            points = np.array([
                [x1, y1],
                [x2, y1],
                [x1, y2],
                [x2, y2]
            ], dtype=float)

            # 平移到中心
            points -= [center_x, center_y]

            # 旋转
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            rotation_matrix = np.array([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])
            points = points @ rotation_matrix.T

            # 平移回去
            points += [center_x, center_y]

            # 计算新的 bbox
            x_coords = points[:, 0]
            y_coords = points[:, 1]
            new_x1 = int(np.min(x_coords))
            new_y1 = int(np.min(y_coords))
            new_x2 = int(np.max(x_coords))
            new_y2 = int(np.max(y_coords))

            if is_dict:
                det_copy['bbox'] = [new_x1, new_y1, new_x2, new_y2]
            else:
                det_copy.bbox = [new_x1, new_y1, new_x2, new_y2]

            corrected.append(det_copy)

        return corrected

    def check_horizontality(self, detections: List[Dict]) -> Dict:
        """
        检查检测结果的"竖直性"

        返回一个表示水平度的指标：
        - score 接近 1.0: 图像很竖直
        - score 接近 0.0: 图像明显倾斜

        Args:
            detections: 检测结果

        Returns:
            {
                'score': float (0-1),
                'is_level': bool,
                'tilt_angle': float,
                'description': str
            }
        """

        tilt_angle, _ = self.estimate_tilt(detections)

        # 角度 → 得分
        # 0° → 1.0
        # 45° → 0.0
        score = max(0, 1.0 - abs(tilt_angle) / 45.0)

        is_level = abs(tilt_angle) < 5.0  # 5° 以内认为是水平的

        if is_level:
            description = f"✅ 图像竖直 ({tilt_angle:.1f}°)"
        elif abs(tilt_angle) < 15:
            description = f"⚠️ 轻微倾斜 ({tilt_angle:.1f}°)"
        else:
            description = f"❌ 明显倾斜 ({tilt_angle:.1f}°)"

        return {
            'score': float(score),
            'is_level': is_level,
            'tilt_angle': float(tilt_angle),
            'description': description
        }


def test_image_leveler():
    """测试水平仪"""
    from color_recognizer import Detection

    # 模拟倾斜的检测结果
    # 把手呈对角线排列 (从左上到右下)
    detections = [
        {'class_id': 0, 'class_name': 'Crimp', 'confidence': 0.9,
         'bbox': [50, 50, 100, 100]},      # 左上
        {'class_id': 1, 'class_name': 'Jug', 'confidence': 0.85,
         'bbox': [150, 120, 200, 170]},    # 中间
        {'class_id': 0, 'class_name': 'Crimp', 'confidence': 0.88,
         'bbox': [250, 190, 300, 240]},    # 右下
        {'class_id': 2, 'class_name': 'Pinch', 'confidence': 0.82,
         'bbox': [350, 260, 400, 310]},    # 更右下
    ]

    leveler = ImageLeveler(verbose=True)

    print("🧪 水平仪测试")
    print("="*50)

    # 检测倾斜
    tilt_angle, method = leveler.estimate_tilt(detections)
    print(f"\n📐 检测到的倾斜角度: {tilt_angle:.2f}°")
    print(f"   方法: {method}")

    # 检查竖直性
    levelness = leveler.check_horizontality(detections)
    print(f"\n📊 竖直性检查:")
    print(f"   {levelness['description']}")
    print(f"   得分: {levelness['score']:.2f}")

    # 纠正坐标
    image_shape = (480, 640)
    corrected = leveler.correct_detections(detections, image_shape, tilt_angle)

    print(f"\n🔧 纠正后的坐标:")
    for i, (orig, corr) in enumerate(zip(detections, corrected)):
        print(f"   {i+1}. {orig['bbox']} → {corr['bbox']}")

    # 验证纠正效果
    tilt_after = leveler.estimate_tilt(corrected)
    print(f"\n✅ 纠正后的倾斜: {tilt_after[0]:.2f}°")


if __name__ == "__main__":
    test_image_leveler()
