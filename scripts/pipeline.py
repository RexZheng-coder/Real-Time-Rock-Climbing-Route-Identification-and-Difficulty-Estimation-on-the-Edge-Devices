"""
端到端管道 - 完整的路线分析流程

流程:
  图像 → 把手检测 → 颜色识别 → 路线分组 → 难度估计 → 结果
"""

from typing import Dict, List, Optional
import numpy as np
from pathlib import Path
import sys

# 确保能导入同级 scripts 模块
sys.path.insert(0, str(Path(__file__).parent))

from hold_detector import HoldDetector
from color_recognizer import ColorRecognizer
from image_leveler import ImageLeveler
from route_aggregator import RouteAggregator
from difficulty_estimator import DifficultyEstimator, GradeMapper


class RouteDifficultyPipeline:
    """
    完整的爬行路线分析管道
    """

    def __init__(self, model_path: str = "weights/best.pt",
                 colors_config: str = "config/colors.yaml",
                 conf_threshold: float = 0.3):
        """
        初始化管道

        Args:
            model_path: ONNX 模型路径
            colors_config: 颜色配置文件路径
            conf_threshold: 检测置信度阈值
        """
        self.hold_detector = HoldDetector(model_path)
        self.color_recognizer = ColorRecognizer(colors_config)
        self.image_leveler = ImageLeveler(verbose=False)
        self.route_aggregator = RouteAggregator()
        self.difficulty_estimator = DifficultyEstimator()
        self.conf_threshold = conf_threshold

    def run(self, image_path: str, verbose: bool = False) -> Dict:
        """
        运行完整的分析管道

        Args:
            image_path: 图像路径
            verbose: 是否打印详细信息

        Returns:
            分析结果字典
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"🧗 RCRI 路线难度分析")
            print(f"{'='*60}")
            print(f"📸 图像: {image_path}")

        result = {
            'image_path': image_path,
            'status': 'success',
            'routes': {},
            'summary': {}
        }

        try:
            # Step 1: 把手检测
            if verbose:
                print(f"\n[Step 1/4] 检测把手...")
            detections = self.hold_detector.detect(image_path)

            if not detections:
                result['status'] = 'no_detections'
                if verbose:
                    print(f"  ⚠️  未检测到把手")
                return result

            if verbose:
                print(f"  ✅ 检测到 {len(detections)} 个把手")

            # 获取图像尺寸
            import cv2
            image = cv2.imread(image_path)
            image_shape = image.shape[:2]

            # Step 1.5: 图像水平检查
            if verbose:
                print(f"\n[Step 1.5/4] 检查图像倾斜...")
            levelness = self.image_leveler.check_horizontality(detections)
            if verbose:
                print(f"  {levelness['description']}")

            # 如果图像倾斜，纠正坐标
            if not levelness['is_level']:
                if verbose:
                    print(f"  🔧 纠正倾斜 ({levelness['tilt_angle']:.1f}°)...")
                detections = self.image_leveler.correct_detections(
                    detections, image_shape, levelness['tilt_angle']
                )

            # Step 2: 颜色识别
            if verbose:
                print(f"\n[Step 2/4] 识别颜色...")
            detections_colored = self.color_recognizer.recognize(image, detections)

            color_distribution = {}
            for d in detections_colored:
                color = d.color if d.color != 'unknown' else 'unknown'
                color_distribution[color] = color_distribution.get(color, 0) + 1

            if verbose:
                print(f"  ✅ 颜色分布: {color_distribution}")

            # Step 3: 路线分组
            if verbose:
                print(f"\n[Step 3/4] 分组路线...")
            routes = self.route_aggregator.group_by_color(detections_colored)

            if not routes:
                result['status'] = 'no_routes'
                if verbose:
                    print(f"  ⚠️  无法形成路线 (需要至少 2 个把手)")
                return result

            if verbose:
                print(f"  ✅ 形成 {len(routes)} 条路线")

            # Step 4: 难度估计
            if verbose:
                print(f"\n[Step 4/4] 估计难度...")

            for color, route in routes.items():
                if verbose:
                    print(f"  🎯 {color.upper()} 线路...")

                # 转换为字典格式
                route_dicts = [h.to_dict() for h in route.holds]

                # 估计难度
                difficulty, features = self.difficulty_estimator.estimate_from_detections(
                    route_dicts, image_shape
                )

                # 映射到 V 级
                v_grade = GradeMapper.score_to_grade(difficulty)
                grade_description = GradeMapper.get_grade_description(v_grade)

                result['routes'][color] = {
                    'color': color,
                    'num_holds': route.num_holds,
                    'difficulty_score': float(difficulty),
                    'v_grade': v_grade,
                    'grade_description': grade_description,
                    'features': {k: float(v) for k, v in features.items()},
                    'holds': route.to_dict()['holds']
                }

                if verbose:
                    print(f"    📊 难度: {difficulty:.2f}/10.0 ({v_grade} - {grade_description})")
                    explanations = self.difficulty_estimator.get_feature_explanation(features)
                    for exp in explanations:
                        print(f"    💡 {exp}")

            # 计算汇总
            result['summary'] = self._compute_summary(result['routes'])

            if verbose:
                print(f"\n{'='*60}")
                print(f"✅ 分析完成")
                print(f"{'='*60}")
                print(f"\n📋 汇总:")
                print(f"  总路线数: {result['summary']['num_routes']}")
                print(f"  总把手数: {result['summary']['total_holds']}")
                print(f"  难度范围: {result['summary']['difficulty_range']}")

        except Exception as e:
            result['status'] = 'error'
            result['error'] = str(e)
            if verbose:
                print(f"❌ 错误: {e}")

        return result

    @staticmethod
    def _compute_summary(routes: Dict) -> Dict:
        """计算分析汇总"""
        if not routes:
            return {
                'num_routes': 0,
                'total_holds': 0,
                'difficulty_range': 'N/A',
                'easiest_route': None,
                'hardest_route': None,
            }

        difficulties = [r.get('difficulty_score', r.get('difficulty', 0)) for r in routes.values()]
        total_holds = sum(r['num_holds'] for r in routes.values())

        easiest = min(routes.items(), key=lambda x: x[1].get('difficulty_score', x[1].get('difficulty', 0)))
        hardest = max(routes.items(), key=lambda x: x[1].get('difficulty_score', x[1].get('difficulty', 0)))

        return {
            'num_routes': len(routes),
            'total_holds': total_holds,
            'avg_difficulty_score': float(np.mean(difficulties)) if difficulties else 0,
            'difficulty_range': f"{min(difficulties):.1f} - {max(difficulties):.1f}" if difficulties else 'N/A',
            'grade_range': f"{easiest[1].get('v_grade', 'N/A')} - {hardest[1].get('v_grade', 'N/A')}",
            'easiest_route': {
                'color': easiest[0],
                'difficulty_score': float(easiest[1].get('difficulty_score', 0)),
                'v_grade': easiest[1].get('v_grade', 'N/A')
            },
            'hardest_route': {
                'color': hardest[0],
                'difficulty_score': float(hardest[1].get('difficulty_score', 0)),
                'v_grade': hardest[1].get('v_grade', 'N/A')
            }
        }

    def save_results(self, result: Dict, output_path: str):
        """保存结果到 JSON 文件"""
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


def test_pipeline():
    """测试管道"""
    import json

    pipeline = RouteDifficultyPipeline()

    # 使用测试数据
    test_image = "data/images/test/20231009_133237_jpg.rf.8bae0bd7a957a5b571e3a7130f0f1ce7.jpg"

    if Path(test_image).exists():
        result = pipeline.run(test_image, verbose=True)

        # 打印结果
        print("\n" + "="*60)
        print("📊 最终结果 (JSON):")
        print("="*60)
        print(json.dumps(result, indent=2, ensure_ascii=False))

        return result
    else:
        print(f"⚠️  测试图像不存在: {test_image}")
        return None


if __name__ == "__main__":
    test_pipeline()
