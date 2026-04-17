"""
完整管道集成测试 - 验证 detection → color → route → difficulty
"""

import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import RouteDifficultyPipeline


def test_pipeline_on_multiple_images(test_dir: str = "data/images/test", max_images: int = 5):
    """
    在多个测试图像上运行管道

    Args:
        test_dir: 测试图像目录
        max_images: 最多测试多少张图像
    """
    print("=" * 70)
    print("🧪 RCRI 完整管道集成测试")
    print("=" * 70)

    test_path = Path(test_dir)
    test_images = sorted(test_path.glob("*.jpg"))[:max_images]

    if not test_images:
        print(f"⚠️  未找到测试图像: {test_dir}")
        return

    print(f"\n📊 测试配置:")
    print(f"   图像目录: {test_dir}")
    print(f"   图像数量: {len(test_images)}")
    print(f"\n")

    pipeline = RouteDifficultyPipeline()
    results = []
    success_count = 0
    error_count = 0

    for i, image_path in enumerate(test_images, 1):
        print(f"[{i}/{len(test_images)}] {image_path.name}")
        print("-" * 70)

        try:
            result = pipeline.run(str(image_path), verbose=False)

            # 统计结果
            status = result.get('status')
            if status == 'success':
                num_routes = result['summary'].get('num_routes', 0)
                total_holds = result['summary'].get('total_holds', 0)
                difficulty_range = result['summary'].get('difficulty_range', 'N/A')

                print(f"  ✅ 成功")
                print(f"     - 检测到的把手: {total_holds}")
                print(f"     - 分组的路线: {num_routes}")
                print(f"     - 难度范围: {difficulty_range}")

                # 详细的路线信息
                for color, route in result['routes'].items():
                    diff = route.get('difficulty_score', route.get('difficulty', 0))
                    v_grade = route.get('v_grade', 'N/A')
                    print(f"       • {color}: {route['num_holds']} 把手，难度 {diff:.1f}/10 ({v_grade})")

                success_count += 1
            elif status == 'no_detections':
                print(f"  ⚠️  未检测到把手")
                error_count += 1
            elif status == 'no_routes':
                print(f"  ⚠️  无法形成路线 (需要至少 2 个把手)")
                error_count += 1
            else:
                print(f"  ❌ 错误: {result.get('error', 'Unknown error')}")
                error_count += 1

            results.append({
                'image': image_path.name,
                'status': status,
                'result': result
            })

        except Exception as e:
            print(f"  ❌ 异常: {e}")
            error_count += 1

        print()

    # 汇总报告
    print("=" * 70)
    print("📋 集成测试汇总")
    print("=" * 70)
    print(f"总测试数: {len(test_images)}")
    print(f"  ✅ 成功: {success_count}")
    print(f"  ❌ 失败: {error_count}")
    print(f"  成功率: {success_count / len(test_images) * 100:.1f}%")

    # 统计成功的结果
    if success_count > 0:
        print(f"\n📊 成功案例统计:")
        all_num_routes = []
        all_num_holds = []

        for r in results:
            if r['status'] == 'success':
                summary = r['result'].get('summary', {})
                num_routes = summary.get('num_routes', 0)
                num_holds = summary.get('total_holds', 0)
                all_num_routes.append(num_routes)
                all_num_holds.append(num_holds)

        if all_num_routes:
            import statistics
            print(f"  路线数:")
            print(f"    - 平均: {statistics.mean(all_num_routes):.1f}")
            print(f"    - 范围: {min(all_num_routes)} - {max(all_num_routes)}")

        if all_num_holds:
            print(f"  把手数:")
            print(f"    - 平均: {statistics.mean(all_num_holds):.1f}")
            print(f"    - 范围: {min(all_num_holds)} - {max(all_num_holds)}")

    print(f"\n✅ 集成测试完成")
    print("=" * 70)

    return results


def validate_pipeline_output(result: dict) -> dict:
    """
    验证管道输出的有效性

    Args:
        result: 管道输出结果

    Returns:
        验证报告字典
    """
    report = {
        'valid': True,
        'issues': []
    }

    # 检查必需字段
    required_fields = ['image_path', 'status', 'routes', 'summary']
    for field in required_fields:
        if field not in result:
            report['valid'] = False
            report['issues'].append(f"缺少字段: {field}")

    # 检查状态
    if result.get('status') == 'success':
        # 验证路线数据
        routes = result.get('routes', {})
        if routes:
            for color, route in routes.items():
                # 检查路线字段
                required_route_fields = ['color', 'num_holds', 'difficulty_score', 'v_grade', 'features', 'holds']
                for field in required_route_fields:
                    if field not in route:
                        report['issues'].append(f"路线 {color} 缺少字段: {field}")

                # 检查难度范围
                difficulty = route.get('difficulty_score')
                if difficulty and not (0 <= difficulty <= 10):
                    report['issues'].append(f"路线 {color} 难度超出范围: {difficulty}")

                # 检查 V 级有效性
                v_grade = route.get('v_grade')
                valid_grades = ['V0', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10']
                if v_grade and v_grade not in valid_grades:
                    report['issues'].append(f"路线 {color} V级无效: {v_grade}")

        # 验证汇总数据
        summary = result.get('summary', {})
        required_summary_fields = ['num_routes', 'total_holds']
        for field in required_summary_fields:
            if field not in summary:
                report['issues'].append(f"汇总缺少字段: {field}")

    if report['issues']:
        report['valid'] = False

    return report


if __name__ == "__main__":
    results = test_pipeline_on_multiple_images(max_images=5)

    # 验证输出
    print("\n" + "=" * 70)
    print("🔍 输出验证")
    print("=" * 70)

    for r in results:
        if r['status'] == 'success':
            validation = validate_pipeline_output(r['result'])
            status = "✅" if validation['valid'] else "❌"
            print(f"{status} {r['image']}")
            if not validation['valid']:
                for issue in validation['issues']:
                    print(f"   - {issue}")
