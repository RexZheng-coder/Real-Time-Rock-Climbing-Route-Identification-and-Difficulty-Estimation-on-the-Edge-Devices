"""
路线聚合模块 - 按颜色 + 空间距离分组把手形成路线

改进逻辑 (v2):
1. 颜色相同 (必要条件)
2. 空间距离在阈值内 (重要)
3. 握点类型一致性 (忽略，因为现实中路线多样)
"""

from typing import List, Dict, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class Route:
    """单条爬行路线"""
    color: str
    holds: List[Dict]  # 该路线的所有把手
    num_holds: int = None

    def __post_init__(self):
        if self.num_holds is None:
            self.num_holds = len(self.holds)

    @staticmethod
    def _hold_to_dict(hold):
        hold_dict = hold.to_dict() if hasattr(hold, 'to_dict') else dict(hold)
        if 'center' not in hold_dict:
            x1, y1, x2, y2 = hold_dict['bbox']
            hold_dict['center'] = [(x1 + x2) // 2, (y1 + y2) // 2]
        return hold_dict

    @staticmethod
    def _center_y(hold):
        hold_dict = Route._hold_to_dict(hold)
        return hold_dict['center'][1]

    @property
    def ordered_holds(self):
        """按攀爬方向排序：图像底部到顶部。"""
        return sorted(self.holds, key=self._center_y, reverse=True)

    @property
    def path_points(self):
        return [self._hold_to_dict(h)['center'] for h in self.ordered_holds]

    def to_dict(self):
        return {
            'color': self.color,
            'num_holds': self.num_holds,
            'holds': [self._hold_to_dict(h) for h in self.holds],
            'ordered_holds': [self._hold_to_dict(h) for h in self.ordered_holds],
            'path_points': self.path_points,
        }


class RouteAggregator:
    """
    将检测到的把手按颜色 + 空间距离分组成不同的路线

    改进的分组规则:
    1. 颜色相同 (必要条件)
    2. 水平距离在阈值内 (重要条件)
    3. 握点类型一致性 (忽略，权重接近0)

    聚类方法: 贪心聚类 + 距离检验
    """

    def __init__(self, min_holds_per_route: int = 2,
                 color_confidence_threshold: float = 0.3,
                 max_horizontal_gap: float = 0.4,
                 max_vertical_gap: float = None):
        """
        初始化路线聚合器

        Args:
            min_holds_per_route: 一条路线最少需要多少个把手
            color_confidence_threshold: 颜色置信度阈值
            max_horizontal_gap: 最大水平跨度 (相对于图像宽度)
            max_vertical_gap: 最大竖直间距 (相对于图像高度，None=不限制)
        """
        self.min_holds_per_route = min_holds_per_route
        self.color_confidence_threshold = color_confidence_threshold
        self.max_horizontal_gap = max_horizontal_gap
        self.max_vertical_gap = max_vertical_gap

    def group_by_color(self, detections: List, image_width: int = None,
                       attach_volumes: bool = True) -> Dict[str, 'Route']:
        """
        按颜色 + 空间距离分组把手成路线

        分组策略:
        1.  颜色相同 (必要条件)
        2.  水平跨度在阈值内 (重要)
        3.  握点类型一致性 (忽略，权重~1%)
        4.  Volume 作为通配特征：若颜色识别失败但靠近某条路线，则附加到该路线

        Args:
            detections: 带颜色标签的检测结果列表
                       每个检测包含: color, color_confidence, bbox, ...
            image_width: 图像宽度（用于计算相对距离）
                        如果为None，则使用bbox来估计
            attach_volumes: 是否把颜色不明的 Volume 作为通配岩点附加到附近路线
                           （Volume 通常无漆色或多色，但实战中算入路线）

        Returns:
            字典: {颜色_序号 -> Route 对象}
            例如: {'red_1': Route, 'red_2': Route, 'blue_1': Route}
        """
        def _is_volume(det):
            return getattr(det, 'class_name', '') == 'Volume'

        # 第1步: 按颜色置信度和类型过滤
        # 移除: 颜色置信度低的 / 颜色为 'unknown' 的把手
        valid_detections = [
            d for d in detections
            if (hasattr(d, 'color') and d.color != 'unknown' and
                hasattr(d, 'color_confidence') and d.color_confidence >= self.color_confidence_threshold)
        ]

        # 收集颜色识别失败的 Volume，稍后作为通配附加
        orphan_volumes = [
            d for d in detections
            if _is_volume(d) and d not in valid_detections
        ]

        if not valid_detections:
            return {}

        # 如果未提供图像宽度，从bbox估计
        if image_width is None:
            max_x = max([d.bbox[2] for d in valid_detections])
            image_width = int(max_x * 1.2)  # 保守估计

        # 第2步: 按颜色初步分组
        color_groups = {}
        for detection in valid_detections:
            color = detection.color
            if color not in color_groups:
                color_groups[color] = []
            color_groups[color].append(detection)

        # 第3步: 对每个颜色组进行空间聚类
        # 根据水平距离来判断是否属于同一条路线
        routes = {}
        color_route_counters = {}  # 每种颜色的路线计数

        for color, holds in color_groups.items():
            # 按 y 坐标从上到下排序，用于空间连续性聚类
            sorted_holds = sorted(holds, key=lambda h: (h.bbox[1] + h.bbox[3]) / 2)

            # 贪心聚类: 相同颜色的把手按水平接近性分组
            clusters = self._cluster_holds_by_vertical_continuity(
                sorted_holds, image_width
            )

            # 创建Route对象（只保留足够多的把手）
            color_route_counters[color] = 0
            for cluster in clusters:
                if len(cluster) >= self.min_holds_per_route:
                    color_route_counters[color] += 1
                    route_id = f"{color}_{color_route_counters[color]}"
                    routes[route_id] = Route(color=color, holds=cluster)

        # 第4步: 把颜色不明的 Volume 附加到所有距离够近的路线
        # （Volume 经常被多条路线共用，所以允许一个 Volume 出现在多条路线里）
        if attach_volumes and orphan_volumes and routes:
            max_dist = self.max_horizontal_gap * image_width

            def _center(det):
                x1, y1, x2, y2 = det.bbox
                return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

            def _hold_center(h):
                bbox = h.bbox if hasattr(h, 'bbox') else h['bbox']
                x1, y1, x2, y2 = bbox
                return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

            for vol in orphan_volumes:
                vc = _center(vol)
                for route in routes.values():
                    nearest = min(
                        (((vc[0] - hc[0]) ** 2 + (vc[1] - hc[1]) ** 2) ** 0.5
                         for hc in (_hold_center(h) for h in route.holds)),
                        default=float('inf'),
                    )
                    if nearest <= max_dist:
                        route.holds.append(vol)
                        route.num_holds = len(route.holds)

        return routes

    def _cluster_holds_by_vertical_continuity(self, sorted_holds: List, image_width: int) -> List[List]:
        """
        根据空间接近性将把手分组 (改进版 v2)

        改进: 使用最近邻距离而非总跨度，每个 hold 检查所有现有簇

        算法:
        - 对每个 hold，计算到所有现有簇中最近 hold 的欧氏距离
        - 如果最近距离 < 阈值，加入该簇
        - 否则启动新簇
        - 最后合并距离很近的簇

        Args:
            sorted_holds: 按 y 坐标排序的把手列表
            image_width: 图像宽度

        Returns:
            把手簇列表 (每个簇是一条路线)
        """
        if not sorted_holds:
            return []

        # 距离阈值: 使用 max_horizontal_gap * image_width 作为最大邻居距离
        max_dist = self.max_horizontal_gap * image_width

        def hold_center(h):
            return ((h.bbox[0] + h.bbox[2]) / 2, (h.bbox[1] + h.bbox[3]) / 2)

        def dist(h1, h2):
            c1, c2 = hold_center(h1), hold_center(h2)
            return ((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)**0.5

        clusters = [[sorted_holds[0]]]

        for i in range(1, len(sorted_holds)):
            current_hold = sorted_holds[i]

            # Find the closest cluster (by nearest hold in each cluster)
            best_cluster_idx = -1
            best_dist = float('inf')

            for ci, cluster in enumerate(clusters):
                for ch in cluster:
                    d = dist(current_hold, ch)
                    if d < best_dist:
                        best_dist = d
                        best_cluster_idx = ci

            if best_dist <= max_dist:
                clusters[best_cluster_idx].append(current_hold)
            else:
                clusters.append([current_hold])

        # Merge clusters that are close to each other
        merged = True
        while merged:
            merged = False
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    # Check min distance between any holds in cluster i and j
                    min_d = float('inf')
                    for hi in clusters[i]:
                        for hj in clusters[j]:
                            d = dist(hi, hj)
                            if d < min_d:
                                min_d = d
                    if min_d <= max_dist:
                        clusters[i].extend(clusters[j])
                        clusters.pop(j)
                        merged = True
                        break
                if merged:
                    break

        return clusters

    def get_route_summary(self, routes: Dict[str, 'Route']) -> Dict:
        """
        生成路线汇总信息

        Args:
            routes: 路线字典

        Returns:
            汇总信息
        """
        summary = {
            'num_routes': len(routes),
            'total_holds': sum(r.num_holds for r in routes.values()),
            'routes_by_color': {}
        }

        for color, route in routes.items():
            summary['routes_by_color'][color] = {
                'color': color,
                'num_holds': route.num_holds,
            }

        return summary

    def print_routes(self, routes: Dict[str, 'Route']):
        """打印路线信息（调试用）"""
        print("\n 路线分组结果:")
        print(f"{'颜色':<10} {'把手数':<8} {'把手类型分布'}")
        print("-" * 50)

        for color, route in routes.items():
            # 统计把手类型
            type_counts = {}
            for hold in route.holds:
                hold_type = hold.class_name if hasattr(hold, 'class_name') else hold['class_name']
                type_counts[hold_type] = type_counts.get(hold_type, 0) + 1

            type_dist = ', '.join([f"{t}:{c}" for t, c in sorted(type_counts.items())])
            print(f"{color:<10} {route.num_holds:<8} {type_dist}")


def test_route_aggregator():
    """测试改进的路线聚合器 (v2)"""
    from color_recognizer import Detection

    print("=" * 60)
    print("🧪 测试改进的路线聚合器 (颜色 + 空间距离)")
    print("=" * 60)

    # 测试用例1: 基础分组 (不同颜色 + 混合握点类型)
    print("\n 测试用例1: 基础分组")
    print("-" * 60)
    detections_1 = [
        # 红线路线 (上下对齐，握点类型多样)
        Detection(0, 'Crimp', 0.9, [50, 50, 100, 100], 'red', 0.95),
        Detection(1, 'Jug', 0.85, [40, 150, 90, 200], 'red', 0.92),    # 类型不同但相同颜色
        Detection(2, 'Pinch', 0.88, [60, 250, 110, 300], 'red', 0.89),  # 继续相同颜色

        # 蓝线路线 (空间分离)
        Detection(3, 'Crimp', 0.87, [250, 50, 300, 100], 'blue', 0.91),
        Detection(4, 'Jug', 0.84, [240, 200, 290, 250], 'blue', 0.90),

        # 绿线单个把手 (会被过滤，因为 min_holds_per_route=2)
        Detection(5, 'Sloper', 0.79, [400, 100, 450, 150], 'green', 0.85),

        # 未知颜色 (会被过滤)
        Detection(6, 'Crimp', 0.75, [500, 50, 550, 100], 'unknown', 0.2),
    ]

    aggregator = RouteAggregator(min_holds_per_route=2, max_horizontal_gap=0.4)
    routes = aggregator.group_by_color(detections_1)

    print(f" 分组结果: {len(routes)} 条路线")
    aggregator.print_routes(routes)

    summary = aggregator.get_route_summary(routes)
    print(f"\n 统计:")
    print(f"   总路线数: {summary['num_routes']}")
    print(f"   总把手数: {summary['total_holds']}")
    print(f"   按颜色: {summary['routes_by_color']}")

    # 测试用例2: 同颜色多条路线 (水平距离分离)
    print("\n\n 测试用例2: 同颜色多条路线 (水平距离分离)")
    print("-" * 60)
    print("说明: 红线路线1在左侧从y=50到y=300")
    print("      红线路线2在右侧从y=200到y=450")
    print("      它们都是红色，但水平距离远，应该分成2条路线")

    detections_2 = [
        # 红线路线1 (左侧，从上到下，y从50-300)
        Detection(0, 'Crimp', 0.9, [40, 50, 80, 100], 'red', 0.95),
        Detection(1, 'Jug', 0.85, [35, 140, 75, 190], 'red', 0.92),
        Detection(2, 'Pinch', 0.88, [45, 250, 85, 300], 'red', 0.89),

        # 蓝线路线2 (右侧，从上到下，y从350-450，不与路线1交叉)
        Detection(3, 'Crimp', 0.87, [240, 350, 280, 400], 'red', 0.90),
        Detection(4, 'Jug', 0.84, [235, 400, 275, 450], 'red', 0.88),
    ]

    aggregator_2 = RouteAggregator(min_holds_per_route=2, max_horizontal_gap=0.35)
    routes = aggregator_2.group_by_color(detections_2)
    print(f" 分组结果: {len(routes)} 条路线")
    aggregator_2.print_routes(routes)

    summary = aggregator_2.get_route_summary(routes)
    print(f"\n 统计:")
    print(f"   总路线数: {summary['num_routes']}")
    print(f"   总把手数: {summary['total_holds']}")

    return routes


if __name__ == "__main__":
    test_route_aggregator()
