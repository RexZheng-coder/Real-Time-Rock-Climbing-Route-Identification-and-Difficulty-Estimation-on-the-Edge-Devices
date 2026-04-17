"""
Route difficulty estimation
Calculates difficulty score for individual routes
"""

import numpy as np
from typing import Dict, List
from math import sqrt


class RouteDifficultyEstimator:
    """
    Estimates difficulty for individual climbing routes.
    Based on hold types, count, spacing, and variety.
    """

    # Hold type difficulty weights
    TYPE_WEIGHTS = {
        'Crimp': 0.5,      # Requires grip strength - hardest
        'Sloper': 0.4,     # Requires shoulder strength
        'Pocket': 0.2,     # Requires finger strength - moderate
        'Pinch': 0.2,      # Requires grip strength - moderate
        'Jug': -0.1,       # Easy to grip - easiest
    }

    # Distance penalty (in cm, estimated from pixel distance)
    DISTANCE_PENALTY = {
        # (min_cm, max_cm): penalty
        (0, 15): 1.0,      # Tight spacing - hard
        (15, 25): 0.5,     # Medium spacing
        (25, 40): 0.2,     # Normal spacing
        (40, float('inf')): -0.2,  # Very far - easy
    }

    # Difficulty levels
    DIFFICULTY_LEVELS = {
        (0, 3): 'Very Easy',
        (3, 7): 'Easy',
        (7, 12): 'Medium',
        (12, 16): 'Hard',
        (16, 20): 'Very Hard',
    }

    def __init__(self, scale_cm_per_pixel: float = 1.0):
        """
        Initialize difficulty estimator

        Args:
            scale_cm_per_pixel: Conversion factor from pixels to centimeters
        """
        self.scale_cm_per_pixel = scale_cm_per_pixel

    def estimate_route_difficulty(
        self,
        holds: List[Dict],
        scale_cm_per_pixel: float = None,
    ) -> Dict:
        """
        Estimate difficulty for a single route

        Args:
            holds: List of holds in the route (already sorted)
            scale_cm_per_pixel: Override scale factor

        Returns:
            Dict with:
                - 'difficulty': float (0-20)
                - 'level': str (Very Easy, Easy, etc.)
                - 'breakdown': Dict with component scores
        """
        if scale_cm_per_pixel:
            self.scale_cm_per_pixel = scale_cm_per_pixel

        if not holds:
            return {
                'difficulty': 0,
                'level': 'Unknown',
                'breakdown': {},
            }

        # Calculate components
        base_score = self._calculate_base_score(holds)
        type_bonus = self._calculate_type_bonus(holds)
        distance_penalty = self._calculate_distance_penalty(holds)
        diversity_bonus = self._calculate_diversity_bonus(holds)

        # Total difficulty
        total_difficulty = base_score + type_bonus + distance_penalty + diversity_bonus

        # Clamp to 0-20 range
        total_difficulty = max(0, min(20, total_difficulty))

        # Determine level
        level = self._get_difficulty_level(total_difficulty)

        return {
            'difficulty': total_difficulty,
            'level': level,
            'breakdown': {
                'base_score': base_score,
                'type_bonus': type_bonus,
                'distance_penalty': distance_penalty,
                'diversity_bonus': diversity_bonus,
            },
        }

    def estimate_all_routes(
        self,
        routes: Dict[str, List[Dict]],
        scale_cm_per_pixel: float = None,
    ) -> Dict[str, Dict]:
        """
        Estimate difficulty for all routes

        Args:
            routes: Dict mapping color -> list of holds
            scale_cm_per_pixel: Override scale factor

        Returns:
            Dict mapping color -> difficulty dict
        """
        results = {}

        for color, holds in routes.items():
            results[color] = self.estimate_route_difficulty(holds, scale_cm_per_pixel)

        return results

    def _calculate_base_score(self, holds: List[Dict]) -> float:
        """
        Calculate base score based on number of holds

        Formula: num_holds * 0.5

        Args:
            holds: List of holds

        Returns:
            Base score (float)
        """
        return len(holds) * 0.5

    def _calculate_type_bonus(self, holds: List[Dict]) -> float:
        """
        Calculate bonus/penalty based on hold types

        Args:
            holds: List of holds with 'class_name' field

        Returns:
            Type bonus (float)
        """
        bonus = 0

        for hold in holds:
            class_name = hold.get('class_name', 'Unknown')
            bonus += self.TYPE_WEIGHTS.get(class_name, 0)

        return bonus

    def _calculate_distance_penalty(self, holds: List[Dict]) -> float:
        """
        Calculate penalty based on spacing between holds

        Args:
            holds: List of holds with 'center' field (already sorted)

        Returns:
            Distance penalty (float)
        """
        if len(holds) < 2:
            return 0

        penalty = 0

        # Calculate distances between consecutive holds
        for i in range(len(holds) - 1):
            center1 = holds[i]['center']
            center2 = holds[i + 1]['center']

            # Euclidean distance in pixels
            pixel_dist = sqrt((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2)

            # Convert to cm
            real_dist_cm = pixel_dist * self.scale_cm_per_pixel

            # Apply penalty based on distance
            for (min_cm, max_cm), penalty_value in self.DISTANCE_PENALTY.items():
                if min_cm <= real_dist_cm < max_cm:
                    penalty += penalty_value
                    break

        return penalty

    def _calculate_diversity_bonus(self, holds: List[Dict]) -> float:
        """
        Calculate bonus based on variety of hold types

        Args:
            holds: List of holds

        Returns:
            Diversity bonus (float)
        """
        hold_types = [hold.get('class_name') for hold in holds]
        unique_types = len(set(hold_types))

        # Bonus: 0.1 per unique hold type (max 0.5)
        return min(unique_types * 0.1, 0.5)

    def _get_difficulty_level(self, difficulty_score: float) -> str:
        """
        Get difficulty level name from score

        Args:
            difficulty_score: Numerical difficulty (0-20)

        Returns:
            Difficulty level name (str)
        """
        for (min_score, max_score), level_name in self.DIFFICULTY_LEVELS.items():
            if min_score <= difficulty_score < max_score:
                return level_name

        return 'Unknown'

    def format_difficulty_report(self, all_difficulties: Dict[str, Dict]) -> str:
        """
        Format difficulty scores as readable report

        Args:
            all_difficulties: Dict mapping color -> difficulty dict

        Returns:
            Formatted report (str)
        """
        report = "Route Difficulty Report\n"
        report += "=" * 50 + "\n"

        total_difficulty = 0
        route_count = 0

        for color in sorted(all_difficulties.keys()):
            diff_info = all_difficulties[color]
            difficulty = diff_info['difficulty']
            level = diff_info['level']
            breakdown = diff_info['breakdown']

            report += f"\nRoute ({color}):\n"
            report += f"  Difficulty: {difficulty:.1f}/20 ({level})\n"
            report += f"  Breakdown:\n"
            report += f"    - Base score: {breakdown['base_score']:.2f}\n"
            report += f"    - Type bonus: {breakdown['type_bonus']:.2f}\n"
            report += f"    - Distance penalty: {breakdown['distance_penalty']:.2f}\n"
            report += f"    - Diversity bonus: {breakdown['diversity_bonus']:.2f}\n"

            total_difficulty += difficulty
            route_count += 1

        if route_count > 0:
            avg_difficulty = total_difficulty / route_count
            report += "\n" + "=" * 50 + "\n"
            report += f"Average difficulty: {avg_difficulty:.1f}/20\n"

        return report


# Legacy function for compatibility
def estimate_difficulty(detections, scale_cm_per_pixel=1.0):
    """
    Legacy function for single route difficulty estimation
    (For backward compatibility with existing code)

    Args:
        detections: List of Detection objects
        scale_cm_per_pixel: Scale factor

    Returns:
        Difficulty score (float)
    """
    estimator = RouteDifficultyEstimator(scale_cm_per_pixel)

    # Convert Detection objects to dicts
    holds = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        holds.append({
            'class_name': det.class_name,
            'bbox': det.bbox,
            'center': ((x1 + x2) // 2, (y1 + y2) // 2),
        })

    # Estimate difficulty
    result = estimator.estimate_route_difficulty(holds)
    return result['difficulty']


if __name__ == '__main__':
    print("Route Difficulty Estimator Module")
    print("Calculates difficulty scores for individual routes")
