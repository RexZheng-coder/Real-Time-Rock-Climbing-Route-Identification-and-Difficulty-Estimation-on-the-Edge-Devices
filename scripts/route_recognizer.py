"""
Route recognition by color clustering
Identifies climbing routes based on hold colors
"""

import cv2
import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict


class RouteRecognizer:
    """
    Recognizes climbing routes by grouping holds of the same color.
    Uses HSV color thresholding to identify route colors.
    """

    # HSV color ranges for climbing hold colors
    # Format: (color_name, lower_hsv, upper_hsv)
    COLOR_RANGES = {
        'Red': (np.array([0, 100, 100]), np.array([10, 255, 255])),
        'Red2': (np.array([170, 100, 100]), np.array([180, 255, 255])),
        'Blue': (np.array([100, 100, 100]), np.array([130, 255, 255])),
        'Green': (np.array([40, 100, 100]), np.array([80, 255, 255])),
        'Yellow': (np.array([20, 100, 100]), np.array([40, 255, 255])),
        'Orange': (np.array([10, 100, 100]), np.array([25, 255, 255])),
        'Purple': (np.array([130, 100, 100]), np.array([160, 255, 255])),
        'Black': (np.array([0, 0, 0]), np.array([180, 255, 50])),
        'White': (np.array([0, 0, 200]), np.array([180, 30, 255])),
    }

    # Consolidated colors (combining Red and Red2)
    COLOR_CONSOLIDATION = {
        'Red2': 'Red',
    }

    def __init__(self):
        """Initialize route recognizer"""
        self.colors_to_use = list(self.COLOR_RANGES.keys())

    def detect_hold_colors(self, image: np.ndarray, detections: List) -> List[Dict]:
        """
        Detect the color of each hold bounding box

        Args:
            image: Input image (BGR)
            detections: List of Detection objects with bbox

        Returns:
            List of dicts with detection info + detected color
        """
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        result_detections = []

        for det in detections:
            x1, y1, x2, y2 = det.bbox

            # Ensure coordinates are valid
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

            # Extract ROI
            roi_hsv = hsv_image[y1:y2, x1:x2]

            if roi_hsv.size == 0:
                continue

            # Detect dominant color
            detected_color = self._find_dominant_color(roi_hsv)

            # Create detection dict
            detection_dict = {
                'class_name': det.class_name,
                'confidence': det.confidence,
                'bbox': det.bbox,
                'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                'color': detected_color,
            }
            result_detections.append(detection_dict)

        return result_detections

    def _find_dominant_color(self, roi_hsv: np.ndarray) -> str:
        """
        Find the dominant color in an HSV ROI

        Args:
            roi_hsv: HSV image region

        Returns:
            Color name (str)
        """
        max_matches = 0
        detected_color = 'Unknown'

        for color_name, (lower, upper) in self.COLOR_RANGES.items():
            # Handle red (two ranges)
            if color_name == 'Red2':
                mask = cv2.inRange(roi_hsv, lower, upper)
            else:
                mask = cv2.inRange(roi_hsv, lower, upper)

            matches = cv2.countNonZero(mask)

            if matches > max_matches:
                max_matches = matches
                detected_color = color_name

        # Consolidate colors
        if detected_color in self.COLOR_CONSOLIDATION:
            detected_color = self.COLOR_CONSOLIDATION[detected_color]

        return detected_color

    def group_holds_by_color(self, detections: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Group detected holds by color to identify routes

        Args:
            detections: List of detection dicts with color info

        Returns:
            Dict mapping color -> list of detections for that color
        """
        routes = defaultdict(list)

        for det in detections:
            color = det['color']
            routes[color].append(det)

        return dict(routes)

    def sort_route_holds(self, holds: List[Dict], sort_by: str = 'y') -> List[Dict]:
        """
        Sort holds in a route from start to finish

        Args:
            holds: List of holds in the same route/color
            sort_by: Sort criterion ('y' = bottom to top, 'x' = left to right)

        Returns:
            Sorted list of holds
        """
        if sort_by == 'y':
            # Sort by Y coordinate (descending - bottom to top)
            return sorted(holds, key=lambda h: -h['center'][1])
        elif sort_by == 'x':
            # Sort by X coordinate (left to right)
            return sorted(holds, key=lambda h: h['center'][0])
        else:
            return holds

    def recognize_routes(self, image: np.ndarray, detections: List) -> Dict:
        """
        Complete route recognition pipeline

        Args:
            image: Input image (BGR)
            detections: List of Detection objects

        Returns:
            Dict with:
                - 'routes': Dict[color -> sorted holds]
                - 'colored_detections': List of detections with color info
                - 'color_count': Dict with color statistics
        """
        # Step 1: Detect hold colors
        colored_detections = self.detect_hold_colors(image, detections)

        # Step 2: Group holds by color
        routes = self.group_holds_by_color(colored_detections)

        # Step 3: Sort holds in each route
        for color in routes:
            routes[color] = self.sort_route_holds(routes[color], sort_by='y')

        # Step 4: Count holds per color
        color_count = {color: len(holds) for color, holds in routes.items()}

        return {
            'routes': routes,
            'colored_detections': colored_detections,
            'color_count': color_count,
        }


def test_route_recognition():
    """Test route recognition on a sample image"""
    import sys
    from pathlib import Path

    # Test with a sample image
    test_image_path = Path("test_image.jpg")
    if not test_image_path.exists():
        print("No test image found. Skipping test.")
        return

    image = cv2.imread(str(test_image_path))
    recognizer = RouteRecognizer()

    print("Route Recognizer Test")
    print("=" * 50)
    print(f"Loaded image: {test_image_path}")
    print(f"Available colors: {list(recognizer.COLOR_RANGES.keys())}")
    print("=" * 50)


if __name__ == '__main__':
    test_route_recognition()
