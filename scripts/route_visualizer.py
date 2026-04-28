"""
Route visualization
Draws climbing routes on images with color coding and sequence numbers
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple


class RouteVisualizer:
    """
    Visualizes climbing routes on images.
    Draws boxes, route numbers, colors, and connection lines.
    """

    # Color palette for route visualization (BGR format)
    ROUTE_COLORS = {
        'red': (0, 0, 255),
        'blue': (255, 0, 0),
        'green': (0, 255, 0),
        'yellow': (0, 255, 255),
        'orange': (0, 165, 255),
        'purple': (255, 0, 255),
        'cyan': (255, 255, 0),
        'black': (100, 100, 100),
        'white': (255, 255, 255),
        'unknown': (128, 128, 128),
    }

    # Alternative colors for routes (if needed)
    BRIGHT_COLORS = [
        (255, 0, 0),    # Red
        (0, 0, 255),    # Blue
        (0, 255, 0),    # Green
        (0, 255, 255),  # Yellow
        (255, 0, 255),  # Magenta
        (255, 165, 0),  # Orange
    ]

    def __init__(self, line_thickness: int = 4, font_scale: float = 0.6,
                 font_thickness: int = 2):
        """Initialize route visualizer.

        Args:
            line_thickness: stroke width (px) for route bbox + connection lines.
                Pass a larger value for high-res images so lines remain visible
                after streamlit's downscale.
        """
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.line_thickness = max(1, int(line_thickness))

    def visualize_routes(
        self,
        image: np.ndarray,
        routes: Dict[str, List[Dict]],
        show_sequence: bool = True,
        show_difficulty: bool = False,
        difficulty_scores: Dict[str, float] = None,
    ) -> np.ndarray:
        """
        Draw all routes on the image

        Args:
            image: Input image (BGR)
            routes: Dict mapping color -> list of holds
            show_sequence: Whether to show hold sequence numbers
            show_difficulty: Whether to show difficulty scores
            difficulty_scores: Dict mapping color -> difficulty score

        Returns:
            Annotated image
        """
        image_vis = image.copy()

        normalized_routes = self._normalize_routes(routes)
        route_colors = self._assign_route_colors(normalized_routes)

        # Draw each route
        route_idx = 1
        for color_name, holds in sorted(normalized_routes.items()):
            if not holds:
                continue

            # Get visualization color
            vis_color = route_colors.get(color_name, (128, 128, 128))

            # Draw holds in sequence
            for seq_idx, hold in enumerate(holds):
                image_vis = self._draw_hold_box(
                    image_vis,
                    hold,
                    vis_color,
                    route_number=route_idx,
                    sequence_number=seq_idx + 1 if show_sequence else None,
                )

            # Draw connection lines between holds
            image_vis = self._draw_route_path(image_vis, holds, vis_color)

            # Draw route label with difficulty
            if holds:
                first_hold = holds[0]
                label = f"Route {route_idx}"
                if show_difficulty and difficulty_scores and color_name in difficulty_scores:
                    score = difficulty_scores[color_name]
                    label += f" ({score:.1f}/20)"

                image_vis = self._draw_route_label(
                    image_vis, first_hold, label, vis_color
                )

            route_idx += 1

        return image_vis

    def _assign_route_colors(self, routes: Dict) -> Dict[str, Tuple]:
        """
        Assign BGR colors for visualization to each route

        Args:
            routes: Dict mapping color_name -> holds

        Returns:
            Dict mapping color_name -> BGR tuple for visualization
        """
        route_colors = {}

        for color_name in routes.keys():
            normalized_name = str(color_name).lower().split('_')[0]
            # Use predefined colors if available
            if normalized_name in self.ROUTE_COLORS:
                route_colors[color_name] = self.ROUTE_COLORS[normalized_name]
            else:
                # Use bright colors for unknown routes
                idx = len(route_colors) % len(self.BRIGHT_COLORS)
                route_colors[color_name] = self.BRIGHT_COLORS[idx]

        return route_colors

    @staticmethod
    def _normalize_routes(routes: Dict) -> Dict[str, List[Dict]]:
        """
        Accept Route objects, lists of Detection objects, or lists of dicts.
        Return a visualization-ready mapping with `bbox`, `center`, and labels.
        """
        normalized = {}
        for route_id, route_value in routes.items():
            if hasattr(route_value, 'to_dict'):
                route_dict = route_value.to_dict()
                color_name = route_id
                holds = route_dict.get('ordered_holds') or route_dict.get('holds', [])
            else:
                color_name = route_id
                holds = route_value

            normalized[color_name] = [
                RouteVisualizer._normalize_hold(hold) for hold in holds
            ]

        return normalized

    @staticmethod
    def _normalize_hold(hold) -> Dict:
        if hasattr(hold, 'to_dict'):
            hold = hold.to_dict()
        else:
            hold = dict(hold)

        if 'center' not in hold:
            x1, y1, x2, y2 = hold['bbox']
            hold['center'] = [(x1 + x2) // 2, (y1 + y2) // 2]

        hold.setdefault('class_name', 'Hold')
        return hold

    def _draw_hold_box(
        self,
        image: np.ndarray,
        hold: Dict,
        color: Tuple,
        route_number: int = None,
        sequence_number: int = None,
    ) -> np.ndarray:
        """
        Draw a single hold bounding box

        Args:
            image: Image to draw on
            hold: Hold detection dict
            color: BGR color for drawing
            route_number: Route number (optional)
            sequence_number: Sequence number in route (optional)

        Returns:
            Modified image
        """
        x1, y1, x2, y2 = hold['bbox']

        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), color, self.line_thickness)

        # Draw hold type label
        label = f"{hold['class_name']}"
        label_size = cv2.getTextSize(label, self.font, self.font_scale, self.font_thickness)[0]

        # Draw label background
        cv2.rectangle(
            image,
            (x1, y1 - label_size[1] - 8),
            (x1 + label_size[0] + 4, y1),
            color,
            -1,
        )

        # Draw label text
        cv2.putText(
            image,
            label,
            (x1 + 2, y1 - 5),
            self.font,
            self.font_scale,
            (255, 255, 255),
            self.font_thickness,
        )

        # Draw sequence number if provided
        if sequence_number is not None:
            seq_label = str(sequence_number)
            seq_pos = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.putText(
                image,
                seq_label,
                seq_pos,
                self.font,
                1.0,
                (255, 255, 255),
                2,
            )

        return image

    def _draw_route_path(
        self,
        image: np.ndarray,
        holds: List[Dict],
        color: Tuple,
    ) -> np.ndarray:
        """
        Draw lines connecting holds in a route

        Args:
            image: Image to draw on
            holds: List of holds in sequence
            color: BGR color for drawing

        Returns:
            Modified image
        """
        if len(holds) < 2:
            return image

        # Draw lines between consecutive holds
        for i in range(len(holds) - 1):
            center1 = holds[i]['center']
            center2 = holds[i + 1]['center']

            cv2.line(image, center1, center2, color, self.line_thickness, cv2.LINE_AA)

            # Draw arrow to show direction (scale arrow with line thickness)
            self._draw_arrow(image, center1, center2, color,
                             thickness=max(1, self.line_thickness - 1))

        return image

    def _draw_arrow(
        self,
        image: np.ndarray,
        start: Tuple[int, int],
        end: Tuple[int, int],
        color: Tuple,
        thickness: int = 1,
    ):
        """
        Draw an arrow from start to end point

        Args:
            image: Image to draw on
            start: Starting point (x, y)
            end: Ending point (x, y)
            color: BGR color
            thickness: Line thickness
        """
        # Calculate arrow direction
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = np.sqrt(dx ** 2 + dy ** 2)

        if length == 0:
            return

        # Normalize direction
        dx = dx / length * 10
        dy = dy / length * 10

        # Arrow tip
        arrow_tip = end

        # Arrow base points (scale with line thickness so big lines get big arrowheads)
        angle = np.arctan2(dy, dx)
        arrow_size = max(8, self.line_thickness * 3)

        p1 = (
            int(arrow_tip[0] - arrow_size * np.cos(angle - np.pi / 6)),
            int(arrow_tip[1] - arrow_size * np.sin(angle - np.pi / 6)),
        )
        p2 = (
            int(arrow_tip[0] - arrow_size * np.cos(angle + np.pi / 6)),
            int(arrow_tip[1] - arrow_size * np.sin(angle + np.pi / 6)),
        )

        # Draw arrow head
        cv2.line(image, arrow_tip, p1, color, thickness)
        cv2.line(image, arrow_tip, p2, color, thickness)

    def _draw_route_label(
        self,
        image: np.ndarray,
        reference_hold: Dict,
        label: str,
        color: Tuple,
    ) -> np.ndarray:
        """
        Draw route label at the top of first hold

        Args:
            image: Image to draw on
            reference_hold: Reference hold for label position
            label: Text to display
            color: BGR color

        Returns:
            Modified image
        """
        x1, y1, x2, y2 = reference_hold['bbox']

        # Label position (above the first hold)
        label_pos = (x1, max(20, y1 - 10))

        label_size = cv2.getTextSize(label, self.font, self.font_scale, self.font_thickness)[0]

        # Draw background
        cv2.rectangle(
            image,
            (label_pos[0], label_pos[1] - label_size[1] - 4),
            (label_pos[0] + label_size[0] + 4, label_pos[1] + 4),
            color,
            -1,
        )

        # Draw text
        cv2.putText(
            image,
            label,
            label_pos,
            self.font,
            self.font_scale,
            (255, 255, 255),
            self.font_thickness,
        )

        return image

    def draw_statistics(
        self,
        image: np.ndarray,
        color_count: Dict[str, int],
        difficulty_scores: Dict[str, float] = None,
    ) -> np.ndarray:
        """
        Draw statistics panel on the image

        Args:
            image: Image to draw on
            color_count: Dict of color -> count
            difficulty_scores: Dict of color -> difficulty

        Returns:
            Modified image
        """
        image_vis = image.copy()

        # Create statistics text
        stats_text = f"Routes detected: {len(color_count)}\n"
        stats_text += f"Total holds: {sum(color_count.values())}\n"

        if difficulty_scores:
            avg_difficulty = np.mean(list(difficulty_scores.values()))
            stats_text += f"Avg difficulty: {avg_difficulty:.1f}/20"

        # Draw stats panel
        text_lines = stats_text.split('\n')
        y_offset = 30

        for line in text_lines:
            cv2.putText(
                image_vis,
                line,
                (10, y_offset),
                self.font,
                self.font_scale,
                (0, 255, 0),
                self.font_thickness,
            )
            y_offset += 25

        return image_vis


if __name__ == '__main__':
    print("Route Visualizer Module")
    print("Use this module to visualize climbing routes on images")
