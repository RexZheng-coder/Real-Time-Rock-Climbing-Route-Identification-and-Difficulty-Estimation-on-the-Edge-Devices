"""
Complete route recognition and analysis pipeline
Integrates detection, route recognition, visualization, and difficulty estimation
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

from hold_detector import HoldDetector
from route_recognizer import RouteRecognizer
from route_visualizer import RouteVisualizer
from route_difficulty import RouteDifficultyEstimator


class RoutePipeline:
    """
    Complete pipeline for route detection and analysis.

    Flow:
    1. Detect holds (ONNX model)
    2. Recognize routes by color
    3. Calculate difficulty for each route
    4. Visualize results
    """

    def __init__(
        self,
        model_path: str = "weights/models/yolov8n_fast/best.onnx",
        scale_cm_per_pixel: float = 1.0,
    ):
        """
        Initialize pipeline

        Args:
            model_path: Path to ONNX model
            scale_cm_per_pixel: Pixel to cm conversion factor
        """
        self.detector = HoldDetector(model_path)
        self.recognizer = RouteRecognizer()
        self.visualizer = RouteVisualizer()
        self.difficulty_estimator = RouteDifficultyEstimator(scale_cm_per_pixel)
        self.scale_cm_per_pixel = scale_cm_per_pixel

    def process_image(
        self,
        image_path: str,
        conf_threshold: float = 0.05,
        show_sequence: bool = True,
        show_difficulty: bool = True,
    ) -> Dict:
        """
        Process a single image end-to-end

        Args:
            image_path: Path to image file
            conf_threshold: Confidence threshold for detection
            show_sequence: Whether to show hold sequence numbers
            show_difficulty: Whether to show difficulty scores

        Returns:
            Dict with:
                - 'image': Original image
                - 'image_vis': Annotated image
                - 'detections': List of detected holds
                - 'routes': Dict of routes (color -> holds)
                - 'difficulties': Dict of route difficulties
                - 'statistics': Summary statistics
        """
        # Step 1: Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        h, w = image.shape[:2]

        # Step 2: Detect holds
        detections = self.detector.detect(image_path, conf=conf_threshold)

        # Step 3: Recognize routes
        route_data = self.recognizer.recognize_routes(image, detections)
        colored_detections = route_data['colored_detections']
        routes = route_data['routes']
        color_count = route_data['color_count']

        # Step 4: Calculate difficulty for each route
        difficulties = self.difficulty_estimator.estimate_all_routes(
            routes,
            self.scale_cm_per_pixel,
        )

        # Step 5: Visualize
        image_vis = self.visualizer.visualize_routes(
            image,
            routes,
            show_sequence=show_sequence,
            show_difficulty=show_difficulty,
            difficulty_scores={
                color: diff['difficulty'] for color, diff in difficulties.items()
            },
        )

        # Add statistics panel
        image_vis = self.visualizer.draw_statistics(
            image_vis,
            color_count,
            difficulty_scores={
                color: diff['difficulty'] for color, diff in difficulties.items()
            },
        )

        # Compile statistics
        statistics = {
            'image_size': (w, h),
            'total_holds': len(detections),
            'routes_count': len(routes),
            'holds_per_route': color_count,
            'average_difficulty': np.mean([d['difficulty'] for d in difficulties.values()])
            if difficulties
            else 0,
        }

        return {
            'image': image,
            'image_vis': image_vis,
            'detections': colored_detections,
            'routes': routes,
            'difficulties': difficulties,
            'statistics': statistics,
        }

    def process_batch(
        self,
        image_dir: str,
        conf_threshold: float = 0.05,
        output_dir: str = None,
    ) -> List[Dict]:
        """
        Process multiple images

        Args:
            image_dir: Directory containing images
            conf_threshold: Detection confidence threshold
            output_dir: Optional directory to save results

        Returns:
            List of processing results for each image
        """
        results = []
        image_dir = Path(image_dir)
        output_dir = Path(output_dir) if output_dir else None

        # Create output directory if needed
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)

        # Process each image
        for image_path in sorted(image_dir.glob('*.jpg')) + sorted(image_dir.glob('*.png')):
            try:
                print(f"Processing: {image_path.name}")
                result = self.process_image(str(image_path), conf_threshold=conf_threshold)
                results.append(result)

                # Save result if output directory specified
                if output_dir:
                    output_path = output_dir / f"{image_path.stem}_routes.jpg"
                    cv2.imwrite(str(output_path), result['image_vis'])
                    print(f"  Saved: {output_path.name}")

            except Exception as e:
                print(f"  Error: {e}")
                continue

        return results

    def print_results(self, result: Dict):
        """
        Print detailed results to console

        Args:
            result: Processing result from process_image()
        """
        print("\n" + "=" * 60)
        print("ROUTE ANALYSIS RESULTS")
        print("=" * 60)

        # Image info
        stats = result['statistics']
        print(f"\nImage: {stats['image_size'][0]}x{stats['image_size'][1]} px")
        print(f"Total holds detected: {stats['total_holds']}")
        print(f"Routes found: {stats['routes_count']}")

        # Route details
        difficulties = result['difficulties']
        if difficulties:
            print("\n" + "-" * 60)
            print("ROUTE DETAILS")
            print("-" * 60)

            route_idx = 1
            for color in sorted(difficulties.keys()):
                diff = difficulties[color]
                holds = result['routes'][color]

                print(f"\nRoute {route_idx} ({color}):")
                print(f"  Holds: {len(holds)}")
                print(f"  Types: {', '.join([h['class_name'] for h in holds])}")
                print(f"  Difficulty: {diff['difficulty']:.1f}/20 ({diff['level']})")

                # Show breakdown
                breakdown = diff['breakdown']
                print(f"  Scoring breakdown:")
                print(f"    - Base score: {breakdown['base_score']:.2f}")
                print(f"    - Type bonus: {breakdown['type_bonus']:.2f}")
                print(f"    - Distance penalty: {breakdown['distance_penalty']:.2f}")
                print(f"    - Diversity bonus: {breakdown['diversity_bonus']:.2f}")

                route_idx += 1

        # Summary
        print("\n" + "=" * 60)
        print(f"Average route difficulty: {stats['average_difficulty']:.1f}/20")
        print("=" * 60 + "\n")


def main():
    """Example usage of the pipeline"""
    # Example usage
    pipeline = RoutePipeline(
        model_path="weights/models/yolov8n_fast/best.onnx",
        scale_cm_per_pixel=1.0,
    )

    # Process single image
    # result = pipeline.process_image("test_image.jpg")
    # pipeline.print_results(result)

    # Or process batch
    # results = pipeline.process_batch("test_images/", output_dir="output/")

    print("Route Pipeline initialized. Use process_image() or process_batch() methods.")


if __name__ == '__main__':
    main()
