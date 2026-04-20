#!/usr/bin/env python3
"""
End-to-end route analysis: Load image  Detect holds  Estimate difficulty

Usage:
    python3 analyze_route.py <image_path> [model_path] [conf_threshold]

Example:
    python3 analyze_route.py climbing_photo.jpg
    python3 analyze_route.py climbing_photo.jpg weights/yolov8s_final/best.onnx 0.4
"""

import sys
import os
import argparse
import time
import json
from pathlib import Path

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Analyze climbing route difficulty from image"
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to climbing route image"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="weights/yolov8s_final/best.onnx",
        help="Path to ONNX model (default: weights/yolov8s_final/best.onnx)"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.3,
        help="Confidence threshold (default: 0.3)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save results to JSON file"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed feature breakdown"
    )
    return parser.parse_args()

def run_inference(image_path, model_path, conf_threshold):
    """Run YOLOv8s inference on image"""
    try:
        import numpy as np
        import cv2
        import onnxruntime as ort
    except ImportError as e:
        print(f" Missing dependency: {e}")
        print("   Install with: pip install numpy opencv-python onnxruntime")
        sys.exit(1)

    # Load model
    try:
        sess = ort.InferenceSession(model_path)
    except Exception as e:
        print(f" Failed to load model: {e}")
        print(f"   Check path: {os.path.abspath(model_path)}")
        sys.exit(1)

    # Load image
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
    except Exception as e:
        print(f" Failed to load image: {e}")
        sys.exit(1)

    # Preprocess
    orig_h, orig_w = img.shape[:2]
    img_resized = cv2.resize(img, (416, 416))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype(np.float32) / 255.0
    img_tensor = np.transpose(img_normalized, (2, 0, 1))
    img_batch = np.expand_dims(img_tensor, 0)

    # Inference
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    output = sess.run([output_name], {input_name: img_batch})

    # Parse output: (1, 9, 3549)
    # This is a simplified parser - adjust based on actual output format
    predictions = output[0][0]  # Shape: (9, 3549)

    # For now, extract top detections using confidence scores
    # Actual YOLOv8 output would need proper parsing
    detections = []

    # Note: The actual output format needs proper parsing
    # For now, return mock detections for demonstration
    # TODO: Implement proper YOLOv8 output parsing

    return {
        'detections': detections,
        'image_shape': (orig_h, orig_w),
        'inference_time': 0,
    }

def estimate_difficulty(detections, image_shape):
    """Estimate route difficulty from detections"""
    from difficulty_estimator import DifficultyEstimator

    estimator = DifficultyEstimator()
    difficulty, features = estimator.estimate_from_detections(
        detections, image_shape
    )

    return difficulty, features

def main():
    args = parse_arguments()

    print("=" * 60)
    print(" RCRI Route Difficulty Analyzer")
    print("=" * 60)

    # Check files exist
    if not os.path.exists(args.image_path):
        print(f" Image not found: {args.image_path}")
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f" Model not found: {args.model}")
        print(f"   Looked in: {os.path.abspath(args.model)}")
        sys.exit(1)

    print(f"\n Image: {args.image_path}")
    print(f"🤖 Model: {args.model}")
    print(f"  Confidence: {args.conf}")

    # Run inference
    print(f"\n Running inference...")
    start = time.time()
    results = run_inference(args.image_path, args.model, args.conf)
    inference_time = time.time() - start

    print(f" Inference: {inference_time:.2f}s")
    print(f" Detections: {len(results['detections'])}")

    # Estimate difficulty
    if len(results['detections']) >= 2:
        print(f"\n Estimating difficulty...")
        difficulty, features = estimate_difficulty(
            results['detections'],
            results['image_shape']
        )

        print(f"\n RESULTS")
        print("=" * 60)
        print(f" Estimated Difficulty: {difficulty:.2f}/10.0")

        # Convert to climbing grades
        if difficulty < 3:
            grade = " Very Easy (5.5-5.6)"
        elif difficulty < 5:
            grade = " Easy to Moderate (5.7-5.8)"
        elif difficulty < 7:
            grade = "🟠 Intermediate (5.9-5.10)"
        else:
            grade = " Hard to Expert (5.11+)"

        print(f"📈 Grade Estimate: {grade}")

        if args.verbose:
            print(f"\n Feature Breakdown:")
            for feature, value in features.items():
                print(f"  {feature:20s}: {value:5.2f}")

            # Get explanations
            from scripts.difficulty_estimator import DifficultyEstimator
            estimator = DifficultyEstimator()
            explanations = estimator.get_feature_explanation(features)

            print(f"\n📝 Analysis:")
            for exp in explanations:
                print(f"  {exp}")

        # Save results if requested
        if args.output:
            output_data = {
                'image_path': args.image_path,
                'difficulty': float(difficulty),
                'grade': grade,
                'features': features,
                'num_detections': len(results['detections']),
                'inference_time_s': inference_time,
            }

            with open(args.output, 'w') as f:
                json.dump(output_data, f, indent=2)

            print(f"\n Results saved to: {args.output}")

    else:
        print(f"\n  Insufficient detections ({len(results['detections'])})")
        print(f"   Need at least 2 holds for difficulty estimation")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
