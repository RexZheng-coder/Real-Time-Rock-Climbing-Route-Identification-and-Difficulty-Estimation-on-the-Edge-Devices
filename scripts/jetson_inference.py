"""
Jetson Real-time Inference - YOLOv8 climbing hold detection

Uses ultralytics for inference (handles ONNX/TensorRT properly).
For best performance on Jetson, export model to TensorRT first:

    from ultralytics import YOLO
    model = YOLO('weights/best_class_n.pt')
    model.export(format='engine', imgsz=416, half=True, device=0)

Usage:
    python3 jetson_inference.py --source 0                    # Webcam
    python3 jetson_inference.py --source video.mp4            # Video file
    python3 jetson_inference.py --source video.mp4 --output out.mp4
    python3 jetson_inference.py --model weights/best_class_n.engine  # TensorRT
"""

import cv2
import time
import argparse
import sys
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


# Class names are inferred from the loaded model (model.names) — supports
# 1-class hold detector, 5-class classifier, or 6-class (with Volume).
CLASS_NAME_PRESETS = {
    1: ['Hold'],
    5: ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper'],
    6: ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper', 'Volume'],
}

# BGR colors for each hold type
HOLD_COLORS = {
    'Hold':   (0, 200, 0),
    'Crimp':  (0, 128, 255),
    'Jug':    (255, 128, 0),
    'Pinch':  (0, 0, 255),
    'Pocket': (0, 200, 0),
    'Sloper': (255, 0, 180),
    'Volume': (0, 200, 200),
}


class JetsonInference:
    """Jetson real-time inference engine using ultralytics YOLO"""

    def __init__(self, model_path="weights/best_class_n.pt", conf=0.25, imgsz=416,
                 enable_routes=False, colors_config="config/colors.yaml"):
        """
        Args:
            model_path: .pt, .onnx, or .engine (TensorRT) file
            conf: confidence threshold
            imgsz: input size (416 to match training)
            enable_routes: whether to run color recognition + route grouping (slower)
            colors_config: path to colors.yaml (used if enable_routes)
        """
        from ultralytics import YOLO

        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz

        # Resolve class names from the model itself (works for .pt/.onnx/.engine
        # exported by ultralytics). Fall back to a preset by count, then to cls_N.
        names_attr = getattr(self.model, 'names', None) or {}
        if isinstance(names_attr, dict):
            self.class_names = [names_attr[i] for i in sorted(names_attr)]
        else:
            self.class_names = list(names_attr)
        if not self.class_names:
            self.class_names = CLASS_NAME_PRESETS.get(5, [])
        print(f"  classes ({len(self.class_names)}): {self.class_names}")

        # Warmup
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        for _ in range(3):
            self.model(dummy, imgsz=imgsz, verbose=False)
        print("Model warmed up")

        self.enable_routes = enable_routes
        if enable_routes:
            from color_recognizer import ColorRecognizer, Detection
            from route_aggregator import RouteAggregator
            from difficulty_estimator import DifficultyEstimator, GradeMapper

            self.color_recognizer = ColorRecognizer(colors_config)
            self.route_aggregator = RouteAggregator(min_holds_per_route=3, max_horizontal_gap=0.35)
            self.difficulty_estimator = DifficultyEstimator()
            self.GradeMapper = GradeMapper
            self.Detection = Detection
            print("Route analysis enabled")

    def detect(self, frame):
        """Run detection on a single frame. Returns list of dicts."""
        results = self.model(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        detections = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls)
            name = self.class_names[cls_id] if cls_id < len(self.class_names) else f'Class_{cls_id}'
            detections.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': float(box.conf),
                'class_id': cls_id,
                'class_name': name,
            })
        return detections

    def analyze_routes(self, frame, detections):
        """Run color recognition + route grouping + difficulty estimation."""
        if not self.enable_routes or not detections:
            return []

        h, w = frame.shape[:2]
        det_objs = [
            self.Detection(d['class_id'], d['class_name'], d['confidence'], d['bbox'])
            for d in detections
        ]
        colored = self.color_recognizer.recognize(frame, det_objs)
        routes = self.route_aggregator.group_by_color(colored, image_width=w)

        results = []
        for key, rt in routes.items():
            if len(rt.holds) >= 2:
                score, _ = self.difficulty_estimator.estimate_from_detections(rt.holds, (h, w))
                grade = self.GradeMapper.score_to_grade(score)
                results.append({
                    'color': rt.color,
                    'holds': rt.num_holds,
                    'score': score,
                    'grade': grade,
                })
        return results

    def draw_frame(self, frame, detections, routes_info=None, fps=0):
        """Draw detections and overlay info."""
        vis = frame.copy()

        # Draw detection boxes
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = HOLD_COLORS.get(det['class_name'], (0, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class_name']} {det['confidence']:.0%}"
            sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.rectangle(vis, (x1, y1 - sz[1] - 5), (x1 + sz[0] + 3, y1), color, -1)
            cv2.putText(vis, label, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Top-left stats panel
        counts = Counter(d['class_name'] for d in detections)
        panel_lines = [f"FPS: {fps:.1f}  Holds: {len(detections)}"]
        for name in self.class_names:
            c = counts.get(name, 0)
            if c > 0:
                panel_lines.append(f"  {name}: {c}")
        if routes_info:
            panel_lines.append(f"Routes: {len(routes_info)}")
            for ri, rt in enumerate(routes_info):
                panel_lines.append(f"  R{ri+1} {rt['color']}: {rt['grade']} ({rt['score']:.1f})")

        panel_h = 12 + len(panel_lines) * 18
        cv2.rectangle(vis, (0, 0), (260, panel_h), (0, 0, 0), -1)
        for i, line in enumerate(panel_lines):
            cv2.putText(vis, line, (8, 18 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        return vis

    def run(self, source, output_path=None, display=True, max_frames=None):
        """Run inference on video source (camera index, video file, or stream)."""
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            print(f"Cannot open source: {source}")
            return

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Source: {source}, {w}x{h} @ {fps_in:.0f}fps")

        writer = None
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps_in, (w, h))
            print(f"Saving to: {output_path}")

        frame_count = 0
        fps_history = []
        has_display = display

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                t0 = time.time()
                detections = self.detect(frame)
                routes_info = self.analyze_routes(frame, detections) if self.enable_routes else None
                dt = time.time() - t0
                cur_fps = 1.0 / max(dt, 1e-3)
                fps_history.append(cur_fps)
                avg_fps = np.mean(fps_history[-30:])

                vis = self.draw_frame(frame, detections, routes_info, fps=avg_fps)

                if writer:
                    writer.write(vis)

                if has_display:
                    try:
                        cv2.imshow("RCRI Jetson Inference", vis)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except cv2.error:
                        has_display = False
                        print("No display available, saving to file only")

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"  Frame {frame_count}, avg FPS: {avg_fps:.1f}")

                if max_frames and frame_count >= max_frames:
                    break

        finally:
            cap.release()
            if writer:
                writer.release()
            if has_display:
                cv2.destroyAllWindows()

        if fps_history:
            print(f"\nDone. {frame_count} frames, avg FPS: {np.mean(fps_history):.1f}, "
                  f"avg latency: {1000/np.mean(fps_history):.1f}ms")


def main():
    parser = argparse.ArgumentParser(description="RCRI Jetson real-time inference")
    parser.add_argument('--source', type=str, default='0',
                        help='Camera ID (0,1,...) or video file path')
    parser.add_argument('--model', type=str, default='weights/best_6class_n.pt',
                        help='Model path (.pt, .onnx, or .engine for TensorRT)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output video path (optional)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold')
    parser.add_argument('--imgsz', type=int, default=416,
                        help='Input size')
    parser.add_argument('--routes', action='store_true',
                        help='Enable color recognition + route grouping (slower)')
    parser.add_argument('--no-display', action='store_true',
                        help='Disable display (headless)')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='Stop after N frames')

    args = parser.parse_args()

    engine = JetsonInference(
        model_path=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        enable_routes=args.routes,
    )
    engine.run(
        source=args.source,
        output_path=args.output,
        display=not args.no_display,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
