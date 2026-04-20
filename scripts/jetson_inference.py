"""
Jetson 专用推理脚本 - 使用 ONNX 直接推理，无需 ultralytics

用法:
  python3 jetson_inference.py --camera 0
  python3 jetson_inference.py --video input.mp4
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from color_recognizer import ColorRecognizer
from image_leveler import ImageLeveler
from route_aggregator import RouteAggregator
from difficulty_estimator import DifficultyEstimator, GradeMapper


class JetsonInference:
    """Jetson 轻量级推理引擎"""

    def __init__(self, onnx_model_path: str = "weights/yolov8s_final/best.onnx"):
        """
        初始化推理引擎

        Args:
            onnx_model_path: ONNX 模型路径
        """
        print(" 初始化 RCRI Jetson 推理引擎...")

        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(onnx_model_path)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
            print(f" ONNX 模型加载成功: {onnx_model_path}")
        except Exception as e:
            print(f" 错误: {e}")
            sys.exit(1)

        self.color_recognizer = ColorRecognizer()
        self.image_leveler = ImageLeveler(verbose=False)
        self.route_aggregator = RouteAggregator()
        self.difficulty_estimator = DifficultyEstimator()

    def detect_holds(self, image_path: str, conf_threshold: float = 0.3):
        """
        使用 ONNX 模型检测把手

        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值

        Returns:
            Detection 对象列表
        """
        from color_recognizer import Detection
        import cv2

        image = cv2.imread(image_path)
        if image is None:
            return []

        # 预处理
        input_size = 416
        image_resized = cv2.resize(image, (input_size, input_size))
        image_normalized = image_resized.astype(np.float32) / 255.0
        image_chw = np.transpose(image_normalized, (2, 0, 1))
        image_batch = np.expand_dims(image_chw, axis=0)

        # 推理
        try:
            outputs = self.session.run(self.output_names, {self.input_name: image_batch})
            predictions = outputs[0][0]  # [N, 85]
        except Exception as e:
            print(f" 推理失败: {e}")
            return []

        # 解析预测
        h_orig, w_orig = image.shape[:2]
        scale_x = w_orig / input_size
        scale_y = h_orig / input_size

        class_names = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']
        detections = []

        for pred in predictions:
            objectness = pred[4]
            if objectness < conf_threshold:
                continue

            class_probs = pred[5:]
            if len(class_probs) == 0:
                continue
            class_id = int(np.argmax(class_probs))
            class_conf = float(class_probs[class_id])

            if class_conf < conf_threshold:
                continue

            # 获取边界框 - 可能需要缩放
            x_center, y_center, w, h = pred[:4]

            # 如果坐标在 0-416 范围内，需要缩放到原始尺寸
            if max(x_center, y_center, w, h) < 500:
                x_center *= scale_x
                y_center *= scale_y
                w *= scale_x
                h *= scale_y

            x1 = int((x_center - w/2))
            y1 = int((y_center - h/2))
            x2 = int((x_center + w/2))
            y2 = int((y_center + h/2))

            # 确保在图像范围内
            x1 = max(0, min(x1, w_orig))
            y1 = max(0, min(y1, h_orig))
            x2 = max(0, min(x2, w_orig))
            y2 = max(0, min(y2, h_orig))

            detection = Detection(
                class_id=class_id,
                class_name=class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}",
                confidence=float(objectness * class_conf),
                bbox=[x1, y1, x2, y2]
            )
            detections.append(detection)

        return detections

    def process_frame(self, frame: np.ndarray) -> dict:
        """处理单帧图像"""
        import cv2

        # 临时保存
        temp_path = "/tmp/rcri_frame.jpg"
        cv2.imwrite(temp_path, frame)

        # 检测把手
        detections = self.detect_holds(temp_path)
        if not detections:
            return {'status': 'no_detections', 'routes': {}, 'summary': {}}

        # 图像倾斜检查
        levelness = self.image_leveler.check_horizontality(detections)
        if not levelness['is_level']:
            detections = self.image_leveler.correct_detections(
                detections, frame.shape[:2], levelness['tilt_angle']
            )

        # 颜色识别
        detections_colored = self.color_recognizer.recognize(frame, detections)

        # 路线分组
        routes = self.route_aggregator.group_by_color(detections_colored)

        if not routes:
            return {'status': 'no_routes', 'routes': {}, 'summary': {}}

        # 难度估计
        result = {
            'status': 'success',
            'routes': {},
            'summary': {}
        }

        for color, route in routes.items():
            route_dicts = [h.to_dict() for h in route.holds]
            difficulty, features = self.difficulty_estimator.estimate_from_detections(
                route_dicts, frame.shape
            )

            v_grade = GradeMapper.score_to_grade(difficulty)
            result['routes'][color] = {
                'color': color,
                'num_holds': route.num_holds,
                'difficulty_score': float(difficulty),
                'v_grade': v_grade,
            }

        # 汇总
        if result['routes']:
            difficulties = [r['difficulty_score'] for r in result['routes'].values()]
            result['summary'] = {
                'num_routes': len(result['routes']),
                'total_holds': sum(r['num_holds'] for r in result['routes'].values()),
                'grade_range': f"{min([r['v_grade'] for r in result['routes'].values()])} - {max([r['v_grade'] for r in result['routes'].values()])}",
                'avg_difficulty': float(np.mean(difficulties))
            }

        return result

    def draw_results(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """在图像上绘制结果"""
        import cv2

        frame_vis = frame.copy()
        h, w = frame.shape[:2]

        if result['status'] == 'success':
            # 绘制标题
            cv2.putText(
                frame_vis,
                "RCRI Route Analysis",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # 绘制汇总信息
            summary = result['summary']
            y_offset = 70
            info_list = [
                f"Routes: {summary.get('num_routes', 0)}",
                f"Holds: {summary.get('total_holds', 0)}",
                f"Grade: {summary.get('grade_range', 'N/A')}",
            ]

            for text in info_list:
                cv2.putText(
                    frame_vis, text, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1
                )
                y_offset += 25

            # 绘制路线信息
            y_offset += 10
            for color, route in result['routes'].items():
                text = f"{color}: {route['num_holds']}H, {route['difficulty_score']:.1f} ({route['v_grade']})"
                cv2.putText(
                    frame_vis, text, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
                )
                y_offset += 20

        else:
            cv2.putText(
                frame_vis,
                f"Status: {result['status']}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        return frame_vis

    def run_camera(self, camera_id: int = 0, output_path: str = None):
        """运行摄像头实时推理"""
        import cv2
        import os

        print(f"\n打开摄像头 {camera_id}...")
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"无法打开摄像头")
            return

        print(f"摄像头已打开\n")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 创建视频写入器（如果需要保存）
        writer = None
        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        has_display = True

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 处理帧
            result = self.process_frame(frame)
            frame_vis = self.draw_results(frame, result)

            # 保存到视频
            if writer:
                writer.write(frame_vis)

            # 尝试显示（如果有display）
            if has_display:
                try:
                    cv2.imshow("RCRI Jetson Inference", frame_vis)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                except cv2.error:
                    has_display = False
                    print("无图形界面，仅保存结果到文件")

            frame_count += 1
            if frame_count % 10 == 0:
                print(f"已处理 {frame_count} 帧")

        cap.release()
        if writer:
            writer.release()
            print(f"视频已保存: {output_path}")
        if has_display:
            cv2.destroyAllWindows()
        print(f"推理完成，共处理 {frame_count} 帧")


def main():
    parser = argparse.ArgumentParser(description="Jetson 实时推理")
    parser.add_argument('--camera', type=int, default=0, help='摄像头 ID')
    parser.add_argument('--model', type=str, default='weights/yolov8s_final/best.onnx', help='ONNX 模型路径')
    parser.add_argument('--output', type=str, default='outputs/camera_output.mp4', help='输出视频路径')

    args = parser.parse_args()

    inference = JetsonInference(args.model)
    inference.run_camera(args.camera, output_path=args.output)


if __name__ == "__main__":
    main()
