"""
实时推断脚本 - 支持摄像头和视频文件

用法:
  摄像头: python3 realtime_inference.py --camera 0
  视频文件: python3 realtime_inference.py --video /path/to/video.mp4
  图像目录: python3 realtime_inference.py --image-dir /path/to/images
"""

import cv2
import json
import argparse
import sys
from pathlib import Path
from collections import deque
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from pipeline import RouteDifficultyPipeline
from difficulty_estimator import GradeMapper


class RealtimeInference:
    """实时推断管理器"""

    def __init__(self, model_path: str = "weights/yolov8s_final/best.pt",
                 conf_threshold: float = 0.3,
                 output_dir: str = None):
        """
        初始化推断器

        Args:
            model_path: 模型路径
            conf_threshold: 置信度阈值
            output_dir: 输出目录（保存视频和结果）
        """
        print(" 初始化 RCRI 推断管道...")
        self.pipeline = RouteDifficultyPipeline(model_path, conf_threshold=conf_threshold)
        self.output_dir = Path(output_dir) if output_dir else Path("outputs")
        self.output_dir.mkdir(exist_ok=True)

        # 性能统计
        self.frame_times = deque(maxlen=30)
        self.results_history = []

    def process_frame(self, frame: np.ndarray, frame_id: int = 0) -> dict:
        """
        处理单帧

        Args:
            frame: OpenCV 图像
            frame_id: 帧序号

        Returns:
            推断结果
        """
        import time

        # 临时保存图像进行推断
        temp_path = f"/tmp/rcri_frame_{frame_id}.jpg"
        cv2.imwrite(temp_path, frame)

        start_time = time.time()
        result = self.pipeline.run(temp_path, verbose=False)
        elapsed = time.time() - start_time

        self.frame_times.append(elapsed)
        result['frame_id'] = frame_id
        result['inference_time'] = elapsed

        return result

    def draw_results(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """
        在图像上绘制推断结果

        Args:
            frame: 原始图像
            result: 推断结果

        Returns:
            标注后的图像
        """
        h, w = frame.shape[:2]
        frame_vis = frame.copy()

        if result['status'] == 'success':
            # 绘制路线信息
            routes = result.get('routes', {})
            summary = result.get('summary', {})

            # 标题
            cv2.putText(
                frame_vis,
                f"RCRI Route Analysis",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2
            )

            # 汇总信息
            summary_text = [
                f"Routes: {summary.get('num_routes', 0)}",
                f"Holds: {summary.get('total_holds', 0)}",
                f"Grade Range: {summary.get('grade_range', 'N/A')}",
                f"FPS: {1.0 / np.mean(self.frame_times) if self.frame_times else 0:.1f}"
            ]

            y_offset = 70
            for text in summary_text:
                cv2.putText(
                    frame_vis,
                    text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    1
                )
                y_offset += 30

            # 路线详细信息
            y_offset += 20
            for color, route in routes.items():
                v_grade = route.get('v_grade', 'N/A')
                num_holds = route.get('num_holds', 0)
                score = route.get('difficulty_score', 0)

                text = f"{color}: {num_holds}H, {score:.1f} ({v_grade})"
                cv2.putText(
                    frame_vis,
                    text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )
                y_offset += 25

        else:
            # 显示错误信息
            error_msg = f"Status: {result['status']}"
            cv2.putText(
                frame_vis,
                error_msg,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        return frame_vis

    def process_camera(self, camera_id: int = 0, output_video: str = None):
        """
        从摄像头实时推断

        Args:
            camera_id: 摄像头 ID
            output_video: 输出视频路径
        """
        print(f"\n📹 打开摄像头 {camera_id}...")
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f" 无法打开摄像头 {camera_id}")
            return

        # 获取视频参数
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f" 分辨率: {w}x{h}, FPS: {fps}")

        # 创建视频写入器
        if output_video:
            output_path = self.output_dir / output_video
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
            print(f"💾 输出视频: {output_path}")
        else:
            out = None

        frame_id = 0
        print(f"\n▶  开始推断... (按 'q' 退出)")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 处理帧
                result = self.process_frame(frame, frame_id)
                frame_vis = self.draw_results(frame, result)

                # 显示
                cv2.imshow("RCRI Realtime Inference", frame_vis)

                # 保存视频
                if out:
                    out.write(frame_vis)

                # 打印进度
                if frame_id % 10 == 0:
                    fps_actual = 1.0 / np.mean(self.frame_times) if self.frame_times else 0
                    print(f"  Frame {frame_id} - FPS: {fps_actual:.1f}, "
                          f"Inference: {result.get('inference_time', 0):.2f}s, "
                          f"Status: {result['status']}")

                self.results_history.append(result)
                frame_id += 1

                # 检查退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⏹  停止推断")
                    break

        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()

            print(f"\n 推断完成")
            print(f"  总帧数: {frame_id}")
            print(f"  平均 FPS: {1.0 / np.mean(self.frame_times) if self.frame_times else 0:.1f}")

            # 保存结果
            self._save_results(output_video)

    def process_video(self, video_path: str, output_video: str = None, skip_frames: int = 1):
        """
        从视频文件推断

        Args:
            video_path: 视频文件路径
            output_video: 输出视频路径
            skip_frames: 跳过 N 帧（加快处理速度）
        """
        video_path = Path(video_path)
        if not video_path.exists():
            print(f" 视频文件不存在: {video_path}")
            return

        print(f"\n🎬 打开视频: {video_path}")
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f" 无法打开视频: {video_path}")
            return

        # 获取视频参数
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f" 分辨率: {w}x{h}, FPS: {fps}, 总帧数: {total_frames}")

        # 创建视频写入器
        if output_video:
            output_path = self.output_dir / output_video
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
            print(f"💾 输出视频: {output_path}")
        else:
            out = None

        frame_id = 0
        processed_frames = 0
        print(f"\n▶  开始推断... (每 {skip_frames} 帧处理一次)")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_vis = frame.copy()

                # 每 skip_frames 帧处理一次
                if frame_id % skip_frames == 0:
                    result = self.process_frame(frame, frame_id)
                    frame_vis = self.draw_results(frame, result)
                    self.results_history.append(result)
                    processed_frames += 1

                    # 打印进度
                    if processed_frames % 10 == 0:
                        fps_actual = 1.0 / np.mean(self.frame_times) if self.frame_times else 0
                        progress = (frame_id / total_frames) * 100
                        print(f"  Frame {frame_id}/{total_frames} ({progress:.1f}%) - "
                              f"FPS: {fps_actual:.1f}, Status: {result['status']}")

                # 保存视频
                if out:
                    out.write(frame_vis)

                frame_id += 1

        finally:
            cap.release()
            if out:
                out.release()

            print(f"\n 推断完成")
            print(f"  总帧数: {total_frames}")
            print(f"  处理帧数: {processed_frames}")
            print(f"  平均 FPS: {1.0 / np.mean(self.frame_times) if self.frame_times else 0:.1f}")

            # 保存结果
            self._save_results(output_video or video_path.stem)

    def process_image_dir(self, image_dir: str, output_video: str = None, fps: int = 2):
        """
        从图像目录生成视频推断

        Args:
            image_dir: 图像目录路径
            output_video: 输出视频路径
            fps: 视频帧率
        """
        image_dir = Path(image_dir)
        if not image_dir.exists():
            print(f" 目录不存在: {image_dir}")
            return

        # 收集图像
        image_files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
        if not image_files:
            print(f" 目录中没有图像: {image_dir}")
            return

        print(f"\n🖼  从目录加载图像: {image_dir}")
        print(f" 找到 {len(image_files)} 张图像")

        # 读取第一张图像获取尺寸
        first_frame = cv2.imread(str(image_files[0]))
        h, w = first_frame.shape[:2]

        # 创建视频写入器
        if output_video:
            output_path = self.output_dir / output_video
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
            print(f"💾 输出视频: {output_path}")
        else:
            out = None

        print(f"\n▶  开始推断...")

        for frame_id, image_file in enumerate(image_files):
            frame = cv2.imread(str(image_file))
            if frame is None:
                continue

            # 调整大小
            frame = cv2.resize(frame, (w, h))

            # 处理帧
            result = self.process_frame(frame, frame_id)
            frame_vis = self.draw_results(frame, result)

            # 保存视频
            if out:
                out.write(frame_vis)

            # 打印进度
            if (frame_id + 1) % 5 == 0:
                fps_actual = 1.0 / np.mean(self.frame_times) if self.frame_times else 0
                print(f"  {frame_id + 1}/{len(image_files)} - FPS: {fps_actual:.1f}, "
                      f"Status: {result['status']}")

            self.results_history.append(result)

        if out:
            out.release()

        print(f"\n 推断完成")
        print(f"  总图像数: {len(image_files)}")
        print(f"  平均 FPS: {1.0 / np.mean(self.frame_times) if self.frame_times else 0:.1f}")

        self._save_results(output_video or "image_sequence")

    def _save_results(self, name: str):
        """保存推断结果到 JSON"""
        if not self.results_history:
            return

        results_file = self.output_dir / f"{name}_results.json"

        # 汇总统计
        summary = {
            'total_frames': len(self.results_history),
            'successful_frames': sum(1 for r in self.results_history if r['status'] == 'success'),
            'avg_inference_time': np.mean([r.get('inference_time', 0) for r in self.results_history]),
            'avg_fps': 1.0 / np.mean(self.frame_times) if self.frame_times else 0,
            'results': self.results_history[-10:],  # 保存最后 10 帧的详细结果
        }

        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f" 结果已保存: {results_file}")


def main():
    parser = argparse.ArgumentParser(
        description="RCRI 实时推断 - 支持摄像头、视频文件和图像目录"
    )
    parser.add_argument('--camera', type=int, help='摄像头 ID (e.g., 0)')
    parser.add_argument('--video', type=str, help='视频文件路径')
    parser.add_argument('--image-dir', type=str, help='图像目录路径')
    parser.add_argument('--output', type=str, help='输出视频文件名')
    parser.add_argument('--model', type=str, default='weights/yolov8s_final/best.pt', help='模型路径')
    parser.add_argument('--skip-frames', type=int, default=1, help='跳过 N 帧（用于视频）')
    parser.add_argument('--output-dir', type=str, default='outputs', help='输出目录')

    args = parser.parse_args()

    # 至少指定一个输入源
    if args.camera is None and args.video is None and args.image_dir is None:
        parser.print_help()
        print("\n例子:")
        print("  python3 realtime_inference.py --camera 0")
        print("  python3 realtime_inference.py --video input.mp4 --output result.mp4")
        print("  python3 realtime_inference.py --image-dir ./images --output video.mp4")
        return

    # 初始化推断器
    inference = RealtimeInference(
        model_path=args.model,
        output_dir=args.output_dir
    )

    # 选择输入源
    if args.camera is not None:
        inference.process_camera(
            camera_id=args.camera,
            output_video=args.output or f"camera_{args.camera}_output.mp4"
        )
    elif args.video:
        inference.process_video(
            video_path=args.video,
            output_video=args.output,
            skip_frames=args.skip_frames
        )
    elif args.image_dir:
        inference.process_image_dir(
            image_dir=args.image_dir,
            output_video=args.output or "image_sequence_output.mp4"
        )


if __name__ == "__main__":
    main()
