#!/usr/bin/env python3
"""
RCRI 多模型训练脚本
按顺序训练 YOLOv8n, YOLOv8s, YOLOv8m 模型
"""

from pathlib import Path
from ultralytics import YOLO
import json
from datetime import datetime
import torch


def train_model(model_name, epochs, batch_size, output_dir):
    """训练单个模型"""
    print("\n" + "=" * 70)
    print(f"🚀 开始训练 {model_name.upper()}")
    print("=" * 70)

    # 加载预训练模型
    print(f"\n📦 加载 {model_name} 预训练模型...")
    model = YOLO(f'{model_name}.pt')

    # 自动检测设备：GPU 优先，无 GPU 使用 CPU
    device = 0 if torch.cuda.is_available() else 'cpu'

    # 训练参数
    train_params = {
        'data': 'config/data.yaml',
        'epochs': epochs,
        'imgsz': 416,
        'batch': batch_size,
        'patience': 10,
        'device': device,
        'save': True,
        'project': output_dir,
        'name': f'train_{model_name}',
        'verbose': True,
        'augment': True,  # 强数据增强
        'mosaic': 1.0,    # 最大混合增强
    }

    print(f"\n⚙️  训练参数:")
    for k, v in train_params.items():
        print(f"   {k}: {v}")

    device_type = "GPU (CUDA)" if device != 'cpu' else "CPU"
    print(f"   💻 使用设备: {device_type}")

    # 开始训练
    print(f"\n⏳ 训练进行中（可能需要数小时）...")
    print("-" * 70)

    try:
        results = model.train(**train_params)

        print("-" * 70)
        print(f"\n✅ {model_name.upper()} 训练完成！")

        # 获取最优模型路径
        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        print(f"   📁 最优模型: {best_pt}")

        # 导出为 ONNX
        print(f"\n📤 导出为 ONNX 格式...")
        model = YOLO(str(best_pt))
        onnx_path = model.export(format='onnx', imgsz=416)
        print(f"   ✅ ONNX 导出完成: {onnx_path}")

        return True, results, str(best_pt)

    except Exception as e:
        print(f"\n❌ {model_name.upper()} 训练失败: {e}")
        return False, None, None


def save_training_info(model_name, results, pt_path, onnx_path):
    """保存训练信息"""
    info_path = Path(f"weights/models/yolov8{model_name[1]}_*") / "info.json"

    # 根据模型名称确定目录
    model_dirs = {
        'yolov8n': 'weights/models/yolov8n_fast',
        'yolov8s': 'weights/models/yolov8s_balanced',
        'yolov8m': 'weights/models/yolov8m_accurate',
    }

    model_dir = Path(model_dirs.get(model_name, ""))
    if not model_dir.exists():
        return

    # 读取现有的 info.json 并更新
    info_file = model_dir / "info.json"
    if info_file.exists():
        with open(info_file) as f:
            info = json.load(f)

        # 更新时间戳
        info['created_date'] = datetime.now().strftime("%Y-%m-%d")

        # 保存更新
        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2)

        print(f"✅ 更新了 {info_file}")


def main():
    """主函数"""
    print("""
╔════════════════════════════════════════════════════════════════════════╗
║               RCRI 多模型自动训练脚本                                   ║
╚════════════════════════════════════════════════════════════════════════╝
    """)

    # 训练配置
    models_to_train = [
        ('yolov8n', 50, 32, 'runs/detect'),   # epochs, batch_size
        ('yolov8s', 100, 16, 'runs/detect'),
        ('yolov8m', 100, 8, 'runs/detect'),
    ]

    results_summary = {}

    for model_name, epochs, batch_size, output_dir in models_to_train:
        success, results, pt_path = train_model(model_name, epochs, batch_size, output_dir)

        if success:
            results_summary[model_name] = "✅ 成功"
            save_training_info(model_name, results, pt_path, None)
        else:
            results_summary[model_name] = "❌ 失败"

    # 总结
    print("\n" + "=" * 70)
    print("📊 训练总结")
    print("=" * 70)

    for model_name, status in results_summary.items():
        print(f"  {model_name}: {status}")

    print("\n🎯 下一步:")
    print("   1. 将训练好的模型复制到 weights/models/*/best.onnx")
    print("   2. 启动 Streamlit 应用")
    print("   3. 测试三个模型的推理效果")

    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
