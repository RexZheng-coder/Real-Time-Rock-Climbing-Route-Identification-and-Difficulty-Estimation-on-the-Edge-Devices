#!/usr/bin/env python3
"""
RCRI multi-model training script
Sequentially train YOLOv8n, YOLOv8s, YOLOv8m models
"""

from pathlib import Path
from ultralytics import YOLO
import json
from datetime import datetime
import torch


def train_model(model_name, epochs, batch_size, output_dir):
    """Train a single model"""
    print("\n" + "=" * 70)
    print(f" Starting training: {model_name.upper()}")
    print("=" * 70)

    # Load pretrained model
    print(f"\n Loading {model_name} pretrained model...")
    model = YOLO(f'weights/pretrained/{model_name}.pt')

    # Device selection: Mac uses MPS, others use CUDA or CPU
    if torch.backends.mps.is_available():
        device = 'mps'
    elif torch.cuda.is_available():
        device = 0
    else:
        device = 'cpu'

    # Training parameters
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
        'augment': True,
        'mosaic': 1.0,
    }

    print(f"\n Training parameters:")
    for k, v in train_params.items():
        print(f"   {k}: {v}")

    device_name = "MPS (Mac GPU)" if device == 'mps' else ("CUDA (NVIDIA GPU)" if device == 0 else "CPU")
    print(f"   Using device: {device_name}")

    # Start training
    print(f"\n Training in progress (may take hours)...")
    print("-" * 70)

    try:
        results = model.train(**train_params)

        print("-" * 70)
        print(f"\n {model_name.upper()} training complete!")

        # Get best model path
        best_pt = Path(results.save_dir) / "weights" / "best.pt"
        print(f"    Best model: {best_pt}")

        # Export as ONNX
        print(f"\n Exporting as ONNX format...")
        model = YOLO(str(best_pt))
        onnx_path = model.export(format='onnx', imgsz=416)
        print(f"    ONNX export complete: {onnx_path}")

        return True, results, str(best_pt)

    except Exception as e:
        print(f"\n {model_name.upper()} training failed: {e}")
        return False, None, None


def save_training_info(model_name, results, pt_path, onnx_path):
    """Save training info"""
    model_dirs = {
        'yolov8n': 'weights/models/yolov8n_fast',
        'yolov8s': 'weights/models/yolov8s_balanced',
        'yolov8m': 'weights/models/yolov8m_accurate',
    }

    model_dir = Path(model_dirs.get(model_name, ""))
    if not model_dir.exists():
        return

    info_file = model_dir / "info.json"
    if info_file.exists():
        with open(info_file) as f:
            info = json.load(f)

        info['created_date'] = datetime.now().strftime("%Y-%m-%d")

        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2)

        print(f" Updated {info_file}")


def main():
    """Main function"""
    print("""

               RCRI Multi-Model Auto Training Script

    """)

    # Training configuration
    models_to_train = [
        ('yolov8n', 50, 32, 'runs/detect'),
        ('yolov8s', 100, 16, 'runs/detect'),
        ('yolov8m', 100, 8, 'runs/detect'),
    ]

    results_summary = {}

    for model_name, epochs, batch_size, output_dir in models_to_train:
        success, results, pt_path = train_model(model_name, epochs, batch_size, output_dir)

        if success:
            results_summary[model_name] = " Success"
            save_training_info(model_name, results, pt_path, None)
        else:
            results_summary[model_name] = " Failed"

    # Summary
    print("\n" + "=" * 70)
    print(" Training Summary")
    print("=" * 70)

    for model_name, status in results_summary.items():
        print(f"  {model_name}: {status}")

    print("\n Next steps:")
    print("   1. Copy trained models to weights/models/*/best.onnx")
    print("   2. Start Streamlit app")
    print("   3. Test three models inference")

    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
