# RCRI 多模型管理方案

## 📁 目录结构

```
weights/
├── best.pt (原始 YOLOv8s - 不删除作为baseline)
├── best.onnx (ONNX格式 - 生产用)
│
├── models/
│   ├── yolov8n_fast/
│   │   ├── best.pt (YOLOv8n - 快速版)
│   │   ├── best.onnx
│   │   ├── info.json
│   │   └── README.md
│   │
│   ├── yolov8s_balanced/
│   │   ├── best.pt (YOLOv8s - 平衡版，改进训练)
│   │   ├── best.onnx
│   │   ├── info.json
│   │   └── README.md
│   │
│   └── yolov8m_accurate/
│       ├── best.pt (YOLOv8m - 精度优先)
│       ├── best.onnx
│       ├── info.json
│       └── README.md
```

## 🔧 模型配置信息 (info.json)

每个模型文件夹中保存 `info.json`:

```json
{
  "model_name": "yolov8s_balanced",
  "model_type": "YOLOv8s",
  "version": "v1.0",
  "created_date": "2026-04-16",
  "training_epochs": 100,
  "training_batch": 16,
  "learning_rate": 0.001,
  "data_augmentation": true,
  "training_time_hours": 4.5,
  "metrics": {
    "mAP50": 0.65,
    "mAP75": 0.52,
    "precision": 0.68,
    "recall": 0.61,
    "avg_confidence": 0.63
  },
  "inference_metrics": {
    "avg_inference_time_ms": 950,
    "image_size": 416,
    "supported_devices": ["CPU", "GPU", "Jetson"]
  },
  "use_case": "Balanced performance for general use",
  "pros": [
    "Good inference speed",
    "Decent accuracy",
    "Works on Jetson"
  ],
  "cons": [
    "Lower confidence than large models"
  ]
}
```

## 🚀 App 中的模型选择

### app.py 配置

```python
MODEL_CONFIGS = {
    "YOLOv8n (快速-Jetson)": {
        "path": "weights/models/yolov8n_fast/best.onnx",
        "type": "onnx",
        "inference_time": "400ms",
        "description": "最快，适合实时视频流和Jetson部署"
    },
    "YOLOv8s (平衡)": {
        "path": "weights/models/yolov8s_balanced/best.onnx",
        "type": "onnx",
        "inference_time": "950ms",
        "description": "速度和精度平衡，通用选择"
    },
    "YOLOv8m (精准-PC)": {
        "path": "weights/models/yolov8m_accurate/best.onnx",
        "type": "onnx",
        "inference_time": "2500ms",
        "description": "最精准，适合离线分析和PC部署"
    }
}
```

### Streamlit UI 更新

```python
st.sidebar.selectbox(
    "选择模型",
    options=list(MODEL_CONFIGS.keys()),
    help="不同模型适用于不同场景"
)
```

## 📊 模型对比表

| 模型 | 大小 | 推理时间 | 精度 | 置信度 | 适用场景 |
|-----|------|--------|------|--------|---------|
| YOLOv8n | 3M | 400ms | 中低 | 55% | Jetson实时 |
| YOLOv8s | 11M | 950ms | 中等 | 63% | 通用平衡 |
| YOLOv8m | 25M | 2.5s | 高 | 72% | 精度优先 |

## 🔄 训练工作流

### 1. 训练YOLOv8n (快速版)
```bash
python scripts/train.py \
  --config config/data.yaml \
  --model yolov8n \
  --output runs/detect_n \
  --epochs 50
```

### 2. 训练YOLOv8s (改进版)
```bash
python scripts/train.py \
  --config config/data.yaml \
  --model yolov8s \
  --output runs/detect_s \
  --epochs 100
```

### 3. 训练YOLOv8m (精准版)
```bash
python scripts/train.py \
  --config config/data.yaml \
  --model yolov8m \
  --output runs/detect_m \
  --epochs 100
```

## 💾 保存模型的标准流程

### 步骤1: 训练完成后
```bash
# 模型会保存到 runs/detect_*/train/weights/best.pt
cp runs/detect_n/train/weights/best.pt weights/models/yolov8n_fast/
cp runs/detect_s/train/weights/best.pt weights/models/yolov8s_balanced/
cp runs/detect_m/train/weights/best.pt weights/models/yolov8m_accurate/
```

### 步骤2: 导出ONNX
```bash
# 用ultralytics导出
python -c "
from ultralytics import YOLO
for model_path in [
    'weights/models/yolov8n_fast/best.pt',
    'weights/models/yolov8s_balanced/best.pt',
    'weights/models/yolov8m_accurate/best.pt'
]:
    model = YOLO(model_path)
    model.export(format='onnx', imgsz=416)
"
```

### 步骤3: 生成info.json
```bash
# 运行测试并记录指标
python scripts/evaluate_models.py
```

## 🎯 API 返回格式

```json
{
  "model_used": "yolov8s_balanced",
  "detections": [
    {
      "class": "Crimp",
      "confidence": 0.62,
      "bbox": [136, 246, 177, 265]
    }
  ],
  "inference_time_ms": 950,
  "model_metrics": {
    "avg_confidence": 0.63,
    "total_detections": 25
  }
}
```

## ✅ 优点

- ✅ 用户可以选择最适合的模型
- ✅ 生产环境有明确的版本管理
- ✅ 易于A/B测试不同模型
- ✅ 便于性能监控和迭代

## 🚀 下一步

1. 按优先级训练三个模型 (n → s → m)
2. 对每个模型进行详细测试
3. 更新app.py支持模型选择
4. 在API中返回所用模型信息
