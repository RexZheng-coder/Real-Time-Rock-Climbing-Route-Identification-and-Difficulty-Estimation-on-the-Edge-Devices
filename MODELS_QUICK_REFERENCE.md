# 🎯 RCRI 多模型快速参考

## 为什么要多个模型？

| 场景 | 需要 | 选择 |
|-----|------|------|
| 🎮 实时Jetson视频 | 快速 | **YOLOv8n** |
| 🖥️  Web应用、图像上传 | 平衡 | **YOLOv8s** |
| 🔬 离线分析、PC部署 | 精准 | **YOLOv8m** |

---

## 🚀 快速部署清单

### Phase 1: 立即可用 (今天)
- ✅ ONNX模型选择 (yolov8s_balanced)
- ✅ App支持模型切换
- ✅ 部署到生产

### Phase 2: 一周内
- ⏳ 训练 YOLOv8s 改进版 (100 epochs)
- ⏳ 训练 YOLOv8n 快速版 (50 epochs)
- ⏳ 替换现有最.pt文件

### Phase 3: 两周内  
- 🎯 训练 YOLOv8m 精准版 (100+ epochs)
- 🎯 完整的多模型系统上线
- 🎯 用户可在API选择

---

## 📊 模型规格对照表

### YOLOv8n (快速)
```
参数量:     3.2M
文件大小:   6.4MB (ONNX)
推理时间:   400ms
内存占用:   180MB
精度:       中低 (mAP ~0.50)
置信度:     55-60%
适合:       ✅ Jetson  ✅ 实时视频  ❌ 高精度
```

### YOLOv8s (平衡) ⭐ 推荐
```
参数量:     11M
文件大小:   12MB (ONNX)
推理时间:   950ms
内存占用:   350MB
精度:       中等 (mAP ~0.63)
置信度:     60-65%
适合:       ✅ 通用  ✅ Web应用  ✅ 平衡选择
```

### YOLOv8m (精准)
```
参数量:     25.9M
文件大小:   52MB (ONNX)
推理时间:   2500ms
内存占用:   800MB
精度:       高 (mAP ~0.72)
置信度:     70-75%
适合:       ✅ 精度优先  ✅ 离线分析  ❌ 实时
```

---

## 🔧 训练参数对比

| 参数 | YOLOv8n | YOLOv8s | YOLOv8m |
|-----|---------|---------|---------|
| epochs | 50 | 100 | 100 |
| batch | 32 | 16 | 8 |
| lr0 | 0.01 | 0.001 | 0.001 |
| training_time | 1h | 4-5h | 10-12h |

---

## 📝 文件清单

```
weights/
├── models/
│   ├── yolov8n_fast/
│   │   ├── best.pt (3.2M)
│   │   ├── best.onnx (6.4M)
│   │   └── info.json
│   │
│   ├── yolov8s_balanced/
│   │   ├── best.pt (11M)
│   │   ├── best.onnx (12M)
│   │   └── info.json
│   │
│   └── yolov8m_accurate/
│       ├── best.pt (25M)
│       ├── best.onnx (52M)
│       └── info.json
```

**总容量**: ~90MB (3个模型)

---

## 💻 App配置示例

```python
MODELS = {
    "快速 (Jetson)": "weights/models/yolov8n_fast/best.onnx",
    "平衡 (推荐)":  "weights/models/yolov8s_balanced/best.onnx",
    "精准 (PC)":    "weights/models/yolov8m_accurate/best.onnx",
}

model_choice = st.sidebar.selectbox("选择模型", list(MODELS.keys()))
model_path = MODELS[model_choice]
```

---

## 🎯 预期收益

| 指标 | 现在 | 之后 |
|-----|------|------|
| 最大置信度 | 0.42 | 0.72 |
| 平均置信度 | 0.16% | 63% |
| 检测数量 | 23个 | 30+ 个 |
| 模型选择 | 1个 | 3个 |

---

## ✨ 关键点

🎯 **一句话**: 用最小成本获得最大灵活性
- 3个模型 = 3种不同的应用场景
- 用户可自主选择最适合的
- 清晰的版本管理和文档

📌 **记住**: 
- 不要删除old模型，保留作为baseline
- 每个模型都要有info.json
- ONNX和.pt都要保存（部署灵活性）
