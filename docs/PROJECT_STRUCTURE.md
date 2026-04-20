# RCRI 项目结构指南

本文档帮助团队成员快速理解项目架构和每个文件的用途。

---

## 项目简介

**RCRI** = Climbing Hold Recognition & Intelligence

一个基于YOLOv8的攀岩把手检测和难度评分系统。

**核心功能**：
1. 从图像中检测攀岩把手位置和类型
2. 计算攀岩路线的难度等级
3. 提供Streamlit可视化界面
4. 支持多种模型规格（快速/均衡/精确）

---

## 📁 目录结构

### 根目录 - 文档和入口

```
├── README.md                      # 项目总体说明
├── PROJECT_STRUCTURE.md           # 本文件 - 项目结构指南
├── REFERENCE_NOTES.md             # 参考项目学习笔记（本地）
├── ARCHITECTURE.md                # 系统架构设计详解
├── MODEL_MANAGEMENT.md            # 模型管理手册
├── MODELS_QUICK_REFERENCE.md      # 模型快速参考
├── OPTIMIZATION_GUIDE.md          # 性能优化指南
│
├── app.py                         # Streamlit应用入口 ⭐
├── train_all_models.py            # 批量训练脚本
├── train_yolov8m.py               # 单个模型训练脚本
└── test_detection.py              # 检测功能测试
```

---

## 🚀 核心文件详解

### app.py - Streamlit可视化界面 ⭐⭐⭐
**用途**：主用户界面
- 上传图片
- 选择模型（YOLOv8n/s/m）
- 调整检测阈值
- 显示检测结果和统计信息
- 下载检测结果图像

**使用方式**：
```bash
streamlit run app.py
```

**关键依赖**：
- `scripts/hold_detector.py` - ONNX推理核心
- `scripts/difficulty_estimator.py` - 难度评分

---

### train_yolov8m.py - YOLOv8m训练脚本 ⭐⭐
**用途**：训练YOLOv8m模型
- 自动从预训练权重开始
- 配置数据集路径（config/data.yaml）
- 100个epoch训练
- 自动导出ONNX格式

**启动方式**：
```bash
python3 train_yolov8m.py
```

**输出**：
- `runs/detect/train_yolov8m*/` - 训练结果
- `weights/models/yolov8m_accurate/best.onnx` - 最终ONNX模型

---

### train_all_models.py - 批量训练脚本
**用途**：顺序训练n、s、m三个模型
- YOLOv8n：50 epochs，batch=32（快速）
- YOLOv8s：100 epochs，batch=16（均衡）
- YOLOv8m：100 epochs，batch=8（精确）
- 自动GPU/MPS检测
- 自动ONNX导出

---

## ⚙️ 配置文件 (config/)

### data.yaml - YOLOv8数据集配置
**内容**：
- 数据路径：`/Users/jyj/Desktop/RCRI_PROJECT/data`
- 5个把手类别：Crimp, Jug, Pinch, Pocket, Sloper
- 数据集统计：909训练 + 88验证 + 43测试 = 1040张

**重要参数**：
```yaml
imgsz: 416      # 所有阶段保持一致（训练、推理）
batch: 32/16/8  # 根据模型调整
epochs: 50/100  # 根据模型调整
```

### colors.yaml - 把手类型颜色编码
**用途**：UI显示中为不同把手类型着色
```yaml
Crimp: (255, 0, 0)     # 红色
Jug: (0, 255, 0)       # 绿色
...
```

---

## 📜 脚本文件 (scripts/)

### hold_detector.py - ONNX推理核心 ⭐⭐⭐
**用途**：加载ONNX模型并进行推理
- 支持三种模型：n_fast、s_balanced、m_accurate
- 返回检测结果（bbox + 类别 + 置信度）
- app.py主要调用此模块

**关键类**：
- `HoldDetector` - 主推理类
- `Detection` - 单个检测结果

**使用示例**：
```python
from scripts.hold_detector import HoldDetector

detector = HoldDetector("weights/models/yolov8n_fast/best.onnx")
detections = detector.detect("image.jpg", conf=0.05)
```

---

### onnx_postprocess_fixed.py - ONNX输出后处理 ⭐⭐
**用途**：将YOLOv8的原始ONNX输出转换为可用的检测结果
- 输入：ONNX模型的原始输出 [9, 3549]
- 输出：检测列表（bbox + 类别 + 置信度）
- 处理置信度阈值过滤

**关键函数**：
- `postprocess_onnx_output()` - 主处理函数
- 坐标缩放和NMS非最大值抑制

---

### difficulty_estimator.py - 难度评分算法 ⭐⭐
**用途**：根据检测到的把手计算攀岩路线难度
**公式**：
```
难度 = 把手数×0.5 + 类型权重 + 距离惩罚 + 多样性奖励
```

**把手类型权重**：
- Crimp: +0.5 (最难)
- Sloper: +0.4
- Pinch/Pocket: +0.2
- Jug: -0.1 (最简单)

**难度等级**：
- 0-3: 很简单
- 3-7: 简单
- 7-12: 中等
- 12-16: 困难
- 16-20: 非常困难

---

### pipeline.py - 完整推理管道
**用途**：整合检测 + 难度评分的完整流程
- 加载图像
- 进行检测
- 计算难度
- 返回完整结果

---

### 其他辅助脚本

| 脚本 | 用途 |
|------|------|
| `detect_holds.py` | 把手检测核心逻辑 |
| `route_aggregator.py` | 多个检测结果聚合 |
| `color_recognizer.py` | 颜色信息提取（可选） |
| `image_leveler.py` | 图像旋转校正 |
| `jetson_inference.py` | Jetson设备优化推理 |
| `debug_detection.py` | 调试检测结果 |
| `debug_onnx_format.py` | 调试ONNX格式 |
| `integration_test.py` | 端到端集成测试 |
| `monitor_training.py` | 实时监控训练 |

---

## 📊 数据目录 (data/)

```
data/
├── images/
│   ├── train/   (909张)   # 训练集
│   ├── val/     (88张)    # 验证集
│   └── test/    (43张)    # 测试集
├── labels/                # 对应的YOLO标注文件
└── data.yaml              # 数据集配置
```

---

## 🎯 模型管理 (weights/)

```
weights/
├── models/
│   ├── yolov8n_fast/
│   │   ├── best.pt         # PyTorch格式（训练）
│   │   ├── best.onnx       # ONNX格式（推理）✓
│   │   └── info.json       # 模型信息
│   │
│   ├── yolov8s_balanced/
│   │   ├── best.onnx       # （推理中）
│   │   └── info.json
│   │
│   └── yolov8m_accurate/
│       ├── best.onnx       # （训练中）
│       └── info.json
│
└── best.onnx              # 默认模型（兼容性）
```

---

## 🔄 工作流程

### 推理流程（用户侧）

```
用户上传图片
        ↓
app.py (Streamlit)
        ↓
hold_detector.py
  - 加载ONNX模型
  - 进行推理
        ↓
onnx_postprocess_fixed.py
  - 处理原始输出
  - 转换为bbox格式
        ↓
difficulty_estimator.py
  - 计算把手距离
  - 评分难度等级
        ↓
Streamlit显示结果
  - 可视化bbox
  - 统计信息
  - 下载选项
```

### 训练流程

```
train_yolov8m.py
        ↓
加载预训练YOLOv8m
        ↓
读取config/data.yaml
        ↓
训练100 epochs
  - batch_size=8
  - imgsz=416
  - augment=True
  - 使用MPS GPU
        ↓
每个epoch验证
        ↓
保存最佳模型
        ↓
导出ONNX格式
        ↓
存储到weights/models/yolov8m_accurate/
```

---

## 🚀 快速开始

### 1. 运行Streamlit应用
```bash
cd /Users/jyj/Desktop/RCRI_PROJECT
streamlit run app.py
```
然后在浏览器打开显示的URL

### 2. 上传图片进行检测
- 选择模型（Fast/Balanced/Accurate）
- 调整置信度阈值
- 上传攀岩路线图片
- 查看检测结果

### 3. 训练模型（可选）
```bash
# 训练YOLOv8m
python3 train_yolov8m.py

# 或批量训练
python3 train_all_models.py
```

---

## 🔧 关键配置

### 把手检测类别（5个）
1. **Crimp** - 卡点，需要握力，难度最高
2. **Jug** - 大把手，容易握住，难度最低
3. **Pinch** - 夹点，需要握力
4. **Pocket** - 孔点，需要手指力量
5. **Sloper** - 斜面，需要肩力

### 模型规格
| 模型 | 用途 | 速度 | 精度 | Batch Size | Epochs |
|------|------|------|------|-----------|--------|
| YOLOv8n | Jetson实时推理 | 快 | 中 | 32 | 50 |
| YOLOv8s | 通用场景 | 中 | 中 | 16 | 100 |
| YOLOv8m | 离线分析 | 慢 | 高 | 8 | 100 |

### 硬件配置
- **Mac**: 自动使用MPS GPU加速
- **Linux/Windows**: CUDA（如果有NVIDIA GPU）或CPU
- **Jetson**: 特殊优化推理（scripts/jetson_inference.py）

---

## 📝 常见任务

### 检测新图片
```python
from scripts.hold_detector import HoldDetector

detector = HoldDetector("weights/models/yolov8n_fast/best.onnx")
detections = detector.detect("path/to/image.jpg", conf=0.05)

for det in detections:
    print(f"{det.class_name}: {det.confidence:.2%}")
    print(f"  Position: {det.bbox}")
```

### 计算难度评分
```python
from scripts.difficulty_estimator import estimate_difficulty

difficulty = estimate_difficulty(detections, scale_cm_per_pixel=1.0)
print(f"Route difficulty: {difficulty:.1f}/20")
```

### 批量处理图像
```python
from pathlib import Path
from scripts.pipeline import process_image

for img_path in Path("images").glob("*.jpg"):
    results = process_image(str(img_path))
    print(f"{img_path.name}: {results['difficulty']:.1f}")
```

---

## 🐛 调试技巧

### 检查ONNX模型格式
```bash
python3 scripts/debug_onnx_format.py
```

### 测试完整推理管道
```bash
python3 scripts/integration_test.py
```

### 监控训练进度
```bash
tail -f /tmp/training_m.log
```

---

## 📚 参考文档

- `ARCHITECTURE.md` - 系统架构详解
- `REFERENCE_NOTES.md` - 参考项目学习笔记
- `OPTIMIZATION_GUIDE.md` - 性能优化指南
- `MODEL_MANAGEMENT.md` - 模型管理手册

---

## 👥 团队合作

### 数据准备
- 收集攀岩路线图片
- 使用Roboflow或其他工具标注（YOLO格式）
- 放入 `data/images/{train,val,test}`

### 模型训练
- 修改 `config/data.yaml` 中的数据路径
- 运行 `train_yolov8m.py` 或 `train_all_models.py`
- 自动导出ONNX模型

### 推理测试
- 使用 `app.py` 进行可视化测试
- 或调用 `scripts/pipeline.py` 进行批处理

### 性能优化
- 参考 `OPTIMIZATION_GUIDE.md`
- 调整模型规格和超参数
- 优化Jetson部署

---

**最后更新**: 2026-04-17
**维护者**: RCRI 开发团队
