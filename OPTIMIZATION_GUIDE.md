# RCRI 模型优化指南

基于 ClimbNet (Mask R-CNN) 的对标分析，为提升检测精度的完整优化方案。

---

## 📊 系统对比分析

| 方面 | ClimbNet | 你的YOLO系统 | 评价 |
|------|----------|----------|------|
| **架构** | Mask R-CNN (detectron2) | YOLOv8 | YOLO更快 ✓ |
| **任务类型** | 实例分割 (masks) | 目标检测 (boxes) | 分割更精准 |
| **把手分类** | 2类 (HOLD/VOLUME) | 5类 (Crimp/Jug/Pinch/Pocket/Sloper) | 你的细化更好 ✓ |
| **训练数据** | ~210张 | 997张 (909训练+88验证) | 你的数据量多5倍 ✓ |
| **推理速度** | 慢（CPU困难） | 快（Jetson友好） | YOLO大优势 ✓ |
| **多尺度支持** | 有限 | 内置 | YOLO完善 ✓ |

**总体评价**：你的系统基础已经优于ClimbNet，关键是优化质量和精度。

---

## 🎯 优化路线图

### 阶段1️⃣: 实例分割升级 ⭐ 最高优先级

当前系统只输出边界框，升级为输出像素级掩码。

#### 为什么重要

```python
# 现在：边界框（矩形，包含背景）
bbox_result = {
    'bbox': [x, y, w, h],
    'confidence': 0.95,
    'class': 'Crimp'
}
# 问题：ROI包含边界框外的杂乱物体

# 升级后：实例掩码（精准的把手轮廓）
seg_result = {
    'bbox': [x, y, w, h],
    'mask': numpy_array(416, 416),  # 像素级掩码
    'confidence': 0.95,
    'class': 'Crimp'
}
# 优点：颜色识别时用掩码提取，减少背景干扰
```

#### 实现步骤

**1. 获取分割模型**
```bash
cd /Users/jyj/Desktop/RCRI_PROJECT

# YOLOv8 也支持实例分割！选择对应尺寸
# yolov8n-seg.pt (快速版，Jetson用)
# yolov8s-seg.pt (平衡版)
# yolov8m-seg.pt (精准版)

# 可以直接转换现有的检测模型权重
```

**2. 修改训练脚本** (`train_all_models_seg.py`)
```python
from ultralytics import YOLO

def train_model_seg(model_name, epochs, batch_size, output_dir):
    """训练实例分割模型（与检测一样的数据集）"""
    # 加载预训练分割模型
    model = YOLO(f'{model_name}-seg.pt')  # 注意是 -seg 版本
    
    train_params = {
        'data': 'config/data.yaml',
        'epochs': epochs,
        'imgsz': 416,
        'batch': batch_size,
        'device': 'cpu' if not torch.cuda.is_available() else 0,
        'task': 'segment',  # 重点：指定分割任务
        'augment': True,
        'mosaic': 1.0,
    }
    
    results = model.train(**train_params)
    
    # 导出为 ONNX
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    model = YOLO(str(best_pt))
    model.export(format='onnx', imgsz=416)
    
    return results
```

**3. 更新推理代码** (`hold_detector_seg.py`)
```python
import cv2
import numpy as np

class HoldDetectorSeg:
    """支持实例分割的把手检测器"""
    
    def detect(self, image_path: str) -> List[Detection]:
        """检测并返回掩码"""
        image = cv2.imread(image_path)
        h_orig, w_orig = image.shape[:2]
        
        # 推理
        results = self.model.predict(image_path)
        
        detections = []
        for result in results:
            # 获取掩码
            masks = result.masks  # (N, H, W)
            boxes = result.boxes
            
            for mask, box in zip(masks, boxes):
                # 掩码缩放到原始尺寸
                mask_resized = cv2.resize(
                    mask.numpy().astype(np.uint8) * 255,
                    (w_orig, h_orig)
                )
                
                detection = Detection(
                    bbox=box.xyxy[0].tolist(),
                    mask=mask_resized,  # 新增：像素级掩码
                    confidence=box.conf.item(),
                    class_name=self.names[int(box.cls)]
                )
                detections.append(detection)
        
        return detections
```

**4. 优化颜色识别** (`color_recognizer.py`)
```python
def recognize_color(image: np.ndarray, detection: Detection):
    """使用掩码提取准确的把手像素"""
    
    # 从检测结果中获取掩码
    if hasattr(detection, 'mask') and detection.mask is not None:
        # 用掩码提取像素（精准）
        mask = detection.mask > 128
        hold_pixels = image[mask]
    else:
        # 降级方案：用边界框ROI（当前方案）
        x1, y1, x2, y2 = detection.bbox
        hold_pixels = image[int(y1):int(y2), int(x1):int(x2)]
    
    # HSV颜色识别
    hsv = cv2.cvtColor(hold_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)
    color = identify_dominant_color(hsv)
    
    return color
```

**预期改进**：
- ✅ 颜色识别精度 +15-25%（减少背景干扰）
- ✅ 小把手检测改善
- ⚠️ 推理速度下降 ~15-20%（可接受）

---

### 阶段2️⃣: 数据集质量检查

#### 2.1 类别平衡分析

```python
# check_dataset_balance.py
import json
from pathlib import Path
from collections import defaultdict

def analyze_dataset():
    """分析数据集的类别分布"""
    
    label_dir = Path("data/labels")
    class_counts = defaultdict(int)
    
    classes = {
        0: 'Crimp',
        1: 'Jug',
        2: 'Pinch',
        3: 'Pocket',
        4: 'Sloper'
    }
    
    for label_file in label_dir.rglob("*.txt"):
        with open(label_file) as f:
            for line in f:
                if line.strip():
                    class_id = int(line.split()[0])
                    class_counts[classes[class_id]] += 1
    
    # 计算百分比
    total = sum(class_counts.values())
    print("\n" + "="*50)
    print("📊 类别分布")
    print("="*50)
    
    for class_name in sorted(class_counts.keys()):
        count = class_counts[class_name]
        percentage = count / total * 100
        bar_length = int(percentage / 5)
        bar = "█" * bar_length
        print(f"{class_name:10} {count:4} ({percentage:5.1f}%) {bar}")
    
    print("="*50)
    
    # 检查是否不平衡
    max_count = max(class_counts.values())
    min_count = min(class_counts.values())
    imbalance_ratio = max_count / min_count
    
    if imbalance_ratio > 2:
        print(f"\n⚠️  警告：类别不平衡（比例 {imbalance_ratio:.1f}:1）")
        print("建议：")
        print("  1. 采集更多少数类别的数据")
        print("  2. 数据增强：针对少数类别增加mosaic、混合")
        print("  3. 类别加权：在训练参数中给少数类别更高的权重")

if __name__ == '__main__':
    analyze_dataset()
```

**运行方式**：
```bash
python3 check_dataset_balance.py
```

#### 2.2 数据质量检查

```python
# quality_check.py
import cv2
import numpy as np
from pathlib import Path

def check_image_quality():
    """检查图像质量"""
    
    image_dir = Path("data/images/train")
    issues = []
    
    for img_file in image_dir.glob("*.jpg"):
        img = cv2.imread(str(img_file))
        
        if img is None:
            issues.append(f"❌ {img_file.name}: 无法读取")
            continue
        
        # 检查1: 尺寸
        h, w = img.shape[:2]
        if h < 200 or w < 200:
            issues.append(f"⚠️  {img_file.name}: 过小 ({h}x{w})")
        
        # 检查2: 亮度
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        if brightness < 50:
            issues.append(f"⚠️  {img_file.name}: 太暗 (亮度={brightness:.0f})")
        elif brightness > 200:
            issues.append(f"⚠️  {img_file.name}: 过曝 (亮度={brightness:.0f})")
        
        # 检查3: 模糊度（Laplacian方差）
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = laplacian.var()
        if blur_score < 100:
            issues.append(f"⚠️  {img_file.name}: 可能模糊 (清晰度={blur_score:.0f})")
    
    # 输出报告
    if issues:
        print(f"\n🔍 发现 {len(issues)} 个质量问题：")
        for issue in issues[:20]:  # 只显示前20个
            print(f"  {issue}")
        if len(issues) > 20:
            print(f"  ... 还有 {len(issues)-20} 个问题")
    else:
        print("✅ 所有图像质量检查通过")

if __name__ == '__main__':
    check_image_quality()
```

---

### 阶段3️⃣: 多尺度训练

当前使用固定 416×416，可以尝试多尺度训练提升对不同大小把手的检测。

```python
# 在 train_all_models.py 修改
train_params = {
    'data': 'config/data.yaml',
    'epochs': epochs,
    'imgsz': 416,  # 基础尺寸
    'multi_scale': True,  # 启用多尺度
    'batch': batch_size,
    'device': device,
    # ... 其他参数
}

# 或者使用尺寸变化范围
train_params['multi_scale'] = True  # 自动 0.5x ~ 1.5x 变化
```

**预期改进**：
- ✅ 小把手检测率 +10-15%
- ✅ 大把手的精度 +5-10%
- ⚠️ 训练时间 +20-30%

---

### 阶段4️⃣: 类别权重优化

如果某些类别的检测效果差，可以在训练时加权重。

#### 4.1 生成类别权重

```python
# generate_class_weights.py
import json
from collections import defaultdict
from pathlib import Path

def generate_class_weights():
    """生成基于频率的类别权重"""
    
    label_dir = Path("data/labels")
    class_counts = defaultdict(int)
    
    for label_file in label_dir.rglob("*.txt"):
        with open(label_file) as f:
            for line in f:
                if line.strip():
                    class_id = int(line.split()[0])
                    class_counts[class_id] += 1
    
    # 计算权重（少见类别权重更高）
    total = sum(class_counts.values())
    weights = {}
    
    for class_id in range(5):
        count = class_counts.get(class_id, 1)
        # 权重 = 平均频率 / 该类频率
        weight = total / (5 * count)
        weights[class_id] = round(weight, 3)
    
    # 保存为 YAML
    with open("config/class_weights.yaml", 'w') as f:
        f.write("# 类别权重（基于数据集频率）\n")
        f.write("weights:\n")
        for class_id, weight in weights.items():
            classes = ['Crimp', 'Jug', 'Pinch', 'Pocket', 'Sloper']
            f.write(f"  {classes[class_id]}: {weight}\n")
    
    print("✅ 类别权重已生成到 config/class_weights.yaml")

if __name__ == '__main__':
    generate_class_weights()
```

#### 4.2 在训练中使用权重

```python
# train_all_models.py 中修改
train_params = {
    'data': 'config/data.yaml',
    'epochs': epochs,
    # 可选：添加类别权重（如果数据不平衡）
    # 'weights': 'config/class_weights.yaml',
    # ... 其他参数
}
```

---

### 阶段5️⃣: 后处理优化

#### 5.1 Soft-NMS（柔和非最大抑制）

```python
# onnx_postprocess_fixed.py 中改进

def soft_nms(detections: List[Detection], sigma: float = 0.5):
    """
    Soft-NMS: 用衰减代替硬删除
    
    硬NMS: IOU > 阈值 → 直接删除
    Soft-NMS: IOU > 阈值 → 降低置信度
    """
    
    sorted_dets = sorted(detections, key=lambda x: x.confidence, reverse=True)
    keep = []
    
    while sorted_dets:
        best = sorted_dets.pop(0)
        keep.append(best)
        
        # 对剩余检测应用 soft-NMS
        for det in sorted_dets:
            iou = calculate_iou(best.bbox, det.bbox)
            
            if iou > 0.3:  # IOU阈值
                # 不是删除，而是降低置信度
                det.confidence *= np.exp(-(iou ** 2) / sigma)
        
        # 重新排序
        sorted_dets.sort(key=lambda x: x.confidence, reverse=True)
    
    return keep
```

#### 5.2 置信度动态阈值

```python
# 不同类别可以使用不同的阈值
class_specific_thresholds = {
    'Crimp': 0.4,    # 卡点：高难度，置信度更高
    'Jug': 0.3,      # 大把手：容易识别
    'Pinch': 0.35,   # 夹点：中等难度
    'Pocket': 0.35,  # 孔点：中等难度
    'Sloper': 0.35,  # 斜面：中等难度
}

# 在后处理中使用
for det in detections:
    threshold = class_specific_thresholds.get(det.class_name, 0.05)
    if det.confidence < threshold:
        detections.remove(det)
```

---

## 📈 性能基准

在执行优化前后，应该测量这些指标：

```python
# benchmark.py
def evaluate_model(model_path, test_image_dir):
    """评估模型性能"""
    
    from time import time
    import cv2
    
    detector = HoldDetector(model_path)
    
    metrics = {
        'inference_time_ms': [],
        'detections_per_image': [],
        'avg_confidence': [],
    }
    
    for img_file in Path(test_image_dir).glob("*.jpg"):
        start = time()
        detections = detector.detect(str(img_file))
        elapsed = (time() - start) * 1000
        
        metrics['inference_time_ms'].append(elapsed)
        metrics['detections_per_image'].append(len(detections))
        metrics['avg_confidence'].append(
            np.mean([d.confidence for d in detections])
        )
    
    # 打印统计
    print("\n" + "="*60)
    print("📊 性能评估")
    print("="*60)
    print(f"推理时间: {np.mean(metrics['inference_time_ms']):.1f}ms ± {np.std(metrics['inference_time_ms']):.1f}ms")
    print(f"平均检测数: {np.mean(metrics['detections_per_image']):.1f} ± {np.std(metrics['detections_per_image']):.1f}")
    print(f"平均置信度: {np.mean(metrics['avg_confidence']):.3f} ± {np.std(metrics['avg_confidence']):.3f}")
    print("="*60)
    
    return metrics

# 用法
baseline = evaluate_model('weights/yolov8n.onnx', 'data/images/test')
# ... 优化后
optimized = evaluate_model('weights/yolov8n_optimized.onnx', 'data/images/test')
```

---

## 🔄 优化执行顺序建议

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│  当前：完成 YOLOv8 三模型训练 (n/s/m)                    │
│                                                         │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ 第1周：实例分割升级 (优先级★★★★★)                        │
│  - 训练 YOLOv8-seg 版本                                  │
│  - 更新推理代码支持掩码                                  │
│  - 测试颜色识别精度提升                                  │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ 第2周：数据质量分析 (优先级★★★★)                         │
│  - 运行 check_dataset_balance.py                        │
│  - 运行 quality_check.py                                │
│  - 识别并补充低质量样本                                  │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ 第3周：多尺度训练 (优先级★★★)                            │
│  - 启用 multi_scale=True                                │
│  - 重新训练                                              │
│  - 比较小把手检测改善                                    │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ 第4周：精细调优 (优先级★★)                               │
│  - 类别加权优化                                          │
│  - Soft-NMS 调试                                        │
│  - 置信度阈值微调                                        │
└─────────────────────────────────────────────────────────┘
```

---

## 🎯 预期改进目标

| 指标 | 当前 | 目标 | 优化阶段 |
|------|------|------|---------|
| 检测率 (mAP50) | ~55% | 70%+ | 1,2,3 |
| 小把手检测 | 低 | 提升20% | 3 |
| 颜色识别准确率 | 75% | 90%+ | 1 |
| 推理速度 (ms) | 400 | 450 | 1,4 |
| 类别平衡精度 | 不均 | 均衡 | 2,4 |

---

## 📝 检查清单

等训练完成后，依次执行：

- [ ] 运行 `check_dataset_balance.py` 分析类别分布
- [ ] 运行 `quality_check.py` 检查数据质量
- [ ] 准备 YOLOv8-seg 分割模型
- [ ] 创建 `train_all_models_seg.py` 
- [ ] 更新 `hold_detector.py` 支持掩码
- [ ] 更新 `color_recognizer.py` 用掩码提取
- [ ] 重新训练并测试
- [ ] 运行 `benchmark.py` 对比性能

---

## 📚 参考资源

- YOLOv8 实例分割：https://docs.ultralytics.com/tasks/segment/
- Soft-NMS 论文：https://arxiv.org/abs/1704.04600
- 类别权重调优：https://docs.ultralytics.com/tutorials/hyperparameter-tuning/

---

**下次优化时直接说"开始优化吧"，我会按这个计划一步步来！** 🚀
