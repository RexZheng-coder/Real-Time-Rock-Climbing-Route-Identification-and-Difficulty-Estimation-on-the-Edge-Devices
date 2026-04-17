# RCRI 参考笔记

本地参考文件，整合了 ClimbingCrux 和 BoulderingRouteClassification 项目的核心可借鉴内容。

---

## 距离测量方法

### 问题
当前系统用固定缩放因子：`scale = image_width / 416`，假设所有图片都是同一相机距离和角度，**不准确**。

### 解决方案：ArUco 标记自动标定

**参考项目**：https://github.com/mkurc1/climbingcrux_model

步骤：
1. 打印 10cm × 10cm 的 ArUco 二维码
2. 拍照时放在攀岩墙上
3. 系统自动检测并计算比例

```python
import cv2
from cv2 import aruco

# 检测 marker
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
detector = aruco.ArucoDetector(aruco_dict)
corners, ids, _ = detector.detectMarkers(image)

if ids is not None:
    # 获取 marker 像素宽度
    marker_corners = corners[0][0]
    pixel_width = cv2.norm(marker_corners[0] - marker_corners[1])
    
    # 计算缩放因子
    marker_real_width_cm = 10.0
    scale_cm_per_pixel = marker_real_width_cm / pixel_width
else:
    # 如果没有 marker，用默认值
    scale_cm_per_pixel = 416.0 / image_width
```

### 测量把手距离

```python
# 计算两个把手的实际距离
center1 = ((bbox1[0] + bbox1[2])/2, (bbox1[1] + bbox1[3])/2)
center2 = ((bbox2[0] + bbox2[2])/2, (bbox2[1] + bbox2[3])/2)

pixel_distance = sqrt((center1[0]-center2[0])^2 + (center1[1]-center2[1])^2)
real_distance_cm = pixel_distance * scale_cm_per_pixel
```

### 精度
- 无标记：±10% 误差
- ArUco 标记：±1cm 误差

---

## 难度评分

### 基本公式
```
难度 = 把手数 × 0.5 + 类型权重 + 距离惩罚 + 多样性奖励
```

### 把手类型权重
```
Crimp:  +0.5  (卡点，最难，需要握力)
Sloper: +0.4  (斜面，需要肩力)
Pocket: +0.2  (口袋，中等)
Pinch:  +0.2  (夹点，中等)
Jug:    -0.1  (大把手，最简单)
```

### 距离惩罚
```
< 15cm:   +1.0  (握点非常紧凑，困难)
15-25cm:  +0.5  (握点偏紧)
25-40cm:  +0.2  (正常距离)
> 60cm:   -0.2  (太简单)
```

**逻辑**：握点间距小 = 难度高（需要精确踏脚）

### 实现
```python
def estimate_difficulty(detections, scale_cm_per_pixel):
    if not detections:
        return 0
    
    # 1. 基础分
    base = len(detections) * 0.5
    
    # 2. 类型奖励
    type_weights = {
        'Crimp': 0.5, 'Sloper': 0.4, 'Pocket': 0.2,
        'Pinch': 0.2, 'Jug': -0.1
    }
    type_bonus = sum(type_weights.get(d.class_name, 0) for d in detections)
    
    # 3. 距离惩罚
    distance_penalty = 0
    for i in range(len(detections)-1):
        d1, d2 = detections[i], detections[i+1]
        
        x1, y1, x2, y2 = d1.bbox
        x3, y3, x4, y4 = d2.bbox
        center1 = ((x1+x2)/2, (y1+y2)/2)
        center2 = ((x3+x4)/2, (y3+y4)/2)
        
        pixel_dist = sqrt((center1[0]-center2[0])**2 + (center1[1]-center2[1])**2)
        real_dist_cm = pixel_dist * scale_cm_per_pixel
        
        if real_dist_cm < 15:
            distance_penalty += 1.0
        elif real_dist_cm < 25:
            distance_penalty += 0.5
        elif real_dist_cm < 40:
            distance_penalty += 0.2
    
    # 4. 多样性奖励
    hold_types = [d.class_name for d in detections]
    diversity = len(set(hold_types)) * 0.1
    
    total = base + type_bonus + distance_penalty + diversity
    return min(max(total, 0), 20)  # 范围 0-20
```

### 难度等级
```
0-3:    很简单
3-7:    简单
7-12:   中等
12-16:  困难
16-20:  非常困难
```

---

## 参考项目

### ClimbingCrux (YOLOv9)
**GitHub**: https://github.com/mkurc1/climbingcrux_model

**可借鉴**：
- ArUco 标记距离标定
- 把手距离到难度的映射
- 路线合成逻辑

**性能**：mAP50=0.93, mAP50-95=0.82

---

### BoulderingRouteClassification (RNN)
**GitHub**: https://github.com/tonylay7/bouldering_route_classification

**可借鉴**：
- 双向 GRU 处理把手序列
- 难度分类模型
- 特征工程（距离、类型、位置）

**性能**：二分类 90.17% 准确率，6 级分类 63.24%

---

### Moonboard Dataset Generator
**GitHub**: https://github.com/AlessandroAvi/Moonboard_datasetGenerator

**技术方法**：
- 颜色掩码检测 (红=顶部, 蓝=中间, 绿=起始把手)
- OpenCV Hough 圆形检测精确定位把手中心
- 自动化数据收集 (模拟器截图 + 鼠标控制)
- OCR 文本识别 (提取问题名称和等级)
- JSON 格式存储结构化数据

**与 RCRI 的差异**：
- Moonboard: 固定网格系统，标准化颜色编码
- RCRI: 真实照片，需要深度学习 (YOLO)

**可借鉴的优化**：
- Hough 圆形检测可用于把手中心精确定位（补充 YOLO bbox）
- 颜色信息可用于多源融合检测（提高准确率）
- 自动化数据收集流程的设计思路

---

## 实现优先级

### Phase 1 (现在)
- ✓ 启发式难度评分 (基于把手数、类型)
- [ ] ArUco 距离标定 (如果需要精确距离)
- [ ] 距离惩罚添加到难度评分

### Phase 2 (训练完成后)
- [ ] 收集测试集的难度标签
- [ ] 训练 RNN 模型
- [ ] 混合方法 (60% 启发式 + 40% RNN)

### Phase 3 (可选)
- [ ] YOLOv9 升级评估
- [ ] 数据集质量优化

---

**本地参考，不上传 GitHub**
