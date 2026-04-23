# 📊 数据集分析报告

## 1️⃣ 数据集结构对比

### 当前数据集 (data/)
```
data/
├── images/
│   ├── train/     1,000+ 张
│   ├── val/       115 张
│   └── test/      55 张
└── labels/
    ├── train/     1,000+ 个标注
    ├── val/       115 个标注
    └── test/      55 个标注
```

### Mixed 数据集备份 (data/images_mixed_backup/)
```
data/images_mixed_backup/
├── train/         4,272 张
├── val/           538 张
└── test/          531 张

data/labels_mixed_backup/
├── train/         4,272 个标注
├── val/           538 个标注
└── test/          531 个标注
```

---

## 2️⃣ 标注格式对比

### 当前数据集 (原始5类)


**格式:** class_id x_center y_center width height (都是 0-1 的 normalized 坐标)
**类别:** 0=Crimp, 1=Jug, 2=Pinch, 3=Pocket, 4=Sloper

### Mixed 数据集 (重标注为Class 5)


**格式:** 完全相同（Class 5 = Unknown）

---

## 3️⃣ 类别分布（合并后）

| 类别 | Train | Val | Test | 总计 |
|------|-------|-----|------|------|
| Crimp |     4835 |      483 |      182 | 5500 |
| Jug |     3679 |      354 |      162 | 4195 |
| Pinch |     1977 |      214 |      103 | 2294 |
| Pocket |      567 |       60 |       22 | 649 |
| Sloper |     3203 |      316 |      135 | 3654 |
| Unknown |   103989 |     1224 |      534 | 105747 |
