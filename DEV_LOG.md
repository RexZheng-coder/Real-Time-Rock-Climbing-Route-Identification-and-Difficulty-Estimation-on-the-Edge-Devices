# RCRI Project Development Log

## 2026-04-16: Initial Detection Fix

### Problem
Three trained models (YOLOv8n/s/m) only detected holds with ~50% confidence, and many holds were missed entirely.

### Root Cause
The inference pipeline was using ONNX models with incorrect post-processing. The ONNX export had issues with confidence score interpretation (applying sigmoid to already-sigmoid values).

### Fix
Switched `hold_detector.py` to use PyTorch (.pt) models directly instead of ONNX. Detection immediately improved to 40-42 holds per image with proper confidence scores.

### Results
| Model | Format | Detections | Confidence |
|-------|--------|------------|------------|
| YOLOv8n | ONNX | ~10 | ~50% |
| YOLOv8n | **PyTorch** | **40-42** | **70-90%** |

---

## 2026-04-17: Two-Stage Training Architecture

### Goal
Improve hold detection coverage by incorporating the climbing-holds-and-volumes dataset (5341 images) alongside the original ClimbingHoldDetection v16 dataset (1040 images).

### Architecture Decision: Two-Stage Pipeline
Instead of merging datasets with conflicting class definitions into one model, adopted a two-stage approach:

**Stage 1 - Hold Detector (1 class)**
- Data: All images from both datasets (4272 train / 534 val / 535 test)
- All annotations mapped to single class: `Hold`
- Goal: Maximum coverage - detect every hold regardless of type

**Stage 2 - Hold Classifier (6 classes)**
- Data: Original 5-class data + Volume data from mixed dataset (2708 train / 356 val / 316 test)
- Classes: `Crimp, Jug, Pinch, Pocket, Sloper, Volume`
- Goal: Classify detected holds into specific types

**Inference Flow:**
1. Stage 1 detects all hold bounding boxes
2. Stage 2 classifies each detected hold
3. Holds detected by Stage 1 but not classified by Stage 2 are labeled "Unknown"

### Data Preparation

**Stage 1 - holdonly:**
- Created `data/holdonly/` with images and labels
- All classes remapped to 0 (Hold)
- Labels capped at 50 annotations/image (MPS GPU limitation)

**Stage 2 - sixclass:**
- Created `data/sixclass/` with images and labels
- Original data: classes 0-4 unchanged
- Mixed dataset Volume (class 1) mapped to class 5
- Mixed dataset generic holds (class 0) excluded (unclassifiable)

Class distribution (train):
| Class | Name | Count |
|-------|------|-------|
| 5 | Volume | 9012 |
| 0 | Crimp | 4835 |
| 1 | Jug | 3679 |
| 4 | Sloper | 3203 |
| 2 | Pinch | 1977 |
| 3 | Pocket | 567 |

### Config Files
- `config/data_holdonly.yaml` - Stage 1 (nc=1, Hold)
- `config/data_6class.yaml` - Stage 2 (nc=6, Crimp/Jug/Pinch/Pocket/Sloper/Volume)
- `config/data.yaml` - Original 5-class (unchanged)

### Training Scripts
- `scripts/train_stage1_hold.py` - Stage 1 training (n/s/m)
- `scripts/train_stage2_6class.py` - Stage 2 training (n/s/m)

---

## 2026-04-18 ~ 04-21: Stage 1 Training (YOLOv8n Hold Detector)

### Training Parameters
- Model: YOLOv8n (3M params)
- Epochs: 100
- Image size: 416
- Batch: 8
- Device: MPS (Apple M4 Max)
- Mosaic: OFF (disabled due to MPS crash)

### MPS GPU Issues Encountered
1. **Index out of bounds** (`index 3488 is out of bounds: 0, range 0 to 16`)
   - Cause: High-density annotation images (up to 272 boxes/image) exceeded MPS indexing limits
   - Fix: Capped annotations to 50 per image

2. **Shape mismatch** (`value tensor of shape [10611] cannot be broadcast to [8485]`)
   - Cause: Mosaic augmentation combines 4 images, multiplying annotation count (4x50=200)
   - Fix: Disabled mosaic (`mosaic=0.0`)

3. **Repeated process kills**
   - Training was interrupted multiple times by context window resets
   - Used `resume=True` with `last.pt` checkpoint to continue each time

### Training Progress (as of Epoch 58)
| Epoch | mAP50 | Precision | Recall |
|-------|-------|-----------|--------|
| 5 | 0.336 | 0.688 | 0.333 |
| 13 | 0.394 | 0.754 | 0.383 |
| 24 | 0.639 | 0.790 | 0.611 |
| 35 | 0.689 | 0.790 | 0.663 |
| **46** | **0.746** | **0.762** | **0.707** |
| 56 | 0.727 | 0.783 | 0.682 |

Best model so far: **Epoch 46, mAP50 = 0.746**

### Remaining Work
- [ ] Complete YOLOv8n Hold training (100 epochs)
- [ ] Train YOLOv8s Hold (100 epochs)
- [ ] Train YOLOv8m Hold (100 epochs)
- [ ] Train Stage 2: YOLOv8n/s/m 6-class (100 epochs each)
- [ ] Evaluate and select best model combination
- [ ] Build two-stage inference pipeline
- [ ] Build visualization (View 1: Hold detection, View 2: Classification + Unknown)

---

## Lessons Learned

1. **Never modify user's original data directories** - Create new directories for processed data
2. **MPS GPU has limitations with high-density annotations** - Cap annotations and disable mosaic
3. **Use PyTorch inference over ONNX** - More reliable, easier to debug
4. **Two-stage > single merged model** - Avoids class definition conflicts between datasets
5. **Always validate locally before pushing to GitHub**
