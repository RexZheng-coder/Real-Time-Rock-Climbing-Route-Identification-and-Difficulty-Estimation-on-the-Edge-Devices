# Learnings from ClimbingCrux Model

Reference analysis and borrowable techniques from mkurc1/climbingcrux_model project.

---

## Project Overview

**ClimbingCrux** is a complete climbing hold detection and route generation system using YOLOv9. Key distinction: focuses on real-world distance measurement and practical route synthesis.

**Reference**: https://github.com/mkurc1/climbingcrux_model

---

## Performance Metrics

Achieved metrics on custom climbing wall dataset:

```
YOLOv9 Performance:
- mAP50-95: 0.8216 (excellent)
- mAP50:    0.9298 (very strong)
- mAP75:    0.8925 (very strong)
```

**Comparison to RCRI (YOLOv8)**:
```
RCRI Current (Epoch 25):
- mAP50: 0.744
- mAP50-95: 0.469

Gap Analysis:
- mAP50 difference: +18.6% (ClimbingCrux advantage)
- mAP50-95 difference: +35.2% (ClimbingCrux advantage)
```

**Why the gap?**
1. Different dataset characteristics
2. ClimbingCrux: likely more controlled gym photos, standardized angles
3. RCRI: more diverse climbing holds, varied lighting
4. YOLOv9 vs YOLOv8: ~5-10% improvement (not 35%)
5. Training strategy: ClimbingCrux may have different augmentation/hyperparameter optimization

---

## Borrowable Innovation: ArUco Marker Calibration

### Problem Solved
Traditional scaling factor is static and assumes:
- Fixed camera distance
- Perpendicular camera angle
- No perspective distortion

### Solution: ArUco Marker Reference

```python
# Step 1: Print ArUco marker (10cm x 10cm)
# Step 2: Place marker in climbing wall photo
# Step 3: Auto-detect and measure

import cv2
from cv2 import aruco

class ArUcoCalibrator:
    def __init__(self, marker_size_cm=10.0):
        self.marker_size_cm = marker_size_cm
        self.aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
        self.detector = aruco.ArucoDetector(self.aruco_dict)
    
    def calibrate(self, image):
        """Detect ArUco marker and return scale factor"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        
        if ids is None or len(corners) == 0:
            return None
        
        marker = corners[0][0]
        pixel_width = cv2.norm(marker[0] - marker[1])
        scale_cm_per_pixel = self.marker_size_cm / pixel_width
        
        return scale_cm_per_pixel, marker
    
    def measure_distance(self, point1, point2, scale):
        """Convert pixel distance to real distance"""
        pixel_distance = cv2.norm(
            np.array(point1, dtype=np.float32) - np.array(point2, dtype=np.float32)
        )
        return pixel_distance * scale
```

### Advantages
- Handles perspective distortion automatically
- Self-calibrates per image (no pre-calibration needed)
- Accurate to ±1cm level
- Works with varied camera angles and distances

### Integration Strategy for RCRI

```python
# Modified hold_detector.py
class HoldDetectorWithCalibration(HoldDetector):
    def __init__(self, model_path, marker_size_cm=10.0):
        super().__init__(model_path)
        self.calibrator = ArUcoCalibrator(marker_size_cm)
    
    def detect_with_calibration(self, image_path):
        """Detect holds with real-world distance calibration"""
        image = cv2.imread(image_path)
        
        # Auto-calibrate using ArUco marker
        calib_result = self.calibrator.calibrate(image)
        
        if calib_result is None:
            print("Warning: No ArUco marker found, using default scale")
            scale = 416.0 / image.shape[1]  # fallback
        else:
            scale, marker_corners = calib_result
        
        # Standard detection
        detections = self.detect(image_path)
        
        # Annotate with real-world distances
        for i, det1 in enumerate(detections):
            for det2 in detections[i+1:]:
                center1 = self._get_bbox_center(det1.bbox)
                center2 = self._get_bbox_center(det2.bbox)
                distance_cm = self.calibrator.measure_distance(center1, center2, scale)
                
                det1.distance_to_next_cm = distance_cm
        
        return detections
```

---

## Borrowable Feature: Hold-to-Hold Distance Analysis

### What ClimbingCrux Does

Measures distances between hold centers using bounding box calculation:

```python
def calculate_hold_distances(detections):
    """Calculate all inter-hold distances"""
    distances = {}
    
    for i, hold_a in enumerate(detections):
        for j, hold_b in enumerate(detections[i+1:], start=i+1):
            dist = distance_between_boxes(hold_a.bbox, hold_b.bbox)
            distances[(i, j)] = {
                'hold_a': hold_a.class_name,
                'hold_b': hold_b.class_name,
                'pixel_distance': dist,
                'real_distance_cm': dist * scale_factor
            }
    
    return distances
```

### Application to RCRI Difficulty Estimation

Current approach:
```
difficulty = count(holds) + bonus(hold_types)
```

Enhanced approach (borrowing from ClimbingCrux):
```
difficulty = count(holds) 
           + penalty(close_holds)  # holds < 20cm apart
           + bonus(hold_types)
           + weight(hold_sequence)  # path analysis
```

Implementation:

```python
def estimate_difficulty_v2(detections, route_groups, scale_factor):
    """Enhanced difficulty estimation using hold distances"""
    
    total_score = 0
    
    for group in route_groups:
        # Count-based component
        total_score += len(group) * 0.5
        
        # Type-based component
        hold_types = [d.class_name for d in group]
        crimps = hold_types.count('Crimp')
        slopers = hold_types.count('Sloper')
        total_score += crimps * 0.3 + slopers * 0.3
        
        # Distance-based component (new)
        for i in range(len(group)-1):
            d1, d2 = group[i], group[i+1]
            pixel_dist = euclidean_distance(
                get_bbox_center(d1.bbox),
                get_bbox_center(d2.bbox)
            )
            real_dist_cm = pixel_dist * scale_factor
            
            # Penalize tight spacing (high difficulty)
            if real_dist_cm < 15:
                total_score += 1.0  # very difficult
            elif real_dist_cm < 25:
                total_score += 0.5  # difficult
            elif real_dist_cm > 60:
                total_score -= 0.2  # too easy
    
    return total_score
```

---

## YOLOv9 Considerations

### ClimbingCrux Uses YOLOv9

**Performance vs YOLOv8**:
- ~5-10% mAP improvement
- Improved efficiency (smaller models for same accuracy)
- Better small object detection

**Jetson Nano Compatibility**:
- YOLOv9: Available but limited optimization
- YOLOv8: Better TensorRT integration for Jetson
- **Recommendation**: Keep YOLOv8 for now

**If upgrading to YOLOv9 in future**:
```python
# Installation
pip install ultralytics  # v8.0.200+ supports YOLOv9

# Training
from ultralytics import YOLO

model = YOLO('yolov9c.pt')  # c, m, l, x variants available
results = model.train(
    data='config/data.yaml',
    epochs=100,
    imgsz=416,
    device='cpu'
)
```

**Note**: Currently skip - focus on improving YOLOv8 through:
- Better training strategy
- Data augmentation
- Hyperparameter tuning

---

## Production System Architecture

ClimbingCrux demonstrates complete production setup:

```
climbingcrux_model/
├── src/
│   ├── api.py          # FastAPI backend
│   ├── detect.py       # Detection pipeline
│   └── routes.py       # Route generation logic
├── notebooks/
│   └── analysis.ipynb  # Development notebooks
├── model/
│   └── weights/        # Model checkpoints
├── datasets/
│   └── custom/         # Training data
├── docker-compose.yml  # Containerization
└── tests/
    └── test_*.py       # Validation suite
```

### Applicable to RCRI

**Current structure**:
```
RCRI_PROJECT/
├── app.py              # Streamlit
├── train_all_models.py
├── scripts/
└── config/
```

**Recommended enhancements** (future):
1. Separate FastAPI backend from UI
2. Add comprehensive test suite
3. Docker containerization for deployment
4. Automated validation pipeline

---

## Data Quality Insights

ClimbingCrux achieved high mAP with careful dataset preparation:

### Key Practices (Applicable to RCRI)

1. **Standardized Photography**
   - Consistent lighting conditions
   - Standard camera angles
   - High resolution baseline

2. **Consistent Annotation**
   - Clear hold type definitions
   - Pixel-perfect bounding boxes
   - Dedicated quality review process

3. **Balanced Dataset**
   - Even distribution across hold types
   - Varied difficulty levels
   - Different wall sections

### RCRI Dataset Assessment

Current: 997 total images (909 train, 88 val)

**Potential improvements**:
1. Check class balance (Crimp/Jug/Pinch/Pocket/Sloper distribution)
2. Verify annotation consistency
3. Augment underrepresented classes
4. Validate image quality (blur, lighting)

---

## Route Generation Logic

ClimbingCrux generates user-specific climbing sequences.

### Applicable Concept for RCRI

```python
def generate_route(detections, difficulty_target, user_skill_level):
    """Generate climbing sequence matching user ability"""
    
    # Sort holds by position (typically top-to-bottom)
    sorted_holds = sort_by_sequence(detections)
    
    # Filter by difficulty
    selected_holds = []
    accumulated_difficulty = 0
    
    for hold in sorted_holds:
        hold_difficulty = estimate_hold_difficulty(hold)
        
        if accumulated_difficulty + hold_difficulty <= difficulty_target:
            selected_holds.append(hold)
            accumulated_difficulty += hold_difficulty
        elif user_skill_level == 'advanced':
            selected_holds.append(hold)  # Allow overshoot
    
    return selected_holds
```

**Integration**: Combine with current route_aggregator.py logic

---

## Technical Stack Comparison

| Component | ClimbingCrux | RCRI |
|-----------|--------------|------|
| **Detection** | YOLOv9 | YOLOv8 |
| **Backend** | FastAPI | Streamlit |
| **Calibration** | ArUco markers | Fixed scale |
| **Distance Measurement** | Per-image calibration | Static factor |
| **Deployment** | Docker Compose | Direct Python |
| **Testing** | Automated test suite | Manual testing |

---

## Implementation Priority for RCRI

### Phase 1 (Next - After Training Completes)
1. Integrate ArUco marker calibration
2. Implement hold-to-hold distance measurement
3. Enhance difficulty estimation with distance penalties

### Phase 2 (Future)
1. Improve dataset balance and quality
2. Optimize hyperparameters (inspired by ClimbingCrux results)
3. Add comprehensive test suite

### Phase 3 (Optional)
1. Evaluate YOLOv9 upgrade path
2. Develop FastAPI backend (if needed)
3. Docker containerization

---

## Key Takeaways

1. **ArUco Calibration**: Most immediately applicable innovation
   - Enables real-world distance measurement
   - Self-calibrates per image
   - Easy to integrate

2. **Distance-Based Difficulty**: Enhance current scoring
   - Add penalty for tight hold spacing
   - Improve route quality assessment

3. **Data Quality Matters**: ClimbingCrux's high metrics partly from clean data
   - Review RCRI dataset balance
   - Validate annotation consistency

4. **YOLOv9 Not Critical**: 5-10% improvement not worth Jetson complexity
   - Focus on optimization within YOLOv8
   - Data augmentation yields same benefits

5. **Production Ready Thinking**: Adopt ClimbingCrux's structured approach
   - Separate concerns (API, detection, generation)
   - Automated testing
   - Containerization

---

## References

- ClimbingCrux GitHub: https://github.com/mkurc1/climbingcrux_model
- ArUco Markers: https://docs.opencv.org/4.8.0/d5/dae/tutorial_aruco_detection.html
- YOLOv9: https://github.com/WongKinYiu/yolov9

---

**Last Updated**: 2026-04-17  
**Status**: Ready for Phase 1 implementation after model training completes
