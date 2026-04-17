# Difficulty Scoring: Detailed Reference Guide

Comprehensive difficulty estimation techniques from ClimbingCrux and BoulderingRouteClassification projects.

---

## Overview

Two approaches to climbing difficulty scoring:

1. **Heuristic Approach** (ClimbingCrux): Rule-based scoring from hold properties
2. **ML Approach** (BoulderingRouteClassification): RNN-based classification from sequences

**Current RCRI**: Heuristic (recommended starting point)  
**Future Enhancement**: Hybrid approach combining both

---

## Project References

### Project 1: ClimbingCrux (Distance-Based Heuristics)
**GitHub**: https://github.com/mkurc1/climbingcrux_model  
**Key File**: https://github.com/mkurc1/climbingcrux_model/blob/main/src/routes.py  
**Approach**: Score based on hold count, type, and spacing

### Project 2: BoulderingRouteClassification (ML-Based)
**GitHub**: https://github.com/tonylay7/bouldering_route_classification  
**Key Algorithm**: Bidirectional GRU RNN  
**Performance**: 90.17% accuracy (binary), 63.24% accuracy (6-class)

---

## Heuristic Approach (ClimbingCrux)

### Basic Scoring Formula

```
Difficulty = base_score + type_bonus + spacing_penalty + sequencing_factor
```

### Component Details

#### 1. Base Score (Hold Count)

```python
def calculate_base_score(detections):
    """
    Each hold contributes to difficulty
    More holds = potentially harder route
    """
    return len(detections) * 0.5
```

**Reference**: ClimbingCrux `src/routes.py` line ~45

**Rationale**:
- Easier routes have fewer holds (less to climb)
- More holds require more power and endurance
- Weight: 0.5 points per hold

#### 2. Hold Type Bonus

```python
def calculate_type_bonus(detections):
    """
    Different hold types require different skills
    
    Hold Type Effects:
    - Crimp:  Requires grip strength (harder)
    - Sloper: Requires shoulder/arm strength (harder)
    - Pocket: Requires finger strength (medium)
    - Pinch:  Requires pinching motion (medium)
    - Jug:    Easy to grip (easier)
    """
    type_weights = {
        'Crimp': 0.5,    # Very challenging
        'Sloper': 0.4,   # Challenging
        'Pocket': 0.2,   # Medium
        'Pinch': 0.2,    # Medium
        'Jug': -0.1      # Easy (reduces difficulty)
    }
    
    total_bonus = 0
    for detection in detections:
        total_bonus += type_weights.get(detection.class_name, 0)
    
    return total_bonus
```

**Reference**: ClimbingCrux route synthesis logic

**Validated Weights** (from climbing pedagogy):
```
Crimp:  0.5  (requires precise, strong finger grip)
Sloper: 0.4  (bad leverage, requires shoulder strength)
Pocket: 0.2  (requires specific finger positioning)
Pinch:  0.2  (requires hand strength)
Jug:   -0.1  (positive hold, easier to grip)
```

#### 3. Spacing Penalty (Distance-Based)

```python
def calculate_spacing_penalty(detections, scale_factor):
    """
    Inter-hold distance affects difficulty
    
    Logic:
    - Tight holds (< 15cm): High difficulty (bad leverage)
    - Normal holds (15-40cm): Medium difficulty
    - Far holds (> 60cm): Low difficulty (easy reach)
    """
    
    penalty = 0
    
    for i in range(len(detections)-1):
        d1, d2 = detections[i], detections[i+1]
        
        # Calculate real distance
        pixel_distance = euclidean_distance(
            get_bbox_center(d1.bbox),
            get_bbox_center(d2.bbox)
        )
        real_distance_cm = pixel_distance * scale_factor
        
        # Apply distance penalty
        if real_distance_cm < 15:
            penalty += 1.0   # Very difficult
        elif real_distance_cm < 25:
            penalty += 0.5   # Difficult
        elif real_distance_cm < 40:
            penalty += 0.2   # Normal
        elif real_distance_cm > 70:
            penalty -= 0.2   # Too easy
    
    return penalty
```

**Distance Classification** (validated from climbing):
```
< 15cm:  1.0  - Very tight, requires precise footwork
15-25cm: 0.5  - Tight, difficult movement
25-40cm: 0.2  - Normal climbing
40-60cm: 0.0  - Comfortable reach
> 60cm: -0.2  - Too easy, could be seen as too simple
```

#### 4. Sequencing Factor

```python
def calculate_sequence_quality(detections):
    """
    Quality of hold sequence affects difficulty
    
    Factors:
    - Smooth progression (top to bottom)
    - Balanced left-right positioning
    - Varied hold types (not all same type)
    """
    
    score = 0
    
    # Check if route uses diverse hold types
    hold_types = [d.class_name for d in detections]
    unique_types = len(set(hold_types))
    score += unique_types * 0.1  # Diversity bonus
    
    # Check for balanced left-right distribution
    left_holds = sum(1 for d in detections if d.bbox[0] < image_width/2)
    right_holds = len(detections) - left_holds
    balance_ratio = min(left_holds, right_holds) / max(left_holds, right_holds)
    score += balance_ratio * 0.2  # Balance bonus
    
    return score
```

### Complete Implementation (ClimbingCrux Style)

```python
def estimate_difficulty_climbingcrux(detections, scale_factor, image_shape):
    """
    Complete heuristic difficulty estimation
    Based on ClimbingCrux approach
    
    Range: 0-20 (difficulty units)
    - 0-3:   Very Easy
    - 3-7:   Easy
    - 7-12:  Medium
    - 12-16: Hard
    - 16-20: Very Hard
    """
    
    if len(detections) == 0:
        return 0
    
    # Component 1: Base score (hold count)
    base = len(detections) * 0.5
    
    # Component 2: Type bonus
    type_weights = {
        'Crimp': 0.5, 'Sloper': 0.4, 'Pocket': 0.2,
        'Pinch': 0.2, 'Jug': -0.1
    }
    type_bonus = sum(type_weights.get(d.class_name, 0) for d in detections)
    
    # Component 3: Spacing penalty
    spacing_penalty = 0
    for i in range(len(detections)-1):
        d1, d2 = detections[i], detections[i+1]
        pixel_dist = euclidean_distance(
            get_bbox_center(d1.bbox),
            get_bbox_center(d2.bbox)
        )
        real_dist_cm = pixel_dist * scale_factor
        
        if real_dist_cm < 15:
            spacing_penalty += 1.0
        elif real_dist_cm < 25:
            spacing_penalty += 0.5
    
    # Component 4: Sequence quality
    hold_types = [d.class_name for d in detections]
    diversity = len(set(hold_types)) * 0.1
    
    # Total difficulty
    total = base + type_bonus + spacing_penalty + diversity
    
    return min(max(total, 0), 20)  # Clamp to 0-20 range
```

**Reference Implementation Location**:
- ClimbingCrux: https://github.com/mkurc1/climbingcrux_model/blob/main/src/routes.py#L85-L145

---

## ML Approach (BoulderingRouteClassification)

### RNN-Based Difficulty Classification

**GitHub**: https://github.com/tonylay7/bouldering_route_classification  
**Key Innovation**: Bidirectional GRU processes hold sequences

### Architecture Overview

```
Input Features
    ↓
Hold Detection (Mask R-CNN)
    ↓
Feature Extraction:
  - Hold Type (categorical: Crimp, Jug, etc.)
  - Hold Area (normalized pixels)
  - Inter-hold Distance
  - Direction Vector
    ↓
Sequence Normalization (by route height)
    ↓
Bidirectional GRU (32 units, 0.2 dropout)
    ↓
Dense Layer → Difficulty Class
    ↓
Output: V0-V17 (Hueco scale)
```

### Feature Engineering Details

```python
def extract_sequence_features(detections, scale_factor):
    """
    Extract features for RNN input
    
    Features per hold:
    1. Hold type (encoded: Crimp=0, Jug=1, etc.)
    2. Hold area (normalized)
    3. Distance to next hold
    4. Direction angle
    5. Height position
    """
    
    features = []
    
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        
        # Feature 1: Hold type (one-hot encoding)
        hold_type_mapping = {
            'Crimp': 0, 'Jug': 1, 'Pinch': 2,
            'Pocket': 3, 'Sloper': 4
        }
        hold_type = hold_type_mapping.get(det.class_name, 0)
        
        # Feature 2: Hold area (normalized)
        area = (x2 - x1) * (y2 - y1)
        area_normalized = area / (416 * 416)  # Normalize to input size
        
        # Feature 3: Distance to next hold (if exists)
        if i < len(detections) - 1:
            next_det = detections[i+1]
            next_x1, next_y1, next_x2, next_y2 = next_det.bbox
            
            center_current = ((x1+x2)/2, (y1+y2)/2)
            center_next = ((next_x1+next_x2)/2, (next_y1+next_y2)/2)
            
            pixel_distance = euclidean_distance(center_current, center_next)
            distance_cm = pixel_distance * scale_factor
            distance_normalized = distance_cm / 100  # Normalize to meters
        else:
            distance_normalized = 0
        
        # Feature 4: Direction angle
        if i < len(detections) - 1:
            dy = next_y1 - y1
            dx = next_x1 - x1
            angle = np.arctan2(dy, dx) / np.pi  # Normalize to [-1, 1]
        else:
            angle = 0
        
        # Feature 5: Height position (normalized)
        height_normalized = (y1 + y2) / 2 / 416
        
        feature_vector = [
            float(hold_type),
            area_normalized,
            distance_normalized,
            angle,
            height_normalized
        ]
        features.append(feature_vector)
    
    return np.array(features)  # Shape: (num_holds, 5)
```

### RNN Model Architecture

```python
import tensorflow as tf
from tensorflow.keras.layers import GRU, Bidirectional, Dense, Dropout
from tensorflow.keras.models import Sequential

def build_difficulty_classifier():
    """
    Build bidirectional GRU for difficulty classification
    
    Reference: BoulderingRouteClassification model
    https://github.com/tonylay7/bouldering_route_classification
    """
    
    model = Sequential([
        # Bidirectional GRU layer
        Bidirectional(GRU(32, return_sequences=False)),
        
        # Dropout for regularization
        Dropout(0.2),
        
        # Dense layers
        Dense(16, activation='relu'),
        Dropout(0.2),
        Dense(8, activation='relu'),
        
        # Output: 6-class classification (V0-V5 or similar)
        Dense(6, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
```

**Performance Metrics**:
```
Binary Classification (Easy vs Hard):
- F1 Score: 0.882
- Accuracy: 90.17%

6-Class Classification (V0-V5):
- F1 Score: 0.424
- Accuracy: 63.24%

Implication: Binary is more reliable than multi-class
```

### Training Data Format

```python
# Input shape for RNN
X_train shape: (num_routes, max_holds, 5)  # (N, 20, 5)
y_train shape: (num_routes, 6)             # One-hot encoded difficulty

# Example single route
route_features = [
    [0, 0.15, 0.25, 0.2, 0.1],    # Hold 1: Crimp, area=0.15, dist=0.25m
    [1, 0.22, 0.28, 0.3, 0.2],    # Hold 2: Jug
    [0, 0.18, 0.30, 0.1, 0.3],    # Hold 3: Crimp
    ...
]
```

---

## Hybrid Approach (Recommended for RCRI)

Combine both methods for best results:

```python
def estimate_difficulty_hybrid(detections, scale_factor, image_shape, ml_model=None):
    """
    Hybrid difficulty estimation
    
    Step 1: Calculate heuristic score (always available)
    Step 2: If ML model available, get RNN prediction
    Step 3: Blend results with weights
    """
    
    # Heuristic score (0-20)
    heuristic_score = estimate_difficulty_climbingcrux(
        detections, scale_factor, image_shape
    )
    
    # ML prediction (if model available)
    if ml_model is not None:
        features = extract_sequence_features(detections, scale_factor)
        features_padded = pad_sequences([features], maxlen=20)
        
        prediction = ml_model.predict(features_padded)
        predicted_class = np.argmax(prediction[0])
        ml_score = predicted_class * 3.3  # Convert 0-5 to 0-16.5 range
    else:
        ml_score = heuristic_score  # Fallback
    
    # Blend scores
    final_score = 0.6 * heuristic_score + 0.4 * ml_score
    
    return final_score
```

---

## Implementation Roadmap for RCRI

### Phase 1 (Current)
✓ Implement heuristic approach (ClimbingCrux style)
- ✓ Base score from hold count
- ✓ Type bonuses
- Add spacing penalty (requires ArUco calibration)
- Add sequence quality factor

### Phase 2 (After training models)
- [ ] Collect difficulty labels on test set
- [ ] Train RNN model (BoulderingRouteClassification approach)
- [ ] Validate binary classification (easy/hard)
- [ ] Integrate ML predictions

### Phase 3 (Optional)
- [ ] Deploy hybrid model
- [ ] Fine-tune weights (0.6/0.4 blend)
- [ ] Handle edge cases

---

## Testing & Validation

### Heuristic Approach Validation

```python
def validate_heuristic_scores():
    """
    Manual test cases for difficulty scoring
    """
    
    test_cases = [
        # (holds, types, description, expected_difficulty)
        (2, ['Jug', 'Jug'], "Very easy 2-hold jug route", 0.5),
        (5, ['Crimp', 'Crimp', 'Crimp', 'Sloper', 'Jug'], "Medium 5-hold with crimps", 2.0),
        (10, ['Crimp']*10, "Hard 10-hold all-crimp route", 5.5),
    ]
    
    for holds, types, desc, expected in test_cases:
        # Create mock detections
        detections = [
            type_('Detection', (object,), {
                'bbox': (i*50, i*50, i*50+30, i*50+30),
                'class_name': t
            })()
            for i, t in enumerate(types)
        ]
        
        score = estimate_difficulty_climbingcrux(
            detections, scale_factor=0.1, image_shape=(416, 416)
        )
        
        print(f"{desc}: {score:.1f} (expected ~{expected})")
```

### ML Approach Validation

```python
# BoulderingRouteClassification uses:
# - Cross-validation (K-fold)
# - F1 Score for multi-class evaluation
# - Confusion matrix for error analysis

# Reference: https://github.com/tonylay7/bouldering_route_classification/blob/main/evaluation.py
```

---

## Calibration Values Reference

| Parameter | Value | Source | Note |
|-----------|-------|--------|------|
| Crimp weight | 0.5 | Climbing pedagogy | Highest difficulty |
| Sloper weight | 0.4 | Climbing pedagogy | Second highest |
| Tight distance penalty | 1.0 | Distance < 15cm | Requires precise footwork |
| Normal distance | 0.2 | Distance 25-40cm | Standard climbing |
| Base per hold | 0.5 | Route length | Standard metric |

---

## References

### ClimbingCrux Distance-Based Heuristics
- GitHub: https://github.com/mkurc1/climbingcrux_model
- File: https://github.com/mkurc1/climbingcrux_model/blob/main/src/routes.py
- Study: Hold spacing logic and sequence generation

### BoulderingRouteClassification RNN Approach
- GitHub: https://github.com/tonylay7/bouldering_route_classification
- Algorithm: Bidirectional GRU
- Performance: 90.17% binary accuracy, 63.24% multi-class

### Related Documentation
- Hueco V-Scale: https://en.wikipedia.org/wiki/Grade_(bouldering)#Hueco_Tanks_Open_Circuit
- RNN Sequence Processing: https://keras.io/api/layers/recurrent_layers/gru/
- Feature Engineering: https://scikit-learn.org/stable/modules/preprocessing.html

---

**Last Updated**: 2026-04-17  
**Status**: Heuristic approach ready for Phase 1  
**Next Step**: Implement spacing penalty after ArUco integration
