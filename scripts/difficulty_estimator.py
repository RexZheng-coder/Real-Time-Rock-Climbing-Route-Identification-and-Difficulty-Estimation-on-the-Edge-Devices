"""
Climbing Route Difficulty Estimator v3

Calibrated scoring formula (0-10 scale):
  D = w1*type + w2*size + w3*spacing + w4*count + w5*span + w6*continuity
  D_final = D * wall_angle_multiplier

Key calibration principle:
  - A typical indoor V0 route (10 jugs, vertical, ~150cm spacing) should score ~1.5
  - A typical V5 route (6 crimps/slopers, overhang, traversal) should score ~5.5
  - All sub-scores use RELATIVE metrics (ratios) not absolute pixel values

References:
  - Dobles (2017) "ML Methods for Climbing Route Classification" Stanford CS229
  - Phillips et al. (2024) "Addressing grading bias in rock climbing" Frontiers in Sport
  - RIC Scale (Risk-Intensity-Complexity) used by professional route setters
"""

import numpy as np


class GradeMapper:
    """Map difficulty score (0-10) to V-grade (V0-V10)"""

    GRADE_BOUNDARIES = {
        'V0': (0.0, 2.0),
        'V1': (2.0, 2.8),
        'V2': (2.8, 3.5),
        'V3': (3.5, 4.2),
        'V4': (4.2, 5.0),
        'V5': (5.0, 6.0),
        'V6': (6.0, 7.0),
        'V7': (7.0, 7.8),
        'V8': (7.8, 8.6),
        'V9': (8.6, 9.3),
        'V10': (9.3, 10.0),
    }

    @classmethod
    def score_to_grade(cls, score: float) -> str:
        score = max(0.0, min(10.0, score))
        for grade, (low, high) in cls.GRADE_BOUNDARIES.items():
            if low <= score < high or (grade == 'V10' and score >= high):
                return grade
        return 'V10'

    @classmethod
    def get_grade_description(cls, grade: str) -> str:
        descriptions = {
            'V0': 'Beginner - basic movements',
            'V1': 'Easy - simple techniques',
            'V2': 'Simple - basic combinations',
            'V3': 'Moderate - requires strength',
            'V4': 'Difficult - requires technique',
            'V5': 'Hard - advanced technique',
            'V6': 'Very hard - expert technique',
            'V7': 'Pro level - elite',
            'V8': 'Elite - master candidate',
            'V9': 'Master - top climbers',
            'V10': 'World class',
        }
        return descriptions.get(grade, 'Unknown')


# Hold type difficulty on 0-10 scale.
# Volume is rated below Jug because in practice 90%+ of volumes in indoor gyms are
# used as feet — large stable platforms make moves easier, not harder. Higher-grade
# routes do use volumes as slopey hand features, but the baseline assumption for
# auto-scoring should be "free foot".
HOLD_TYPE_DIFFICULTY = {
    'Volume': 0.8,      # Mostly foot platforms in indoor settings — easier than jugs
    'Jug': 1.0,         # Large, easy to grip
    'Crimp': 4.5,       # Small edge, requires finger strength
    'Pocket': 5.5,      # Finger strength needed
    'Pinch': 6.5,       # Grip strength needed
    'Sloper': 8.0,      # Friction-dependent, hardest
}

# Unknown holds default to a low-medium score. Indoor gyms are mostly populated by
# jugs and small features; most "Unknown" detections are jugs/crimps the Stage-2
# classifier wasn't confident about. Defaulting to mean(all_types) = ~4.4 inflates
# the score for any route with many unclassified holds.
_UNKNOWN_DIFFICULTY = 2.5

# Wall angle multipliers
WALL_ANGLE_OPTIONS = {
    'Slab (<90)': 0.75,
    'Vertical (90)': 1.0,
    'Slight overhang (100-110)': 1.2,
    'Overhang (110-130)': 1.4,
    'Steep overhang (130-150)': 1.7,
    'Roof (>150)': 2.0,
}


class DifficultyEstimator:
    """
    Estimate climbing route difficulty from detected holds.

    All sub-scores are calibrated so that:
    - A typical V0 indoor route scores ~1.5
    - A typical V5 indoor route scores ~5.5
    - Scores are relative (ratios between holds), not absolute pixel values
    """

    DEFAULT_WEIGHTS = {
        'hold_type': 0.32,       # Most reliable signal — what kind of grip is it
        'hold_size_ratio': 0.05, # Noisy — bbox sizes don't track grip difficulty cleanly
        'spacing': 0.25,         # Key factor: reach distance between holds
        'hold_count': 0.10,      # Fewer holds per route = harder
        'lateral_span': 0.13,    # Horizontal traversal
        'continuity': 0.15,      # Path zigzag / direction changes
    }

    CONFIDENCE_THRESHOLD = 0.1

    def __init__(self, weights=None):
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()

    @staticmethod
    def _normalize_detections(detections):
        normalized = []
        for d in detections:
            if hasattr(d, 'to_dict'):
                normalized.append(d.to_dict())
            elif isinstance(d, dict):
                normalized.append(d)
            else:
                normalized.append({
                    'class_name': getattr(d, 'class_name', 'Unknown'),
                    'confidence': getattr(d, 'confidence', 0),
                    'bbox': getattr(d, 'bbox', [0, 0, 0, 0]),
                })
        return normalized

    def estimate_from_detections(self, detections, image_shape, wall_angle='Vertical (90)'):
        """
        Estimate difficulty from hold detections.

        Returns:
            (score, feature_breakdown) where score is 0-10
        """
        if not detections or len(detections) < 2:
            return 0.0, {'note': 'insufficient detections'}

        dets = self._normalize_detections(detections)
        dets = [d for d in dets if d.get('confidence', 0) >= self.CONFIDENCE_THRESHOLD]

        if len(dets) < 2:
            return 0.0, {'note': 'insufficient high-confidence detections'}

        h, w = image_shape

        # Sort bottom-to-top (bottom of image = start of climb)
        dets = sorted(dets, key=lambda d: -(d['bbox'][1] + d['bbox'][3]) / 2)

        features = {}
        features['hold_type'] = self._score_hold_types(dets)
        features['hold_size_ratio'] = self._score_hold_size_ratio(dets)
        features['spacing'] = self._score_spacing(dets)
        features['hold_count'] = self._score_hold_count(dets)
        features['lateral_span'] = self._score_lateral_span(dets)
        features['continuity'] = self._score_continuity(dets)

        # Weighted sum
        raw_score = sum(features[k] * self.weights[k] for k in self.weights if k in features)

        # Apply wall angle
        angle_mult = WALL_ANGLE_OPTIONS.get(wall_angle, 1.0)
        final_score = max(0.0, min(10.0, raw_score * angle_mult))

        features['wall_angle_multiplier'] = angle_mult
        features['raw_score'] = raw_score

        return final_score, features

    def _score_hold_types(self, dets):
        """Average hold type difficulty. Unknown = mean of known types."""
        scores = []
        for d in dets:
            name = d.get('class_name', 'Unknown')
            scores.append(HOLD_TYPE_DIFFICULTY.get(name, _UNKNOWN_DIFFICULTY))
        return float(np.mean(scores))

    def _score_hold_size_ratio(self, dets):
        """
        Size VARIATION among gripping holds (not absolute size).
        Mixed sizes = harder (requires adapting grip).
        All same size = easier.

        Volumes are excluded — they're structural features, not grip variations.
        Including them would falsely inflate variance for any route with a volume.
        """
        areas = []
        for d in dets:
            if d.get('class_name') == 'Volume':
                continue
            bbox = d['bbox']
            area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            areas.append(area)

        if len(areas) < 2:
            return 3.0

        # Coefficient of variation (std/mean)
        cv = np.std(areas) / np.mean(areas) if np.mean(areas) > 0 else 0

        # Also: ratio of smallest to largest hold
        size_ratio = min(areas) / max(areas)

        # Subtract a "natural variation" baseline. A spread of cv ~0.2 and ratio ~0.6
        # is normal hold-set variety and shouldn't contribute difficulty.
        # cv < 0.20 = uniform                   -> 0
        # cv 0.30   = moderate variation        -> ~1.5
        # cv 0.50   = strong variation          -> ~4
        # cv 0.80+  = extreme (huge + tiny mix) -> ~7
        score = np.clip((cv - 0.20) * 12, 0, 7)
        ratio_penalty = np.clip((0.6 - size_ratio) * 5, 0, 4)

        return min(10, (score + ratio_penalty) / 2)

    def _score_spacing(self, dets):
        """
        Spacing between ADJACENT holds along route.
        Uses spacing relative to AVERAGE HOLD SIZE (not image size).
        This makes it resolution-independent.

        Ratio = avg_distance / avg_hold_diagonal
        - ratio < 3 = close together = easy (score 1-2)
        - ratio 3-6 = moderate reach = medium (score 3-5)
        - ratio 6-10 = long reach = hard (score 6-8)
        - ratio > 10 = very far = very hard (score 9-10)
        """
        centers = [((d['bbox'][0]+d['bbox'][2])/2, (d['bbox'][1]+d['bbox'][3])/2) for d in dets]

        if len(centers) < 2:
            return 3.0

        # Average hold diagonal (as size reference)
        diagonals = []
        for d in dets:
            bw = d['bbox'][2] - d['bbox'][0]
            bh = d['bbox'][3] - d['bbox'][1]
            diagonals.append((bw**2 + bh**2)**0.5)
        avg_diagonal = np.mean(diagonals) if diagonals else 50

        # Adjacent distances
        distances = []
        for i in range(len(centers) - 1):
            dx = centers[i+1][0] - centers[i][0]
            dy = centers[i+1][1] - centers[i][1]
            distances.append((dx**2 + dy**2)**0.5)

        avg_dist = np.mean(distances)
        max_dist = np.max(distances)

        # Ratio: distance / hold size
        avg_ratio = avg_dist / avg_diagonal if avg_diagonal > 0 else 5
        max_ratio = max_dist / avg_diagonal if avg_diagonal > 0 else 5

        # Map to difficulty. ratio < 1.5 is essentially adjacent holds (free) and
        # shouldn't add difficulty. Above that, scale steeply enough that genuine
        # long reaches dominate the route's score.
        # ratio 1.5 = adjacent       -> ~0
        # ratio 3.0 = moderate reach -> ~2.3
        # ratio 4.5 = long reach     -> ~4.5
        # ratio 6.0 = very long      -> ~6.8
        # ratio 8+   = dyno           -> 8+
        avg_score = np.clip((avg_ratio - 1.5) * 1.5, 0, 9)
        max_score = np.clip((max_ratio - 1.5) * 1.1, 0, 9)

        return avg_score * 0.7 + max_score * 0.3

    def _score_hold_count(self, dets):
        """
        Hold count difficulty.
        More holds on a route = easier (more options).
        Uses absolute count, not density.

        > 12 holds = easy (score 1)
        8-12 = moderate (score 3)
        5-8 = hard (score 5-6)
        3-4 = very hard (score 7-8)
        2 = extreme (score 9)
        """
        count = len(dets)

        if count >= 15:
            return 0.5
        elif count >= 12:
            return 1.5
        elif count >= 9:
            return 3.0
        elif count >= 7:
            return 4.5
        elif count >= 5:
            return 6.0
        elif count >= 4:
            return 7.5
        else:
            return 9.0

    def _score_lateral_span(self, dets):
        """
        Horizontal traversal relative to vertical height.
        Pure vertical route = easy, heavy traversal = harder.

        span_ratio = horizontal_span / vertical_span
        - ratio < 0.3 = mostly vertical (score 1)
        - ratio 0.3-0.8 = some traversal (score 3-5)
        - ratio > 0.8 = heavy traversal (score 6-8)
        """
        x_coords = [(d['bbox'][0]+d['bbox'][2])/2 for d in dets]
        y_coords = [(d['bbox'][1]+d['bbox'][3])/2 for d in dets]

        h_span = max(x_coords) - min(x_coords)
        v_span = max(y_coords) - min(y_coords)

        if v_span < 1:
            return 5.0  # Horizontal traverse

        span_ratio = h_span / v_span

        # Subtract a "natural drift" baseline: any vertical route sways a bit.
        # ratio < 0.3 = essentially vertical -> 0
        # ratio 0.6   = mild traversal       -> ~2
        # ratio 1.0   = clear traversal      -> ~4
        # ratio 1.5+  = heavy traversal      -> ~7
        return np.clip((span_ratio - 0.3) * 6, 0, 8)

    def _score_continuity(self, dets):
        """
        Path smoothness: how much direction changes between consecutive holds.
        Smooth path = easier, erratic = harder.
        """
        centers = [((d['bbox'][0]+d['bbox'][2])/2, (d['bbox'][1]+d['bbox'][3])/2) for d in dets]

        if len(centers) < 3:
            return 2.0

        angles = []
        for i in range(len(centers) - 2):
            v1 = (centers[i+1][0]-centers[i][0], centers[i+1][1]-centers[i][1])
            v2 = (centers[i+2][0]-centers[i+1][0], centers[i+2][1]-centers[i+1][1])

            mag1 = (v1[0]**2 + v1[1]**2)**0.5
            mag2 = (v2[0]**2 + v2[1]**2)**0.5

            if mag1 < 1 or mag2 < 1:
                continue

            cos_angle = (v1[0]*v2[0] + v1[1]*v2[1]) / (mag1 * mag2)
            cos_angle = max(-1, min(1, cos_angle))
            angle = np.arccos(cos_angle) * 180 / np.pi
            angles.append(angle)

        if not angles:
            return 2.0

        avg_angle = np.mean(angles)

        # Subtract a "normal zigzag" baseline (~25°). Real routes are never
        # perfectly straight, so small angles shouldn't add difficulty.
        # < 25°  = smooth/standard zigzag -> 0
        # 25-50° = moderate twisting       -> ~1.5
        # 50-90° = erratic                  -> ~3.5-6
        # > 100° = very erratic / backtrack -> 7+
        return np.clip((avg_angle - 25.0) / 13.0, 0, 7)

    @staticmethod
    def get_formula_text():
        return """
**Difficulty Score Formula (0-10):**

```
raw = 0.25 * hold_type + 0.10 * size_variation + 0.25 * spacing
    + 0.10 * hold_count + 0.15 * lateral_span + 0.15 * continuity

score = clamp(raw * wall_angle_multiplier, 0, 10)
```

**Factor Details:**

| Factor | Weight | How it works |
|--------|--------|--------------|
| Hold Type | 25% | Jug=1, Crimp=4.5, Pocket=5.5, Pinch=6.5, Sloper=8, Unknown=avg(4.7) |
| Size Variation | 10% | Coefficient of variation of hold sizes (mixed sizes = harder) |
| Spacing | 25% | Distance between adjacent holds / average hold size (resolution-independent) |
| Hold Count | 10% | Absolute number of holds (fewer = harder) |
| Lateral Span | 15% | Horizontal span / vertical span ratio (traversal = harder) |
| Continuity | 15% | Average direction change between consecutive holds |
| Wall Angle | mult | Slab=0.75x, Vertical=1.0x, Overhang=1.4x, Roof=2.0x |

**Key design: spacing uses hold-size-relative distance**, not pixel distance,
so the score is independent of image resolution and camera distance.

**References:**
- Dobles (2017) *ML Methods for Climbing Route Classification*, Stanford CS229
- Phillips et al. (2024) *Addressing grading bias in rock climbing*, Frontiers in Sport
- RIC Scale (Risk-Intensity-Complexity) by professional route setters
"""


if __name__ == "__main__":
    estimator = DifficultyEstimator()

    # Test 1: Easy V0 route - 10 jugs, vertical, close spacing
    easy = [
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [600, 1600, 680, 1680]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [580, 1450, 660, 1530]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [620, 1300, 700, 1380]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [590, 1150, 670, 1230]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [610, 1000, 690, 1080]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [630, 850, 710, 930]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [600, 700, 680, 780]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [620, 550, 700, 630]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [610, 400, 690, 480]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [600, 250, 680, 330]},
    ]

    score, feat = estimator.estimate_from_detections(easy, (1707, 1280))
    grade = GradeMapper.score_to_grade(score)
    print(f"Easy V0 (10 jugs, vertical): {grade} ({score:.1f}/10) [expected V0-V1]")
    for k, v in feat.items():
        print(f"  {k}: {v:.2f}")

    print()

    # Test 2: Hard V5-V6 route - 6 slopers/crimps, wide spacing, traverse
    hard = [
        {'class_name': 'Sloper', 'confidence': 0.8, 'bbox': [400, 1500, 460, 1560]},
        {'class_name': 'Crimp', 'confidence': 0.8, 'bbox': [700, 1200, 740, 1240]},
        {'class_name': 'Pinch', 'confidence': 0.8, 'bbox': [350, 900, 400, 950]},
        {'class_name': 'Sloper', 'confidence': 0.8, 'bbox': [650, 650, 710, 710]},
        {'class_name': 'Crimp', 'confidence': 0.8, 'bbox': [500, 400, 540, 440]},
        {'class_name': 'Sloper', 'confidence': 0.8, 'bbox': [600, 200, 650, 250]},
    ]

    score2, feat2 = estimator.estimate_from_detections(hard, (1707, 1280))
    grade2 = GradeMapper.score_to_grade(score2)
    print(f"Hard V5 (6 slopers/crimps, traverse): {grade2} ({score2:.1f}/10) [expected V5-V6]")
    for k, v in feat2.items():
        print(f"  {k}: {v:.2f}")

    print()

    # Test 3: Medium V3 route - 8 mixed holds
    medium = [
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [500, 1400, 580, 1480]},
        {'class_name': 'Crimp', 'confidence': 0.8, 'bbox': [550, 1200, 610, 1260]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [480, 1000, 560, 1080]},
        {'class_name': 'Unknown', 'confidence': 0.8, 'bbox': [520, 850, 580, 910]},
        {'class_name': 'Pinch', 'confidence': 0.8, 'bbox': [560, 680, 620, 740]},
        {'class_name': 'Unknown', 'confidence': 0.8, 'bbox': [500, 520, 560, 580]},
        {'class_name': 'Crimp', 'confidence': 0.8, 'bbox': [540, 370, 600, 430]},
        {'class_name': 'Jug', 'confidence': 0.8, 'bbox': [510, 220, 590, 300]},
    ]

    score3, feat3 = estimator.estimate_from_detections(medium, (1707, 1280))
    grade3 = GradeMapper.score_to_grade(score3)
    print(f"Medium V3 (8 mixed, some Unknown): {grade3} ({score3:.1f}/10) [expected V2-V4]")
    for k, v in feat3.items():
        print(f"  {k}: {v:.2f}")
