"""
KNN retrieval over the stance library built by build_pose_dataset.py.

Use case: given a recommended-beta stance with 4 limb pixel positions on a
target image, find the most similar real climbing stance in the library and
warp its 17-keypoint pose onto the target image so the rendered stick figure
uses a real climber's posture.

Two stages:
  1. Build a stance_descriptor from the 4 target limb positions (and an
     estimated body height). Same descriptor format as the library so KNN
     comparisons are apples-to-apples.
  2. KNN against library.descriptors. Pick the best match, then warp its
     pose so the wrist/ankle keypoints land exactly on the target limbs
     (similarity transform fitted to the matched 4 keypoints).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

KP_L_WRIST, KP_R_WRIST = 9, 10
KP_L_ANKLE, KP_R_ANKLE = 15, 16

LIMB_TO_KP = {
    "left_hand": KP_L_WRIST, "right_hand": KP_R_WRIST,
    "left_foot": KP_L_ANKLE, "right_foot": KP_R_ANKLE,
}


@dataclass
class RetrievalResult:
    pose: np.ndarray            # (17, 3)  warped to the target image's pixel space
    distance: float             # KNN distance in descriptor space
    source: dict                # meta record from the library (video, frame, ...)
    raw_pose: np.ndarray        # the matched library pose, BEFORE warping


def _target_descriptor(LH, RH, LF, RF) -> np.ndarray:
    """Build a descriptor matching the library schema, but using our target
    stance's 4 limb positions. We don't know the target body's shoulders /
    hips, so we approximate them.
    """
    LH = np.asarray(LH, dtype=np.float32)
    RH = np.asarray(RH, dtype=np.float32)
    LF = np.asarray(LF, dtype=np.float32)
    RF = np.asarray(RF, dtype=np.float32)
    mid_hand = (LH + RH) / 2.0
    mid_foot = (LF + RF) / 2.0
    body_centre = (mid_hand + mid_foot) / 2.0

    # Approximate shoulder mid ≈ 25% from mid_hand toward mid_foot,
    # mid_hip ≈ 75% along the same axis.
    mid_shoulder = mid_hand + 0.25 * (mid_foot - mid_hand)
    mid_hip = mid_hand + 0.75 * (mid_foot - mid_hand)
    body_h = float(np.linalg.norm(mid_shoulder - mid_hip)) * 2.5
    if body_h < 1.0:
        body_h = float(np.linalg.norm(mid_hand - mid_foot)) * 0.85
    if body_h < 1.0:
        body_h = 1.0

    parts = []
    for limb_pt in (LH, RH, LF, RF):
        parts.append((limb_pt[0] - body_centre[0]) / body_h)
        parts.append((limb_pt[1] - body_centre[1]) / body_h)
        parts.append(1.0)
    parts.append((mid_shoulder[0] - mid_hip[0]) / body_h)
    parts.append((mid_shoulder[1] - mid_hip[1]) / body_h)
    return np.asarray(parts, dtype=np.float32)


def _similarity_transform(src: np.ndarray, dst: np.ndarray):
    """Fit a 2D similarity transform (rotation + uniform scale + translation)
    that maps `src` -> `dst`. Both arrays are (M, 2) with M >= 2.

    Returns the 3x3 affine matrix (last row = [0,0,1]).
    """
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    # Sum of x_s*x_d + y_s*y_d / sum of x_s^2 + y_s^2
    denom = (src_c ** 2).sum()
    if denom < 1e-9:
        # All source points coincident — fall back to translation only
        s, theta = 1.0, 0.0
    else:
        # Use Procrustes-like solution
        a = (src_c[:, 0] * dst_c[:, 0] + src_c[:, 1] * dst_c[:, 1]).sum() / denom
        b = (src_c[:, 0] * dst_c[:, 1] - src_c[:, 1] * dst_c[:, 0]).sum() / denom
        s = float(np.hypot(a, b))
        theta = float(np.arctan2(b, a))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    # rotation+scale matrix
    R = np.array([[s * cos_t, -s * sin_t],
                  [s * sin_t,  s * cos_t]], dtype=np.float32)
    t = dst_mean - R @ src_mean
    M = np.eye(3, dtype=np.float32)
    M[:2, :2] = R
    M[:2, 2] = t
    return M


def _apply_affine(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 3x3 affine matrix to (N, 2) points."""
    homog = np.hstack([pts, np.ones((len(pts), 1))])
    out = (M @ homog.T).T
    return out[:, :2]


class StanceRetriever:
    """KNN over a precomputed stance library."""

    def __init__(self, library_path: str | Path):
        d = np.load(library_path, allow_pickle=True)
        self.descriptors = d["descriptors"]
        self.poses = d["poses"]
        self.meta = list(d["meta"])
        if self.descriptors.ndim != 2:
            raise ValueError("library.descriptors should be (N, D)")
        # Cache magnitudes for cosine fallback if needed (linear distance is fine)
        self._n = len(self.descriptors)

    def __len__(self):
        return self._n

    def query(self, LH, RH, LF, RF, k: int = 1) -> List[RetrievalResult]:
        """Return the top-k matching poses, warped to land exactly on the
        target 4 limb positions.
        """
        target = _target_descriptor(LH, RH, LF, RF)
        # L2 distance against the whole library — cheap, library is small.
        diff = self.descriptors - target[None, :]
        dists = np.einsum("ij,ij->i", diff, diff)
        idxs = np.argsort(dists)[:k]

        target_limb_pts = np.array([LH, RH, LF, RF], dtype=np.float32)
        results: List[RetrievalResult] = []
        for i in idxs:
            raw = self.poses[i]                      # (17, 3)
            src = np.array([
                raw[KP_L_WRIST, :2], raw[KP_R_WRIST, :2],
                raw[KP_L_ANKLE, :2], raw[KP_R_ANKLE, :2],
            ], dtype=np.float32)
            # Drop limbs that are not visible in the source pose so the
            # similarity fit doesn't get pulled toward nonsense (the
            # descriptor flag isn't authoritative because the descriptor
            # was emitted only when at least the body was visible).
            vis = np.array([raw[KP_L_WRIST, 2], raw[KP_R_WRIST, 2],
                            raw[KP_L_ANKLE, 2], raw[KP_R_ANKLE, 2]]) >= 0.3
            if vis.sum() >= 2:
                M = _similarity_transform(src[vis], target_limb_pts[vis])
            else:
                M = np.eye(3, dtype=np.float32)
            warped_xy = _apply_affine(M, raw[:, :2])
            warped = np.hstack([warped_xy, raw[:, 2:3]])  # keep confidence
            results.append(RetrievalResult(
                pose=warped.astype(np.float32),
                distance=float(dists[i]),
                source=dict(self.meta[i]),
                raw_pose=raw,
            ))
        return results


# COCO 17-keypoint skeleton edges (same as jetson_inference_lite.COCO_SKELETON)
COCO_SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4),
]


def render_retrieved_pose(image: np.ndarray, retrieved: RetrievalResult,
                          all_route_holds=None,
                          target_limbs: Optional[Dict[str, Tuple[float, float]]] = None,
                          status_text: Optional[str] = None) -> np.ndarray:
    """Draw the retrieved pose on `image` as a real-climber-style skeleton.

    Optionally show small markers at the original target limb positions so
    you can verify the warping landed on the right holds.
    """
    import cv2
    vis = image.copy()
    if all_route_holds is not None:
        for h in all_route_holds:
            cv2.rectangle(vis, (h.bbox[0], h.bbox[1]),
                          (h.bbox[2], h.bbox[3]), (220, 220, 220), 1)

    pose = retrieved.pose
    # Skeleton edges
    for a, b in COCO_SKELETON:
        if pose[a, 2] > 0.3 and pose[b, 2] > 0.3:
            cv2.line(vis,
                     (int(pose[a, 0]), int(pose[a, 1])),
                     (int(pose[b, 0]), int(pose[b, 1])),
                     (60, 200, 60), 4, lineType=cv2.LINE_AA)
    # Keypoints
    for x, y, c in pose:
        if c > 0.3:
            cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(vis, (int(x), int(y)), 5, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    # Annotate target hand/foot positions so the user can see how the warp
    # mapped them onto the route holds.
    if target_limbs:
        for name, pt in target_limbs.items():
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 11,
                       (0, 200, 255), 2, lineType=cv2.LINE_AA)

    if status_text:
        cv2.rectangle(vis, (0, 0), (340, 30), (0, 0, 0), -1)
        cv2.putText(vis, status_text, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                    lineType=cv2.LINE_AA)
    return vis
