"""
Build a stance-pose retrieval library from The Way Up dataset.

Output: `data/way_up/stance_library.npz` containing:
  descriptors  (N, D)   normalised stance descriptors used as KNN keys
  poses        (N, 17, 3) YOLOv8 pose keypoints (x, y, conf) in IMAGE pixels
  meta         list of dicts (sample name, frame, limb-to-hold mapping, ...)

A "stance descriptor" is the geometric relationship between the four limbs
and the climber's bounding box, all normalised so the same descriptor matches
similar climbing positions regardless of camera scale or wall layout. The
descriptor is intentionally simple (Δx, Δy of each limb relative to body
centre, expressed in body-height units) so it generalises to images where
hold IDs are unknown.

Run:
    python3 scripts/build_pose_dataset.py data/way_up/dataset \
        --out data/way_up/stance_library.npz --stride 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from way_up_loader import (LIMB_KEYS, LIMB_FULL, FrameStance, VideoSample,
                            WayUpDataset, iterate_stance_frames)

# Lazy-imported in run() so this module is importable without ultralytics
# installed (e.g. on the Jetson).


# COCO indices for the keypoints we care about.
KP_NOSE = 0
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_HIP, KP_R_HIP = 11, 12
KP_L_WRIST, KP_R_WRIST = 9, 10
KP_L_ANKLE, KP_R_ANKLE = 15, 16

LIMB_TO_KP = {
    "lh": KP_L_WRIST, "rh": KP_R_WRIST,
    "lf": KP_L_ANKLE, "rf": KP_R_ANKLE,
}


def stance_descriptor(kpts: np.ndarray, vis_thr: float = 0.3) -> Optional[np.ndarray]:
    """Build a 14-dim normalised stance descriptor from 17 COCO keypoints.

    Layout: for each of (lh, rh, lf, rf), emit (Δx, Δy, visible_flag) relative
    to the body centre and scaled by body height; plus 2 extra dims for body
    tilt = (mid_shoulder.x - mid_hip.x, ...) normalised by body height.

    Returns None if the body itself is not visible enough (need both
    shoulders and at least one hip).
    """
    s_l, s_r = kpts[KP_L_SHOULDER], kpts[KP_R_SHOULDER]
    h_l, h_r = kpts[KP_L_HIP], kpts[KP_R_HIP]
    if s_l[2] < vis_thr or s_r[2] < vis_thr:
        return None
    if h_l[2] < vis_thr and h_r[2] < vis_thr:
        return None

    mid_shoulder = (s_l[:2] + s_r[:2]) / 2.0
    if h_l[2] >= vis_thr and h_r[2] >= vis_thr:
        mid_hip = (h_l[:2] + h_r[:2]) / 2.0
    elif h_l[2] >= vis_thr:
        mid_hip = h_l[:2]
    else:
        mid_hip = h_r[:2]
    body_centre = (mid_shoulder + mid_hip) / 2.0
    body_h = float(np.linalg.norm(mid_shoulder - mid_hip)) * 2.5  # torso ≈ 0.4×H
    if body_h < 1.0:
        return None

    parts = []
    for limb in LIMB_KEYS:
        kp = kpts[LIMB_TO_KP[limb]]
        if kp[2] >= vis_thr:
            parts.append((kp[0] - body_centre[0]) / body_h)
            parts.append((kp[1] - body_centre[1]) / body_h)
            parts.append(1.0)
        else:
            parts.append(0.0)
            parts.append(0.0)
            parts.append(0.0)
    parts.append((mid_shoulder[0] - mid_hip[0]) / body_h)
    parts.append((mid_shoulder[1] - mid_hip[1]) / body_h)
    return np.asarray(parts, dtype=np.float32)


def biggest_person(persons: List[dict]) -> Optional[dict]:
    """Pose detectors sometimes return spectators in the background; pick the
    person with the largest bbox (climbers are usually the central / largest
    target in this dataset)."""
    if not persons:
        return None
    return max(persons, key=lambda p: max(0, p["bbox"][2] - p["bbox"][0]) *
                                        max(0, p["bbox"][3] - p["bbox"][1]))


def run(args):
    from jetson_inference_lite import PoseInference

    pose_path = ROOT / "weights/jetson/pose_n_416.onnx"
    if not pose_path.exists():
        print(f"pose model not found: {pose_path}")
        sys.exit(1)
    print(f"loading pose model: {pose_path}")
    pose = PoseInference(str(pose_path), conf=0.25)

    print(f"loading Way Up dataset from: {args.root}")
    ds = WayUpDataset(args.root, prefer_downsampled=True)
    if len(ds) == 0:
        print("no videos found — aborting")
        sys.exit(1)
    print(f"found {len(ds)} videos")

    descriptors: List[np.ndarray] = []
    poses: List[np.ndarray] = []
    meta: List[dict] = []

    t_start = time.time()
    skipped_pose, skipped_descriptor = 0, 0

    for sample in ds:
        if not sample.use_records:
            continue
        f0 = min(r.start_frame for r in sample.use_records)
        f1 = max(r.end_frame for r in sample.use_records)
        cap = cv2.VideoCapture(str(sample.video_path))
        if not cap.isOpened():
            print(f"  [skip] cannot open {sample.video_path}")
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        cur = f0
        n_added = 0
        while cur <= f1:
            ret, frame = cap.read()
            if not ret:
                break
            if (cur - f0) % args.stride == 0:
                stance = sample.stance_at(cur)
                # require at least 1 limb engaged to be a useful sample
                engaged = sum(1 for v in stance.limb_to_hold.values() if v is not None)
                if engaged >= 1:
                    persons = pose.detect(frame)
                    person = biggest_person(persons)
                    if person is None:
                        skipped_pose += 1
                    else:
                        kp = np.asarray(person["keypoints"], dtype=np.float32)
                        desc = stance_descriptor(kp)
                        if desc is None:
                            skipped_descriptor += 1
                        else:
                            descriptors.append(desc)
                            poses.append(kp)
                            meta.append({
                                "video": sample.name,
                                "frame": cur,
                                "limb_to_hold": stance.limb_to_hold,
                                "bbox": [int(v) for v in person["bbox"]],
                                "person_conf": float(person["confidence"]),
                            })
                            n_added += 1
            cur += 1
        cap.release()
        elapsed = time.time() - t_start
        print(f"  {sample.name:24s} added={n_added:5d}  "
              f"total={len(descriptors):6d}  elapsed={elapsed:.0f}s")
        if args.max_videos and len(set(m['video'] for m in meta)) >= args.max_videos:
            break

    if not descriptors:
        print("no samples extracted; nothing to save")
        sys.exit(1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        descriptors=np.stack(descriptors).astype(np.float32),
        poses=np.stack(poses).astype(np.float32),
        meta=np.asarray(meta, dtype=object),
    )
    elapsed = time.time() - t_start
    print(f"\nsaved {len(descriptors)} samples to {out_path}  "
          f"({elapsed:.0f}s)")
    print(f"skipped: pose-not-detected={skipped_pose}, "
          f"descriptor-build-failed={skipped_descriptor}")
    counts = Counter(m["video"] for m in meta)
    for k, v in counts.most_common():
        print(f"  {k:24s} {v:5d} samples")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="Extracted Way Up dataset root")
    p.add_argument("--out", default="data/way_up/stance_library.npz",
                   help="Output .npz path")
    p.add_argument("--stride", type=int, default=10,
                   help="Sample every Nth frame within a video")
    p.add_argument("--max-videos", type=int, default=0,
                   help="Process at most this many videos (0 = all)")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
