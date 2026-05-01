"""
Loader for The Way Up dataset (Maschek & Schedl, CVPRW 2025).

Dataset Zenodo: https://doi.org/10.5281/zenodo.15196866 (record 15196867)
License: CC-BY-4.0

Schema (from the paper, exact JSON layout confirmed at runtime):
  - 22 annotated climbing videos on a 0-degree, 8.5 m indoor wall
  - Per-video hold bounding boxes in pixel coordinates (one set per video
    because the wall is filmed from slightly different angles each time)
  - Per-climb usage records: (extremity, hold_id, start_frame, end_frame,
    [occlusion_ranges])
      extremity in {lh, rh, lf, rf}
      hold_id is a numeric id, or "w" for wall contact (e.g. starting on
      the floor before the climb begins)
  - 4-point homography per video so pixel positions can be projected to
    real-world coordinates on the wall
  - Original videos: 4K @ 50 fps; downsampled: 720x1280 @ 25 fps
    (the loader prefers the downsampled copy when available; switch with
    `prefer_downsampled=False`)

Top-level entrypoint: WayUpDataset(root) yields VideoSample objects, each
of which exposes the climbing motion as a sequence of "stance frames"
(LF / RF / LH / RH each pinned to a hold_id at every frame). This is the
exact (state -> pose) target the beta_recommender wants.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


LIMB_KEYS = ("lh", "rh", "lf", "rf")
LIMB_FULL = {
    "lh": "left_hand", "rh": "right_hand",
    "lf": "left_foot", "rf": "right_foot",
}


@dataclass
class HoldBox:
    """One annotated hold on the wall (per video)."""
    hold_id: int
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0


@dataclass
class HoldUseRecord:
    """One contiguous use of a hold by one extremity."""
    extremity: str           # "lh" / "rh" / "lf" / "rf"
    hold_id: int | str       # int or "w" (wall)
    start_frame: int
    end_frame: int
    occlusions: List[Tuple[int, int]] = field(default_factory=list)

    def is_visible_at(self, frame: int) -> bool:
        """True iff this record covers `frame` AND `frame` is not in any
        of its occlusion intervals.
        """
        if not (self.start_frame <= frame <= self.end_frame):
            return False
        for s, e in self.occlusions:
            if s <= frame <= e:
                return False
        return True


@dataclass
class FrameStance:
    """Snapshot of all four limbs at one frame.

    Each limb's value is either a hold id (int), the literal "w" (wall),
    or None (limb is occluded / not yet engaged in this video's climb).
    """
    frame: int
    limb_to_hold: Dict[str, Optional[int | str]]


@dataclass
class VideoSample:
    """One annotated climb."""
    name: str                                     # e.g. "video_07"
    video_path: Path
    fps: float
    width: int
    height: int
    holds: List[HoldBox]
    use_records: List[HoldUseRecord]
    homography: Optional[np.ndarray] = None       # 3x3, pixel -> wall (or None)

    def hold_by_id(self, hid) -> Optional[HoldBox]:
        for h in self.holds:
            if h.hold_id == hid:
                return h
        return None

    def stance_at(self, frame: int) -> FrameStance:
        """Resolve the (lh, rh, lf, rf) -> hold-id mapping at `frame`."""
        out: Dict[str, Optional[int | str]] = {k: None for k in LIMB_KEYS}
        for r in self.use_records:
            if r.is_visible_at(frame) and out[r.extremity] is None:
                out[r.extremity] = r.hold_id
        return FrameStance(frame=frame, limb_to_hold=out)

    def annotated_frames(self) -> Iterator[int]:
        """Iterate over every frame where at least one limb is engaged."""
        if not self.use_records:
            return iter([])
        f0 = min(r.start_frame for r in self.use_records)
        f1 = max(r.end_frame for r in self.use_records)
        return iter(range(f0, f1 + 1))


# ---------------------------------------------------------------------------
# Annotation parsing
#
# The exact on-disk layout is confirmed once dataset.zip is extracted. Until
# then, we keep three fall-back parsing strategies:
#   - JSON-per-video           ./annotations/<name>.json
#   - JSON-with-everything     ./annotations.json
#   - CSV table                ./annotations/<name>.csv (one row per use record)
#
# `WayUpDataset` tries each strategy in turn, so layout shifts in v1.x of
# the upload won't break the loader.
# ---------------------------------------------------------------------------

def _coerce_hold_id(v):
    """Hold IDs are sometimes stored as int strings ('17') and sometimes as
    'w' for a wall contact. Keep ints as ints, leave 'w' alone, and let
    junk float through as the original string for diagnostic visibility.
    """
    if v is None:
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    s = str(v).strip().lower()
    if s == "w":
        return "w"
    try:
        return int(s)
    except ValueError:
        return s


def _parse_json_record(name: str, video_path: Path, payload: dict) -> VideoSample:
    """Parse a single video's JSON annotation block."""
    holds = [
        HoldBox(hold_id=int(h["id"]),
                bbox=tuple(int(v) for v in h["bbox"]))
        for h in payload.get("holds", [])
    ]
    use_records = []
    for r in payload.get("use_records", []) + payload.get("usage", []):
        use_records.append(HoldUseRecord(
            extremity=r["extremity"].lower(),
            hold_id=_coerce_hold_id(r.get("hold_id", r.get("hold"))),
            start_frame=int(r["start_frame"]),
            end_frame=int(r["end_frame"]),
            occlusions=[
                (int(s), int(e)) for s, e in r.get("occlusions", [])
            ],
        ))
    H = payload.get("homography")
    return VideoSample(
        name=name,
        video_path=video_path,
        fps=float(payload.get("fps", 25.0)),
        width=int(payload.get("width", 1280)),
        height=int(payload.get("height", 720)),
        holds=holds,
        use_records=use_records,
        homography=np.asarray(H, dtype=np.float64) if H is not None else None,
    )


def _scan_videos(root: Path, prefer_downsampled: bool = True) -> Dict[str, Path]:
    """Map video name -> mp4 path. If both 4K and 720p versions exist for the
    same name, pick by `prefer_downsampled`.
    """
    out: Dict[str, Path] = {}
    for p in root.rglob("*.mp4"):
        stem = p.stem
        # heuristic: downsampled clips often live in a folder named ".../720"
        # or have a filename suffix like "_720p" / "_25fps".
        is_down = ("720" in p.parts) or ("downsampled" in p.parts) or \
                  ("720" in stem) or ("25fps" in stem)
        existing = out.get(stem)
        if existing is None:
            out[stem] = p
            continue
        existing_is_down = ("720" in existing.parts) or \
                           ("downsampled" in existing.parts) or \
                           ("720" in existing.stem) or ("25fps" in existing.stem)
        if prefer_downsampled and is_down and not existing_is_down:
            out[stem] = p
        elif not prefer_downsampled and not is_down and existing_is_down:
            out[stem] = p
    return out


class WayUpDataset:
    """Top-level loader.

    Usage:
        ds = WayUpDataset("data/way_up/dataset")
        for sample in ds:
            print(sample.name, len(sample.holds), len(sample.use_records))
    """

    def __init__(self, root: str | Path, prefer_downsampled: bool = True):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"WayUp dataset root not found: {self.root}")
        self.prefer_downsampled = prefer_downsampled
        self._videos = _scan_videos(self.root, prefer_downsampled)
        self._samples: List[VideoSample] = []
        self._load()

    def _load(self) -> None:
        # Strategy A: one combined JSON file at the root
        for candidate in [self.root / "annotations.json",
                          self.root / "labels.json",
                          self.root / "ground_truth.json"]:
            if candidate.exists():
                payload = json.loads(candidate.read_text())
                # payload may be {video_name: {...}} or [{...}]
                if isinstance(payload, dict):
                    for name, sub in payload.items():
                        vp = self._videos.get(name)
                        if vp is None:
                            print(f"  [warn] no video for annotation '{name}'")
                            continue
                        self._samples.append(_parse_json_record(name, vp, sub))
                elif isinstance(payload, list):
                    for entry in payload:
                        name = entry.get("name") or entry.get("video")
                        vp = self._videos.get(name)
                        if vp is None:
                            print(f"  [warn] no video for annotation '{name}'")
                            continue
                        self._samples.append(_parse_json_record(name, vp, entry))
                return

        # Strategy B: one JSON per video in ./annotations or ./labels
        for ann_dir in [self.root / "annotations", self.root / "labels"]:
            if not ann_dir.exists():
                continue
            for jp in sorted(ann_dir.glob("*.json")):
                name = jp.stem
                vp = self._videos.get(name)
                if vp is None:
                    print(f"  [warn] no video for annotation '{name}'")
                    continue
                payload = json.loads(jp.read_text())
                self._samples.append(_parse_json_record(name, vp, payload))
            if self._samples:
                return

        # Strategy C: CSV per video. Loader stub — to be filled in once we
        # know the column header layout. For now we just warn so the user
        # can adapt.
        csv_files = list(self.root.rglob("*.csv"))
        if csv_files:
            print(f"  [warn] only CSV annotations found ({len(csv_files)} files); "
                  f"the JSON paths are preferred. Drop a sample CSV in to extend "
                  f"this loader.")

        if not self._samples:
            print(f"  [warn] no annotations parsed under {self.root}. "
                  f"Files found: {[p.name for p in self.root.iterdir()][:20]}")

    def __iter__(self) -> Iterator[VideoSample]:
        return iter(self._samples)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, i: int) -> VideoSample:
        return self._samples[i]


# ---------------------------------------------------------------------------
# Convenience: enumerate (frame, stance) pairs across all samples for use as
# retrieval / training data.
# ---------------------------------------------------------------------------

def iterate_stance_frames(dataset: WayUpDataset,
                          stride: int = 5) -> Iterator[Tuple[VideoSample, int, FrameStance]]:
    """Yield (sample, frame_idx, FrameStance) tuples, sub-sampled by `stride`
    frames so neighbouring stances aren't redundant.
    """
    for sample in dataset:
        if not sample.use_records:
            continue
        f0 = min(r.start_frame for r in sample.use_records)
        f1 = max(r.end_frame for r in sample.use_records)
        for f in range(f0, f1 + 1, stride):
            yield sample, f, sample.stance_at(f)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("root", help="Path to extracted Way Up dataset root")
    p.add_argument("--summary", action="store_true",
                   help="Print one-line summary per video")
    args = p.parse_args()
    ds = WayUpDataset(args.root)
    print(f"loaded {len(ds)} videos")
    if args.summary:
        for s in ds:
            print(f"  {s.name:24s}  holds={len(s.holds):3d}  "
                  f"use_records={len(s.use_records):3d}  "
                  f"video={s.video_path.name}")
