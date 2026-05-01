"""Pose and hold overlay drawing."""

import cv2

from pose_feedback.geometry import visible
from pose_feedback.schema import CONTACT_KEYPOINTS, SKELETON_EDGES


POSE_COLOR = (36, 214, 178)
POSE_ACCENT = (35, 113, 255)
HOLD_COLOR = (255, 172, 64)
MATCH_COLOR = (46, 220, 92)


def draw_pose_overlay(image_bgr, pose, detections=None, matches=None, confidence_threshold=0.25):
    output = image_bgr.copy()
    if detections:
        _draw_holds(output, detections)
    if pose:
        _draw_skeleton(output, pose.get("keypoints", {}), confidence_threshold)
        bbox = pose.get("bbox")
        if bbox:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(output, (x1, y1), (x2, y2), (35, 113, 255), 2)
            cv2.putText(output, "climber {:.0%}".format(pose.get("score", 0.0)), (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 113, 255), 2, cv2.LINE_AA)
    if matches:
        _draw_matches(output, pose, matches)
    return output


def _draw_holds(output, detections):
    for det in detections:
        det_dict = det.to_dict() if hasattr(det, "to_dict") else dict(det)
        bbox = det_dict.get("bbox")
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(output, (x1, y1), (x2, y2), HOLD_COLOR, 1)


def _draw_skeleton(output, keypoints, threshold):
    for a, b in SKELETON_EDGES:
        pa = keypoints.get(a)
        pb = keypoints.get(b)
        if visible(pa, threshold) and visible(pb, threshold):
            cv2.line(output, _point(pa), _point(pb), POSE_COLOR, 3, cv2.LINE_AA)
    for name, point in keypoints.items():
        if not visible(point, threshold):
            continue
        color = POSE_ACCENT if name in CONTACT_KEYPOINTS else POSE_COLOR
        cv2.circle(output, _point(point), 5, color, -1, cv2.LINE_AA)


def _draw_matches(output, pose, matches):
    if not pose:
        return
    keypoints = pose.get("keypoints", {})
    for key, match in matches.items():
        if match.get("status") not in ("inside", "near"):
            continue
        point = keypoints.get(key)
        hold = match.get("hold", {})
        bbox = hold.get("bbox")
        if not point or not bbox:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        center = (int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0)))
        cv2.rectangle(output, (x1, y1), (x2, y2), MATCH_COLOR, 2)
        cv2.line(output, _point(point), center, MATCH_COLOR, 2, cv2.LINE_AA)


def _point(point):
    return int(round(float(point["x"]))), int(round(float(point["y"])))

