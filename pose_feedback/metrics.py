"""Pose-derived climbing posture metrics.

These metrics are intentionally explainable heuristics.  They are not a
climbing-grade predictor; they turn a single 2D snapshot into actionable cues.
"""

import numpy as np

from pose_feedback.geometry import angle_degrees, clamp, distance, midpoint, visible


def compute_metrics(pose, image_shape, confidence_threshold=0.25):
    keypoints = pose.get("keypoints", {}) if pose else {}
    h, w = image_shape[:2]
    torso = _torso_length(keypoints, h, confidence_threshold)

    metrics = [
        _arm_extension_metric(keypoints, confidence_threshold),
        _body_centering_metric(keypoints, torso, confidence_threshold),
        _stance_width_metric(keypoints, torso, confidence_threshold),
        _compactness_metric(keypoints, w, h, torso, confidence_threshold),
    ]
    valid_scores = [m["score"] for m in metrics if m["score"] is not None]
    efficiency = int(round(float(np.mean(valid_scores)))) if valid_scores else 0
    return {
        "metrics": metrics,
        "posture_efficiency_score": efficiency,
        "confidence_note": _confidence_note(metrics),
    }


def _kp(keypoints, name, threshold):
    point = keypoints.get(name)
    return point if visible(point, threshold) else None


def _torso_length(keypoints, image_height, threshold):
    shoulder = midpoint([_kp(keypoints, "left_shoulder", threshold), _kp(keypoints, "right_shoulder", threshold)])
    hip = midpoint([_kp(keypoints, "left_hip", threshold), _kp(keypoints, "right_hip", threshold)])
    if shoulder and hip:
        return max(20.0, distance(shoulder, hip))
    return max(40.0, image_height * 0.18)


def _arm_extension_metric(keypoints, threshold):
    angles = []
    for side in ("left", "right"):
        shoulder = _kp(keypoints, side + "_shoulder", threshold)
        elbow = _kp(keypoints, side + "_elbow", threshold)
        wrist = _kp(keypoints, side + "_wrist", threshold)
        if shoulder and elbow and wrist:
            angle = angle_degrees(shoulder, elbow, wrist)
            if angle is not None:
                angles.append(angle)

    if not angles:
        return _missing("Arm Extension", "Need visible shoulders, elbows, and wrists.")

    avg_angle = float(np.mean(angles))
    if avg_angle <= 145:
        score = 45 + (avg_angle - 70) * 0.65
    else:
        score = 95 - max(0.0, avg_angle - 165) * 1.1
    score = clamp(score, 0, 100)
    return {
        "key": "arm_extension",
        "label": "Arm Extension",
        "value": "{:.0f} deg".format(avg_angle),
        "score": int(round(score)),
        "detail": "Average elbow angle across visible arms.",
    }


def _body_centering_metric(keypoints, torso, threshold):
    hips = midpoint([_kp(keypoints, "left_hip", threshold), _kp(keypoints, "right_hip", threshold)])
    contacts = [
        _kp(keypoints, "left_wrist", threshold),
        _kp(keypoints, "right_wrist", threshold),
        _kp(keypoints, "left_ankle", threshold),
        _kp(keypoints, "right_ankle", threshold),
    ]
    support = midpoint([p for p in contacts if p])
    if not hips or not support:
        return _missing("Body Centering", "Need hips plus at least one hand or foot keypoint.")

    offset = abs(float(hips["x"]) - float(support["x"]))
    normalized = offset / max(1.0, torso)
    score = clamp(100 - normalized * 70, 0, 100)
    return {
        "key": "body_centering",
        "label": "Hip / Body Centering",
        "value": "{:.2f} torso".format(normalized),
        "score": int(round(score)),
        "detail": "Horizontal hip offset from the visible hand/foot support center.",
    }


def _stance_width_metric(keypoints, torso, threshold):
    left = _kp(keypoints, "left_ankle", threshold)
    right = _kp(keypoints, "right_ankle", threshold)
    if not left or not right:
        return _missing("Stance Width", "Need both ankles.")

    width = abs(float(left["x"]) - float(right["x"]))
    ratio = width / max(1.0, torso)
    # Moderate width is useful; extremely narrow or over-split positions are less efficient.
    ideal = 1.15
    score = clamp(100 - abs(ratio - ideal) * 45, 0, 100)
    return {
        "key": "stance_width",
        "label": "Stance Width",
        "value": "{:.2f} torso".format(ratio),
        "score": int(round(score)),
        "detail": "Horizontal ankle distance normalized by torso length.",
    }


def _compactness_metric(keypoints, image_width, image_height, torso, threshold):
    names = [
        "left_wrist",
        "right_wrist",
        "left_ankle",
        "right_ankle",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
    ]
    points = [_kp(keypoints, name, threshold) for name in names]
    points = [p for p in points if p]
    if len(points) < 4:
        return _missing("Body Compactness", "Need at least four limb/torso keypoints.")

    xs = [float(p["x"]) for p in points]
    ys = [float(p["y"]) for p in points]
    spread = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5
    ratio = spread / max(1.0, torso)
    score = clamp(110 - ratio * 18, 0, 100)
    return {
        "key": "body_compactness",
        "label": "Body Compactness",
        "value": "{:.2f} torso".format(ratio),
        "score": int(round(score)),
        "detail": "Visible body spread normalized by torso length.",
    }


def _missing(label, detail):
    return {
        "key": label.lower().replace(" ", "_"),
        "label": label,
        "value": "N/A",
        "score": None,
        "detail": detail,
    }


def _confidence_note(metrics):
    missing = [m["label"] for m in metrics if m["score"] is None]
    if not missing:
        return "All MVP posture metrics had enough visible keypoints."
    return "Some metrics are skipped because keypoints are hidden: {}.".format(", ".join(missing))

