"""Match wrists/ankles to detected climbing holds."""

from pose_feedback.geometry import bbox_center, distance, point_to_bbox_distance, visible
from pose_feedback.schema import CONTACT_KEYPOINTS


def match_contacts_to_holds(pose, detections, max_distance_px=90, confidence_threshold=0.25):
    keypoints = pose.get("keypoints", {}) if pose else {}
    matches = {}
    for name in CONTACT_KEYPOINTS:
        point = keypoints.get(name)
        if not visible(point, confidence_threshold):
            matches[name] = {"status": "missing", "label": label_for_contact(name)}
            continue
        match = nearest_hold(point, detections, max_distance_px=max_distance_px)
        if match is None:
            matches[name] = {
                "status": "unmatched",
                "label": label_for_contact(name),
                "point": compact_point(point),
            }
        else:
            matches[name] = match
            matches[name]["label"] = label_for_contact(name)
            matches[name]["point"] = compact_point(point)
    return matches


def nearest_hold(point, detections, max_distance_px=90):
    best = None
    for det in detections or []:
        det_dict = det.to_dict() if hasattr(det, "to_dict") else dict(det)
        bbox = det_dict.get("bbox")
        if not bbox:
            continue
        edge_distance = point_to_bbox_distance(point, bbox)
        center_distance = distance(point, bbox_center(bbox))
        inside = edge_distance <= 1e-6
        rank_distance = edge_distance if not inside else 0.0
        if best is None or rank_distance < best["rank_distance"]:
            best = {
                "status": "inside" if inside else "near",
                "rank_distance": rank_distance,
                "distance_px": int(round(center_distance)),
                "edge_distance_px": int(round(edge_distance)),
                "hold": {
                    "bbox": [int(v) for v in bbox],
                    "class_name": det_dict.get("class_name", "Hold"),
                    "confidence": round(float(det_dict.get("confidence", 0.0)), 3),
                    "color": det_dict.get("color", "unknown"),
                },
            }
    if best is None:
        return None
    if best["status"] != "inside" and best["edge_distance_px"] > max_distance_px:
        return None
    best.pop("rank_distance", None)
    return best


def compact_point(point):
    return {
        "x": int(round(float(point["x"]))),
        "y": int(round(float(point["y"]))),
        "score": round(float(point.get("score", 0.0)), 3),
    }


def label_for_contact(name):
    labels = {
        "left_wrist": "Left Hand",
        "right_wrist": "Right Hand",
        "left_ankle": "Left Foot",
        "right_ankle": "Right Foot",
    }
    return labels.get(name, name.replace("_", " ").title())

