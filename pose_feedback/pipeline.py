"""High-level snapshot pipeline for pose-assisted climbing feedback."""

from pose_feedback.backends.yolo_pose_onnx import YoloPoseOnnxBackend
from pose_feedback.feedback import generate_feedback
from pose_feedback.hold_matching import match_contacts_to_holds
from pose_feedback.metrics import compute_metrics
from pose_feedback.visualization import draw_pose_overlay


def analyze_pose_snapshot(
    image_bgr,
    pose_model_path,
    pose_conf=0.25,
    keypoint_conf=0.25,
    hold_detections=None,
    match_distance_px=90,
):
    backend = YoloPoseOnnxBackend(pose_model_path, conf=pose_conf, keypoint_conf=keypoint_conf)
    pose = backend.detect(image_bgr)
    if pose is None:
        overlay = draw_pose_overlay(image_bgr, None, detections=hold_detections)
        return {
            "pose_found": False,
            "pose": None,
            "metrics": [],
            "posture_efficiency_score": 0,
            "confidence_note": "No person passed the pose confidence threshold.",
            "feedback": ["No climber pose was detected. Try a clearer full-body snapshot."],
            "hold_matches": {},
            "overlay": overlay,
        }

    metric_result = compute_metrics(pose, image_bgr.shape[:2], confidence_threshold=keypoint_conf)
    matches = match_contacts_to_holds(
        pose,
        hold_detections or [],
        max_distance_px=match_distance_px,
        confidence_threshold=keypoint_conf,
    )
    feedback = generate_feedback(metric_result, matches)
    overlay = draw_pose_overlay(
        image_bgr,
        pose,
        detections=hold_detections,
        matches=matches,
        confidence_threshold=keypoint_conf,
    )
    return {
        "pose_found": True,
        "pose": pose,
        "metrics": metric_result["metrics"],
        "posture_efficiency_score": metric_result["posture_efficiency_score"],
        "confidence_note": metric_result["confidence_note"],
        "feedback": feedback,
        "hold_matches": matches,
        "overlay": overlay,
    }

