"""Natural-language climbing feedback from pose metrics and hold matches."""


def generate_feedback(metric_result, hold_matches):
    metrics = {m["key"]: m for m in metric_result.get("metrics", [])}
    messages = []

    arm = metrics.get("arm_extension")
    if arm and arm.get("score") is not None and arm["score"] < 65:
        messages.append("Try reaching through the elbows a little more before pulling; bent arms usually burn energy faster.")

    center = metrics.get("body_centering")
    if center and center.get("score") is not None and center["score"] < 70:
        messages.append("Shift the hips closer to the support center so the hands do less holding work.")

    stance = metrics.get("stance_width")
    compact = metrics.get("body_compactness")
    if stance and stance.get("score") is not None and stance["score"] < 65:
        messages.append("Adjust foot placement toward a more stable stance; very narrow or very wide feet can make the next move harder.")
    elif compact and compact.get("score") is not None and compact["score"] < 65:
        messages.append("Bring the body slightly more compact before moving; it may improve control on the next reach.")

    unmatched = [
        match.get("label", key)
        for key, match in (hold_matches or {}).items()
        if match.get("status") in ("unmatched", "missing")
    ]
    if unmatched and len(messages) < 3:
        messages.append("Visible contact confidence is low for {}; use a clearer side/front view for better hold matching.".format(", ".join(unmatched[:2])))

    if not messages:
        messages.append("Pose looks balanced in this snapshot; keep hips engaged and move from the feet before the next reach.")

    return messages[:3]

