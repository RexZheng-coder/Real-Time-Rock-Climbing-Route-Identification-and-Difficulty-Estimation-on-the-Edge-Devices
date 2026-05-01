"""Small geometry utilities for 2D climbing-pose interpretation."""

import math


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def visible(point, threshold=0.25):
    return bool(point) and float(point.get("score", 0.0)) >= threshold


def xy(point):
    return float(point["x"]), float(point["y"])


def distance(a, b):
    ax, ay = xy(a)
    bx, by = xy(b)
    return math.hypot(ax - bx, ay - by)


def midpoint(points):
    usable = [p for p in points if p]
    if not usable:
        return None
    return {
        "x": sum(float(p["x"]) for p in usable) / len(usable),
        "y": sum(float(p["y"]) for p in usable) / len(usable),
        "score": min(float(p.get("score", 1.0)) for p in usable),
    }


def angle_degrees(a, b, c):
    """Angle ABC in degrees."""
    ax, ay = xy(a)
    bx, by = xy(b)
    cx, cy = xy(c)
    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)
    mag1 = math.hypot(v1[0], v1[1])
    mag2 = math.hypot(v2[0], v2[1])
    if mag1 < 1e-6 or mag2 < 1e-6:
        return None
    cos_value = (v1[0] * v2[0] + v1[1] * v2[1]) / (mag1 * mag2)
    return math.degrees(math.acos(clamp(cos_value, -1.0, 1.0)))


def point_to_bbox_distance(point, bbox):
    """Distance from a point to a bbox; 0 if the point lies inside."""
    px, py = xy(point)
    x1, y1, x2, y2 = [float(v) for v in bbox]
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def bbox_center(bbox):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return {"x": (x1 + x2) / 2.0, "y": (y1 + y2) / 2.0, "score": 1.0}

