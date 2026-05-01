"""
Beta recommender (Tier 4): given a single wall image and a set of route holds,
return a recommended climbing sequence and an annotated visualisation.

Algorithm
---------
1. Pick start (lowest hold on the wall = max y in image coords) and goal
   (highest hold = min y).
2. Build a graph over the route holds. Two holds are connected if their
   centre-to-centre distance is within a reach budget. Reach is expressed in
   units of the median hold size in the image, so this scales with how far
   the photo was taken from the wall.
3. A* on the graph. Edge cost is the euclidean distance plus a penalty for
   moves that drift sideways instead of upward (sideways moves on a route
   are usually wasted effort).
4. Assign hands left/right alternately along the path. Volume holds and
   holds below the median height get tagged as foot-friendly.

Limitations
-----------
- Single-image, no real depth or climber biomechanics. Reach is purely a
  pixel heuristic keyed off median hold size.
- Feet are not separately routed; they are inferred from the same path.
- "Climber height" is estimated from the wall geometry; if you have a real
  climber height in pixels, pass it for tighter reach modelling.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class HoldNode:
    id: int
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    class_name: str
    size: float  # min(w, h)


@dataclass
class BetaStep:
    order: int          # 1, 2, 3, ...
    hold_id: int
    cx: float
    cy: float
    limb: str           # "left_hand" / "right_hand" / "foot_match"
    class_name: str


def _median_hold_size(holds: Sequence[HoldNode]) -> float:
    if not holds:
        return 1.0
    sizes = [h.size for h in holds]
    return float(np.median(sizes))


def _build_holds(detections: Sequence[dict]) -> List[HoldNode]:
    """Convert raw detection dicts into HoldNode objects with stable ids."""
    out: List[HoldNode] = []
    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d["bbox"]
        w, h = x2 - x1, y2 - y1
        out.append(HoldNode(
            id=i,
            cx=(x1 + x2) / 2.0,
            cy=(y1 + y2) / 2.0,
            bbox=(int(x1), int(y1), int(x2), int(y2)),
            class_name=d.get("class_name", "Hold"),
            size=float(min(w, h)),
        ))
    return out


def _euclid(a: HoldNode, b: HoldNode) -> float:
    return math.hypot(a.cx - b.cx, a.cy - b.cy)


def _build_edges(holds: Sequence[HoldNode], reach_units: float = 6.0,
                 unit: Optional[float] = None) -> dict[int, list[tuple[int, float]]]:
    """Connect any two holds whose centres are within reach_units * unit pixels.

    `unit` defaults to the median hold size (so reach scales with photo zoom).
    """
    if unit is None:
        unit = _median_hold_size(holds)
    reach = reach_units * unit
    adj: dict[int, list[tuple[int, float]]] = {h.id: [] for h in holds}
    for i, a in enumerate(holds):
        for b in holds[i + 1:]:
            d = _euclid(a, b)
            if d <= reach:
                adj[a.id].append((b.id, d))
                adj[b.id].append((a.id, d))
    return adj


def _astar(holds: Sequence[HoldNode], adj: dict[int, list[tuple[int, float]]],
           start_id: int, goal_id: int,
           sideways_penalty: float = 0.5) -> Optional[List[int]]:
    """Standard A* with euclidean heuristic. Sideways edges (small dy) get a
    multiplicative cost penalty so the path prefers moving up.
    """
    by_id = {h.id: h for h in holds}
    if start_id not in by_id or goal_id not in by_id:
        return None

    def h_cost(nid: int) -> float:
        return _euclid(by_id[nid], by_id[goal_id])

    open_heap: list[tuple[float, int]] = [(h_cost(start_id), start_id)]
    came_from: dict[int, int] = {}
    g: dict[int, float] = {start_id: 0.0}

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur == goal_id:
            # reconstruct
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            return list(reversed(path))
        cur_node = by_id[cur]
        for nb_id, base_cost in adj[cur]:
            nb = by_id[nb_id]
            dy = cur_node.cy - nb.cy  # positive when moving up (image y grows downward)
            dx = abs(nb.cx - cur_node.cx)
            # discourage sideways moves: multiply cost when |dx| dominates dy
            if dy <= 0:
                # going down or sideways only — penalise heavily; allowed but expensive
                penalty = 2.0
            elif dx > dy:
                penalty = 1.0 + sideways_penalty
            else:
                penalty = 1.0
            tentative = g[cur] + base_cost * penalty
            if tentative < g.get(nb_id, math.inf):
                g[nb_id] = tentative
                came_from[nb_id] = cur
                heapq.heappush(open_heap, (tentative + h_cost(nb_id), nb_id))
    return None


def _assign_limbs(path: Sequence[int], holds: Sequence[HoldNode]) -> List[BetaStep]:
    """Alternate hands along the path. Mark obviously low / Volume holds as
    foot-friendly so the renderer can colour them differently.
    """
    by_id = {h.id: h for h in holds}
    out: List[BetaStep] = []
    last_hand = "right_hand"
    for i, nid in enumerate(path):
        h = by_id[nid]
        # alternate hands; foot label for Volume (typical: heel/foothold)
        if h.class_name == "Volume":
            limb = "foot"
        else:
            limb = "left_hand" if last_hand == "right_hand" else "right_hand"
            last_hand = limb
        out.append(BetaStep(
            order=i + 1,
            hold_id=nid,
            cx=h.cx,
            cy=h.cy,
            limb=limb,
            class_name=h.class_name,
        ))
    return out


def recommend_beta(detections: Sequence[dict], reach_units: float = 6.0,
                   sideways_penalty: float = 0.5,
                   start_id: Optional[int] = None,
                   goal_id: Optional[int] = None) -> Tuple[List[BetaStep], List[HoldNode]]:
    """Top-level entrypoint.

    `detections` is the route's hold list (caller filters by colour). Each
    item must have at least 'bbox' and 'class_name'.

    Returns (steps, holds). `steps` is empty if no path exists. Use the
    returned holds list (with stable ids) when rendering.
    """
    holds = _build_holds(detections)
    if not holds:
        return [], []

    # Default endpoints: lowest (max cy) and highest (min cy) holds.
    holds_by_y = sorted(holds, key=lambda h: -h.cy)  # bottom-first
    if start_id is None:
        start_id = holds_by_y[0].id
    if goal_id is None:
        goal_id = holds_by_y[-1].id

    adj = _build_edges(holds, reach_units=reach_units)
    path = _astar(holds, adj, start_id=start_id, goal_id=goal_id,
                  sideways_penalty=sideways_penalty)

    # Fall back: if A* can't reach goal (graph disconnected because reach
    # budget is too small for some gap), greedily walk the largest connected
    # component containing start.
    if path is None:
        # BFS reachable from start
        seen = {start_id}
        queue = [start_id]
        while queue:
            cur = queue.pop()
            for nb_id, _ in adj[cur]:
                if nb_id not in seen:
                    seen.add(nb_id)
                    queue.append(nb_id)
        if len(seen) <= 1:
            return [], holds
        # pick the highest hold in the reachable set as a degraded goal
        reachable = [h for h in holds if h.id in seen]
        reachable.sort(key=lambda h: h.cy)
        path = _astar(holds, adj, start_id=start_id,
                      goal_id=reachable[0].id,
                      sideways_penalty=sideways_penalty)
        if path is None:
            return [], holds

    steps = _assign_limbs(path, holds)
    return steps, holds


# ----- visualisation -----------------------------------------------------

LIMB_COLOURS_BGR = {
    "left_hand": (255, 80, 0),    # bright blue
    "right_hand": (0, 80, 255),   # bright orange
    "foot": (0, 200, 200),        # cyan-ish
}


def draw_beta(image: np.ndarray, steps: Sequence[BetaStep],
              all_route_holds: Optional[Sequence[HoldNode]] = None) -> np.ndarray:
    """Annotate an image with the recommended sequence.

    - Faded outline of every route hold (so you can see which were not used).
    - Filled coloured circle on each path hold, sized to the hold, labelled
      with order number.
    - Arrow from step i to step i+1.
    """
    vis = image.copy()
    # Outline every route hold (light grey, thin)
    if all_route_holds:
        for h in all_route_holds:
            cv2.rectangle(vis, (h.bbox[0], h.bbox[1]),
                          (h.bbox[2], h.bbox[3]), (200, 200, 200), 1)

    # Draw arrows first so they appear behind the markers
    for i in range(len(steps) - 1):
        a, b = steps[i], steps[i + 1]
        cv2.arrowedLine(vis, (int(a.cx), int(a.cy)), (int(b.cx), int(b.cy)),
                        (60, 60, 60), 2, tipLength=0.04)

    # Markers
    for s in steps:
        colour = LIMB_COLOURS_BGR.get(s.limb, (200, 200, 200))
        radius = 14
        cv2.circle(vis, (int(s.cx), int(s.cy)), radius, colour, -1)
        cv2.circle(vis, (int(s.cx), int(s.cy)), radius, (255, 255, 255), 2)
        # Order label
        text = str(s.order)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.putText(vis, text,
                    (int(s.cx) - tw // 2, int(s.cy) + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # Top-left legend
    legend = [
        ("Left hand",  LIMB_COLOURS_BGR["left_hand"]),
        ("Right hand", LIMB_COLOURS_BGR["right_hand"]),
        ("Foot",       LIMB_COLOURS_BGR["foot"]),
    ]
    pad = 8
    line_h = 22
    box_w = 130
    cv2.rectangle(vis, (0, 0), (box_w, pad + line_h * (len(legend) + 1) + pad), (0, 0, 0), -1)
    cv2.putText(vis, f"Beta ({len(steps)} moves)", (pad, pad + line_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    for i, (name, c) in enumerate(legend):
        y = pad + (i + 1) * line_h + line_h - 4
        cv2.circle(vis, (pad + 8, y - 6), 6, c, -1)
        cv2.putText(vis, name, (pad + 22, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    return vis


def beta_summary_text(steps: Sequence[BetaStep]) -> str:
    """Human-readable beta sequence."""
    if not steps:
        return "No beta found (route not connected within reach budget)."
    lines = [f"Move {s.order}: {s.limb.replace('_', ' ')} -> hold #{s.hold_id} ({s.class_name})"
             for s in steps]
    return "\n".join(lines)


# ----- Stance representation (4 limbs + CoG) -----------------------------

@dataclass
class Stance:
    """A snapshot of all 4 contact points and the centre of gravity."""
    step: int                              # 0 = starting stance, 1..N = after Nth move
    left_hand: Tuple[float, float]
    right_hand: Tuple[float, float]
    left_foot: Tuple[float, float]
    right_foot: Tuple[float, float]
    moving_limb: Optional[str] = None      # which limb just moved into this stance
    target_hold_id: Optional[int] = None
    target_class: Optional[str] = None

    @property
    def cog(self) -> Tuple[float, float]:
        """Weighted centroid: feet bear more weight than hands (climbing uses
        legs to push, arms to balance). Weights are 1.0 hands, 1.5 feet."""
        wh, wf = 1.0, 1.5
        denom = 2 * wh + 2 * wf
        cx = (self.left_hand[0] + self.right_hand[0]) * wh
        cx += (self.left_foot[0] + self.right_foot[0]) * wf
        cy = (self.left_hand[1] + self.right_hand[1]) * wh
        cy += (self.left_foot[1] + self.right_foot[1]) * wf
        return (cx / denom, cy / denom)


def path_to_stances(steps: Sequence[BetaStep],
                    image_shape: Tuple[int, int]) -> List[Stance]:
    """Convert ordered route holds into a sequence of 4-limb stances.

    Matched-diagonal climbing pattern (every limb stays ON-route):
      Initial: LF=path[0], RF=path[1], LH=path[2], RH=path[3]
      Cycle:   LH advances -> next route hold; RF then takes LH's vacated
               hold; RH advances; LF takes RH's vacated hold; repeat.
    Each move advances exactly one limb; the other three stay anchored.
    For paths shorter than 4 holds we fall back to a simple "feet at the
    bottom of the image" approximation since you can't really start a
    climb on fewer than 4 contact points.
    """
    n = len(steps)
    if n < 2:
        return []

    if n < 4:
        # Tiny path — fake feet near the image bottom and use the available holds for hands.
        h_img = image_shape[0]
        s0 = steps[0]
        s1 = steps[1] if n > 1 else steps[0]
        route_top = min(s.cy for s in steps)
        route_bottom = max(s.cy for s in steps)
        route_height = max(route_bottom - route_top, 50.0)
        foot_y = min(h_img * 0.95, route_bottom + route_height * 0.4)
        LH = (s0.cx, s0.cy)
        RH = (s1.cx, s1.cy)
        LF = (s0.cx - 25, foot_y)
        RF = (s1.cx + 25, foot_y)
        stances = [Stance(0, LH, RH, LF, RF)]
        if n > 2:
            s2 = steps[2]
            stances.append(Stance(
                step=1,
                left_hand=(s2.cx, s2.cy), right_hand=RH,
                left_foot=LF, right_foot=RF,
                moving_limb='left_hand', target_hold_id=s2.hold_id,
                target_class=s2.class_name,
            ))
        return stances

    pos = lambda i: (steps[i].cx, steps[i].cy)

    LF_idx, RF_idx = 0, 1
    LH_idx, RH_idx = 2, 3
    LH, RH = pos(LH_idx), pos(RH_idx)
    LF, RF = pos(LF_idx), pos(RF_idx)
    stances: List[Stance] = [Stance(0, LH, RH, LF, RF)]

    # Cycle: LH up, RF takes LH's old spot, RH up, LF takes RH's old spot.
    cycle = ["left_hand", "right_foot", "right_hand", "left_foot"]
    next_unused = 4
    move_idx = 0
    last_LH_old = LH_idx  # what RF will take when LH next moves
    last_RH_old = RH_idx  # what LF will take when RH next moves

    while next_unused < n or move_idx % 2 == 1:
        # We always end on a foot move so all 4 limbs settle.
        limb = cycle[move_idx % 4]
        new_idx = None
        if limb == "left_hand":
            if next_unused >= n:
                break
            last_LH_old = LH_idx
            LH_idx = next_unused
            new_idx = next_unused
            next_unused += 1
            LH = pos(LH_idx)
        elif limb == "right_foot":
            new_idx = last_LH_old
            RF_idx = last_LH_old
            RF = pos(RF_idx)
        elif limb == "right_hand":
            if next_unused >= n:
                break
            last_RH_old = RH_idx
            RH_idx = next_unused
            new_idx = next_unused
            next_unused += 1
            RH = pos(RH_idx)
        else:  # left_foot
            new_idx = last_RH_old
            LF_idx = last_RH_old
            LF = pos(LF_idx)

        move_idx += 1
        stances.append(Stance(
            step=move_idx,
            left_hand=LH, right_hand=RH, left_foot=LF, right_foot=RF,
            moving_limb=limb,
            target_hold_id=steps[new_idx].hold_id if new_idx is not None else None,
            target_class=steps[new_idx].class_name if new_idx is not None else None,
        ))
    return stances


def _lerp(a: Tuple[float, float], b: Tuple[float, float],
          t: float) -> Tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _ease_out_quad(t: float) -> float:
    return 1 - (1 - t) ** 2


_LIMB_BGR = {
    "left_hand": (255, 80, 0),     # bright blue
    "right_hand": (0, 80, 255),    # bright orange
    "left_foot": (0, 200, 200),    # cyan
    "right_foot": (200, 200, 0),   # yellow-cyan
}
_LIMB_LABEL = {
    "left_hand": "LH", "right_hand": "RH",
    "left_foot": "LF", "right_foot": "RF",
}
_BODY_COLOUR = (200, 200, 200)        # light grey for torso/head
_LIMB_NEUTRAL = (180, 180, 180)        # neutral arm/leg colour
_JOINT_COLOUR = (255, 255, 255)        # white joint dots
_JOINT_OUTLINE = (40, 40, 40)


def _midpoint(a, b):
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _length(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _unit(a, b):
    L = _length(a, b)
    if L < 1e-6:
        return (0.0, 0.0), 0.0
    return ((b[0] - a[0]) / L, (b[1] - a[1]) / L), L


def _perp(v):
    """90° clockwise rotation in image coords (y grows downward)."""
    return (-v[1], v[0])


def _joint_via_law_of_cosines(root, end, segment_length, outward_unit):
    """Place an articulated joint between `root` and `end` such that
    |root->joint| = |joint->end| = segment_length, bending toward
    `outward_unit`. If end is too far for the segment to reach, the joint
    falls back to the midpoint along root->end (over-extended limb).
    """
    direction, dist = _unit(root, end)
    if dist <= 0:
        return _midpoint(root, end)
    if dist >= 2 * segment_length:
        # arm/leg over-extended, put joint slightly inside on the line
        return (root[0] + direction[0] * segment_length,
                root[1] + direction[1] * segment_length)
    half_d = dist / 2.0
    bend = math.sqrt(max(segment_length * segment_length - half_d * half_d, 0.0))
    midpoint = (root[0] + direction[0] * half_d, root[1] + direction[1] * half_d)
    # perpendicular in the outward direction
    perp = _perp(direction)
    # if perp points opposite to desired outward, flip
    dot = perp[0] * outward_unit[0] + perp[1] * outward_unit[1]
    if dot < 0:
        perp = (-perp[0], -perp[1])
    return (midpoint[0] + perp[0] * bend, midpoint[1] + perp[1] * bend)


def _estimate_route_climber_height(stances: Sequence[Stance]) -> float:
    """One climber height for the entire climb so the figure stays
    consistent across frames. Use the route's vertical span; a typical
    boulder/route is ~3.5 body heights tall.
    """
    if not stances:
        return 200.0
    ys = []
    for s in stances:
        ys.extend([s.left_hand[1], s.right_hand[1],
                   s.left_foot[1], s.right_foot[1]])
    span = max(ys) - min(ys)
    return max(span / 3.5, 80.0)


def _estimate_body_height(stance: Stance) -> float:
    """Per-stance body height estimate. Used as a fallback when no
    pre-computed climber height is supplied.
    """
    avg_hand_y = (stance.left_hand[1] + stance.right_hand[1]) / 2.0
    avg_foot_y = (stance.left_foot[1] + stance.right_foot[1]) / 2.0
    span = max(avg_foot_y - avg_hand_y, 80.0)
    return span / 0.85


def render_stance(image: np.ndarray, stance: Stance,
                  all_route_holds: Optional[Sequence[HoldNode]] = None,
                  total_steps: Optional[int] = None,
                  body_height: Optional[float] = None) -> np.ndarray:
    """Render an anatomically constrained stick figure on top of the wall.

    Body height is fixed (computed once for the whole climb if `body_height`
    is supplied) so the figure does not grow/shrink between stances.
    Shoulders are placed near the average hand position; hips near the
    average foot position; the torso connects them and is allowed to tilt.
    Elbows and knees use law-of-cosines so the upper and lower limb
    segments are always the correct length — when the climber reaches
    far, the elbow / knee straightens; when folded, it bends visibly.
    Bends point outward (away from the body axis), giving a natural look.
    """
    vis = image.copy()
    if all_route_holds:
        for h in all_route_holds:
            cv2.rectangle(vis, (h.bbox[0], h.bbox[1]),
                          (h.bbox[2], h.bbox[3]), (220, 220, 220), 1)

    LH, RH = stance.left_hand, stance.right_hand
    LF, RF = stance.left_foot, stance.right_foot

    body_h = body_height if body_height is not None else _estimate_body_height(stance)
    line_w = max(3, int(round(body_h * 0.030)))
    joint_r = max(4, int(round(body_h * 0.024)))
    end_r = max(8, int(round(body_h * 0.040)))

    # Anthropometric proportions
    arm_seg_len = body_h * 0.20      # upper arm = forearm = 20% body height
    leg_seg_len = body_h * 0.25      # thigh = shin = 25% body height
    shoulder_w = body_h * 0.24
    hip_w = body_h * 0.20
    head_r = max(int(round(body_h * 0.07)), 8)
    torso_len = body_h * 0.34        # shoulder-to-hip vertical span

    # ---- Anchor mid_shoulder near hands, mid_hip near feet, but constrained
    # by anatomical reach so the body actually leans toward the work limbs.
    mid_hand = _midpoint(LH, RH)
    mid_foot = _midpoint(LF, RF)
    avg_dir, avg_len = _unit(mid_hand, mid_foot)
    if avg_len < 1e-6:
        avg_dir = (0.0, 1.0)

    # mid_shoulder sits a short distance below mid_hand, along the body axis.
    # Pull it slightly toward mid_foot so the torso doesn't get crushed.
    desired_torso_along_axis = max(min(torso_len, avg_len * 0.7), torso_len * 0.5)
    mid_shoulder = (mid_hand[0] + avg_dir[0] * (arm_seg_len * 0.6),
                    mid_hand[1] + avg_dir[1] * (arm_seg_len * 0.6))
    mid_hip = (mid_shoulder[0] + avg_dir[0] * desired_torso_along_axis,
               mid_shoulder[1] + avg_dir[1] * desired_torso_along_axis)

    # Tilt: shoulders/hips lie perpendicular to the torso axis.
    torso_dir, _ = _unit(mid_shoulder, mid_hip)
    if torso_dir == (0.0, 0.0):
        torso_dir = (0.0, 1.0)
    perp = _perp(torso_dir)            # +perp is body's right side in 2D

    LS = (mid_shoulder[0] - perp[0] * shoulder_w / 2,
          mid_shoulder[1] - perp[1] * shoulder_w / 2)
    RS = (mid_shoulder[0] + perp[0] * shoulder_w / 2,
          mid_shoulder[1] + perp[1] * shoulder_w / 2)
    LHip = (mid_hip[0] - perp[0] * hip_w / 2,
            mid_hip[1] - perp[1] * hip_w / 2)
    RHip = (mid_hip[0] + perp[0] * hip_w / 2,
            mid_hip[1] + perp[1] * hip_w / 2)

    # Head sits above the shoulders (opposite to torso direction).
    neck = (mid_shoulder[0] - torso_dir[0] * (head_r * 0.6),
            mid_shoulder[1] - torso_dir[1] * (head_r * 0.6))
    head_centre = (mid_shoulder[0] - torso_dir[0] * (head_r * 1.7),
                   mid_shoulder[1] - torso_dir[1] * (head_r * 1.7))

    # ---- Elbows: bend outward (away from body centre).
    body_centre = mid_shoulder  # outward = direction away from body centre
    def outward_from_body(p):
        d, _ = _unit(body_centre, p)
        if d == (0.0, 0.0):
            return perp
        return d
    LE = _joint_via_law_of_cosines(LS, LH, arm_seg_len, outward_from_body(LS))
    RE = _joint_via_law_of_cosines(RS, RH, arm_seg_len, outward_from_body(RS))
    # ---- Knees: same idea, body centre is the hip mid for legs.
    body_centre = mid_hip
    LK = _joint_via_law_of_cosines(LHip, LF, leg_seg_len, outward_from_body(LHip))
    RK = _joint_via_law_of_cosines(RHip, RF, leg_seg_len, outward_from_body(RHip))

    cog = stance.cog

    def line(a, b, colour, width):
        cv2.line(vis, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                 colour, width, lineType=cv2.LINE_AA)

    def dot(p, r, colour, outline=None):
        cv2.circle(vis, (int(p[0]), int(p[1])), r, colour, -1, lineType=cv2.LINE_AA)
        if outline is not None:
            cv2.circle(vis, (int(p[0]), int(p[1])), r, outline, 2, lineType=cv2.LINE_AA)

    # ---- Torso quadrilateral (shoulders + hips) ----
    line(LS, RS, _BODY_COLOUR, line_w)
    line(LHip, RHip, _BODY_COLOUR, line_w)
    line(LS, LHip, _BODY_COLOUR, line_w)
    line(RS, RHip, _BODY_COLOUR, line_w)
    line(neck, head_centre, _BODY_COLOUR, line_w)
    # head silhouette
    dot(head_centre, head_r, _BODY_COLOUR, outline=_JOINT_OUTLINE)

    # ---- Limbs (each limb gets its own colour) ----
    # Left arm
    arm_w = max(line_w + 1, line_w)
    line(LS, LE, _LIMB_BGR['left_hand'] if stance.moving_limb == 'left_hand' else _LIMB_NEUTRAL, arm_w)
    line(LE, LH, _LIMB_BGR['left_hand'], arm_w + (2 if stance.moving_limb == 'left_hand' else 0))
    # Right arm
    line(RS, RE, _LIMB_BGR['right_hand'] if stance.moving_limb == 'right_hand' else _LIMB_NEUTRAL, arm_w)
    line(RE, RH, _LIMB_BGR['right_hand'], arm_w + (2 if stance.moving_limb == 'right_hand' else 0))
    # Left leg
    line(LHip, LK, _LIMB_BGR['left_foot'] if stance.moving_limb == 'left_foot' else _LIMB_NEUTRAL, arm_w)
    line(LK, LF, _LIMB_BGR['left_foot'], arm_w + (2 if stance.moving_limb == 'left_foot' else 0))
    # Right leg
    line(RHip, RK, _LIMB_BGR['right_foot'] if stance.moving_limb == 'right_foot' else _LIMB_NEUTRAL, arm_w)
    line(RK, RF, _LIMB_BGR['right_foot'], arm_w + (2 if stance.moving_limb == 'right_foot' else 0))

    # ---- Joints (shoulders, hips, elbows, knees) ----
    for j in (LS, RS, LHip, RHip, LE, RE, LK, RK):
        dot(j, joint_r, _JOINT_COLOUR, outline=_JOINT_OUTLINE)

    # ---- Limb endpoints (hand/foot markers on the route hold) ----
    for name, pt in (("left_hand", LH), ("right_hand", RH),
                     ("left_foot", LF), ("right_foot", RF)):
        col = _LIMB_BGR[name]
        dot(pt, end_r, col, outline=(255, 255, 255))
        lbl = _LIMB_LABEL[name]
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.putText(vis, lbl,
                    (int(pt[0]) - tw // 2, int(pt[1]) + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                    lineType=cv2.LINE_AA)

    # ---- Centre of gravity marker ----
    dot(cog, max(joint_r + 2, 8), (0, 255, 0), outline=(0, 0, 0))
    cv2.putText(vis, "CoG", (int(cog[0]) + joint_r + 6, int(cog[1]) + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2,
                lineType=cv2.LINE_AA)

    # ---- Status bar ----
    pad, line_h = 10, 26
    box_h = pad + line_h * 2 + pad
    cv2.rectangle(vis, (0, 0), (340, box_h), (0, 0, 0), -1)
    head = (f"Step {stance.step} / {total_steps}"
            if total_steps is not None else f"Step {stance.step}")
    cv2.putText(vis, head, (pad, pad + line_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                lineType=cv2.LINE_AA)
    sub = ("starting stance" if stance.moving_limb is None
           else f"{stance.moving_limb.replace('_', ' ')} -> #{stance.target_hold_id}")
    cv2.putText(vis, sub, (pad, pad + 2 * line_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                lineType=cv2.LINE_AA)
    return vis


def make_beta_animation(image: np.ndarray, stances: Sequence[Stance],
                        output_path,
                        fps: int = 20,
                        frames_per_step: int = 20,
                        hold_first_seconds: float = 1.0,
                        hold_last_seconds: float = 1.5,
                        all_route_holds: Optional[Sequence[HoldNode]] = None,
                        body_height: Optional[float] = None,
                        retriever=None,
                        ) -> int:
    """Write an mp4 of the climber moving from stance to stance.

    With `retriever=None` (default): geometric stick figure, only the moving
    limb interpolates between stances.

    With a `StanceRetriever` instance: per stance, query the retrieval
    library for a real climber pose and warp it onto the recommended limb
    positions; between consecutive stances, lerp every keypoint of the two
    retrieved poses so the figure transitions smoothly. Result: an mp4 of
    real climbing postures sequenced along the recommended hold order.
    """
    h, w = image.shape[:2]
    writer = cv2.VideoWriter(str(output_path),
                             cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (w, h))
    n_frames = 0
    if not stances:
        writer.release()
        return 0

    total_steps = stances[-1].step
    if body_height is None:
        body_height = _estimate_route_climber_height(stances)

    # ---- Retrieval path: real climber poses ----
    if retriever is not None:
        from stance_retrieval import render_retrieved_pose
        retrieved_poses = []
        retrieval_meta = []
        for s in stances:
            hits = retriever.query(s.left_hand, s.right_hand,
                                    s.left_foot, s.right_foot, k=1)
            if hits:
                retrieved_poses.append(hits[0].pose)
                retrieval_meta.append(hits[0])
            else:
                retrieved_poses.append(None)
                retrieval_meta.append(None)

        def _frame_with_pose(pose: np.ndarray, status: str):
            from stance_retrieval import RetrievalResult
            shim = type('S', (), {'pose': pose,
                                   'distance': 0.0,
                                   'source': {},
                                   'raw_pose': pose})()
            return render_retrieved_pose(image, shim,
                                          all_route_holds=all_route_holds,
                                          status_text=status)

        if retrieved_poses[0] is not None:
            first = _frame_with_pose(
                retrieved_poses[0],
                f"Step 0 / {total_steps}  starting stance",
            )
            for _ in range(int(round(hold_first_seconds * fps))):
                writer.write(first)
                n_frames += 1

        for i in range(1, len(stances)):
            prev_p, curr_p = retrieved_poses[i - 1], retrieved_poses[i]
            curr_s = stances[i]
            if prev_p is None or curr_p is None:
                continue
            for f in range(frames_per_step):
                t = _ease_out_quad((f + 1) / frames_per_step)
                interp = prev_p.copy()
                interp[:, :2] = (1 - t) * prev_p[:, :2] + t * curr_p[:, :2]
                interp[:, 2] = np.minimum(prev_p[:, 2], curr_p[:, 2])
                status = (f"Step {curr_s.step} / {total_steps}  "
                          f"{curr_s.moving_limb} -> #{curr_s.target_hold_id}")
                writer.write(_frame_with_pose(interp, status))
                n_frames += 1

        if retrieved_poses[-1] is not None:
            last = _frame_with_pose(
                retrieved_poses[-1],
                f"Step {total_steps} / {total_steps}  finished",
            )
            for _ in range(int(round(hold_last_seconds * fps))):
                writer.write(last)
                n_frames += 1

        writer.release()
        return n_frames

    # ---- Geometric path (default): stick figure with single-limb interp ----
    first = render_stance(image, stances[0],
                          all_route_holds=all_route_holds,
                          total_steps=total_steps,
                          body_height=body_height)
    for _ in range(int(round(hold_first_seconds * fps))):
        writer.write(first)
        n_frames += 1

    for i in range(1, len(stances)):
        prev = stances[i - 1]
        curr = stances[i]
        for f in range(frames_per_step):
            t = _ease_out_quad((f + 1) / frames_per_step)
            interp = Stance(
                step=curr.step,
                left_hand=_lerp(prev.left_hand, curr.left_hand, t)
                          if curr.moving_limb == 'left_hand' else curr.left_hand,
                right_hand=_lerp(prev.right_hand, curr.right_hand, t)
                           if curr.moving_limb == 'right_hand' else curr.right_hand,
                left_foot=_lerp(prev.left_foot, curr.left_foot, t)
                          if curr.moving_limb == 'left_foot' else curr.left_foot,
                right_foot=_lerp(prev.right_foot, curr.right_foot, t)
                           if curr.moving_limb == 'right_foot' else curr.right_foot,
                moving_limb=curr.moving_limb,
                target_hold_id=curr.target_hold_id,
                target_class=curr.target_class,
            )
            frame = render_stance(image, interp,
                                  all_route_holds=all_route_holds,
                                  total_steps=total_steps,
                                  body_height=body_height)
            writer.write(frame)
            n_frames += 1

    last = render_stance(image, stances[-1],
                         all_route_holds=all_route_holds,
                         total_steps=total_steps,
                         body_height=body_height)
    for _ in range(int(round(hold_last_seconds * fps))):
        writer.write(last)
        n_frames += 1

    writer.release()
    return n_frames
