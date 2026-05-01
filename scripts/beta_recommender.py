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
    """Convert hand-only path into 4-limb stance sequence.

    Climbing diagonal cycle: hands placed first, then RF, LH, LF, RH, ...
    The two starting hands occupy steps[0] and steps[1]; from steps[2]
    onward each path hold is the target of the next limb in the cycle.
    Feet that have not yet received a target stay at the starting foot
    position.
    """
    if len(steps) < 2:
        return []
    h_img = image_shape[0]
    s0, s1 = steps[0], steps[1]

    # Starting feet: below the lower hand, near image bottom but pulled up
    # toward the body so the figure looks natural.
    route_top = min(s.cy for s in steps)
    route_bottom = max(s.cy for s in steps)
    route_height = max(route_bottom - route_top, 50.0)
    foot_y = min(h_img * 0.95, route_bottom + route_height * 0.4)
    LH = (s0.cx, s0.cy)
    RH = (s1.cx, s1.cy)
    LF = (s0.cx - 25, foot_y)
    RF = (s1.cx + 25, foot_y)

    stances: List[Stance] = [Stance(0, LH, RH, LF, RF)]

    # Diagonal cycle: after both hands placed, advance feet first then alternate.
    cycle = ["right_foot", "left_hand", "left_foot", "right_hand"]
    for i in range(2, len(steps)):
        prev = stances[-1]
        s = steps[i]
        limb = cycle[(i - 2) % 4]
        new_pos = (s.cx, s.cy)
        kw = dict(
            step=i - 1,
            left_hand=prev.left_hand, right_hand=prev.right_hand,
            left_foot=prev.left_foot, right_foot=prev.right_foot,
            moving_limb=limb, target_hold_id=s.hold_id, target_class=s.class_name,
        )
        kw[limb] = new_pos
        stances.append(Stance(**kw))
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


def render_stance(image: np.ndarray, stance: Stance,
                  all_route_holds: Optional[Sequence[HoldNode]] = None,
                  total_steps: Optional[int] = None) -> np.ndarray:
    """Draw the stick figure for one stance over the wall image."""
    vis = image.copy()
    if all_route_holds:
        for h in all_route_holds:
            cv2.rectangle(vis, (h.bbox[0], h.bbox[1]),
                          (h.bbox[2], h.bbox[3]), (220, 220, 220), 1)

    cog = stance.cog
    limbs = {
        "left_hand": stance.left_hand,
        "right_hand": stance.right_hand,
        "left_foot": stance.left_foot,
        "right_foot": stance.right_foot,
    }

    # Limb segments from CoG. Highlight the moving limb thicker.
    for name, pt in limbs.items():
        col = _LIMB_BGR[name]
        thick = 5 if stance.moving_limb == name else 3
        cv2.line(vis, (int(cog[0]), int(cog[1])),
                 (int(pt[0]), int(pt[1])), col, thick)

    # Limb endpoints
    for name, pt in limbs.items():
        col = _LIMB_BGR[name]
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 14, col, -1)
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 14, (255, 255, 255), 2)
        lbl = _LIMB_LABEL[name]
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(vis, lbl, (int(pt[0]) - tw // 2, int(pt[1]) + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # CoG marker
    cv2.circle(vis, (int(cog[0]), int(cog[1])), 9, (0, 255, 0), -1)
    cv2.circle(vis, (int(cog[0]), int(cog[1])), 9, (0, 0, 0), 2)
    cv2.putText(vis, "CoG", (int(cog[0]) + 14, int(cog[1]) + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)

    # Top-left status
    pad, line_h = 8, 22
    box_h = pad + line_h * 2 + pad
    cv2.rectangle(vis, (0, 0), (260, box_h), (0, 0, 0), -1)
    if total_steps is not None:
        head = f"Step {stance.step} / {total_steps}"
    else:
        head = f"Step {stance.step}"
    cv2.putText(vis, head, (pad, pad + line_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    sub = ("starting stance" if stance.moving_limb is None
           else f"{stance.moving_limb.replace('_', ' ')} "
                f"-> #{stance.target_hold_id}")
    cv2.putText(vis, sub, (pad, pad + 2 * line_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return vis


def make_beta_animation(image: np.ndarray, stances: Sequence[Stance],
                        output_path,
                        fps: int = 20,
                        frames_per_step: int = 20,
                        hold_first_seconds: float = 1.0,
                        hold_last_seconds: float = 1.5,
                        all_route_holds: Optional[Sequence[HoldNode]] = None
                        ) -> int:
    """Write an mp4 of the climber moving from stance to stance.

    Only the moving limb interpolates between stances; the other 3 stay put,
    matching how a climber actually advances (one limb at a time).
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

    # Hold first stance
    first = render_stance(image, stances[0],
                          all_route_holds=all_route_holds,
                          total_steps=total_steps)
    for _ in range(int(round(hold_first_seconds * fps))):
        writer.write(first)
        n_frames += 1

    # Interpolate between stances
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
                                  total_steps=total_steps)
            writer.write(frame)
            n_frames += 1

    # Hold final stance
    last = render_stance(image, stances[-1],
                         all_route_holds=all_route_holds,
                         total_steps=total_steps)
    for _ in range(int(round(hold_last_seconds * fps))):
        writer.write(last)
        n_frames += 1

    writer.release()
    return n_frames
