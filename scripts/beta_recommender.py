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
