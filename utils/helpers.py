"""Geometry and vector helpers used by the line-crossing counter.

Conventions
-----------
* Points are (x, y) tuples in image pixel coordinates (y grows downward).
* The counting line is the segment P1 -> P2 with direction vector D = P2 - P1.
* The line normal is N = (-D.y, D.x). Moving along +N is "Direction A",
  moving along -N is "Direction B". Swapping P1/P2 flips N, which is how the
  UI's "Swap direction" button works.
"""
from __future__ import annotations

import math
from typing import Tuple

Point = Tuple[float, float]

EPS = 1e-9


def sub(a: Point, b: Point) -> Point:
    """Vector a - b."""
    return (a[0] - b[0], a[1] - b[1])


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a: Point, b: Point) -> float:
    """2D cross product (z-component of a x b)."""
    return a[0] * b[1] - a[1] * b[0]


def length(a: Point) -> float:
    return math.hypot(a[0], a[1])


def normalize(a: Point) -> Point:
    n = length(a)
    if n < EPS:
        return (0.0, 0.0)
    return (a[0] / n, a[1] / n)


def line_normal(p1: Point, p2: Point) -> Point:
    """Unit normal N = perp(D) = (-D.y, D.x) of segment P1P2."""
    d = sub(p2, p1)
    return normalize((-d[1], d[0]))


def side_of_line(p1: Point, p2: Point, p: Point) -> float:
    """Signed area: cross(D, P - P1).

    > 0 and < 0 indicate opposite sides of the infinite line; 0 = on the line.
    """
    return cross(sub(p2, p1), sub(p, p1))


def _orient(a: Point, b: Point, c: Point) -> int:
    """Orientation of triplet (a, b, c): 1 = CCW, -1 = CW, 0 = collinear."""
    v = cross(sub(b, a), sub(c, a))
    if v > EPS:
        return 1
    if v < -EPS:
        return -1
    return 0


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    """True if p (already known collinear with a-b) lies within the a-b box."""
    return (min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> bool:
    """Classic orientation test: does segment a1a2 intersect segment b1b2?

    Handles touching endpoints and collinear overlap.
    """
    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)

    if o1 != o2 and o3 != o4:
        return True
    # Collinear special cases
    if o1 == 0 and _on_segment(a1, a2, b1):
        return True
    if o2 == 0 and _on_segment(a1, a2, b2):
        return True
    if o3 == 0 and _on_segment(b1, b2, a1):
        return True
    if o4 == 0 and _on_segment(b1, b2, a2):
        return True
    return False


def crossing_direction(p1: Point, p2: Point, prev: Point, curr: Point) -> int:
    """Determine whether the motion prev -> curr crosses segment P1P2.

    Returns
    -------
    +1  crossed moving along +N (Direction A)
    -1  crossed moving along -N (Direction B)
     0  no valid crossing

    Algorithm
    ---------
    1. Movement vector V = curr - prev.
    2. Side test: s_prev = cross(D, prev - P1), s_curr = cross(D, curr - P1).
       A real crossing requires the point to leave one side and reach (or pass)
       the other. We require s_prev and s_curr to have strictly opposite signs,
       OR s_prev != 0 and s_curr == 0 is *not* counted (we wait until it is
       actually across) - this prevents double counting from jitter on the line.
       We do allow s_prev == 0 -> s_curr != 0 (the point was exactly on the line
       last frame and has now left it), since the earlier frame was not counted.
    3. Segment test: prev->curr must intersect the finite segment P1P2 (not just
       the infinite line), so vehicles passing beyond the gate ends are ignored.
    4. Direction: sign(dot(V, N)).
    """
    d = sub(p2, p1)
    if length(d) < EPS:
        return 0
    v = sub(curr, prev)
    if length(v) < EPS:
        return 0

    s_prev = cross(d, sub(prev, p1))
    s_curr = cross(d, sub(curr, p1))

    if abs(s_curr) <= EPS:
        return 0  # sitting on the line now; decide on a later frame
    if abs(s_prev) > EPS and (s_prev > 0) == (s_curr > 0):
        return 0  # still on the same side
    if not segments_intersect(p1, p2, prev, curr):
        return 0

    n = (-d[1], d[0])
    proj = dot(v, n)
    if proj > 0:
        return 1
    if proj < 0:
        return -1
    return 0


def arrow_points(p1: Point, p2: Point, sign: int, size: float) -> Tuple[Point, Point]:
    """Start/end points of an arrow drawn from the line midpoint along sign*N."""
    mid = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
    n = line_normal(p1, p2)
    end = (mid[0] + sign * n[0] * size, mid[1] + sign * n[1] * size)
    return mid, end


def label_point(p1: Point, p2: Point, sign: int, offset: float) -> Point:
    """Point offset from the line midpoint along sign*N (for 'A'/'B' labels)."""
    _, end = arrow_points(p1, p2, sign, offset)
    return end


def format_hms(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    if seconds is None or seconds != seconds or seconds < 0:
        seconds = 0.0
    ms = int(round((seconds - int(seconds)) * 1000))
    total = int(seconds)
    if ms == 1000:
        total += 1
        ms = 0
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
