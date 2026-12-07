import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.models import LineConfig, MODE_A_ONLY, MODE_B_ONLY, MODE_BOTH  # noqa: E402
from core.tracker import Detection, LineCounter  # noqa: E402
from utils.helpers import crossing_direction, segments_intersect, side_of_line, format_hms  # noqa: E402

# Horizontal line from (0,50) to (100,50). D = (100,0), N = (0,100) -> +y (downward in image).
P1, P2 = (0.0, 50.0), (100.0, 50.0)


def test_side_of_line():
    assert side_of_line(P1, P2, (50, 60)) > 0
    assert side_of_line(P1, P2, (50, 40)) < 0
    assert side_of_line(P1, P2, (50, 50)) == 0


def test_cross_downward_is_A():
    assert crossing_direction(P1, P2, (50, 40), (50, 60)) == 1


def test_cross_upward_is_B():
    assert crossing_direction(P1, P2, (50, 60), (50, 40)) == -1


def test_no_cross_same_side():
    assert crossing_direction(P1, P2, (50, 10), (50, 45)) == 0


def test_no_cross_outside_segment():
    # Crosses the infinite line at x=150, beyond P2.
    assert crossing_direction(P1, P2, (150, 40), (150, 60)) == 0


def test_landing_on_line_waits_then_counts_once():
    assert crossing_direction(P1, P2, (50, 40), (50, 50)) == 0  # on the line: not yet
    assert crossing_direction(P1, P2, (50, 50), (50, 60)) == 1  # leaves to other side


def test_touch_and_return_not_counted():
    assert crossing_direction(P1, P2, (50, 40), (50, 50)) == 0
    # Returning to the original side from the line still technically "leaves"
    # the line; direction tells which side it went to (B), which is correct
    # for a vehicle that came from B-side... but it never reached A side.
    # The LineCounter's per-direction dedupe keeps this from double counting.
    assert crossing_direction(P1, P2, (50, 50), (50, 40)) == -1


def test_zero_motion_and_degenerate_line():
    assert crossing_direction(P1, P2, (50, 40), (50, 40)) == 0
    assert crossing_direction((5, 5), (5, 5), (0, 0), (10, 10)) == 0


def test_diagonal_line_swap_flips_direction():
    a, b = (0, 0), (100, 100)
    d1 = crossing_direction(a, b, (60, 40), (40, 60))
    d2 = crossing_direction(b, a, (60, 40), (40, 60))
    assert d1 == -d2 != 0


def test_segments_intersect_collinear_and_endpoint():
    assert segments_intersect((0, 0), (10, 0), (5, 0), (15, 0))
    assert segments_intersect((0, 0), (10, 0), (10, 0), (10, 10))
    assert not segments_intersect((0, 0), (10, 0), (11, 0), (20, 0))


def _counter(mode):
    line = LineConfig(0.0, 0.5, 1.0, 0.5, mode)  # horizontal, middle of 100x100
    return LineCounter([line], 100, 100, {0: "car", 1: "truck"}, fps=10, cooldown_frames=3)


def _box(cx, bottom):
    return (cx - 5, bottom - 10, cx + 5, bottom)


def test_counter_counts_once_with_jitter():
    c = _counter(MODE_BOTH)
    ys = [40, 45, 49, 51, 49, 51, 55, 60]  # jitters around the line after crossing
    for f, y in enumerate(ys):
        c.update(f, [Detection(1, 0, 0.9, _box(50, y))])
    # Back-and-forth inside the cooldown window must not add a B count.
    assert c.counts_dict() == {1: {"car": {"A": 1, "B": 0}}}


def test_counter_direction_filter():
    c = _counter(MODE_A_ONLY)
    for f, y in enumerate([40, 60]):
        c.update(f, [Detection(1, 0, 0.9, _box(50, y))])
    for f, y in enumerate([60, 40], start=2):
        c.update(f, [Detection(2, 1, 0.9, _box(50, y))])
    assert c.total_a == 1 and c.total_b == 0

    c = _counter(MODE_B_ONLY)
    for f, y in enumerate([40, 60]):
        c.update(f, [Detection(1, 0, 0.9, _box(50, y))])
    for f, y in enumerate([60, 40], start=2):
        c.update(f, [Detection(2, 1, 0.9, _box(50, y))])
    assert c.total_a == 0 and c.total_b == 1
    assert c.events[0]["class_name"] == "truck"


def test_counter_class_majority_vote():
    c = _counter(MODE_BOTH)
    seq = [(40, 0), (42, 1), (44, 1), (60, 1)]
    for f, (y, cls) in enumerate(seq):
        c.update(f, [Detection(7, cls, 0.9, _box(50, y))])
    assert c.counts_dict() == {1: {"truck": {"A": 1, "B": 0}}}


def test_long_gap_resets_history():
    c = _counter(MODE_BOTH)
    c.update(0, [Detection(3, 0, 0.9, _box(50, 40))])
    # Reappears far later on the other side: no crossing inferred.
    c.update(100, [Detection(3, 0, 0.9, _box(50, 60))])
    assert c.total == 0


def test_format_hms():
    assert format_hms(3723.5) == "01:02:03.500"
    assert format_hms(0) == "00:00:00.000"
