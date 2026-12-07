import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.models import LineConfig, MODE_A_ONLY, MODE_BOTH  # noqa: E402
from core.tracker import Detection, LineCounter  # noqa: E402

NAMES = {0: "car", 1: "truck"}


def _box(cx, bottom):
    return (cx - 5, bottom - 10, cx + 5, bottom)


def _hline(y, lid, x1=0.0, x2=1.0, mode=MODE_BOTH, **kw):
    # P1 left -> P2 right: N points down (+y), so moving down = Direction A.
    return LineConfig(x1, y, x2, y, mode, name=f"L{lid}", line_id=lid, **kw)


def _run(counter, tid, cls, xs_ys, start=0):
    for f, (x, y) in enumerate(xs_ys, start=start):
        counter.update(f, [Detection(tid, cls, 0.9, _box(x, y))])


def test_parallel_lines_counted_independently():
    c = LineCounter([_hline(0.3, 1), _hline(0.6, 2)], 100, 100, NAMES, fps=10, cooldown_frames=10)
    _run(c, 1, 0, [(50, y) for y in range(20, 85, 5)])
    assert c.line_totals(1) == {"A": 1, "B": 0, "total": 1}
    assert c.line_totals(2) == {"A": 1, "B": 0, "total": 1}
    assert c.total == 2
    assert [e["line_id"] for e in c.events] == [1, 2]


def test_two_lines_crossed_in_same_frame_both_count():
    c = LineCounter([_hline(0.50, 1), _hline(0.52, 2)], 100, 100, NAMES, fps=10)
    _run(c, 1, 0, [(50, 45), (50, 55)])
    assert c.line_totals(1)["A"] == 1 and c.line_totals(2)["A"] == 1


def test_cooldown_is_per_line():
    # Line 2 is crossed 2 frames after line 1, well inside line 1's cooldown.
    c = LineCounter([_hline(0.40, 1), _hline(0.50, 2)], 100, 100, NAMES, fps=10,
                    cooldown_frames=30)
    _run(c, 1, 0, [(50, 35), (50, 42), (50, 47), (50, 52)])
    assert c.line_totals(1)["A"] == 1
    assert c.line_totals(2)["A"] == 1


def test_only_the_crossed_segment_counts():
    left = _hline(0.5, 1, 0.0, 0.4)
    right = _hline(0.5, 2, 0.6, 1.0)
    c = LineCounter([left, right], 100, 100, NAMES, fps=10)
    _run(c, 1, 0, [(20, 40), (20, 60)])
    _run(c, 2, 1, [(80, 60), (80, 40)], start=2)
    assert c.counts_dict() == {1: {"car": {"A": 1, "B": 0}},
                               2: {"truck": {"A": 0, "B": 1}}}


def test_uturn_bidirectional_counts_once_each_way():
    c = LineCounter([_hline(0.5, 1)], 100, 100, NAMES, fps=10, cooldown_frames=3)
    path = [(50, 40), (50, 60), (50, 62), (50, 64), (50, 66), (50, 40), (50, 60), (50, 40)]
    _run(c, 1, 0, path)
    assert c.line_totals(1) == {"A": 1, "B": 1, "total": 2}


def test_direction_filter_is_per_line():
    a_only = _hline(0.5, 1, mode=MODE_A_ONLY)
    both = _hline(0.5, 2, mode=MODE_BOTH)
    c = LineCounter([a_only, both], 100, 100, NAMES, fps=10)
    _run(c, 1, 0, [(50, 60), (50, 40)])  # moving up = B
    assert c.line_totals(1)["total"] == 0
    assert c.line_totals(2) == {"A": 0, "B": 1, "total": 1}


def test_event_carries_line_and_direction_label():
    ln = _hline(0.5, 7, label_a="Southbound", label_b="Northbound")
    ln.name = "Highway Exit"
    c = LineCounter([ln], 100, 100, NAMES, fps=10, video_name="v.mp4")
    _run(c, 3, 0, [(50, 40), (50, 60)])
    ev = c.events[0]
    assert ev["line_id"] == 7 and ev["line_name"] == "Highway Exit"
    assert ev["direction"] == "A" and ev["direction_label"] == "Southbound"
    assert ev["video"] == "v.mp4" and ev["snapshot"] == ""
    assert c.lines_summary()[0]["label_a"] == "Southbound"


def test_newly_reliable_reported_once():
    c = LineCounter([_hline(0.9, 1)], 100, 100, NAMES, fps=10, reliable_frames=3)
    seen = []
    for f in range(8):
        c.update(f, [Detection(5, 0, 0.9, _box(50, 20 + f)), Detection(6, 1, 0.9, _box(20, 20))])
        seen += c.newly_reliable
    assert sorted(seen) == [5, 6]


def test_lines_from_dicts_and_legacy_line():
    from core.models import lines_from_dicts
    legacy = {"x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.2, "mode": "A_ONLY"}
    lines = lines_from_dicts([legacy, dict(legacy), {"bad": 1}])
    assert len(lines) == 2
    assert lines[0].name == "Line 1" and lines[0].label_a == "A" and lines[0].mode == "A_ONLY"
    assert lines[0].line_id != lines[1].line_id
