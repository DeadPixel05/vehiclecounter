"""Track lifecycle bookkeeping and multi-line directional crossing counting.

The detector/tracker (Ultralytics ByteTrack/BoT-SORT) gives us, per frame, a
set of (track_id, class_id, box). This module keeps a short history of each
track's anchor point and, every frame, tests the motion segment
C_{t-1} -> C_t against *every* counting line (gate) using the vector math in
``utils.helpers.crossing_direction`` (finite-segment intersection, then
sign of (C_t - C_{t-1}) . N for the direction).

Independence between lines
--------------------------
All gates share one track history, but every piece of dedupe state is kept
**per line**: which directions a track has already been counted in, and the
post-count cooldown. Crossing Line 1 therefore never suppresses or influences
a count on Line 2, and a vehicle crossing three gates is counted once on each.

Duplicate-count protection (per line)
-------------------------------------
* A track ID is counted at most once per direction per line (A and B tallies
  are independent in BOTH mode, so a U-turn is counted once each way).
* After a count on a line, that line ignores the track for ``cooldown_frames``
  (absorbs bbox jitter sitting on the line).
* Tracks unseen for ``stale_frames`` are purged; if a track reappears after a
  gap larger than ``max_gap_frames`` its history restarts, so a long jump across
  the screen after re-identification is not mistaken for a crossing.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from core.models import LineConfig
from utils.helpers import Point, crossing_direction, format_hms

DIR_A = "A"
DIR_B = "B"


@dataclass
class TrackState:
    last_point: Point
    last_frame: int
    class_votes: Counter = field(default_factory=Counter)
    counted: Dict[int, Set[str]] = field(default_factory=lambda: defaultdict(set))
    cooldown_until: Dict[int, int] = field(default_factory=dict)
    last_conf: float = 0.0
    frames_seen: int = 0
    reliable_reported: bool = False

    @property
    def class_id(self) -> int:
        return self.class_votes.most_common(1)[0][0] if self.class_votes else -1


@dataclass
class Detection:
    track_id: int
    class_id: int
    conf: float
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)


@dataclass
class Gate:
    """A counting line resolved to pixel coordinates for one video."""
    cfg: LineConfig
    p1: Point
    p2: Point

    @property
    def line_id(self) -> int:
        return self.cfg.line_id

    @property
    def name(self) -> str:
        return self.cfg.name

    @property
    def mode(self) -> str:
        return self.cfg.mode


class LineCounter:
    """Counts directional crossings of any number of lines for one video."""

    def __init__(self, lines: Sequence[LineConfig], frame_w: int, frame_h: int,
                 class_names: Dict[int, str], fps: float, anchor: str = "bottom",
                 video_name: str = "", cooldown_frames: int = 10,
                 stale_frames: Optional[int] = None, max_gap_frames: Optional[int] = None,
                 reliable_frames: int = 5):
        if isinstance(lines, LineConfig):
            lines = [lines]
        self.gates: List[Gate] = []
        for ln in lines:
            p1, p2 = ln.to_pixels(frame_w, frame_h)
            self.gates.append(Gate(ln.copy(), p1, p2))
        self.class_names = dict(class_names)
        self.fps = fps if fps and fps > 0 else 30.0
        self.anchor = anchor
        self.video_name = video_name
        self.cooldown_frames = cooldown_frames
        self.stale_frames = stale_frames if stale_frames is not None else max(int(self.fps * 3), 30)
        self.max_gap_frames = max_gap_frames if max_gap_frames is not None else max(int(self.fps), 15)
        self.reliable_frames = max(1, int(reliable_frames))

        self.tracks: Dict[int, TrackState] = {}
        # counts[line_id][class_name][DIR_A|DIR_B] -> int
        self.counts: Dict[int, Dict[str, Dict[str, int]]] = {
            g.line_id: defaultdict(lambda: {DIR_A: 0, DIR_B: 0}) for g in self.gates}
        self.events: List[dict] = []
        # Track ids that became reliable during the last update() call.
        self.newly_reliable: List[int] = []

    # ------------------------------------------------------------------ utils
    def anchor_point(self, box: Tuple[float, float, float, float]) -> Point:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0
        if self.anchor == "center":
            return (cx, (y1 + y2) / 2.0)
        return (cx, y2)  # bottom-center: where the vehicle touches the road

    def class_name(self, class_id: int) -> str:
        return self.class_names.get(class_id, str(class_id))

    def gate(self, line_id: int) -> Optional[Gate]:
        return next((g for g in self.gates if g.line_id == line_id), None)

    # ------------------------------------------------------------------ main
    def update(self, frame_idx: int, detections: List[Detection]) -> List[dict]:
        """Feed one frame of tracked detections; returns new crossing events.

        Track ids that just reached ``reliable_frames`` observations are
        available afterwards in ``self.newly_reliable``.
        """
        new_events: List[dict] = []
        self.newly_reliable = []
        for det in detections:
            pt = self.anchor_point(det.box)
            st = self.tracks.get(det.track_id)
            if st is None or frame_idx - st.last_frame > self.max_gap_frames:
                # New track (or re-appeared after a long gap): restart history but
                # keep what was already counted so it can't be counted again.
                fresh = TrackState(last_point=pt, last_frame=frame_idx)
                if st is not None:
                    fresh.counted = st.counted
                    fresh.class_votes = st.class_votes
                    fresh.frames_seen = st.frames_seen
                    fresh.reliable_reported = st.reliable_reported
                st = fresh
                self.tracks[det.track_id] = st
                self._observe(st, det)
                continue

            self._observe(st, det)
            prev = st.last_point
            for g in self.gates:
                if frame_idx < st.cooldown_until.get(g.line_id, -1):
                    continue
                sign = crossing_direction(g.p1, g.p2, prev, pt)
                if sign == 0:
                    continue
                direction = DIR_A if sign > 0 else DIR_B
                done = st.counted[g.line_id]
                if g.cfg.direction_enabled(direction) and direction not in done:
                    done.add(direction)
                    st.cooldown_until[g.line_id] = frame_idx + self.cooldown_frames
                    new_events.append(self._record(frame_idx, det.track_id, st, g, direction))

            st.last_point = pt
            st.last_frame = frame_idx

        self._purge(frame_idx)
        return new_events

    def _observe(self, st: TrackState, det: Detection) -> None:
        st.class_votes[det.class_id] += 1
        st.last_conf = det.conf
        st.frames_seen += 1
        if not st.reliable_reported and st.frames_seen >= self.reliable_frames:
            st.reliable_reported = True
            self.newly_reliable.append(det.track_id)

    def _record(self, frame_idx: int, track_id: int, st: TrackState, g: Gate,
                direction: str) -> dict:
        cid = st.class_id
        cname = self.class_name(cid)
        self.counts[g.line_id][cname][direction] += 1
        ts = frame_idx / self.fps
        ev = {
            "video": self.video_name,
            "frame": frame_idx,
            "timestamp_s": round(ts, 3),
            "timestamp_hms": format_hms(ts),
            "line_id": g.line_id,
            "line_name": g.name,
            "track_id": int(track_id),
            "class_id": int(cid),
            "class_name": cname,
            "direction": direction,
            "direction_label": g.cfg.label_for(direction),
            "conf": round(float(st.last_conf), 3),
            "snapshot": "",
        }
        self.events.append(ev)
        return ev

    def _purge(self, frame_idx: int) -> None:
        stale = [tid for tid, st in self.tracks.items() if frame_idx - st.last_frame > self.stale_frames]
        for tid in stale:
            del self.tracks[tid]

    # ---------------------------------------------------------------- tallies
    def counts_dict(self) -> Dict[int, Dict[str, Dict[str, int]]]:
        """{line_id: {class_name: {"A": n, "B": n}}} (plain dicts, safe to emit)."""
        return {lid: {c: dict(v) for c, v in per.items()} for lid, per in self.counts.items()}

    def line_totals(self, line_id: int) -> Dict[str, int]:
        per = self.counts.get(line_id, {})
        a = sum(v[DIR_A] for v in per.values())
        b = sum(v[DIR_B] for v in per.values())
        return {DIR_A: a, DIR_B: b, "total": a + b}

    def lines_summary(self) -> List[dict]:
        """Per-line summary used in the result dict and exports."""
        out = []
        for g in self.gates:
            t = self.line_totals(g.line_id)
            out.append({
                "line_id": g.line_id, "name": g.name, "mode": g.mode, "color": g.cfg.color,
                "label_a": g.cfg.label_a, "label_b": g.cfg.label_b,
                "counts": {c: dict(v) for c, v in self.counts[g.line_id].items()},
                "total_A": t[DIR_A], "total_B": t[DIR_B], "total": t["total"],
            })
        return out

    @property
    def total(self) -> int:
        """All crossings on all lines (a vehicle crossing 2 lines adds 2)."""
        return self.total_a + self.total_b

    @property
    def total_a(self) -> int:
        return sum(self.line_totals(g.line_id)[DIR_A] for g in self.gates)

    @property
    def total_b(self) -> int:
        return sum(self.line_totals(g.line_id)[DIR_B] for g in self.gates)
