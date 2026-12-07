"""Track lifecycle bookkeeping and directional line-crossing counting.

The detector/tracker (Ultralytics ByteTrack/BoT-SORT) gives us, per frame, a
set of (track_id, class_id, box). This module keeps a short history of each
track's anchor point and, every frame, tests the motion segment
C_{t-1} -> C_t against the counting line using the vector math in
``utils.helpers.crossing_direction``.

Duplicate-count protection
--------------------------
* A track ID is counted at most once per direction (A and B tallies are
  independent in BOTH mode, so a vehicle that U-turns is counted once each way).
* After a count, the track enters a cooldown of ``cooldown_frames`` during
  which no further crossings are evaluated (absorbs bbox jitter on the line).
* Tracks unseen for ``stale_frames`` are purged; if a track reappears after a
  gap larger than ``max_gap_frames`` its history restarts, so a long jump across
  the screen after re-identification is not mistaken for a crossing.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.models import LineConfig, MODE_A_ONLY, MODE_B_ONLY, MODE_BOTH
from utils.helpers import Point, crossing_direction, format_hms

DIR_A = "A"
DIR_B = "B"


@dataclass
class TrackState:
    last_point: Point
    last_frame: int
    class_votes: Counter = field(default_factory=Counter)
    counted_dirs: set = field(default_factory=set)
    cooldown_until: int = -1
    last_conf: float = 0.0

    @property
    def class_id(self) -> int:
        return self.class_votes.most_common(1)[0][0] if self.class_votes else -1


@dataclass
class Detection:
    track_id: int
    class_id: int
    conf: float
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)


class LineCounter:
    def __init__(self, line: LineConfig, frame_w: int, frame_h: int, class_names: Dict[int, str],
                 fps: float, anchor: str = "bottom", video_name: str = "",
                 cooldown_frames: int = 10, stale_frames: Optional[int] = None,
                 max_gap_frames: Optional[int] = None):
        self.p1, self.p2 = line.to_pixels(frame_w, frame_h)
        self.mode = line.mode
        self.class_names = dict(class_names)
        self.fps = fps if fps and fps > 0 else 30.0
        self.anchor = anchor
        self.video_name = video_name
        self.cooldown_frames = cooldown_frames
        self.stale_frames = stale_frames if stale_frames is not None else max(int(self.fps * 3), 30)
        self.max_gap_frames = max_gap_frames if max_gap_frames is not None else max(int(self.fps), 15)

        self.tracks: Dict[int, TrackState] = {}
        # counts[class_name][DIR_A|DIR_B] -> int
        self.counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {DIR_A: 0, DIR_B: 0})
        self.events: List[dict] = []

    # ------------------------------------------------------------------ utils
    def anchor_point(self, box: Tuple[float, float, float, float]) -> Point:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0
        if self.anchor == "center":
            return (cx, (y1 + y2) / 2.0)
        return (cx, y2)  # bottom-center: where the vehicle touches the road

    def _direction_enabled(self, direction: str) -> bool:
        if self.mode == MODE_BOTH:
            return True
        if self.mode == MODE_A_ONLY:
            return direction == DIR_A
        if self.mode == MODE_B_ONLY:
            return direction == DIR_B
        return True

    # ------------------------------------------------------------------ main
    def update(self, frame_idx: int, detections: List[Detection]) -> List[dict]:
        """Feed one frame of tracked detections; returns new crossing events."""
        new_events: List[dict] = []
        for det in detections:
            pt = self.anchor_point(det.box)
            st = self.tracks.get(det.track_id)
            if st is None or frame_idx - st.last_frame > self.max_gap_frames:
                # New track (or re-appeared after a long gap): start history.
                st = TrackState(last_point=pt, last_frame=frame_idx,
                                counted_dirs=st.counted_dirs if st else set())
                st.class_votes[det.class_id] += 1
                st.last_conf = det.conf
                self.tracks[det.track_id] = st
                continue

            st.class_votes[det.class_id] += 1
            st.last_conf = det.conf
            prev = st.last_point

            if frame_idx >= st.cooldown_until:
                sign = crossing_direction(self.p1, self.p2, prev, pt)
                if sign != 0:
                    direction = DIR_A if sign > 0 else DIR_B
                    if self._direction_enabled(direction) and direction not in st.counted_dirs:
                        st.counted_dirs.add(direction)
                        st.cooldown_until = frame_idx + self.cooldown_frames
                        ev = self._record(frame_idx, det.track_id, st, direction)
                        new_events.append(ev)

            st.last_point = pt
            st.last_frame = frame_idx

        self._purge(frame_idx)
        return new_events

    def _record(self, frame_idx: int, track_id: int, st: TrackState, direction: str) -> dict:
        cid = st.class_id
        cname = self.class_names.get(cid, str(cid))
        self.counts[cname][direction] += 1
        ts = frame_idx / self.fps
        ev = {
            "video": self.video_name,
            "frame": frame_idx,
            "timestamp_s": round(ts, 3),
            "timestamp_hms": format_hms(ts),
            "track_id": int(track_id),
            "class_id": int(cid),
            "class_name": cname,
            "direction": direction,
            "conf": round(float(st.last_conf), 3),
        }
        self.events.append(ev)
        return ev

    def _purge(self, frame_idx: int) -> None:
        stale = [tid for tid, st in self.tracks.items() if frame_idx - st.last_frame > self.stale_frames]
        for tid in stale:
            del self.tracks[tid]

    # ---------------------------------------------------------------- tallies
    def counts_dict(self) -> Dict[str, Dict[str, int]]:
        return {k: dict(v) for k, v in self.counts.items()}

    @property
    def total(self) -> int:
        return sum(v[DIR_A] + v[DIR_B] for v in self.counts.values())

    @property
    def total_a(self) -> int:
        return sum(v[DIR_A] for v in self.counts.values())

    @property
    def total_b(self) -> int:
        return sum(v[DIR_B] for v in self.counts.values())
