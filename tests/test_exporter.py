import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import AppConfig  # noqa: E402
from utils.exporter import build_frames, export_csv, export_xlsx  # noqa: E402


def _results(snap_path):
    result = {
        "video": "v1.mp4", "status": "Completed", "total": 3, "total_A": 2, "total_B": 1,
        "num_lines": 2, "snapshots_saved": 4, "snapshot_dir": os.path.dirname(snap_path),
        "lines": [
            {"line_id": 1, "name": "Downtown", "mode": "BOTH", "label_a": "Northbound",
             "label_b": "Southbound", "total_A": 1, "total_B": 1, "total": 2,
             "counts": {"car": {"A": 1, "B": 0}, "bus": {"A": 0, "B": 1}}},
            {"line_id": 2, "name": "Highway Exit", "mode": "A_ONLY", "label_a": "Exiting",
             "label_b": "B", "total_A": 1, "total_B": 0, "total": 1,
             "counts": {"car": {"A": 1, "B": 0}}},
        ],
    }
    events = [
        {"video": "v1.mp4", "timestamp_hms": "00:00:01.000", "timestamp_s": 1.0, "frame": 30,
         "line_id": 1, "line_name": "Downtown", "direction": "A", "direction_label": "Northbound",
         "class_name": "car", "class_id": 2, "track_id": 4, "conf": 0.8, "snapshot": snap_path},
        {"video": "v1.mp4", "timestamp_hms": "00:00:02.000", "timestamp_s": 2.0, "frame": 60,
         "line_id": 2, "line_name": "Highway Exit", "direction": "A", "direction_label": "Exiting",
         "class_name": "car", "class_id": 2, "track_id": 4, "conf": 0.8, "snapshot": ""},
    ]
    return [(result, events)]


def test_build_frames_per_line_summary(tmp_path):
    summary, events, videos = build_frames(_results(str(tmp_path / "s.jpg")))
    assert list(summary["line_name"]) == ["Downtown", "Highway Exit"]
    row = summary.iloc[0]
    assert row["dir_A_label"] == "Northbound" and row["count_A"] == 1 and row["count_B"] == 1
    assert row["bus_B"] == 1 and row["car_A"] == 1
    assert summary.iloc[1]["bus"] == 0
    assert events.iloc[0]["snapshot_file"] == "s.jpg"
    assert events.iloc[1]["snapshot_file"] == ""
    assert videos.iloc[0]["snapshots_saved"] == 4


def test_export_csv_and_xlsx(tmp_path):
    snap = str(tmp_path / "Downtown_Northbound_id4_car_v1_f000030.jpg")
    res = _results(snap)
    paths = export_csv(res, str(tmp_path / "out.csv"))
    assert [os.path.basename(p) for p in paths] == ["out_summary.csv", "out_events.csv",
                                                    "out_videos.csv"]
    ev = pd.read_csv(paths[1])
    assert ev.loc[0, "snapshot_path"] == snap

    out = export_xlsx(res, str(tmp_path / "out"))
    sheets = pd.read_excel(out, sheet_name=None)
    assert set(sheets) == {"Summary", "Events", "Videos"}
    from openpyxl import load_workbook
    ws = load_workbook(out)["Events"]
    headers = [c.value for c in ws[1]]
    cell = ws.cell(row=2, column=headers.index("snapshot_file") + 1)
    assert cell.hyperlink is not None and cell.hyperlink.target.endswith("f000030.jpg")


def test_config_migrates_legacy_default_line(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"default_line": {"x1": 0, "y1": 0.5, "x2": 1, "y2": 0.5,
                                              "mode": "B_ONLY"},
                             "snapshot_padding": 999}), encoding="utf-8")
    cfg = AppConfig.load(str(p))
    lines = cfg.default_lines_cfg
    assert len(lines) == 1 and lines[0].mode == "B_ONLY" and lines[0].name == "Line 1"
    assert cfg.snapshot_padding == 100
