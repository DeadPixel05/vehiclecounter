"""CSV and Excel report generation.

Three tables are produced:

* **Summary**: one row per (video, counting line), with the per-direction
  tallies (and their user labels) plus per-class breakdown columns
  (``car_A``, ``car_B``, ...).
* **Events**: every crossing, linked to its saved snapshot file.
* **Videos**: per-video run metadata.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from core.models import MODE_LABELS

SUMMARY_BASE_COLS = ["video", "line_id", "line_name", "direction_mode", "dir_A_label", "count_A",
                     "dir_B_label", "count_B", "total"]
EVENT_COLS = ["video", "timestamp_hms", "timestamp_s", "frame", "line_id", "line_name",
              "direction", "direction_label", "class_name", "class_id", "track_id", "conf",
              "snapshot_file", "snapshot_path"]
VIDEO_COLS = ["video", "status", "model", "device", "processed_at", "duration_s", "frames",
              "resolution", "video_fps", "processing_time_s", "num_lines", "conf", "iou",
              "tracker", "total", "total_A", "total_B", "snapshots_saved", "snapshot_dir"]

Results = Sequence[Tuple[Dict[str, Any], List[Dict[str, Any]]]]


def build_frames(results: Results) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Turn [(result_summary, events), ...] into (summary_df, events_df, videos_df)."""
    all_classes = sorted({c for r, _ in results for ln in (r.get("lines") or [])
                          for c in (ln.get("counts") or {})})
    rows = []
    for r, _ in results:
        for ln in r.get("lines") or []:
            counts = ln.get("counts") or {}
            row = {
                "video": r.get("video", ""),
                "line_id": ln.get("line_id", ""),
                "line_name": ln.get("name", ""),
                "direction_mode": MODE_LABELS.get(ln.get("mode", ""), ln.get("mode", "")),
                "dir_A_label": ln.get("label_a", "A"),
                "count_A": ln.get("total_A", 0),
                "dir_B_label": ln.get("label_b", "B"),
                "count_B": ln.get("total_B", 0),
                "total": ln.get("total", 0),
            }
            for c in all_classes:
                a = counts.get(c, {}).get("A", 0)
                b = counts.get(c, {}).get("B", 0)
                row[c] = a + b
                row[f"{c}_A"] = a
                row[f"{c}_B"] = b
            rows.append(row)
    class_cols = []
    for c in all_classes:
        class_cols += [c, f"{c}_A", f"{c}_B"]
    summary = pd.DataFrame(rows, columns=SUMMARY_BASE_COLS + class_cols)

    ev_rows = []
    for _, evs in results:
        for e in evs:
            row = {k: e.get(k, "") for k in EVENT_COLS}
            path = e.get("snapshot", "") or ""
            row["snapshot_path"] = path
            row["snapshot_file"] = os.path.basename(path) if path else ""
            ev_rows.append(row)
    events = pd.DataFrame(ev_rows, columns=EVENT_COLS)

    videos = pd.DataFrame([{k: r.get(k, "") for k in VIDEO_COLS} for r, _ in results],
                          columns=VIDEO_COLS)
    return summary, events, videos


def export_csv(results: Results, out_path: str) -> List[str]:
    """Write ``<base>_summary.csv``, ``<base>_events.csv``, ``<base>_videos.csv``."""
    base, _ = os.path.splitext(out_path)
    summary, events, videos = build_frames(results)
    paths = [f"{base}_summary.csv", f"{base}_events.csv", f"{base}_videos.csv"]
    # utf-8-sig so Excel opens non-ASCII names correctly
    for df, p in zip((summary, events, videos), paths):
        df.to_csv(p, index=False, encoding="utf-8-sig")
    return paths


def export_xlsx(results: Results, out_path: str) -> str:
    """Write an Excel workbook with Summary, Events and Videos sheets."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    if not out_path.lower().endswith(".xlsx"):
        out_path += ".xlsx"
    summary, events, videos = build_frames(results)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        events.to_excel(writer, sheet_name="Events", index=False)
        videos.to_excel(writer, sheet_name="Videos", index=False)

        # Clickable snapshot links in the Events sheet.
        ws_ev = writer.book["Events"]
        file_col = EVENT_COLS.index("snapshot_file") + 1
        path_col = EVENT_COLS.index("snapshot_path") + 1
        link_font = Font(color="0563C1", underline="single")
        for row in range(2, ws_ev.max_row + 1):
            path = ws_ev.cell(row=row, column=path_col).value
            if path:
                cell = ws_ev.cell(row=row, column=file_col)
                cell.hyperlink = "file:///" + str(path).replace("\\", "/")
                cell.font = link_font

        header_fill = PatternFill("solid", fgColor="1F2937")
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center")
            # Auto-size columns from content (capped)
            for col_idx, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 500)), 1):
                width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(width + 2, 8), 60)
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
    return out_path
