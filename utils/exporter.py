"""CSV and Excel report generation."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

SUMMARY_BASE_COLS = ["video", "status", "model", "device", "processed_at", "duration_s", "frames",
                     "resolution", "video_fps", "processing_time_s", "direction_mode", "conf",
                     "iou", "tracker", "total", "total_A", "total_B"]
EVENT_COLS = ["video", "timestamp_hms", "timestamp_s", "frame", "track_id", "class_name",
              "class_id", "direction", "conf"]


def build_frames(results: Sequence[Tuple[Dict[str, Any], List[Dict[str, Any]]]]
                 ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Turn [(result_summary, events), ...] into (summary_df, events_df).

    Summary gets one column per class (total) and per class x direction,
    e.g. ``car``, ``car_A``, ``car_B``.
    """
    all_classes = sorted({c for r, _ in results for c in (r.get("counts") or {})})
    rows = []
    for r, _ in results:
        row = {k: r.get(k, "") for k in SUMMARY_BASE_COLS}
        counts = r.get("counts") or {}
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

    ev_rows = [{k: e.get(k, "") for k in EVENT_COLS} for _, evs in results for e in evs]
    events = pd.DataFrame(ev_rows, columns=EVENT_COLS)
    return summary, events


def export_csv(results, out_path: str) -> List[str]:
    """Write ``<base>_summary.csv`` and ``<base>_events.csv``. Returns paths."""
    base, _ = os.path.splitext(out_path)
    summary, events = build_frames(results)
    p1 = f"{base}_summary.csv"
    p2 = f"{base}_events.csv"
    # utf-8-sig so Excel opens non-ASCII class names correctly
    summary.to_csv(p1, index=False, encoding="utf-8-sig")
    events.to_csv(p2, index=False, encoding="utf-8-sig")
    return [p1, p2]


def export_xlsx(results, out_path: str) -> str:
    """Write an Excel workbook with Summary and Events sheets."""
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    if not out_path.lower().endswith(".xlsx"):
        out_path += ".xlsx"
    summary, events = build_frames(results)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        events.to_excel(writer, sheet_name="Events", index=False)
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
