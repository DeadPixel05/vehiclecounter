import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from core.snapshots import (SnapshotWriter, crop_with_padding, crossing_filename,  # noqa: E402
                            safe_part, vehicle_filename)


def _frame(w=200, h=100):
    f = np.zeros((h, w, 3), np.uint8)
    f[:, :, 1] = 128
    return f


def test_crop_padding_and_clamp():
    f = _frame()
    c = crop_with_padding(f, (50, 30, 70, 60), 10)
    assert c.shape[:2] == (50, 40)
    c = crop_with_padding(f, (2, 3, 20, 20), 12)  # clamped at the top-left
    assert c.shape[:2] == (32, 32)
    c = crop_with_padding(f, (190, 90, 205, 105), 12)  # clamped bottom-right
    assert c.shape[:2] == (22, 22)
    assert crop_with_padding(f, (300, 300, 310, 310), 0) is None
    # Crop is detached from the frame buffer.
    c = crop_with_padding(f, (10, 10, 20, 20), 0)
    f[:] = 0
    assert c[0, 0, 1] == 128


def test_safe_names():
    assert safe_part("Line 1 - Downtown") == "Line-1-Downtown"
    assert safe_part("Left→Right") == "Left-to-Right"
    assert safe_part("a/b\\c:*?") == "abc"
    assert safe_part("///") == "x"
    assert crossing_filename("Line 1", "Northbound", 5, "car", r"C:\v\traffic 01.mp4", 1234) == \
        "Line-1_Northbound_id5_car_traffic-01_f001234.jpg"
    assert vehicle_filename(9, "truck", "clip.avi", 7) == "veh_id9_truck_clip_f000007.jpg"


def test_writer_collision_suffix_and_flush(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"old")
    w = SnapshotWriter(str(tmp_path), padding=0)
    try:
        f = _frame()
        p1 = w.submit(f, (10, 10, 50, 50), "a.jpg")
        p2 = w.submit(f, (10, 10, 50, 50), "a.jpg")
        p3 = w.submit(f, (10, 10, 50, 50), "b.jpg")
        w.flush()
        assert os.path.basename(p1) == "a_2.jpg"
        assert os.path.basename(p2) == "a_3.jpg"
        assert os.path.basename(p3) == "b.jpg"
        assert (tmp_path / "a.jpg").read_bytes() == b"old"  # never overwritten
        for p in (p1, p2, p3):
            img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            assert img.shape[:2] == (40, 40)
        assert w.saved == 3 and not w.errors
    finally:
        w.close()


def test_writer_non_ascii_folder(tmp_path):
    folder = tmp_path / "snaps_ñ_日本"
    w = SnapshotWriter(str(folder), padding=5)
    try:
        p = w.submit(_frame(), (20, 20, 40, 40), "veh_id1_car_x_f000001.jpg")
        w.flush()
        assert os.path.isfile(p)
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (30, 30)
    finally:
        w.close()


def test_writer_empty_crop_returns_blank(tmp_path):
    w = SnapshotWriter(str(tmp_path))
    try:
        assert w.submit(_frame(), (500, 500, 510, 510), "x.jpg") == ""
    finally:
        w.close()
    assert w.submit(_frame(), (1, 1, 30, 30), "y.jpg") == ""  # closed
