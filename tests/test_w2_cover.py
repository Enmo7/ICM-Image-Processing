"""scripts/w2/keep_cover.py geometry: IoU, hit and mean keep over a box (synthetic)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from keep_cover import hit, iou, mean_keep                     # noqa: E402


def test_iou_basic_cases():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 50 / 150) < 1e-9
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0               # empty boxes: no crash


def test_hit_needs_iou_half():
    assert hit((0, 0, 10, 10), [(50, 50, 60, 60), (1, 0, 11, 10)])
    assert not hit((0, 0, 10, 10), [(5, 0, 15, 10)])            # IoU 1/3
    assert not hit((0, 0, 10, 10), [])


def test_mean_keep_over_cells_touched_by_the_box():
    grid = np.zeros((4, 4), np.float32)
    grid[:2, :2] = 1.0                                           # top-left 16x16 px kept
    assert mean_keep(grid, (0, 0, 16, 16)) == 1.0
    assert mean_keep(grid, (0, 0, 32, 16)) == 0.5                # half the cells kept
    assert mean_keep(grid, (17, 17, 18, 18)) == 0.0              # tiny box: one cell
    assert mean_keep(grid, (3, 3, 4, 4)) == 1.0
