"""Leave-one-clip-out helper (scripts/real/loco_bd.py): clips come from the group ids."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "real"))
from loco_bd import clips_of                                    # noqa: E402


def test_clips_split_on_hash_and_cover_every_frame_once():
    groups = ["A#0", "A#0", "B#0", "A#1", "B#2", "C"]
    clips = clips_of(groups)
    assert sorted(clips) == ["A", "B", "C"]
    assert clips["A"].tolist() == [0, 1, 3] and clips["C"].tolist() == [5]
    assert sorted(np.concatenate(list(clips.values())).tolist()) == list(range(6))
