"""Chunk planning and one-chunk round trip of the video codec.

The plan matters more than it looks: if a sampled frame landed on a chunk start it would
be an intra frame, and every score would be flattered. Round trip skipped without ffmpeg."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("imageio_ffmpeg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "codecs"))
from video_chunks import chunk_index, code_chunk, plan_chunks   # noqa: E402
from video_roi import regions                                  # noqa: E402


def test_plan_covers_every_frame_once():
    plan = plan_chunks(100, gop=30, offset=15)
    assert plan[0] == (0, 15) and plan[1] == (15, 45) and plan[-1] == (75, 100)
    assert sum(e - s for s, e in plan) == 100


def test_sampled_frames_sit_mid_chunk_except_frame_zero():
    plan = plan_chunks(300, gop=30, offset=15)
    for frame in range(30, 300, 30):
        start, end = plan[chunk_index(frame)]
        assert start < frame < end and frame - start == 15
    assert plan[chunk_index(0)][0] == 0


def test_regions_put_boxes_first_and_anchor_has_none():
    row = {"width": 64, "height": 48}
    assert regions([(1, 2, 3, 4)], row, None) is None
    out = regions([(1, 2, 3, 4)], row, (6, 3))
    assert out[0] == (1, 2, 3, 4, -6 / 51) and out[-1] == (0, 0, 64, 48, 3 / 51)


def test_chunk_round_trip_and_rate_order():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    frames = [np.roll(base, i, axis=1) for i in range(8)]
    dec_hi, bits_hi, _, _ = code_chunk(frames, 22, gop=8)
    dec_lo, bits_lo, _, _ = code_chunk(frames, 44, gop=8)
    assert dec_hi.shape == (8, 48, 64, 3) and len(bits_hi) > len(bits_lo)
