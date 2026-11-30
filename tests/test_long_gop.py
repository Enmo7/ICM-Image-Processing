"""Long-GOP coding path and the keyframe byte split (rules/video_v2.yaml, step 0 and
change 1). Synthetic frames only; the round trips are skipped without ffmpeg.

What must hold for the long-GOP comparison to be fair:
- splitting a GOP into pieces with the SAME regions changes nothing (bit-exact), so the
  10-s arm differs from the 1-s arm only by the keyframe distance;
- pieces with different regions really get them (the bytes change);
- a 10-s GOP has exactly one keyframe, and the keyframe split adds up."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("imageio_ffmpeg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "codecs"))
from hevc_bytes import irap_split                              # noqa: E402
from video_chunks import decode_chunk, encode_chunk, x265_params  # noqa: E402
from video_roi import roi_args                                  # noqa: E402

W, H = 64, 48
BOX = [(0, 0, 32, 24, -6 / 51), (0, 0, W, H, 6 / 51)]
OTHER = [(32, 24, 32, 24, -6 / 51), (0, 0, W, H, 6 / 51)]


def frames(n=12):
    """Fresh noise every frame, so predicted frames carry bits the regions can steer."""
    rng = np.random.default_rng(1)
    return [rng.integers(0, 255, (H, W, 3), dtype=np.uint8) for _ in range(n)]


def nal(t, body=b"\x11" * 5):
    return b"\x00\x00\x00\x01" + bytes([t << 1, 1]) + body


def test_irap_split_charges_headers_to_the_next_slice():
    stream = nal(32) + nal(33) + nal(34) + nal(19) + nal(1) + nal(1)
    i_bytes, total = irap_split(stream)
    assert total == len(stream) and i_bytes == 4 * len(nal(1))
    assert irap_split(nal(1) + nal(19) + nal(36))[0] == 2 * len(nal(1))


def test_roi_args_single_and_split_forms():
    assert roi_args([(12, None)]) == [] and roi_args([(6, None), (6, None)]) == []
    assert roi_args([(12, BOX)])[0] == "-vf"
    args = roi_args([(6, BOX), (6, None)])
    graph = args[1]
    assert args[0] == "-filter_complex" and args[-1] == "[out]"
    assert "trim=start_frame=0:end_frame=6" in graph and "start_frame=6:end_frame=12" in graph
    assert graph.count("addroi") == 2 and "concat=n=2" in graph


def test_thread_cap_is_in_the_params():
    assert "pools" not in x265_params(26, 30)
    assert ":pools=4:frame-threads=2:" in x265_params(26, 300, threads=4)


def test_split_with_same_regions_is_bit_exact_and_other_regions_differ():
    """preset medium: ultrafast turns adaptive quantisation off, and with it addroi."""
    f = frames()
    whole, _ = encode_chunk(f, 30, "medium", [(12, BOX)], gop=12, threads=2)
    split, _ = encode_chunk(f, 30, "medium", [(6, BOX), (6, BOX)], gop=12, threads=2)
    mixed, _ = encode_chunk(f, 30, "medium", [(6, BOX), (6, OTHER)], gop=12, threads=2)
    assert whole == split and mixed != whole


def test_long_gop_has_one_keyframe_and_decode_keeps_positions():
    f = frames()
    short, _ = encode_chunk(f, 30, "ultrafast", gop=4, threads=2)
    long_, _ = encode_chunk(f, 30, "ultrafast", gop=12, threads=2)
    assert irap_split(long_)[0] < irap_split(short)[0] <= len(short)
    dec, _ = decode_chunk(long_, W, H, keep=[0, 5, 11])
    full, _ = decode_chunk(long_, W, H)
    assert full.shape == (12, H, W, 3) and np.array_equal(dec, full[[0, 5, 11]])


def test_ten_second_gop_pieces_tile_it_with_the_one_second_boxes():
    from video_job import segments_of
    row = {"width": W, "height": H}
    boxes = {("v", 45): [(1, 2, 3, 4)]}
    segs = segments_of("v", 15, 315, boxes, row, (6, 6))
    assert [n for n, _ in segs] == [30] * 10
    assert segs[1][1][0] == (1, 2, 3, 4, -6 / 51) and len(segs[0][1]) == 1   # bg only
    assert segments_of("v", 0, 15, boxes, row, (6, 6))[0][0] == 15
    assert [n for n, _ in segments_of("v", 315, 400, boxes, row, None)] == [30, 30, 25]


def test_ten_one_second_pieces_keep_every_frame_in_order():
    """300 frames, 10 pieces with different regions (the real 10-s case): the concat +
    fps=30 path must neither drop nor repeat a frame. Frame i is flat gray, 4 levels
    from its neighbours, so a one-frame shift moves the error by ~4 (YUV range shift
    is a constant, removed by the median)."""
    lv = np.array([10 + (i % 60) * 4 for i in range(300)], float)
    f = [np.full((H, W, 3), v, np.uint8) for v in lv]
    segs = [(30, BOX if i % 2 else OTHER) for i in range(10)]
    bits, _ = encode_chunk(f, 18, "medium", segs, gop=300, threads=2)
    dec, _ = decode_chunk(bits, W, H)
    err = dec.reshape(len(dec), -1).mean(1) - lv[:len(dec)]
    assert len(dec) == 300 and np.abs(err - np.median(err)).max() < 1.5
