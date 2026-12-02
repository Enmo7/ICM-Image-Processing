"""Week-2 sampling, groups, GOP rates and packet parsing (scripts/w2), synthetic only."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
from packets import parse_framecrc                              # noqa: E402
from sampling import (after_switch, expected_samples, gop_bpp, group_of,  # noqa: E402
                      kbit_s, sample_indices, stride)


def test_one_frame_per_second_from_frame_zero():
    assert stride(30.0) == 30 and stride(29.97) == 30 and stride(22.25) == 22
    assert sample_indices(61, 30.0) == [0, 30, 60]
    assert expected_samples(61, 30.0) == 3 and expected_samples(60, 30.0) == 2
    assert expected_samples(0, 25.0) == 0


def test_groups_are_ten_second_segments_of_one_video():
    assert group_of("hik_exit", 0, 25.0) == "hik_exit#0"
    assert group_of("hik_exit", 249, 25.0) == "hik_exit#0"
    assert group_of("hik_exit", 250, 25.0) == "hik_exit#1"


def test_gop_rate_charges_every_frame_its_gops_mean():
    sizes = [1000, 10, 10, 10, 500, 20]          # gop 4: [1000,10,10,10], [500,20]
    assert gop_bpp(sizes, 4, 2, 2, 2) == pytest.approx(1030 * 8 / 4 / 4)
    assert gop_bpp(sizes, 4, 5, 2, 2) == pytest.approx(520 * 8 / 2 / 4)
    with pytest.raises(IndexError):
        gop_bpp(sizes, 4, 8, 2, 2)


def test_stream_rate_over_media_duration():
    assert kbit_s(125_000, 300, 30.0) == pytest.approx(100.0)   # 1 Mbit in 10 s


def test_frames_after_switch_window():
    sampled = [0, 25, 50, 75, 100]
    assert after_switch([20], sampled, 50) == [25, 50]           # 20 <= n < 70
    assert after_switch([20, 40], sampled, 50) == [25, 50, 75]   # each frame once
    assert after_switch([], sampled, 50) == []


def test_framecrc_parsing_skips_comments_and_other_streams():
    text = ("#tb 0: 1/25\n#stream#, dts, pts, duration, size, hash\n"
            "0, 0, 0, 1, 4168, 0xabc\n1, 0, 0, 1, 99, 0x1\n0, 1, 1, 1, 78, 0xdef\n")
    assert parse_framecrc(text) == [4168, 78]
    assert parse_framecrc(text, stream=1) == [99]
