"""The .icm v2 file format (icm/bitstream.py) and one real encode/decode round trip."""
import numpy as np
import pytest

from icm import bitstream_v1
from icm.bitstream import HEAD, MAX_PIXELS, Coded, pack, unpack
from icm.integrity import TAG_SIZE

KEY = b"k" * 32
C = Coded("cheng2020_task_g00", 3, 480, 640, b"yyyy", b"zz", b"W" * 8)


def test_round_trip_keeps_every_field():
    assert unpack(pack(C, KEY), KEY) == C
    assert len(pack(C, KEY)) == HEAD.size + 6 + TAG_SIZE


def test_z_shape_rounds_up_to_the_padded_grid():
    assert C.z_shape() == (8, 10)
    assert Coded("cheng2020_mse", 1, 65, 64, b"", b"").z_shape() == (2, 1)


@pytest.mark.parametrize("data", [
    b"",                                    # empty upload
    b"ICM2",                                # truncated header
    b"XXXX" + pack(C, KEY)[4:],             # wrong magic
    pack(C, KEY)[:-1],                      # truncated tag
    pack(C, KEY) + b"!",                    # trailing garbage (tag now misplaced)
])
def test_malformed_files_are_refused(data):
    with pytest.raises(ValueError):
        unpack(data, KEY)


@pytest.mark.parametrize("field", [dict(quality=0), dict(quality=7), dict(height=0),
                                   dict(width=5000), dict(model="other"),
                                   dict(height=1500, width=1500), dict(weights=b"x")])
def test_impossible_fields_are_refused(field):
    bad = Coded(**{**C.__dict__, **field})
    with pytest.raises(ValueError):
        pack(bad, KEY)


def test_pixel_budget_edge():
    """1920x1080 (2.07 MP) is in, one more row past the budget is out."""
    ok = Coded(**{**C.__dict__, "height": 1080, "width": 1920})
    assert unpack(pack(ok, KEY), KEY).width == 1920
    with pytest.raises(ValueError, match="budget"):
        pack(Coded(**{**C.__dict__, "height": MAX_PIXELS // 2000 + 1, "width": 2000}), KEY)


def test_legacy_v1_is_refused_unless_allowed():
    old = bitstream_v1.pack(1, 3, 480, 640, b"yyyy", b"zz")
    with pytest.raises(ValueError, match="legacy"):
        unpack(old, KEY)
    c = unpack(old, KEY, allow_legacy=True)
    assert (c.model, c.y, c.z, c.weights) == ("cheng2020_task_g00", b"yyyy", b"zz", None)
    big = bitstream_v1.pack(1, 3, 2000, 2000, b"", b"")       # same budget for v1
    with pytest.raises(ValueError, match="budget"):
        unpack(big, KEY, allow_legacy=True)


def test_real_round_trip_matches_the_measured_codec():
    """Deployed decode == evaluation decode, bit for bit; file = payload + header + tag."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("compressai")
    import sys
    sys.path.insert(0, "scripts/codecs")
    from cheng_model import code_one, load_codec
    from icm.machine_codec import MachineCodec
    torch.manual_seed(0)
    img = (np.random.default_rng(0).random((70, 90, 3)) * 255).astype(np.uint8)
    codec = MachineCodec(model="cheng2020_mse", file_key=KEY)
    data = codec.encode(img, 1)
    dec_eval, total, payload, _, _ = code_one(load_codec(1), img)
    assert np.array_equal(codec.decode(data), dec_eval)
    assert len(data) == payload + HEAD.size + TAG_SIZE
