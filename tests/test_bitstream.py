"""The .icm file format (icm/bitstream.py) and one real encode/decode round trip."""
import numpy as np
import pytest

from icm.bitstream import HEAD, Coded, pack, unpack

C = Coded("cheng2020_task_g00", 3, 480, 640, b"yyyy", b"zz")


def test_round_trip_keeps_every_field():
    assert unpack(pack(C)) == C
    assert len(pack(C)) == HEAD.size + 6


def test_z_shape_rounds_up_to_the_padded_grid():
    assert C.z_shape() == (8, 10)
    assert Coded("cheng2020_mse", 1, 65, 64, b"", b"").z_shape() == (2, 1)


@pytest.mark.parametrize("data", [
    b"",                                    # empty upload
    b"ICM1",                                # truncated header
    b"XXXX" + pack(C)[4:],                  # wrong magic
    pack(C)[:-1],                           # truncated payload
    pack(C) + b"!",                         # trailing garbage
])
def test_malformed_files_are_refused(data):
    with pytest.raises(ValueError):
        unpack(data)


@pytest.mark.parametrize("field", [dict(quality=0), dict(quality=7), dict(height=0),
                                   dict(width=5000), dict(model="other")])
def test_impossible_fields_are_refused(field):
    bad = Coded(**{**C.__dict__, **field})
    with pytest.raises(ValueError):
        pack(bad)


def test_real_round_trip_matches_the_measured_codec():
    """Deployed decode == evaluation decode, bit for bit, and the size is the file size."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("compressai")
    import sys
    sys.path.insert(0, "scripts/codecs")
    from cheng_model import code_one, load_codec
    from icm.machine_codec import MachineCodec
    torch.manual_seed(0)
    img = (np.random.default_rng(0).random((70, 90, 3)) * 255).astype(np.uint8)
    codec = MachineCodec(model="cheng2020_mse")
    data = codec.encode(img, 1)
    dec_eval, total, payload, _, _ = code_one(load_codec(1), img)
    assert np.array_equal(codec.decode(data), dec_eval)
    assert len(data) == payload + HEAD.size
