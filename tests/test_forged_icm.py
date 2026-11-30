"""Forged .icm files: the defect, and that every forgery is refused BEFORE entropy decoding.

The defect (first test): compressai's rANS decoder accepts a forged latent string
(garbage, or empty) without any error. When run by hand it also returned a different
image on every call (reading memory past the string), so that is not asserted here,
only the silent acceptance. The fix (icm/integrity.py) is the HMAC tag; the other tests
check each refusal happens with the entropy decoder unreachable (a model that fails the
test if it is ever asked to decode). Synthetic bytes and images only.
"""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("compressai")
from icm import bitstream_v1                                  # noqa: E402
from icm.bitstream import HEAD, MAGIC, VERSION, Coded, pack   # noqa: E402
from icm.integrity import sign                                # noqa: E402
from icm.machine_codec import MachineCodec                    # noqa: E402

KEY = b"server-secret-0123456789"
DIGEST = b"D" * 8


class NeverDecode:
    """Stands in for the codec: reaching the entropy coder is a test failure."""
    def decompress(self, *a, **k):
        raise AssertionError("forged bytes reached the entropy decoder")

    compress = decompress


@pytest.fixture
def codec():
    c = MachineCodec(model="cheng2020_mse", file_key=KEY)
    c._model = lambda name, q: (NeverDecode(), DIGEST)
    return c


def forged(y=b"\x01\x02\x03", z=b"\xff\x00", h=64, w=64, digest=DIGEST, key=KEY):
    """A v2 file with a well-formed header around a garbage payload."""
    return pack(Coded("cheng2020_mse", 1, h, w, y, z, digest), key)


def test_defect_compressai_decodes_garbage_without_error():
    """Why the tag exists: the raw decoder does not notice a forged string."""
    from icm.weights import load
    model, _ = load("cheng2020_mse", 1, "unused")
    for y, z in [(b"\x01\x02\x03", b"\xff\x00"), (b"", b"")]:
        out = model.decompress([[y], [z]], (1, 1))["x_hat"]     # no exception
        assert out.shape == (1, 3, 64, 64)


def test_unsigned_garbage_is_refused(codec):
    body = forged()[:-32]
    with pytest.raises(ValueError, match="integrity"):
        codec.decode(body + b"\0" * 32)


def test_tag_from_another_key_is_refused(codec):
    with pytest.raises(ValueError, match="integrity"):
        codec.decode(forged(key=b"attacker-guess-0123456789"))


def test_one_flipped_payload_byte_is_refused(codec):
    data = bytearray(forged())
    data[HEAD.size] ^= 1
    with pytest.raises(ValueError, match="integrity"):
        codec.decode(bytes(data))


def test_legacy_forgery_is_refused_by_default(codec):
    with pytest.raises(ValueError, match="legacy"):
        codec.decode(bitstream_v1.pack(0, 1, 64, 64, b"\x01", b"\x02"))


def test_signed_header_over_the_pixel_budget_is_refused(codec):
    """Even a correctly signed file may not ask for a decode beyond the budget."""
    body = HEAD.pack(MAGIC, VERSION, 0, 1, 4000, 4000, DIGEST, 1, 1) + b"yz"
    with pytest.raises(ValueError, match="budget"):
        codec.decode(body + sign(KEY, body))


def test_file_of_other_weights_is_refused(codec):
    with pytest.raises(ValueError, match="other weights"):
        codec.decode(forged(digest=b"E" * 8))


def test_image_over_budget_is_refused_before_encoding(codec):
    with pytest.raises(ValueError, match="budget"):
        codec.encode(np.zeros((1500, 1500, 3), np.uint8), 1)


def test_no_key_means_no_coding(monkeypatch):
    monkeypatch.delenv("ICM_FILE_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ICM_FILE_KEY"):
        MachineCodec(model="cheng2020_mse").decode(forged())
    with pytest.raises(RuntimeError, match="at least"):
        MachineCodec(file_key="short")
