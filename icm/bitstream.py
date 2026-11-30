"""The .icm file: one compressed image, self-describing, versioned, signed (v2).

Layout (big-endian), 27 bytes of header, the two entropy-coded strings, a 32-byte tag:
    magic   4s  b"ICM2"
    version B   2
    model   B   index into MODELS (which trained codec decodes it)
    quality B   1..6, the level chosen by the encoder
    height  H   original height in pixels
    width   H   original width in pixels
    weights 8s  first 8 bytes of the SHA-256 of the codec's parameters (icm/weights.py)
    len_y   I   bytes of the latent string
    len_z   I   bytes of the hyper-latent string
    y bytes, z bytes
    tag     32s HMAC-SHA256(key, everything above) (icm/integrity.py)
Order of checks in unpack(), each before anything more expensive:
  1. magic/version: v1 files (no tag) are refused unless allow_legacy (bitstream_v1.py);
  2. the tag, BEFORE any field is trusted: the entropy decoder silently reads garbage
     past a forged string (integrity.py), so only this server's own output reaches it;
  3. fields and the pixel budget, which also bounds decode time and memory;
  4. lengths. The caller (machine_codec) then checks the weights digest.
Why a weights digest: a file decoded by different weights (another level, a retrained
checkpoint) gives a wrong image without any error; the digest turns that into a refusal.
"""
import struct
from dataclasses import dataclass

from . import bitstream_v1
from .integrity import TAG_SIZE, sign, verify

MAGIC, VERSION = b"ICM2", 2
HEAD = struct.Struct(">4sBBBHH8sII")
MODELS = ("cheng2020_mse", "cheng2020_task_g00")
MAX_SIDE = 4096                 # per side; the 16-bit size fields allow up to 65535
MAX_PIXELS = 2_100_000          # H*W budget: 1920x1080 (2.07 MP) fits, 4K does not


@dataclass(frozen=True)
class Coded:
    model: str
    quality: int
    height: int
    width: int
    y: bytes
    z: bytes
    weights: bytes | None = None    # None only for legacy v1 files (no digest stored)

    def z_shape(self):
        """Hyper-latent grid (rows, cols) of the padded image, as compressai expects."""
        return (-(-self.height // 64), -(-self.width // 64))


def check(model, quality, height, width):
    """ValueError unless the fields describe something the decoder may spend time on."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    if not 1 <= quality <= 6:
        raise ValueError(f"quality {quality} outside 1..6")
    if not (0 < height <= MAX_SIDE and 0 < width <= MAX_SIDE):
        raise ValueError(f"size {width}x{height} outside 1..{MAX_SIDE} a side")
    if height * width > MAX_PIXELS:
        raise ValueError(f"size {width}x{height} above the {MAX_PIXELS} pixel budget")


def pack(c: Coded, key: bytes) -> bytes:
    """Coded -> signed v2 file bytes."""
    check(c.model, c.quality, c.height, c.width)
    if c.weights is None or len(c.weights) != 8:
        raise ValueError("a v2 file needs the 8-byte weights digest")
    body = HEAD.pack(MAGIC, VERSION, MODELS.index(c.model), c.quality, c.height, c.width,
                     c.weights, len(c.y), len(c.z)) + c.y + c.z
    return body + sign(key, body)


def unpack(data: bytes, key: bytes, allow_legacy=False) -> Coded:
    """File bytes -> Coded; ValueError on anything forged, malformed or over budget."""
    if data[:4] == bitstream_v1.MAGIC:
        if not allow_legacy:
            raise ValueError("legacy ICM1 file without integrity tag refused")
        model, q, h, w, y, z = bitstream_v1.fields(data)
        return _checked(model, q, h, w, y, z, None)
    if len(data) < HEAD.size + TAG_SIZE or data[:4] != MAGIC:
        raise ValueError("not an ICM2 file")
    body, tag = data[:-TAG_SIZE], data[-TAG_SIZE:]
    verify(key, body, tag)                          # nothing below runs on forged bytes
    magic, ver, model, q, h, w, digest, ny, nz = HEAD.unpack_from(body)
    if ver != VERSION:
        raise ValueError(f"unsupported version {ver}")
    if len(body) != HEAD.size + ny + nz:
        raise ValueError("payload length does not match the header")
    y = body[HEAD.size:HEAD.size + ny]
    return _checked(model, q, h, w, y, body[HEAD.size + ny:], digest)


def _checked(model, q, h, w, y, z, digest):
    """Shared field validation of v1 and v2 (same limits for both)."""
    if model >= len(MODELS):
        raise ValueError(f"unknown model index {model}")
    check(MODELS[model], q, h, w)
    return Coded(MODELS[model], q, h, w, y, z, digest)
