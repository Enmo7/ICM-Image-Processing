"""The .icm file: one compressed image, self-describing, versioned.

Layout (big-endian), 19 bytes of header then the two entropy-coded strings:
    magic   4s  b"ICM1"
    version B   1
    model   B   index into MODELS (which trained codec decodes it)
    quality B   1..6, the level chosen by the encoder
    height  H   original height in pixels
    width   H   original width in pixels
    len_y   I   bytes of the latent string
    len_z   I   bytes of the hyper-latent string
    y bytes, z bytes
Everything the decoder needs is in the file; the latent grid shape follows from the
size (padded to a multiple of 64, z at 1/64). unpack() checks every field before any
decoding, so a truncated or hostile file fails here with ValueError, not deep inside
the entropy decoder: a service that accepts uploads needs that boundary.
"""
import struct
from dataclasses import dataclass

MAGIC, VERSION = b"ICM1", 1
HEAD = struct.Struct(">4sBBBHHII")
MODELS = ("cheng2020_mse", "cheng2020_task_g00")
MAX_SIDE = 4096                 # larger images are refused (memory of the decoder)


@dataclass(frozen=True)
class Coded:
    model: str
    quality: int
    height: int
    width: int
    y: bytes
    z: bytes

    def z_shape(self):
        """Hyper-latent grid (rows, cols) of the padded image, as compressai expects."""
        return (-(-self.height // 64), -(-self.width // 64))


def check(model, quality, height, width):
    """ValueError unless the fields describe something the decoder can handle."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    if not 1 <= quality <= 6:
        raise ValueError(f"quality {quality} outside 1..6")
    if not (0 < height <= MAX_SIDE and 0 < width <= MAX_SIDE):
        raise ValueError(f"size {width}x{height} outside 1..{MAX_SIDE}")


def pack(c: Coded) -> bytes:
    """Coded -> file bytes."""
    check(c.model, c.quality, c.height, c.width)
    head = HEAD.pack(MAGIC, VERSION, MODELS.index(c.model), c.quality, c.height, c.width,
                     len(c.y), len(c.z))
    return head + c.y + c.z


def unpack(data: bytes) -> Coded:
    """File bytes -> Coded; ValueError on anything malformed."""
    if len(data) < HEAD.size:
        raise ValueError("file shorter than the header")
    magic, ver, model, q, h, w, ny, nz = HEAD.unpack_from(data)
    if magic != MAGIC or ver != VERSION:
        raise ValueError("not an ICM1 file")
    if model >= len(MODELS):
        raise ValueError(f"unknown model index {model}")
    check(MODELS[model], q, h, w)
    if len(data) != HEAD.size + ny + nz:
        raise ValueError("payload length does not match the header")
    y = data[HEAD.size:HEAD.size + ny]
    return Coded(MODELS[model], q, h, w, y, data[HEAD.size + ny:])
