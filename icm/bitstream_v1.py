"""The legacy .icm v1 layout (no integrity tag), kept only to read old trusted files.

v1 files carry no tag, so a forged v1 file reaches the entropy decoder unchecked (the
defect described in icm/integrity.py). icm/bitstream.unpack() therefore refuses them
unless the caller passes allow_legacy=True, which it should do only for files it wrote
itself (e.g. converting an archive), never for uploads. The service never sets it.

Layout (big-endian), 19 bytes of header then the two entropy-coded strings:
    magic b"ICM1", version 1, model index, quality, height, width, len_y, len_z, y, z
This module only splits the bytes; field validation stays in icm/bitstream.py so both
versions obey the same limits (model list, quality range, pixel budget).
"""
import struct

MAGIC, VERSION = b"ICM1", 1
HEAD = struct.Struct(">4sBBBHHII")


def fields(data: bytes):
    """v1 bytes -> (model index, quality, height, width, y, z); ValueError if malformed."""
    if len(data) < HEAD.size:
        raise ValueError("file shorter than the v1 header")
    magic, ver, model, q, h, w, ny, nz = HEAD.unpack_from(data)
    if magic != MAGIC or ver != VERSION:
        raise ValueError("not an ICM1 v1 file")
    if len(data) != HEAD.size + ny + nz:
        raise ValueError("payload length does not match the header")
    y = data[HEAD.size:HEAD.size + ny]
    return model, q, h, w, y, data[HEAD.size + ny:]


def pack(model: int, q: int, h: int, w: int, y: bytes, z: bytes) -> bytes:
    """Write a v1 file. Only tests use it (to check that v1 is refused by default)."""
    return HEAD.pack(MAGIC, VERSION, model, q, h, w, len(y), len(z)) + y + z
