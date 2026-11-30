"""Split an HEVC Annex-B bitstream into header bytes and slice-data bytes.

The stream is a sequence of NAL units, each preceded by a start code (00 00 01 or
00 00 00 01) and a 2-byte NAL header whose first byte holds the type in bits 1..6.
Parameter sets (VPS 32, SPS 33, PPS 34), access-unit delimiters (35), end-of-sequence
markers (36, 37) and SEI messages (39, 40) describe the stream; the slice NAL units
(types 0..31) carry the picture. For a single intra frame the parameter sets are a
fixed ~100-byte cost, which is why both totals are kept (see common.py).
"""

HEADER_TYPES = {32, 33, 34, 35, 36, 37, 38, 39, 40}


def _nal_starts(data):
    """Byte offsets of every start code in the buffer (offset of the first zero)."""
    starts, i = [], 0
    while True:
        i = data.find(b"\x00\x00\x01", i)
        if i < 0:
            return starts
        begin = i - 1 if i > 0 and data[i - 1] == 0 else i      # 4-byte start code
        starts.append((begin, i + 3))                             # (code start, payload)
        i += 3


def split_hevc(buf):
    """(header_bytes, payload_bytes) of an Annex-B HEVC buffer; they sum to len(buf)."""
    data = bytes(buf)
    starts = _nal_starts(data)
    if not starts:
        raise ValueError("not an Annex-B HEVC stream: no start code")
    header = payload = 0
    for k, (begin, body) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(data)
        nal_type = (data[body] >> 1) & 0x3F
        if nal_type in HEADER_TYPES:
            header += end - begin
        else:
            payload += end - begin
    return header + starts[0][0], payload        # leading junk, if any, counts as header


# IRAP = intra random access point (BLA 16-18, IDR 19-20, CRA 21, reserved 22-23): the
# NAL types of a keyframe. x265 runs here use scenecut=0 and a fixed keyint, so the only
# intra pictures are these keyframes and the NAL type alone tells them apart.
IRAP_TYPES = set(range(16, 24))


def irap_split(buf):
    """(keyframe bytes, total bytes) of an Annex-B HEVC buffer.

    Why parameter sets count as keyframe bytes: they precede every keyframe, and a live
    stream repeats them there, so they are part of what a keyframe costs. Rule: header NAL
    units (and leading junk) are charged to the next slice; any after the last slice go
    with that last slice. Step 0 of rules/video_v2.yaml uses the ratio of the two."""
    data = bytes(buf)
    starts = _nal_starts(data)
    if not starts:
        raise ValueError("not an Annex-B HEVC stream: no start code")
    irap, pending, last_is_irap = 0, starts[0][0], False
    for k, (begin, body) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(data)
        nal_type = (data[body] >> 1) & 0x3F
        if nal_type in HEADER_TYPES:
            pending += end - begin
            continue
        last_is_irap = nal_type in IRAP_TYPES
        irap += (end - begin + pending) if last_is_irap else 0
        pending = 0
    return irap + (pending if last_is_irap else 0), len(data)
