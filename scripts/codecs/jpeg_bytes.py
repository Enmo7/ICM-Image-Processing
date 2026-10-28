"""Split a JPEG file into header bytes and entropy-coded payload bytes.

A JPEG is a sequence of marker segments (FF xx, 2-byte length, data). Everything up to
and including the SOS (start of scan) header is "header": quantisation tables, Huffman
tables, frame header, application segments. The scan data that follows, up to the next
non-restart marker, is the payload that actually encodes the picture. Progressive files
have several scans, each with its own SOS header, which this walk also handles.

Why it matters: libjpeg writes ~600 bytes of tables per file regardless of content, so
at 0.1 bpp on a 1024x576 image the header is ~8% of the "bitrate". ICM papers that quote
bpp for JPEG rarely say whether it includes headers; we store both (common.py).
"""

SOI, EOI, SOS = 0xD8, 0xD9, 0xDA
STANDALONE = {0x01, *range(0xD0, 0xD8)}    # TEM and RST0-7 carry no length field


def split_jpeg(buf):
    """(header_bytes, payload_bytes) of a JPEG byte buffer; they sum to len(buf)."""
    data = bytes(buf)
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG: missing SOI")
    header, payload, pos = 2, 0, 2
    while pos < len(data):
        if data[pos] != 0xFF:
            raise ValueError(f"marker expected at byte {pos}")
        marker = data[pos + 1]
        if marker == EOI:
            header += 2
            break
        if marker in STANDALONE:
            header += 2
            pos += 2
            continue
        length = int.from_bytes(data[pos + 2:pos + 4], "big")   # includes itself
        header += 2 + length
        pos += 2 + length
        if marker == SOS:                      # scan data: run until a real marker
            start = pos
            while pos < len(data) - 1:
                if data[pos] == 0xFF and data[pos + 1] != 0 and \
                        data[pos + 1] not in range(0xD0, 0xD8):
                    break
                pos += 1
            payload += pos - start
    return header, payload
