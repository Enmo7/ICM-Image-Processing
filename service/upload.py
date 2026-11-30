"""Uploaded image -> BGR array, with the size checked on the HEADER before decoding.

Why (found in review, 2026-11-30): the service used to call cv2.imdecode() first and
check the size after. A PNG or JPEG of a few MB can declare e.g. 30000 x 30000 pixels;
OpenCV's only guard is its own 2^30-pixel default, so it would allocate ~2.7 GB and
spend seconds decoding (on the event-loop thread, which froze every other request,
/healthz included) before the 2.1 MP budget refused it.

Now Pillow reads only the header (Image.open is lazy: no pixel data is decoded) and
the declared size must fit MAX_SIDE and MAX_PIXELS before OpenCV decodes anything.
The format must be one of ALLOWED, a short list of common camera/photo formats, so
the two libraries agree on what the bytes are and rarely used decoders (TIFF, JPEG
2000, EXR, HDR...) are not reachable from the network. The size is checked again
after decoding (EXIF rotation may swap the sides; same pixel count). The app calls
decode_image() in a worker thread, so the event loop stays free meanwhile.
"""
import io

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image

from icm.bitstream import MAX_PIXELS, MAX_SIDE

ALLOWED = {"PNG", "JPEG", "WEBP", "BMP"}


def fits(w: int, h: int) -> bool:
    return 0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE and w * h <= MAX_PIXELS


def too_big() -> HTTPException:
    return HTTPException(413, f"image above {MAX_SIDE} px a side or {MAX_PIXELS} px")


def decode_image(data: bytes) -> np.ndarray:
    """BGR uint8 image; HTTPException 400 (unreadable, other format) or 413 (too big)."""
    try:
        with Image.open(io.BytesIO(data)) as im:      # header only
            fmt, (w, h) = im.format, im.size
    except Image.DecompressionBombError:              # Pillow's own, far larger limit
        raise too_big()
    except Exception:
        raise HTTPException(400, "not a readable image")
    if fmt not in ALLOWED:
        raise HTTPException(400, f"image format {fmt} not accepted ({sorted(ALLOWED)})")
    if not fits(w, h):
        raise too_big()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not a readable image")
    if not fits(img.shape[1], img.shape[0]):
        raise too_big()
    return img
