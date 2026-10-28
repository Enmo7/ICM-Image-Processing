"""Downscale-before-coding and upscale-after-decoding, with the filter made explicit.

The "downscale, code, upscale" baseline (Le et al. 2021) is sensitive to the filters:
- Shrinking with INTER_AREA is a box filter: correct anti-aliasing, slightly soft.
  Lanczos keeps more high-frequency detail (which is exactly what tiny objects are).
- Enlarging with INTER_LINEAR blurs edges; Lanczos (and cubic) keep them sharper and
  give the detector a better chance. A paper that upscales with bilinear is handing the
  downscale baseline a handicap, so the choice is part of the codec's name.
Defaults (area down, linear up) reproduce the first runs of this project; the fair
comparison uses lanczos for both and the name says so, e.g. "jpeg_s50-lanczos-uplanczos".
"""
import cv2

FILTERS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR,
           "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def downscale(img, scale, filt="area"):
    """Shrink by `scale` (1 = unchanged) with the named filter."""
    if scale == 1:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (round(w * scale), round(h * scale)),
                      interpolation=FILTERS[filt])


def upscale(img, width, height, filt="linear"):
    """Bring a decoded image back to (width, height) with the named filter."""
    if img.shape[1] == width and img.shape[0] == height:
        return img
    return cv2.resize(img, (width, height), interpolation=FILTERS[filt])


def scale_suffix(scale, down="area", up="linear"):
    """Codec-name suffix that states the scale and any non-default filter."""
    if scale == 1:
        return ""
    name = f"_s{int(round(scale * 100))}"
    if down != "area":
        name += f"-{down}"
    if up != "linear":
        name += f"-up{up}"
    return name
