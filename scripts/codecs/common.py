"""Shared plumbing for every codec script: where frames come from, where results go.

The directory contract lives in icm/layout.py; this module only adds the codec-side
helpers (reading a reference frame, saving a decoded one, bitrate bookkeeping) so each
codec script holds nothing but its own encoder/decoder calls.

Two bitrates are kept per image:
- bpp         bits of the WHOLE coded file over the ORIGINAL pixel count. Comparable
              across codecs, and the one every curve and BD-rate uses.
- bpp_payload bits without the container/header overhead (JPEG: tables and markers;
              x265: parameter sets). On a 1024x576 frame a JPEG header is ~0.008 bpp,
              which is not negligible at the low rates ICM cares about, so both numbers
              are stored and the paper can show either.
"""
import json
from pathlib import Path

import cv2

from icm.layout import decoded_path, reference_path, setting_dir
from icm.provenance import write_provenance


def load_manifest(manifest):
    """Rows of the frame manifest, plus the folder their 'file' paths are relative to."""
    path = Path(manifest)
    return json.loads(path.read_text()), path.parent


def read_frame(data_dir, row):
    """The reference frame of one manifest row, as a BGR uint8 array."""
    path = reference_path(data_dir, row["file"])
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def write_decoded(data_dir, codec, setting, row, img):
    """Save a decoded frame (lossless PNG) where detect_all.py expects it."""
    out = decoded_path(data_dir, codec, setting, row["file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), img):
        raise OSError(f"could not write {out}")


def bits_per_pixel(n_bytes, row):
    """Bitrate over the ORIGINAL pixel count, so downscaling never looks free."""
    return n_bytes * 8.0 / (row["width"] * row["height"])


def save_setting(results_dir, codec, setting, bpp_by_id, extras_by_id, settings):
    """Write bpp.json, extras.json and provenance.json for one operating point."""
    out = setting_dir(results_dir, codec, setting)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bpp.json").write_text(json.dumps({str(k): v for k, v in bpp_by_id.items()}))
    (out / "extras.json").write_text(
        json.dumps({str(k): v for k, v in extras_by_id.items()}))
    write_provenance(out / "provenance.json", settings)
    return out
