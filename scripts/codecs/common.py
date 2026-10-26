"""Shared plumbing for every codec script: where frames come from, where results go.

Directory contract (all codecs follow it, so evaluation never needs codec-specific code):
    <data>/decoded/<codec>/<setting>/<file_name>     decoded frame, ORIGINAL size, PNG
    results/<dataset>/<codec>/<setting>/bpp.json    {image_id: bits per original pixel}
The decoded PNG is lossless, so the only loss measured is the codec's own.
"""
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]


def load_manifest(manifest):
    """Rows of the frame manifest, plus the folder their 'file' paths are relative to."""
    path = Path(manifest)
    return json.loads(path.read_text()), path.parent


def read_frame(data_dir, row):
    """The reference frame of one manifest row, as a BGR uint8 array."""
    img = cv2.imread(str(data_dir / row["file"]), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(data_dir / row["file"])
    return img


def write_decoded(data_dir, codec, setting, row, img):
    """Save a decoded frame where run_detector.py expects it."""
    out = data_dir / "decoded" / codec / setting / row["file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def bits_per_pixel(n_bytes, row):
    """Bitrate over the ORIGINAL pixel count, so downscaling never looks free."""
    return n_bytes * 8.0 / (row["width"] * row["height"])


def save_bpp(dataset, codec, setting, bpp_by_id):
    """Write {image_id: bpp} next to the detection results of this setting."""
    out = ROOT / "results" / dataset / codec / setting / "bpp.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({str(k): v for k, v in bpp_by_id.items()}))
    return out
