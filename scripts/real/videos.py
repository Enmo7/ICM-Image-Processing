"""The real site videos used in this project, and the short names used for them.

Source folder: the environment variable ICM_REAL_VIDEOS, or --source on the command
line; the default below is this machine's folder (the user's phone videos of the rig
and the plant gate, received over WhatsApp). Only the 7 unique originals are listed:
- "WhatsApp Unknown ... .zip" and zip_contents/ hold byte-identical copies (md5 checked
  on 2026-10-26), so using them would count the same frames twice.
- annotated/ holds videos with boxes DRAWN on them by the Uniface project; boxes burnt
  into the pixels would leak the answer into the detector, so they are never used.

Short names are the ones the Uniface project already gave these clips, so results can be
cross-checked against its reports.

Caveat: these files were re-encoded by WhatsApp (H.264, 832-1024 px wide). The decoded
frames are the best "original" that exists; every codec is compared against them.
"""
import os
from pathlib import Path

DEFAULT_SOURCE = r"F:\New Try Uniface\data\Real data"

VIDEOS = {
    "Rig_wide_view": "WhatsApp Video 2026-10-15 at 12.27.33 PM.mp4",
    "Rig_floor_closeup": "WhatsApp Video 2026-10-15 at 12.27.33 PM (1).mp4",
    "Rig_video_2": "WhatsApp Video 2026-10-15 at 12.27.33 PM (2).mp4",
    "Rig_video_3": "WhatsApp Video 2026-10-15 at 12.27.33 PM (3).mp4",
    "Rig_far_view": "WhatsApp Video 2026-10-15 at 12.27.33 PM (4).mp4",
    "Rig_video_5": "WhatsApp Video 2026-10-15 at 12.27.33 PM (5).mp4",
    "Plant_gate": "WhatsApp Video 2026-10-19 at 9.37.14 AM.mp4",
}


def source_dir(override=None):
    """Folder of the videos: --source, else $ICM_REAL_VIDEOS, else this machine's path."""
    return Path(override or os.environ.get("ICM_REAL_VIDEOS", DEFAULT_SOURCE))


def video_paths(source=None):
    """(short_name, full_path) for every video; fails loudly if one is missing."""
    folder = source_dir(source)
    out = []
    for name, file in VIDEOS.items():
        path = folder / file
        if not path.is_file():
            raise FileNotFoundError(f"{path} (set ICM_REAL_VIDEOS or pass --source)")
        out.append((name, path))
    return out
