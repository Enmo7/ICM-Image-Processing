"""The 10 week-2 videos: short aliases, cuts, and where their local files are.

Privacy: the Hikvision clips are the site's own camera exports (employees visible) and
the public ones are YouTube re-uploads. Tracked files name ALIASES only; the alias ->
file name map lives in data/w2_sources.local.json (git-ignored, like all of data/), and
every frame or video made from them stays under data/ (rules/video_w2.yaml).

Cuts (rules/video_w2.yaml, "Data"): public clips whole (all are <= 180 s); Hikvision
clips their first 180 s (hik_exit is 178 s long, so it is whole).
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAP_FILE = ROOT / "data" / "w2_sources.local.json"
DATA = ROOT / "data" / "w2"                 # frames, encodes, decoded frames (private)
RESULTS = ROOT / "results" / "w2"           # numbers only (tracked)

PUBLIC = ["pub_bkk11", "pub_bkk19", "pub_dvo_market", "pub_dvo_barber",
          "pub_dvo_fbangoy", "pub_hermanus", "pub_reus"]
HIK = ["hik_sos2", "hik_sos1", "hik_exit"]
ALIASES = PUBLIC + HIK
# W2_SET=holdout: the q3 holdout (rules/video_w2_q3.yaml report_only), 3 live camera
# recordings, 10 min each (segments _00 + _01 joined by scripts/w2/q3_holdout_src.py).
# Same scripts, own folders: data/w2h/ (private) and results/w2/holdout/ (numbers).
# They are Hikvision NVR sub-streams but NOT the q1 "Hikvision subset": HIK stays empty
# (no hardhat judge; the rule asks for persons only, a point estimate).
if os.environ.get("W2_SET") == "holdout":
    DATA, RESULTS = ROOT / "data" / "w2h", ROOT / "results" / "w2" / "holdout"
    MAP_FILE = DATA / "sources.local.json"
    PUBLIC, HIK, ALIASES = [], [], ["cam102", "cam402", "cam502"]
ENC = DATA / "enc"                          # <alias>/<arm>_<q>.hevc + logs

# the arms and grids of rules/video_w2.yaml (codec name in results/w2 -> offline mode)
ARMS = {"w2_plain": ("plain", [26, 30, 34, 38, 42, 46, 50]),
        "w2_roi": ("roi", [26, 30, 34, 38, 42]),
        "w2_roi_idle": ("idle", [26, 30, 34, 38, 42])}


def cut_seconds(alias):
    """Seconds to use from the start of the clip; None = the whole clip."""
    return 180.0 if alias in HIK else None


def source_path(alias, map_file=MAP_FILE):
    """Local file of one alias (raises if the private map or the file is missing)."""
    names = json.loads(Path(map_file).read_text(encoding="utf-8"))
    path = ROOT / "data" / names[alias]
    if not path.is_file():
        raise FileNotFoundError(f"{alias}: source file missing (see {MAP_FILE.name})")
    return path


def hevc_path(alias, mode, cq):
    """Elementary stream written by edge.offline for one arm and quality."""
    return ENC / alias / f"{mode}_cq{cq}.hevc"
