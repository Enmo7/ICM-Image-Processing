"""Step 5b (viewing): the files to watch, in data/compare_w2/<alias>/ (git-ignored).

    .venv/Scripts/python scripts/w2/view_make.py [--only pub_bkk11 ...]

  source.mp4         the cut that was coded (stream copy: the original bits)
  roi_cq38.mp4       edge ROI at CQ 38 (HEVC, tagged hvc1 so Apple players open it)
  plain_matched.mp4  plain hevc_nvenc at the same average rate (view_encode.py)
  side_by_side.mp4   source | plain | ROI, each labelled with its kbit/s, scaled so the
                     three fit 1920 px wide; H.264 high profile, CRF 16, so it plays
                     everywhere (re-encoding a comparison costs a little detail, so
                     judge fine detail in the separate files).
The .mp4 of an arm is a remux (-c copy) of its .hevc: the same bytes as measured.
Frames are stacked by index (setpts=N/fps): every file holds the same frames in the
same order, so a variable-rate source (pub_hermanus) cannot drift between panels.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from packets import packet_sizes
from sampling import kbit_s
from sources import ALIASES, DATA, ROOT, cut_seconds, source_path

sys.path.insert(0, str(ROOT))
from edge.ingest import FFMPEG                                  # noqa: E402

OUT = ROOT / "data" / "compare_w2"
FONT = "C\\:/Windows/Fonts/arial.ttf"
BASE = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]


def remux(hevc, fps, out):
    subprocess.run(BASE + ["-r", f"{fps}", "-f", "hevc", "-i", str(hevc), "-c", "copy",
                           "-tag:v", "hvc1", str(out)], check=True)


def source_cut(alias, out):
    """Stream copy of the coded part; HEVC tagged hvc1, timestamps regenerated (AVI)."""
    cut, src = cut_seconds(alias), source_path(alias)
    tag = ["-tag:v", "hvc1"] if src.suffix.lower() == ".avi" else []
    subprocess.run(BASE + ["-fflags", "+genpts", "-i", str(src),
                           *(["-t", f"{cut:g}"] if cut else []), "-map", "0:v:0",
                           "-c", "copy", *tag, "-an", str(out)], check=True)


def side_by_side(alias, spec, folder, labels):
    fps, cut = spec["fps"], cut_seconds(alias)
    chains = [f"[{k}:v]setpts=N/({fps}*TB),scale=640:-2,drawtext=fontfile='{FONT}':"
              f"text='{t}':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6[v{k}]"
              for k, t in enumerate(labels)]
    graph = ";".join(chains) + ";[v0][v1][v2]hstack=inputs=3[out]"
    src = ["-i", str(source_path(alias))] if not cut else \
        ["-t", f"{cut:g}", "-i", str(source_path(alias))]
    subprocess.run(BASE + [*src, "-i", str(folder / "plain_matched.mp4"),
                           "-i", str(folder / "roi_cq38.mp4"), "-filter_complex", graph,
                           "-map", "[out]", "-frames:v", str(spec["frames"]), "-r", f"{fps}",
                           "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                           "-profile:v", "high", "-pix_fmt", "yuv420p", "-an",
                           str(folder / "side_by_side.mp4")], check=True)


def one(alias):
    spec = json.loads((DATA / "view" / f"{alias}.json").read_text())
    folder = OUT / alias
    folder.mkdir(parents=True, exist_ok=True)
    source_cut(alias, folder / "source.mp4")
    remux(spec["roi_hevc"], spec["fps"], folder / "roi_cq38.mp4")
    remux(spec["plain_hevc"], spec["fps"], folder / "plain_matched.mp4")
    src = packet_sizes(source_path(alias), raw_hevc=False, seconds=cut_seconds(alias))
    spec["source_kbit_s"] = kbit_s(sum(src), len(src), spec["fps"])
    labels = [f"source {spec['source_kbit_s']:.0f} kbit/s",
              f"plain hevc_nvenc {spec['plain_kbit_s']:.0f} kbit/s",
              f"ROI CQ 38 {spec['roi_kbit_s']:.0f} kbit/s"]
    side_by_side(alias, spec, folder, labels)
    (DATA / "view" / f"{alias}.json").write_text(json.dumps(spec, indent=1))
    print(alias, "done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    for alias in a.only or ALIASES:
        one(alias)


if __name__ == "__main__":
    main()
