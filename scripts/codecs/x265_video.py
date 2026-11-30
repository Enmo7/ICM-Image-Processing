"""x265 as a real video stream, plain and with ROI boxes from a light detector.

    python scripts/codecs/x265_video.py --manifest data/real/manifest.json
        --results results/real --crfs 22 26 30 34 38 42
        --chunks data/real/chunks/manifest.json
        --boxes data/real/chunks/boxes_yolo26s_640.json --rois 6:0 6:6
    ... --rois 6:6 --no-anchor --gop-seconds 10 --workers 6 --threads 4   (long GOP)

What it answers: x265_roi.py codes each frame alone, at bitrates far above what the
site videos actually use (about 0.08 bits per pixel per frame). This codes the videos
with motion prediction, so the anchor and the ROI codec meet at real bitrates.

The plain anchor `x265v_crf` and each ROI setting (`d:b`, QP drop inside the boxes and
rise outside) are coded from the same chunks (video_job.py). Only the sampled frames
are saved and scored, so scripts/detect_all.py and the existing labels work unchanged.

--gop-seconds: keyframe distance (frames = seconds x 30; the clips run at 29.95-30.01
fps). When given, every codec name ends in `-gop<N>s`, so a 1-s rerun never overwrites
the 2026-11-02 results (those ran with x265 on every core; the capped 1-s rerun of d6-b6
gave identical per-frame rates on 363/363 frames at all 6 CRFs, checked 2026-11-30, but
the names stay apart in case another setting differs). --workers x --threads caps the
x265 threads in use.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import load_manifest, save_setting
from video_job import code_video
from video_roi import chunk_boxes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from videos import video_paths                            # noqa: E402

FPS = 30


def codecs_of(a):
    """{codec name: None or (delta, background)}; the plain anchor comes first."""
    tag = Path(a.boxes).stem.removeprefix("boxes_") if a.boxes else ""
    end = f"-gop{a.gop_seconds:g}s" if a.gop_seconds else ""
    out = {} if a.no_anchor else {"x265v_crf" + end: None}
    for spec in a.rois:
        d, b = (float(x) for x in spec.split(":"))
        out[f"x265v_crf_roi-{tag}-d{d:g}-b{b:g}-" + "-".join(a.bins) + end] = (d, b)
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ("--manifest", "--results", "--chunks", "--boxes"):
        ap.add_argument(name, required=True)
    ap.add_argument("--crfs", type=int, nargs="+", required=True)
    ap.add_argument("--rois", nargs="+", default=["6:6"], help="delta:background")
    ap.add_argument("--bins", nargs="+", default=["tiny", "small", "medium"])
    ap.add_argument("--margin", type=float, default=8.0)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--gop-seconds", type=float, default=None, help="default 1, old names")
    ap.add_argument("--no-anchor", action="store_true", help="ROI settings only")
    ap.add_argument("--workers", type=int, default=1, help="videos x CRFs in parallel")
    ap.add_argument("--threads", type=int, default=None, help="x265 pool per worker")
    ap.add_argument("--source", default=None, help="folder of the videos")
    a = ap.parse_args()
    rows, data_dir = load_manifest(a.manifest)
    boxes = chunk_boxes(a.chunks, a.boxes, a.bins, a.margin)
    codecs = codecs_of(a)
    gop = round((a.gop_seconds or 1) * FPS)
    jobs = [(str(path), [r for r in rows if r["video"] == name], crf, codecs,
             {k: v for k, v in boxes.items() if k[0] == name}, gop, a.preset, a.threads,
             data_dir)
            for name, path in video_paths(a.source) for crf in a.crfs]
    bpp, extras = {}, {}
    with ProcessPoolExecutor(a.workers) as pool:
        for crf, b, e in pool.map(code_video, jobs):
            for codec in b:
                bpp.setdefault((codec, crf), {}).update(b[codec])
                extras.setdefault((codec, crf), {}).update(e[codec])
            print(f"crf {crf}: a video done", flush=True)
    for (codec, crf), values in sorted(bpp.items()):
        save_setting(a.results, codec, f"crf{crf:02d}", values, extras[codec, crf],
                     {"codec": codec, "gop": gop, **vars(a)})
        print(f"{codec} crf{crf:02d}: {sum(values.values()) / len(values):.4f} bpp")


if __name__ == "__main__":
    main()
