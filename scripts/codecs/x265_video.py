"""x265 as a real video stream, plain and with ROI boxes from a light detector.

    python scripts/codecs/x265_video.py --manifest data/real/manifest.json
        --results results/real --crfs 24 28 32 36 40 44
        --chunks data/real/chunks/manifest.json
        --boxes data/real/chunks/boxes_yolo26s_640.json --rois 6:0 6:6

What it answers: x265_roi.py codes each frame alone, at bitrates far above what the
site videos actually use (about 0.08 bits per pixel per frame). This codes the videos
with motion prediction, so the anchor and the ROI codec meet at real bitrates.

The plain anchor `x265v_crf` and each ROI setting (`d:b`, QP drop inside the boxes and
rise outside) are coded in one run from the same chunks (video_chunks.py). Rate of a
sampled frame = bits of its whole chunk / pixels of its whole chunk, so a predicted
frame is charged its share of the intra frame. Only the sampled frames are saved and
scored, so scripts/detect_all.py and the existing labels work unchanged.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from common import load_manifest, save_setting, write_decoded
from quality import ms_ssim, psnr
from video_chunks import chunk_index, code_chunk, plan_chunks
from video_roi import chunk_boxes, regions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from videos import video_paths                            # noqa: E402

GOP = 30


def codecs_of(a):
    """{codec name: None or (delta, background)}; the plain anchor comes first."""
    tag = Path(a.boxes).stem.removeprefix("boxes_") if a.boxes else ""
    out = {"x265v_crf": None}
    for spec in a.rois:
        d, b = (float(x) for x in spec.split(":"))
        out[f"x265v_crf_roi-{tag}-d{d:g}-b{b:g}-" + "-".join(a.bins)] = (d, b)
    return out


def code_video(a, path, rows, boxes, codecs, bpp, extras, data_dir):
    """Code every chunk that holds a sampled frame, at every CRF and codec."""
    cap = cv2.VideoCapture(str(path))
    plan = plan_chunks(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), GOP)
    by_chunk = {chunk_index(r["frame"], GOP): r for r in rows}
    for k, (start, end) in enumerate(plan):
        frames = [f for f in (cap.read()[1] for _ in range(end - start)) if f is not None]
        row = by_chunk.get(k)
        if row is None:
            continue
        at = row["frame"] - start
        for crf in a.crfs:
            for codec, setting in codecs.items():
                roi = regions(boxes.get((row["video"], start), []), row, setting)
                dec, bits, enc_s, dec_s = code_chunk(frames, crf, a.preset, roi, GOP)
                out = dec[at].copy()
                key = (codec, f"crf{crf:02d}")
                write_decoded(data_dir, *key, row, out)
                bpp[key][row["id"]] = len(bits) * 8.0 / (
                    row["width"] * row["height"] * len(frames))
                extras[key][row["id"]] = {"psnr": psnr(frames[at], out),
                                          "ms_ssim": ms_ssim(frames[at], out),
                                          "enc_s": enc_s, "dec_s": dec_s}
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    for name in ("--manifest", "--results", "--chunks", "--boxes"):
        ap.add_argument(name, required=True)
    ap.add_argument("--crfs", type=int, nargs="+", required=True)
    ap.add_argument("--rois", nargs="+", default=["6:6"], help="delta:background")
    ap.add_argument("--bins", nargs="+", default=["tiny", "small", "medium"])
    ap.add_argument("--margin", type=float, default=8.0)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--source", default=None, help="folder of the videos")
    a = ap.parse_args()
    rows, data_dir = load_manifest(a.manifest)
    boxes = chunk_boxes(a.chunks, a.boxes, a.bins, a.margin)
    codecs = codecs_of(a)
    bpp, extras = defaultdict(dict), defaultdict(dict)
    for name, path in video_paths(a.source):
        code_video(a, path, [r for r in rows if r["video"] == name], boxes, codecs,
                   bpp, extras, data_dir)
        print(name, "done", flush=True)
    for (codec, setting), values in bpp.items():
        save_setting(a.results, codec, setting, values, extras[codec, setting],
                     {"codec": codec, "gop": GOP, **vars(a)})
        print(f"{codec} {setting}: {sum(values.values()) / len(values):.4f} bpp")


if __name__ == "__main__":
    main()
