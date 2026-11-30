"""One video at one CRF, every codec: the unit of work x265_video.py spreads over cores.

GOP and box updates are separate clocks. The keyframe distance (`gop` frames) sets the
chunk plan; the light detector's boxes still change every second, at the same 1-s
chunk starts as in the 2026-11-02 study (data/real/chunks/boxes_*.json is keyed by them).
So a 10-s GOP is ONE x265 run whose ten 1-s pieces each carry their own regions
(video_roi.roi_args), and the 1-s and 10-s arms see identical regions on every frame:
the only difference between them is how often a keyframe is sent.

Rate of a sampled frame = bytes of its whole GOP / pixels of its whole GOP, as before,
so a predicted frame is charged its share of the keyframe; with a 10-s GOP the ten
sampled frames of a GOP share one keyframe. extras also keep the chunk's byte count,
keyframe bytes and frame count, so stream bitrates can be recomputed exactly.
"""
from collections import defaultdict

from common import write_decoded
from hevc_bytes import irap_split
from quality import ms_ssim, psnr
from video_chunks import (chunk_index, decode_chunk, encode_chunk, plan_chunks,
                          read_chunks, video_plan)
from video_roi import regions

BOX_STEP, OFFSET = 30, 15          # boxes are updated every second (30 frames)


def segments_of(video, start, end, boxes, row, setting):
    """[(n_frames, regions)] of the GOP [start, end): one piece per 1-s box update.

    GOP starts (0, 15, 15 + gop, ...) are 1-s chunk starts, so the pieces tile the GOP."""
    pieces = [(s, e) for s, e in plan_chunks(end, BOX_STEP, OFFSET) if s >= start]
    return [(e - s, regions(boxes.get((video, s), []), row, setting)) for s, e in pieces]


def code_video(job):
    """(crf, {codec: {id: bpp}}, {codec: {id: extras}}) for one video at one CRF.

    job: (path, rows of this video, crf, {codec: setting}, boxes, gop, preset, threads,
    data_dir). Decoded sampled frames are written under data_dir (private, untracked)."""
    path, rows, crf, codecs, boxes, gop, preset, threads, data_dir = job
    bpp, extras = defaultdict(dict), defaultdict(dict)
    by_chunk = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["frame"]):
        by_chunk[chunk_index(r["frame"], gop, OFFSET)].append(r)
    for k, start, frames in read_chunks(path, video_plan(path, gop, OFFSET)):
        here = by_chunk.get(k)
        if not here or not frames:
            continue
        h, w = frames[0].shape[:2]
        keep = [r["frame"] - start for r in here]
        for codec, setting in codecs.items():
            segs = segments_of(here[0]["video"], start, start + len(frames), boxes,
                               here[0], setting)
            bits, enc_s = encode_chunk(frames, crf, preset, segs, gop, threads)
            dec, dec_s = decode_chunk(bits, w, h, keep)
            if len(dec) != len(keep):
                raise RuntimeError(f"{path} chunk {k}: {len(dec)} of {len(keep)} decoded")
            key_bytes = irap_split(bits)[0]
            for r, at, out in zip(here, keep, dec):
                write_decoded(data_dir, codec, f"crf{crf:02d}", r, out)
                bpp[codec][r["id"]] = len(bits) * 8.0 / (w * h * len(frames))
                extras[codec][r["id"]] = {
                    "psnr": psnr(frames[at], out), "ms_ssim": ms_ssim(frames[at], out),
                    "enc_s": enc_s, "dec_s": dec_s, "chunk_bytes": len(bits),
                    "key_bytes": key_bytes, "chunk_frames": len(frames)}
    return crf, bpp, extras
