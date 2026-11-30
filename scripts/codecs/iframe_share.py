"""Step 0 of rules/video_v2.yaml: what share of a 1-s-GOP stream's bytes are keyframes?

    python scripts/codecs/iframe_share.py --manifest data/real/manifest.json
        --out results/real/long_gop_step0_iframe_share.txt --crfs 26 22 30 --rule-crf 26

Why first: a 10-s GOP can only save (part of) the bytes the 1-s stream spends on its
nine extra keyframes per 10 s. If keyframes are under 25% of the bytes, the long-GOP arm
cannot reach the -10% adoption bar after paying for the worse prediction across a long
GOP, so the rule drops it without running any detector.

What is coded: the plain anchor x265v_crf exactly as in x265_video.py (1-s closed
chunks starting half a second before each sampled frame, CRF, preset medium), every
chunk that holds a sampled frame. Only bytes are needed, so nothing is decoded or saved
(the frames stay private). Share of a chunk = keyframe bytes (hevc_bytes.irap_split)
/ chunk bytes; the rule reads the MEDIAN over chunks at --rule-crf, the CRF nearest the
anchor's 90%-of-reference persons AP_all point (0.091 bpp, between crf 26 and 22 in
results/real/curves_yolo11m_person_vs_x265v_crf_predicted.txt). x265 threads are capped
(--workers x --threads <= 24) so a real-time test can run beside it.
"""
import argparse
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import load_manifest
from hevc_bytes import irap_split
from video_chunks import chunk_index, encode_chunk, read_chunks, video_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from videos import video_paths                            # noqa: E402

GOP, DROP_BELOW = 30, 0.25


def video_shares(job):
    """[(video, crf, chunk start, keyframe bytes, chunk bytes, chunk frames)] of one video."""
    name, path, frames_sampled, crf, threads = job
    wanted = {chunk_index(f, GOP) for f in frames_sampled}
    out = []
    for k, start, frames in read_chunks(path, video_plan(path, GOP)):
        if k in wanted and frames:
            bits, _ = encode_chunk(frames, crf, "medium", None, GOP, threads)
            out.append((name, crf, start, *irap_split(bits), len(frames)))
    return out


def report(rows, rule_crf, sizes):
    """Text lines: median / pooled share per CRF and per video, and the rule's verdict."""
    lines = []
    for crf in sorted({r[1] for r in rows}):
        rs = [r for r in rows if r[1] == crf]
        shares = [r[3] / r[4] for r in rs]
        bpp = statistics.mean(r[4] * 8 / (sizes[r[0]] * r[5]) for r in rs)
        lines.append(f"crf {crf}: chunks {len(rs)}  median share "
                     f"{statistics.median(shares):.3f}  pooled {sum(r[3] for r in rs) / sum(r[4] for r in rs):.3f}"
                     f"  mean chunk bpp {bpp:.4f}")
        for v in sorted({r[0] for r in rs}):
            vs = [r[3] / r[4] for r in rs if r[0] == v]
            lines.append(f"    {v:18s} chunks {len(vs):4d}  median {statistics.median(vs):.3f}")
    med = statistics.median(r[3] / r[4] for r in rows if r[1] == rule_crf)
    verdict = "DROP the long-GOP arm" if med < DROP_BELOW else "KEEP the long-GOP arm"
    lines.append(f"RULE step0_iframe_share at crf {rule_crf}: median {med:.3f} "
                 f"vs threshold {DROP_BELOW:.2f} -> {verdict}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crfs", type=int, nargs="+", default=[26])
    ap.add_argument("--rule-crf", type=int, default=26)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4, help="x265 pool per worker")
    ap.add_argument("--source", default=None)
    a = ap.parse_args()
    rows, _ = load_manifest(a.manifest)
    sizes = {r["video"]: r["width"] * r["height"] for r in rows}
    jobs = [(n, str(p), [r["frame"] for r in rows if r["video"] == n], crf, a.threads)
            for crf in a.crfs for n, p in video_paths(a.source)]
    with ProcessPoolExecutor(a.workers) as pool:
        found = [row for part in pool.map(video_shares, jobs) for row in part]
    lines = report(found, a.rule_crf, sizes)
    Path(a.out).write_text("\n".join([" ".join(sys.argv)] + lines) + "\n")
    Path(a.out).with_suffix(".json").write_text(json.dumps(found))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
