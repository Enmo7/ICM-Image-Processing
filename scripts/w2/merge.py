"""Step 3c: per-video judge outputs + stream sizes -> the week-1 results layout.

    .venv/Scripts/python scripts/w2/merge.py

Writes, for every arm (codec) and CQ (setting), under results/w2/ (tracked numbers):
  <codec>/<setting>/bpp.json         {image_id: bits per pixel charged to the frame}
  <codec>/<setting>/dets_<tag>.json  COCO detections, one file per label tag
and results/w2/rates.json: per video and arm, coded frames, payload bytes, kbit/s.
That is the layout icm.runs.load_runs reads, so scripts/evaluate_curves.py and
scripts/real/loco_bd.py run on week 2 unchanged.
Rate of a sampled frame = the mean frame size of its GOP (sampling.gop_bpp, week-1
convention). Bytes = the elementary HEVC stream (= HEVC payload: the sum of the
packet sizes equals the file size, asserted), whole clip.
"""
import json

from judges import JUDGES, LABELS, dets_dir, gt_path
from packets import packet_sizes
from sampling import gop_bpp, kbit_s
from sources import ALIASES, ARMS, DATA, ENC, RESULTS, hevc_path


def stream(alias, mode, cq, n):
    """Packet sizes of one arm's stream, checked against the source and the file."""
    path = hevc_path(alias, mode, cq)
    sizes = packet_sizes(path)
    assert len(sizes) == n, f"{path}: {len(sizes)} frames, source {n}"
    assert sum(sizes) == path.stat().st_size, f"{path}: packets != file size"
    return sizes


def main():
    rows = json.loads((DATA / "manifest.json").read_text())
    cats = {t: {c["id"] for c in json.loads(gt_path(t).read_text())["categories"]}
            for t in LABELS}
    rates = {}
    for codec, (mode, cqs) in ARMS.items():
        for cq in cqs:
            setting, bpp, dets = f"cq{cq}", {}, {t: [] for t in LABELS}
            for alias in ALIASES:
                mine = [r for r in rows if r["video"] == alias]
                n, fps = mine[0]["coded_frames"], mine[0]["fps"]
                gop = json.loads((ENC / alias / "job_det.json").read_text())["gop"]
                sizes = stream(alias, mode, cq, n)
                rates.setdefault(alias, {})[f"{codec}/{setting}"] = {
                    "frames": n, "fps": fps, "bytes": sum(sizes), "gop": gop,
                    "kbit_s": kbit_s(sum(sizes), n, fps)}
                for r in mine:
                    bpp[str(r["id"])] = gop_bpp(sizes, gop, r["frame"], r["width"],
                                                r["height"])
                got = json.loads((dets_dir(codec, setting) / f"{alias}.json").read_text())
                for judge, (_, tags, hik_only) in JUDGES.items():
                    if judge not in got:
                        assert hik_only, f"{alias} {codec} {setting}: no {judge}"
                        continue
                    for t in tags:
                        dets[t] += [d for d in got[judge] if d["category_id"] in cats[t]]
            out = RESULTS / codec / setting
            out.mkdir(parents=True, exist_ok=True)
            (out / "bpp.json").write_text(json.dumps(bpp))
            for t, d in dets.items():
                if d or t != "hardhat":         # hardhat judge not run (< 30 labels)
                    (out / f"dets_{t}.json").write_text(json.dumps(d))
            print(codec, setting, len(bpp), "frames", {t: len(d) for t, d in dets.items()})
    (RESULTS / "rates.json").write_text(json.dumps(rates, indent=1))


if __name__ == "__main__":
    main()
