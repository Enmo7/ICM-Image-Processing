"""q3 step 3: judge outputs + stream sizes of the q3 arms -> the week-1 results layout.

    .venv/Scripts/python scripts/w2/q3_merge.py                      # 10 videos, 3 arms
    W2_SET=holdout .venv/Scripts/python scripts/w2/q3_merge.py --codecs w2_plain w2_q3A

Same output as merge.py (results/w2/<codec>/cq<Q>/bpp.json and dets_<tag>.json, read by
icm.runs.load_runs, so evaluate_curves.py / loco_bd.py / subset.py run unchanged) but
ONLY for the codecs asked for: on the 10 videos q1's w2_plain files are the anchor and
are never rewritten, and the rates go to q3_rates.json (q1's rates.json untouched).
Rate of a sampled frame: GOP-mean frame size over its pixels (sampling.gop_bpp), GOP
from the stream's own job log. Bytes = elementary HEVC stream = payload (asserted).
"""
import argparse
import json

from judges import JUDGES, LABELS, dets_dir, gt_path
from packets import packet_sizes
from q3_arms import Q3, job_log, units
from sampling import gop_bpp, kbit_s
from sources import ALIASES, DATA, ENC, RESULTS


def gop_of(alias, codec):
    """GOP length written by the job that coded this codec's streams."""
    logs = [job_log(alias, codec)] if codec in Q3 else sorted((ENC / alias).glob("job_*.json"))
    gops = {json.loads(p.read_text())["gop"] for p in logs}
    assert len(gops) == 1, f"{alias} {codec}: GOPs {gops}"
    return gops.pop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codecs", nargs="+", default=list(Q3))
    a = ap.parse_args()
    rows = json.loads((DATA / "manifest.json").read_text())
    cats = {t: {c["id"] for c in json.loads(gt_path(t).read_text())["categories"]}
            for t in LABELS if gt_path(t).is_file()}
    rates, merged = {}, {}
    for alias in ALIASES:
        mine = [r for r in rows if r["video"] == alias]
        n, fps = mine[0]["coded_frames"], mine[0]["fps"]
        for codec, setting, path in units(alias, a.codecs):
            gop, sizes = gop_of(alias, codec), packet_sizes(path)
            assert len(sizes) == n, f"{path}: {len(sizes)} frames, source {n}"
            assert sum(sizes) == path.stat().st_size, f"{path}: packets != file size"
            rates.setdefault(alias, {})[f"{codec}/{setting}"] = {
                "frames": n, "fps": fps, "bytes": sum(sizes), "gop": gop,
                "kbit_s": kbit_s(sum(sizes), n, fps)}
            bpp, dets = merged.setdefault((codec, setting), ({}, {t: [] for t in cats}))
            for r in mine:
                bpp[str(r["id"])] = gop_bpp(sizes, gop, r["frame"], r["width"], r["height"])
            got = json.loads((dets_dir(codec, setting) / f"{alias}.json").read_text())
            for judge, (_, tags, hik_only) in JUDGES.items():
                if judge not in got:
                    assert hik_only, f"{alias} {codec} {setting}: no {judge}"
                    continue
                for t in (t for t in tags if t in cats):   # holdout: persons only
                    dets[t] += [d for d in got[judge] if d["category_id"] in cats[t]]
    for (codec, setting), (bpp, dets) in merged.items():
        out = RESULTS / codec / setting
        out.mkdir(parents=True, exist_ok=True)
        (out / "bpp.json").write_text(json.dumps(bpp))
        for t, d in dets.items():
            if d or t != "hardhat":                   # hardhat judge not run (< 30 labels)
                (out / f"dets_{t}.json").write_text(json.dumps(d))
        print(codec, setting, len(bpp), "frames", {t: len(d) for t, d in dets.items()})
    (RESULTS / "q3_rates.json").write_text(json.dumps(rates, indent=1))


if __name__ == "__main__":
    main()
