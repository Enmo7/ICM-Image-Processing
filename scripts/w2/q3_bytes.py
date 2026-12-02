"""q3 report-only: bytes of each ROI arm vs plain hevc_nvenc at the SAME CQ.

    .venv/Scripts/python scripts/w2/q3_bytes.py

rules/video_w2_q3.yaml report_only "bytes vs plain at equal CQ". Payload bytes (the
elementary HEVC streams, whole clips) summed over the videos of a group, from
results/w2/rates.json (q1: w2_plain, w2_roi at 640 px) and results/w2/q3_rates.json
(q3_merge.py: the three 1280-px arms). Ratio < 1 = the arm spends fewer bytes than
plain at that CQ (not the same as saving bits at equal accuracy: that is the BD-rate).
Output: results/w2/q3_bytes.json and .txt.
"""
import json

from q3_arms import CQS, Q3
from sources import HIK, PUBLIC, RESULTS

CODECS = ["w2_roi", *Q3]


def totals(rates, group):
    """{codec/setting: bytes summed over the videos of the group}."""
    out = {}
    for alias in group:
        for key, r in rates[alias].items():
            out[key] = out.get(key, 0) + r["bytes"]
    return out


def main():
    q1 = json.loads((RESULTS / "rates.json").read_text())
    q3 = json.loads((RESULTS / "q3_rates.json").read_text())
    rates = {al: {**q1[al], **q3[al]} for al in q3}
    out, lines = {}, ["bytes of each arm / bytes of plain hevc_nvenc at the same CQ "
                      "(results/w2/rates.json, results/w2/q3_rates.json)"]
    for name, group in (("all", PUBLIC + HIK), ("public", PUBLIC), ("hik", HIK)):
        t = totals(rates, group)
        out[name] = {f"cq{q}": {c: t[f"{c}/cq{q}"] / t[f"w2_plain/cq{q}"] for c in CODECS}
                     for q in CQS}
        lines += [f"  {name} ({len(group)} videos)   " + "".join(f"{c:>9}" for c in CODECS)]
        lines += [f"    CQ {q}  plain {t[f'w2_plain/cq{q}'] / 1e6:8.1f} MB  " +
                  "".join(f"{out[name][f'cq{q}'][c]:9.3f}" for c in CODECS) for q in CQS]
    (RESULTS / "q3_bytes.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "q3_bytes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
