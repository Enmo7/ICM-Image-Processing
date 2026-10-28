"""Markdown tables for RESULTS.md and the report, straight from the summary files.

    python scripts/report_tables.py --summary results/real/summary_hardhat.json
        [--bins tiny small medium] [--share 0.9]

Why a script: every number in the write-up must come from the pipeline, never be typed
or edited by hand (course AI policy, and plain hygiene). This prints, per codec and
size bin, the BD-rate against the summary's anchor with its 95% interval, the accuracy
range the BD-rate covers, each codec's best AP, and the bitrate needed for --share of
the reference AP (from icm.fixed_points). Paste the output; do not retype it.
"""
import argparse
import json
import math
from collections import defaultdict

from icm.fixed_points import bpp_at


def curves(points):
    """{codec: (rates, {bin: accuracies})} from the per-setting rows of a summary."""
    out = defaultdict(lambda: ([], defaultdict(list)))
    for label, row in points.items():
        codec = label.split("/")[0]
        out[codec][0].append(row["bpp"])
        for key, value in row.items():
            if key.startswith("AP_"):
                out[codec][1][key[3:]].append(value)
    return out


def f(x, fmt="{:.2f}", none="n/a"):
    return none if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def bd_table(summary, bins):
    """One row per (codec, bin): BD-rate [CI], range, best anchor / codec."""
    anchor = summary["provenance"]["settings"]["anchor"]
    lines = [f"| Codec | Bin | BD-rate vs {anchor} | 95% CI | AP range used | Best AP {anchor} / codec |",
             "| --- | --- | --- | --- | --- | --- |"]
    for key, r in summary["bd_rate"].items():
        codec, metric = key.split("|")
        if metric[3:] not in bins:
            continue
        lines.append(f"| {codec} | {metric[3:]} | {f(r['bd_rate'], '{:+.1f}%')} | "
                     f"[{f(r['ci95'][0], '{:+.1f}')}, {f(r['ci95'][1], '{:+.1f}')}] | "
                     f"{f(r['range'][0])}-{f(r['range'][1])} | "
                     f"{f(r['max_anchor'])} / {f(r['max_test'])} |")
    return "\n".join(lines)


def cost_table(summary, bins, share):
    """bpp needed to reach `share` of the reference AP, per codec and bin."""
    by_codec = curves(summary["points"])
    ref = by_codec.pop("reference", None)
    if ref is None:
        return "(no reference row: rerun detect_all + evaluate_curves)"
    lines = [f"| Codec | " + " | ".join(f"bpp for {share:.0%} ref AP, {b}" for b in bins)
             + " |", "| --- |" + " --- |" * len(bins)]
    for codec, (rate, acc) in sorted(by_codec.items()):
        cells = [f(bpp_at(rate, acc[b], share * ref[1][b][0]), "{:.3f}", "never")
                 for b in bins]
        lines.append(f"| {codec} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--bins", nargs="+", default=["tiny", "small", "medium", "large"])
    ap.add_argument("--share", type=float, default=0.9)
    a = ap.parse_args()
    summary = json.load(open(a.summary))
    print(bd_table(summary, a.bins), "\n")
    print(cost_table(summary, a.bins, a.share))


if __name__ == "__main__":
    main()
