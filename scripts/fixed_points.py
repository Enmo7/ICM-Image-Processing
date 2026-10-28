"""Bits needed for 90% of the reference accuracy, and accuracy at a fixed bitrate.

    python scripts/fixed_points.py --summary results/real/summary_hardhat.json
        [--share 0.9] [--bpp 0.3]

Reads the summary written by evaluate_curves.py, so it costs nothing to run. For each
codec and size bin it prints:
  bpp@90%   bits per pixel at which the codec reaches --share of the "reference" AP
            (the detector on uncompressed images); "never" if the curve stays below.
  AP@0.30   AP at --bpp bits per pixel; "-" if the codec has no point that cheap/dear.
These complete the BD-rate table: BD-rate says how much cheaper, these say at what
accuracy level, and whether the level is reachable at all.
"""
import argparse
import json
import math
from collections import defaultdict

from icm.fixed_points import acc_at, bpp_at

BINS = ["all", "tiny", "small", "medium", "large"]


def curves(points):
    """{codec: ([bpp...], {bin: [AP...]})} from the summary's per-setting rows."""
    out = defaultdict(lambda: ([], defaultdict(list)))
    for label, row in points.items():
        codec = label.split("/")[0]
        out[codec][0].append(row["bpp"])
        for b in BINS:
            out[codec][1][b].append(row[f"AP_{b}"])
    return out


def cell(x, never="never"):
    return never.rjust(8) if x is None or math.isnan(x) else f"{x:8.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--share", type=float, default=0.9)
    ap.add_argument("--bpp", type=float, default=0.3)
    a = ap.parse_args()
    summary = json.load(open(a.summary))
    by_codec = curves(summary["points"])
    ref = by_codec.pop("reference", None)
    if ref is None:
        raise SystemExit("summary has no 'reference' row; rerun detect_all + evaluate")
    targets = {b: a.share * ref[1][b][0] for b in BINS}

    print(f"target = {a.share:.0%} of reference AP: "
          + ", ".join(f"{b} {targets[b]:.3f}" for b in BINS if not math.isnan(targets[b])))
    head = "codec".ljust(28) + "".join(b.rjust(8) for b in BINS)
    print(f"\nbpp@{a.share:.0%}\n" + head)
    for codec, (rate, acc) in sorted(by_codec.items()):
        print(codec.ljust(28) + "".join(cell(bpp_at(rate, acc[b], targets[b]))
                                        for b in BINS))
    print(f"\nAP@{a.bpp:.2f} bpp\n" + head)
    for codec, (rate, acc) in sorted(by_codec.items()):
        print(codec.ljust(28) + "".join(cell(acc_at(rate, acc[b], a.bpp), "-")
                                        for b in BINS))


if __name__ == "__main__":
    main()
