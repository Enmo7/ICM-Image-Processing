"""Tables of where the bits go, from the files of where_bits_go.py.

    python scripts/analysis/bits_table.py --split val --models mse_q3 g00_q3 g10_q3
        --pair g00_q3 g10_q3 --pair g00_q4 g00_q6

Per model, pooled over the images of the split (sums, not a mean of per-image ratios):
  share   - percent of all bits that land in the region
  density - bits per pixel inside the region divided by the bits per pixel of the image;
            1.0 = the region gets its area's share, 2.0 = twice as many bits per pixel.
Density is the number to compare across models of different rate: it does not move just
because one model spends more bits overall.

--pair A B asks two questions, with 95% intervals from the paired image bootstrap of the
project (icm/bootstrap.py: 200 draws, seed 0):
  density B - A  - did B move bits towards a region, relative to its own rate?
  extra share    - of the bits B spends beyond A, the percent that goes to each region.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bit_map import REGIONS
from icm.bootstrap import make_draws

COLUMNS = REGIONS + ("padding",)


def load(folder, name):
    """(image ids, bits, pixels): two images x columns arrays, rows sorted by image id."""
    images = json.loads((folder / f"{name}.json").read_text())["images"]
    ids = sorted(images, key=int)
    bits = np.array([[images[i][c][0] for c in COLUMNS] for i in ids])
    pixels = np.array([[images[i][c][1] for c in COLUMNS] for i in ids])
    return ids, bits, pixels


def density(bits, pixels):
    """Per region (no padding): bpp inside the region / bpp of the whole image."""
    bpp = bits.sum() / pixels.sum()
    return bits.sum(0)[:-1] / np.maximum(pixels.sum(0)[:-1], 1) / bpp


def extra_share(bits_a, bits_b):
    """Per column: percent of the extra bits of B over A."""
    d = (bits_b - bits_a).sum(0)
    return 100 * d / d.sum()


def interval(stat, draws):
    """2.5 and 97.5 percentiles of a statistic over the bootstrap draws, per column."""
    return np.percentile(np.array([stat(idx) for idx in draws]), [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--folder", default="results/coco/bits")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    a = ap.parse_args()
    folder = Path(a.folder) / a.split
    data = {m: load(folder, m) for m in set(a.models) | {m for p in a.pair for m in p}}

    _, _, pixels = data[a.models[0]]
    area = 100 * pixels.sum(0)[:-1] / pixels.sum()
    print(f"split {a.split}, {len(pixels)} images; area share %: "
          + "  ".join(f"{r} {v:.1f}" for r, v in zip(REGIONS, area)))
    print("model".ljust(14) + "bpp".rjust(7) + "".join(f"{r[:5]:>8}%  dens" for r in REGIONS))
    for m in a.models:
        _, bits, pix = data[m]
        share = 100 * bits.sum(0) / bits.sum()
        print(m.ljust(14) + f"{bits.sum() / pix.sum():7.4f}" + "".join(
            f"{s:9.1f} {d:5.2f}" for s, d in zip(share, density(bits, pix))))

    for name_a, name_b in a.pair:
        (ids_a, bits_a, pix), (ids_b, bits_b, _) = data[name_a], data[name_b]
        assert ids_a == ids_b, "the two models were measured on different images"
        draws, _ = make_draws(len(ids_a))
        diff = lambda i: density(bits_b[i], pix[i]) - density(bits_a[i], pix[i])  # noqa: E731
        extra = lambda i: extra_share(bits_a[i], bits_b[i])                       # noqa: E731
        print(f"\n{name_b} vs {name_a}")
        for label, stat, cols in (("density B-A", diff, REGIONS), ("extra bits %", extra,
                                                                  COLUMNS)):
            lo, hi = interval(stat, draws)
            print(label.ljust(14) + "  ".join(
                f"{c} {v:+.2f} [{l:+.2f}, {h:+.2f}]" if label[0] == "d" else
                f"{c} {v:.1f} [{l:.1f}, {h:.1f}]"
                for c, v, l, h in zip(cols, stat(np.arange(len(ids_a))), lo, hi)))


if __name__ == "__main__":
    main()
