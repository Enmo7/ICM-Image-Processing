"""The two pilot hours as one figure: our bytes vs person AP, per CQ (numbers only).

    .venv/Scripts/python scripts/w2/pilot_plot.py

Reads the json files the pilot scripts wrote (no pixels, no detector) and draws, for
each hour, our HEVC payload as a share of the camera's bytes (x, log axis) against
person AP of YOLO11m on the camera's own frames (y), with the 95% intervals on both
axes. The dashed line is the bar both pre-registered rules asked for (AP 0.95).
Points marked "test" are the ones each rule judged; the others chose or describe.
Output: figures/m3_pilot.png (used by the talk slides, m3_slides.tex).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "figures" / "m3_pilot.png"
BAR = 0.95                                  # YOLO11m AP the rules asked for

# series: legend, folder, CQs, test CQ, colour, marker (fixed, never cycled)
SERIES = [("Hour 1, min 0-20 (choice)", RES / "pilot" / "dev",
           [30, 32, 34, 36, 38, 40, 42, 44], None, "#2a78d6", "s"),
          ("Hour 1, min 40-60 (test)", RES / "pilot" / "test",
           [44], 44, "#2a78d6", "D"),
          ("Hour 2, 60 min (test at CQ 40)", RES / "pilot2" / "test",
           [38, 40, 42], 40, "#eb6834", "o")]


def point(folder, cq):
    """(ratio %, its interval, AP, its interval) of one CQ in one folder."""
    r = json.loads((folder / f"ratio_cq{cq}.json").read_text())
    a = json.loads((folder / f"ap_yolo11m_person_cq{cq}.json").read_text())
    x, (xl, xh) = 100 * r["pooled_ratio"], [100 * v for v in r["ci95"]]
    y, (yl, yh) = a["AP_all"], a["AP_all_ci95"]
    return x, (x - xl, xh - x), y, (y - yl, yh - y)


def draw(ax, label, folder, cqs, test_cq, colour, marker):
    """One series: line through its CQs, error bars, a CQ label on each point."""
    pts = [point(folder, cq) for cq in cqs]
    xs, ys = [p[0] for p in pts], [p[2] for p in pts]
    xerr = [[p[1][0] for p in pts], [p[1][1] for p in pts]]
    yerr = [[p[3][0] for p in pts], [p[3][1] for p in pts]]
    ax.errorbar(xs, ys, xerr=xerr, yerr=yerr, color=colour, marker=marker, ms=7,
                lw=2 if len(cqs) > 1 else 0, elinewidth=1, capsize=0, label=label,
                mfc="white" if test_cq is None else colour, zorder=3)
    for cq, x, y in zip(cqs, xs, ys):
        if test_cq is None and cq not in (30, 36, 40, 44):
            continue                        # selective labels, not one on every point
        name = f"CQ {cq}" + (" test" if cq == test_cq else "")
        ax.annotate(name, (x, y), textcoords="offset points", fontsize=9,
                    xytext=(8, -12) if test_cq else (-7, 7), color="#333333",
                    ha="left" if test_cq else "right")


def main():
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for s in SERIES:
        draw(ax, *s)
    ax.axhline(BAR, ls="--", lw=1, color="#555555", zorder=1)
    ax.text(1.55, BAR + 0.002, "required: AP 0.95", fontsize=9, color="#333333")
    ax.set_xscale("log")
    ax.set_xticks([1.5, 2, 3, 5, 10, 20, 30])
    ax.set_xticklabels(["1.5%", "2%", "3%", "5%", "10%", "20%", "30%"])
    ax.minorticks_off()                     # no 4x10^0-style minor labels
    ax.set_xlim(1.4, 40)
    ax.set_xlabel("our bytes as a share of the camera's own stream (log)")
    ax.set_ylabel("person AP, YOLO11m (vs camera frames)")
    ax.set_title("Pilot hours, 4 site cameras: few bytes, but both test points "
                 "miss the AP bar", fontsize=10)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
