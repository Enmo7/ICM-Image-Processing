"""Rate-accuracy curves for the report, read from a summary written by evaluate_curves.py.

    python scripts/report/curve_figure.py
        --summary results/coco/summary_yolo11m_test_m2.json
                  results/coco/summary_yolo11m_vs_cheng2020_mse_test_highq.json
        --out figures/m2_curves.png

Several summaries are merged point by point, a later file adding settings (here q5, q6
of the fine-tuned codec) that the earlier one lacks.

One panel per metric (AP_all, AP_tiny, AP_small), bits per original pixel on a log axis,
one line per codec, and the detector on uncompressed images as a dashed grey line (the
ceiling). Costs nothing to run: no image is decoded and no detector runs. Colours are
the validated categorical order of the reference palette, each codec also has its own
marker, so the figure reads in grey print and for colour-blind readers.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import matplotlib.ticker                                         # noqa: E402

# codec -> (legend name, colour, marker); fixed order, never cycled
CODECS = {
    "jpeg": ("JPEG", "#2a78d6", "s"),
    "x265_crf": ("x265 HEVC intra", "#eb6834", "^"),
    "cheng2020_mse": ("cheng2020, MSE (baseline)", "#1baf7a", "o"),
    "cheng2020_task_g00": ("fine-tuned, $\\gamma=0$", "#eda100", "D"),
    "cheng2020_task_g10": ("fine-tuned, $\\gamma=1$", "#e87ba4", "v"),
    "cheng2020_iino": ("Iino et al., reproduced", "#7d5bd0", "P"),
}
METRICS = [("AP_all", "AP, all objects"), ("AP_tiny", "AP, tiny (< 16$^2$ px)"),
           ("AP_small", "AP, small (16$^2$ to 32$^2$ px)")]
TICKS = [0.1, 0.2, 0.5, 1.0, 2.0]


def curves(points):
    """{codec: [(bpp, row)] sorted by bpp} from the summary's per-setting rows."""
    out = defaultdict(list)
    for label, row in points.items():
        out[label.split("/")[0]].append((row["bpp"], row))
    return {c: sorted(v, key=lambda p: p[0]) for c, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, nargs="+", help="merged in order")
    ap.add_argument("--out", default="figures/m2_curves.png")
    ap.add_argument("--max-bpp", type=float, default=2.0, help="right end of the x axis")
    a = ap.parse_args()
    points = {}
    for f in a.summary:
        points.update(json.loads(Path(f).read_text())["points"])
    data = curves(points)
    ref = data.pop("reference")[0][1]

    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 4))
    for ax, (key, title) in zip(axes, METRICS):
        for codec, (name, colour, marker) in CODECS.items():
            if codec not in data:
                continue
            pts = [(b, r[key]) for b, r in data[codec] if b <= a.max_bpp]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=2,
                    marker=marker, ms=6, mec="white", mew=1, label=name)
        ax.axhline(ref[key], color="#8a8a85", lw=1.2, ls="--", label="uncompressed")
        ax.set_xscale("log")
        ax.set_xticks(TICKS, [f"{v:g}" for v in TICKS])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("bits per original pixel (log scale)")
        ax.grid(True, color="#e6e6e3", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("COCO AP (100 test images)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9,
               frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
