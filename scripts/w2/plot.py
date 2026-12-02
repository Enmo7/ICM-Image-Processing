"""Step 4d: the week-2 rate-accuracy curves as one figure (numbers only, no pixels).

    .venv/Scripts/python scripts/w2/plot.py

Reads the summaries evaluate_curves.py wrote (run_eval.sh) and draws, per panel, the
three arms over bits per pixel (log axis, pooled over the 10 videos; rate of a sampled
frame = its GOP's mean frame size, sampling.gop_bpp):
  persons AP_all (YOLO11m)  - q1's main criterion
  persons AP_small (YOLO11m) - q1's guard on small people
  persons AP_all (YOLO26m)  - q1's second judge
Costs nothing (no decoding, no detector). Colour AND marker differ per arm, so the
figure also reads in grey print. Output: results/w2/curves_w2.png.
"""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402

from sources import RESULTS                                      # noqa: E402
from summaries import load                                       # noqa: E402

# arm -> (legend, colour, marker); fixed, never cycled
ARMS = {"w2_plain": ("plain hevc_nvenc (CQ 26-50)", "#2a78d6", "s"),
        "w2_roi": ("edge ROI (CQ 26-42)", "#eb6834", "o"),
        "w2_roi_idle": ("edge ROI + idle gate", "#1baf7a", "^")}
PANELS = [("summary_yolo11m_person_vs_w2_plain_q1.json", "AP_all", "persons AP_all, YOLO11m"),
          ("summary_yolo11m_person_vs_w2_plain_q1.json", "AP_small", "persons AP_small, YOLO11m"),
          ("summary_yolo26m_person_vs_w2_plain_q1.json", "AP_all", "persons AP_all, YOLO26m")]
# q2's summaries hold the idle arm (same frames, same pseudo-labels as q1's)
EXTRA = {"summary_yolo11m_person_vs_w2_plain_q1.json": "summary_yolo11m_person_vs_w2_roi_q2.json",
         "summary_yolo26m_person_vs_w2_plain_q1.json": "summary_yolo26m_person_vs_w2_roi_q2.json"}


def points(file):
    """{arm: [(bpp, row)] sorted by bpp}, merging the q2 summary's idle arm."""
    rows = load(file)["points"] | load(EXTRA[file])["points"]     # JSON or printout
    out = defaultdict(list)
    for label, row in rows.items():
        out[label.split("/")[0]].append((row["bpp"], row))
    return {a: sorted(v, key=lambda p: p[0]) for a, v in out.items() if a in ARMS}


def main():
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 4), constrained_layout=True)
    for ax, (file, metric, title) in zip(axes, PANELS):
        for arm, pts in points(file).items():
            name, colour, marker = ARMS[arm]
            ax.plot([b for b, _ in pts], [r[metric] for _, r in pts], color=colour,
                    marker=marker, label=name, linewidth=1.5,
                    linestyle="--" if arm == "w2_roi_idle" else "-")
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("bits per pixel (HEVC payload, GOP mean)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("AP vs pseudo-labels on the source")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Week 2: 10 fixed cameras, 1 frame/s judged (rules/video_w2.yaml)",
                 fontsize=11)
    fig.savefig(RESULTS / "curves_w2.png", dpi=130)
    print("->", RESULTS / "curves_w2.png")


if __name__ == "__main__":
    main()
