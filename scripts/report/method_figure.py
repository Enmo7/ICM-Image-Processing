"""The method diagram of the final report (fig:arch): detector-checked quality choice.

    python scripts/report/method_figure.py [--out figures/m3_method.png]

Drawn from boxes and arrows only (no data, no images), so it can be committed.
Top row: the encoder side, which holds the original and the frozen detector.
Bottom row: what is sent and what the receiver does: the plain codec, nothing new.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.patches import FancyBboxPatch                      # noqa: E402

INK, MUTED, ACCENT, FILL = "#1f2328", "#57606a", "#0b6bcb", "#eef4fb"


def box(ax, x, y, text, w=1.9, h=0.8, accent=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04",
                                fc=FILL if accent else "white",
                                ec=ACCENT if accent else MUTED, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5, color=INK)


def arrow(ax, a, b, text=None, dy=0.12):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center",
                fontsize=7.5, color=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/m3_method.png")
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.text(0.1, 4.0, "Encoder (holds the original and the frozen detector)",
            fontsize=9, color=ACCENT, weight="bold")
    box(ax, 1.1, 3.0, "original\nimage")
    box(ax, 3.5, 3.0, "codec at level q\n(q = 1, 2, ..., 6)", accent=True)
    box(ax, 6.0, 3.0, "decode +\nfrozen YOLO11m", accent=True)
    box(ax, 8.6, 3.0, "agreement with\nYOLO11m on original\n(F1, small recall)",
        w=2.2, h=0.95, accent=True)
    box(ax, 11.2, 3.0, "agreement >= tau\nor q = 6 ?", accent=True)
    arrow(ax, (2.05, 3.0), (2.55, 3.0))
    arrow(ax, (4.45, 3.0), (5.05, 3.0))
    arrow(ax, (6.95, 3.0), (7.5, 3.0))
    arrow(ax, (9.7, 3.0), (10.25, 3.0))
    ax.annotate("", xy=(3.5, 3.4), xytext=(11.2, 3.4),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0,
                                connectionstyle="arc3,rad=0.18"))
    ax.text(7.3, 3.95, "no: try q + 1", fontsize=7.5, color=MUTED, ha="center")
    ax.text(0.1, 1.55, "Sent and received (unchanged codec)", fontsize=9, color=ACCENT,
            weight="bold")
    box(ax, 11.2, 0.8, ".icm file\n1-byte level + bits", w=2.0)
    box(ax, 8.0, 0.8, "decoder of\nlevel q")
    box(ax, 5.0, 0.8, "frozen detector\n(any; YOLO26m too)")
    box(ax, 2.0, 0.8, "boxes")
    arrow(ax, (11.2, 2.55), (11.2, 1.22))
    ax.text(11.35, 1.9, "yes", fontsize=7.5, color=MUTED)
    arrow(ax, (10.2, 0.8), (8.95, 0.8))
    arrow(ax, (7.05, 0.8), (5.95, 0.8))
    arrow(ax, (4.05, 0.8), (2.95, 0.8))
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
