"""Street webcams: plain hevc_nvenc (10-s GOP) against the clip's own stream (report only).

    .venv/Scripts/python scripts/w2/public_vs_source.py > results/w2/public_vs_source.txt

Question (user, 2026-12-02): on real street cameras with small, far people, does plain
re-encoding save bits, and does it hurt small objects? This reads numbers that week 2
already computed (results/w2/per_video_rates.txt: plain CQ rates and persons AP_all per
video, YOLO11m; q1_curves_yolo11m_person.txt: pooled AP per size bin) plus each source
clip's video bitrate (stream copy, measured 2026-12-02, typed in below from that run).
It is NOT a pre-registered test: these videos were already seen in week 2, and the
source is a YouTube re-upload (H.264), not the camera's own stream. Pseudo-labels are
YOLO11m on the source frames, so the source scores AP 1.0 by definition.
"""
import re
from pathlib import Path

W2 = Path(__file__).resolve().parents[2] / "results" / "w2"
# Source video bitrate, kbit/s (ffmpeg stream copy of the whole clip = the week-2 cut).
SOURCE = {"pub_bkk11": 3037, "pub_bkk19": 4098, "pub_dvo_market": 4845,
          "pub_dvo_barber": 3830, "pub_dvo_fbangoy": 4697, "pub_hermanus": 3252,
          "pub_reus": 1610}


def per_video_rows():
    """{alias: {cq: (kbit/s, AP_all)}} for the plain arm, from per_video_rates.txt."""
    rows, alias = {}, None
    for line in (W2 / "per_video_rates.txt").read_text().splitlines():
        head = re.match(r"^(\w+): \d+ frames", line)
        if head:
            alias = head.group(1)
        m = re.match(r"\s+w2_plain/cq(\d+)\s+([\d.]+)\s+([\d.]+)", line)
        if m and alias in SOURCE:
            rows.setdefault(alias, {})[int(m.group(1))] = (float(m.group(2)),
                                                           float(m.group(3)))
    return rows


def main():
    print(__doc__.split("\n\n")[2].strip(), "\n")         # the 'Question' paragraph
    print(f"{'video':16s} {'source':>7s}   " + "   ".join(
        f"CQ{q}: ratio AP" for q in (26, 30, 34, 38)))
    for alias, by_cq in per_video_rows().items():
        cells = [f"{by_cq[q][0] / SOURCE[alias]:5.2f} {by_cq[q][1]:.3f}"
                 for q in (26, 30, 34, 38)]
        print(f"{alias:16s} {SOURCE[alias]:7d}   " + "   ".join(cells))
    print("\nPooled over the 10 week-2 videos, plain arm, YOLO11m AP by size "
          "(q1_curves_yolo11m_person.txt):")
    for line in (W2 / "q1_curves_yolo11m_person.txt").read_text().splitlines():
        if line.startswith("setting") or re.match(r"w2_plain/cq(26|30|34|38|42) ", line):
            print("  " + line)
            if line.startswith("setting"):
                continue
    print("\nratio = our kbit/s / the source's; AP_all per video vs the source's labels.")


if __name__ == "__main__":
    main()
