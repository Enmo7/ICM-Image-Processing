"""Harness checks, written to results/w2/checks.txt (md5 of whole streams):

    .venv/Scripts/python scripts/w2/checks.py

1. Determinism (task: "two runs give identical bytes, check it once"): pub_bkk11 was
   coded twice by fully separate runs, each running yolo26s afresh: a trial run
   (data/w2/test/det1: roi, idle, plain CQ 38 in one process) and the real one
   (enc/pub_bkk11: det job, then one process per arm). Boxes and streams must match.
2. Plain shortcut (scripts/w2/plain.py): on every video where both exist, plain CQ 38
   through the Python pipe (plain_cq38.hevc) vs one ffmpeg process
   (plain_cq38.direct.hevc). A mismatch means the direct anchor is not exactly the
   pipeline's plain arm: then the decoded pictures are compared too (framemd5), and
   the video's plain grid must have been re-coded through the pipe (redo_plain.sh).
"""
import hashlib
import subprocess

from decoded import FFMPEG
from sources import ALIASES, DATA, ENC, RESULTS


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pictures(path):
    """md5 of the decoded pictures' own md5 list (framemd5): equal = same pictures."""
    out = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "8",
                          "-f", "hevc", "-i", str(path), "-f", "framemd5", "-"],
                         capture_output=True, text=True, check=True).stdout
    return hashlib.md5("".join(ln.split(",")[-1] for ln in out.splitlines()
                               if not ln.startswith("#")).encode()).hexdigest()


def main():
    lines, bad = ["Determinism: two separate runs on pub_bkk11 (fresh yolo26s each)"], 0
    a, b = DATA / "test" / "det1", ENC / "pub_bkk11"
    for x, y in (("boxes.json", "boxes_yolo26s.json"), ("roi_cq38.hevc",) * 2,
                 ("idle_cq38.hevc",) * 2, ("plain_cq38.hevc",) * 2):
        same = md5(a / x) == md5(b / y)
        bad += not same
        lines.append(f"  {y:22s} {'identical' if same else 'DIFFERENT'}  ({md5(b / y)})")
    lines.append("Plain arm: Python pipe vs one ffmpeg process, CQ 38, whole clip")
    for alias in ALIASES:
        p, d = ENC / alias / "plain_cq38.hevc", ENC / alias / "plain_cq38.direct.hevc"
        if not (p.is_file() and d.is_file()):
            continue
        same, note = md5(p) == md5(d), ""
        if not same:
            pics = pictures(p) == pictures(d)
            redone = (ENC / alias / "job_plain_pipe_multi.json").is_file()
            bad += not redone
            note = (f"; decoded pictures {'identical' if pics else 'DIFFER'}; plain grid "
                    + ("re-coded through the pipe" if redone else "NOT re-coded"))
        lines.append(f"  {alias:16s} {'identical' if same else 'DIFFERENT'}  "
                     f"({p.stat().st_size} vs {d.stat().st_size} bytes){note}")
    lines.append(f"{'ALL CHECKS PASSED' if not bad else f'{bad} CHECK(S) FAILED'}")
    (RESULTS / "checks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
