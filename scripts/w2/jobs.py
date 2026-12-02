"""The encode jobs of one video: their commands and whether each is already done.

Two kinds of job (scripts/w2/encode_all.py runs them in a pool):
- offline: `python -m edge.offline --multi` with ONE smoothing arm (roi or idle) and
  all its CQs (one Python process, one ffmpeg split to one NVENC per CQ: identical
  bytes, 3-4x the throughput of one process per CQ; the first runs used one process
  per CQ). The first job of a video ("det") also runs yolo26s and writes the box cache
  enc/<alias>/boxes_yolo26s.json; every later job reuses it, so all arms of a video
  are coded from the SAME detections.
- plain: hevc_nvenc straight from one ffmpeg process (scripts/w2/plain.py). Measured
  on pub_bkk11 (30 s, CQ 38): byte-identical to the Python pipe path and ~4x faster
  (the pipe path is limited to ~45 fps by the 6 MB-per-frame pipe). The identity is
  re-checked over whole clips at CQ 38 on the CHECK videos (plain_cq38.hevc through
  the pipe vs plain_cq38.direct.hevc, scripts/w2/checks.py): 720p, 1080p, the
  variable-rate pub_hermanus and a 2592x1520 HEVC source. (The first runs' det jobs
  also coded plain CQ 38 through the pipe; those are checked too.) Where the check
  failed (keyframe packets differed by a few bytes), the plain grid was re-coded
  through the pipe (scripts/w2/redo_plain.sh, see plain.py).
Done = a job log job_<name>.json whose `written` count equals the source frames and
whose .hevc exists: an interrupted run can be resumed without redoing finished jobs.
"""
import json
import sys

from plain import plain_cmd
from sources import ARMS, ENC, cut_seconds, source_path

PY = sys.executable


def log_path(alias, name):
    return ENC / alias / f"job_{name}.json"


def done_outputs(alias):
    """Outputs that some job log says were fully written, and whose file exists."""
    done = set()
    for p in (ENC / alias).glob("job_*.json"):
        s = json.loads(p.read_text())
        done |= {o for o, n in s["written"].items()
                 if n == s["source_frames"] and (ENC / alias / f"{o}.hevc").is_file()}
    return done


def is_done(alias, name, outputs):
    """True if every output of the job is done (by this job or an earlier one)."""
    return set(outputs) <= done_outputs(alias)


def offline_job(alias, arms, name, multi=False):
    """(name, outputs, argv) of an edge.offline run; arms = [(mode, q), ...]."""
    folder, cut = ENC / alias, cut_seconds(alias)
    by_mode = {}
    for m, q in arms:
        by_mode.setdefault(m, []).append(q)
    argv = [PY, "-m", "edge.offline", "--file", str(source_path(alias)), "--out",
            str(folder), "--boxes", str(folder / "boxes_yolo26s.json"),
            "--log", log_path(alias, name).name,
            *[x for m, qs in by_mode.items() for x in ("--arm", f"{m}:{','.join(qs)}")],
            *(["--seconds", f"{cut:g}"] if cut else []), *(["--multi"] if multi else [])]
    return name, [f"{m}_{q}" for m, q in arms], argv


CHECK = {"pub_reus", "pub_hermanus", "hik_exit"}


def video_jobs(alias):
    """(det job, [later jobs]) of one video: every arm and CQ of rules/video_w2.yaml."""
    det_arms = [("roi", "cq26")]
    old = log_path(alias, "det")              # first runs: det also coded plain CQ 38
    if old.is_file() and "plain_cq38" in json.loads(old.read_text())["written"]:
        det_arms.append(("plain", "cq38"))
    det = offline_job(alias, det_arms, "det")
    check = alias in CHECK or len(det_arms) == 2
    later = []
    if check and len(det_arms) == 1:          # the pipe reference of the plain check
        later.append(offline_job(alias, [("plain", "cq38")], "plain_cq38_pipe"))
    done = done_outputs(alias)
    for mode, cqs in ARMS.values():
        if mode == "plain":
            for cq in cqs:
                out = f"plain_cq{cq}.direct" if cq == 38 and check else f"plain_cq{cq}"
                later.append((out, [out], ("plain", alias, f"cq{cq}", out)))
            continue
        # one process per smoothing arm, all its missing CQs (edge/offline_multi.py)
        todo = [(mode, f"cq{cq}") for cq in cqs if f"{mode}_cq{cq}" not in done
                and (mode, cq) != ("roi", 26)]
        if todo:
            later.insert(0, offline_job(alias, todo, f"{mode}_multi", multi=True))
    return det, later


def plain_argv(alias, q, out, gop):
    """The ffmpeg command of a plain job (gop from the det job's log)."""
    return plain_cmd(source_path(alias), cut_seconds(alias), q, gop,
                     ENC / alias / f"{out}.hevc")
