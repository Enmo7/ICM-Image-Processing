"""rules/video_w2_q3.yaml: the three ROI arms with a 1280-px encoder detector.

Each arm is q1's ROI arm (edge/offline.py, same keep map, smoothing, NVENC settings,
10-s GOP, detection every N = round(0.5 s x fps) frames, same cuts) with only the
encoder-side detector changed:
  w2_q3A  yolo26s imgsz 1280 conf 0.25  primary judge YOLO11m (the other family)
  w2_q3B  yolo11s imgsz 1280 conf 0.25  primary judge YOLO26m (the other family)
  w2_q3C  yolo26s imgsz 1280 conf 0.10  primary judge YOLO11m
The plain anchor is q1's w2_plain (same files, same sampled frames); nothing is re-coded.
Files: data/w2/enc/<alias>/<sub>/roi_cq<Q>.hevc, its own box cache boxes.json (every
CQ of an arm is coded from the same detections, in one process) and job.json (log).
Pure paths and argv only (no GPU), so it can be imported anywhere.
"""
import json
import sys

from sources import ENC, ROOT, cut_seconds, source_path

CQS = [26, 30, 34, 38, 42]
W26S, W11S = ROOT / "weights" / "yolo26s.pt", ROOT / "weights" / "yolo11s.pt"
# codec name in results/w2 -> (encoder weights, imgsz, conf, folder under enc/<alias>)
Q3 = {"w2_q3A": (W26S, 1280, 0.25, "q3A"),
      "w2_q3B": (W11S, 1280, 0.25, "q3B"),
      "w2_q3C": (W26S, 1280, 0.10, "q3C")}
# primary and other judge (label tag) of each arm, rules "arms:" comments
PRIMARY = {"w2_q3A": "yolo11m_person", "w2_q3B": "yolo26m_person",
           "w2_q3C": "yolo11m_person"}
OTHER = {"w2_q3A": "yolo26m_person", "w2_q3B": "yolo11m_person",
         "w2_q3C": "yolo26m_person"}


def arm_dir(alias, codec):
    return ENC / alias / Q3[codec][3]


def q3_hevc(alias, codec, cq):
    return arm_dir(alias, codec) / f"roi_cq{cq}.hevc"


def job_log(alias, codec):
    return arm_dir(alias, codec) / "job.json"


def is_done(alias, codec, cqs=CQS):
    """Done = the log says every CQ got all source frames and every stream exists."""
    log = job_log(alias, codec)
    if not log.is_file():
        return False
    s = json.loads(log.read_text())
    return all(s["written"].get(f"roi_cq{q}") == s["source_frames"]
               and q3_hevc(alias, codec, q).is_file() for q in cqs)


def encode_argv(alias, codec, out=None, cqs=CQS, boxes=True):
    """edge.offline: one decode, the arm's detector, one ffmpeg split to all its CQs.
    out: another folder (the determinism re-run); boxes=False: no cache file at all."""
    weights, imgsz, conf, _ = Q3[codec]
    folder, cut = out or arm_dir(alias, codec), cut_seconds(alias)
    return [sys.executable, "-m", "edge.offline", "--file", str(source_path(alias)),
            "--out", str(folder), "--arm", "roi:" + ",".join(f"cq{q}" for q in cqs),
            "--weights", str(weights), "--imgsz", str(imgsz), "--conf", f"{conf:g}",
            "--log", "job.json", *(["--boxes", str(folder / "boxes.json")] if boxes else []),
            *(["--seconds", f"{cut:g}"] if cut else []), *(["--multi"] if len(cqs) > 1 else [])]


def units(alias, codecs):
    """(codec, setting, .hevc) to judge for one video: q3 arms and/or a q1 arm (the
    holdout needs its own plain grid, sources.ARMS['w2_plain'])."""
    from sources import ARMS, hevc_path
    out = []
    for c in codecs:
        if c in Q3:
            out += [(c, f"cq{q}", q3_hevc(alias, c, q)) for q in CQS]
        else:
            mode, cqs = ARMS[c]
            out += [(c, f"cq{q}", hevc_path(alias, mode, q)) for q in cqs]
    return out


def ready(alias, codecs):
    """Every stream of these codecs fully written (job logs; q1 arms via jobs.py)."""
    from jobs import done_outputs
    from sources import ARMS
    done = done_outputs(alias)
    return all(is_done(alias, c) if c in Q3 else
               {f"{ARMS[c][0]}_cq{q}" for q in ARMS[c][1]} <= done for c in codecs)
