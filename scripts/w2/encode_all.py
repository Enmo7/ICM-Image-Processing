"""Step 2: encode every arm of every video (rules/video_w2.yaml CQ grids).

    .venv/Scripts/python scripts/w2/encode_all.py [--only pub_bkk11 ...] [--workers 6]

Jobs come from scripts/w2/jobs.py: per video the det job first (yolo26s writes the box
cache), then the jobs that need the cache: one multi-output process per smoothing arm
and one direct ffmpeg per plain CQ. Jobs run in a thread pool; each job holds one
NVENC session per output from a shared budget (budget.py). Hikvision videos (the
slowest) are queued first. A failed job is retried twice after 30 s; finished outputs
are skipped, so the script can simply be run again after an interruption.
Log: data/w2/encode_log.txt (job, wall time, failures).
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from budget import Budget
from jobs import ENC, is_done, log_path, plain_argv, video_jobs
from packets import packet_sizes
from sources import ALIASES, DATA, HIK

ROOT = Path(__file__).resolve().parents[2]
LOCK = threading.Lock()


SESSIONS = Budget(9)      # NVENC sessions of all our jobs together


def note(text):
    with LOCK, open(DATA / "encode_log.txt", "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + text + "\n")
    print(text, flush=True)


def run_plain(alias, q, out):
    """Direct ffmpeg plain job, then its log (frames counted from the stream itself)."""
    det = json.loads(log_path(alias, "det").read_text())
    subprocess.run(plain_argv(alias, q, out, det["gop"]), check=True, cwd=ROOT)
    n = len(packet_sizes(ENC / alias / f"{out}.hevc"))
    log_path(alias, out).write_text(json.dumps(
        {"source_frames": det["source_frames"], "written": {out: n}, "gop": det["gop"],
         "fps": det["fps"], "direct_ffmpeg": True}))


def run_job(alias, job):
    name, outputs, argv = job
    for attempt in range(3):
        if is_done(alias, name, outputs):
            return
        SESSIONS.take(len(outputs))       # one session per encoder of this job
        t0 = time.perf_counter()
        try:
            if argv[0] == "plain":
                run_plain(*argv[1:])
            else:
                subprocess.run(argv, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            note(f"{alias} {name} ok {time.perf_counter() - t0:.0f} s")
        except (subprocess.CalledProcessError, RuntimeError) as e:
            note(f"{alias} {name} FAILED (attempt {attempt + 1}): {e}")
        finally:
            SESSIONS.give(len(outputs))
        time.sleep(0 if is_done(alias, name, outputs) else 30)   # sessions freed first
    if not is_done(alias, name, outputs):
        raise RuntimeError(f"{alias} {name}: not done after 3 attempts")


def video(alias, pool):
    """Det job, then submit the rest of this video's jobs to the shared pool."""
    (ENC / alias).mkdir(parents=True, exist_ok=True)
    det, later = video_jobs(alias)
    run_job(alias, det)
    return [pool.submit(run_job, alias, j) for j in later]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--det-workers", type=int, default=4)
    ap.add_argument("--sessions", type=int, default=9, help="NVENC session budget")
    a = ap.parse_args()
    SESSIONS.free = a.sessions
    with ThreadPoolExecutor(a.workers) as pool, \
            ThreadPoolExecutor(a.det_workers) as dets:
        order = sorted(a.only or ALIASES, key=lambda al: al not in HIK)  # slowest first
        firsts = [dets.submit(video, al, pool) for al in order]
        futures = [f for d in firsts for f in d.result()]
        errors = [f.exception() for f in futures if f.exception()]
    note(f"finished, {len(futures)} later jobs, {len(errors)} failed: {errors}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
