"""q3 step 1: encode the three 1280-px ROI arms on the 10 videos (resumable).

    .venv/Scripts/python scripts/w2/q3_encode.py [--only hik_exit ...] [--arms w2_q3A]
        [--workers 2] [--vram-limit-mib 7000]

One job = one (video, arm): edge.offline with the arm's detector, all 5 CQs from one
decode (q3_arms.encode_argv). Hikvision first (the slowest). Two limits:
- NVENC sessions: 5 per job from a shared budget of 10 (budget.py; the card refused
  an 11th session).
- VRAM: the card is shared with the user's running program; a job starts only while
  nvidia-smi reports less than `--vram-limit-mib - --job-mib` in use, and the next start
  waits 60 s so the previous job's memory has shown up first.
A failed job is retried twice. Log: data/w2/q3_encode_log.txt.
"""
import argparse
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from budget import Budget
from q3_arms import Q3, encode_argv, is_done
from sources import ALIASES, DATA, HIK, ROOT

LOCK, START = threading.Lock(), threading.Lock()
SESSIONS = Budget(10)


def note(text):
    with LOCK, open(DATA / "q3_encode_log.txt", "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + text + "\n")
    print(text, flush=True)


def vram_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,"
                          "nounits"], capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def start(argv, limit, need):
    """Serialized starts: wait until the card has room, start, let the job ramp up
    (60 s, detector and encoders loaded) before anyone else measures the card."""
    with START:
        while vram_used_mib() > limit - need:
            time.sleep(15)
        p = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.DEVNULL)
        time.sleep(60)
        return p


def run(alias, codec, a):
    for attempt in range(3):
        if is_done(alias, codec):
            return
        SESSIONS.take(5)
        try:
            t0 = time.perf_counter()
            p = start(encode_argv(alias, codec), a.vram_limit_mib, a.job_mib)
            if p.wait() != 0:
                raise RuntimeError(f"exit {p.returncode}")
            note(f"{alias} {codec} ok {time.perf_counter() - t0:.0f} s")
        except RuntimeError as e:
            note(f"{alias} {codec} FAILED (attempt {attempt + 1}): {e}")
        finally:
            SESSIONS.give(5)
    if not is_done(alias, codec):
        raise RuntimeError(f"{alias} {codec}: not done after 3 attempts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=list(Q3))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--vram-limit-mib", type=int, default=7000)
    ap.add_argument("--job-mib", type=int, default=1500)
    a = ap.parse_args()
    order = sorted(a.only or ALIASES, key=lambda al: al not in HIK)
    jobs = [(al, c) for al in order for c in a.arms]
    with ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(run, al, c, a) for al, c in jobs]
        errors = [f.exception() for f in futures if f.exception()]
    note(f"finished {len(jobs)} jobs, {len(errors)} failed: {errors}")


if __name__ == "__main__":
    main()
