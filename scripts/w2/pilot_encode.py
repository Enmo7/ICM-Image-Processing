"""Pilot (rules/pilot_v1.yaml), step 1: the plain hevc_nvenc CQ grid of the recorded
NVR main streams, one 10-min recording segment ("video") at a time.

    W2_SET=pilot PILOT_SPLIT=dev .venv/Scripts/python scripts/w2/pilot_encode.py
    W2_SET=pilot PILOT_SPLIT=test PILOT_CQS=38,40,42 .venv/Scripts/python scripts/w2/pilot_encode.py
    ... pilot_encode.py --aliases cam101_00 cam201_00     (only these, e.g. while recording)
    W2_SET=pilot PILOT_SPLIT=v2 PILOT_CQS=38,40,42 ... pilot_encode.py   (pilot v2: data/camera/pilot2/)

Input: data/camera/pilot/main<ch>_<seg>.mkv, written by stream copy (-f segment, 600 s)
from the NVR main streams: the camera's exact bytes. A segment is used only once it is
final: the next segment exists, or (the last one) its size has not changed for 30 s.
Encoder: edge.offline, the week-2 plain arm exactly (NVDEC -> BGR pipe -> hevc_nvenc,
edge/offline_cli.codec_args: p5, hq, VBR, constant quality CQ, no B-frames, no
scene-cut keyframes, 10-s GOP), all CQs of a video from one decode (--multi: one
ffmpeg split to one NVENC per CQ, md5-identical to one encoder per CQ, offline_multi.py).
No box cache: edge.offline runs its yolo26s every N frames anyway, but the plain arm
never reads boxes, so they change no byte.
Output (private): data/pilot/<split>/enc/<alias>/plain_cq<Q>.hevc and the job log
job_plain_<CQs>.json (frames.py, judge.py and q3_merge.py read them); the alias -> file map
data/pilot/<split>/sources.local.json that sources.py reads.
"""
import argparse
import json
import subprocess
import sys
import time

from jobs import done_outputs
from sources import ALIASES, ARMS, DATA, ENC, MAP_FILE, PILOT, PILOT_REC, ROOT

REC = PILOT_REC                           # data/camera/pilot or pilot2 (v2)


def recording(alias):
    """cam101_04 -> data/camera/pilot/main101_04.mkv"""
    cam, seg = alias.split("_")
    return REC / f"main{cam[3:]}_{seg}.mkv"


def is_final(path, wait_s=30):
    """The recorder has moved on (next segment exists) or stopped (size steady)."""
    seg = int(path.stem.split("_")[1])
    if path.with_name(path.name.replace(f"_{seg:02d}", f"_{seg + 1:02d}")).is_file():
        return True
    before = path.stat().st_size
    time.sleep(wait_s)
    return path.stat().st_size == before


def sessions():
    """NVENC sessions open on the card now (anyone's; the card refused an 11th)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=encoder.stats.sessionCount",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout
    return int(out.split()[0])


def main():
    if not PILOT:
        raise SystemExit("run with W2_SET=pilot PILOT_SPLIT=dev|test")
    ap = argparse.ArgumentParser()
    ap.add_argument("--aliases", nargs="+", default=ALIASES)
    a = ap.parse_args()
    cqs = ARMS["w2_plain"][1]
    names = json.loads(MAP_FILE.read_text()) if MAP_FILE.is_file() else {}
    for alias in a.aliases:
        assert alias in ALIASES, f"{alias} is not in this split ({ALIASES})"
        src = recording(alias)
        while not (src.is_file() and is_final(src)):
            print(alias, "waiting for the recorder", flush=True)
            time.sleep(60)
        names[alias] = src.relative_to(ROOT / "data").as_posix()
        DATA.mkdir(parents=True, exist_ok=True)
        MAP_FILE.write_text(json.dumps(names, indent=1))
        if {f"plain_cq{q}" for q in cqs} <= done_outputs(alias):
            continue
        todo = [q for q in cqs if f"plain_cq{q}" not in done_outputs(alias)]
        argv = [sys.executable, "-m", "edge.offline", "--file", str(src),
                "--out", str(ENC / alias), "--arm", "plain:" + ",".join(f"cq{q}" for q in todo),
                "--log", f"job_plain_{'_'.join(map(str, todo))}.json",
                *(["--multi"] if len(todo) > 1 else [])]
        while sessions() + len(todo) > 10:
            time.sleep(15)
        t0 = time.perf_counter()
        subprocess.run(argv, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        print(alias, "plain", todo, f"ok {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
