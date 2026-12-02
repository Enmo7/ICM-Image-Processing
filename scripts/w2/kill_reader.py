"""Live reconnect test: kill OUR OWN ffmpeg reader of one NVR channel during a run.

    .venv/Scripts/python scripts/w2/kill_reader.py --run live_k3 --channel 402

Why this way: the task allows breaking the stream only from our side ("stop our own
reader process"); the NVR and its settings are never touched. The process is found as
a child of the edge.multi_cli process whose --name is RUN, with "/Channels/<ch>" in its
command line; the command line holds the camera password, so it is matched in memory
and never printed or stored. Prints the kill time (unix s) and the killed pid only.
"""
import argparse
import json
import time

import psutil


def find(run, channel):
    """Our ffmpeg child reading /Channels/<channel>, under the multi_cli run named RUN."""
    for p in psutil.process_iter(["cmdline", "name"]):
        cmd = p.info["cmdline"] or []
        if "edge.multi_cli" in cmd and run in cmd:
            for c in p.children(recursive=True):
                try:
                    line = " ".join(c.cmdline())
                except psutil.Error:
                    continue
                # plain profile: this one process reads AND encodes (plainproc.py)
                if "ffmpeg" in c.name().lower() and f"/Channels/{channel}" in line:
                    return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--channel", required=True)
    a = ap.parse_args()
    p = find(a.run, a.channel)
    if p is None:
        raise SystemExit("no reader process found for that run/channel")
    t = round(time.time(), 3)
    p.kill()
    print(json.dumps({"killed_pid": p.pid, "channel": a.channel, "unix_s": t}))


if __name__ == "__main__":
    main()
