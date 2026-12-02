"""Real reconnect test: a K=1 multi-stream run whose input is killed mid-run and returns.

    .venv/Scripts/python -m edge.killtest --mode server --alias pub_bkk11 --name kt_server

Modes (all measured, nothing faked; output under data/camera/out/<name>/):
  server   the 'camera': a local ffmpeg serves the clip as LIVE MPEG-TS over TCP (listen),
           our decoder is a live client (tcp://127.0.0.1:port), the same live code path
           as RTSP (no -re, reconnect forever). A supervisor restarts the server when it
           exits; at --kill-at s it is killed and kept down --down-s s (a camera reboot).
  decoder  file source with --reconnect-files; our decoder child is killed (a crash): it
           must come back where it stopped (input -ss).
  stall    our decoder child is suspended for --down-s (a frozen session that never
           closes); with --stall-s shorter, the watchdog must kill and restart it.
--kill-at counts from the first decoder start. Exit code 1 if no reconnect happened.
"""
import argparse
import json
import threading
import time
from pathlib import Path

from edge.breakers import Server, act
from edge.multi import run
from edge.multi_cli import parse as multi_parse, sources


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["server", "decoder", "stall"], required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--kill-at", type=float, default=20)
    ap.add_argument("--down-s", type=float, default=8)
    ap.add_argument("--stall-s", type=float, default=30)
    ap.add_argument("--port", type=int, default=18554)
    a = ap.parse_args()
    clip, server, log = sources(multi_parse(["--alias", a.alias]))[0][1], None, []
    margs = ["--seconds", str(a.seconds), "--name", a.name, "--stall-s", str(a.stall_s)]
    if a.mode == "server":
        (server := Server(clip, a.port)).start()
        time.sleep(1.5)                        # listening before the probe connects
        margs += ["--urls", f"tcp://127.0.0.1:{a.port}"]
    else:
        margs += ["--alias", a.alias, "--reconnect-files"]
    m = multi_parse(margs)
    threading.Thread(target=act, args=(a, server, log), daemon=True).start()
    agg = run(m, sources(m))
    server and (server.halt.set() or server.join(5))
    out = Path(m.out) / a.name
    marked = {f.parent.name + "/" + f.stem: g for f in sorted(out.glob("*/seg_*.json"))
              if (g := json.loads(f.read_text()).get("gaps"))}   # sidecars marking a gap
    res = {"mode": a.mode, "actions": log, "server_starts": server and server.starts,
           "reconnects": agg["reconnects"], "ended": agg["ended"], "sidecar_gaps": marked}
    (out / "killtest.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    raise SystemExit(0 if sum(agg["reconnects"].values()) else 1)


if __name__ == "__main__":
    main()
