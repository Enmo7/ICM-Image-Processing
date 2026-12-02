"""Sources of a multi-stream run (multi_cli.py): aliases, files, URLs, the site camera
and NVR channels, each with a short id that is the only name ever printed or stored.

Why ids: the Hikvision exports' file names identify the site and the camera URLs carry a
password, while run.json, sidecars and printed lines get copied around. So an alias
(data/w2_sources.local.json, git-ignored) or a channel id ("cam102") names the stream;
streamio.redact / camera.mask clean any text that still holds the source.
"""
import json
from pathlib import Path

from edge.camera import camera_url, channel_url

ALIASES = Path(__file__).resolve().parents[1] / "data" / "w2_sources.local.json"


def sources(a, alias_file=ALIASES):
    """[(sid, source)] in the order given; unknown aliases are an error (no guessing).
    a.cams: NVR channels such as 102 202 402 (sub-streams), URL built by channel_url."""
    out = [(f"s{i}", f) for i, f in enumerate(a.files or [])]
    if a.alias:
        table = json.loads(Path(alias_file).read_text(encoding="utf-8"))
        missing = [x for x in a.alias if x not in table or x.startswith("_")]
        if missing:
            raise SystemExit(f"unknown alias {missing}; see {Path(alias_file).name}")
        out += [(x, str(Path(alias_file).parent / table[x])) for x in a.alias]
    out += [(f"url{i}", u) for i, u in enumerate(a.urls or [])]
    out += [("cam", camera_url())] if a.camera else []
    out += [(f"cam{c}", channel_url(c)) for c in (getattr(a, "cams", None) or [])]
    if not out:
        raise SystemExit("no source: give --alias, --files, --urls, --camera or --cams")
    return unique(out)


def unique(pairs):
    """Repeated ids get _2, _3, ... (K copies of one clip need K output folders)."""
    seen, out = {}, []
    for sid, src in pairs:
        seen[sid] = seen.get(sid, 0) + 1
        out.append((sid if seen[sid] == 1 else f"{sid}_{seen[sid]}", src))
    return out
