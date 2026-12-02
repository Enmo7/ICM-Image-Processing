"""Where the stream comes from, and how its address is kept out of every log.

The camera URL carries a user name and password (rtsp://user:pass@host/...). It lives
only in config/camera.local.env (git-ignored, see .gitignore "config/*.local.*") and is
read here; nothing else in edge/ ever sees the raw file. Every string that might hold
the URL (our own prints, ffmpeg's stderr) goes through mask() before it is shown,
because ffmpeg likes to echo its input address in error messages.
"""
import re
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / "config" / "camera.local.env"
KEY = "ICM_CAMERA_URL"

# scheme://userinfo@  -> userinfo is everything up to the LAST '@' before the host,
# because a password may itself contain '@' or ':'.
_USERINFO = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)(?P<info>[^/\s]*)@")


def mask(text):
    """The same text with every URL's 'user:password@' replaced by '***@'."""
    return _USERINFO.sub(lambda m: m.group("scheme") + "***@", str(text))


def read_env(path=ENV_FILE):
    """{KEY: value} from a KEY=VALUE file; '#' comments and blank lines are skipped.

    No shell expansion and no quotes magic beyond stripping one pair, so a password with
    '$' or '#' inside the value stays intact."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k.strip()] = v
    return out


def camera_url(path=ENV_FILE):
    """The live camera URL. Raises with a MASKED message if it is missing."""
    url = read_env(path).get(KEY)
    if not url:
        raise KeyError(f"{KEY} not set in {path}")
    return url


def is_live(source):
    """True for network streams (no -re pacing, low-delay flags); False for files."""
    return bool(re.match(r"^(rtsp|rtsps|rtmp|udp|tcp|srt|http|https)://", str(source)))


def channel_url(channel, path=ENV_FILE):
    """URL of another NVR channel (e.g. '102' = camera 1 sub-stream), built in code from
    ICM_CAMERA_URL by swapping the trailing /Channels/<n>, so no extra secret is stored
    and none is printed. Raises (masked) if the URL has no such tail."""
    url = camera_url(path)
    if not re.search(r"/Channels/\d+$", url):
        raise ValueError(f"no /Channels/<n> at the end of {mask(url)}")
    return re.sub(r"/Channels/\d+$", f"/Channels/{int(channel)}", url)
