"""What produced a result: code version, environment, inputs. Written next to every run.

A number without its provenance cannot be reproduced or defended in a review. Every
script that writes results calls write_provenance() with the settings it used; the
record also carries the git commit (and whether the tree was dirty), the versions of
the packages that influence numbers, and a SHA-256 of any file passed in `hashes`
(detector weights, ground truth), so two runs can be compared field by field.
"""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ("numpy", "scipy", "opencv-python", "pycocotools", "torch", "torchvision",
            "ultralytics", "compressai")


def sha256(path, chunk=1 << 20):
    """Hex SHA-256 of a file (streamed, so GB-sized weights are fine)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_state():
    """{"commit": ..., "dirty": bool}; both None outside a git checkout."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(       # code only: results/ changes on every run
            ["git", "status", "--porcelain", "--", "icm", "scripts", "tests"], text=True)
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def package_versions():
    """Installed versions of the packages that can change a number."""
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def provenance(settings=None, hashes=None):
    """The full record as a dict. `hashes` maps a label to a file path to fingerprint."""
    return {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "command": sys.argv, "python": platform.python_version(),
            "platform": platform.platform(), "git": git_state(),
            "packages": package_versions(), "settings": settings or {},
            "hashes": {k: sha256(v) for k, v in (hashes or {}).items()}}


def write_provenance(path, settings=None, hashes=None):
    """Write provenance(...) as JSON to `path` and return the dict."""
    record = provenance(settings, hashes)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(record, indent=1))
    return record
