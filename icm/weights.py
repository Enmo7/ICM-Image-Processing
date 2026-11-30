"""Codec weights: checked against SHA256SUMS before loading, identified by a digest.

Two separate guarantees:
- integrity at load: every fine-tuned checkpoint is hashed and compared with the line
  for it in <dir>/SHA256SUMS (written by scripts/demo/export_weights.py next to the
  measured weights). A missing manifest, a missing line or a different hash refuses to
  load: a swapped or truncated .pth would otherwise serve a codec nobody measured, and
  torch.load of an unexpected file is the riskiest call in the service.
  The file is read ONCE, hashed and loaded from those same bytes (review fix): hashing
  the file and then torch.load-ing it again left a window to swap it in between.
  Limit: SHA256SUMS sits in the same untracked folder, so this catches accidents
  (wrong/partial copy), not someone who can write that folder (who can edit both).
  The MSE model is CompressAI's pretrained one; CompressAI's download already checks
  the hash prefix in its file name, so it has no line here.
- identity in files: digest() is the first 8 bytes of a SHA-256 over the parameters,
  stored in each .icm (icm/bitstream.py), so a file is never decoded by other weights.
  Parameters, not the file, so the same weights re-saved still decode their files.
torch/compressai are imported inside load() so the manifest logic is testable alone.
"""
import hashlib
import io
from pathlib import Path

MANIFEST = "SHA256SUMS"


class WeightsError(RuntimeError):
    """The server's own weights are wrong: a deployment fault, never a client error."""


def read_manifest(folder) -> dict:
    """{file name: hex sha256} from `sha256sum` style lines ("<hex>  <name>")."""
    path = Path(folder) / MANIFEST
    if not path.is_file():
        raise WeightsError(f"{path} missing: run scripts/demo/export_weights.py")
    sums = {}
    for line in path.read_text().splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:                     # blank or malformed lines name nothing
            sums[parts[1].lstrip("*").strip()] = parts[0].lower()
    return sums


def verified_bytes(path) -> bytes:
    """The file's bytes if their SHA-256 matches its manifest line, else WeightsError."""
    path = Path(path)
    expected = read_manifest(path.parent).get(path.name)
    if expected is None:
        raise WeightsError(f"{path.name} not listed in {MANIFEST}")
    data = path.read_bytes() if path.is_file() else b""
    if hashlib.sha256(data).hexdigest() != expected:
        raise WeightsError(f"{path.name} does not match its {MANIFEST} hash")
    return data


def verified(path) -> Path:
    """`path` if it passes verified_bytes() (a check only; load() keeps the bytes)."""
    verified_bytes(path)
    return Path(path)


def digest(model) -> bytes:
    """8-byte identity of a model's parameters (name, shape and values of each)."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        t = p.detach().cpu().contiguous()
        h.update(f"{name}{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes())
    return h.digest()[:8]


def load(name, quality, folder):
    """(cheng2020-attn model ready to code, its digest); checkpoint verified first."""
    import torch
    from compressai.zoo import cheng2020_attn
    pretrained = name == "cheng2020_mse"
    m = cheng2020_attn(quality=quality, metric="mse", pretrained=pretrained)
    if not pretrained:
        data = verified_bytes(Path(folder) / f"{name}_q{quality}.pth")
        m.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu",
                                     weights_only=True))
    d = digest(m)                   # before update(): parameters exactly as loaded
    m.eval().update(force=True)
    return m, d
