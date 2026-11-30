"""Integrity tag of .icm files: HMAC-SHA256 under a deployment secret.

Why a tag at all: compressai's rANS decoder trusts its input. A forged file with a
valid header and a garbage (or empty) latent string decodes WITHOUT any error, and to
a different image on every call (tests/test_forged_icm.py reproduces it): the decoder
reads memory past the end of the string. Validating header fields cannot catch this,
because the defect is in the payload, and a payload cannot be validated short of
decoding it. So the decoder only ever entropy-decodes bytes that this deployment's
encoder produced: the file carries HMAC-SHA256(key, header + payload), and the tag is
checked first, before any field is trusted and before any entropy decoding.

Why HMAC and not a plain hash: a hash protects against corruption only; anyone can
recompute it for a forged file. The HMAC needs the key, which never leaves the server.

The key comes from $ICM_FILE_KEY (at least MIN_KEY characters). There is no default:
a key shipped in the code would be a key every attacker has. Files are bound to the
key that wrote them; rotating the key makes older files unreadable by design.
"""
import hashlib
import hmac
import os

TAG_SIZE = 32                   # bytes of HMAC-SHA256
MIN_KEY = 16                    # shorter secrets are guessable; refuse them
ENV = "ICM_FILE_KEY"


def key_from_env(required=True):
    """The file key as bytes from $ICM_FILE_KEY; None (or RuntimeError) when unset."""
    raw = os.environ.get(ENV) or ""
    if not raw:
        if required:
            raise RuntimeError(f"set {ENV}: .icm files are signed and checked with it")
        return None
    return checked_key(raw)


def checked_key(key):
    """str/bytes -> bytes, RuntimeError when too short to be a secret."""
    key = key.encode() if isinstance(key, str) else bytes(key)
    if len(key) < MIN_KEY:
        raise RuntimeError(f"{ENV} must be at least {MIN_KEY} characters")
    return key


def sign(key: bytes, body: bytes) -> bytes:
    """32-byte tag of the header + payload."""
    return hmac.new(key, body, hashlib.sha256).digest()


def verify(key: bytes, body: bytes, tag: bytes):
    """ValueError unless `tag` is this key's tag of `body` (constant-time compare)."""
    if not hmac.compare_digest(sign(key, body), tag):
        raise ValueError("integrity tag does not match: file forged, corrupted, "
                         "or written under another key")
