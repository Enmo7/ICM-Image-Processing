"""Production encoder/decoder: signed .icm files, fixed level or detector-checked level.

    codec = MachineCodec("weights/codec", detector="F:/.../yolo11m.pt")   # $ICM_FILE_KEY
    data, info = codec.encode_adaptive(bgr, tau=0.9)     # the detector picks the level
    bgr2 = codec.decode(data)

Checkpoints: <dir>/<model>_q<k>.pth (state dicts of cheng2020-attn), each checked
against <dir>/SHA256SUMS before torch.load (icm/weights.py); the MSE model needs none
(CompressAI's pretrained weights). Models load on first use and stay cached.
CPU only, like the measured codec (cheng_model.py): the autoregressive entropy coder
gains nothing from a GPU and CompressAI warns against coding across devices.

Safety order in decode(): tag and fields (bitstream.unpack), then the weights digest,
and only then the entropy decoder, which cannot tell a forged string from a real one.
encode() checks the pixel budget before compressing, not after.

encode_adaptive() is exactly the rule scored in scripts/adaptive/: levels from 1 up,
first one whose decoded image the detector sees like the original (agreement >= tau
under the criterion), else level 6. It FAILED its validation rule on COCO val
(RESULTS.md), so the service keeps it off unless ICM_ENABLE_ADAPTIVE=1.
"""
from pathlib import Path

import torch

from . import weights
from .agreement import score
from .bitstream import Coded, check, pack, unpack
from .integrity import checked_key, key_from_env
from .tensors import pad, to_image, to_tensor


class MachineCodec:
    def __init__(self, checkpoint_dir="weights/codec", model="cheng2020_task_g00",
                 detector=None, imgsz=640, conf=0.05, file_key=None, allow_legacy=False):
        self.dir, self.model_name = Path(checkpoint_dir), model
        self.detector_path, self.imgsz, self.conf = detector, imgsz, conf
        # Key from the argument, else $ICM_FILE_KEY; missing only fails when coding,
        # so tools that never code (e.g. listing levels) still construct a codec.
        self.key = checked_key(file_key) if file_key else key_from_env(required=False)
        self.allow_legacy = allow_legacy            # v1 files: own trusted files only
        self._models, self._detector = {}, None

    def _key(self):
        if self.key is None:
            raise RuntimeError("no file key: set ICM_FILE_KEY or pass file_key=")
        return self.key

    def _model(self, name, q):
        """(model, weights digest), loaded once; WeightsError if a checkpoint is wrong."""
        if (name, q) not in self._models:
            self._models[(name, q)] = weights.load(name, q, self.dir)
        return self._models[(name, q)]

    def encode(self, bgr, quality):
        """BGR uint8 image -> signed .icm bytes at a fixed level."""
        h, w = bgr.shape[:2]
        check(self.model_name, quality, h, w)       # budget BEFORE the costly part
        key = self._key()
        m, digest = self._model(self.model_name, quality)
        with torch.no_grad():
            out = m.compress(pad(to_tensor(bgr)))
        (y,), (z,) = out["strings"]
        return pack(Coded(self.model_name, quality, h, w, y, z, digest), key)

    def decode(self, data):
        """.icm bytes -> BGR uint8 image at the original size (ValueError if refused)."""
        c = unpack(data, self._key(), self.allow_legacy)
        m, digest = self._model(c.model, c.quality)
        if c.weights is not None and c.weights != digest:
            raise ValueError("file was encoded by other weights than this server's")
        with torch.no_grad():
            out = m.decompress([[c.y], [c.z]], c.z_shape())
        return to_image(out["x_hat"][:, :, :c.height, :c.width])

    def detect(self, bgr):
        """Detector output as COCO-style dicts (class index as category, same on both sides)."""
        if self._detector is None:
            if self.detector_path is None:
                raise RuntimeError("encode_adaptive needs a detector")
            from ultralytics import YOLO
            self._detector = YOLO(self.detector_path)
        r = self._detector.predict(bgr, imgsz=self.imgsz, conf=self.conf, iou=0.7,
                                   max_det=500, verbose=False, device="cpu")[0].boxes
        return [{"category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)}
                for (x1, y1, x2, y2), s, c in zip(r.xyxy.tolist(), r.conf.tolist(),
                                                  r.cls.tolist())]

    def encode_adaptive(self, bgr, tau=0.9, criterion="small", levels=range(1, 7)):
        """(.icm bytes, {level, agreement per tried level}) under the detector-checked rule."""
        ref = self.detect(bgr)
        tried = {}
        for q in levels:
            data = self.encode(bgr, q)
            tried[q] = score(ref, self.detect(self.decode(data)), criterion)
            if tried[q] >= tau:
                break
        return data, {"level": q, "agreement": tried, "bytes": len(data)}
