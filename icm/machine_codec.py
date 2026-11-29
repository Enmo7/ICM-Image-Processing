"""Production encoder/decoder: .icm files, fixed level or detector-checked level.

    codec = MachineCodec("weights/codec", detector="F:/.../yolo11m.pt")
    data, info = codec.encode_adaptive(bgr, tau=0.9)     # the detector picks the level
    bgr2 = codec.decode(data)

Checkpoints: <dir>/<model>_q<k>.pth (state dicts of cheng2020-attn); the MSE model
needs none (CompressAI's pretrained weights). Models load on first use and stay cached.
CPU only, like the measured codec (cheng_model.py): the autoregressive entropy coder
gains nothing from a GPU and CompressAI warns against coding across devices.

encode_adaptive() is exactly the rule scored in scripts/adaptive/: levels from 1 up,
first one whose decoded image the detector sees like the original (agreement >= tau
under the criterion), else level 6. The detector runs with the evaluation settings
(imgsz 640, conf 0.05), so the deployed choice is the measured one.
"""
from pathlib import Path

import torch
from compressai.zoo import cheng2020_attn

from .agreement import score
from .bitstream import Coded, pack, unpack
from .tensors import pad, to_image, to_tensor


class MachineCodec:
    def __init__(self, checkpoint_dir="weights/codec", model="cheng2020_task_g00",
                 detector=None, imgsz=640, conf=0.05):
        self.dir, self.model_name = Path(checkpoint_dir), model
        self.detector_path, self.imgsz, self.conf = detector, imgsz, conf
        self._models, self._detector = {}, None

    def _model(self, name, q):
        if (name, q) not in self._models:
            pretrained = name == "cheng2020_mse"
            m = cheng2020_attn(quality=q, metric="mse", pretrained=pretrained)
            if not pretrained:
                path = self.dir / f"{name}_q{q}.pth"
                m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            m.eval().update(force=True)
            self._models[(name, q)] = m
        return self._models[(name, q)]

    def encode(self, bgr, quality):
        """BGR uint8 image -> .icm bytes at a fixed level."""
        h, w = bgr.shape[:2]
        with torch.no_grad():
            out = self._model(self.model_name, quality).compress(pad(to_tensor(bgr)))
        (y,), (z,) = out["strings"]
        return pack(Coded(self.model_name, quality, h, w, y, z))

    def decode(self, data):
        """.icm bytes -> BGR uint8 image at the original size (ValueError if malformed)."""
        c = unpack(data)
        with torch.no_grad():
            out = self._model(c.model, c.quality).decompress([[c.y], [c.z]], c.z_shape())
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
