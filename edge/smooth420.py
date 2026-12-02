"""smooth.py's background smoothing on yuv420p (I420) frames, for the multi-stream path.

Why: a 2592x1520 BGR frame is 11.8 MB; one Python thread pulled only 33 fps of them
through a Windows pipe (16.7 fps with the default pipe and read(), 2026-11-30, scratch
test), and the encoder pipe carries the same bytes again. I420 is half the bytes
(57.6 fps in the same test) and is what NVENC encodes anyway, so the encoder's own
BGR -> YUV conversion disappears too.

Same result as smoothing in BGR: area averaging, bilinear stretching and the keep-map
blend are all linear, and so is the BGR <-> YUV transform, so they commute (up to
rounding). Chroma planes are half size, so they are shrunk by down/2 (the same
footprint in picture pixels) and use the keep map stretched to their size.

Frame layout: numpy uint8 of shape (H * 3 / 2, W) = Y (H x W), then U, then V
(H/2 x W/2 each), as ffmpeg's rawvideo yuv420p and OpenCV's I420. H and W must be even.
"""
import contextlib

import numpy as np
import torch
import torch.nn.functional as F


class Smoother420:
    def __init__(self, width, height, down=8, device="cuda"):
        if width % 2 or height % 2:
            raise ValueError("yuv420p needs even width and height")
        self.w, self.h, self.down, self.dev = width, height, down, device
        self.stream = torch.cuda.Stream() if str(device).startswith("cuda") else None

    @torch.inference_mode()
    def __call__(self, frame, keep):
        """frame: (H*3/2) x W uint8 I420; keep: coarse map or None (= smooth all)."""
        if keep is not None and keep.min() >= 1.0:
            return frame                         # nothing to smooth: no GPU round trip
        with torch.cuda.stream(self.stream) if self.stream else contextlib.nullcontext():
            return self._blend(frame, keep)

    def _blend(self, frame, keep):
        h, w = self.h, self.w
        x = torch.from_numpy(frame).to(self.dev, non_blocking=True).reshape(-1)
        planes = [(x[:h * w].view(1, 1, h, w), self.down),            # Y
                  (x[h * w:].view(2, 1, h // 2, w // 2), max(1, self.down // 2))]  # U, V
        k = None if keep is None else \
            torch.from_numpy(np.ascontiguousarray(keep)).to(self.dev)[None, None].half()
        out = []
        for p, d in planes:
            p = p.half()
            bg = F.interpolate(F.avg_pool2d(p, d, ceil_mode=True), size=p.shape[-2:],
                               mode="bilinear", align_corners=False)
            if k is not None:
                kp = F.interpolate(k, size=p.shape[-2:], mode="bilinear",
                                   align_corners=False).clamp_(0, 1)
                bg = bg + kp * (p - bg)
            out.append(bg.round_().clamp_(0, 255).to(torch.uint8).reshape(-1))
        return torch.cat(out).view(h * 3 // 2, w).cpu().numpy()


def to_bgr(frame):
    """I420 -> BGR for the detector (2 frames per second per stream, not every frame)."""
    import cv2                                   # only the multi path needs OpenCV
    return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)
