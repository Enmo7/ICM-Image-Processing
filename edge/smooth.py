"""Codec-agnostic ROI: smooth the background on the GPU so any encoder spends less there.

Why this exists: hevc_nvenc ignores ffmpeg's addroi side data. edge/roi_probe.py
measured identical bytes with and without a whole-frame addroi of +-0.5 in vbr, vbr +
spatial AQ and constqp modes, while libx265 moved -82 % / +2195 % (data/camera/out/
roi_probe.json). So the encoder cannot be told where to spend bits; instead the
picture is changed so the background has little left to code.

How: background = the frame shrunk by `down` (area average) and stretched back
(bilinear). That removes fine texture and sensor noise, which are what cost bits in
both the intra frame and the predicted frames, while keeping the scene readable. The
keep map from boxes.py (coarse grid) is upsampled bilinearly, giving soft edges, and
out = keep * frame + (1 - keep) * background.

Everything stays on the GPU in fp16 per frame: one upload (uint8), one download (uint8).
VRAM is capped (set_per_process_memory_fraction) because the card is shared.
"""
import contextlib
import warnings

import numpy as np
import torch
import torch.nn.functional as F

# Frames come from np.frombuffer over the pipe bytes, so they are read-only; torch warns
# that writing to such a tensor is undefined. We only ever READ it (copied to the GPU
# at once), so the warning is noise, and a 1.7 MB copy per frame would be waste.
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


def limit_vram(gib=1.5, device=0):
    """Cap this process's torch allocations at about `gib` GiB of the card."""
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, gib * 2 ** 30 / total), device)


class Smoother:
    def __init__(self, width, height, down=8, device="cuda"):
        self.w, self.h, self.down, self.dev = width, height, down, device
        # own CUDA stream: on the default stream the final .cpu() would also wait for
        # whatever YOLO kernels the detector thread queued there
        self.stream = torch.cuda.Stream() if str(device).startswith("cuda") else None

    @torch.inference_mode()
    def __call__(self, frame, keep):
        """frame: HxWx3 uint8 (numpy); keep: coarse float map, or None = keep all.

        Returns HxWx3 uint8 numpy. If keep is all ones the frame is returned unchanged
        (no GPU round trip): nothing to smooth."""
        if keep is not None and keep.min() >= 1.0:
            return frame
        with torch.cuda.stream(self.stream) if self.stream else contextlib.nullcontext():
            return self._blend(frame, keep)

    def _blend(self, frame, keep):
        x = torch.from_numpy(frame).to(self.dev, non_blocking=True)
        x = x.permute(2, 0, 1)[None].half()                     # 1x3xHxW
        small = F.avg_pool2d(x, self.down, ceil_mode=True)
        bg = F.interpolate(small, size=(self.h, self.w), mode="bilinear",
                           align_corners=False)
        if keep is None:                                        # whole frame smoothed
            out = bg
        else:
            k = torch.from_numpy(np.ascontiguousarray(keep)).to(self.dev)[None, None]
            k = F.interpolate(k.half(), size=(self.h, self.w), mode="bilinear",
                              align_corners=False).clamp_(0, 1)
            out = bg + k * (x - bg)
        out = out.round_().clamp_(0, 255).to(torch.uint8)[0].permute(1, 2, 0)
        return out.contiguous().cpu().numpy()
