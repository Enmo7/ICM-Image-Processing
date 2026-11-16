"""The auxiliary branch of Iino et al. (ICIP 2024): a small detector on the codec's latent.

L = R + lambda_d * D + lambda_t * (task + alpha * aux),   alpha = 0.5 as in the paper.

The branch reads y_hat, the input of the decoder ("aux-enc", the position the paper found
best), so its loss reaches the encoder without passing through the decoder or the deep
detector. It is used in training only; the coded file and the decoder never see it.

Architecture, after the paper's Table 1 (auxiliary branch of the detection task):
  conv1  RB 128 up2, RB 128, RB 128 up2   latent stride 16 -> 4 (CompressAI residual blocks)
  conv2  ResNeXt block 128 (32 groups)    stride 4
  conv3  ResNeXt block 256, down 2        stride 8   -> P3
  conv4  ResNeXt block 256, down 2        stride 16  -> P4
  conv5  ResNeXt block 512, down 2        stride 32  -> P5
Deviations, because our detector is YOLO11m and not Faster R-CNN: the head is a YOLO
Detect head on P3-P5 (no FPN), scored with the same YOLO loss as the main term; and
GroupNorm replaces BatchNorm, since batches hold two crops.
"""
from types import SimpleNamespace

import torch
from compressai.layers import ResidualBlock, ResidualBlockUpsample
from torch import nn
from ultralytics.nn.modules.head import Detect

GAINS = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)      # as frozen_detector.py
STRIDES = (8.0, 16.0, 32.0)


def norm(c):
    return nn.GroupNorm(32, c)


class ResNeXtBlock(nn.Module):
    """1x1, grouped 3x3 (32 groups), 1x1 with a shortcut; width c, no expansion."""

    def __init__(self, cin, c, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, c, 1, bias=False), norm(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, stride, 1, groups=32, bias=False), norm(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1, bias=False), norm(c))
        self.skip = (nn.Identity() if stride == 1 and cin == c else
                     nn.Sequential(nn.Conv2d(cin, c, 1, stride, bias=False), norm(c)))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class AuxBranch(nn.Module):
    """Latent (N channels, stride 16) -> YOLO raw predictions. `model[-1]` is the head,
    and `args` holds the loss gains, which is what Ultralytics' loss reads."""

    def __init__(self, n_latent, nc=80):
        super().__init__()
        self.stem = nn.Sequential(ResidualBlockUpsample(n_latent, 128, 2),
                                  ResidualBlock(128, 128), ResidualBlockUpsample(128, 128, 2),
                                  ResNeXtBlock(128, 128))
        self.c3, self.c4, self.c5 = (ResNeXtBlock(128, 256, 2), ResNeXtBlock(256, 256, 2),
                                     ResNeXtBlock(256, 512, 2))
        head = Detect(nc=nc, ch=(256, 256, 512))
        head.stride = torch.tensor(STRIDES)
        head.bias_init()
        self.model = nn.ModuleList([head])
        self.args = GAINS

    def forward(self, y_hat):
        p3 = self.c3(self.stem(y_hat))
        p4 = self.c4(p3)
        return self.model[-1]([p3, p4, self.c5(p4)])
