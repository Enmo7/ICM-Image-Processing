"""Crops of a COCO split with their boxes, at the original pixel scale.

Why crops without resizing: training runs a codec and a detector on one small GPU, so
full images do not fit, and COCO images (about 640 wide) are already near the detector's
640 input. At scale 1 an object has the same size as at evaluation, and the size
weights read true areas.

Half of the crops are centred near a tiny or small object: at random most crops would
hold none, and the size-weighted term would rarely have anything to weight.
A box keeps its crop only if at least 30% of it stays inside.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from icm.categories import class_index, scheme_of
from icm.sizes import size_label

MIN_VISIBLE = 0.3


class Crops(Dataset):
    def __init__(self, gt_file, data_dir, split, size=384, focus=0.5, fixed=False, repeat=1):
        gt = json.loads(Path(gt_file).read_text())
        self.images = [im for im in gt["images"] if im["split"] == split]
        keep = {im["id"] for im in self.images}
        self.boxes = {i: [] for i in keep}
        for a in gt["annotations"]:
            if a["image_id"] in keep and not a.get("iscrowd", 0):
                self.boxes[a["image_id"]].append(
                    (class_index(a["category_id"], scheme_of(gt)), *a["bbox"], a["area"]))
        self.data_dir, self.size, self.focus, self.fixed = Path(data_dir), size, focus, fixed
        self.repeat = repeat        # crops per image: the detection loss is noisy on few

    def __len__(self):
        return len(self.images) * self.repeat

    def _corner(self, rng, boxes, w, h):
        """Top-left of the crop: near a small object, or anywhere."""
        small = [b for b in boxes if size_label(b[5]) in ("tiny", "small")]
        if small and rng.random() < self.focus:
            _, x, y, bw, bh, _ = rng.choice(small)
            cx = x + bw / 2 + rng.uniform(-0.3, 0.3) * self.size
            cy = y + bh / 2 + rng.uniform(-0.3, 0.3) * self.size
        else:
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        return (int(np.clip(cx - self.size / 2, 0, max(0, w - self.size))),
                int(np.clip(cy - self.size / 2, 0, max(0, h - self.size))))

    def __getitem__(self, i):
        rng = random.Random(i) if self.fixed else random   # fixed: same val crops each time
        im = self.images[i % len(self.images)]
        img = cv2.imread(str(self.data_dir / im["file_name"]))[:, :, ::-1]
        h, w = img.shape[:2]
        pad_h, pad_w = max(0, self.size - h), max(0, self.size - w)
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        left, top = self._corner(rng, self.boxes[im["id"]], w, h)
        crop = img[top:top + self.size, left:left + self.size].copy()
        flip = not self.fixed and rng.random() < 0.5
        out = []
        for cls, x, y, bw, bh, _ in self.boxes[im["id"]]:
            x0, y0 = max(x - left, 0), max(y - top, 0)
            x1, y1 = min(x + bw - left, self.size), min(y + bh - top, self.size)
            if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < MIN_VISIBLE * bw * bh:
                continue
            x0, x1 = (self.size - x1, self.size - x0) if flip else (x0, x1)
            out.append((cls, ((x0 + x1) / 2) / self.size, ((y0 + y1) / 2) / self.size,
                        (x1 - x0) / self.size, (y1 - y0) / self.size))
        crop = crop[:, ::-1].copy() if flip else crop
        return torch.from_numpy(crop).permute(2, 0, 1).float() / 255, out


def collate(items):
    """Stack crops; boxes as Ultralytics' batch dict (batch_idx, cls, normalised xywh)."""
    rows = [(i, *box) for i, (_, boxes) in enumerate(items) for box in boxes]
    table = torch.tensor(rows, dtype=torch.float32).view(-1, 6)
    return torch.stack([x for x, _ in items]), {"batch_idx": table[:, 0], "cls": table[:, 1],
                                                "bboxes": table[:, 2:]}
