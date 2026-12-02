"""One wrapper around an Ultralytics detector, used for BOTH pseudo-labels and evaluation.

Using the very same function (weights, imgsz, thresholds) on the reference frames and on
the decoded frames is the point of the protocol: any difference in the output is caused
by compression and nothing else. DetectorConfig.as_dict() is stored inside every
ground-truth file so later runs can refuse a mismatch (scripts/detect_all.py).

Determinism: inference is forced to fp32 (quantize=32) and torch's deterministic
algorithms are requested, with a fixed seed, so the same image gives the same boxes on
every run on the same machine. Across GPU models bit-exactness is not guaranteed; the
provenance record names the platform for that reason.

Detections are returned in ORIGINAL-image pixels as COCO [x, y, w, h], because the size
bins and the ground truth are defined in original pixels. If a codec downscales an image,
the decoded image is resized back to the original size before it reaches this function.
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DetectorConfig:
    weights: str               # path to a .pt file
    imgsz: int = 1280          # inference size; 640 would erase tiny objects up front
    conf: float = 0.05         # low: AP needs the whole score range, not only confident
    iou: float = 0.7           # NMS IoU; the default of Ultralytics' own val(), for parity
    max_det: int = 500         # same cap as icm.evaluation.MAX_DETS
    device: str = "0"          # "0" = first GPU, "cpu" otherwise
    seed: int = 0

    def as_dict(self):
        """The settings that change the output (the device does not, by design)."""
        d = asdict(self)
        d.pop("device")
        return d


def seed_everything(seed):
    """Fixed seeds and deterministic kernels (warn_only: some ops have no such kernel)."""
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO        # imported here: tests need no torch
        seed_everything(cfg.seed)
        self.cfg = cfg
        self.model = YOLO(cfg.weights)
        self.names = self.model.names       # {class_index: class_name}

    def __call__(self, image_paths, batch=8):
        """Yield (path, [(x, y, w, h, score, class_index), ...]) for each image.

        An item may also be an HxWx3 BGR uint8 array (what cv2.imread returns for a
        path): scripts/w2/judge.py decodes video frames straight to arrays (checked
        pixel-identical to the PNG route) to skip writing and re-reading PNGs."""
        for i in range(0, len(image_paths), batch):
            chunk = [p if hasattr(p, "shape") else str(p) for p in image_paths[i:i + batch]]
            results = self.model.predict(chunk, imgsz=self.cfg.imgsz, conf=self.cfg.conf,
                                         iou=self.cfg.iou, max_det=self.cfg.max_det,
                                         device=self.cfg.device, quantize=32,
                                         verbose=False)   # 32 = fp32 (ultralytics>=8.4)
            for path, r in zip(chunk, results):
                boxes = r.boxes
                xyxy = boxes.xyxy.cpu().numpy()
                out = [(float(x1), float(y1), float(x2 - x1), float(y2 - y1),
                        float(s), int(c))
                       for (x1, y1, x2, y2), s, c in
                       zip(xyxy, boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())]
                yield path, out
