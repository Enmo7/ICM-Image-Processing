"""One wrapper around an Ultralytics detector, used for BOTH pseudo-labels and evaluation.

Using the very same function (weights, imgsz, thresholds) on the reference frames and on
the decoded frames is the point of the protocol: any difference in the output is caused
by compression and nothing else.

Detections are returned in ORIGINAL-image pixels as COCO [x, y, w, h], because the size
bins and the ground truth are defined in original pixels. If a codec downscales an image,
the decoded image is resized back to the original size before it reaches this function.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DetectorConfig:
    weights: str               # path to a .pt file
    imgsz: int = 1280          # inference size; 640 would erase tiny objects up front
    conf: float = 0.05         # low: AP needs the whole score range, not only confident
    iou: float = 0.6           # NMS IoU (ignored by NMS-free YOLO26 heads)
    max_det: int = 500         # same cap as icm.evaluation.MAX_DETS
    device: str = "0"          # "0" = first GPU, "cpu" otherwise


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO        # imported here: tests need no torch
        self.cfg = cfg
        self.model = YOLO(cfg.weights)
        self.names = self.model.names       # {class_index: class_name}

    def __call__(self, image_paths, batch=8):
        """Yield (path, [(x, y, w, h, score, class_index), ...]) for each image."""
        for i in range(0, len(image_paths), batch):
            chunk = [str(p) for p in image_paths[i:i + batch]]
            results = self.model.predict(chunk, imgsz=self.cfg.imgsz, conf=self.cfg.conf,
                                         iou=self.cfg.iou, max_det=self.cfg.max_det,
                                         device=self.cfg.device, verbose=False)
            for path, r in zip(chunk, results):
                boxes = r.boxes
                xyxy = boxes.xyxy.cpu().numpy()
                out = [(float(x1), float(y1), float(x2 - x1), float(y2 - y1),
                        float(s), int(c))
                       for (x1, y1, x2, y2), s, c in
                       zip(xyxy, boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())]
                yield path, out
