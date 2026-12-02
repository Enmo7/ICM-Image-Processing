"""The frozen judges of week 2 and the pseudo-label files each one serves.

rules/video_w2.yaml: YOLO11m (primary) and YOLO26m judge persons, both imgsz 1280,
pseudo-labels = the judge on the SOURCE frame (week-1 convention, make_pseudo_gt.py:
score >= 0.5 -> label, 0.25-0.5 -> ignore region, detector conf 0.05, fp32, batch 8).
Vehicles (report only) come from the same YOLO11m pass: one inference, its detections
split by class into the person and the vehicle files (Ultralytics' NMS is per class
and max_det = 500 is shared either way, so this equals two separate runs of week 1's
detect_all.py, which also predicts all classes and filters afterwards).
Helmets: coverall.pt class 1 ('hardhat', as data/real/gt_hardhat.json), Hikvision only,
and only if its pseudo-labels hold >= 30 helmet boxes (rules q1 `helmets`); with fewer
the hardhat judge is not run on the arms at all (helmet_boxes() < 30).
"""
import json
from pathlib import Path

from sources import DATA

Y11 = "F:/New Try Uniface/yolo11m.pt"
Y26 = str(Path(__file__).resolve().parents[2] / "weights" / "yolo26m.pt")
COVERALL = "F:/New Try Uniface/models/PPE/Coverall/coverall.pt"

# COCO class indices of the vehicles of the rules: bicycle, car, motorcycle, bus, truck
VEHICLES = [1, 2, 3, 5, 7]

# label tag -> (judge, weights, classes, manifest)
LABELS = {
    "yolo11m_person": ("yolo11m", Y11, [0], "manifest.json"),
    "yolo11m_vehicle": ("yolo11m", Y11, VEHICLES, "manifest.json"),
    "yolo26m_person": ("yolo26m", Y26, [0], "manifest.json"),
    "hardhat": ("hardhat", COVERALL, [1], "manifest_hik.json"),
}
# judge -> (weights, label tags it serves, Hikvision only)
JUDGES = {"yolo11m": (Y11, ["yolo11m_person", "yolo11m_vehicle"], False),
          "yolo26m": (Y26, ["yolo26m_person"], False),
          "hardhat": (COVERALL, ["hardhat"], True)}


def gt_path(tag):
    return DATA / f"gt_{tag}.json"


def dets_dir(codec, setting):
    """Per-video raw judge outputs of one arm and setting (private, merged later)."""
    return DATA / "dets" / codec / setting


def helmet_boxes():
    """Confident (non-ignore) helmet boxes in the Hikvision pseudo-labels."""
    gt = json.loads(gt_path("hardhat").read_text())
    return sum(1 for a in gt["annotations"] if not a["iscrowd"])
