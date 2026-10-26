"""Synthetic ground truth with a known answer, for testing the harness.

Each image holds exactly one object of every size bin, side by side:
    tiny 10x10 (area 100), small 24x24 (576), medium 60x60 (3600), large 120x120 (14400)
so "detect everything" must give AP = 1 in every bin and "miss the tiny ones" must give
AP_tiny = 0 while the other bins stay at 1. Any deviation is a harness bug.
"""
SIDES = {"tiny": 10, "small": 24, "medium": 60, "large": 120}


def make_gt(n_images=20):
    """COCO ground-truth dict: n_images images, 4 objects each, one class."""
    images, anns = [], []
    for i in range(1, n_images + 1):
        images.append({"id": i, "width": 640, "height": 480, "file_name": f"{i}.png"})
        x = 5
        for size, side in SIDES.items():
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1,
                         "bbox": [x, 100, side, side], "area": side * side,
                         "iscrowd": 0, "size": size})
            x += side + 20                       # no overlap between objects
    return {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "object"}]}


def detections(gt, drop_sizes=(), drop_images=()):
    """Perfect detections, minus objects of `drop_sizes` or on `drop_images`."""
    out = []
    for a in gt["annotations"]:
        if a["size"] in drop_sizes or a["image_id"] in drop_images:
            continue
        out.append({"image_id": a["image_id"], "category_id": 1,
                    "bbox": list(a["bbox"]), "score": 0.9})
    return out
