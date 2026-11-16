"""Bits per object-size region for several codec models, one JSON per model.

    python scripts/analysis/where_bits_go.py --split val
        --model mse_q3=3 --model g00_q3=3:runs/finetune/curve_q3_g00/best.pth

A model is NAME=QUALITY (the CompressAI MSE weights) or NAME=QUALITY:CHECKPOINT. For every
image of the split it writes {region: [bits, pixels]} (bit_map.py) to
results/coco/bits/<split>/<NAME>.json; a model whose file exists is skipped, so a stopped
run continues. bits_table.py turns the files into the tables.

Runs on the GPU (one forward pass per image, no entropy coder): about a second per image.
The GPU is shared, so this process takes at most --gpu-share of its memory.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codecs"))
from bit_map import bit_map, label_map, region_sums      # noqa: E402
from cheng_model import load_codec, pad, to_tensor       # noqa: E402
from common import load_manifest, read_frame             # noqa: E402
from icm.provenance import provenance                    # noqa: E402


def parse_model(spec):
    """'g00_q3=3:path' -> ('g00_q3', 3, 'path'); 'mse_q3=3' -> ('mse_q3', 3, None)."""
    name, rest = spec.split("=", 1)
    quality, _, checkpoint = rest.partition(":")
    return name, int(quality), checkpoint or None


def measure(model, rows, data_dir, anns, device):
    """{image id: region sums} for every row."""
    out = {}
    for row in rows:
        img = read_frame(data_dir, row)
        h, w = img.shape[:2]
        bits, total = bit_map(model, pad(to_tensor(img)).to(device), h, w)
        out[str(row["id"])] = region_sums(bits, label_map(anns[row["id"]], h, w), total)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=Q[:CHECKPOINT]")
    ap.add_argument("--split", default="val")
    ap.add_argument("--manifest", default="data/coco/manifest_val500.json")
    ap.add_argument("--gt", default="data/coco/gt_val500.json")
    ap.add_argument("--out", default="results/coco/bits")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-share", type=float, default=0.4)
    a = ap.parse_args()
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)

    rows, data_dir = load_manifest(a.manifest)
    rows = [r for r in rows if r.get("split") == a.split]
    anns = defaultdict(list)
    for ann in json.loads(Path(a.gt).read_text())["annotations"]:
        anns[ann["image_id"]].append(ann)
    out_dir = Path(a.out) / a.split
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in a.model:
        name, quality, checkpoint = parse_model(spec)
        path = out_dir / f"{name}.json"
        if path.is_file():
            continue
        model = load_codec(quality, checkpoint).to(a.device)
        images = measure(model, rows, data_dir, anns, a.device)
        meta = provenance({"name": name, "quality": quality, "checkpoint": checkpoint,
                           "split": a.split, "gt": a.gt})
        path.write_text(json.dumps({"images": images, "provenance": meta}))
        bits = sum(sum(v[0] for v in im.values()) for im in images.values())
        pixels = sum(sum(v[1] for v in im.values()) for im in images.values())
        print(f"{name}: {bits / pixels:.4f} bpp (estimate) over {len(images)} images",
              flush=True)
        del model
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()        # give the memory back to the shared GPU


if __name__ == "__main__":
    main()
