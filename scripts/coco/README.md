# scripts/coco/ - the COCO val2017 subset (course protocol)

Project 8 of CSE 681 fixes the dataset: a **subset of COCO val2017**, a frozen
COCO-pretrained detector, and a PSNR-optimised codec as baseline. These scripts build
that subset in the same manifest + ground-truth format the rest of the pipeline uses,
so JPEG, x265 and the learned codecs run on COCO exactly as they run on the real frames.

| Script | Step |
| --- | --- |
| `subset.py` | Draw `n` images with a seed, assign train/val/test, write manifest + gt |
| `train_pool.py` | All val2017 images outside val and test, as the learned codec's training pool |
| `run_yolo26m.sh` | The study with YOLO26m as judge, on the images already decoded |
| `detector_table.py` | AP per size bin of several detectors on uncompressed images |
| `detector_difference.py` | AP difference of two detectors with a paired 95% interval |

## Getting the data (once, ~1 GB)

```
data/coco/zips/val2017.zip                    http://images.cocodataset.org/zips/val2017.zip
data/coco/zips/annotations_trainval2017.zip   http://images.cocodataset.org/annotations/annotations_trainval2017.zip
```
Unzip both into `data/coco/` so that `data/coco/val2017/*.jpg` and
`data/coco/annotations/instances_val2017.json` exist.

## Building the subset

```
python scripts/coco/subset.py --n 500 --seed 0          # -> manifest_val500.json, gt_val500.json
python scripts/codecs/jpeg.py --manifest data/coco/manifest_val500.json --results results/coco
python scripts/detect_all.py --weights yolo11m.pt --gt data/coco/gt_val500.json --tag yolo11m --data data/coco --results results/coco
python scripts/evaluate_curves.py --gt data/coco/gt_val500.json --results results/coco --tag yolo11m
```

## Things to state in the report

- Subset: size, seed, method ("sorted ids, numpy default_rng(seed), no replacement")
  and the split fractions; all four are stored in the `subset` block of `gt_<name>.json`.
- The reference images are COCO's own JPEGs (already lossy). Every codec re-encodes
  them; "reference" in the tables means "the detector on those JPEGs", the ceiling.
- COCO's human labels have no ignore regions, so `iscrowd=1` here means a real crowd
  box (COCO semantics), which pycocotools already treats as ignore.
- Categories use the official 1..90 ids; detections of an 80-class model are mapped
  through `icm.categories` (scheme `coco91`, recorded in the ground truth).
