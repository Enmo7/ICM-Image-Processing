# scripts/ - command-line steps

Each script is one step of the pipeline; run them from the project root with the venv's
Python after `pip install -e .`.

| Script | Step |
| --- | --- |
| `real/extract_frames.py` | Real videos -> reference PNG frames + `data/real/manifest.json` |
| `make_pseudo_gt.py` | Frozen detector on reference frames -> COCO ground truth (with ignore band) |
| `codecs/jpeg.py` | JPEG (optionally downscaled) -> decoded frames + `bpp.json` per setting |
| `detect_all.py` | Frozen detector on the reference and on every decoded setting not yet done |
| `evaluate_curves.py` | Rate-accuracy table per size bin + BD-rates with bootstrap intervals |

## Order on the real data

```
python scripts/real/extract_frames.py --fps 1 --segment 10
python scripts/make_pseudo_gt.py --weights W.pt --manifest data/real/manifest.json --out data/real/gt_T.json --classes 0
python scripts/codecs/jpeg.py --manifest data/real/manifest.json --dataset real
python scripts/detect_all.py --weights W.pt --gt data/real/gt_T.json --tag T --data data/real --results results/real
python scripts/evaluate_curves.py --gt data/real/gt_T.json --results results/real --tag T --anchor jpeg
```

The detector's run on the *reference* frames (`results/real/reference/none`) is the
sanity check: AP against its own pseudo-labels must be close to 1. Anything lower means
the pipeline, not a codec, is losing objects.
