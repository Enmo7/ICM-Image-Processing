# ICM for small objects

Research code for **image coding for machines (ICM)** with a focus on **small and tiny
objects**: does a codec trained to be aware of object size keep `AP_small` / `AP_tiny`
better than existing methods at the same bitrate?

Evaluated on two data sources:
- **VisDrone-DET**: public drone images, many tiny objects (train/val; test-dev only for
  the final numbers).
- **Real site videos** (oil rig, plant gate): frames cut from the user's videos, labelled
  by the frozen detector itself (pseudo-labels). Never used for training, and never
  committed: they show employees.

## Layout

| Folder | What it holds |
| --- | --- |
| `icm/` | The evaluation library: size bins, COCO evaluation, BD-rate, bootstrap |
| `scripts/` | Command-line steps: frames, pseudo-labels, detector runs |
| `tests/` | Unit tests on synthetic data with known answers |
| `data/` | Local only (git-ignored); see `data/README.md` |

## Setup (Windows, RTX GPU)

```
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -e .[detect,codec]
.venv\Scripts\python -m pytest
```

## Work plan (phases)

0. Decisions: detector, imgsz, size bins, seeds.
1. Train and freeze the detector on uncompressed VisDrone.
2. **Evaluation harness** (this code): AP per size bin, BD-rate, paired cluster bootstrap.
3. Classical baselines: JPEG, x265, with and without downscaling.
4. Diagnostics: importance-map resolution test; SA-ICM checkpoint.
5. Learned baseline: CompressAI cheng2020-attn, MSE.
6. Re-implementation of the auxiliary-loss framework (Iino et al.).
7. Contribution: size-weighted loss, with ablations.
8. Optional: importance map -> x265 QP offsets.
9. Final numbers on test-dev, timing, release.

## Code rules

One concern per file, at most 100 lines, every block commented, a README in every folder.
