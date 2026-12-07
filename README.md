# ICM for small objects

Research code for **image coding for machines (ICM)** with a focus on **small and tiny
objects**: does a codec that knows about object size keep `AP_small` / `AP_tiny` better
than existing methods at the same bitrate, with a **frozen** detector?

Course context: project 8 of **CSE 681, Digital Image & Video Processing (F26)**:
"a codec or bit allocation optimised for a frozen detector; report the bitrate saved at
equal accuracy against a codec built for human viewing". Official dataset: a seeded
subset of **COCO val2017**. Small-object stress tests on top of that: 60 **VisDrone**
images (zero-shot, nothing trained on them) and the project's own **site videos**
(pseudo-labelled, local only, never published).

**Run the engine:** `docs/ENGINE.md` (Arabic: `docs/ENGINE_ar.md`).

**Main findings** (details in `RESULTS.md`, write-up in `m3_final.tex`): fine-tuning a
learned codec against the frozen detector saves 33.6% of the bits of the same codec
trained for pixels at equal AP; five ways to favour small objects (size weight on the
detection loss and on a feature loss, a rate price, Iino et al.'s auxiliary branch, a
detector-checked per-image quality choice) do not beat it, each judged by a rule
committed before its runs; seed noise (SD 0.011 AP on val) exceeds those margins.

## Layout

| Folder | What it holds |
| --- | --- |
| `icm/` | Evaluation library (size bins, COCO evaluation, BD-rate, bootstrap, provenance) and the production codec (`bitstream.py`, `machine_codec.py`, `agreement.py`) |
| `service/` | HTTP service around the codec (auth, limits); `Dockerfile` at the root |
| `scripts/` | Command-line steps: COCO subset, frames, pseudo-labels, codecs, detector runs, curves |
| `edge/` | Real-time pipeline for one site camera: NVDEC ingest, YOLO every 0.5 s, GPU background smoothing, hevc_nvenc 10-s GOP segments; see `edge/README.md` |
| `tests/` | Unit tests on synthetic data with known answers, plus codec and service round trips (`pytest -q`) |
| `data/` | Local only (git-ignored) except the COCO subset definitions; see `data/README.md` |
| `results/` | Numbers only: `bpp.json`, `extras.json`, `summary_*.json`, provenance records |
| `RESULTS.md` | Findings, newest first, with the commands that reproduce them |
| `m1_proposal.tex`, `m2_progress.tex`, `m3_final.tex` | The three milestone reports |

## Setup (Windows, RTX GPU; Linux is the same without the backslashes)

```
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt -e .[dev,detect]
.venv\Scripts\python -m pytest -q
```

`requirements.txt` pins the exact versions behind every reported number; `pyproject.toml`
holds the minimum versions. Seeds: detector `seed=0` (fp32, deterministic kernels),
bootstrap `seed=0`, COCO subset `seed=0`. Every result folder carries a `provenance*.json`
with the git commit, package versions, settings and weight hashes.

## Protocol in one paragraph

A frozen detector runs once on the reference images and once on each codec's decoded
images (same weights, `imgsz`, thresholds; the ground truth stores them and the scripts
refuse a mismatch). Accuracy is COCO AP per size bin (tiny < 16², small, medium, large)
with `maxDets=500`; bitrate is bits per **original** pixel. Codecs are compared by
BD-rate over the accuracy range they share, with a paired cluster bootstrap (same draws
for all codecs) for the 95% interval, and each BD-rate is printed with that range and
each codec's best accuracy so a saturating codec cannot hide behind a low-rate "gain".

## Work plan

| Phase | Content | Status |
| --- | --- | --- |
| A | Fixes from the senior review (bounds, provenance, determinism, guards, CI) | done |
| B | Baselines that reviewers expect: x265 4:2:0 / 4:4:4, Lanczos downscale 0.75/0.5/0.25, PSNR/MS-SSIM, timing, bpp at 90% AP | done |
| C | Oracle ROI (x265 `addroi` from the true boxes): the ceiling of any size-aware method | done, gate passed on COCO |
| D / E | COCO val2017 subset as the official protocol; 100 human-labelled site frames | COCO done; site frames open |
| F | Freeze the detector (YOLO11m pretrained; YOLO26m as second-detector check) | done; VisDrone scored zero-shot with the COCO detector at 1280 px (no VisDrone fine-tune) |
| G | Learned baseline: CompressAI cheng2020-attn; fine-tuning against the frozen detector with size weights | done: 33.6% fewer bits than the MSE codec on test (YOLO11m); size weights did not help, also not in a val-only second look with a feature loss (RESULTS 2026-11-15) |
| H | Ways to favour small objects, each decided on val by a pre-committed rule: size weights, rate price, Iino et al. branch, detector-checked quality choice; bit measurement per size; budget (3x steps) and 3 seeds | done: all negative, see `RESULTS.md` |
| I | Final report, demo (`scripts/demo/`), production codec and service, repo release | done |

## Try it

```
python scripts/demo/export_weights.py                       # fine-tuned weights -> weights/codec
python scripts/demo/icm_cli.py encode photo.jpg a.icm --quality 2
python scripts/demo/icm_cli.py decode a.icm a.png
python scripts/demo/demo.py photo.jpg --detector yolo11m.pt  # side-by-side with boxes
```
The service: see `service/README.md`.

## AI disclosure

Code scaffolding, comments and documentation in this repository were written with the
help of an LLM (Claude) and reviewed by the authors. All reported numbers come from
running the scripts in this repository, and tables are printed by those scripts. The
runs so far were launched by the LLM agent on the authors' machine; the authors re-run
and verify every reported number before submission.

## Code rules

One concern per file, at most 100 lines, every block commented, a README in every folder.
