# scripts/train/ - fine-tuning the learned codec against the frozen detector

| File | Role |
| --- | --- |
| `size_weight.py` | The weight `w(a)`, the contribution of the project |
| `weighted_loss.py` | YOLO's detection loss with one weight per box; `gamma = 0` is the stock loss |
| `frozen_detector.py` | The detector as a fixed differentiable function, with a guard against drift |
| `crops.py` | Crops of a COCO split at original scale, with boxes in YOLO's batch format |
| `feature_loss.py` | Feature distance on the detector's stride-8 layer (P3), weighted by `w(a)` inside the boxes: the M1 fallback |
| `objective.py` | `R + lambda_d D + lambda_t task + lambda_f feat`, and each quality level's `lambda_d` |
| `aux_branch.py` | Iino et al. (ICIP 2024): small detector on the latent y_hat (paper's Table 1 stem and ResNeXt stages, YOLO head), training only |
| `aux_training.py` | Hook on the decoder input, the `aux` loss term (`--aux-alpha`, paper: 0.5), and the branch's warm-up on the frozen codec (`--aux-warmup`) |
| `rate_weight.py` | `--rate-weight rho`: bits in latent cells touched by tiny/small boxes cost `rho` in the loss (the log keeps the true rate) |
| `training_parts.py` | The two optimizers, and validation on fixed crops |
| `finetune.py` | Training loop for one quality level; writes `best.pth` (lowest val loss) and `last.pth` (final step; used for comparisons from 2026-11-15) |
| `task_floor.py` | The task term on original crops, the MSE model and checkpoints: the room a codec has |
| `assigned_share.py` | Share of ground-truth boxes per size bin that get an anchor from YOLO's assigner (tested: tiny 97% original, 92% MSE-coded) |
| `compare_points.py` | Real bpp and AP of single quality levels on val; `--curve` adds the gain over a curve at equal bpp |
| `run_lambda_sweep.sh` | First tuning round: `lambda_t` on the 300 train images |
| `run_pool_sweep.sh` | Second round: the larger pool, pixel term kept or reduced |
| `run_curves.sh` | Four qualities, with and without size weights, coded on the test split |
| `run_iino_pilot.sh` | One Iino run at q3 on val against `v2_q3_task_g00`: checks that the reproduction trains before its full curve |
| `run_iino_curve.sh` | Iino curve q1-q6 on test (best.pth), both detectors, against the MSE codec, x265 and our gamma 0 curve; bpp@90% and bits (label `iino`) |
| `run_rate_weight.sh` | Val-only test of the rate weight (rho 0.5 and 0.2) against `v2_q3_task_g00`, with its decision rule fixed in the script before the runs |
| `run_high_rates.sh` | q5 and q6 of the gamma 0 curve (same settings as `run_curves.sh`), coded on test, both detectors, BD-rate against MSE and x265 and bpp@90% (label `highq`) |
| `run_second_look.sh` | Val-only second look at q3, all at `last.pth`: detection loss and feature loss, each with gamma 0 and 1, and a decision rule fixed before the runs |

```
python scripts/train/finetune.py --quality 3 --gamma 1.0 --lambda-t 0.05 --weights W.pt --out runs/finetune/q3_g10
python scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json --results results/coco \
    --qualities 3 --codec cheng2020_task_g10 --checkpoint runs/finetune/q3_g10/best.pth
```

The training pool is `data/coco/gt_pool.json` (`scripts/coco/train_pool.py`): all of val2017
except the val and test images.

Rules: train on the `train` split, select on `val`, score on `test` only. The detector's
weights never change; `check_unchanged()` stops a run if they do. Checkpoints go to
`runs/`, which is git-ignored. Rates in reports come from the real entropy coder, never
from the estimate used in training.
