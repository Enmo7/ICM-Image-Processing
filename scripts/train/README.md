# scripts/train/ - fine-tuning the learned codec against the frozen detector

| File | Role |
| --- | --- |
| `size_weight.py` | The weight `w(a)`, the contribution of the project |
| `weighted_loss.py` | YOLO's detection loss with one weight per box; `gamma = 0` is the stock loss |
| `frozen_detector.py` | The detector as a fixed differentiable function, with a guard against drift |
| `crops.py` | Crops of a COCO split at original scale, with boxes in YOLO's batch format |
| `objective.py` | `R + lambda_d D + lambda_t task`, and each quality level's `lambda_d` |
| `training_parts.py` | The two optimizers, and validation on fixed crops |
| `finetune.py` | Training loop for one quality level; keeps the best model on the val split |
| `task_floor.py` | The task term on original crops, the MSE model and checkpoints: the room a codec has |
| `compare_points.py` | Real bpp and AP of single quality levels on val, for choosing settings |
| `run_lambda_sweep.sh` | First tuning round: `lambda_t` on the 300 train images |
| `run_pool_sweep.sh` | Second round: the larger pool, pixel term kept or reduced |
| `run_curves.sh` | Four qualities, with and without size weights, coded on the test split |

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
