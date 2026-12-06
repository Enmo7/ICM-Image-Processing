# Results so far

All numbers below were produced by the scripts in this repository (commands in
`scripts/README.md`); tables are pasted from `scripts/report_tables.py` and
`scripts/fixed_points.py`, never retyped. The exact environment is in
`requirements.txt`; every result folder carries a `provenance*.json` with the commit,
settings and weight hashes. Bootstrap: 200 paired cluster draws, seed 0.

## 2026-11-29 (evening) — VisDrone zero-shot stress test

60 VisDrone2019-DET val images (`scripts/visdrone/subset.py`, seed 0; 4,038 objects,
1,045 tiny, 1,665 small), COCO classes only, vans/tricycles/ignored regions as ignore
boxes. Nothing trained or tuned on VisDrone: same detectors (at 1280 px), same codecs and
checkpoints (g00 test curve). `scripts/visdrone/run_visdrone.sh`; files
`results/visdrone/curves_<tag>_vs_<anchor>_test_visdrone.txt`. The detector-checked
choice failed on COCO val, so no adaptive curve is scored here.

Uncompressed AP (YOLO11m): all 0.237, tiny 0.048, small 0.17: the COCO detector itself
sees few of VisDrone's tiny objects, so the tiny bin is near the floor for every codec.

| BD-rate (%) | YOLO11m all | tiny | small | YOLO26m all | tiny | small |
| --- | --- | --- | --- | --- | --- | --- |
| MSE vs x265 | -31.0 [-47.4, -12.7] | +18.6 [-22.4, +66.3] | -28.6 [-38.5, -8.2] | -34.3 [-45.1, -20.0] | -24.3 [-38.0, -1.1] | -22.7 [-41.4, -2.3] |
| fine-tuned g00 vs x265 | -33.9 [-44.1, -19.2] | +30.5 [-23.3, +81.7] | -42.8 [-58.1, -20.9] | -30.4 [-41.8, -15.3] | -19.8 [-33.3, +2.5] | -15.2 [-47.6, +4.5] |
| fine-tuned g00 vs MSE | -4.4 [-22.7, +28.6] | +2.0 [-9.5, +12.9] | -17.4 [-37.5, -3.3] | +6.4 [-5.5, +14.1] | -6.5 [-17.6, +2.1] | +9.8 [-35.3, +43.2] |

- Learned codecs keep their lead over x265 on drone images (about a third fewer bits on
  all objects, both detectors).
- The COCO fine-tuning gain over the MSE codec mostly does not transfer: all objects
  -4.4% (interval crosses zero) with YOLO11m, +6.4% with YOLO26m. Only small objects
  with YOLO11m (the training detector) keep a significant gain, -17.4% [-37.5, -3.3].
- The fine-tuned codec spends far fewer bits at the same level (q6 0.454 vs 0.699 bpp)
  but loses AP in step, so the curve moves along, not left of, the MSE curve.

## 2026-11-29 (later) — Budget (3x steps) and seed noise at q3, val only

`scripts/train/run_budget_seeds.sh`, rules committed before the runs (5f50790). All at
last.pth, YOLO11m, val split; table from `compare_points.py`
(`results/coco/budget_seeds_yolo11m.txt`). Score = mean of the AP_tiny and AP_small
gains over the MSE val curve at equal bpp.

| run | bpp | AP_all | gain all | gain tiny | gain small | score |
| --- | --- | --- | --- | --- | --- | --- |
| g00, seed 0, 6k (v2_q3_task_g00) | 0.222 | 0.477 | +0.037 | -0.001 | +0.038 | 0.0185 |
| g00, seed 1, 6k | 0.218 | 0.456 | +0.017 | +0.000 | +0.019 | 0.0095 |
| g00, seed 2, 6k | 0.219 | 0.449 | +0.010 | -0.022 | +0.014 | -0.0040 |
| g00, 18k | 0.203 | 0.478 | +0.044 | -0.024 | +0.047 | 0.0115 |
| Iino, 6k (v4_q3_iino) | 0.227 | 0.474 | +0.033 | -0.005 | +0.042 | 0.0185 |
| Iino, 18k | 0.205 | 0.474 | +0.040 | -0.010 | +0.039 | 0.0145 |

- **Seed noise is large.** SD of the score over 3 seeds 0.0113 (2 SD = 0.0226); SD of
  the AP_all gain 0.014. Seed 0, the run every earlier val decision used as control,
  was the luckiest of the three.
- (B1) 18k vs 6k, plain: -0.007, needs > 0.0226: **fails**. More steps cut the rate
  9% (0.222 -> 0.203 bpp) at the same AP_all, but do not help tiny/small objects.
- (B2) Iino 18k vs plain 18k: +0.003, needs > 0.0226: **fails**. The missing Iino gain
  is not explained by our smaller training budget (at least up to 3x).
- (S) Every earlier val decision had a margin below 2 SD: the gamma 1 second look
  (0.0180 vs 0.0185), the feature weight, both rate weights (0.0055, ~0.0185 - 0.01).
  They are reported as "no gain above seed noise", not as "worse". The 0.010 margin of
  those rules was itself smaller than the seed noise; we did not know it then.
- The test-split BD-rate intervals resample images only, so they do not include this
  seed variance: the fine-tuning gain over MSE (-33.6%) is a one-seed number.

## 2026-11-29 — Detector-checked quality choice (new method): fails on val

Idea: the encoder holds the original and the frozen detector, so per image it tries
q1, q2, ... and keeps the first level whose decoded image the detector sees like the
original (`icm/agreement.py`: F1 of confident boxes, conf 0.25, IoU 0.5; "small" adds
min with small-object recall). Nothing trained; levels = the g00 test curve's
checkpoints, coded on val. Rule (487a61f): AP_all BD-rate vs the same codec at fixed
levels below -5% with the interval below zero.

| variant (YOLO11m, val) | AP_all | AP_tiny | AP_small |
| --- | --- | --- | --- |
| all, fallback q6 | +56.8% [-8.1, +80.4] | +13.2% | +23.6% |
| small, fallback q6 | +70.1% [+1.0, +96.8] | +33.3% | +48.3% |
| PSNR target (ablation, no detector) | +120.2% [+38.2, +144.7] | +19.5% | +52.5% |
| all, fallback best (second look, 6f92685) | +36.2% [-8.7, +46.7] | +4.3% | +6.4% |
| small, fallback best (second look) | +33.4% [-7.0, +49.2] | -14.9% | +9.3% |

Positive = MORE bits than fixed levels for the same AP. **Fails; not run on test.**
Why, from the logs: (1) at tau >= 0.9 half the images agree fully at no level, since
the detector's confident boxes flicker even at q6 (fixed by the second look, still
fails); (2) the fixed val curve is not monotone (AP_all q3 0.526, q4 0.505, q5 0.507),
so climbing a level often buys a worse model; (3) agreement of confident boxes is a
poor proxy for dataset AP, which also counts low-score detections. The detector
signal does beat PSNR-driven adaptation (+120%), so the detector is the better guide,
but neither beats a fixed level here. Outside the rule (which named the g00 codec): on
the MSE codec, whose levels are monotone, "all" gives -16.4% [-37.8, +12.1], P(gain)
0.92, "small" -8.2%, PSNR +41.2%: the non-monotone fine-tuned levels are the main
obstacle. The encoder, file format and service remain as
the production path for the fixed-level codec (`service/`).

## 2026-11-17 (later) — Iino et al. reproduction: full curve on test

**What** (`scripts/train/run_iino_curve.sh`). q1–q6 with the auxiliary branch, settings
of the pilot below, best.pth like the fine-tuned gamma 0 curve it is compared with
(same loss without the branch). The first launch lost q1 (Windows paging file) and
q4–q6 (GPU cap 0.25 too small for the 192-channel latent plus the branch); they were
rerun at cap 0.35, which changes memory only, and the script now refuses to score a
partial curve. Test split, 100 images.

BD-rate of Iino (%, 95% interval; `curves_*_test_iino.txt`):

| Detector, anchor | all | tiny | small |
|---|---|---|---|
| YOLO11m vs our fine-tuned gamma 0 | +15.2 [-5.0, +36.0] | +17.4 [-47.0, +88.5] | +12.2 [-7.7, +41.6] |
| YOLO11m vs MSE codec | -19.3 [-34.2, -1.9] | -19.4 [-43.9, +16.9] | -13.3 [-34.6, +12.5] |
| YOLO11m vs x265 | -39.5 [-56.9, -28.1] | -60.3 [-71.2, -41.2] | -41.2 [-56.0, -31.9] |
| YOLO26m vs our fine-tuned gamma 0 | +11.9 [-6.3, +28.8] | -16.0 [-57.2, +29.9] | -10.7 [-23.7, +20.1] |
| YOLO26m vs MSE codec | -13.6 [-27.8, -1.7] | -24.8 [-52.5, +4.2] | -26.7 [-44.0, +1.9] |
| YOLO26m vs x265 | -35.3 [-48.4, -20.1] | -59.4 [-74.1, -37.4] | -35.9 [-53.7, -15.9] |

(For scale, our fine-tuned gamma 0 over q1–q6: -30.5 vs MSE and -49.6 vs x265 with
YOLO11m.) bpp@90% (`fixed_points_*_test_iino.txt`), point estimates without intervals:

| Detector | codec | all | tiny | small | medium | large |
|---|---|---|---|---|---|---|
| YOLO11m | Iino | 0.555 | 0.689 | never | 0.326 | 0.181 |
| YOLO11m | fine-tuned gamma 0 | 0.626 | 0.663 | never | 0.248 | 0.182 |
| YOLO26m | Iino | 0.485 | 0.187 | never | 0.484 | 0.286 |
| YOLO26m | fine-tuned gamma 0 | 0.425 | 0.293 | never | 0.357 | 0.240 |

Bits (`bits_table_iino_test.txt`): Iino's density per size bin is within 0.06 of the
run without the branch at every level, on densities of 1.5–2.5 (q3 tiny -0.04 [-0.08,
-0.01], q6 +0.00).

**Reading.** The auxiliary branch does not improve on fine-tuning without it in our
setting. Against our fine-tuned codec the point estimates on all objects are worse with
both detectors (+15% and +12% bits) and every interval crosses zero; it still saves
bits against the MSE codec (-19%) and x265 (-40%), as any detector-aware fine-tuning
does here. The paper's 27.7% gain is not reproduced. Three differences can explain it,
and none is tested: (1) the paper's motivation is a DEEP detector (Faster R-CNN with
ResNeXt-101 FPN) that passes little gradient to the codec; YOLO11m is shallower; (2)
budget: their codec and branch train 80 epochs on COCO train2017, ours fine-tune 6000
steps, and our branch stays a weak detector (loss about 9.2 against 4.3 for YOLO11m on
decoded crops); (3) our head is YOLO, not Faster R-CNN. Model selection also differs:
best.pth fell at steps 1500/4000/6000/6000/4500/4500 (q1–q6) for the run without the
branch and 6000/6000/6000/5500/5500/3500 for Iino, whose validation loss includes the
still-falling branch term. Like our size weight and rate price, the branch leaves the
bit allocation where plain fine-tuning puts it.

## 2026-11-17 — Iino et al. (ICIP 2024) reproduction: pilot at q3 on val

**What** (`scripts/train/aux_branch.py`, `aux_training.py`, `run_iino_pilot.sh`). The
prior method promised in M1, from the paper (arXiv 2402.08267v2): a small detector on
the decoder's input y_hat, used in training only, loss R + lambda_d D + lambda_t (task +
0.5 aux). Same as the paper: position before the decoder, the residual stem (RB 128 up2,
RB 128, RB 128 up2), one ResNeXt block per stage, alpha 0.5, one target for both terms.
Ours: a YOLO head instead of Faster R-CNN (our detector is YOLO11m); GroupNorm (two crops
per batch); the branch first trains alone for 4000 steps on the frozen codec, because
the paper trains everything 80 epochs on COCO train2017 and our codec gets 6000 steps.
The pilot is a check that the reproduction trains, not a gate on its AP: Iino is a
baseline, and is not tuned.

| Check | Result |
|---|---|
| branch loss during warm-up | 11.85 -> 10.03 (500 to 4000 steps) |
| branch loss during joint training | 9.83 -> 9.14 (step 500 to 6000) |
| detector unchanged | yes (finetune.py stops otherwise) |
| val task term at step 6000 | 4.297 (control `v2_q3_task_g00`: 4.307) |

Val, YOLO11m, last.pth (`results/coco/iino_pilot_yolo11m.txt`, `bits_table_iino_val.txt`):

| Run | bpp | AP all | gain all | gain tiny | gain small | tiny density | small density |
|---|---|---|---|---|---|---|---|
| control, no branch | 0.222 | 0.477 | +0.037 | -0.001 | +0.038 | 2.57 | 2.57 |
| Iino | 0.227 | 0.474 | +0.033 | -0.005 | +0.042 | 2.55 | 2.54 |

(gain = AP minus the MSE val curve at the same bpp.) The reproduction trains and lands
where the run without the branch lands, at one point on 100 images. Its bit allocation
is the same (small density -0.03 [-0.06, -0.00], tiny -0.02 [-0.06, +0.01]). The branch
stays a weak detector (loss 9.1 against 4.3 for YOLO11m on decoded crops), which limits
how much it can teach the encoder in this budget. The full curve q1-q6 on test
(`run_iino_curve.sh`, best.pth like the gamma 0 curve) decides.

## 2026-11-16 (later) — Rate weight inside small boxes (val only): does not pass

**What** (`scripts/train/rate_weight.py`, `run_rate_weight.sh`). Next to the bit
measurement below: if a loss weight does not reach the bits, price the bits directly. In
the rate term, the bits of latent cells (16x16) touched by a tiny or small box count
`rho` < 1; the log and every reported rate keep the true bits. Two runs at q3, detection
loss with gamma 0, settings of the second look, last.pth: rho 0.5 and 0.2. Control:
`v2_q3_task_g00` (same run, rho 1). Decision rule committed before the runs (f8842c6):
(a) tiny or small density above the control with the 95% interval above zero, AND (b)
mean(tiny, small) gain over the MSE val curve at equal bpp above 0.0185 + 0.010.

Val, YOLO11m (`results/coco/rate_weight_yolo11m.txt`, `bits_table_rate_weight_val.txt`):

| Run | bpp | AP all | gain tiny | gain small | (b) mean | tiny density change | small density change | rule |
|---|---|---|---|---|---|---|---|---|
| control, rho 1 | 0.222 | 0.477 | -0.001 | +0.038 | 0.0185 | — | — | — |
| rho 0.5 | 0.217 | 0.455 | -0.012 | +0.023 | 0.0055 | +0.04 [+0.01, +0.07] | +0.05 [+0.02, +0.07] | (a) yes, (b) no |
| rho 0.2 | 0.223 | 0.466 | -0.006 | +0.035 | 0.0145 | +0.02 [-0.01, +0.05] | +0.01 [-0.00, +0.03] | no, no |

**Reading.** Neither passes, so the test split is not used. The discount does move bits,
but very little: with rho 0.5 the density of tiny and small boxes rises by about 2% of its
value (2.57 to 2.61), and the stronger discount rho 0.2 moved even less, so at this size
the effect is within the run-to-run noise. AP did not follow; both runs are below the
control on all objects (medium in particular: +0.003 and +0.004 against +0.044 over the
MSE curve). Bits in the discounted cells are about 3.6% of the training crops' rate
(from `rate_w` against `bpp` in the logs), so even rho 0.2 lowers the loss's rate by
only 3%: too weak a pull for 6000 steps at lr 1e-5 to reshape where a pre-trained model
spends. Taken together with the size weight, three ways of telling the codec to favour
small objects (detection-loss weight, feature-loss weight, rate price) all leave its
allocation nearly where fine-tuning without them puts it. (The "extra bits" line of the
rho 0.2 pair has huge intervals because its total rate barely differs from the
control's; it carries no information.)

## 2026-11-16 — Where the bits go, per object size

**What** (`scripts/analysis/`, run with `run_where_bits.sh`). For every learned-codec
model, the bits of each latent position (the model's own estimate: 0.3169 bpp against
0.3173 coded, MSE q3 on val) are spread over its 16x16 pixels, and each pixel is given to
the smallest box that covers it. **Density** = bits per pixel inside a region / bits per
pixel of the image; 1.0 = the region gets its area's share. A tiny box is smaller than one
latent cell, so its density is that of the cells around it. Pure measurement, nothing
chosen, so both splits are shown. Intervals: paired image bootstrap, 200 draws, seed 0.
Full tables: `results/coco/bits_table_val.txt`, `bits_table_test.txt`.

Tiny and small objects cover 0.4% of the pixels (val; test 0.5%) and receive 0.8–1.0%
of the bits: about 2.2 to 2.8 times their area's share in every model.

**1. The size weight does not move bits.** Density change, gamma 1 minus gamma 0:

| Pair (val) | tiny | small | large |
|---|---|---|---|
| curve q3, best.pth | -0.02 [-0.04, +0.01] | -0.01 [-0.03, +0.01] | -0.01 [-0.01, -0.00] |
| second look, detection loss, last.pth | -0.00 [-0.03, +0.02] | -0.01 [-0.02, +0.01] | +0.00 [-0.00, +0.01] |
| second look, feature loss, last.pth | +0.02 [+0.01, +0.03] | +0.03 [+0.02, +0.04] | +0.00 [-0.00, +0.00] |

Test gives the same picture. The gamma 1 models spend 3–12% more bits in all (curve q3:
0.243 against 0.218 bpp), and of those extra bits 52–59% go to background and 33–38% to
large objects; tiny and small get 0.8–1.0%, the same share they already had of all bits.
Only the feature form moves anything, by about 1% of the density. This is the mechanism
behind the negative result: the weight does reach the loss (97% of tiny boxes get an
anchor, `scripts/train/assigned_share.py`) but it does not change where the codec puts
its bits.

**2. Fine-tuning itself does move bits a little.** Fine-tuned gamma 0 against MSE at q3:
tiny +0.16 [+0.06, +0.25], small +0.13 [+0.06, +0.21], background -0.03 (val; test +0.12,
+0.12, -0.02). About 6% more density on small objects; the main saving is that the
fine-tuned model spends fewer bits everywhere (0.218 against 0.317 bpp), 62% of the cut
from background.

**3. The extra bits of the high levels go where the area is.** From q4 to q6 (val):

| Model | extra bits to background | large | medium | small + tiny | tiny density change |
|---|---|---|---|---|---|
| fine-tuned gamma 0 | 61% | 32% | 4% | 0.6% | -0.22 [-0.34, -0.10] |
| MSE codec | 58% | 35% | 4% | 0.5% | -0.32 [-0.46, -0.19] |

The density of small objects falls as the rate rises, in both codecs: the extra bits are
pixel detail of the background and of large objects, which the detector does not need.
This fits the flat fine-tuned curve from q4 to q6 (AP_all 0.503 to 0.519 on test).

**Reading.** Small objects are cheap: doubling the bits of every tiny and small box would
cost about 1% of the rate. So the limit for small objects is not the budget, it is that
none of our losses tells the codec to spend there. A loss weight on the detector output
does not; a direct allocation would (the x265 ROI oracle of 2026-11-01, or a rate weight
per latent position from the boxes). Limit: the 16x16 cell blurs a tiny box with its
surroundings, so "more bits near a tiny box" is what is measured.

## 2026-11-15 (later) — q5 and q6 of the fine-tuned codec (test split)

**What and why** (`scripts/train/run_high_rates.sh`). The fine-tuned curve (gamma 0)
stopped at q4 (0.394 bpp, AP_all 0.503), below 90% of the uncompressed AP, so bpp@90% read
"never". Two more levels, q5 and q6, with exactly the settings of q1–q4 (lambda_t 0.2,
mse-scale 0.25, 6000 steps, `best.pth`). Gamma 0 only: gamma 1 was rejected twice. The
test split was viewed before for these models; nothing was tuned here.

Test split, both detectors (from `curves_*_vs_cheng2020_mse_test_highq.txt`):

| Fine-tuned gamma 0 | bpp | YOLO11m all | tiny | small | YOLO26m all | tiny | small |
|---|---|---|---|---|---|---|---|
| q4 | 0.394 | 0.503 | 0.176 | 0.340 | 0.521 | 0.205 | 0.340 |
| q5 | 0.541 | 0.505 | 0.179 | 0.371 | 0.542 | 0.223 | 0.364 |
| q6 | 0.730 | 0.519 | 0.198 | 0.392 | 0.550 | 0.227 | 0.390 |
| MSE q5 (for scale) | 0.830 | 0.537 | 0.205 | 0.396 | 0.559 | 0.215 | 0.406 |
| uncompressed | 5.165 | 0.566 | 0.210 | 0.469 | 0.585 | 0.202 | 0.438 |

BD-rate of fine-tuned gamma 0 over q1–q6 (%, 95% interval):

| Detector, anchor | all | tiny | small |
|---|---|---|---|
| YOLO11m vs MSE | -30.5 [-43.3, -14.9] | -10.5 [-58.8, +44.0] | -20.2 [-42.6, +1.5] |
| YOLO11m vs x265 | -49.6 [-61.2, -37.3] | -49.2 [-78.0, -20.2] | -48.2 [-62.1, -38.8] |
| YOLO26m vs MSE | -19.4 [-35.0, -6.3] | -14.6 [-40.8, +31.9] | -14.6 [-40.9, +7.1] |
| YOLO26m vs x265 | -40.6 [-50.4, -32.1] | -63.3 [-81.7, -26.4] | -24.7 [-52.2, -8.7] |

(q1–q4 only, 2026-11-03: YOLO11m -33.6 vs MSE, -53.6 vs x265; YOLO26m -17.8 and -38.5.)

bpp@90% (`fixed_points_*_test_highq.txt`):

| Detector | codec | all | tiny | small | medium | large |
|---|---|---|---|---|---|---|
| YOLO11m | cheng2020_mse | 0.634 | 0.590 | never | 0.505 | 0.289 |
| YOLO11m | fine-tuned gamma 0, q1–q6 | 0.626 | 0.663 | never | 0.248 | 0.182 |
| YOLO26m | cheng2020_mse | 0.582 | 0.275 | 0.748 | 0.619 | 0.259 |
| YOLO26m | fine-tuned gamma 0, q1–q6 | 0.425 | 0.293 | never | 0.357 | 0.240 |

**Reading.** The fine-tuned curve now reaches the 90% target on all objects, but with
YOLO11m at the same bpp as the MSE codec (0.626 against 0.634): q5 and q6 add rate
without much AP (q4 0.503, q5 0.505, q6 0.519), while the MSE curve rises to 0.547. The
saving of fine-tuning is a low-rate effect: large below about 0.4 bpp, gone near 0.7 bpp
(figure `figures/m2_curves.png`). On small objects neither learned codec reaches the
target with YOLO11m. With YOLO26m the fine-tuned codec still saves on all objects (0.425
against 0.582) but never reaches the target on small ones. The validation task loss no
longer falls from q4 to q6 (4.18, 4.20, 4.11) while the pixel error does (91, 67, 51),
so a fixed lambda_t for every level is the likely cause; this is a hypothesis, not tested.
Report: m2_progress.tex (tab:prelim, tab:fixed, fig:curves).

## 2026-11-15 — Second look at the size weight (val only), and the M2 additions

**Second look, decided on val** (`scripts/train/run_second_look.sh`). The test split was
used once for the Phase G models, so this round never touches it. Four runs at q3 on the
4800-image pool, all scored at `last.pth` (the first study picked gamma 1 at earlier
steps than gamma 0). Two loss forms, each with gamma 0 and 1: the detection loss, re-run
fairly, and a feature distance on the detector's stride-8 layer (P3) with `w(a)` inside
the boxes and 1 outside (`scripts/train/feature_loss.py`, `lambda_f = 80` from a rule set
before the runs: `lambda_f * F = lambda_t * task` on the MSE q3 model). Rule, written in
the script before the results: a weighted form goes to test curves only if its gain over
the MSE curve at equal bpp, averaged over AP_tiny and AP_small, beats its gamma 0 control.

YOLO11m, val, AP minus the MSE val curve (q1 to q5) at the same bpp:

| Loss | bpp | All | Tiny | Small | Large | mean(tiny, small) |
| --- | --- | --- | --- | --- | --- | --- |
| detection, gamma 0 | 0.222 | +0.037 | -0.001 | +0.038 | +0.011 | 0.0185 |
| detection, gamma 1 | 0.238 | +0.021 | +0.012 | +0.024 | +0.055 | 0.0180 |
| feature, gamma 0 | 0.365 | +0.043 | +0.026 | +0.024 | +0.052 | 0.0250 |
| feature, gamma 1 | 0.376 | +0.037 | +0.013 | +0.015 | +0.060 | 0.0140 |

**Neither passes.** Detection loss: a tie (0.0180 against 0.0185, far inside the noise of
one point on 100 images). Feature loss: the weight is worse (0.0140 against 0.0250). With
fair selection and in two loss forms, size weighting does not help small objects here; it
is reported as a negative result and the test split is not spent on it again. Before
this round, one explanation was tested and rejected: tiny boxes do get anchors from the
YOLO assigner (97% on original images, 92% on MSE-coded ones, `assigned_share.py`).
Observation only: the unweighted feature loss gains about as much as the detection loss.
The MSE val curve was extended with q4 and q5 for this table, because the feature runs
sit above q3 (0.317 bpp).

**JPEG against the learned codecs, test split, YOLO11m** (BD-rate %, 95% interval;
`results/coco/curves_yolo11m_vs_jpeg_test_m2.txt`):

| Codec vs JPEG | All | Tiny | Small |
| --- | --- | --- | --- |
| x265_crf | -58.6 [-64.5, -51.6] | -55.0 [-63.6, -45.2] | -52.4 [-60.8, -39.3] |
| MSE baseline | -64.5 [-71.2, -57.0] | -70.2 [-80.4, -62.5] | -63.5 [-72.7, -52.9] |
| fine-tuned, gamma 0 | -77.1 [-79.9, -73.6] | -82.4 [-88.8, -69.8] | -78.0 [-81.7, -69.7] |
| fine-tuned, gamma 1 | -76.8 [-78.8, -71.8] | -78.6 [-83.2, -72.8] | -74.6 [-78.4, -67.7] |

**The same against JPEG with YOLO26m**, not used in training
(`results/coco/curves_yolo26m_vs_jpeg_test_m2.txt`):

| Codec vs JPEG | All | Tiny | Small |
| --- | --- | --- | --- |
| x265_crf | -60.5 [-66.7, -57.3] | -58.8 [-73.5, -40.2] | -62.2 [-68.2, -53.9] |
| MSE baseline | -61.9 [-68.6, -56.6] | -70.2 [-78.8, -62.3] | -62.7 [-71.9, -54.1] |
| fine-tuned, gamma 0 | -69.6 [-74.4, -66.3] | -72.8 [-82.6, -64.6] | -72.4 [-82.8, -67.2] |
| fine-tuned, gamma 1 | -71.6 [-74.5, -68.4] | -73.3 [-81.6, -67.1] | -68.6 [-76.6, -62.9] |

The gain over JPEG shrinks with the detector the codec never saw (77.1% to 69.6% on all
objects), as it did against the MSE codec, but stays large. bpp@90% with YOLO26m:
`results/coco/fixed_points_yolo26m_test_m2.txt` (the fine-tuned curves again never reach
it on all or small objects).

**bpp at 90% of the uncompressed AP, test split, YOLO11m**
(`results/coco/fixed_points_yolo11m_test_m2.txt`): the fine-tuned curves (q1 to q4) never
reach 90% on all objects or on small ones, because q4 stops at AP 0.50; where they do
(medium 0.247, large 0.182 bpp for gamma 0) they need about half the bits of the MSE
codec (0.505, 0.289). Fine-tuning q5 and q6 is needed before this comparison is fair.

Figures for the M2 report: `scripts/report/` (curves committed; the qualitative COCO
crops are regenerated, not committed). On the three test images with the most tiny and
small boxes, at about the same rate, the fine-tuned codec finds no more of them than the
MSE codec (7, 10, 4 against 7, 12, 5), both find more than x265 (3, 5, 3), and the
uncompressed images give 12, 14, 9.

## 2026-11-03 — Phase G: learned codec, fine-tuned against the frozen detector

cheng2020-attn from CompressAI, real entropy coder, bits measured on the coded bytes.
Every number here is on the 100 test images, the only split a learned codec may be scored
on. Fine-tuned models: four levels (q1 to q4), 6000 steps, batch 2, crops of 256, trained
against YOLO11m on 4800 val2017 images outside the val and test splits
(`scripts/train/run_curves.sh`). `lambda_t = 0.2` and `mse-scale = 0.25` were chosen on the
val split. `gamma = 0` is the stock detection loss, `gamma = 1` the size-weighted one.

**yolo11m** (BD-rate %, negative saves bits, 95% interval)

| Comparison | All | Tiny | Small | Medium | Large |
| --- | --- | --- | --- | --- | --- |
| MSE baseline vs x265_crf | -28.0 [-42.2, -15.2] | -44.8 [-64.0, -28.8] | -33.9 [-49.7, -22.6] | -39.8 [-59.1, -23.6] | -31.6 [-49.2, +1.9] |
| Fine-tuned, gamma 0, vs x265_crf | -53.6 [-63.3, -46.0] | -74.1 [-77.9, -45.3] | -59.4 [-67.9, -46.5] | -62.2 [-74.0, -47.8] | -63.0 [-75.7, -43.0] |
| Fine-tuned, gamma 1, vs x265_crf | -53.2 [-61.0, -42.7] | -64.5 [-71.8, -45.9] | -53.7 [-61.0, -43.6] | -57.6 [-70.0, -42.1] | -52.4 [-61.2, -26.2] |
| Fine-tuned, gamma 0, vs MSE baseline | -33.6 [-45.8, -17.7] | -44.1 [-60.3, -3.9] | -22.6 [-46.4, +3.6] | -35.5 [-53.1, -14.0] | -37.0 [-64.2, -13.7] |
| Fine-tuned, gamma 1, vs MSE baseline | -33.3 [-40.1, -16.9] | -28.9 [-40.7, +0.8] | -14.9 [-35.5, +12.1] | -27.4 [-48.4, -0.2] | -19.1 [-48.4, +13.4] |
| Gamma 1 vs gamma 0 | +1.0 [-4.1, +17.5] | +31.2 [-20.1, +49.7] | +11.5 [-4.8, +37.5] | +13.5 [-4.5, +28.2] | +25.1 [+6.8, +66.6] |

**yolo26m** (BD-rate %, negative saves bits, 95% interval)

| Comparison | All | Tiny | Small | Medium | Large |
| --- | --- | --- | --- | --- | --- |
| MSE baseline vs x265_crf | -26.7 [-39.5, -9.2] | -51.6 [-69.0, -14.4] | -14.6 [-35.1, -1.8] | -36.7 [-58.3, -16.4] | -18.8 [-54.0, +21.9] |
| Fine-tuned, gamma 0, vs x265_crf | -38.5 [-48.9, -28.4] | -61.5 [-81.5, -19.3] | -32.7 [-59.9, -19.3] | -49.3 [-78.1, -34.7] | -23.7 [-63.1, +4.7] |
| Fine-tuned, gamma 1, vs x265_crf | -38.8 [-47.1, -25.4] | -48.4 [-64.8, -20.4] | -23.7 [-47.4, -14.7] | -45.5 [-73.3, -30.1] | -12.9 [-40.6, +7.9] |
| Fine-tuned, gamma 0, vs MSE baseline | -17.8 [-34.7, -0.4] | -3.6 [-40.5, +29.8] | -19.1 [-52.3, +6.1] | -27.2 [-56.6, +6.8] | -16.8 [-54.9, +35.0] |
| Fine-tuned, gamma 1, vs MSE baseline | -19.0 [-31.5, -7.0] | -13.0 [-34.7, +18.9] | -10.8 [-35.1, +11.8] | -23.2 [-50.3, +8.1] | -13.4 [-42.5, +32.0] |
| Gamma 1 vs gamma 0 | -5.6 [-14.8, +13.1] | -8.8 [-28.8, +27.2] | +18.5 [-6.2, +68.3] | +0.3 [-27.8, +56.1] | +1.5 [-17.4, +44.4] |

**Answer to the project's question.** At equal detection accuracy with YOLO11m, the codec
fine-tuned with the stock loss spends 33.6% fewer bits than the same codec trained for
pixels (interval 17.7 to 45.8), and 53.6% fewer than x265. YOLO26m, which was not used in
training, confirms the direction: 17.8% (0.4 to 34.7) against the pixel model, 38.5%
against x265. The gain shrinks but stays when the judge changes.

**Size weighting did not help.** Gamma 1 is not better than gamma 0 on any size bin that
matters. On tiny and small objects with YOLO11m the point estimate is worse (+31.2%,
+11.5%), though both intervals cross zero; on large objects it is significantly worse
(+25.1, interval +6.8 to +66.6). YOLO26m gives no clear direction. The hypothesis that
this weight saves bits for small objects is not supported by this experiment.

Limits of that conclusion, not excuses for it:
- 100 test images, so the size-bin intervals are wide.
- Model selection differs: gamma 1 was picked at steps 2000 to 3500, gamma 0 at 1500 to
  6000, and rate was still falling, so gamma 1 may sit at a higher rate than it would if
  trained to the same point. `best.pth` is the only checkpoint kept.
- Both variants already crop near small objects half of the time, which may do part of the
  weight's job.
- The curves stop at AP_all 0.50 (q4, about 0.4 bpp), so the savings say nothing about the
  high-accuracy end, where x265 reaches 0.56.
- The oracle x265 keeps its lead on small objects (-77.9% at d10-b10) because it is given
  the true boxes; it is a ceiling, not a competitor.

The test split has now been used for these models. A later change chosen by looking at
it would be biased: further tuning must be decided on val and reported as a second look.

Detail: `results/coco/curves_*_test_task.txt`, `results/coco/curves_*_vs_task_g00_test.txt`,
baseline with the oracle in `results/coco/curves_*_test_learned.txt`.

Tuning, val split, q3, one point each: `lambda_t` alone gave no clear change
(`results/coco/sweep_lambda_t_yolo11m.txt`); `mse-scale 0.25` gave 20.1% fewer bits (0.258 vs 0.323 bpp) at
AP_all 0.465 vs 0.489 (`results/coco/sweep_pool_yolo11m.txt`). A first reading of the task
term as overfitting on 300 images was not supported: its train/val gap is about as large
as its noise on 100 crops. Validation now uses 4 crops per image.

## 2026-11-02 — Second detector: YOLO26m on the same decoded COCO images

No image was re-encoded: `scripts/coco/run_yolo26m.sh` runs YOLO26m (`weights/yolo26m.pt`,
input 640) over the decoded images of every codec, so both detectors judge the same
pixels and only the judge changes. Reference AP here is YOLO26m's own.

### Detectors on uncompressed COCO val500 (`scripts/coco/detector_table.py`)

| Detector | Input | all | tiny | small | coco_small | medium | large |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolo11s | 640 | 0.468 | 0.182 | 0.362 | 0.286 | 0.538 | 0.666 |
| yolo11s | 1280 | 0.411 | 0.289 | 0.421 | 0.361 | 0.524 | 0.458 |
| yolo26s | 640 | 0.502 | 0.225 | 0.390 | 0.311 | 0.561 | 0.712 |
| yolo26s | 1280 | 0.391 | 0.304 | 0.436 | 0.379 | 0.541 | 0.352 |
| yolo11m | 640 | 0.521 | 0.247 | 0.427 | 0.338 | 0.601 | 0.722 |
| yolo11m | 1280 | 0.436 | 0.343 | 0.458 | 0.402 | 0.562 | 0.477 |
| yolo26m | 640 | 0.538 | 0.265 | 0.433 | 0.353 | 0.595 | 0.735 |
| yolo26m | 1280 | 0.382 | 0.359 | 0.462 | 0.408 | 0.551 | 0.325 |

One measurement of each, no intervals. COCO objects are scored at the original size, so
1280 helps tiny objects and hurts large ones for every model.

### YOLO26m minus YOLO11m at input 640 (`scripts/coco/detector_difference.py`)

| Bin | a | b | b - a | 95% CI | P(b better) |
| --- | --- | --- | --- | --- | --- |
| all | 0.521 | 0.538 | +0.017 | [+0.002, +0.029] | 0.99 |
| tiny | 0.247 | 0.265 | +0.018 | [-0.017, +0.062] | 0.90 |
| small | 0.427 | 0.433 | +0.007 | [-0.021, +0.030] | 0.73 |
| coco_small | 0.338 | 0.353 | +0.015 | [-0.010, +0.037] | 0.90 |
| medium | 0.601 | 0.595 | -0.006 | [-0.023, +0.023] | 0.48 |
| large | 0.722 | 0.735 | +0.013 | [-0.007, +0.042] | 0.88 |

### Oracle ROI judged by YOLO26m, all 500 images

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-val500-d10-b10-tiny-small | all | -11.1% | [-17.0, -1.4] | 0.26-0.51 | 0.53 / 0.51 |
| x265_crf_roi-val500-d10-b10-tiny-small | tiny | -68.5% | [-76.8, -60.7] | 0.11-0.26 | 0.27 / 0.26 |
| x265_crf_roi-val500-d10-b10-tiny-small | small | -80.9% | [-83.8, -75.0] | 0.22-0.43 | 0.43 / 0.43 |
| x265_crf_roi-val500-d10-b10-tiny-small | medium | +16.3% | [+4.0, +28.4] | 0.28-0.54 | 0.58 / 0.54 |
| x265_crf_roi-val500-d10-b10-tiny-small | large | +25.0% | [+15.9, +48.4] | 0.44-0.72 | 0.74 / 0.72 |
| x265_crf_roi-val500-d6-b0-tiny-small | all | -12.8% | [-16.6, -7.1] | 0.31-0.53 | 0.53 / 0.54 |
| x265_crf_roi-val500-d6-b0-tiny-small | tiny | -34.5% | [-52.4, -25.6] | 0.13-0.27 | 0.27 / 0.27 |
| x265_crf_roi-val500-d6-b0-tiny-small | small | -39.6% | [-48.7, -32.4] | 0.27-0.43 | 0.43 / 0.43 |
| x265_crf_roi-val500-d6-b0-tiny-small | medium | -5.2% | [-8.0, +4.2] | 0.30-0.58 | 0.58 / 0.59 |
| x265_crf_roi-val500-d6-b0-tiny-small | large | +5.8% | [-2.2, +11.7] | 0.45-0.74 | 0.74 / 0.74 |
| x265_crf_roi-val500-d6-b6-tiny-small | all | -13.2% | [-18.4, -5.3] | 0.26-0.53 | 0.53 / 0.53 |
| x265_crf_roi-val500-d6-b6-tiny-small | tiny | -48.2% | [-63.0, -39.7] | 0.08-0.27 | 0.27 / 0.27 |
| x265_crf_roi-val500-d6-b6-tiny-small | small | -67.8% | [-72.6, -59.5] | 0.20-0.43 | 0.43 / 0.43 |
| x265_crf_roi-val500-d6-b6-tiny-small | medium | +2.1% | [-5.3, +15.6] | 0.28-0.57 | 0.58 / 0.57 |
| x265_crf_roi-val500-d6-b6-tiny-small | large | +10.5% | [+1.5, +29.2] | 0.44-0.73 | 0.74 / 0.73 | 

| Codec | bpp for 90% ref AP, tiny | bpp for 90% ref AP, small | bpp for 90% ref AP, medium | bpp for 90% ref AP, large | bpp for 90% ref AP, all |
| --- | --- | --- | --- | --- | --- |
| x265_crf | 0.853 | 0.843 | 0.816 | 0.348 | 0.665 |
| x265_crf_roi-val500-d10-b10-tiny-small | 0.211 | 0.118 | 0.916 | 0.426 | 0.554 |
| x265_crf_roi-val500-d6-b0-tiny-small | 0.567 | 0.536 | 0.886 | 0.379 | 0.553 |
| x265_crf_roi-val500-d6-b6-tiny-small | 0.381 | 0.252 | 0.879 | 0.376 | 0.552 |

### Oracle ROI judged by YOLO26m, test split (100 images)

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-val500-d10-b10-tiny-small | all | -10.9% | [-26.5, +10.7] | 0.27-0.57 | 0.58 / 0.57 |
| x265_crf_roi-val500-d10-b10-tiny-small | tiny | -82.5% | [-91.4, -51.0] | 0.13-0.22 | 0.22 / 0.24 |
| x265_crf_roi-val500-d10-b10-tiny-small | small | -80.6% | [-85.5, -74.0] | 0.22-0.43 | 0.43 / 0.43 |
| x265_crf_roi-val500-d10-b10-tiny-small | medium | -1.0% | [-16.6, +21.7] | 0.32-0.65 | 0.66 / 0.65 |
| x265_crf_roi-val500-d10-b10-tiny-small | large | +52.1% | [+22.0, +78.5] | 0.40-0.75 | 0.78 / 0.75 |
| x265_crf_roi-val500-d6-b0-tiny-small | all | -20.3% | [-23.9, -3.3] | 0.30-0.58 | 0.58 / 0.58 |
| x265_crf_roi-val500-d6-b0-tiny-small | tiny | -73.6% | [-78.4, -17.1] | 0.15-0.21 | 0.22 / 0.21 |
| x265_crf_roi-val500-d6-b0-tiny-small | small | -42.0% | [-51.1, -25.0] | 0.25-0.42 | 0.43 / 0.42 |
| x265_crf_roi-val500-d6-b0-tiny-small | medium | -8.2% | [-14.6, +3.9] | 0.34-0.66 | 0.66 / 0.68 |
| x265_crf_roi-val500-d6-b0-tiny-small | large | +9.6% | [-8.6, +28.4] | 0.41-0.78 | 0.78 / 0.78 |
| x265_crf_roi-val500-d6-b6-tiny-small | all | -18.9% | [-29.9, -5.7] | 0.27-0.57 | 0.58 / 0.57 |
| x265_crf_roi-val500-d6-b6-tiny-small | tiny | -71.0% | [-79.0, -37.3] | 0.07-0.22 | 0.22 / 0.23 |
| x265_crf_roi-val500-d6-b6-tiny-small | small | -65.9% | [-74.5, -56.4] | 0.19-0.43 | 0.43 / 0.44 |
| x265_crf_roi-val500-d6-b6-tiny-small | medium | -6.4% | [-14.0, +9.7] | 0.32-0.65 | 0.66 / 0.65 |
| x265_crf_roi-val500-d6-b6-tiny-small | large | +26.7% | [+0.4, +52.9] | 0.40-0.75 | 0.78 / 0.75 | 

| Codec | bpp for 90% ref AP, tiny | bpp for 90% ref AP, small | bpp for 90% ref AP, medium | bpp for 90% ref AP, large | bpp for 90% ref AP, all |
| --- | --- | --- | --- | --- | --- |
| x265_crf | 0.755 | 0.890 | 0.955 | 0.288 | 0.772 |
| x265_crf_roi-val500-d10-b10-tiny-small | 0.130 | 0.165 | 0.629 | 0.485 | 0.524 |
| x265_crf_roi-val500-d6-b0-tiny-small | 0.209 | 0.445 | 0.726 | 0.349 | 0.487 |
| x265_crf_roi-val500-d6-b6-tiny-small | 0.159 | 0.274 | 0.715 | 0.385 | 0.515 |

### Oracle ROI judged by YOLO26m, the 265 images holding a tiny or small object

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-val500-d10-b10-tiny-small | all | -11.7% | [-22.6, -5.6] | 0.22-0.47 | 0.49 / 0.47 |
| x265_crf_roi-val500-d10-b10-tiny-small | tiny | -61.1% | [-71.9, -51.0] | 0.11-0.26 | 0.27 / 0.26 |
| x265_crf_roi-val500-d10-b10-tiny-small | small | -73.5% | [-77.5, -67.3] | 0.22-0.44 | 0.45 / 0.44 |
| x265_crf_roi-val500-d10-b10-tiny-small | medium | +28.4% | [+11.5, +44.1] | 0.27-0.53 | 0.55 / 0.53 |
| x265_crf_roi-val500-d10-b10-tiny-small | large | +43.5% | [+25.4, +66.3] | 0.45-0.70 | 0.72 / 0.70 |
| x265_crf_roi-val500-d6-b0-tiny-small | all | -16.6% | [-22.8, -10.7] | 0.29-0.49 | 0.49 / 0.49 |
| x265_crf_roi-val500-d6-b0-tiny-small | tiny | -31.8% | [-48.5, -24.6] | 0.13-0.27 | 0.27 / 0.28 |
| x265_crf_roi-val500-d6-b0-tiny-small | small | -34.6% | [-45.2, -28.1] | 0.27-0.44 | 0.45 / 0.44 |
| x265_crf_roi-val500-d6-b0-tiny-small | medium | -1.5% | [-9.1, +8.8] | 0.31-0.55 | 0.55 / 0.57 |
| x265_crf_roi-val500-d6-b0-tiny-small | large | +14.4% | [-5.8, +31.4] | 0.50-0.72 | 0.72 / 0.72 |
| x265_crf_roi-val500-d6-b6-tiny-small | all | -16.6% | [-28.6, -10.3] | 0.22-0.49 | 0.49 / 0.49 |
| x265_crf_roi-val500-d6-b6-tiny-small | tiny | -42.8% | [-58.7, -37.3] | 0.08-0.27 | 0.27 / 0.27 |
| x265_crf_roi-val500-d6-b6-tiny-small | small | -61.1% | [-67.1, -53.4] | 0.20-0.44 | 0.45 / 0.44 |
| x265_crf_roi-val500-d6-b6-tiny-small | medium | +11.2% | [+0.9, +23.0] | 0.27-0.55 | 0.55 / 0.55 |
| x265_crf_roi-val500-d6-b6-tiny-small | large | +19.9% | [+6.2, +39.3] | 0.45-0.71 | 0.72 / 0.71 | 

| Codec | bpp for 90% ref AP, tiny | bpp for 90% ref AP, small | bpp for 90% ref AP, medium | bpp for 90% ref AP, large | bpp for 90% ref AP, all |
| --- | --- | --- | --- | --- | --- |
| x265_crf | 0.951 | 0.890 | 0.886 | 0.289 | 0.816 |
| x265_crf_roi-val500-d10-b10-tiny-small | 0.281 | 0.177 | 0.968 | 0.355 | 0.733 |
| x265_crf_roi-val500-d6-b0-tiny-small | 0.663 | 0.626 | 0.980 | 0.351 | 0.675 |
| x265_crf_roi-val500-d6-b6-tiny-small | 0.479 | 0.371 | 0.917 | 0.333 | 0.729 |

### Baselines judged by YOLO26m (`fixed_points.py`)

```
target = 90% of reference AP: all 0.484, tiny 0.238, small 0.390, medium 0.536, large 0.661

bpp@90%
codec                            all    tiny   small  medium   large
jpeg                           1.079   2.160   1.346   1.043   0.817
jpeg_444                       1.208   2.471   1.801   1.197   1.035
jpeg_s25-lanczos-uplanczos     never   never   never   never   never
jpeg_s50-lanczos-uplanczos     never   never   never   never   0.588
jpeg_s75-lanczos-uplanczos     1.090   never   1.295   0.841   0.568
x265                           0.696   1.224   0.725   0.806   0.422
x265_444                       0.697   1.020   0.850   0.669   0.491
x265_crf                       0.665   0.853   0.843   0.816   0.348
x265_s50-lanczos-uplanczos     never   never   never   never   0.350

AP@0.30 bpp
codec                            all    tiny   small  medium   large
jpeg                           0.094   0.018   0.059   0.120   0.166
jpeg_444                           -       -       -       -       -
jpeg_s25-lanczos-uplanczos         -       -       -       -       -
jpeg_s50-lanczos-uplanczos     0.325   0.041   0.178   0.362   0.570
jpeg_s75-lanczos-uplanczos     0.264   0.041   0.148   0.315   0.436
x265                           0.412   0.173   0.294   0.450   0.629
x265_444                       0.399   0.158   0.273   0.435   0.608
x265_crf                       0.421   0.180   0.299   0.452   0.642
x265_s50-lanczos-uplanczos     0.399   0.080   0.235   0.446   0.645
```

Full BD-rate table: `results/coco/curves_yolo26m.txt`.

### What this says

1. **YOLO26m is slightly better overall, and its small-object advantage is not shown.**
   AP_all rises by 0.017 and that interval excludes zero. The intervals for tiny and
   small include zero. Claims about small objects in the model's release notes are not
   confirmed by this subset.
2. **The oracle gain holds with a second judge.** The gate of 10% on AP_tiny passes on
   every setting and study. The gain does not depend on one detector.
3. **Tiny gains look lower with YOLO26m on all images and on the target images** (for
   `d6-b6` on all images, -48.2% against -65.6%), with overlapping intervals. Small
   gains are nearly the same. Test-split tiny intervals are very wide, as low as -17.1.
4. **Decision: YOLO11m stays the frozen detector of the proposal, YOLO26m is the
   second-detector check.** The difference is small, a switch would bring no measured
   small-object benefit, and the proposal's numbers rest on YOLO11m. This is cheap to
   reverse, since all the YOLO26m tables exist.

## 2026-11-02 — Site videos: predicted boxes, frame by frame and as a real video stream

Boxes come from a light detector at the encoder, never from the labels, and the judge is
a different model: the frozen detector scores the decoded frames against pseudo-labels.
All 363 evaluated frames are used, not only target frames. These results stay with the
team until the instructor gives an opinion; they are not the course protocol.

- **Frame by frame:** x265 intra, boxes from YOLO11s on the same frame.
- **Video:** `x265_video.py`, closed one-second chunks with motion prediction, boxes from
  YOLO26s on the first frame of the chunk, half a GOP old at the evaluated frame. A
  sampled frame is charged its share of its whole chunk.

### Persons as video (frozen YOLO11m, pseudo-labels)

| Codec | Bin | BD-rate vs x265v_crf | 95% CI | AP range used | Best AP x265v_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | all | -42.7% | [-47.3, -35.7] | 0.72-0.93 | 0.93 / 0.95 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | small | -52.4% | [-57.4, -45.0] | 0.69-0.91 | 0.91 / 0.95 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | medium | -47.9% | [-51.8, -42.9] | 0.67-0.92 | 0.92 / 0.95 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | large | -4.7% | [-14.9, +7.8] | 0.83-0.97 | 0.97 / 0.98 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | all | -54.9% | [-62.5, -44.8] | 0.61-0.93 | 0.93 / 0.94 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | small | -69.5% | [-73.3, -63.3] | 0.66-0.91 | 0.91 / 0.94 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | medium | -64.7% | [-69.6, -58.0] | 0.65-0.92 | 0.92 / 0.93 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | large | -1.8% | [-11.3, +15.1] | 0.81-0.96 | 0.97 / 0.96 | 

| Codec | bpp for 90% ref AP, small | bpp for 90% ref AP, medium | bpp for 90% ref AP, large | bpp for 90% ref AP, all |
| --- | --- | --- | --- | --- |
| x265v_crf | 0.130 | 0.109 | 0.018 | 0.091 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | 0.073 | 0.068 | 0.018 | 0.057 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | 0.039 | 0.042 | 0.021 | 0.035 |

### Helmets as video (hardhat class of `coverall.pt`, pseudo-labels)

| Codec | Bin | BD-rate vs x265v_crf | 95% CI | AP range used | Best AP x265v_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | all | -30.2% | [-36.0, -21.6] | 0.62-0.91 | 0.91 / 0.95 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | tiny | -40.3% | [-45.0, -35.0] | 0.54-0.86 | 0.86 / 0.92 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | small | +0.4% | [-22.5, +21.7] | 0.55-0.96 | 0.96 / 0.96 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | medium | +12.7% | [+5.8, +30.3] | 0.81-0.99 | 0.99 / 0.99 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | all | -33.1% | [-43.9, -18.1] | 0.53-0.90 | 0.91 / 0.90 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | tiny | -50.8% | [-58.2, -42.9] | 0.43-0.86 | 0.86 / 0.86 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | small | +11.6% | [-17.0, +45.1] | 0.53-0.92 | 0.96 / 0.92 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | medium | +31.3% | [+18.1, +51.2] | 0.81-0.97 | 0.99 / 0.97 | 

| Codec | bpp for 90% ref AP, tiny | bpp for 90% ref AP, small | bpp for 90% ref AP, medium | bpp for 90% ref AP, all |
| --- | --- | --- | --- | --- |
| x265v_crf | never | 0.059 | 0.016 | 0.117 |
| x265v_crf_roi-yolo26s_640-d6-b0-tiny-small-medium | 0.143 | 0.054 | 0.018 | 0.098 |
| x265v_crf_roi-yolo26s_640-d6-b6-tiny-small-medium | never | 0.058 | 0.021 | 0.073 |

### Persons frame by frame

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | all | -68.4% | [-76.5, -55.7] | 0.59-0.97 | 0.97 / 0.97 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | small | -84.9% | [-86.7, -80.9] | 0.72-0.96 | 0.96 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | medium | -81.3% | [-84.0, -77.0] | 0.73-0.98 | 0.98 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | large | +7.9% | [-4.4, +19.6] | 0.71-0.97 | 0.99 / 0.97 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | all | -39.8% | [-44.2, -33.0] | 0.68-0.97 | 0.97 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | small | -44.6% | [-47.9, -38.9] | 0.64-0.96 | 0.96 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | medium | -44.6% | [-49.0, -39.6] | 0.69-0.98 | 0.98 / 0.99 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | large | -2.8% | [-10.8, +2.1] | 0.73-0.99 | 0.99 / 0.99 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | all | -60.2% | [-66.0, -51.6] | 0.52-0.97 | 0.97 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | small | -71.3% | [-74.6, -66.6] | 0.62-0.96 | 0.96 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | medium | -69.3% | [-72.2, -65.3] | 0.64-0.98 | 0.98 / 0.99 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | large | -1.5% | [-10.9, +9.0] | 0.71-0.98 | 0.99 / 0.98 | 

| Codec | bpp for 90% ref AP, small | bpp for 90% ref AP, medium | bpp for 90% ref AP, large | bpp for 90% ref AP, all |
| --- | --- | --- | --- | --- |
| x265_crf | 0.907 | 0.680 | 0.236 | 0.610 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | 0.164 | 0.143 | 0.254 | 0.188 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | 0.558 | 0.385 | 0.226 | 0.394 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | 0.344 | 0.239 | 0.227 | 0.265 |

### Helmets frame by frame

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | all | -57.4% | [-68.6, -43.4] | 0.55-0.98 | 0.98 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | tiny | -77.0% | [-79.6, -73.7] | 0.61-0.97 | 0.97 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | small | -17.1% | [-45.1, -2.4] | 0.64-0.98 | 1.00 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | medium | +22.1% | [+12.0, +33.9] | 0.84-0.99 | 1.00 / 0.99 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | all | -32.5% | [-36.4, -27.9] | 0.69-0.98 | 0.98 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | tiny | -39.1% | [-42.2, -36.1] | 0.62-0.97 | 0.97 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | small | -13.1% | [-25.1, -1.3] | 0.70-1.00 | 1.00 / 1.00 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | medium | +1.7% | [-2.8, +5.1] | 0.84-1.00 | 1.00 / 1.00 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | all | -50.0% | [-57.7, -40.5] | 0.55-0.98 | 0.98 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | tiny | -63.8% | [-66.3, -60.8] | 0.55-0.97 | 0.97 / 0.98 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | small | -25.3% | [-44.5, -9.2] | 0.64-0.99 | 1.00 / 0.99 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | medium | +11.8% | [+0.7, +18.0] | 0.84-1.00 | 1.00 / 1.00 | 

| Codec | bpp for 90% ref AP, tiny | bpp for 90% ref AP, small | bpp for 90% ref AP, medium | bpp for 90% ref AP, all |
| --- | --- | --- | --- | --- |
| x265_crf | 0.784 | 0.367 | 0.165 | 0.541 |
| x265_crf_roi-boxes_yolo11s_640-d10-b10-tiny-small-medium | 0.201 | 0.268 | 0.195 | 0.226 |
| x265_crf_roi-boxes_yolo11s_640-d6-b0-tiny-small-medium | 0.506 | 0.324 | 0.169 | 0.388 |
| x265_crf_roi-boxes_yolo11s_640-d6-b6-tiny-small-medium | 0.325 | 0.266 | 0.166 | 0.278 |

### How many labelled objects lie inside a protected box (`scripts/real/box_coverage.py`)

Persons:

| Object size | Objects | In a chunk box | In a same-frame box |
| --- | --- | --- | --- |
| large | 192 | 8.9% | 3.1% |
| medium | 408 | 91.9% | 96.1% |
| small | 207 | 98.6% | 98.1% |

Helmets:

| Object size | Objects | In a chunk box | In a same-frame box |
| --- | --- | --- | --- |
| medium | 112 | 2.7% | 0.9% |
| small | 38 | 21.1% | 26.3% |
| tiny | 318 | 90.3% | 95.6% |

### What this says

1. **Predicted boxes keep most of the oracle's gain on the site videos.** As video,
   persons save 42.7% (`d6-b0`) to 54.9% (`d6-b6`) on AP_all, and all intervals exclude
   zero. Reaching 90% of the reference AP_all costs 0.035 bpp with `d6-b6` against
   0.091 bpp plain.
2. **Video rates are real rates.** These runs sit at 0.004-0.16 bpp, around the source
   clips' own rate of about 0.08 bpp, unlike the intra study at 0.04-1.5 bpp.
3. **Helmets gain only where the protected boxes reach them.** Tiny helmets save
   40.3-50.8% as video, and 90.3% of them lie in a box. Small and medium helmets get no
   gain or lose (+12.7% to +31.3% on medium), and only 21.1% and 2.7% lie in a box. They
   are helmets of near workers, whose large person boxes the encoder leaves out.
4. **Large persons are not measurably hurt.** Every large-person interval, in the video
   and frame studies, includes zero.

### Limits

- The labels are pseudo-labels from the frozen detector on source clips that WhatsApp
  had already compressed, so AP measures agreement with those frames, not true presence.
- The helmet model is weak: 126 of 363 frames have no confident helmet. Small helmets
  number 38, medium 112, so those bins are noisy.
- Seven clips only; the bootstrap resamples 10-second groups and cannot show how a new
  site behaves. Seven of the 363 frames are intra frames (frame 0 of each clip).
- Encoder speed was not measured as a live system: each chunk is one x265 run and the
  detector's own time is excluded. x265 has no GPU path here.

## 2026-11-01 — Phase C: oracle ROI, the ceiling of a size-aware bit allocation

Method: x265 intra in CRF mode (AQ on, `addroi` is ignored at constant QP). Every
ground-truth box of the chosen bins, grown by 8 pixels, gets QP minus `d`; the rest of
the image gets QP plus `b`. The anchor is plain `x265_crf` at the same CRF values. The
QP offsets travel in the HEVC stream, so all bits are counted and the decoder needs no
side information. The encoder does know the true boxes, which no real system does:
this is a ceiling, not a codec. Plan gate: more than 10% gain in AP_tiny on human labels.

### COCO val500, human labels, all 500 images (`report_tables.py`)

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-val500-d10-b10-tiny-small | tiny | -77.4% | [-80.4, -71.3] | 0.09-0.24 | 0.25 / 0.24 |
| x265_crf_roi-val500-d10-b10-tiny-small | small | -80.1% | [-83.7, -74.2] | 0.22-0.42 | 0.42 / 0.42 |
| x265_crf_roi-val500-d10-b10-tiny-small | medium | +23.5% | [+14.4, +41.6] | 0.29-0.54 | 0.57 / 0.54 |
| x265_crf_roi-val500-d10-b10-tiny-small | large | +30.8% | [+16.9, +49.4] | 0.41-0.70 | 0.72 / 0.70 |
| x265_crf_roi-val500-d6-b0-tiny-small | tiny | -40.2% | [-52.4, -28.8] | 0.11-0.24 | 0.25 / 0.24 |
| x265_crf_roi-val500-d6-b0-tiny-small | small | -42.7% | [-50.8, -32.2] | 0.26-0.42 | 0.42 / 0.42 |
| x265_crf_roi-val500-d6-b0-tiny-small | medium | +0.6% | [-7.0, +6.8] | 0.31-0.57 | 0.57 / 0.58 |
| x265_crf_roi-val500-d6-b0-tiny-small | large | +3.5% | [-1.4, +8.0] | 0.42-0.72 | 0.72 / 0.72 |
| x265_crf_roi-val500-d6-b6-tiny-small | tiny | -65.6% | [-71.5, -57.2] | 0.07-0.24 | 0.25 / 0.24 |
| x265_crf_roi-val500-d6-b6-tiny-small | small | -69.3% | [-73.4, -62.2] | 0.21-0.42 | 0.42 / 0.43 |
| x265_crf_roi-val500-d6-b6-tiny-small | medium | +8.4% | [-3.3, +18.3] | 0.29-0.56 | 0.57 / 0.56 |
| x265_crf_roi-val500-d6-b6-tiny-small | large | +14.9% | [+4.9, +30.9] | 0.41-0.70 | 0.72 / 0.70 |

| Codec | bpp for 90% ref AP, tiny | small | medium | large |
| --- | --- | --- | --- | --- |
| x265_crf | 1.177 | 0.748 | 0.848 | 0.394 |
| x265_crf_roi-val500-d10-b10-tiny-small | 0.243 | 0.186 | 0.966 | 0.477 |
| x265_crf_roi-val500-d6-b0-tiny-small | 0.777 | 0.572 | 0.881 | 0.417 |
| x265_crf_roi-val500-d6-b6-tiny-small | 0.470 | 0.433 | 0.981 | 0.448 |

### COCO val500, test split only (100 images)

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-val500-d10-b10-tiny-small | tiny | -76.5% | [-85.1, -63.2] | 0.10-0.22 | 0.22 / 0.23 |
| x265_crf_roi-val500-d10-b10-tiny-small | small | -77.9% | [-84.9, -73.9] | 0.20-0.46 | 0.47 / 0.46 |
| x265_crf_roi-val500-d10-b10-tiny-small | medium | +13.6% | [-0.9, +31.2] | 0.34-0.62 | 0.65 / 0.62 |
| x265_crf_roi-val500-d10-b10-tiny-small | large | +41.4% | [+22.2, +69.0] | 0.40-0.71 | 0.74 / 0.71 |
| x265_crf_roi-val500-d6-b0-tiny-small | tiny | -50.3% | [-58.3, -35.9] | 0.07-0.22 | 0.22 / 0.24 |
| x265_crf_roi-val500-d6-b0-tiny-small | small | -41.1% | [-51.5, -28.8] | 0.23-0.47 | 0.47 / 0.47 |
| x265_crf_roi-val500-d6-b0-tiny-small | medium | -5.9% | [-13.5, +6.2] | 0.38-0.65 | 0.65 / 0.65 |
| x265_crf_roi-val500-d6-b0-tiny-small | large | +12.3% | [-5.6, +25.6] | 0.40-0.74 | 0.74 / 0.74 |
| x265_crf_roi-val500-d6-b6-tiny-small | tiny | -69.7% | [-75.5, -57.0] | 0.04-0.22 | 0.22 / 0.23 |
| x265_crf_roi-val500-d6-b6-tiny-small | small | -72.6% | [-77.8, -65.8] | 0.20-0.46 | 0.47 / 0.46 |
| x265_crf_roi-val500-d6-b6-tiny-small | medium | +9.6% | [-4.6, +26.3] | 0.34-0.64 | 0.65 / 0.64 |
| x265_crf_roi-val500-d6-b6-tiny-small | large | +20.3% | [-3.5, +39.8] | 0.40-0.74 | 0.74 / 0.74 |

### Real frames, only frames holding a target object (pseudo-labels)

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-hardhat-d10-b10-tiny-small | tiny | -74.6% | [-76.4, -71.9] | 0.43-0.97 | 0.97 / 0.97 |
| x265_crf_roi-hardhat-d10-b10-tiny-small | small | -71.9% | [-76.8, -66.5] | 0.64-0.99 | 1.00 / 0.99 |
| x265_crf_roi-hardhat-d6-b0-tiny-small | tiny | -38.2% | [-40.5, -35.6] | 0.60-0.97 | 0.97 / 0.98 |
| x265_crf_roi-hardhat-d6-b0-tiny-small | small | -45.9% | [-48.7, -39.2] | 0.78-1.00 | 1.00 / 1.00 |
| x265_crf_roi-hardhat-d6-b6-tiny-small | tiny | -62.0% | [-64.1, -58.4] | 0.42-0.97 | 0.97 / 0.98 |
| x265_crf_roi-hardhat-d6-b6-tiny-small | small | -64.9% | [-69.5, -58.7] | 0.64-1.00 | 1.00 / 1.00 |
| x265_crf_roi-yolo11m_person-d6-b0-small | small | -45.8% | [-49.5, -41.7] | 0.63-0.96 | 0.96 / 0.98 |
| x265_crf_roi-yolo11m_person-d6-b6-small | small | -69.8% | [-72.4, -67.0] | 0.56-0.96 | 0.96 / 0.98 |

### COCO val500, only the 265 images holding a tiny or small object

Why: an image without target objects saves bits under `b > 0` and costs no AP_tiny, so
the all-image numbers mix "protect the objects" with "spend less on images that do not
matter". This table isolates the first. Bitrate and AP both cover these images only.

| Codec | Bin | BD-rate vs x265_crf | 95% CI | AP range used | Best AP x265_crf / codec |
| --- | --- | --- | --- | --- | --- |
| x265_crf_roi-val500-d10-b10-tiny-small | tiny | -72.0% | [-75.7, -66.3] | 0.09-0.25 | 0.25 / 0.25 |
| x265_crf_roi-val500-d10-b10-tiny-small | small | -74.0% | [-79.5, -68.7] | 0.22-0.42 | 0.43 / 0.42 |
| x265_crf_roi-val500-d10-b10-tiny-small | medium | +46.9% | [+28.5, +68.8] | 0.29-0.52 | 0.55 / 0.52 |
| x265_crf_roi-val500-d10-b10-tiny-small | large | +30.2% | [+11.9, +60.8] | 0.44-0.68 | 0.71 / 0.68 |
| x265_crf_roi-val500-d6-b0-tiny-small | tiny | -37.3% | [-50.8, -25.7] | 0.11-0.24 | 0.25 / 0.24 |
| x265_crf_roi-val500-d6-b0-tiny-small | small | -36.5% | [-47.1, -27.8] | 0.26-0.43 | 0.43 / 0.43 |
| x265_crf_roi-val500-d6-b0-tiny-small | medium | +0.1% | [-8.2, +12.4] | 0.32-0.55 | 0.55 / 0.56 |
| x265_crf_roi-val500-d6-b0-tiny-small | large | -1.6% | [-19.2, +20.6] | 0.47-0.71 | 0.71 / 0.71 |
| x265_crf_roi-val500-d6-b6-tiny-small | tiny | -61.7% | [-67.8, -52.4] | 0.07-0.25 | 0.25 / 0.25 |
| x265_crf_roi-val500-d6-b6-tiny-small | small | -63.0% | [-69.1, -56.9] | 0.22-0.43 | 0.43 / 0.44 |
| x265_crf_roi-val500-d6-b6-tiny-small | medium | +13.3% | [+3.7, +30.7] | 0.29-0.54 | 0.55 / 0.54 |
| x265_crf_roi-val500-d6-b6-tiny-small | large | +8.8% | [-8.1, +29.9] | 0.44-0.69 | 0.71 / 0.69 |

Images without target objects did inflate the all-image gain: tiny falls by 2.9 to 5.4
points and small by 6.1 to 6.3. The gain itself survives, so these images do not explain
it. `d10-b10` costs medium objects more here (+46.9% against +23.5%) and never reaches
90% of the reference AP_medium on this set.

### What this says

1. **The gate passes on human labels.** On COCO the oracle saves 40–77% of the bits at
   equal AP_tiny and 43–80% at equal AP_small, and every interval excludes zero. At
   CRF 47 AP_tiny rises from 0.040 to 0.106 for almost the same bitrate (0.108 vs
   0.116 bpp). Reaching 90% of the reference AP_tiny costs 0.243 bpp with `d10-b10`
   instead of 1.177 bpp.
2. **The test split agrees with the full set.** Its intervals are mostly wider, and
   each one overlaps the all-image interval of the same setting and bin.
3. **Pseudo-labels did not inflate the real-frame result.** The earlier fear was that
   the oracle is self-fulfilling on labels from the same detector. COCO gives the same
   range with human labels, so the real-frame gains stand as a consistent second data
   point, though they stay weaker evidence.
4. **The saving is a trade, not free.** Raising the background taxes larger objects:
   medium up to +23.5% and large up to +41.4% (test split). `d6-b0` leaves the
   background alone and is close to neutral on all-image medium and large (+0.6%, +3.5%).
   On AP_all, where objects of every size count, the three settings save 7.5–19%, and
   the `d10-b10` intervals include zero. That is the honest headline for a mixed workload.
5. **The ceiling is kept for small objects and dented for medium ones.** Best AP stays
   at or near the anchor's for tiny and small objects, while `d10-b10` loses 0.03 of the
   best AP_medium on all images and on the test split. A task-trained codec has to beat
   this whole trade-off, not just its tiny-object number.

### Limits

- The boxes are the true boxes, so this is an upper bound. A real encoder must predict
  them, and it will miss precisely the hard tiny objects.
- Three settings of two parameters were tried. They were not tuned on the train split,
  and `d` and `b` were chosen by hand, so this is a coarse sample of the ceiling.
- 90%-of-reference points on the test split are noisy: it holds only 170 tiny and 199
  small boxes, and the x265_crf small cost moves from 0.748 to 1.082 bpp between sets.
- The `x265_crf` anchor differs from the constant-QP `x265` of phase B, and the numbers
  of the two must not be mixed.
- Summaries in `results/real` also hold cross rows, such as person-ROI codecs scored on
  the helmet labels. They are meaningless and are left out of these tables.

## 2026-10-29 — Phase B: classical baselines on the real frames and on COCO val500

Codecs: JPEG 4:2:0 and 4:4:4; JPEG after Lanczos downscaling to 0.75 / 0.5 / 0.25
(Lanczos back up); x265 HEVC intra at constant QP 22–51, 4:2:0 and 4:4:4, preset
medium, `info=0`; x265 after 0.5x Lanczos. Detectors: helmets (`coverall.pt`, hardhat)
and persons (`yolo11m.pt`) on the 363 real frames at imgsz 1280 against their own
pseudo-labels; COCO-pretrained `yolo11m.pt` at imgsz 640 on the 500-image seeded COCO
val2017 subset against the human labels (reference AP 0.521 overall, matching the
published 51.5 mAP, so the COCO plumbing is right).

### Bits needed to reach 90% of the reference AP (`fixed_points.py`; "never" = the codec saturates below it)

Helmets (318 tiny, 38 small, 112 medium boxes):

| Codec | tiny | small | medium |
| --- | --- | --- | --- |
| jpeg | 1.342 | 0.611 | 0.421 |
| jpeg_444 | 1.274 | 0.613 | 0.473 |
| jpeg_s75-lanczos-uplanczos | never | 0.644 | 0.372 |
| jpeg_s50-lanczos-uplanczos | never | never | 0.588 |
| jpeg_s25-lanczos-uplanczos | never | never | never |
| x265 | 0.756 | 0.406 | 0.150 |
| x265_444 | 0.796 | 0.331 | 0.180 |
| x265_s50-lanczos-uplanczos | never | never | 0.170 |

Persons (207 small, 408 medium, 192 large):

| Codec | small | medium | large |
| --- | --- | --- | --- |
| jpeg | 1.353 | 1.120 | 0.539 |
| jpeg_s75-lanczos-uplanczos | never | 1.313 | 0.376 |
| jpeg_s50-lanczos-uplanczos | never | never | 0.399 |
| x265 | 0.812 | 0.635 | 0.250 |
| x265_444 | 0.807 | 0.601 | 0.303 |
| x265_s50-lanczos-uplanczos | never | never | 0.205 |

COCO val500, YOLO11m (695 tiny, 807 small, 1213 medium, 785 large boxes):

| Codec | tiny | small | medium | large |
| --- | --- | --- | --- | --- |
| jpeg | 2.452 | 1.354 | 1.247 | 0.964 |
| jpeg_444 | 1.740 | 1.680 | 1.602 | 1.161 |
| jpeg_s75-lanczos-uplanczos | never | 1.478 | never | 0.681 |
| jpeg_s50-lanczos-uplanczos | never | never | never | 0.563 |
| x265 | 1.830 | 0.827 | 1.029 | 0.454 |
| x265_444 | 1.706 | 0.748 | 0.863 | 0.484 |
| x265_s50-lanczos-uplanczos | never | never | never | 0.405 |

### BD-rate against JPEG (helmets; `report_tables.py`, full tables in `results/*/curves_*.txt`)

| Codec | Bin | BD-rate vs jpeg | 95% CI | AP range used | Best AP jpeg / codec |
| --- | --- | --- | --- | --- | --- |
| x265 | tiny | -63.0% | [-64.8, -60.9] | 0.23-0.95 | 0.95 / 0.97 |
| x265 | small | -65.3% | [-70.2, -58.6] | 0.37-0.99 | 1.00 / 0.99 |
| x265 | medium | -70.1% | [-72.3, -66.5] | 0.68-1.00 | 1.00 / 1.00 |
| x265_444 | tiny | -57.2% | [-59.7, -54.8] | 0.23-0.95 | 0.95 / 0.97 |
| jpeg_444 | tiny | +11.0% | [+6.6, +13.8] | 0.23-0.95 | 0.95 / 0.98 |
| jpeg_s75-lanczos-uplanczos | tiny | -5.5% | [-9.8, -1.1] | 0.23-0.87 | 0.95 / 0.87 |
| jpeg_s50-lanczos-uplanczos | tiny | -15.0% | [-22.6, -5.2] | 0.23-0.64 | 0.95 / 0.64 |
| jpeg_s50 (area / bilinear) | tiny | -24.1% | [-31.5, -12.4] | 0.23-0.56 | 0.95 / 0.56 |
| x265_s50-lanczos-uplanczos | tiny | -60.6% | [-63.6, -56.9] | 0.23-0.68 | 0.95 / 0.68 |

### What this says

1. **x265 is the anchor that matters; JPEG is not a serious baseline.** x265 saves
   60–71% of the bits of JPEG at equal AP in every bin and on both datasets, and it
   reaches 90% of the reference AP_tiny at 0.76 bpp (helmets) and 1.83 bpp (COCO)
   where JPEG needs 1.34 and 2.45. All later BD-rates are reported against x265.
2. **Downscaling never reaches the small-object ceiling, with any filter and any
   base codec.** Every 0.5x and 0.25x variant is "never" for tiny and small objects,
   on both datasets, for JPEG and for x265. Lanczos raises the ceiling (helmet
   AP_tiny max 0.64 vs 0.56 with area/bilinear) but does not remove it, so the first
   finding was not a filter artefact. 0.75x reaches small helmets and COCO small objects
   only at a higher cost than full size, and never reaches small persons or any tiny bin. The size-aware argument stands: resolution is the
   resource small objects cannot give up.
3. **Chroma 4:4:4 is not free and not a fix.** For JPEG it costs 6–40% more bits at
   equal AP. For x265 it is within a few points of 4:2:0: slightly worse on the real
   frames (helmet tiny −57% vs −63% against JPEG), slightly better on COCO for tiny
   and small objects (AP_tiny 0.167 vs 0.149 at 0.47 bpp; 90% of reference AP_small at
   0.75 vs 0.83 bpp). The colour resolution of tiny objects matters a little on COCO
   and not on the grey rig footage.
4. **COCO's tiny objects are a different regime.** Even uncompressed, YOLO11m scores
   AP_tiny 0.247, and 90% of that costs 1.7–1.8 bpp with x265: COCO tiny objects are
   genuinely hard, and the bitrate they need is about 1.8x what medium objects
   need and 4x what large objects need. The
   real frames give the opposite picture (helmet AP_tiny 0.95 uncompressed), because
   the pseudo-labels only contain what the detector already finds.
5. **The pixel-quality price tag** (`extras.json`, means over frames): at ~0.64 bpp on
   the real frames, x265 qp32 gives PSNR 34.6 dB / MS-SSIM 0.986 and JPEG q30 30.7 dB /
   0.976; the 0.5x x265 at a similar bpp (qp22, 0.57 bpp) gives 27.0 dB / 0.985. The
   downscaled codecs lose 7–8 dB of PSNR for their bitrate: what they save in bits they
   pay in every fine detail, which is exactly where tiny objects live.
6. **Header overhead is small but real:** JPEG tables and markers are ~0.009 bpp
   (4% of the file at q05, 1.4% at q30); x265 parameter sets ~0.002 bpp. The earlier
   note that headers were "36% of the file" was a misreading and is withdrawn.
7. **Timing (CPU, per frame, wall clock):** JPEG 2–3 ms encode, 3–5 ms decode; x265
   250–420 ms encode, 100–160 ms decode including the ffmpeg process start.

### Limits

- Real-frame labels are pseudo-labels: there are no tiny persons and no helmets the
  model missed, so the real-frame AP_tiny is an upper bound on what human labels
  would give. COCO is the official protocol; VisDrone and the 100 hand-labelled site
  frames are the planned small-object stress tests.
- The 126 of 363 frames without a confident helmet say the helmet model is weak on
  these clips; its numbers are less trustworthy than the person numbers.
- x265 intra at preset medium is the HEVC anchor; VTM/VVC would be stronger still.
- One detector per dataset, one seed: direction-finding evidence, not a paper result.

## 2026-10-28 — Phase A rerun (fixes from the senior review)

What changed since the 2026-10-26 numbers: detector NMS IoU 0.6 -> 0.7, fp32 and
seeded inference, size bins made half-open to match `size_label()`, bootstrap draws
shared across codecs and metrics, settings stored in the ground truth. The q75 point
became q70, and `jpeg_s50` gained a q05 point. Conclusions unchanged, but BD-rates
moved by up to 7 points (helmet medium -42.1 -> -49.1). The largest moves come from
that added q05 point, which widened the shared accuracy range from 0.44–0.90 to
0.20–0.90 (checked: dropping that point gives -41.3). Dropping q05 from both codecs
gives +23.4 on the same data, the sign flips because only the high-accuracy range is
left. A BD-rate depends on its range, so it is never quoted without it.

Helmets, BD-rate of 0.5x downscale (area / bilinear) vs full-size JPEG: tiny -24.1%
[-31.5, -12.4] (range 0.23–0.56, best AP 0.95 / 0.56), small -32.6% [-39.8, -21.0],
medium -49.1% [-53.7, -41.5]. Persons: small -51.2% [-54.9, -47.2], medium -49.2%
[-52.4, -45.2], large -62.1% [-63.4, -60.9]. The smaller the object, the less
downscaling helps, and for tiny objects it is a ceiling (never reaches 90% of the
reference AP) rather than a saving. Per video (`per_video.py`) the pooled person
numbers lean on Rig_wide_view (176 of 207 small boxes). JPEG collapses below ~0.3 bpp.

## 2026-10-26 — first baselines (superseded)

Same setup with NMS IoU 0.6 and the q75 point; BD-rates: helmets tiny -24.1 / small
-35.3 / medium -42.1; persons small -50.1 / medium -45.3 / large -60.5.

## Week 1 (2026-11-30): site video, real time, service security

Rules committed before any run: `rules/video_v2.yaml` (d4a5ddf). Development clips only
(7 local site clips); production claims still need the pilot camera days.

**Long GOP (keyframe every 10 s instead of 1 s), x265 + predicted-box ROI d6-b6**
(`results/real/long_gop_decision.txt`):
- Step 0: median keyframe share 0.338 at CRF 26 (>= 0.25) -> arm kept.
- Persons (YOLO11m) AP_all BD-rate **-35.6% [-41.4, -30.4]**, small -32.0%; 7/7 clips negative.
- Helmets AP_all **-29.7% [-36.6, -22.8]**, tiny -29.7%; 7/7 clips negative.
- Decision: **ADOPT** (all three conditions met).

**Real-time edge pipeline** (`edge/`, GPU decode + YOLO fp16 + NVENC HEVC, 10-s GOP,
background smoothing outside persons with a head band; NVENC ignores addroi):
3-minute replay of a site clip at real speed, 0 of 5400 frames dropped, 30.0 fps,
segment written p95 0.116 s after it closes, detection p95 39.5 ms, own GPU 605 MiB, CPU ~1%.
Payload vs plain NVENC at the same CQ: -64.5% (CQ 30), -61.3% (CQ 38), persons kept
421-422/423 (YOLO11m). At equal rate vs a lower plain CQ the difference is 2-6 persons
of 443: **not decided**, needs the camera's own footage. Not yet run: 10-minute test,
several streams, the live camera (not reachable from this machine).

**Service security**: signed `.icm` v2 (HMAC-SHA256 + weights digest; forged files decoded
silently before), pixel budget 2.1 MP, key and size checked before the body is read,
image size read from the header before decoding, weights hash-checked at load,
deadlines + `Retry-After`, `/readyz`. 179 tests pass.

## Week 2 (2026-12-01/02): 10 fixed cameras, high-resolution detector, real time

Rules committed before each run: `rules/video_w2.yaml` (7b75cd3), `rules/video_w2_q3.yaml`
(72a32e3). Data: 7 public webcams + 3 site-camera (Hikvision) exports, aliases only;
holdout = 3 live NVR sub-streams recorded 2026-12-01. Every result was re-run by a reviewer.

| Test | Size change (BD-rate, persons AP_all, YOLO11m) | Small objects | Decision |
| --- | --- | --- | --- |
| q1: ROI smoothing (yolo26s 640 px) vs plain hevc_nvenc | **+147.2%** [+127.4, +161.3] (more bits) | small **+541.8%**: keep map covered 35.6% of small persons | DROP ROI |
| q2: idle gate | -0.1% [-0.6, +0.5] | small +1.0% | not adopted |
| q3 A: yolo26s 1280 px | -1.8% [-7.3, +3.7]; site subset +18.4% | small +24.1% (worse) although 94.8% covered | no |
| q3 B: yolo11s 1280 px (YOLO26m judge) | +4.4% [-1.1, +11.1] (98.3%) | small +17.8% | no |
| q3 C: yolo26s 1280 px conf 0.10 | -8.1% [-13.7, -2.6] (98.3%); site subset +15.9% | small +14.1% | no (needs < -10%) |

Reading: the 1280-px detector fixes coverage (small persons inside the sharp area 35.6% ->
94.8-99.3%) and takes ROI from +147% to about -2..-8%, but covered small persons are still
found again only 59.5% of the time vs 92.0% on plain (`results/w2/q3_cover_*.txt`) and the
site cameras lose. Default profile = **plain hevc_nvenc, 10-s GOP, no detector**.
Caveat (review): on the public clips the judged frames are detection frames, which favours
ROI (`results/w2/hold_cover_yolo11m_person.txt`); ROI lost anyway.

Real time (`results/w2/realtime_e1.txt`, 10-min runs, GPU shared with the user's program):
plain profile max **9 streams at 1080p, 8 at 2592x1520** within 1.4 GB GPU memory (12 / 10
without that cap; 12 = NVENC session limit), 0 drops, p95 segment 0.54-0.70 s, CPU < 8%.
Rule pipeline with the shared detector: max 3 (1080p) and 2 (2592x1520). Live: 3 NVR
sub-streams for 10 min, 0 drops, reconnect in 2.8 s. The NVR refuses main streams while
the other program holds its connections.

Against the site camera's own stream (3146 kbit/s, report only): plain CQ 38 = 2345-2856
kbit/s (-9 to -25%) at persons AP 0.952-0.973 of the source; CQ 42 = 1488-1751 kbit/s
(-44 to -53%) at 0.928-0.955; CQ 30 is 1.68-2.05x the native rate. The pilot-day claim of
the rules (>= 20% fewer bytes at equal AP on test days) is not made yet.

## 2026-12-06 — Pilot hours: plain NVENC vs the camera's own stream (4 NVR main streams)

Rules `rules/pilot_v1.yaml` (7ca6697) and `rules/pilot_v2.yaml` (377017e), committed before
each recording. Bytes = HEVC payload on both sides over the same frames; AP = persons vs the
judge's labels on the camera's own frames; 1-min cluster bootstrap, 2000 draws, seed 0.

- Hour 1 (`results/pilot/`): CQ 44 chosen on minutes 0-20 (AP 0.959); test minutes 40-60:
  bytes ratio 0.024 [0.022, 0.027], YOLO11m AP 0.939 [0.921, 0.954] < 0.95 -> **no claim**.
  Live: 3 drops per stream (E1 failed).
- Hour 2 (`results/pilot2/`): CQ 40 fixed in advance, all 60 min test: bytes ratio
  **0.056 [0.052, 0.061]** (per camera 0.031-0.075), YOLO11m AP **0.930** [0.922, 0.939],
  YOLO26m 0.939 -> **no claim**. Report only: CQ 38 ratio 0.077 at AP 0.950; CQ 42 0.043 at
  0.919. About twice as many persons per minute as hour 1. 0 small persons in either hour.
- Live drop fix: the NVR stamps 25 fps about 0.03% fast; the constant-rate segment writer
  dropped one frame per ~3500. Input frames are now re-stamped at i/fps
  (`edge/plaintime.py`); replay 15000/15000 frames, encoded bytes unchanged. Hour-2 live,
  CQ 40, 4 streams, 10 min: E1 pass, 0 drops, p95 0.13 s, CPU 2.4%, 584 MiB; payload
  1077 kbit/s vs 17345-17865 kbit/s from the cameras in adjacent minutes (0.060-0.062).
- Street webcams vs their YouTube source (`results/w2/public_vs_source.txt`, report only):
  no saving at AP >= 0.95 (the source is already re-encoded); small persons lose first.
