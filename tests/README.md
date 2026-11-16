# tests/ - the harness checked against known answers

All tests use synthetic data (`synth.py`): every image holds one object per size bin,
so "detect everything" must give AP = 1 everywhere and any deviation is a harness bug.
No weights, GPU or private frames are needed; CI runs them on Linux (`.github/`).

| File | What it pins down |
| --- | --- |
| `test_evaluation.py` | AP per bin, empty detections, resampling == fresh evaluation (1e-12) |
| `test_sizes.py` | Objects exactly on a bin boundary land in one bin, same as `size_label` |
| `test_ignore.py` | `iscrowd=1` boxes are neither false negatives nor false positives |
| `test_bdrate.py` | BD-rate = -50% for half the bits, 0 for identical curves, coverage, Pareto cleaning |
| `test_bootstrap.py` | Exact gap gives a tight interval; groups change the resampling unit |
| `test_jpeg.py` | Round trip, bpp over original pixels, header/payload split, PSNR ordering |
| `test_categories.py` | `index1` and `coco91` mappings round-trip; unknown scheme fails |
| `test_provenance.py` | Hashes, required fields, JSON round trip |
| `test_fixed_points.py` | `bpp_at` / `acc_at` exact on measured points, NaN outside the range |
| `test_quality.py` | PSNR / MS-SSIM identity, ordering, small-image guard |
| `test_x265.py` | x265 round trip (needs `imageio-ffmpeg`), odd sizes, downscale, NAL split |
| `test_cheng_model.py` | Padding, tensor round trip and one real coding round trip of cheng2020-attn |
| `test_rate_weight.py` | Which latent cells get the rate discount, y discounted and z not, true rate kept in the log |
| `test_size_weighted_loss.py` | `gamma = 0` equals Ultralytics' loss; the weight's cap and unit; gradients flow; a batch without boxes |
| `test_feature_loss.py` | The feature loss's weight map cell by cell (a small box inside a large one keeps its weight); zero on identical images; gradients flow |
| `test_report_boxes.py` | Tiny/small filter, IoU and greedy matching behind the qualitative figure |
| `test_aux_branch.py` | Iino branch: output strides 8/16/32, its loss reaches the latent, the hook sees the decoder's input, the warm-up leaves the codec unchanged |
| `test_bit_map.py` | Bits spread from latents to pixels, padding kept, smallest box wins, region sums, density and extra-bit share |

Run with `python -m pytest -q` from the project root.
