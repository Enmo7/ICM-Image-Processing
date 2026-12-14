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
| `test_bootstrap.py` | Exact gap gives a tight interval; groups change the resampling unit; `ci983` is the 1 - 0.05/3 two-sided interval (stubbed draws) |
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
| `test_long_gop.py` | Keyframe byte split; a GOP split into pieces with the same regions is bit-exact, other regions change it; one keyframe per long GOP; selective decode; 1-s pieces tile a 10-s GOP; 300 frames in 10 pieces with different regions decode as 300 frames in order (fails without `fps=30`) |
| `test_loco.py` | Clips from group ids for the leave-one-clip-out BD-rate |
| `test_bit_map.py` | Bits spread from latents to pixels, padding kept, smallest box wins, region sums, density and extra-bit share |
| `test_edge_boxes.py` | `edge/boxes.py`: margin growth and clipping, head band = top 30 %, keep-map cells, large person body at `body_keep` with the head at 1, overlaps take the maximum |
| `test_edge_logic.py` | Drop-oldest queue counts and never blocks; camera URL masking (password with `@`/`:`); env file parsing; one-to-one IoU matching and recall per size bin; per-pid GPU counter sum |
| `test_edge_smooth.py` | GPU smoothing run on the CPU: all-kept frame untouched, kept block exact, background loses its texture |
| `test_edge_review.py` | Review fixes in `edge/`: a probe timeout never prints the camera password; stream rate = tbr; detector failure or stale boxes -> no smoothing (fail open), errors kept; Matroska segments by default; sidecars carry wall-clock times |
| `test_forged_icm.py` | The defect (compressai decodes a forged latent string without error); every forged, re-keyed, flipped, legacy, over-budget or other-weights `.icm` refused before the entropy decoder |
| `test_weights.py` | `SHA256SUMS` check: match accepted, swapped/missing/unlisted/malformed refused, loaded bytes are the hashed bytes |
| `test_service_limits.py` | Service: legacy/forged files 400, pixel budget 413, adaptive switch, busy and deadline 503 + `Retry-After`, oversize request 413/401 |
| `test_edge_multi.py` | Multi-stream pieces: shared batched detector, seek/pipe helpers, CLI sources, unique ids (fakes, no GPU) |
| `test_edge_w2_timing.py` | Week-2 timing pieces: NVR channel URL (masked error), `--cams` ids, plain profile's `NoDetector`, one-ffmpeg command and `SourceClock` / progress parsing (masked; ffmpeg `drop_frames` / `dup_frames` kept), screen arguments and verdict |
| `test_edge_clipcut.py` | `edge/clipcut.py`: only long looped files get a cut, alias-only cut name shared by copies, failure without the file name, both paths redacted |
| `test_edge_multi_e1.py` | `edge/multi_metrics.py`: aggregate of a multi-stream run, the week-2 E1 flags with the real-speed guard, stage percentiles |
| `test_edge_reconnect.py` | `edge/reconnect.py`: backoff, retry decisions, one gap per outage, gaps per segment |
| `test_edge_resilient.py` | `edge/resilient.py` with fake decoders: resume after a kill, watchdog on a stalled decoder, credentials masked |
| `test_edge_smooth420.py` | `edge/smooth420.py` (I420 smoothing = BGR smoothing, kept areas exact) and exact pipe reads |
| `test_w2_rules.py` | `scripts/w2/rules_w2.py`: q1 / q2 of `rules/video_w2.yaml` on made-up numbers (drop wins, NaN never adopts) |
| `test_w2_idle.py` | `edge/idle.py`: idle gate state machine (x16 after >= 2 s without a person, back at the first detection) |
| `test_w2_sampling.py` | Week-2 sampled frames, 10-s groups, GOP-mean rate, framecrc parsing, switch windows |
| `test_w2_summaries.py` | `scripts/w2/summaries.parse_curves`: curves printout -> numbers (with the q3 98.3% interval when printed) |
| `test_w2_q3_rules.py` | `scripts/w2/rules_q3.py`: `rules/video_w2_q3.yaml` on made-up numbers (A wins when it passes, Bonferroni levels for B/C, lower BD-rate breaks a B/C tie) |
| `test_w2_q3_arms.py` | `scripts/w2/q3_arms.py` (arms, detector settings in the argv, done-ness from job logs, units) and `q3_bytes.totals` |
| `test_w2_prefetch.py` | `scripts/w2/decoded.prefetched`: decode-ahead keeps job order and its look-ahead bound |
| `test_pilot.py` | `scripts/w2/pilot_bytes.py` (framecrc keyframe flags, 1-min groups within a video, pooled ratio = ratio of sums, bootstrap over groups, per-camera ratio) and `rules_pilot.py` (`rules/pilot_v1.yaml`: highest qualifying dev CQ, small criterion only from 50 labels, each claim check fails alone, NaN never meets) |
| `test_pilot2.py` | `rules_pilot.claim_on_test(v2=True)` (`rules/pilot_v2.yaml` sentence, same five checks) and `scripts/w2/pilot2_parts.py` (labels in parts per recording segment; merge keeps image ids, renumbers boxes, refuses mixed settings or overlapping images) |
| `test_edge_plaintime.py` | `edge/plaintime.py`: `-r fps` lands before the last `-i`; real ffmpeg (CPU, mpeg4 for hevc_nvenc) on a 4000-frame clip stamped 39.95 ms apart: v1's plain command drops frames, the fixed one codes all 4000 with `drop_frames` 0 |
| `test_edge_files_cli.py` | `edge/files_cli.py`: folder expansion; the encoder command uses the engine settings (hevc_nvenc, CQ, 10-s GOP) |
| `test_edge_retention.py` | `edge/retention.py`: age and size rules oldest first, newest segment of each stream kept, only `seg_<n>.mkv/.ts` + sidecar removed (open segment, other files, `run.json` untouched), dry run, `multi_cli` flags |
| `test_w2_cover.py` | `scripts/w2/keep_cover.py` geometry: IoU, hit, mean keep over a box |
| `test_service_gate.py` | `service/gate.py` refuses no-key and oversize POSTs without reading the body; `service/upload.py` refuses PNG bomb headers before decoding, unlisted formats |

Run with `python -m pytest -q` from the project root.
