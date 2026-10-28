# Results so far

All numbers below were produced by the scripts in this repository (commands in
`scripts/README.md`); the exact environment is in `requirements.txt` and every result
folder carries a `provenance*.json` with the commit, settings and weight hashes.

## 2026-10-28 — Phase A rerun (fixes from the senior review)

What changed since the 2026-10-26 numbers: detector NMS IoU 0.6 -> 0.7 (Ultralytics'
own validation default), fp32 and seeded inference, size bins made half-open to match
`size_label()`, bootstrap draws shared across codecs and metrics, settings stored in
the ground truth. The q75 point became q70. All conclusions below are unchanged; the
BD-rates moved by at most 3 points.

Setup: 363 frames (1 fps) from 7 site videos, 39 ten-second groups for the bootstrap,
GPU inference at imgsz 1280. Pseudo-labels from each frozen detector on the reference
frames (score >= 0.5 = object, 0.25–0.5 = ignore). Codecs: JPEG 4:2:0 at full size,
and JPEG after 0.5x downscaling (`jpeg_s50`: area filter down, bilinear up).
BD-rate vs full-size JPEG, PCHIP, 200-draw paired cluster bootstrap, seed 0.

**Sanity check:** each detector on the reference frames scores AP = 1.000 against its
own pseudo-labels in every size bin (row `reference/none`).

### Helmets (`coverall.pt`, class hardhat): 318 tiny, 38 small, 112 medium boxes; 126 of 363 frames empty

| Bin | BD-rate of 0.5x downscale | 95% interval | Range used | Best AP, full / 0.5x | bpp for 90% AP, full / 0.5x |
| --- | --- | --- | --- | --- | --- |
| tiny | -24.1% | [-31.5, -12.4] | 0.23–0.56 | 0.95 / **0.56** | 1.34 / never |
| small | -32.6% | [-39.8, -21.0] | 0.19–0.79 | 1.00 / 0.79 | 0.61 / never |
| medium | -49.1% | [-53.7, -41.5] | 0.20–0.90 | 1.00 / 0.90 | 0.42 / 0.65 |

### Persons (`yolo11m.pt`, class person): 0 tiny, 207 small, 408 medium, 192 large

| Bin | BD-rate of 0.5x downscale | 95% interval | Best AP, full / 0.5x | bpp for 90% AP, full / 0.5x |
| --- | --- | --- | --- | --- |
| small | -51.2% | [-54.9, -47.2] | 0.94 / 0.78 | 1.35 / never |
| medium | -49.2% | [-52.4, -45.2] | 0.96 / 0.82 | 1.12 / never |
| large | -62.1% | [-63.4, -60.9] | 0.98 / 0.95 | 0.54 / 0.27 |

### What this says

1. **The smaller the object, the less downscaling helps** (helmets: tiny -24%, small
   -33%, medium -49%; persons: small -51% vs large -62%, intervals do not overlap).
2. **For tiny objects downscaling is a ceiling, not a saving.** Full-size JPEG reaches
   90% of the reference AP_tiny at 1.34 bpp; the downscaled codec never reaches it at
   any bitrate (best 0.56). The BD-rate "gain" only covers the low-accuracy range both
   curves share (0.23–0.56), which is why every BD-rate is reported with its range and
   each codec's best accuracy (`icm.bdrate.coverage`, `scripts/fixed_points.py`).
3. **At a fixed low budget the ceiling does not bite yet.** At 0.30 bpp the downscaled
   codec is ahead in every bin (helmet AP_tiny 0.48 vs 0.40; person AP_small 0.64 vs
   0.24). The two codecs cross between 0.3 and 0.65 bpp: which one "wins" is a
   question of the target accuracy, not a single number.
4. **Per video the picture differs** (`scripts/per_video.py`, AP_small, persons): at
   ~0.65 bpp full-size JPEG q30 gives 0.73 (Rig_wide_view) / 0.69 (Plant_gate) while
   downscaled q90 gives 0.79 / 0.69. The pooled person numbers lean on Rig_wide_view
   (176 of 207 small boxes).
5. **JPEG collapses below ~0.3 bpp** (person AP 0.48 at q10 -> 0.05 at q05).
6. **Price in pixel quality:** JPEG q30 (0.65 bpp) has PSNR 30.7 dB; the downscaled
   codec at the same bitrate (q90, 0.65 bpp) has 26.9 dB. JPEG headers are ~36% of
   the file at these sizes (`bpp_payload` in `extras.json`), which matters for any
   comparison below 0.3 bpp. Encode/decode: 2 ms / 3 ms per 1024x576 frame (CPU).

### Limits

- Pseudo-labels cannot contain objects the detector missed on the reference, so there
  are no tiny *persons*; true AP_tiny against human labels needs the 100 hand-labelled
  frames and VisDrone. 126 of 363 frames hold no confident helmet: the helmet model is
  weak on these clips, and its labels are the least trustworthy of the two.
- The reference is WhatsApp's H.264 re-encode, already soft; raw camera streams may
  favour downscaling less.
- JPEG is the weakest anchor. x265 (4:2:0 and 4:4:4), Lanczos downscaling at 0.75 /
  0.5 / 0.25, and the CompressAI learned baseline are phase B.
- Two detectors, 7 videos: direction-finding evidence, not a paper result. The official
  course protocol (COCO val2017 subset, `scripts/coco/`) starts once the download ends.

## 2026-10-26 — first baselines (superseded)

Same setup with NMS IoU 0.6 and the q75 point; BD-rates: helmets tiny -24.1 / small
-35.3 / medium -42.1; persons small -50.1 / medium -45.3 / large -60.5. Kept for the
record; the rerun above replaces it.
