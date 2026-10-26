# Results so far

## 2026-10-26 — Phase 2 harness, first baselines on the real site videos

Setup: 363 frames (1 fps) from 7 site videos, 39 ten-second groups for the bootstrap.
Pseudo-labels from each frozen detector on the reference frames (score >= 0.5 = object,
0.25–0.5 = ignore). Codecs: JPEG at full size, and JPEG after 0.5x downscaling
(`jpeg_s50`, upscaled back before detection). BD-rate vs full-size JPEG, PCHIP,
200-draw paired cluster bootstrap. Reproduce with the commands in `scripts/README.md`.

**Sanity check:** each detector on the reference frames scores AP = 1.000 against its
own pseudo-labels in every size bin, so the pipeline loses nothing on its own.

### Helmets (`coverall.pt`, class hardhat): 316 tiny, 38 small, 112 medium boxes

| Bin | BD-rate of 0.5x downscale | 95% interval | Range used | Best AP, full / 0.5x |
| --- | --- | --- | --- | --- |
| tiny | -24.1% | [-32.5, -12.8] | 0.23–0.56 | 0.95 / **0.56** |
| small | -35.3% | [-41.5, -22.1] | 0.19–0.79 | 1.00 / 0.79 |
| medium | -42.1% | [-48.2, -36.6] | 0.44–0.90 | 1.00 / 0.90 |

### Persons (`yolo11m.pt`, class person): 0 tiny, 207 small, 408 medium, 192 large

| Bin | BD-rate of 0.5x downscale | 95% interval |
| --- | --- | --- |
| small | -50.1% | [-53.4, -46.0] |
| medium | -45.3% | [-48.7, -41.1] |
| large | -60.5% | [-61.9, -59.0] |

### What this says

1. **The smaller the object, the less downscaling helps** (helmets: tiny -24%, small
   -35%, medium -42%; persons: small -50% vs large -61%, intervals do not overlap).
2. **For tiny objects downscaling is a ceiling, not a saving.** At the same 0.65 bpp,
   full-size JPEG gives helmet AP_tiny 0.74, downscaled 0.56, and no bitrate lifts the
   downscaled codec above 0.56. The BD-rate "gain" only covers the low-accuracy range
   both curves share, which is why every BD-rate is now reported with its range and each
   codec's best accuracy (`icm.bdrate.coverage`).
3. **Per video the picture differs** (`scripts/per_video.py`): at ~0.65 bpp, small
   persons gain from downscaling in Rig_wide_view (0.73 -> 0.79) but not in Plant_gate
   (0.69 -> 0.69). The pooled person numbers lean on Rig_wide_view (176 of 207 small).
4. **JPEG collapses below ~0.3 bpp** (person AP 0.48 at q10 -> 0.05 at q05).

### Limits

- Pseudo-labels cannot contain objects the detector missed on the reference, so there
  are no tiny *persons*; true AP_tiny against human labels comes from VisDrone (phase 1).
- The reference is WhatsApp's H.264 re-encode, already soft; raw camera streams may
  favour downscaling less.
- Two detectors, 7 videos: direction-finding evidence, not a paper result.
