# Results so far

All numbers below were produced by the scripts in this repository (commands in
`scripts/README.md`); tables are pasted from `scripts/report_tables.py` and
`scripts/fixed_points.py`, never retyped. The exact environment is in
`requirements.txt`; every result folder carries a `provenance*.json` with the commit,
settings and weight hashes. Bootstrap: 200 paired cluster draws, seed 0.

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
