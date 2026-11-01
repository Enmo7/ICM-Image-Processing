# Results so far

All numbers below were produced by the scripts in this repository (commands in
`scripts/README.md`); tables are pasted from `scripts/report_tables.py` and
`scripts/fixed_points.py`, never retyped. The exact environment is in
`requirements.txt`; every result folder carries a `provenance*.json` with the commit,
settings and weight hashes. Bootstrap: 200 paired cluster draws, seed 0.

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
