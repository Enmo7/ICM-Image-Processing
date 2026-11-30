# scripts/codecs/ - one script per codec

Every codec script reads a manifest, writes decoded frames (lossless PNG, original
size) under `<data>/decoded/<codec>/<setting>/`, and writes per-image numbers under
`<results>/<codec>/<setting>/` (the contract is in `icm/layout.py`). Evaluation never
needs codec-specific code.

| File | Role |
| --- | --- |
| `common.py` | Manifest loading, reading/writing frames, `bpp` bookkeeping, `save_setting` |
| `resize.py` | Downscale / upscale with explicit filters, and the codec-name suffix |
| `jpeg_bytes.py` | Splits a JPEG into header bytes and entropy-coded payload |
| `hevc_bytes.py` | Splits an HEVC Annex-B stream into parameter-set bytes and slice bytes, and into keyframe (IRAP) bytes and the rest |
| `quality.py` | PSNR (RGB, 8-bit) and MS-SSIM against the reference frame |
| `jpeg.py` | JPEG via OpenCV/libjpeg; `--scale`, `--down`, `--up`, `--chroma` |
| `x265.py` | HEVC intra via ffmpeg/libx265 (bundled by `imageio-ffmpeg`); `--qps` (constant QP) or `--crfs`, `--chroma 420/444`, `--preset`, same scale flags |
| `x265_run.py` | The manifest loop shared by `x265.py` and `x265_roi.py` |
| `x265_roi.py` | **Oracle**: ground-truth boxes of chosen size bins get QP−delta, the rest QP+background, through ffmpeg `addroi` (CRF mode only); anchor = `x265.py --crfs` |

| `video_chunks.py` | Closed-GOP chunks: the chunk plan, encode (x265 thread cap), selective decode, reading a video chunk by chunk |
| `ffmpeg_pipe.py` | ffmpeg with frames streamed into stdin (a 10-s GOP is ~530 MB of BGR; no extra copies) |
| `video_roi.py` | Regions of one chunk from a light detector's boxes; `roi_args` gives each 1-s piece of a long GOP its own regions (split/trim/addroi/concat, `fps=30` restated) |
| `video_job.py` | One video at one CRF for every codec: the parallel unit of `x265_video.py` |
| `x265_video.py` | Whole videos with motion prediction: plain anchor `x265v_crf` and ROI settings, at real stream bitrates; `--gop-seconds N` (names end in `-gopNs`), `--no-anchor`, `--workers`, `--threads` |
| `iframe_share.py` | Step 0 of `rules/video_v2.yaml`: share of a 1-s-GOP stream's bytes spent on keyframes (`hevc_bytes.irap_split`) |

| `cheng_model.py` | cheng2020-attn: load (pre-trained or checkpoint), pad to stride 64, one real compress + decompress |
| `cheng2020.py` | Learned codec over a manifest with the real entropy coder, on several CPU cores; resumes after a stop |

Facts about x265 that shaped these scripts (measured, see the memory of 2026-10-28):
ROI offsets are ignored in constant-QP mode; with overlapping regions the first one
listed wins; `qoffset` × 51 = QP units; 4:2:0 needs even frame sizes.

## What every setting records

| File | Content |
| --- | --- |
| `bpp.json` | `{image_id: bits of the whole coded file / original pixels}` |
| `extras.json` | `{image_id: {bpp_payload, psnr, ms_ssim, enc_s, dec_s}}` |
| `provenance.json` | Command, git commit, package versions, codec settings |

`bpp` always divides by the ORIGINAL pixel count, so a downscaled codec pays for the
pixels it threw away. `bpp_payload` drops container overhead (JPEG tables and markers,
about 0.008 bpp on a 1024x576 frame; HEVC parameter sets, ~100 bytes), which matters
below 0.2 bpp. x265's optional 2.3 KB settings SEI is switched off (`info=0`).
Timings are wall-clock per frame; for x265 they include starting the ffmpeg process
(~50 ms), so compare codecs by the trend over QP, not by the absolute number.

## Codec names

Non-default choices are part of the name so a results folder is self-describing:
`jpeg`, `jpeg_s50` (0.5x, area down, linear up), `jpeg_s50-lanczos-uplanczos`,
`jpeg_444`, `x265`, `x265_444`, `x265_s50-lanczos-uplanczos`, `x265_veryslow`.
