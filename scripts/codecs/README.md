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
| `quality.py` | PSNR (RGB, 8-bit) against the reference frame |
| `jpeg.py` | JPEG via OpenCV/libjpeg; `--scale`, `--down`, `--up`, `--chroma` |

Planned: `x265.py` (HEVC intra through ffmpeg, CQP, 4:2:0 and 4:4:4, `addroi` for the
oracle), `compressai.py` (cheng2020-attn and friends, pretrained MSE / MS-SSIM).

## What every setting records

| File | Content |
| --- | --- |
| `bpp.json` | `{image_id: bits of the whole coded file / original pixels}` |
| `extras.json` | `{image_id: {bpp_payload, psnr, enc_s, dec_s}}` |
| `provenance.json` | Command, git commit, package versions, codec settings |

`bpp` always divides by the ORIGINAL pixel count, so a downscaled codec pays for the
pixels it threw away. `bpp_payload` drops container overhead (JPEG tables and markers,
about 0.008 bpp on a 1024x576 frame), which matters below 0.2 bpp.

## Codec names

Non-default choices are part of the name so a results folder is self-describing:
`jpeg`, `jpeg_s50` (0.5x, area down, linear up), `jpeg_s50-lanczos-uplanczos`,
`jpeg_444`, `jpeg_s25-lanczos-uplanczos_444`.
