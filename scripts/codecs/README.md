# scripts/codecs/ - one script per codec

Every codec follows the same contract (see `common.py`), so evaluation never needs
codec-specific code:

- decoded frames at the ORIGINAL size, lossless PNG, under
  `data/<dataset>/decoded/<codec>/<setting>/<same relative path as the reference>`
- `results/<dataset>/<codec>/<setting>/bpp.json`: bits per ORIGINAL pixel, per image

| File | Codec |
| --- | --- |
| `common.py` | Shared plumbing: manifest, reading frames, writing decoded frames and bpp |
| `jpeg.py` | JPEG via OpenCV; `--scale 0.5` = downscale, code, upscale (codec name `jpeg_s50`) |

Planned: `x265.py` (HEVC, main classical anchor), `compressai_mse.py` (learned
baseline), then the ICM codecs of phases 6 and 7.
