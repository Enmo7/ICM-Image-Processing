# scripts/real/ - the user's site videos

| File | Role |
| --- | --- |
| `videos.py` | The 7 unique source videos and their short names |
| `extract_frames.py` | 1 frame/s as lossless PNG, with a 10-s segment id per frame |

## What was included and why

- **Used:** the 7 original phone videos in `F:\New Try Uniface\data\Real data`
  (rig: wide, far, floor close-up, three more clips; plus the plant gate).
- **Not used:** the `.zip` and `zip_contents/` (byte-identical copies, md5-checked) and
  `annotated/` (boxes drawn into the pixels would leak the answer to the detector).

## Facts measured on 2026-10-26

- 30 fps, 832–1024 px wide; 363 frames kept at 1 frame/s, 39 ten-second groups.
- `Rig_wide_view` alone gives 168 of the 363 frames, so results are also reported
  per video, not only pooled.
- The "original" is WhatsApp's H.264 re-encode; codecs are compared against it.
- Real frames are for **evaluation only**: 7 videos are too few to train on without
  leaking the test set.
