# data/ - local only

Everything in this folder except this file is git-ignored. The real frames show the
site's employees and must not be uploaded anywhere.

```
data/
  real/
    manifest.json            one row per frame: id, video, frame, time, group, size
    frames/<video>/*.png     reference frames (lossless, decoded from the phone video)
    gt_<detector>.json       pseudo-labels from that detector (COCO format)
    decoded/<codec>/<setting>/frames/...   decoded frames, same layout as the reference
  visdrone/                  VisDrone-DET (to be downloaded in phase 1)
```

Rebuild the real frames with `scripts/real/extract_frames.py`.
