# data/ - local only (with two small exceptions)

Everything here is git-ignored except this file and the files that are numbers, not
images: the real manifest and pseudo-labels (`data/real/manifest.json`,
`data/real/gt_*.json`, boxes only) and the COCO subset definitions
(`data/coco/manifest_*.json`, `data/coco/gt_*.json`). The real frames show the site's
employees and must not be uploaded anywhere.

```
data/
  coco/
    zips/                      val2017.zip, annotations_trainval2017.zip (downloads)
    val2017/*.jpg              COCO val2017 images (unzipped)
    annotations/instances_val2017.json
    manifest_<name>.json       the seeded subset: id, file, size, split   (tracked)
    gt_<name>.json             its human labels + subset block           (tracked)
    decoded/<codec>/<setting>/val2017/*.png
  real/
    manifest.json              one row per frame: id, video, frame, time, group, size
    frames/<video>/*.png       reference frames (lossless, decoded from the phone video)
    gt_<detector>.json         pseudo-labels from that detector (COCO format, with the
                               detector settings and weights hash inside)
    decoded/<codec>/<setting>/frames/...   decoded frames, same layout as the reference
  visdrone/                    VisDrone-DET (optional extra evaluation, later)
```

Rebuild the real frames with `scripts/real/extract_frames.py` (video folder from
`--source` or `$ICM_REAL_VIDEOS`), the COCO subset with `scripts/coco/subset.py`.
