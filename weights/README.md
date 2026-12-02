# weights/ - detector weights kept next to the project

The `.pt` files here are git-ignored: they are large, and each one is identified by its
hash in the `provenance*.json` of every run that used it, not by being in the repository.

| File | Origin | Role |
| --- | --- | --- |
| `yolo26m.pt` | Downloaded by the user on 2026-11-01; COCO-pretrained, 80 classes | Second-detector check next to the frozen YOLO11m on COCO val500 (`RESULTS.md`) |
| `yolo26s.pt` | Official public Ultralytics weights, fetched in week 2 (sha256 646f8bc3...) | Encoder-side person detector of the edge pipeline (`edge/detect.py`); q3 arms A and C at imgsz 1280 |
| `yolo11s.pt` | Official public Ultralytics weights (assets v8.4.0), fetched 2026-12-01 with `ultralytics.utils.downloads.attempt_download_asset` (sha256 85a76fe8...) | q3 arm B: encoder detector of the other family at imgsz 1280 (`rules/video_w2_q3.yaml`) |

The other weights used so far stay in the Uniface project folder, read-only:
`yolo11m.pt` (frozen person and COCO detector), `coverall.pt` (hardhat class),
and, until week 2, the light encoder detectors (now here, above).
