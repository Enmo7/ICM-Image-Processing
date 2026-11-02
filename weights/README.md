# weights/ - detector weights kept next to the project

The `.pt` files here are git-ignored: they are large, and each one is identified by its
hash in the `provenance*.json` of every run that used it, not by being in the repository.

| File | Origin | Role |
| --- | --- | --- |
| `yolo26m.pt` | Downloaded by the user on 2026-11-01; COCO-pretrained, 80 classes | Second-detector check next to the frozen YOLO11m on COCO val500 (`RESULTS.md`) |

The other weights used so far stay in the Uniface project folder, read-only:
`yolo11m.pt` (frozen person and COCO detector), `coverall.pt` (hardhat class),
`yolo11s.pt` and `yolo26s.pt` (light detectors at the encoder).
