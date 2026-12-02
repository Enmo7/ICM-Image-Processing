"""Step 3b: run the frozen judges on the sampled frames of every coded arm.

    .venv/Scripts/python scripts/w2/judge.py --aliases pub_bkk11 pub_reus [--view]

One process loads each judge once (settings and weights hash taken from the pseudo-
label file, as scripts/detect_all.py does; a weights mismatch stops the run) and, per
video and per arm/setting: decodes the sampled frames straight to arrays (decoded.py,
frame-exact; pixel-identical to the PNG route, which cost 60-145 ms per read and judge),
runs the judges, writes data/w2/dets/<codec>/<setting>/<alias>.json = {judge: COCO
detections}. Finished files are skipped, so it resumes; it waits for a video's arms
while encoding still runs. One process at a time: two fp32 judges at 1280 px (~3.2 GB
each) next to the encoders overfilled the 8 GB card. --view: the viewing folder's
extra file (view_encode.py); --codecs w2_q3A ...: these arms only (q3, q3_arms.py).
"""
import argparse, json, sys, time                                  # noqa: E401
from pathlib import Path

from decoded import prefetched
from jobs import done_outputs
from judges import JUDGES, LABELS, dets_dir, gt_path, helmet_boxes
from q3_arms import ready, units as q3_units
from sources import ARMS, DATA, HIK, hevc_path
ARM_OUTPUTS = {f"{m}_cq{cq}" for m, cqs in ARMS.values() for cq in cqs}

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.categories import category_id                         # noqa: E402
from icm.detect import Detector, DetectorConfig                # noqa: E402
from icm.provenance import sha256                              # noqa: E402


def load_judge(name):
    """Detector with the settings stored in the judge's pseudo-label file."""
    weights, tags, _ = JUDGES[name]
    stored = json.loads(gt_path(tags[0]).read_text())["detector"]
    if stored["weights_sha256"] != sha256(weights):
        raise SystemExit(f"{name}: weights differ from those that made the labels")
    keys = ("imgsz", "conf", "iou", "max_det", "seed")
    return Detector(DetectorConfig(weights, device="0", **{k: stored[k] for k in keys}))


def units(alias, view, codecs=None):
    """(codec, setting, .hevc) to judge for one video (codecs: q3, q3_arms.units)."""
    if codecs:
        return q3_units(alias, codecs)
    if view:
        spec = json.loads((DATA / "view" / f"{alias}.json").read_text())
        return [("view_plain", "matched", Path(spec["plain_hevc"]))]
    return [(codec, f"cq{cq}", hevc_path(alias, mode, cq))
            for codec, (mode, cqs) in ARMS.items() for cq in cqs]


def judge_video(alias, rows, dets, view, batch, codecs=None):
    mine = {r["frame"]: r for r in rows if r["video"] == alias}
    n, fps = mine[0]["coded_frames"], mine[0]["fps"]
    todo = [u for u in units(alias, view, codecs)              # finished files skipped
            if not (dets_dir(*u[:2]) / f"{alias}.json").is_file()]
    W, H = mine[0]["width"], mine[0]["height"]
    for (codec, setting, _), frames in zip(todo, prefetched(       # decode ahead (RAM)
            [(u[2], n, fps, W, H) for u in todo], 1 if W * H > 3e6 else 2)):
        out = dets_dir(codec, setting) / f"{alias}.json"
        assert set(frames) == set(mine), f"{alias}: sampled frames differ from manifest"
        order = sorted(frames)
        result = {}
        for name, det in dets.items():
            if JUDGES[name][2] and alias not in HIK:
                continue
            cats = {category_id(c, "index1") for t in JUDGES[name][1]
                    for c in LABELS[t][2]}
            # rounded (0.01 px, 1e-5 score): results/w2 is tracked; far below what moves AP
            found = det([frames[i] for i in order], batch)     # same order back
            result[name] = [{"image_id": mine[i]["id"], "category_id": category_id(c, "index1"),
                             "bbox": [round(v, 2) for v in (x, y, w, h)],
                             "score": round(s, 5)}
                            for i, (_, boxes) in zip(order, found)
                            for x, y, w, h, s, c in boxes
                            if category_id(c, "index1") in cats]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result))
        print(alias, codec, setting, {k: len(v) for k, v in result.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aliases", nargs="+", required=True)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--codecs", nargs="+", default=None, help="q3: these arms only")
    a = ap.parse_args()
    rows = json.loads((DATA / "manifest.json").read_text())
    need_hat = any(al in HIK for al in a.aliases) and helmet_boxes() >= 30
    dets = {n: load_judge(n) for n in JUDGES if need_hat or not JUDGES[n][2]}
    for alias in a.aliases:              # encoding may still run: wait for all arms
        while not a.view and not (ready(alias, a.codecs) if a.codecs else
                                  len(done_outputs(alias) & ARM_OUTPUTS) == len(ARM_OUTPUTS)):
            time.sleep(30)
        judge_video(alias, rows, dets, a.view, a.batch, a.codecs)


if __name__ == "__main__":
    main()
