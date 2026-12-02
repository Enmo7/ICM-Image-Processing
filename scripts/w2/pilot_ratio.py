"""Pilot: pooled bytes ratio ours / camera per CQ, with its 95% cluster-bootstrap interval.

    W2_SET=pilot PILOT_SPLIT=dev .venv/Scripts/python scripts/w2/pilot_ratio.py

Reads data/pilot/<split>/camera_packets.json (pilot_camera.py) and our streams
data/pilot/<split>/enc/<video>/plain_cq<Q>.hevc for every CQ of the split's grid
(sources.ARMS, PILOT_CQS). Both sides: HEVC payload (elementary stream bytes) of the
SAME coded frames (count asserted). Statistics (rules/pilot_v1.yaml): 1-min groups
within a camera, 2000 draws, seed 0 (icm.bootstrap.make_draws over the sorted group
labels; pilot_bytes.py says why these are the AP bootstrap's group positions too).
Output: results/pilot/<split>/ratio_cq<Q>.json (pooled ratio + interval, per camera
ratio, our and the camera's kbit/s per camera).
"""
import json
import sys
from pathlib import Path

from packets import packet_sizes
from pilot_bytes import camera_of, group_labels, group_sums, per_camera, pooled_ratio
from sources import ALIASES, ARMS, DATA, PILOT, RESULTS, hevc_path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.bootstrap import make_draws                            # noqa: E402

DRAWS, SEED = 2000, 0


def kbit_by_camera(sums, seconds):
    """{camera: kbit/s} from {group: bytes} and {camera: media seconds}."""
    return {c: sum(b for g, b in sums.items() if camera_of(g) == c) * 8 / s / 1000
            for c, s in seconds.items()}


def main():
    if not PILOT:
        raise SystemExit("run with W2_SET=pilot PILOT_SPLIT=dev|test")
    cam_pk = json.loads((DATA / "camera_packets.json").read_text())
    cam, labels, seconds = {}, {}, {}
    for alias in ALIASES:
        fps, sizes = cam_pk[alias]["fps"], cam_pk[alias]["sizes"]
        labels[alias] = group_labels(alias, len(sizes), fps)
        cam |= group_sums(sizes, labels[alias])
        c = alias.rsplit("_", 1)[0]
        seconds[c] = seconds.get(c, 0) + len(sizes) / fps
    draws, n_groups = make_draws(len(cam), None, DRAWS, SEED)
    for cq in ARMS["w2_plain"][1]:
        ours = {}
        for alias in ALIASES:
            path = hevc_path(alias, "plain", cq)
            sizes = packet_sizes(path)
            assert sum(sizes) == path.stat().st_size, f"{path}: packets != file"
            ours |= group_sums(sizes, labels[alias])     # raises on a count mismatch
        point, ci = pooled_ratio(ours, cam, draws)
        out = {"cq": cq, "pooled_ratio": point, "ci95": ci, "draws": DRAWS, "seed": SEED,
               "n_groups": n_groups, "groups": "1-min within camera (video#minute)",
               "bytes_ours": sum(ours.values()), "bytes_camera": sum(cam.values()),
               "per_camera_ratio": per_camera(ours, cam),
               "kbit_s_ours": kbit_by_camera(ours, seconds),
               "kbit_s_camera": kbit_by_camera(cam, seconds),
               "media_s": seconds, "videos": ALIASES}
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"ratio_cq{cq}.json").write_text(json.dumps(out, indent=1))
        print(f"cq{cq}: ratio {point:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]",
              {k: round(v, 3) for k, v in out["per_camera_ratio"].items()}, flush=True)


if __name__ == "__main__":
    main()
