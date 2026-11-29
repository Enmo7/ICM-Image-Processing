"""Copy the fine-tuned checkpoints of the reported curve into the service's weight folder.

    python scripts/demo/export_weights.py [--runs runs/finetune] [--out weights/codec]

runs/finetune/curve_q<k>_g00/best.pth -> weights/codec/cheng2020_task_g00_q<k>.pth,
plus SHA256SUMS so a deployment can prove it serves the measured weights. Weights are
never committed (large, and .pth is gitignored): they ship with the release or image.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from icm.provenance import sha256                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/finetune")
    ap.add_argument("--out", default="weights/codec")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sums = []
    for q in range(1, 7):
        src = Path(a.runs) / f"curve_q{q}_g00" / "best.pth"
        dst = out / f"cheng2020_task_g00_q{q}.pth"
        shutil.copyfile(src, dst)
        sums.append(f"{sha256(dst)}  {dst.name}")
        print(f"{src} -> {dst}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
