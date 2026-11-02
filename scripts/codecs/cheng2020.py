"""cheng2020-attn over a manifest, with the real entropy coder, on several CPU cores.

    python scripts/codecs/cheng2020.py --manifest data/coco/manifest_val500.json
        --results results/coco --split test --qualities 1 2 3 4 5 6 --workers 6

The MSE pre-trained model is the learned baseline: what a learned codec gives when it
optimises pixels, not detection. A fine-tuned model goes through the same script with
--checkpoint, under its own --codec name, so both are scored the same way.

Each worker is one process on one core: the codec is a sequential loop, so that is
where the speed comes from. Keep --workers low on a shared machine: every process holds
about 1.4 GB of commit charge for torch's CUDA libraries, and 24 of them exhausted the
paging file, which killed workers and starved the GPU.

Each image's result is written next to its PNG, so a rerun continues where a stopped
one ended. A dead worker raises an error here instead of hanging, which is why this
uses concurrent.futures and not multiprocessing.Pool (it waits forever for a lost task).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from cheng_model import code_one, load_codec
from common import (bits_per_pixel, load_manifest, read_frame, save_setting,
                    write_decoded)
from icm.layout import decoded_path
from quality import _torch, ms_ssim, psnr

STATE = {}


def result_path(data_dir, codec, setting, row):
    """Where one image's bpp and extras wait until the whole setting is done."""
    return decoded_path(data_dir, codec, setting, row["file"]).with_suffix(".json")


def start_worker(quality, checkpoint, codec, setting, data_dir):
    """One core, CPU only: several workers must not each open the GPU."""
    import torch
    torch.set_num_threads(1)
    _torch.device = "cpu"       # quality.py would otherwise pick the GPU for MS-SSIM
    STATE.update(model=load_codec(quality, checkpoint), codec=codec, setting=setting,
                 data_dir=data_dir)


def code_row(row):
    """Code one image and store its numbers on disk."""
    ref = read_frame(STATE["data_dir"], row)
    dec, total, payload, enc_s, dec_s = code_one(STATE["model"], ref)
    write_decoded(STATE["data_dir"], STATE["codec"], STATE["setting"], row, dec)
    result = {"bpp": bits_per_pixel(total, row), "bpp_payload": bits_per_pixel(payload, row),
              "psnr": psnr(ref, dec), "ms_ssim": ms_ssim(ref, dec), "enc_s": enc_s,
              "dec_s": dec_s}
    path = result_path(STATE["data_dir"], STATE["codec"], STATE["setting"], row)
    path.write_text(json.dumps(result))


def run_setting(a, q, setting, rows, data_dir):
    """Code the rows without a stored result; any failure stops the run loudly."""
    todo = [r for r in rows if not result_path(data_dir, a.codec, setting, r).is_file()]
    if not todo:
        return
    with ProcessPoolExecutor(a.workers, initializer=start_worker,
                             initargs=(q, a.checkpoint, a.codec, setting, data_dir)) as pool:
        for job in as_completed([pool.submit(code_row, r) for r in todo]):
            job.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--results", required=True, help="e.g. results/coco")
    ap.add_argument("--qualities", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--codec", default="cheng2020_mse")
    ap.add_argument("--checkpoint", default=None, help="fine-tuned weights, one quality")
    ap.add_argument("--split", default=None, help="only this split of a COCO subset")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.checkpoint and len(a.qualities) != 1:
        raise SystemExit("a checkpoint holds one quality level")
    os.environ["OMP_NUM_THREADS"] = "1"     # inherited by the workers

    rows, data_dir = load_manifest(a.manifest)
    rows = [r for r in rows if a.split is None or r.get("split") == a.split]
    for q in a.qualities:
        load_codec(q, a.checkpoint)         # downloads once, before workers race for it
        setting = f"q{q}"
        run_setting(a, q, setting, rows, data_dir)
        done = {r["id"]: json.loads(result_path(data_dir, a.codec, setting, r).read_text())
                for r in rows}
        bpp = {i: d.pop("bpp") for i, d in done.items()}
        save_setting(a.results, a.codec, setting, bpp, done,
                     {"codec": a.codec, "quality": q, **vars(a)})
        print(f"{a.codec} {setting}: mean {sum(bpp.values()) / len(bpp):.4f} bpp", flush=True)


if __name__ == "__main__":
    main()
