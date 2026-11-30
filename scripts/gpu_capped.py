"""Run another script with this process's share of GPU memory capped.

    python scripts/gpu_capped.py 0.18 scripts/detect_all.py --weights W.pt ... --device 0

Why: the GPU (RTX 5060, 8 GB) is shared with a live program that must not be starved.
torch's caching allocator would otherwise keep as much memory as it ever touched;
set_per_process_memory_fraction makes torch raise an out-of-memory error instead of
growing past the cap (0.18 x 8 GB = ~1.5 GB). The target script runs unchanged, as
__main__, with its own folder first on the import path, exactly as `python script`.
"""
import runpy
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    share, script = float(sys.argv[1]), sys.argv[2]
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(share, 0)
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        print(f"GPU 0 capped at {share:.2f} x {total:.1f} GiB", flush=True)
    sys.argv = sys.argv[2:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
