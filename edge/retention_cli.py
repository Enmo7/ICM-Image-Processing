"""Command line of edge/retention.py: prune a run folder once, or every N minutes.

    .venv/Scripts/python -m edge.retention_cli data/camera/out/site --keep-hours 72 --max-gb 100
    .venv/Scripts/python -m edge.retention_cli data/camera/out/site --max-gb 100 --dry-run

Use it for a run started without --keep-hours/--max-gb, or from a scheduled task. Rules,
safety and what counts as finished: see the docstring of edge/retention.py.
"""
import argparse
import time

from edge.retention import prune


def main(argv=None):
    ap = argparse.ArgumentParser(description="delete the oldest finished engine segments")
    ap.add_argument("root", help="a run folder, e.g. data/camera/out/site")
    ap.add_argument("--keep-hours", type=float, default=None)
    ap.add_argument("--max-gb", type=float, default=None)
    ap.add_argument("--every-min", type=float, default=None, help="repeat; default once")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.keep_hours is None and a.max_gb is None:
        ap.error("give --keep-hours and/or --max-gb")
    while True:
        n, freed = prune(a.root, a.keep_hours, a.max_gb, a.dry_run)
        print(f"{'would delete' if a.dry_run else 'deleted'} {n} segments, {freed / 1e6:.1f} MB")
        if a.every_min is None or a.dry_run:
            return
        time.sleep(a.every_min * 60)


if __name__ == "__main__":
    main()
