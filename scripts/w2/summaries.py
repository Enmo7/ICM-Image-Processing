"""Read an evaluate_curves.py study: its JSON summary, or (until that exists) its printout.

Why a fallback: evaluate_curves.py writes summary_<tag>_vs_<anchor>_<label>.json only
after EVERY metric's bootstrap is done (about 1.5-2 h per metric here), but it prints
(and flushes) each BD-rate line the moment it is computed, into the file run_eval.sh
redirects it to: <label>_curves_<tag>.txt. The rules need only AP_all and AP_small, so
decide.py and plot.py can run as soon as those lines exist. Same numbers, rounded to
0.1 % (BD-rate) / 0.001 (AP) by the printout; every user names the file it read.
parse_curves() is pure text -> dict (tests/test_w2_summaries.py).
"""
import json
import math
import re

from sources import RESULTS

COLS = ["bpp", "AP_all", "AP_tiny", "AP_small", "AP_coco_small", "AP_medium", "AP_large"]
NUM = r"([+-]?(?:\d+\.\d+|nan))"
# the 98.3% (Bonferroni, q3) interval is printed since q3; older printouts lack it
BD = re.compile(rf"BD-rate (\S+) vs \S+ on (\S+): {NUM}% \[{NUM}, {NUM}\](?: 98\.3% "
                rf"\[{NUM}, {NUM}\])?\s+P\(gain\)={NUM}\s+over {NUM}-{NUM};")


def num(s):
    return math.nan if s in ("n/a", "nan", "+nan") else float(s)


def parse_curves(text):
    """{'points': {label: {bpp, AP_*}}, 'bd_rate': {'codec|metric': {...}}} of a printout."""
    points, bd = {}, {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == len(COLS) + 1 and "/" in parts[0]:
            try:
                points[parts[0]] = dict(zip(COLS, map(num, parts[1:])))
            except ValueError:
                continue                              # not a table row
        m = BD.search(line)
        if m:
            c, metric, p, lo, hi, b0, b1, pg, r0, r1 = m.groups()
            bd[f"{c}|{metric}"] = {"bd_rate": num(p), "ci95": [num(lo), num(hi)],
                                   "p_gain": num(pg), "range": [num(r0), num(r1)],
                                   **({"ci983": [num(b0), num(b1)]} if b0 else {})}
    return {"points": points, "bd_rate": bd}


def load(summary_name):
    """A study by its JSON name; falls back to the printout. Adds '_file' (what was read)."""
    path = RESULTS / summary_name
    if path.is_file():
        return {**json.loads(path.read_text()), "_file": summary_name}
    m = re.fullmatch(r"summary_(.+)_vs_(.+?)_(q\d)\.json", summary_name)
    txt = f"{m.group(3)}_curves_{m.group(1)}.txt"
    return {**parse_curves((RESULTS / txt).read_text()), "_file": txt}
