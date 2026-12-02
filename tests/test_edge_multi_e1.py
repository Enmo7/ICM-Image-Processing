"""edge/multi_metrics.py: aggregate of a multi-stream run, the rules/video_w2.yaml E1
flags (with the real-speed validity guard) and the stage percentiles. Plain dicts and
SimpleNamespace fakes only."""
from types import SimpleNamespace as NS

from edge.multi_metrics import aggregate, e1_check, stage_pcts


def per_stream(sid, dropped, p95, lag=0.1, ended="stopped"):
    return {"sid": sid, "dropped": dropped, "p95_close_s": p95, "ended": ended,
            "reconnects": 0, "frames_in": 10, "frames_out": 10, "unsmoothed": 0,
            "in_fps": 25.0, "input_lag_s": lag, "out_fps": 25.0, "kbit_s": 1.0, "p50_close_s": p95,
            "fps": 25.0, "smooth_ms_p95": 3.0, "write_ms_p95": 4.0,
            "smooth_ms_max": 5.0, "write_ms_max": 6.0}


def test_aggregate_labels_short_runs_smoke_and_checks_e1():
    per = [per_stream("a", 0, 0.1), per_stream("b", 2, 0.3)]
    det = NS(batch_ms=[10.0, 20.0], batch_sizes=[2, 2], overruns=0)
    gpu = NS(cpu_by_pid={1: 8.0}, cores=80, own_peak=900.0, baseline=1, peak=2)
    agg = aggregate("t", per, det, gpu, NS(peak=2), 60.0, "time limit", 300.0)
    e = agg["e1"]
    assert e["label"].startswith("smoke") and not e["zero_drops"] and not e["pass"]
    assert e["p95_close_ok"] and e["vram_ok"] and e["cpu_ok"] and e["valid"]
    assert agg["dropped_total"] == 2 and agg["p95_close_s_max"] == 0.3
    assert abs(agg["cpu_pct_of_machine"] - 100 * 8 / (60 * 80)) < 1e-9


def test_e1_needs_real_speed_full_length_and_every_p95():
    ok = [per_stream("a", 0, 0.5), per_stream("b", 0, 1.9)]
    assert e1_check(ok, 10.0, 1400.0, 600.2, "time limit (--seconds)")["pass"]
    slow = [per_stream("a", 0, 0.5, lag=12.0)]   # 98 % of the rate over 600 s, 0 drops
    assert not e1_check(slow, 10.0, 1400.0, 600.2, "time limit")["valid"]
    assert not e1_check([per_stream("a", 0, 0.5, lag=None)], 1, 1, 601, "time limit")["valid"]
    short = [per_stream("a", 0, 0.5, ended="end of input")]
    assert not e1_check(short, 10.0, 1400.0, 600.2, "time limit")["pass"]
    assert not e1_check([per_stream("a", 0, None)], 10.0, 1.0, 601, "time limit")["pass"]
    e = e1_check(ok, 10.0, 1500.0, 600.2, "time limit")    # 1.5 GB strict, GiB lenient
    assert not e["vram_ok"] and e["vram_ok_gib_reading"] and not e["pass"]


def test_stage_percentiles():
    st = stage_pcts([(0.001, 0.002)] * 3)
    assert st["smooth_ms_p50"] == 1.0 and st["write_ms_p95"] == 2.0
    assert stage_pcts([])["smooth_ms_p95"] is None
