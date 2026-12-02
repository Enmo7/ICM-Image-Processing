"""scripts/w2/q3_arms.py and q3_bytes.totals: arms, paths, argv, done-ness (no media)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "w2"))
import q3_arms                                                  # noqa: E402
from q3_bytes import totals                                     # noqa: E402


def test_arms_match_the_rule():
    q = q3_arms.Q3
    assert [(w.name, i, c) for w, i, c, _ in q.values()] == [
        ("yolo26s.pt", 1280, 0.25), ("yolo11s.pt", 1280, 0.25), ("yolo26s.pt", 1280, 0.10)]
    assert q3_arms.CQS == [26, 30, 34, 38, 42]
    # primary judge = the other model family; "other" judge = the remaining one
    assert q3_arms.PRIMARY == {"w2_q3A": "yolo11m_person", "w2_q3B": "yolo26m_person",
                               "w2_q3C": "yolo11m_person"}
    assert all(q3_arms.OTHER[c] != q3_arms.PRIMARY[c] for c in q)


def test_encode_argv_carries_detector_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(q3_arms, "ENC", tmp_path)
    monkeypatch.setattr(q3_arms, "source_path", lambda a: Path(f"/src/{a}.mp4"))
    argv = q3_arms.encode_argv("hik_exit", "w2_q3C")
    val = lambda k: argv[argv.index(k) + 1]
    assert val("--imgsz") == "1280" and val("--conf") == "0.1"
    assert val("--weights").endswith("yolo26s.pt") and val("--seconds") == "180"
    assert val("--arm") == "roi:cq26,cq30,cq34,cq38,cq42" and "--multi" in argv
    assert Path(val("--boxes")) == tmp_path / "hik_exit" / "q3C" / "boxes.json"
    one = q3_arms.encode_argv("pub_reus", "w2_q3B", out=tmp_path / "x", cqs=[38])
    assert "--multi" not in one and "--seconds" not in one
    assert Path(one[one.index("--out") + 1]) == tmp_path / "x"


def test_is_done_needs_every_cq_complete(monkeypatch, tmp_path):
    monkeypatch.setattr(q3_arms, "ENC", tmp_path)
    d = tmp_path / "pub_reus" / "q3A"
    d.mkdir(parents=True)
    assert not q3_arms.is_done("pub_reus", "w2_q3A")
    written = {f"roi_cq{q}": 100 for q in q3_arms.CQS}
    for q in q3_arms.CQS:
        (d / f"roi_cq{q}.hevc").write_bytes(b"x")
    (d / "job.json").write_text(json.dumps({"source_frames": 100, "written": written}))
    assert q3_arms.is_done("pub_reus", "w2_q3A")
    written["roi_cq42"] = 99                                   # one stream cut short
    (d / "job.json").write_text(json.dumps({"source_frames": 100, "written": written}))
    assert not q3_arms.is_done("pub_reus", "w2_q3A")


def test_units_mix_q3_arms_and_the_plain_grid(monkeypatch, tmp_path):
    monkeypatch.setattr(q3_arms, "ENC", tmp_path)
    u = q3_arms.units("cam402", ["w2_plain", "w2_q3A"])
    assert [s for c, s, _ in u if c == "w2_plain"] == [f"cq{q}" for q in
                                                        (26, 30, 34, 38, 42, 46, 50)]
    assert u[-1][2] == tmp_path / "cam402" / "q3A" / "roi_cq42.hevc"


def test_totals_sum_bytes_per_setting_over_a_group():
    rates = {"a": {"w2_plain/cq38": {"bytes": 10}, "w2_q3A/cq38": {"bytes": 4}},
             "b": {"w2_plain/cq38": {"bytes": 30}, "w2_q3A/cq38": {"bytes": 6}}}
    assert totals(rates, ["a", "b"]) == {"w2_plain/cq38": 40, "w2_q3A/cq38": 10}
    assert totals(rates, ["b"])["w2_q3A/cq38"] == 6
