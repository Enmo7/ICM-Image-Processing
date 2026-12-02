"""Idle gate state machine (edge/idle.py), rules/video_w2.yaml q2: made-up detections."""
from edge.idle import IdleGate


def run(gate, detections, n_frames, every):
    """Feed detections on every `every`-th frame, as edge/offline.py does; factors."""
    out = []
    for i in range(n_frames):
        if i % every == 0:
            gate.update(i, detections.get(i, []))
        out.append(gate.factor(i))
    return out


def test_goes_idle_only_after_two_seconds_without_a_person():
    gate = IdleGate(fps=10)                      # 2 s = 20 frames
    f = run(gate, {0: [(0, 0, 5, 5)]}, 40, every=5)
    assert f[:20] == [8] * 20                    # frames 0..19: person seen at 0
    assert f[20:] == [16] * 20                   # frame 20 = 2 s after the last person
    assert gate.to_idle == [20] and gate.to_active == []


def test_stream_start_counts_as_just_seen():
    gate = IdleGate(fps=10)
    f = run(gate, {}, 25, every=5)               # nobody at all
    assert f[:20] == [8] * 20 and f[20:] == [16] * 5


def test_back_at_the_first_detection_on_that_same_frame():
    gate = IdleGate(fps=10)
    f = run(gate, {30: [(1, 1, 4, 4)]}, 40, every=5)
    assert f[29] == 16 and f[30] == 8            # update() runs before factor()
    assert gate.to_active == [30]
    assert f[30:] == [8] * 10                    # 10 frames later: still < 2 s


def test_unknown_boxes_count_as_a_person_fail_open():
    gate = IdleGate(fps=10)
    for i in range(30):
        if i % 5 == 0:
            gate.update(i, None)                 # detector failed every time
        assert gate.factor(i) == 8


def test_summary_counts_idle_frames():
    gate = IdleGate(fps=10)
    run(gate, {}, 30, every=5)
    s = gate.summary()
    assert s["idle_frames"] == 10 and s["frames"] == 30
    assert abs(s["idle_fraction"] - 1 / 3) < 1e-12
