"""edge/: drop-and-count queue, credential masking, matched recall (synthetic data)."""
import threading

import numpy as np

from edge.camera import is_live, mask, read_env
from edge.dropqueue import DropQueue
from edge.match import matched, recall_by_bin


def test_queue_drops_oldest_and_counts():
    q = DropQueue(3)
    drops = [q.put(i) for i in range(5)]
    assert drops == [0, 0, 0, 1, 1]
    assert (q.dropped, q.put_count, len(q)) == (2, 5, 3)
    assert [q.get(0), q.get(0), q.get(0)] == [2, 3, 4]       # newest kept, in order


def test_queue_put_never_blocks_and_close_releases_consumer():
    q = DropQueue(1)
    for i in range(1000):                    # no consumer at all: must not block
        q.put(i)
    assert q.dropped == 999 and q.get(0) == 999
    got = []
    t = threading.Thread(target=lambda: got.append(q.get(timeout=5)))
    t.start()
    q.close()
    t.join(2)
    assert got == [None] and not t.is_alive()


def test_mask_hides_user_and_password():
    url = "rtsp://admin:S3cr@t:x@10.0.0.9:554/Streaming/Channels/501"
    out = mask(f"[rtsp @ 0x1] {url}: Connection refused")
    assert "admin" not in out and "S3cr" not in out
    assert "rtsp://***@10.0.0.9:554/Streaming/Channels/501" in out


def test_mask_leaves_plain_text_and_files_alone():
    assert mask("F:/clips/a b.mp4 at 30 fps") == "F:/clips/a b.mp4 at 30 fps"
    assert mask("rtsp://10.0.0.9/x") == "rtsp://10.0.0.9/x"


def test_read_env_keeps_special_characters(tmp_path):
    p = tmp_path / "cam.env"
    p.write_text("# comment\n\nICM_CAMERA_URL='rtsp://u:p$#1@h/x'\nOTHER=1\n")
    assert read_env(p) == {"ICM_CAMERA_URL": "rtsp://u:p$#1@h/x", "OTHER": "1"}


def test_is_live():
    assert is_live("rtsp://h/x") and not is_live("F:/a.mp4")


def test_matched_is_one_to_one():
    ref = [(0, 0, 10, 10), (1, 1, 11, 11)]   # two near-identical people
    assert matched(ref, [(0, 0, 10, 10)]).sum() == 1
    assert matched(ref, [(0, 0, 10, 10), (1, 1, 11, 11)]).all()
    assert not matched(ref, [(50, 50, 60, 60)]).any()
    assert not matched(ref, np.zeros((0, 4))).any()


def test_recall_by_bin_counts_per_size():
    ref = [(0, 0, 10, 10), (100, 100, 150, 150), (200, 0, 400, 300)]  # S, M, L
    test = [(0, 0, 10, 10), (200, 0, 400, 300)]                      # medium lost
    r = recall_by_bin([(ref, test)])
    assert r == {"small": (1, 1), "medium": (0, 1), "large": (1, 1), "all": (2, 3)}


def test_gpu_counter_sums_only_our_pids():
    from edge.gpumem import parse_counter
    text = ("pid_10_luid_0x0_0x1_phys_0 104857600\n"      # 100 MiB, ours
            "pid_11_luid_0x0_0x1_phys_0 52428800\n"       # 50 MiB, ours
            "pid_99_luid_0x0_0x1_phys_0 1073741824\n"     # someone else's program
            "garbage line\n")
    assert parse_counter(text, {10, 11}) == 150
    assert parse_counter(text, set()) == 0
