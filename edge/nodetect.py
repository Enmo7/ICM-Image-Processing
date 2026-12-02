"""No detector at all: the plain hevc_nvenc profile of a multi-stream run (--no-roi).

Why a stand-in and not SharedDetector with an empty predict: week 2 dropped the edge ROI
(results/w2/q1_decision.txt, q3_decision.txt), so the default profile is plain NVENC with
no smoothing and no detector. Timing it with YOLO still loaded would charge the plain
profile for weights, a CUDA context and a batch every 0.5 s it never uses (VRAM is the
binding limit of rules/video_w2.yaml realtime_e1_week2). This class keeps the interface
multi.py and streams.py call (add_stream, predict, start, stop, join, batch_ms,
batch_sizes, overruns) and does nothing: every StreamView stays "no boxes", which the
plain loop ignores (it never smooths and never counts unsmoothed frames).
"""
from edge.batchdetect import StreamView


class NoDetector:
    def __init__(self):
        self.views, self.batch_ms, self.batch_sizes, self.overruns = [], [], [], 0

    def add_stream(self, sid):
        view = StreamView(sid)
        view.offer = lambda index, frame: None      # nobody takes frames: keep no reference
        self.views.append(view)
        return view

    def predict(self, frames):                       # the warm-up call of multi.run
        return [[] for _ in frames]

    def start(self):
        pass

    def stop(self):
        pass

    def join(self, timeout=None):
        pass
