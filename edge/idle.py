"""Idle gate: when nobody has been seen for a while, smooth the background harder.

Rule (rules/video_w2.yaml q2_idle_gate): no person for >= 2 s -> background shrink x16
instead of x8; back to x8 at the FIRST detection that finds a person. Pure Python, no
GPU, so the state machine is unit-tested with made-up detections (tests/test_w2_idle.py).

Why a gate at all: a fixed camera often watches an empty scene (night, breaks). With
nobody to protect, the whole frame is background, and a coarser background costs fewer
bits. Why "back at the first detection" and not after a delay: a worker walking in must
get the normal quality at once; the cost of a false wake-up is only bits.

Conventions (chosen before any run, written here so they cannot drift):
- Time is counted in frames of the stream (media time), never the wall clock, so an
  offline run and the live pipeline make the same decisions on the same frames.
- The stream start counts as "a person was just seen": the gate cannot go idle before
  `idle_s` of media has passed, whatever the first detections say.
- Unknown boxes (None: no detection yet, or the detector failed) count as a person
  (fail open, like edge/run.py): a broken detector must never make the picture coarser.
- update() is called on detection frames BEFORE factor() of the same frame, so a person
  found on frame i already gets the x8 background on frame i.
"""


class IdleGate:
    def __init__(self, fps, idle_s=2.0, down_active=8, down_idle=16):
        self.need = idle_s * fps          # frames without a person before going idle
        self.down_active, self.down_idle = down_active, down_idle
        self.last_person = 0              # stream start = "just seen" (see above)
        self.idle = False
        self.to_idle = []                 # frame indices where the gate went idle
        self.to_active = []               # frame indices of idle -> active switches
        self.idle_frames = 0              # frames coded with the idle factor
        self.frames = 0                   # frames asked about

    def update(self, index, boxes):
        """Feed one detection: boxes = list of person boxes, [] = nobody, None = unknown."""
        if boxes is None or len(boxes) > 0:
            self.last_person = index
            if self.idle:                 # back at the first detection
                self.idle = False
                self.to_active.append(index)

    def factor(self, index):
        """Background shrink factor for frame `index` (frames asked in increasing order)."""
        if not self.idle and index - self.last_person >= self.need:
            self.idle = True
            self.to_idle.append(index)
        self.frames += 1
        self.idle_frames += self.idle
        return self.down_idle if self.idle else self.down_active

    def summary(self):
        """Numbers for the run log: idle share and the switch frames."""
        return {"idle_frames": self.idle_frames, "frames": self.frames,
                "idle_fraction": self.idle_frames / self.frames if self.frames else None,
                "to_idle": self.to_idle, "to_active": self.to_active,
                "need_frames": self.need}
