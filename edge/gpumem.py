"""GPU memory readings: whole card (nvidia-smi) and this pipeline's own processes.

Why two: the card is shared with another live program. During the second 3-minute
run that program alone grew from ~1.0 GB to ~2.4 GB, so "card peak - card idle" said
+2.1 GB although our processes held far less. nvidia-smi cannot split it per process
on Windows (WDDM reports N/A), but Windows' own performance counter
"GPU Process Memory(pid_*)\\Dedicated Usage" can, and it also sees the NVDEC/NVENC
memory of the ffmpeg children, which torch's counters never see.
"""
import subprocess
import sys

PS = ("Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction "
      "SilentlyContinue | % { $_.CounterSamples } | % { $_.InstanceName + ' ' + "
      "[int64]$_.CookedValue }")


def gpu_used_mib():
    """Memory used on the whole of GPU 0 in MiB, or None if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def parse_counter(text, pids):
    """Sum in MiB of the lines 'pid_<pid>_luid_..._phys_0 <bytes>' whose pid is in pids."""
    total = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].startswith("pid_"):
            if int(parts[0].split("_")[1]) in pids:
                total += int(parts[1])
    return total / 2 ** 20


def own_gpu_mib(pids):
    """Dedicated GPU memory of the given processes in MiB (Windows only, else None)."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", PS],
                             capture_output=True, text=True, timeout=20).stdout
        return parse_counter(out, set(pids))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
