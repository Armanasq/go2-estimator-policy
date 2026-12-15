"""GPU1-only rule for EGL rendering. MuJoCo's EGL picks a GPU itself (CUDA_VISIBLE_DEVICES does not apply to EGL). Call
check() after the first frame is rendered: it reads nvidia-smi's process table and stops the program if this process holds a
context on any GPU other than index 1. Measured 15 Dec 08:33: the default EGL device on this machine is GPU1 (bus 41:00.0)."""
import os, subprocess, sys


def gpus_of(pid):
    out = subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout
    g = set()
    for line in out.splitlines():
        p = line.replace('|', ' ').split()
        if len(p) >= 5 and p[0].isdigit() and p[3] == str(pid):
            g.add(int(p[0]))
    return g


def check():
    """The allowed GPU is index 1 on the machine this was written for; set EGL_GUARD_GPU to another index elsewhere, or
    to 'off' on a machine where no GPU is reserved for other work."""
    want = os.environ.get('EGL_GUARD_GPU', '1')
    if want == 'off':
        return None
    g = gpus_of(os.getpid())
    if g != {int(want)}:
        sys.exit(f'egl_guard: this process renders on GPU(s) {sorted(g)}, not GPU{want} only; stopping')
    return g
