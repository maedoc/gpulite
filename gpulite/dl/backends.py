"""Backend dispatch for generic training tapes."""

from __future__ import annotations

import time

import numpy as np

from . import ops as O
from .cpu import run_tape as _run_numpy

NATIVE = ("vulkan", "metal", "cuda", "hip")


def tape_arrays(tape):
    """Expand + pack a Tape once (cached) into the flat arrays every runner consumes."""
    cached = getattr(tape, "_packed", None)
    if cached is None:
        cmds = tape.expand()
        meta, pc = O.pack_cmds(cmds)
        cached = (np.ascontiguousarray(tape.static, np.float32).reshape(-1),
                  np.ascontiguousarray(tape.sim_init, np.float32).reshape(-1),
                  meta, pc, int(tape.sim_total), int(tape.mf_total), int(tape.out_total))
        tape._packed = cached
    return cached


def available_backends():
    import gpulite
    names = ["cpu"]
    for d in gpulite.available_devices():
        b = d["backend"]
        if b != "cpu" and b not in names:
            names.append(b)
    return names


def run_tape(tape, backend: str = "cpu", device_index: int = -1):
    """Run a tape; returns dict(out=float32[...], timings={...}, device_name=...)."""
    t0 = time.perf_counter()
    if backend == "cpu":
        res = _run_numpy(tape, np.float32)
        res.pop("arena", None)
    elif backend in NATIVE:
        from gpulite import _gpulite_cpp
        args = tape_arrays(tape)
        fn = getattr(_gpulite_cpp, f"run_tape_{backend}")
        res = fn(*args, int(device_index))
    elif backend == "wgpu":
        from gpulite.wgpu_native_runner import run_tape_wgpu
        res = run_tape_wgpu(tape_arrays(tape), device_index)
    elif backend == "webgpu":
        from gpulite.webgpu_runner import run_tape_webgpu_sync
        res = run_tape_webgpu_sync(tape_arrays(tape))
    else:
        raise ValueError(f"Unknown tape backend {backend!r}")
    res["wall_s"] = time.perf_counter() - t0
    res["backend"] = backend
    return res


async def arun_tape(tape, backend: str = "cpu", device_index: int = -1):
    """Async variant: also supports the browser backend ("webgpu", JupyterLite only)."""
    if backend == "webgpu":
        from gpulite.webgpu_runner import run_tape_webgpu
        t0 = time.perf_counter()
        res = await run_tape_webgpu(tape_arrays(tape))
        res["wall_s"] = time.perf_counter() - t0
        res["backend"] = "webgpu"
        return res
    return run_tape(tape, backend, device_index)
