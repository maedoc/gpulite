"""Op ABI for the gpulite generic training tape (shared by every backend).

One command = (pipeline id, grid size, 12 u32 args, total thread count).
All tensors live in the `sim` arena (f32 words). `static` holds per-iteration
data, `mf` holds AdamW moments, `out` receives results. See kernels:
  gpulite/shaders_dl/*.wgsl  (WGSL -> Vulkan / wgpu / WebGPU / Metal)
  src/cuda_hip_dl_kernels.hpp (CUDA / HIP)
  gpulite/dl/cpu.py          (numpy interpreter, the CPU backend + oracle)
"""

from __future__ import annotations

import struct

import numpy as np

PID_GEMM = 0
PID_BIN = 1
PID_UN = 2
PID_SMAX = 3
PID_SMAX_BWD = 4
PID_LN = 5
PID_LN_BWD = 6
PID_LN_WGRAD = 7
PID_REDROWS = 8
PID_XENT = 9
PID_ADAMW = 10
PID_XFER = 11
N_PIDS = 12

PID_NAMES = (
    "gemm", "bin", "un", "smax", "smax_bwd", "ln", "ln_bwd", "ln_wgrad",
    "redrows", "xent", "adamw", "xfer",
)

# gemm flag bits
G_TA, G_TB, G_ACC = 1, 2, 4
# bin ops (flag ACC = bit 8)
B_ADD, B_SUB, B_MUL, B_DIV, B_TANH_BWD, B_RELU_BWD, B_GELU_BWD, B_SIG_BWD = range(8)
# un ops (flag ACC = bit 8); AFFINE with alpha == 0 is an exact fill (never reads x, so NaN/Inf-safe)
U_AFFINE, U_TANH, U_RELU, U_GELU, U_SIGMOID, U_EXP, U_LOG, U_SQUARE = range(8)
ACC = 256
# xfer modes
X_STATIC_TO_SIM, X_SIM_TO_OUT, X_SIM_TO_SIM = 0, 1, 2

LN_EPS = 1e-5
MAX_ARGS = 12
PC_WORDS = 64


def fbits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0]


class Cmd:
    """One tape command; `patch` lets multi-iteration replication vary args."""

    __slots__ = ("pid", "args", "total", "patch")

    def __init__(self, pid: int, args, total: int, patch=None):
        a = [int(v) & 0xFFFFFFFF for v in args]
        assert len(a) <= MAX_ARGS, (pid, a)
        a += [0] * (MAX_ARGS - len(a))
        self.pid = int(pid)
        self.args = a
        self.total = max(1, int(total))
        self.patch = patch  # callable(iter_index, args_list) -> None


def pack_cmds(cmds, max_wg_x: int = 65535):
    """Cmd list -> (cmd_meta u32 [n,3], pc_words u32 [n,64])."""
    n = len(cmds)
    meta = np.zeros((n, 3), dtype=np.uint32)
    pc = np.zeros((n, PC_WORDS), dtype=np.uint32)
    for i, c in enumerate(cmds):
        meta[i, 0] = c.pid
        meta[i, 1] = min((c.total + 63) // 64, max_wg_x)
        meta[i, 2] = 0  # pc offset is per-chunk; runners recompute i*256
        pc[i, :MAX_ARGS] = c.args
        pc[i, 12] = c.total
    return meta, pc
