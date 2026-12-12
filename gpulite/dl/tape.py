"""Tape builder with tape-level reverse-mode autodiff.

Forward code is written once (python); `backward()` emits VJP commands in the
same op ABI, so every backend (numpy / WGSL / CUDA) executes identical tapes.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import ops as O
from .ops import Cmd, fbits


class T:
    __slots__ = ("off", "shape", "size", "rg", "name", "grad")

    def __init__(self, off, shape, rg=False, name=""):
        self.off = int(off)
        self.shape = tuple(int(s) for s in shape)
        self.size = int(np.prod(self.shape)) if self.shape else 1
        self.rg = bool(rg)
        self.name = name
        self.grad = None


class Tape:
    def __init__(self):
        self.pre, self.iter_cmds, self.post = [], [], []
        self.n_iter = 1
        self.static = np.zeros(1, np.float32)
        self.sim_init = np.zeros(0, np.float32)
        self.sim_total = 0
        self.mf_total = 0
        self.out_total = 0
        self.meta = {}

    def expand(self):
        cmds = list(self.pre)
        for k in range(self.n_iter):
            for c in self.iter_cmds:
                if c.patch is None:
                    cmds.append(c)
                else:
                    a = list(c.args)
                    c.patch(k, a)
                    cmds.append(Cmd(c.pid, a, c.total))
        cmds += self.post
        return cmds

    def n_cmds(self):
        return len(self.pre) + self.n_iter * len(self.iter_cmds) + len(self.post)


class Graph:
    def __init__(self):
        self.cur = 0
        self.cmds: list[Cmd] = []
        self.nodes = []
        self.params: list[T] = []
        self._init: list[tuple[int, np.ndarray]] = []
        self.P = None  # total param words (set by seal)
        self.data_tensors: list[tuple[T, int]] = []  # (tensor, offset in per-iter static block)
        self.data_block = 0
        self._grad_begin = None

    # ---- allocation -------------------------------------------------------
    def _alloc(self, n):
        off = self.cur
        self.cur += (int(n) + 3) & ~3
        return off

    def param(self, name, shape, init):
        assert self.P is None, "params must precede seal()"
        t = T(self._alloc(int(np.prod(shape))), shape, True, name)
        self.params.append(t)
        self._init.append((t.off, np.asarray(init, np.float32).reshape(-1)))
        return t

    def seal(self):
        self.P = self.cur
        self.cur += self.P  # param-grad block [P, 2P)
        for p in self.params:
            g = T(p.off + self.P, p.shape, False, p.name + ".g")
            p.grad = g

    def tensor(self, shape, name="", rg=False):
        assert self.P is not None
        return T(self._alloc(int(np.prod(shape))), shape, rg, name)

    def data(self, name, shape):
        t = self.tensor(shape, name, False)
        size = t.size
        off = self.data_block
        self.data_block += size
        self.data_tensors.append((t, off))
        self._emit_load(t, off)
        return t

    def _emit_load(self, t, blk_off):
        def patch(k, a, _b=blk_off):
            a[1] = _b + k * self._blk_stride

        self.cmds.append(Cmd(O.PID_XFER, [O.X_STATIC_TO_SIM, blk_off, t.off, t.size], t.size, patch))

    def finalize_data(self):
        self._blk_stride = self.data_block

    _blk_stride = 0

    # ---- raw emitters -----------------------------------------------------
    def _e(self, pid, args, total, patch=None):
        self.cmds.append(Cmd(pid, args, total, patch))

    def zero(self, off, n):
        self._e(O.PID_UN, [off, off, n, O.U_AFFINE, fbits(0.0), fbits(0.0)], n)

    def _gemm(self, oa, ob, oc, M, N, K, batch, fl, alpha):
        self._e(O.PID_GEMM, [oa, ob, oc, M, N, K, batch, fl, fbits(alpha)], batch * M * N)

    def _acc_copy(self, src_off, dst_off, n, alpha=1.0):
        self._e(O.PID_UN, [src_off, dst_off, n, O.U_AFFINE | O.ACC, fbits(alpha), fbits(0.0)], n)

    def _g(self, t):
        if t.grad is None:
            t.grad = T(self._alloc(t.size), t.shape, False, t.name + ".g")
        return t.grad

    # ---- forward ops ------------------------------------------------------
    def view(self, t, elem_off, shape):
        v = T(t.off + elem_off, shape, t.rg, t.name + ".view")
        assert elem_off + v.size <= t.size
        return v

    def matmul_acc(self, C, A, B, M, N, K, batch=1, tA=False, tB=False, alpha=1.0):
        """C += alpha * op(A) op(B) in place (C keeps its identity for autodiff)."""
        return self.matmul(A, B, M, N, K, batch, tA, tB, alpha, out=C)

    def matmul(self, A, B, M, N, K, batch=1, tA=False, tB=False, alpha=1.0, name="", out=None):
        if out is None:
            C = self.tensor((batch, M, N), name, A.rg or B.rg)
        else:
            C = out
            C.rg = C.rg or A.rg or B.rg
        fl = (O.G_TA if tA else 0) | (O.G_TB if tB else 0) | (O.G_ACC if out is not None else 0)
        self._gemm(A.off, B.off, C.off, M, N, K, batch, fl, alpha)

        def bwd():
            dC = C.grad
            if A.rg:
                dA = self._g(A)
                if not tA:
                    self._gemm(dC.off, B.off, dA.off, M, K, N, batch, O.G_ACC | (0 if tB else O.G_TB), alpha)
                else:
                    self._gemm(B.off, dC.off, dA.off, K, M, N, batch, O.G_ACC | (O.G_TA if tB else 0) | O.G_TB, alpha)
            if B.rg:
                dB = self._g(B)
                if not tB:
                    self._gemm(A.off, dC.off, dB.off, K, N, M, batch, O.G_ACC | (0 if tA else O.G_TA), alpha)
                else:
                    self._gemm(dC.off, A.off, dB.off, N, K, M, batch, O.G_ACC | O.G_TA | (O.G_TB if tA else 0), alpha)

        self.nodes.append((C, bwd))
        return C

    def linear(self, x, W, b=None, name=""):
        rows, K = x.shape
        N = W.shape[-1]
        y = self.matmul(x, W, rows, N, K, 1, name=name)
        y.shape = (rows, N)
        if b is not None:
            self._e(O.PID_BIN, [y.off, b.off, y.off, y.size, O.B_ADD, N, fbits(1.0)], y.size)

            def bwd_b():
                if b.rg:
                    self._e(O.PID_REDROWS, [y.grad.off, self._g(b).off, rows, N, 1, fbits(1.0)], N)

            self.nodes.append((y, bwd_b))
        return y

    def add(self, a, b, alpha=1.0, name=""):
        n = a.size
        c = self.tensor(a.shape, name, a.rg or b.rg)
        self._e(O.PID_BIN, [a.off, b.off, c.off, n, O.B_ADD, b.size, fbits(alpha)], n)

        def bwd():
            if a.rg:
                self._acc_copy(c.grad.off, self._g(a).off, n)
            if b.rg:
                if b.size == n:
                    self._acc_copy(c.grad.off, self._g(b).off, n, alpha)
                else:
                    self._e(O.PID_REDROWS, [c.grad.off, self._g(b).off, n // b.size, b.size, 1, fbits(alpha)], b.size)

        self.nodes.append((c, bwd))
        return c

    def mul(self, a, b, alpha=1.0, name=""):
        assert a.size == b.size
        n = a.size
        c = self.tensor(a.shape, name, a.rg or b.rg)
        self._e(O.PID_BIN, [a.off, b.off, c.off, n, O.B_MUL, n, fbits(alpha)], n)

        def bwd():
            if a.rg:
                self._e(O.PID_BIN, [c.grad.off, b.off, self._g(a).off, n, O.B_MUL | O.ACC, n, fbits(alpha)], n)
            if b.rg:
                self._e(O.PID_BIN, [c.grad.off, a.off, self._g(b).off, n, O.B_MUL | O.ACC, n, fbits(alpha)], n)

        self.nodes.append((c, bwd))
        return c

    def scale(self, a, alpha, name=""):
        c = self.tensor(a.shape, name, a.rg)
        self._e(O.PID_UN, [a.off, c.off, a.size, O.U_AFFINE, fbits(alpha), fbits(0.0)], a.size)

        def bwd():
            if a.rg:
                self._acc_copy(c.grad.off, self._g(a).off, a.size, alpha)

        self.nodes.append((c, bwd))
        return c

    def act(self, x, kind, name=""):
        y = self.tensor(x.shape, name, x.rg)
        uop = {"tanh": O.U_TANH, "relu": O.U_RELU, "gelu": O.U_GELU, "sigmoid": O.U_SIGMOID}[kind]
        bop = {"tanh": O.B_TANH_BWD, "relu": O.B_RELU_BWD, "gelu": O.B_GELU_BWD, "sigmoid": O.B_SIG_BWD}[kind]
        src_is_x = kind in ("relu", "gelu")
        self._e(O.PID_UN, [x.off, y.off, x.size, uop, 0, 0], x.size)

        def bwd():
            if x.rg:
                ref = x if src_is_x else y
                self._e(O.PID_BIN, [y.grad.off, ref.off, self._g(x).off, x.size, bop | O.ACC, x.size, fbits(1.0)], x.size)

        self.nodes.append((y, bwd))
        return y

    def softmax(self, x, scale=1.0, name=""):
        rows, cols = x.shape
        y = self.tensor(x.shape, name, x.rg)
        self._e(O.PID_SMAX, [x.off, y.off, rows, cols, fbits(scale)], rows)

        def bwd():
            if x.rg:
                self._e(O.PID_SMAX_BWD, [y.off, y.grad.off, self._g(x).off, rows, cols, fbits(scale), 1], rows)

        self.nodes.append((y, bwd))
        return y

    def layernorm(self, x, gamma, beta, name=""):
        rows, cols = x.shape
        y = self.tensor(x.shape, name, True)
        stats = self._alloc(2 * rows)
        self._e(O.PID_LN, [x.off, gamma.off, beta.off, y.off, stats, rows, cols], rows)

        def bwd():
            dy = y.grad
            if x.rg:
                self._e(O.PID_LN_BWD, [x.off, gamma.off, dy.off, self._g(x).off, stats, rows, cols, 1], rows)
            self._e(O.PID_LN_WGRAD, [x.off, dy.off, stats, gamma.grad.off, beta.grad.off, rows, cols], cols)

        self.nodes.append((y, bwd))
        return y

    def xent(self, logits, labels, name="loss", weight=1.0):
        """Weighted mean cross-entropy; returns scalar loss tensor (size 1)."""
        rows, cols = logits.shape
        dl = self.tensor((rows, cols), "dlogits")
        lrow = self.tensor((rows,), "loss_rows")
        loss = self.tensor((1,), name)
        self._e(O.PID_XENT, [logits.off, labels.off, dl.off, lrow.off, rows, cols, fbits(weight / rows)], rows)
        self._e(O.PID_REDROWS, [lrow.off, loss.off, rows, 1, 0, fbits(weight / rows)], 1)

        def bwd():
            if logits.rg:
                self._acc_copy(dl.off, self._g(logits).off, rows * cols)

        self.nodes.append((loss, bwd))
        loss.grad = True  # sentinel so the node is visited
        return loss

    # ---- backward / optimizer --------------------------------------------
    def backward(self):
        gb = self.cur
        zero_idx = len(self.cmds)
        self._e(O.PID_UN, [0, 0, 1, O.U_AFFINE, 0, 0], 1)  # placeholder (zero lazily-allocated grads)
        self.zero(self.P, self.P)  # param grads
        for t, fn in reversed(self.nodes):
            if t.grad is not None:
                fn()
        n = self.cur - gb
        c = self.cmds[zero_idx]
        self.cmds[zero_idx] = Cmd(O.PID_UN, [gb, gb, n, O.U_AFFINE, fbits(0.0), fbits(0.0)], n)

    def adam(self, lr_fn: Callable[[int], float], betas=(0.9, 0.99), eps=1e-8, wd=0.0):
        b1, b2 = betas
        P = self.P

        def patch(k, a):
            t = k + 1
            a[5] = fbits(lr_fn(k))
            a[10] = fbits(1.0 / (1.0 - b1 ** t))
            a[11] = fbits(1.0 / (1.0 - b2 ** t))

        self._e(O.PID_ADAMW, [0, P, 0, P, P, fbits(1e-3), fbits(b1), fbits(b2), fbits(eps), fbits(wd), 0, 0], P, patch)

    def log_loss(self, loss):
        """Append per-iteration loss to out[k]."""
        self._e(O.PID_XFER, [O.X_SIM_TO_OUT, loss.off, 0, 1], 1, lambda k, a: a.__setitem__(2, k))

    # ---- packaging --------------------------------------------------------
    def build(self, static_blocks, n_iter, final_out=None, store_params=True):
        """static_blocks: list (per iteration) of {name: array}. Returns Tape."""
        self.finalize_data()
        tp = Tape()
        tp.n_iter = n_iter
        names = [t.name for t, _ in self.data_tensors]
        if n_iter and static_blocks:
            rows = []
            for k in range(n_iter):
                blk = static_blocks[k % len(static_blocks)]
                rows.append(np.concatenate([np.asarray(blk[nm], np.float32).reshape(-1) for nm in names]))
            tp.static = np.concatenate(rows).astype(np.float32)
        init = np.zeros(self.P, np.float32)
        for off, arr in self._init:
            init[off:off + arr.size] = arr
        tp.sim_init = init
        tp.iter_cmds = list(self.cmds)
        out_total = n_iter
        if store_params:
            tp.post = [Cmd(O.PID_XFER, [O.X_SIM_TO_OUT, 0, n_iter, self.P], self.P)]
            out_total += self.P
        if final_out is not None:
            tp.post.append(Cmd(O.PID_XFER, [O.X_SIM_TO_OUT, final_out.off, out_total, final_out.size], final_out.size))
            tp.meta["final_out_off"] = out_total
            out_total += final_out.size
        tp.sim_total = self.cur
        tp.mf_total = 2 * self.P
        tp.out_total = max(out_total, 1)
        tp.meta.update(P=self.P, n_iter=n_iter)
        return tp
