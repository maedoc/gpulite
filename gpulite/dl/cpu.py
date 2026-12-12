"""Numpy interpreter for the gpulite training tape (CPU backend + parity oracle)."""

from __future__ import annotations

import time

import numpy as np

from . import ops as O


def _gelu(x):
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def _gelu_grad(x):
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3 * 0.044715 * x * x)


def run_cmds(cmds, static, arena, mf, out):
    """Execute commands in order over numpy arenas (float32 or float64)."""
    f = lambda u: O.bits_f(u)
    dt = arena.dtype
    for c in cmds:
        a = c.args
        p = c.pid
        if p == O.PID_GEMM:
            oa, ob, oc, M, N, K, batch, fl, al = a[:9]
            alpha = f(al)
            A = arena[oa:oa + batch * M * K]
            A = A.reshape(batch, K, M).transpose(0, 2, 1) if fl & O.G_TA else A.reshape(batch, M, K)
            B = arena[ob:ob + batch * K * N]
            B = B.reshape(batch, N, K).transpose(0, 2, 1) if fl & O.G_TB else B.reshape(batch, K, N)
            R = alpha * np.matmul(A, B)
            C = arena[oc:oc + batch * M * N].reshape(batch, M, N)
            if fl & O.G_ACC:
                C += R.astype(dt)
            else:
                C[...] = R.astype(dt)
        elif p == O.PID_BIN:
            oa, ob, oc, n, op, nb, al = a[:7]
            alpha = f(al)
            fl = op & ~0xFF
            op &= 0xFF
            x = arena[oa:oa + n]
            nb = nb or n
            y = arena[ob:ob + nb]
            if nb != n:
                y = np.tile(y, n // nb)
            if op == O.B_ADD:
                r = x + alpha * y
            elif op == O.B_SUB:
                r = x - alpha * y
            elif op == O.B_MUL:
                r = alpha * x * y
            elif op == O.B_DIV:
                r = alpha * x / y
            elif op == O.B_TANH_BWD:
                r = alpha * x * (1.0 - y * y)
            elif op == O.B_RELU_BWD:
                r = alpha * x * (y > 0)
            elif op == O.B_GELU_BWD:
                r = alpha * x * _gelu_grad(y)
            elif op == O.B_SIG_BWD:
                r = alpha * x * y * (1.0 - y)
            else:
                raise ValueError(op)
            if fl & O.ACC:
                arena[oc:oc + n] += r.astype(dt)
            else:
                arena[oc:oc + n] = r.astype(dt)
        elif p == O.PID_UN:
            oa, oc, n, op, al, be = a[:6]
            alpha, beta = f(al), f(be)
            fl = op & ~0xFF
            op &= 0xFF
            x = arena[oa:oa + n]
            if op == O.U_AFFINE:
                r = np.full_like(x, beta) if alpha == 0.0 else alpha * x + beta
            elif op == O.U_TANH:
                r = np.tanh(x)
            elif op == O.U_RELU:
                r = np.maximum(x, 0)
            elif op == O.U_GELU:
                r = _gelu(x)
            elif op == O.U_SIGMOID:
                r = 1.0 / (1.0 + np.exp(-x))
            elif op == O.U_EXP:
                r = np.exp(x)
            elif op == O.U_LOG:
                r = np.log(x)
            elif op == O.U_SQUARE:
                r = x * x
            else:
                raise ValueError(op)
            if fl & O.ACC:
                arena[oc:oc + n] += r.astype(dt)
            else:
                arena[oc:oc + n] = r.astype(dt)
        elif p == O.PID_SMAX:
            ox, oy, rows, cols, sc = a[:5]
            x = arena[ox:ox + rows * cols].reshape(rows, cols) * f(sc)
            e = np.exp(x - x.max(axis=1, keepdims=True))
            arena[oy:oy + rows * cols] = (e / e.sum(axis=1, keepdims=True)).reshape(-1).astype(dt)
        elif p == O.PID_SMAX_BWD:
            oy, ody, odx, rows, cols, sc, acc = a[:7]
            y = arena[oy:oy + rows * cols].reshape(rows, cols)
            dy = arena[ody:ody + rows * cols].reshape(rows, cols)
            dx = f(sc) * y * (dy - (dy * y).sum(axis=1, keepdims=True))
            if acc:
                arena[odx:odx + rows * cols] += dx.reshape(-1).astype(dt)
            else:
                arena[odx:odx + rows * cols] = dx.reshape(-1).astype(dt)
        elif p == O.PID_LN:
            ox, og, ob, oy, os_, rows, cols = a[:7]
            x = arena[ox:ox + rows * cols].reshape(rows, cols)
            mu = x.mean(axis=1, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
            rs = 1.0 / np.sqrt(var + O.LN_EPS)
            y = (x - mu) * rs * arena[og:og + cols] + arena[ob:ob + cols]
            arena[oy:oy + rows * cols] = y.reshape(-1).astype(dt)
            st = arena[os_:os_ + 2 * rows].reshape(rows, 2)
            st[:, 0] = mu[:, 0]
            st[:, 1] = rs[:, 0]
        elif p == O.PID_LN_BWD:
            ox, og, ody, odx, os_, rows, cols, acc = a[:8]
            x = arena[ox:ox + rows * cols].reshape(rows, cols)
            st = arena[os_:os_ + 2 * rows].reshape(rows, 2)
            xh = (x - st[:, :1]) * st[:, 1:2]
            g = arena[ody:ody + rows * cols].reshape(rows, cols) * arena[og:og + cols]
            dx = st[:, 1:2] * (g - g.mean(axis=1, keepdims=True) - xh * (g * xh).mean(axis=1, keepdims=True))
            if acc:
                arena[odx:odx + rows * cols] += dx.reshape(-1).astype(dt)
            else:
                arena[odx:odx + rows * cols] = dx.reshape(-1).astype(dt)
        elif p == O.PID_LN_WGRAD:
            ox, ody, os_, odg, odb, rows, cols = a[:7]
            x = arena[ox:ox + rows * cols].reshape(rows, cols)
            st = arena[os_:os_ + 2 * rows].reshape(rows, 2)
            xh = (x - st[:, :1]) * st[:, 1:2]
            dy = arena[ody:ody + rows * cols].reshape(rows, cols)
            arena[odg:odg + cols] += (dy * xh).sum(axis=0).astype(dt)
            arena[odb:odb + cols] += dy.sum(axis=0).astype(dt)
        elif p == O.PID_REDROWS:
            oi, oo, rows, cols, acc, al = a[:6]
            r = f(al) * arena[oi:oi + rows * cols].reshape(rows, cols).sum(axis=0)
            if acc:
                arena[oo:oo + cols] += r.astype(dt)
            else:
                arena[oo:oo + cols] = r.astype(dt)
        elif p == O.PID_XENT:
            ol, olab, odl, oloss, rows, cols, sc = a[:7]
            z = arena[ol:ol + rows * cols].reshape(rows, cols)
            lab = arena[olab:olab + rows].astype(np.int64)
            zm = z - z.max(axis=1, keepdims=True)
            e = np.exp(zm)
            s = e.sum(axis=1, keepdims=True)
            idx = np.arange(rows)
            arena[oloss:oloss + rows] = (np.log(s[:, 0]) - zm[idx, lab]).astype(dt)
            d = e / s
            d[idx, lab] -= 1.0
            arena[odl:odl + rows * cols] = (d * f(sc)).reshape(-1).astype(dt)
        elif p == O.PID_ADAMW:
            ow, og, om, ov, n, lr, b1, b2, eps, wd, bc1, bc2 = a[:12]
            lr, b1, b2, eps, wd, bc1, bc2 = map(f, (lr, b1, b2, eps, wd, bc1, bc2))
            g = arena[og:og + n]
            m = mf[om:om + n]
            v = mf[ov:ov + n]
            m[...] = b1 * m + (1.0 - b1) * g
            v[...] = b2 * v + (1.0 - b2) * g * g
            w = arena[ow:ow + n]
            w -= (lr * ((m * bc1) / (np.sqrt(v * bc2) + eps) + wd * w)).astype(dt)
        elif p == O.PID_XFER:
            mode, so, do, n = a[:4]
            if mode == O.X_STATIC_TO_SIM:
                arena[do:do + n] = static[so:so + n]
            elif mode == O.X_SIM_TO_OUT:
                out[do:do + n] = arena[so:so + n]
            else:
                arena[do:do + n] = arena[so:so + n].copy()
        else:
            raise ValueError(f"bad pid {p}")


def run_tape(tape, dtype=np.float32):
    """Run a built Tape on the numpy CPU backend. Returns dict like GPU runners."""
    t0 = time.perf_counter()
    arena = np.zeros(tape.sim_total, dtype=dtype)
    arena[: tape.sim_init.size] = tape.sim_init
    mf = np.zeros(max(1, tape.mf_total), dtype=dtype)
    out = np.zeros(max(1, tape.out_total), dtype=dtype)
    static = tape.static.astype(dtype)
    cmds = tape.expand()
    run_cmds(cmds, static, arena, mf, out)
    return {
        "out": out.astype(np.float32),
        "arena": arena,
        "device_name": "numpy-cpu",
        "timings": {"gpu_exec_map_s": time.perf_counter() - t0, "init_compile_s": 0.0},
    }
