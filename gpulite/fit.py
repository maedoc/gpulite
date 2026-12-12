"""Batched FC/FCD fitting of the 76-region MPR model on any gpulite sweep backend.

The fit objective compares the distribution of functional connectivity (FC) values,
the mean FC and the distribution of functional connectivity dynamics (FCD) values
between candidate simulations and an "empirical" target (simulated with a known
ground-truth parameter set and an independent noise realisation).

Two optimisers are provided; both evaluate *all* candidates of one iteration as a
single sweep batch (one rows-per-candidate GPU launch):
  * `fit_fd_adam`: multi-start central finite-difference gradients (2P+1 rows per
    start, common random numbers) + Adam.
  * `fit_es`: cross-entropy-method evolution strategy (population = batch rows).
Simulation runs on the chosen backend (cpu / vulkan / cuda / wgpu / webgpu ...);
FC/FCD statistics run on the host in numpy (identical for every backend).
"""

from __future__ import annotations

import time
from typing import Awaitable, Callable

import numpy as np

import gpulite

SHARED_NOISE = 1 << 63  # bit 63 of noise_seed: common random numbers across rows
PARAMS = ("coupling_scale", "eta")


class FcFcdProblem:
    def __init__(self, conn=None, n_steps=6000, burn=100, win=100, step=25, nsig=(0.02, 0.02),
                 noise_seed=19, truth=(5.0, -4.6), target_seed=None,
                 lo=(3.0, -4.9), hi=(8.0, -4.2)):
        self.conn = conn or gpulite.load_connectivity_76()
        self.n_steps, self.burn, self.win, self.step = n_steps, burn, win, step
        self.nsig, self.noise_seed = nsig, noise_seed
        self.truth = np.asarray(truth, np.float64)
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        n = self.conn.n_nodes
        self.iu = np.triu_indices(n, 1)
        # "empirical" target: ground-truth parameters simulated on native CPU. With target_seed=None the
        # frozen-noise (common random numbers) realisation is reused, i.e. a twin experiment where the
        # loss is deterministic in theta; pass target_seed=<int> for an independent noise realisation.
        tr = self.simulate_cpu(self.truth[None, :], seed=target_seed, shared=target_seed is None)
        fc, fcd = self.stats(tr)
        self.target_fc = np.sort(fc[0])
        self.target_fcd = np.sort(fcd[0])
        self.target_mean_fc = float(fc[0].mean())

    # -- simulation ---------------------------------------------------------
    def spec(self, theta, shared=True, seed=None):
        theta = np.asarray(theta, np.float32)
        sd = (self.noise_seed if seed is None else seed) | (SHARED_NOISE if shared else 0)
        return gpulite.build_mpr_sweep(
            self.conn, n_sweep=theta.shape[0], n_steps=self.n_steps, dt=0.05, period=0.5,
            coupling_scale=theta[:, 0], eta=theta[:, 1], retain_traces=True, compute_features=False,
            noise_nsig=self.nsig, noise_seed=sd)

    def simulate_cpu(self, theta, seed=None, shared=True):
        return gpulite.sweep_cpu(self.spec(theta, shared, seed))["traces"]

    # -- host statistics ----------------------------------------------------
    def _corr(self, x):
        z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
        return np.einsum("bti,btj->bij", z, z, optimize=True) / z.shape[1]

    def stats(self, traces):
        """traces (B, T, 2, N) -> (FC values (B,P), FCD values (B,Q))."""
        r = np.ascontiguousarray(traces[:, self.burn:, 0, :], dtype=np.float32)
        iu = self.iu
        fc = self._corr(r)[:, iu[0], iu[1]]
        T = r.shape[1]
        wins = [self._corr(r[:, s:s + self.win])[:, iu[0], iu[1]] for s in range(0, T - self.win + 1, self.step)]
        wf = np.stack(wins, axis=1)  # B, nw, P
        z = (wf - wf.mean(2, keepdims=True)) / (wf.std(2, keepdims=True) + 1e-9)
        fcd = np.einsum("bwp,bvp->bwv", z, z, optimize=True) / z.shape[2]
        iw = np.triu_indices(wf.shape[1], 1)
        return fc, fcd[:, iw[0], iw[1]]

    @staticmethod
    def _ks_sorted(a_sorted, b_sorted):
        allv = np.concatenate([a_sorted, b_sorted])
        return float(np.abs(np.searchsorted(a_sorted, allv, side="right") / a_sorted.size
                            - np.searchsorted(b_sorted, allv, side="right") / b_sorted.size).max())

    def loss_from_traces(self, traces):
        if not np.all(np.isfinite(traces)):
            bad = ~np.isfinite(traces).reshape(traces.shape[0], -1).all(axis=1)
            traces = np.where(bad[:, None, None, None], 0.0, traces)
        else:
            bad = np.zeros(traces.shape[0], bool)
        fc, fcd = self.stats(traces)
        out = np.empty(fc.shape[0])
        for i in range(fc.shape[0]):
            out[i] = (abs(float(fc[i].mean()) - self.target_mean_fc)
                      + self._ks_sorted(np.sort(fc[i]), self.target_fc)
                      + self._ks_sorted(np.sort(fcd[i]), self.target_fcd))
        out[bad] = 10.0
        return out


# ---------------------------------------------------------------------------
async def _eval(problem, theta, asim, timing):
    t0 = time.perf_counter()
    res = await asim(problem.spec(theta))
    t1 = time.perf_counter()
    loss = problem.loss_from_traces(res["traces"])
    t2 = time.perf_counter()
    timing["sim_s"] += t1 - t0
    timing["feat_s"] += t2 - t1
    timing["rows"] += theta.shape[0]
    timing["evals"] += 1
    return loss


async def afit_es(problem, asim, gens=12, pop=128, seed=0, mu0=(5.5, -4.55), sigma0=(1.5, 0.15), elite=0.25):
    """Cross-entropy-method ES. asim(spec) -> awaitable sweep result with 'traces'."""
    rng = np.random.default_rng(seed)
    mu, sig = np.asarray(mu0, np.float64), np.asarray(sigma0, np.float64)
    timing = {"sim_s": 0.0, "feat_s": 0.0, "rows": 0, "evals": 0}
    hist = []
    best = (np.inf, mu.copy())
    t_all = time.perf_counter()
    for g in range(gens):
        theta = np.clip(mu + sig * rng.standard_normal((pop, 2)), problem.lo, problem.hi)
        loss = await _eval(problem, theta, asim, timing)
        order = np.argsort(loss)
        k = max(2, int(elite * pop))
        el = theta[order[:k]]
        mu = el.mean(0)
        sig = np.maximum(el.std(0), 0.05 * (problem.hi - problem.lo) / 10)
        if loss[order[0]] < best[0]:
            best = (float(loss[order[0]]), theta[order[0]].copy())
        hist.append({"gen": g, "best_loss": float(loss[order[0]]), "mean_loss": float(loss.mean()), "mu": mu.tolist()})
    return {"method": "es", "best_loss": best[0], "best_theta": best[1].tolist(), "mu": mu.tolist(),
            "history": hist, "timing": timing, "wall_s": time.perf_counter() - t_all}


async def afit_fd_adam(problem, asim, steps=12, starts=32, seed=0, lr=(0.35, 0.05), eps=(0.3, 0.06)):
    """Multi-start central-difference gradient descent (Adam) with common random numbers."""
    rng = np.random.default_rng(seed)
    P = 2
    theta = problem.lo + (problem.hi - problem.lo) * rng.random((starts, P))
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    lr = np.asarray(lr)
    eps = np.asarray(eps)
    timing = {"sim_s": 0.0, "feat_s": 0.0, "rows": 0, "evals": 0}
    hist = []
    t_all = time.perf_counter()
    best = (np.inf, theta[0].copy())
    for k in range(steps):
        rows = [theta]
        for j in range(P):
            e = np.zeros(P); e[j] = eps[j]
            rows.append(np.clip(theta + e, problem.lo, problem.hi))
            rows.append(np.clip(theta - e, problem.lo, problem.hi))
        loss = await _eval(problem, np.concatenate(rows, 0), asim, timing)
        L0 = loss[:starts]
        grad = np.empty_like(theta)
        for j in range(P):
            lp = loss[starts * (1 + 2 * j): starts * (2 + 2 * j)]
            lm = loss[starts * (2 + 2 * j): starts * (3 + 2 * j)]
            grad[:, j] = (lp - lm) / (2 * eps[j])
        t = k + 1
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad ** 2
        theta = np.clip(theta - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.99 ** t)) + 1e-3),
                        problem.lo, problem.hi)
        i = int(np.argmin(L0))
        if L0[i] < best[0]:
            best = (float(L0[i]), theta[i].copy())
        hist.append({"step": k, "best_loss": float(L0.min()), "mean_loss": float(L0.mean())})
    return {"method": "fd_adam", "best_loss": best[0], "best_theta": best[1].tolist(), "history": hist,
            "timing": timing, "wall_s": time.perf_counter() - t_all}


def _drive(coro):
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("synchronous backend unexpectedly suspended")


def fit_sync(problem, backend, method="es", **kw):
    """Synchronous driver for native backends (cpu / vulkan / cuda / hip / metal / wgpu)."""
    async def asim(spec):
        return gpulite.sweep_sync(spec, device=backend)

    fn = afit_es if method == "es" else afit_fd_adam
    return _drive(fn(problem, asim, **kw))
