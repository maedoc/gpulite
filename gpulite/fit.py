"""Batched FC/FCD fitting of the 76-region MPR model on any gpulite sweep backend.

Objective: pooled-ensemble distribution matching. Every candidate `theta` is simulated with
`n_rep` noise realisations (the *same* n_rep noise streams for every candidate = common random
numbers), and the FC values, mean FC and FCD values pooled over replicates are compared with a
target ensemble generated at the ground-truth parameters with *independent* noise:

    loss = |meanFC - meanFC_t| + KS(FC values) + KS(FCD values)

Why an ensemble: with a single frozen noise realisation the loss is a needle (0.01 at the truth, ~0.6
a step of 0.1 in G away) because the noise-driven switching of this bistable model is chaotic in the
parameters, which makes finite-difference gradients meaningless. Averaging n_rep realisations gives a
loss that varies smoothly on the scale of the finite-difference step.

Both optimizers evaluate *all* candidates of an iteration as one sweep batch (rows = candidates x
replicates): `fit_es` (elitist cross-entropy-method ES) and `fit_fd_adam` (multi-start central finite
differences + Adam with decaying step sizes). FC/FCD statistics run on the host (numpy).
"""

from __future__ import annotations

import time

import numpy as np

import gpulite

SHARED_NOISE = 1 << 63  # bit 63 of noise_seed: shared noise streams across rows
REP_SHIFT = 56  # bits 56..62: number of replicate streams K (row g uses stream g % K)


class FcFcdProblem:
    def __init__(self, conn=None, n_steps=6000, burn=100, win=100, step=25, nsig=(0.02, 0.02),
                 noise_seed=19, truth=(5.0, -4.6), n_rep=8, target_reps=16, target_seed=777,
                 lo=(3.0, -4.9), hi=(8.0, -4.2)):
        self.conn = conn or gpulite.load_connectivity_76()
        self.n_steps, self.burn, self.win, self.step = n_steps, burn, win, step
        self.nsig, self.noise_seed, self.n_rep = nsig, noise_seed, n_rep
        self.truth = np.asarray(truth, np.float64)
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        self.iu = np.triu_indices(self.conn.n_nodes, 1)
        # target ensemble: ground truth, independent noise streams, native CPU
        tr = gpulite.sweep_cpu(self.spec(self.truth[None, :], n_rep=target_reps, seed=target_seed))["traces"]
        fc, fcd = self.stats(tr)
        self.target_fc = np.sort(fc.reshape(-1))
        self.target_fcd = np.sort(fcd.reshape(-1))
        self.target_mean_fc = float(fc.mean())

    # -- simulation ---------------------------------------------------------
    def spec(self, theta, n_rep=None, seed=None):
        """Sweep spec with rows laid out (candidate, replicate) -> row = i * K + k."""
        K = self.n_rep if n_rep is None else n_rep
        theta = np.repeat(np.asarray(theta, np.float32), K, axis=0)
        sd = (self.noise_seed if seed is None else seed) | SHARED_NOISE | (K << REP_SHIFT)
        return gpulite.build_mpr_sweep(
            self.conn, n_sweep=theta.shape[0], n_steps=self.n_steps, dt=0.05, period=0.5,
            coupling_scale=theta[:, 0], eta=theta[:, 1], retain_traces=True, compute_features=False,
            noise_nsig=self.nsig, noise_seed=sd)

    # -- host statistics ----------------------------------------------------
    def _corr(self, x):
        z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
        return np.einsum("bti,btj->bij", z, z, optimize=True) / z.shape[1]

    def stats(self, traces, chunk=128):
        """traces (R, T, 2, N) -> (FC values (R, P), FCD values (R, Q))."""
        iu = self.iu
        fcs, fcds = [], []
        for s0 in range(0, traces.shape[0], chunk):
            r = np.ascontiguousarray(traces[s0:s0 + chunk, self.burn:, 0, :], dtype=np.float32)
            fcs.append(self._corr(r)[:, iu[0], iu[1]])
            T = r.shape[1]
            wf = np.stack([self._corr(r[:, s:s + self.win])[:, iu[0], iu[1]]
                           for s in range(0, T - self.win + 1, self.step)], axis=1)
            z = (wf - wf.mean(2, keepdims=True)) / (wf.std(2, keepdims=True) + 1e-9)
            fcd = np.einsum("bwp,bvp->bwv", z, z, optimize=True) / z.shape[2]
            iw = np.triu_indices(wf.shape[1], 1)
            fcds.append(fcd[:, iw[0], iw[1]])
        return np.concatenate(fcs), np.concatenate(fcds)

    @staticmethod
    def _ks_sorted(a_sorted, b_sorted):
        allv = np.concatenate([a_sorted, b_sorted])
        return float(np.abs(np.searchsorted(a_sorted, allv, side="right") / a_sorted.size
                            - np.searchsorted(b_sorted, allv, side="right") / b_sorted.size).max())

    def loss_from_traces(self, traces):
        """traces for rows laid out (candidate, replicate); returns one loss per candidate."""
        K = self.n_rep
        R = traces.shape[0]
        assert R % K == 0, (R, K)
        good = np.isfinite(traces).reshape(R, -1).all(axis=1)
        traces = np.where(good[:, None, None, None], traces, 0.0)
        fc, fcd = self.stats(traces)
        n = R // K
        out = np.empty(n)
        for i in range(n):
            sl = slice(i * K, (i + 1) * K)
            f, d = fc[sl], fcd[sl]
            out[i] = (abs(float(f.mean()) - self.target_mean_fc)
                      + self._ks_sorted(np.sort(f.reshape(-1)), self.target_fc)
                      + self._ks_sorted(np.sort(d.reshape(-1)), self.target_fcd))
            if not good[sl].all():
                out[i] = 10.0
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
    timing["rows"] += int(res["traces"].shape[0])
    timing["evals"] += theta.shape[0]
    return loss


def _new_timing():
    return {"sim_s": 0.0, "feat_s": 0.0, "rows": 0, "evals": 0}


async def fd_gradient(problem, asim, theta, eps, timing=None):
    """Central finite-difference gradient of the objective at each row of `theta` (S, P).

    One sweep batch: [theta; theta + eps_j e_j; theta - eps_j e_j] for all j. Returns (grad (S,P), loss0 (S,)).
    """
    theta = np.atleast_2d(np.asarray(theta, np.float64))
    S, P = theta.shape
    eps = np.asarray(eps, np.float64)
    rows = [theta]
    for j in range(P):
        e = np.zeros(P)
        e[j] = eps[j]
        rows.append(theta + e)
        rows.append(theta - e)
    loss = await _eval(problem, np.concatenate(rows, 0), asim, timing if timing is not None else _new_timing())
    grad = np.empty_like(theta)
    for j in range(P):
        lp = loss[S * (1 + 2 * j): S * (2 + 2 * j)]
        lm = loss[S * (2 + 2 * j): S * (3 + 2 * j)]
        grad[:, j] = (lp - lm) / (2.0 * eps[j])
    return grad, loss[:S]


async def afit_es(problem, asim, gens=10, pop=64, seed=0, mu0=(5.5, -4.55), sigma0=(1.5, 0.15), elite=0.25):
    """Elitist cross-entropy-method ES (best candidate is always carried into the next population)."""
    rng = np.random.default_rng(seed)
    mu, sig0 = np.asarray(mu0, np.float64), np.asarray(sigma0, np.float64)
    sig = sig0.copy()
    floor = 0.02 * (problem.hi - problem.lo)
    timing = _new_timing()
    best_loss, best_theta = np.inf, mu.copy()
    hist, stall = [], 0
    t_all = time.perf_counter()
    for g in range(gens):
        theta = np.clip(mu + sig * rng.standard_normal((pop, 2)), problem.lo, problem.hi)
        if np.isfinite(best_loss):
            theta[0] = best_theta  # elitism (re-evaluated: loss uses the same noise, so it is reproducible)
        loss = await _eval(problem, theta, asim, timing)
        order = np.argsort(loss)
        improved = loss[order[0]] < best_loss - 1e-9
        if improved:
            best_loss, best_theta, stall = float(loss[order[0]]), theta[order[0]].copy(), 0
        else:
            stall += 1
        k = max(2, int(elite * pop))
        el = theta[order[:k]]
        mu = el.mean(0)
        sig = np.maximum(el.std(0), floor)
        if stall >= 3:  # restart the search distribution around the incumbent
            mu, sig, stall = best_theta.copy(), 0.5 * sig0, 0
        hist.append({"gen": g, "gen_best_loss": float(loss[order[0]]), "best_loss": best_loss,
                     "mean_loss": float(loss.mean()), "mu": mu.tolist()})
    return {"method": "es", "best_loss": best_loss, "best_theta": best_theta.tolist(), "history": hist,
            "timing": timing, "wall_s": time.perf_counter() - t_all}


async def afit_fd_adam(problem, asim, steps=10, starts=12, seed=0, lr=(0.25, 0.015), eps=(0.25, 0.02)):
    """Multi-start central-difference gradient descent (Adam) with cosine-decayed step size and probe width."""
    rng = np.random.default_rng(seed)
    P = 2
    theta = problem.lo + (problem.hi - problem.lo) * rng.random((starts, P))
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    lr0, eps0 = np.asarray(lr), np.asarray(eps)
    timing = _new_timing()
    hist = []
    best_loss, best_theta = np.inf, theta[0].copy()
    t_all = time.perf_counter()
    for k in range(steps):
        decay = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * k / max(1, steps)))
        grad, L0 = await fd_gradient(problem, asim, theta, eps0 * (0.5 + 0.5 * decay), timing)
        i = int(np.argmin(L0))
        if L0[i] < best_loss:
            best_loss, best_theta = float(L0[i]), theta[i].copy()
        t = k + 1
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad ** 2
        theta = np.clip(theta - lr0 * decay * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.99 ** t)) + 1e-3),
                        problem.lo, problem.hi)
        hist.append({"step": k, "gen_best_loss": float(L0.min()), "best_loss": best_loss, "mean_loss": float(L0.mean())})
    L_end = await _eval(problem, theta, asim, timing)  # evaluate the final iterates too
    i = int(np.argmin(L_end))
    if L_end[i] < best_loss:
        best_loss, best_theta = float(L_end[i]), theta[i].copy()
    hist.append({"step": steps, "gen_best_loss": float(L_end.min()), "best_loss": best_loss, "mean_loss": float(L_end.mean())})
    return {"method": "fd_adam", "best_loss": best_loss, "best_theta": best_theta.tolist(), "history": hist,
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
