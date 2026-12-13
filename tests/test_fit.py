"""Correctness, parity, gradient-descent, and convergence tests for gpulite.fit."""

from __future__ import annotations

import numpy as np
import pytest

import gpulite
from gpulite.fit import (
    REP_SHIFT,
    SHARED_NOISE,
    FcFcdProblem,
    _drive,
    fd_gradient,
    fit_sync,
)

CONN = gpulite.load_connectivity_76()


def _available_backends() -> list[str]:
    seen = []
    for d in gpulite.available_devices():
        b = d["backend"]
        if b not in seen:
            seen.append(b)
    return seen


BACKENDS = _available_backends()
_GRAD_PTS = np.array([[5.8, -4.45], [4.5, -4.40]], dtype=np.float64)
_GRAD_EPS = (0.25, 0.025)


@pytest.fixture(scope="module")
def fast_problem() -> FcFcdProblem:
    return FcFcdProblem(CONN, n_steps=1500, burn=25, win=50, step=15, n_rep=6, target_reps=8)


@pytest.fixture(scope="module")
def cpu_grad_ref(fast_problem: FcFcdProblem):
    async def asim_cpu(spec):
        return gpulite.sweep_sync(spec, device="cpu")

    return _drive(fd_gradient(fast_problem, asim_cpu, _GRAD_PTS, eps=_GRAD_EPS))


@pytest.fixture(scope="module")
def cpu_fit_ref(fast_problem: FcFcdProblem):
    es = fit_sync(fast_problem, "cpu", method="es", gens=4, pop=12, seed=1)
    fd = fit_sync(fast_problem, "cpu", method="fd", steps=4, starts=4, seed=1)
    return es, fd


@pytest.mark.parametrize("backend", BACKENDS)
def test_shared_noise_replicate_streams_and_subbatch_invariance(backend: str) -> None:
    # 3 identical candidates x K=4 replicates = 12 rows.
    K = 4
    seed = 23 | SHARED_NOISE | (K << REP_SHIFT)
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=12,
        n_steps=80,
        dt=0.05,
        period=0.2,
        retain_traces=True,
        compute_features=False,
        noise_nsig=(0.03, 0.03),
        noise_seed=seed,
    )
    res = gpulite.sweep_sync(spec, device=backend)
    tr = res["traces"]

    # Every candidate sees the exact same K noise streams.
    for cand in (1, 2):
        for rep in range(K):
            np.testing.assert_array_equal(tr[cand * K + rep], tr[rep])

    # Different replicates use distinct noise streams.
    for rep in range(1, K):
        assert np.max(np.abs(tr[rep] - tr[0])) > 1e-3

    # Cross-backend parity vs CPU.
    if backend != "cpu":
        cpu = gpulite.sweep_cpu(spec)
        np.testing.assert_allclose(tr, cpu["traces"], rtol=0, atol=2e-3)

    # Sub-batching split not aligned to K (split at 6, K=4) must produce identical rows.
    if backend == "cpu":
        spec_a = gpulite.build_mpr_sweep(
            CONN, n_sweep=6, n_steps=80, dt=0.05, period=0.2,
            retain_traces=True, compute_features=False, noise_nsig=(0.03, 0.03), noise_seed=seed,
        )
        tr_a = gpulite.sweep_cpu(spec_a, row_seed_offset=0)["traces"]
        tr_b = gpulite.sweep_cpu(spec_a, row_seed_offset=6)["traces"]
        np.testing.assert_array_equal(np.concatenate([tr_a, tr_b], axis=0), tr)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fd_gradient_parity_and_descent(backend: str, fast_problem: FcFcdProblem, cpu_grad_ref) -> None:
    if backend == "cpu":
        grad, L0 = cpu_grad_ref
    else:
        async def asim(spec):
            return gpulite.sweep_sync(spec, device=backend)

        grad, L0 = _drive(fd_gradient(fast_problem, asim, _GRAD_PTS, eps=_GRAD_EPS))
    assert np.all(np.isfinite(grad))
    assert np.all(np.isfinite(L0))
    assert np.all(np.linalg.norm(grad, axis=1) > 0.1)

    # A small step along -grad must strictly reduce the objective at every test point.
    d = -grad / (np.linalg.norm(grad, axis=1, keepdims=True) + 1e-12)
    pts_next = np.clip(_GRAD_PTS + np.array([0.15, 0.02]) * d, fast_problem.lo, fast_problem.hi)
    L1 = fast_problem.loss_from_traces(gpulite.sweep_sync(fast_problem.spec(pts_next), device=backend)["traces"])
    assert np.all(L1 < L0 - 0.02), f"FD step failed to descend: L0={L0}, L1={L1}, grad={grad}"

    if backend != "cpu":
        grad_cpu, L0_cpu = cpu_grad_ref
        np.testing.assert_allclose(L0, L0_cpu, rtol=2e-2, atol=1e-2)
        np.testing.assert_allclose(grad, grad_cpu, rtol=1e-1, atol=5e-1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fit_optimizers_monotone_convergence_and_parity(
    backend: str, fast_problem: FcFcdProblem, cpu_fit_ref
) -> None:
    bad_loss = float(
        fast_problem.loss_from_traces(
            gpulite.sweep_sync(fast_problem.spec(np.array([[5.0, -4.35]])), device=backend)["traces"]
        )[0]
    )
    es_cpu, fd_cpu = cpu_fit_ref
    if backend == "cpu":
        es, fd = es_cpu, fd_cpu
    else:
        es = fit_sync(fast_problem, backend, method="es", gens=4, pop=12, seed=1)
        fd = fit_sync(fast_problem, backend, method="fd", steps=4, starts=4, seed=1)

    es_best = [h["best_loss"] for h in es["history"]]
    es_gen = [h["gen_best_loss"] for h in es["history"]]
    assert np.all(np.isfinite(es_best))
    # Incumbent best_loss is strictly non-increasing; elitism prevents gen_best_loss spikes.
    assert all(es_best[i + 1] <= es_best[i] + 1e-12 for i in range(len(es_best) - 1))
    assert all(es_gen[i + 1] <= es_gen[i] + 1e-6 for i in range(len(es_gen) - 1)), es_gen
    assert es["best_loss"] < es["history"][0]["mean_loss"]
    assert es["best_loss"] < 0.5 * bad_loss

    fd_best = [h["best_loss"] for h in fd["history"]]
    assert np.all(np.isfinite(fd_best))
    assert all(fd_best[i + 1] <= fd_best[i] + 1e-12 for i in range(len(fd_best) - 1))
    assert fd["best_loss"] < fd["history"][0]["mean_loss"]
    assert fd["best_loss"] < 0.5 * bad_loss
    assert fd["history"][-1]["mean_loss"] < fd["history"][0]["mean_loss"]

    if backend != "cpu":
        np.testing.assert_allclose(es["best_loss"], es_cpu["best_loss"], rtol=5e-2, atol=2e-2)
        np.testing.assert_allclose(fd["best_loss"], fd_cpu["best_loss"], rtol=5e-2, atol=2e-2)
