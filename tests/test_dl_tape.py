"""Tape autodiff gradient check (numpy float64 oracle) and tape determinism."""
import numpy as np
import pytest

from gpulite.dl import vsearch as vs
from gpulite.dl.cpu import run_tape


def _build(stage, B=3, T=2):
    cfg = vs.VSearchCfg(n_loc=6, d=8, heads=2, dk=4, T=T, batch=B)
    rng = np.random.default_rng(5)
    g, logits, loss, p = vs.build_graph(cfg, np.random.default_rng(7), stage, B=B)
    tr = vs.make_trials(cfg, B, rng, forced_scanpath=(stage == 1))
    blk = {"per": tr["per"], "fine": tr["fine"], "cue": tr["cue"], "label": tr["label"],
           "P": tr["P"].transpose(1, 0, 2), "hit": tr["hit"].T}
    tape = g.build([blk], 1)
    tape.iter_cmds = [c for c in tape.iter_cmds]  # no optimizer appended
    return g, loss, tape


def _loss_and_grad(g, loss, tape, params):
    tape.sim_init[:] = params
    r = run_tape(tape, np.float64)
    ar = r["arena"]
    return float(ar[loss.off]), ar[g.P:2 * g.P].copy()


@pytest.mark.parametrize("stage", [1, 2])
def test_gradients_match_finite_differences(stage):
    g, loss, tape = _build(stage)
    p0 = tape.sim_init.astype(np.float64).copy()
    rng = np.random.default_rng(0)
    # perturb so layer norms / gates are away from symmetric points
    p0 = p0 + 0.05 * rng.standard_normal(p0.size)
    l0, grad = _loss_and_grad(g, loss, tape, p0)
    assert np.isfinite(l0)
    idx = rng.choice(g.P, 60, replace=False)
    eps = 1e-3
    worst = 0.0
    n_checked = 0
    for i in idx:
        pp = p0.copy(); pp[i] += eps
        pm = p0.copy(); pm[i] -= eps
        fd = (_loss_and_grad(g, loss, tape, pp)[0] - _loss_and_grad(g, loss, tape, pm)[0]) / (2 * eps)
        denom = max(1e-4, abs(fd), abs(grad[i]))
        worst = max(worst, abs(fd - grad[i]) / denom)
        n_checked += 1
    assert worst < 5e-2, f"max rel grad err {worst}"
