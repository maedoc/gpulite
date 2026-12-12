"""Cross-backend parity for the generic training tape and the reduced vsearch model."""
import numpy as np
import pytest

import gpulite
from gpulite.dl import vsearch as vs
from gpulite.dl.backends import available_backends, run_tape

BACKENDS = [b for b in available_backends() if b != "cpu"]


def _tape(stage, n_iter=3):
    cfg = vs.VSearchCfg(n_loc=8, d=16, heads=2, dk=8, T=3, batch=16)
    return cfg, vs.build_train_tape(cfg, stage, n_iter, 3e-3, seed=3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("stage", [1, 2])
def test_tape_matches_numpy_cpu(backend, stage):
    cfg, tape = _tape(stage)
    ref = run_tape(tape, "cpu")
    got = run_tape(tape, backend)
    n = tape.meta["n_iter"]
    P = tape.meta["P"]
    assert np.all(np.isfinite(got["out"]))
    np.testing.assert_allclose(got["out"][:n], ref["out"][:n], rtol=2e-3, atol=2e-3)       # loss curve
    np.testing.assert_allclose(got["out"][n:n + P], ref["out"][n:n + P], rtol=0, atol=5e-3)  # params


def test_short_training_improves_loss_cpu():
    cfg = vs.VSearchCfg(n_loc=8, d=16, heads=2, dk=8, T=3, batch=32)
    res = vs.train_two_stage(lambda t: run_tape(t, "cpu"), cfg, 40, 40, n_eval=64)
    l2 = res["stages"][1]["loss"]
    assert l2[-10:].mean() < l2[:10].mean()
