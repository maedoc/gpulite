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


@pytest.mark.parametrize("backend", BACKENDS)
def test_dl_tape_after_blowup_sweep_and_eval_parity(backend):
    # Dirty the shared runner buffers with a nonfinite blowup sweep, then run a DL tape
    # (verifying buffer isolation and clean sim arena zeroing) and an eval tape.
    conn = gpulite.load_connectivity_76()
    I_arr = np.full((4, conn.n_nodes), 0.0, dtype=np.float32)
    I_arr[1, :] = 800.0
    spec = gpulite.build_mpr_sweep(
        conn, n_sweep=4, n_steps=40, dt=0.25, period=0.5, I=I_arr, retain_traces=False, compute_features=True
    )
    blow = gpulite.sweep_sync(spec, device=backend)
    assert blow["had_nonfinite"].tolist() == [0, 1, 0, 0]

    # Run short two-stage training + eval tape and verify parity with CPU.
    cfg = vs.VSearchCfg(n_loc=8, d=16, heads=2, dk=8, T=3, batch=16)
    ref = vs.train_two_stage(lambda t: run_tape(t, "cpu"), cfg, 3, 3, seed=2, n_eval=32)
    got = vs.train_two_stage(lambda t: run_tape(t, backend), cfg, 3, 3, seed=2, n_eval=32)
    assert np.all(np.isfinite(got["params"]))
    assert np.all(np.isfinite(got["logits_eval"]))
    np.testing.assert_allclose(got["params"], ref["params"], rtol=0, atol=5e-3)
    np.testing.assert_allclose(got["logits_eval"], ref["logits_eval"], rtol=5e-3, atol=1e-2)

    # Verify switching back to sweep works cleanly on the same cached runner.
    spec_ok = gpulite.build_mpr_sweep(conn, n_sweep=4, n_steps=40, dt=0.05, period=0.2, retain_traces=True)
    cpu_ok = gpulite.sweep_sync(spec_ok, device="cpu")
    got_ok = gpulite.sweep_sync(spec_ok, device=backend)
    np.testing.assert_allclose(got_ok["traces"], cpu_ok["traces"], rtol=0, atol=1e-3)

    # Invalid device_index must raise RuntimeError.
    _, tape = _tape(1, n_iter=1)
    with pytest.raises(RuntimeError):
        run_tape(tape, backend, device_index=999)
