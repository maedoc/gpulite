import numpy as np

import gpulite
from gpulite import _gpulite_cpp


def test_connectivity_76():
    conn = gpulite.load_connectivity_76(normalize_rows=True, zero_diagonal=True)
    assert conn.n_nodes == 76
    assert conn.weights.shape == (76, 76)
    assert np.allclose(np.diag(conn.weights), 0.0)
    assert conn.indptr.shape == (77,)
    assert int(conn.indptr[-1]) == 1494
    idelays = conn.compute_idelays(speed=3.0, dt=0.05)
    assert idelays.min() >= 33
    assert idelays.max() <= 923


def test_cpu_sweep_deterministic_and_stochastic():
    conn = gpulite.load_connectivity_76(normalize_rows=True, zero_diagonal=True)
    spec = gpulite.build_mpr_sweep(
        conn,
        n_sweep=16,
        n_steps=400,
        dt=0.05,
        I=np.linspace(-0.2, 0.4, 16, dtype=np.float32),
        period=0.5,
        retain_traces=True,
        compute_features=True,
        noise_nsig=(0.01, 0.02),
        noise_seed=19,
    )
    res = gpulite.sweep_cpu(spec)
    assert res["n_sweep"] == 16
    assert res["n_emit"] == 40
    assert res["n_nodes"] == 76
    assert int(np.sum(res["had_nonfinite"])) == 0
    traces = res["traces"]
    assert traces.shape == (16, 40, 2, 76)
    assert np.all(np.isfinite(traces))
    assert np.all(traces[:, :, 0, :] >= 0.0)

    feats = res["features"]
    for name in ("mean", "std", "skewness", "kurtosis"):
        assert feats[name].shape == (16, 2, 76)
        assert np.all(np.isfinite(feats[name]))

    # Verify features match numpy / Pebay moments directly on emitted float32 traces
    tr64 = traces.astype(np.float64)
    np.testing.assert_allclose(feats["mean"], tr64.mean(axis=1), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(feats["std"], tr64.std(axis=1, ddof=0), rtol=1e-11, atol=1e-11)


def test_prepare_gpu_plan_and_subbatch():
    conn = gpulite.load_connectivity_76(normalize_rows=True, zero_diagonal=True)
    spec = gpulite.build_mpr_sweep(
        conn,
        n_sweep=24,
        n_steps=1100,
        dt=0.05,
        I=np.linspace(-0.2, 0.4, 24, dtype=np.float32),
        period=0.5,
        retain_traces=True,
        compute_features=True,
        noise_nsig=(0.01, 0.02),
    )
    plan = _gpulite_cpp.prepare_gpu_sweep(
        spec.n_sweep,
        spec.n_steps,
        spec.n_nodes,
        spec.dt,
        spec.istep,
        spec.retain_traces,
        spec.compute_features,
        spec.indptr,
        spec.indices,
        spec.weights,
        spec.idelays,
        spec.cfun_a,
        spec.cfun_b,
        spec.coupling_scale,
        spec.params,
        spec.x0,
        spec.noise_active,
        spec.noise_seed,
        spec.nsig0,
        spec.nsig1,
        0,
        65535,
    )
    assert plan["n_sweep"] == 24
    assert plan["b_stride"] == 32
    assert plan["n_emit"] == 110
    assert plan["h_cap"] == 1024
    assert len(plan["chunks"]) >= 2
    assert plan["ubo_words"].shape == (32,)
    assert plan["chunks"][0]["cmd_meta"][0, 0] == 0  # RingInit
    assert plan["chunks"][-1]["cmd_meta"][-1, 0] == 5  # FeatOnlineFinalize

    # Odd istep fallback check (istep = 5 -> period = 0.25 at dt = 0.05)
    spec_odd = gpulite.build_mpr_sweep(conn, n_sweep=8, n_steps=100, dt=0.05, period=0.25)
    plan_odd = _gpulite_cpp.prepare_gpu_sweep(
        spec_odd.n_sweep, spec_odd.n_steps, spec_odd.n_nodes, spec_odd.dt,
        spec_odd.istep, spec_odd.retain_traces, spec_odd.compute_features,
        spec_odd.indptr, spec_odd.indices, spec_odd.weights, spec_odd.idelays,
        spec_odd.cfun_a, spec_odd.cfun_b, spec_odd.coupling_scale,
        spec_odd.params, spec_odd.x0, spec_odd.noise_active,
        spec_odd.noise_seed, spec_odd.nsig0, spec_odd.nsig1, 0, 65535,
    )
    mon_cmds = [
        row for ch in plan_odd["chunks"] for row in ch["cmd_meta"] if row[0] == 3
    ]
    feat_upd_cmds = [
        row for ch in plan_odd["chunks"] for row in ch["cmd_meta"] if row[0] == 4
    ]
    assert len(mon_cmds) == 60
    assert len(feat_upd_cmds) == 20

    # Point monitor (istep = 1 -> period = dt = 0.05) emits every single step
    spec_pt = gpulite.build_mpr_sweep(conn, n_sweep=8, n_steps=100, dt=0.05, period=0.05)
    plan_pt = _gpulite_cpp.prepare_gpu_sweep(
        spec_pt.n_sweep, spec_pt.n_steps, spec_pt.n_nodes, spec_pt.dt,
        spec_pt.istep, spec_pt.retain_traces, spec_pt.compute_features,
        spec_pt.indptr, spec_pt.indices, spec_pt.weights, spec_pt.idelays,
        spec_pt.cfun_a, spec_pt.cfun_b, spec_pt.coupling_scale,
        spec_pt.params, spec_pt.x0, spec_pt.noise_active,
        spec_pt.noise_seed, spec_pt.nsig0, spec_pt.nsig1, 0, 65535,
    )
    mon_pt = [row for ch in plan_pt["chunks"] for row in ch["cmd_meta"] if row[0] == 3]
    assert len(mon_pt) == 100

    # Auto batch cap under tight 128 MiB limit
    b_cap = _gpulite_cpp.compute_max_batch_size(
        76, 1024, 400, False, True, 128 * 1024 * 1024, 256 * 1024 * 1024, 512
    )
    assert b_cap == 256
