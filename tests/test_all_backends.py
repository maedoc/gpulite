import asyncio
import numpy as np
import pytest

import gpulite


def _all_backends() -> list[str]:
    seen = []
    for d in gpulite.available_devices():
        b = str(d["backend"])
        if b not in seen:
            seen.append(b)
    return seen


BACKENDS = _all_backends()
CONN = gpulite.load_connectivity_76()


def _assert_close_to_cpu(res: dict, cpu: dict, *, check_traces: bool, check_feats: bool) -> None:
    assert np.array_equal(res["had_nonfinite"], cpu["had_nonfinite"])
    ok = cpu["had_nonfinite"] == 0
    if check_traces:
        assert res["traces"] is not None
        assert res["traces"].shape == cpu["traces"].shape
        if np.any(ok):
            td = float(np.max(np.abs(res["traces"][ok] - cpu["traces"][ok])))
            assert np.all(np.isfinite(res["traces"][ok]))
            assert td < 1e-3, f"trace max_abs_diff={td}"
    else:
        assert res["traces"] is None

    if check_feats:
        assert res["features"] is not None
        for key in ("mean", "std", "skewness", "kurtosis"):
            a = res["features"][key]
            b = cpu["features"][key]
            assert a.shape == b.shape
            if np.any(ok):
                assert np.all(np.isfinite(a[ok]))
                fd = float(np.max(np.abs(a[ok] - b[ok])))
                assert fd < 5e-3, f"feature[{key}] max_abs_diff={fd}"
            bad = ~ok
            if np.any(bad):
                assert np.all(np.isnan(a[bad]))
    else:
        assert res["features"] is None


def test_available_devices_structure() -> None:
    devs = gpulite.available_devices()
    assert len(devs) >= 1
    assert any(d["backend"] == "cpu" for d in devs)
    for d in devs:
        for req in ("backend", "index", "id", "name", "is_hardware_gpu", "supports_fp64"):
            assert req in d


def test_unavailable_and_unknown_backends() -> None:
    present = {d["backend"] for d in gpulite.available_devices()}
    for candidate in ("metal", "cuda", "hip", "vulkan", "wgpu"):
        if candidate not in present:
            with pytest.raises(RuntimeError):
                gpulite.sweep_sync(
                    gpulite.build_mpr_sweep(CONN, n_sweep=2, n_steps=10),
                    device=candidate,
                )
    with pytest.raises(ValueError):
        gpulite.sweep_sync(
            gpulite.build_mpr_sweep(CONN, n_sweep=2, n_steps=10),
            device="does_not_exist",
        )


def test_auto_device_selection_skips_software_gpu() -> None:
    spec = gpulite.build_mpr_sweep(CONN, n_sweep=4, n_steps=20, dt=0.05, period=0.2)
    res = gpulite.sweep_sync(spec, device="auto")
    hw_backends = {d["backend"] for d in gpulite.available_devices() if d.get("is_hardware_gpu")}
    if hw_backends:
        assert res["backend"] in hw_backends
    else:
        assert res["backend"] == "cpu"
        assert res["device_used"].startswith("cpu:")


@pytest.mark.parametrize("backend", BACKENDS)
def test_det_trace_and_features_parity(backend: str) -> None:
    B = 32
    G = np.linspace(0.2, 2.2, B, dtype=np.float32)
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=B,
        n_steps=200,
        dt=0.05,
        period=0.2,
        coupling_scale=G,
        retain_traces=True,
        compute_features=True,
        noise_nsig=None,
    )
    cpu = gpulite.sweep_sync(spec, device="cpu")
    res = cpu if backend == "cpu" else gpulite.sweep_sync(spec, device=backend)
    assert res["backend"] == backend
    _assert_close_to_cpu(res, cpu, check_traces=True, check_feats=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_stoch_feat_parity(backend: str) -> None:
    B = 16
    G = np.linspace(0.2, 2.0, B, dtype=np.float32)
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=B,
        n_steps=200,
        dt=0.05,
        period=0.2,
        coupling_scale=G,
        retain_traces=False,
        compute_features=True,
        noise_nsig=(0.05, 0.05),
        noise_seed=19,
    )
    cpu = gpulite.sweep_sync(spec, device="cpu")
    res = cpu if backend == "cpu" else gpulite.sweep_sync(spec, device=backend)
    _assert_close_to_cpu(res, cpu, check_traces=False, check_feats=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_odd_istep_parity(backend: str) -> None:
    B = 16
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=B,
        n_steps=103,
        dt=0.05,
        period=0.25,
        retain_traces=True,
        compute_features=True,
        noise_nsig=None,
    )
    assert spec.istep == 5
    cpu = gpulite.sweep_sync(spec, device="cpu")
    assert cpu["n_emit"] == 20
    res = cpu if backend == "cpu" else gpulite.sweep_sync(spec, device=backend)
    _assert_close_to_cpu(res, cpu, check_traces=True, check_feats=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_nonfinite_blowup_parity(backend: str) -> None:
    B = 4
    I_arr = np.full((B, CONN.n_nodes), 0.0, dtype=np.float32)
    I_arr[1, :] = 800.0
    I_arr[3, :] = 800.0
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=B,
        n_steps=40,
        dt=0.25,
        period=0.5,
        I=I_arr,
        retain_traces=False,
        compute_features=True,
        noise_nsig=None,
    )
    cpu = gpulite.sweep_sync(spec, device="cpu")
    assert cpu["had_nonfinite"].tolist() == [0, 1, 0, 1]
    res = cpu if backend == "cpu" else gpulite.sweep_sync(spec, device=backend)
    _assert_close_to_cpu(res, cpu, check_traces=False, check_feats=True)


def test_async_webgpu_and_sweep_api() -> None:
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=8,
        n_steps=40,
        dt=0.05,
        period=0.2,
        retain_traces=True,
        compute_features=True,
        noise_nsig=None,
    )
    cpu = asyncio.run(gpulite.sweep(spec, device="cpu"))
    assert cpu["backend"] == "cpu"
    info = asyncio.run(gpulite.webgpu_device_info())
    if info.get("available"):
        wg = asyncio.run(gpulite.sweep(spec, device="webgpu"))
        _assert_close_to_cpu(wg, cpu, check_traces=True, check_feats=True)


def test_forced_subbatching_wgpu() -> None:
    if "wgpu" not in BACKENDS:
        pytest.skip("wgpu backend unavailable")
    from gpulite import wgpu_native_runner

    B = 12
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=B,
        n_steps=60,
        dt=0.05,
        period=0.2,
        coupling_scale=np.linspace(0.3, 1.8, B, dtype=np.float32),
        retain_traces=True,
        compute_features=True,
        noise_nsig=(0.03, 0.03),
    )
    cpu = gpulite.sweep_sync(spec, device="cpu")
    runner, _ = wgpu_native_runner._get_runner(-1)
    orig_bind, orig_buf = runner.max_bind, runner.max_buf
    try:
        # Restrict limit temporarily so compute_max_batch_size splits B=12 into multiple sub-batches.
        runner.max_bind = 1_500_000
        runner.max_buf = 1_500_000
        res = gpulite.sweep_wgpu_native(spec)
    finally:
        runner.max_bind, runner.max_buf = orig_bind, orig_buf
    assert 1 <= res["gpu_batch_size"] < B
    _assert_close_to_cpu(res, cpu, check_traces=True, check_feats=True)


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "cpu"])
def test_device_index_selection_and_invalid(backend: str) -> None:
    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=8,
        n_steps=40,
        dt=0.05,
        period=0.2,
        retain_traces=True,
        compute_features=True,
    )
    cpu = gpulite.sweep_sync(spec, device="cpu")
    dev_idx = next(int(d["index"]) for d in gpulite.available_devices() if d["backend"] == backend)
    res = gpulite.sweep_sync(spec, device=backend, device_index=dev_idx)
    assert res["backend"] == backend
    _assert_close_to_cpu(res, cpu, check_traces=True, check_feats=True)
    with pytest.raises(RuntimeError):
        gpulite.sweep_sync(spec, device=backend, device_index=999)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shared_noise_and_monitor_modes(backend: str) -> None:
    from gpulite.fit import SHARED_NOISE

    # Common random numbers across rows (bit 63 of noise_seed): identical rows must match.
    spec_crn = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=4,
        n_steps=80,
        dt=0.05,
        period=0.2,
        retain_traces=True,
        compute_features=False,
        noise_nsig=(0.03, 0.03),
        noise_seed=19 | SHARED_NOISE,
    )
    cpu_crn = gpulite.sweep_sync(spec_crn, device="cpu")
    res_crn = cpu_crn if backend == "cpu" else gpulite.sweep_sync(spec_crn, device=backend)
    _assert_close_to_cpu(res_crn, cpu_crn, check_traces=True, check_feats=False)
    for row in range(1, 4):
        np.testing.assert_array_equal(res_crn["traces"][row], res_crn["traces"][0])

    # No monitor (period=None): traces and features both None, n_emit == 0.
    spec_nomon = gpulite.build_mpr_sweep(
        CONN, n_sweep=4, n_steps=30, dt=0.05, period=None, retain_traces=True, compute_features=True
    )
    res_nomon = gpulite.sweep_sync(spec_nomon, device=backend)
    assert res_nomon["n_emit"] == 0
    assert res_nomon["traces"] is None
    assert res_nomon["features"] is None
    assert int(np.sum(res_nomon["had_nonfinite"])) == 0


def test_multi_chunk_and_subbatch_metal() -> None:
    if "metal" not in BACKENDS:
        pytest.skip("metal backend unavailable")

    # 1. Multi-chunk (> 512 steps -> 3 pipelined command buffers) stochastic sweep.
    B_mc = 16
    spec_mc = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=B_mc,
        n_steps=1100,
        dt=0.05,
        period=0.5,
        coupling_scale=np.linspace(0.2, 2.0, B_mc, dtype=np.float32),
        retain_traces=True,
        compute_features=True,
        noise_nsig=(0.02, 0.02),
        noise_seed=19,
    )
    cpu_mc = gpulite.sweep_sync(spec_mc, device="cpu")
    mtl_mc = gpulite.sweep_metal(spec_mc)
    _assert_close_to_cpu(mtl_mc, cpu_mc, check_traces=True, check_feats=True)

    # 2. Sub-batching (> 0.75 GiB arena budget splits B=2600 into 2 sub-batches with row_seed_offset).
    B_sb = 2600
    spec_sb = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=B_sb,
        n_steps=12,
        dt=0.05,
        period=0.2,
        coupling_scale=np.linspace(0.2, 2.2, B_sb, dtype=np.float32),
        retain_traces=True,
        compute_features=True,
        noise_nsig=(0.05, 0.05),
        noise_seed=19,
    )
    cpu_sb = gpulite.sweep_sync(spec_sb, device="cpu")
    mtl_sb = gpulite.sweep_metal(spec_sb)
    assert 1 <= mtl_sb["gpu_batch_size"] < B_sb
    _assert_close_to_cpu(mtl_sb, cpu_sb, check_traces=True, check_feats=True)


def test_fc_fcd_fit_metal_parity() -> None:
    if "metal" not in BACKENDS:
        pytest.skip("metal backend unavailable")
    from gpulite.fit import FcFcdProblem, fit_sync

    prob = FcFcdProblem(CONN, n_steps=1000, burn=20, win=40, step=20)
    probe = np.array([prob.truth, [4.8, -4.6], [5.2, -4.6], [3.0, -4.6]], dtype=np.float32)
    l_cpu = prob.loss_from_traces(gpulite.sweep_sync(prob.spec(probe), device="cpu")["traces"])
    l_mtl = prob.loss_from_traces(gpulite.sweep_sync(prob.spec(probe), device="metal")["traces"])
    np.testing.assert_allclose(l_mtl, l_cpu, rtol=1e-2, atol=5e-3)

    es_cpu = fit_sync(prob, "cpu", method="es", gens=2, pop=8, seed=0)
    es_mtl = fit_sync(prob, "metal", method="es", gens=2, pop=8, seed=0)
    np.testing.assert_allclose(es_mtl["best_loss"], es_cpu["best_loss"], rtol=1e-2, atol=5e-3)
    np.testing.assert_allclose(es_mtl["best_theta"], es_cpu["best_theta"], rtol=1e-4, atol=1e-4)

    fd_cpu = fit_sync(prob, "cpu", method="fd", steps=2, starts=2, seed=0)
    fd_mtl = fit_sync(prob, "metal", method="fd", steps=2, starts=2, seed=0)
    np.testing.assert_allclose(fd_mtl["best_loss"], fd_cpu["best_loss"], rtol=1e-2, atol=5e-3)


def test_concurrent_metal_sweep_and_tape() -> None:
    if "metal" not in BACKENDS:
        pytest.skip("metal backend unavailable")
    from concurrent.futures import ThreadPoolExecutor

    from gpulite.dl import vsearch as vs
    from gpulite.dl.backends import run_tape

    spec = gpulite.build_mpr_sweep(
        CONN,
        n_sweep=16,
        n_steps=80,
        dt=0.05,
        period=0.2,
        retain_traces=True,
        compute_features=True,
        noise_nsig=(0.03, 0.03),
        noise_seed=19,
    )
    cpu_sw = gpulite.sweep_cpu(spec)
    cfg = vs.VSearchCfg(n_loc=8, d=16, heads=2, dk=8, T=3, batch=16)
    tape = vs.build_train_tape(cfg, 2, 2, 3e-3, seed=3)
    cpu_tp = run_tape(tape, "cpu")

    def worker(i: int) -> int:
        if i % 2 == 0:
            res = gpulite.sweep_metal(spec)
            _assert_close_to_cpu(res, cpu_sw, check_traces=True, check_feats=True)
        else:
            res = run_tape(tape, "metal")
            np.testing.assert_allclose(res["out"][:2], cpu_tp["out"][:2], rtol=2e-3, atol=2e-3)
        return i

    with ThreadPoolExecutor(max_workers=4) as ex:
        assert list(ex.map(worker, range(8))) == list(range(8))
