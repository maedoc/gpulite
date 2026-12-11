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
