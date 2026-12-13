"""Minimal Montbrio-Pazo-Roxin parameter sweep helpers (WASM SIMD CPU & WebGPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import _gpulite_cpp

_PKG_DIR = Path(__file__).resolve().parent


@dataclass
class Connectome76:
    weights: np.ndarray
    tract_lengths: np.ndarray
    centres: np.ndarray
    region_labels: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    csr_weights: np.ndarray
    csr_lengths: np.ndarray

    @property
    def n_nodes(self) -> int:
        return int(self.weights.shape[0])

    def compute_idelays(self, speed: float = 3.0, dt: float = 0.05) -> np.ndarray:
        if speed <= 0.0:
            return np.zeros(self.csr_lengths.shape, dtype=np.uint32)
        d = np.rint(self.csr_lengths / (np.float32(speed) * np.float32(dt)))
        return np.maximum(d, 0).astype(np.uint32)


def _dense_to_csr(
    weights: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = weights.shape[0]
    indptr = np.zeros(n + 1, dtype=np.int32)
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    dlens: list[np.ndarray] = []
    for i in range(n):
        nz = np.flatnonzero(weights[i] != 0.0)
        cols.append(nz.astype(np.int32))
        vals.append(weights[i, nz].astype(np.float32))
        dlens.append(lengths[i, nz].astype(np.float32))
        indptr[i + 1] = indptr[i] + len(nz)
    if indptr[-1] == 0:
        return (
            indptr,
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
    return (
        indptr,
        np.concatenate(cols),
        np.concatenate(vals),
        np.concatenate(dlens),
    )


def load_connectivity_76(
    *, normalize_rows: bool = True, zero_diagonal: bool = True
) -> Connectome76:
    """Load the bundled 76-region TVB default connectome as CSR arrays."""
    npz = np.load(_PKG_DIR / "data" / "connectivity_76.npz", allow_pickle=False)
    weights = np.array(npz["weights"], dtype=np.float32, copy=True)
    lengths = np.array(npz["tract_lengths"], dtype=np.float32, copy=True)
    centres = np.array(npz["centres"], dtype=np.float32, copy=True)
    labels = np.array(npz["region_labels"], copy=True)

    if zero_diagonal:
        np.fill_diagonal(weights, 0.0)
        np.fill_diagonal(lengths, 0.0)
    if normalize_rows:
        row_sum = np.maximum(weights.sum(axis=1, keepdims=True), np.float32(1.0))
        weights = (weights / row_sum).astype(np.float32)

    indptr, indices, csr_weights, csr_lengths = _dense_to_csr(weights, lengths)
    return Connectome76(
        weights=weights,
        tract_lengths=lengths,
        centres=centres,
        region_labels=labels,
        indptr=indptr,
        indices=indices,
        csr_weights=csr_weights,
        csr_lengths=csr_lengths,
    )


def _broadcast_param(val: Any, n_sweep: int, n_nodes: int) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float32)
    if arr.ndim == 0:
        return np.full((n_sweep, n_nodes), float(arr), dtype=np.float32)
    if arr.shape == (n_sweep,):
        return np.broadcast_to(arr[:, None], (n_sweep, n_nodes)).copy()
    if arr.shape == (n_nodes,):
        return np.broadcast_to(arr[None, :], (n_sweep, n_nodes)).copy()
    if arr.shape == (n_sweep, n_nodes):
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise ValueError(
        f"Cannot broadcast parameter of shape {arr.shape} to ({n_sweep}, {n_nodes})"
    )


def _broadcast_1d(val: Any, n_sweep: int) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float32)
    if arr.ndim == 0:
        return np.full((n_sweep,), float(arr), dtype=np.float32)
    if arr.shape == (n_sweep,):
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise ValueError(f"Cannot broadcast scale of shape {arr.shape} to ({n_sweep},)")


def _broadcast_x0(x0: Any, n_sweep: int, n_nodes: int) -> np.ndarray:
    if x0 is None:
        out = np.zeros((n_sweep, 2, n_nodes), dtype=np.float32)
        out[:, 0, :] = 0.25
        out[:, 1, :] = -0.8
        return out
    arr = np.asarray(x0, dtype=np.float32)
    if arr.shape == (2, n_nodes):
        return np.broadcast_to(arr[None, :, :], (n_sweep, 2, n_nodes)).copy()
    if arr.shape == (n_sweep, 2, n_nodes):
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise ValueError(f"x0 must have shape (2, {n_nodes}) or ({n_sweep}, 2, {n_nodes})")


@dataclass
class SweepSpec:
    n_sweep: int
    n_steps: int
    n_nodes: int
    dt: float
    istep: int
    retain_traces: bool
    compute_features: bool
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    idelays: np.ndarray
    cfun_a: float
    cfun_b: float
    coupling_scale: np.ndarray
    params: np.ndarray  # shape (n_sweep, n_nodes, 7) -> flat
    x0: np.ndarray      # shape (n_sweep, 2, n_nodes) -> flat
    noise_active: bool
    noise_seed: int
    nsig0: float
    nsig1: float


def build_mpr_sweep(
    connectome: Connectome76,
    *,
    n_sweep: int | None = None,
    n_steps: int = 4000,
    dt: float = 0.05,
    speed: float = 3.0,
    cfun_a: float = 0.15,
    cfun_b: float = 0.0,
    coupling_scale: Any = 1.0,
    tau: Any = 1.0,
    I: Any = 0.0,
    Delta: Any = 1.0,
    J: Any = 15.0,
    eta: Any = -5.0,
    cr: Any = 1.0,
    cv: Any = 0.0,
    x0: Any = None,
    period: float | None = 0.5,
    retain_traces: bool = False,
    compute_features: bool = True,
    noise_nsig: tuple[float, float] | None = None,
    noise_seed: int = 19,
) -> SweepSpec:
    """Construct a normalized MPR parameter sweep specification."""
    if n_sweep is None:
        inferred = 1
        for candidate in (coupling_scale, tau, I, Delta, J, eta, cr, cv):
            arr = np.asarray(candidate)
            if arr.ndim >= 1 and arr.shape[0] != connectome.n_nodes:
                inferred = max(inferred, int(arr.shape[0]))
        n_sweep = inferred

    n_nodes = connectome.n_nodes
    p_cols = [
        _broadcast_param(v, n_sweep, n_nodes)
        for v in (tau, I, Delta, J, eta, cr, cv)
    ]
    params = np.stack(p_cols, axis=-1).astype(np.float32)
    cscale = _broadcast_1d(coupling_scale, n_sweep)
    x0_arr = _broadcast_x0(x0, n_sweep, n_nodes)
    idelays = connectome.compute_idelays(speed=speed, dt=dt)

    istep = 0 if (period is None or period <= 0.0) else max(1, int(round(period / dt)))
    noise_active = noise_nsig is not None and (noise_nsig[0] > 0.0 or noise_nsig[1] > 0.0)
    nsig0 = float(noise_nsig[0]) if noise_nsig is not None else 0.0
    nsig1 = float(noise_nsig[1]) if noise_nsig is not None else 0.0

    return SweepSpec(
        n_sweep=int(n_sweep),
        n_steps=int(n_steps),
        n_nodes=n_nodes,
        dt=float(dt),
        istep=istep,
        retain_traces=bool(retain_traces),
        compute_features=bool(compute_features),
        indptr=np.ascontiguousarray(connectome.indptr, dtype=np.int32),
        indices=np.ascontiguousarray(connectome.indices, dtype=np.int32),
        weights=np.ascontiguousarray(connectome.csr_weights, dtype=np.float32),
        idelays=np.ascontiguousarray(idelays, dtype=np.uint32),
        cfun_a=float(cfun_a),
        cfun_b=float(cfun_b),
        coupling_scale=cscale,
        params=np.ascontiguousarray(params.ravel(), dtype=np.float32),
        x0=np.ascontiguousarray(x0_arr.ravel(), dtype=np.float32),
        noise_active=noise_active,
        noise_seed=int(noise_seed),
        nsig0=nsig0,
        nsig1=nsig1,
    )


def sweep_cpu(spec: SweepSpec, *, row_seed_offset: int = 0) -> dict[str, Any]:
    """Run an MPR sweep synchronously on the C++ SIMD CPU backend."""
    out = _gpulite_cpp.run_cpu_sweep(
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
        row_seed_offset,
    )
    out["backend"] = "cpu"
    out["device_used"] = f"cpu:{_gpulite_cpp.build_arch()}"
    return out


def build_arch() -> str:
    return _gpulite_cpp.build_arch()


def _spec_cpp_args(spec: SweepSpec) -> tuple[Any, ...]:
    return (
        int(spec.n_sweep),
        int(spec.n_steps),
        int(spec.n_nodes),
        float(spec.dt),
        int(spec.istep),
        bool(spec.retain_traces),
        bool(spec.compute_features),
        np.ascontiguousarray(spec.indptr, dtype=np.int32).reshape(-1),
        np.ascontiguousarray(spec.indices, dtype=np.int32).reshape(-1),
        np.ascontiguousarray(spec.weights, dtype=np.float32).reshape(-1),
        np.ascontiguousarray(spec.idelays, dtype=np.uint32).reshape(-1),
        float(spec.cfun_a),
        float(spec.cfun_b),
        np.ascontiguousarray(spec.coupling_scale, dtype=np.float32).reshape(-1),
        np.ascontiguousarray(spec.params, dtype=np.float32).reshape(-1),
        np.ascontiguousarray(spec.x0, dtype=np.float32).reshape(-1),
        bool(spec.noise_active),
        int(spec.noise_seed),
        float(spec.nsig0),
        float(spec.nsig1),
        0,
    )


def _run_native_backend(backend: str, fn: Any, spec: SweepSpec, *, device_index: int = -1) -> dict[str, Any]:
    import time as _time

    t0 = _time.perf_counter()
    out = fn(*_spec_cpp_args(spec), int(device_index))
    wall_s = _time.perf_counter() - t0
    dev_name = str(out.get("device_name") or backend)
    out["backend"] = backend
    out["device_used"] = f"{backend}:{dev_name}"
    out.setdefault("wall_s", wall_s)
    return out


def available_devices() -> list[dict[str, Any]]:
    """Return available CPU and GPU execution backends on this machine."""
    import sys as _sys

    devs: list[dict[str, Any]] = [
        {
            "backend": "cpu",
            "index": 0,
            "id": "cpu:0",
            "name": f"cpu:{_gpulite_cpp.build_arch()}",
            "is_hardware_gpu": False,
            "supports_fp64": True,
        }
    ]
    if _sys.platform == "emscripten":
        try:
            from .webgpu_runner import webgpu_device_info_sync

            info = webgpu_device_info_sync()
            if info.get("available"):
                ad = info.get("adapter") or {}
                devs.append(
                    {
                        "backend": "webgpu",
                        "index": 0,
                        "id": "webgpu:0",
                        "name": f"webgpu:{ad.get('vendor', '') or ad.get('device', 'gpu')}",
                        "is_hardware_gpu": not bool(ad.get("isFallbackAdapter", False)),
                        "supports_fp64": False,
                        "adapter": ad,
                        "limits": info.get("limits", {}),
                    }
                )
        except Exception:
            pass
        return devs
    devs.extend(dict(d) for d in _gpulite_cpp.available_native_devices())
    try:
        from .wgpu_native_runner import enumerate_wgpu_adapters

        devs.extend(enumerate_wgpu_adapters())
    except Exception:
        pass
    return devs


def sweep_vulkan(spec: SweepSpec, *, device_index: int = -1) -> dict[str, Any]:
    return _run_native_backend("vulkan", _gpulite_cpp.run_vulkan_sweep, spec, device_index=device_index)


def sweep_metal(spec: SweepSpec, *, device_index: int = -1) -> dict[str, Any]:
    return _run_native_backend("metal", _gpulite_cpp.run_metal_sweep, spec, device_index=device_index)


def sweep_cuda(spec: SweepSpec, *, device_index: int = -1) -> dict[str, Any]:
    return _run_native_backend("cuda", _gpulite_cpp.run_cuda_sweep, spec, device_index=device_index)


def sweep_hip(spec: SweepSpec, *, device_index: int = -1) -> dict[str, Any]:
    return _run_native_backend("hip", _gpulite_cpp.run_hip_sweep, spec, device_index=device_index)


def sweep_wgpu_native(spec: SweepSpec, *, device_index: int = -1) -> dict[str, Any]:
    from .wgpu_native_runner import sweep_wgpu_native as _sweep_wgpu_native

    return _sweep_wgpu_native(spec, device_index=device_index)


def sweep_sync(
    spec: SweepSpec, *, device: str = "auto", device_index: int = -1
) -> dict[str, Any]:
    """Synchronously execute an MPR sweep on the requested or best available backend."""
    import sys as _sys

    if device == "cpu":
        return sweep_cpu(spec)
    if device == "vulkan":
        return sweep_vulkan(spec, device_index=device_index)
    if device == "metal":
        return sweep_metal(spec, device_index=device_index)
    if device == "cuda":
        return sweep_cuda(spec, device_index=device_index)
    if device == "hip":
        return sweep_hip(spec, device_index=device_index)
    if device in ("wgpu", "webgpu"):
        if _sys.platform == "emscripten":
            from .webgpu_runner import sweep_webgpu_sync

            return sweep_webgpu_sync(spec)
        return sweep_wgpu_native(spec, device_index=device_index)
    if device == "auto":
        if _sys.platform == "emscripten":
            from .webgpu_runner import sweep_webgpu_sync, webgpu_device_info_sync

            info = webgpu_device_info_sync()
            if info.get("available") and not bool((info.get("adapter") or {}).get("isFallbackAdapter", False)):
                return sweep_webgpu_sync(spec)
            return sweep_cpu(spec)
        devs = available_devices()
        for pref in ("metal", "cuda", "hip", "vulkan", "wgpu"):
            for d in devs:
                if d.get("backend") == pref and d.get("is_hardware_gpu"):
                    return sweep_sync(spec, device=pref, device_index=int(d.get("index", 0)))
        return sweep_cpu(spec)
    raise ValueError(
        f"Unknown sweep device {device!r}; expected 'auto', 'cpu', 'vulkan', "
        "'metal', 'cuda', 'hip', 'wgpu', or 'webgpu'"
    )


import sys as _gpulite_sys

if _gpulite_sys.platform == "emscripten":
    from .webgpu_runner import sweep_webgpu, webgpu_device_info
    from .webgpu_runner import sweep as _wasm_sweep

    async def sweep(
        spec: SweepSpec, *, device: str = "auto", device_index: int = -1
    ) -> dict[str, Any]:
        if device in ("auto", "cpu", "webgpu"):
            return await _wasm_sweep(spec, device=device)
        if device in ("vulkan", "metal", "cuda", "hip", "wgpu"):
            raise RuntimeError(f"Backend {device!r} is unavailable inside browser WASM")
        raise ValueError(f"Unknown sweep device {device!r}")

else:
    async def webgpu_device_info(device_index: int = -1) -> dict[str, Any]:
        from .wgpu_native_runner import wgpu_device_info as _wgpu_info

        return _wgpu_info(device_index=device_index)

    async def sweep_webgpu(
        spec: SweepSpec, *, device_index: int = -1, sync_per_chunk: bool = True
    ) -> dict[str, Any]:
        del sync_per_chunk
        return sweep_wgpu_native(spec, device_index=device_index)

    async def sweep(
        spec: SweepSpec, *, device: str = "auto", device_index: int = -1
    ) -> dict[str, Any]:
        return sweep_sync(spec, device=device, device_index=device_index)


__all__ = [
    "Connectome76",
    "SweepSpec",
    "available_devices",
    "build_arch",
    "build_mpr_sweep",
    "load_connectivity_76",
    "sweep",
    "sweep_cpu",
    "sweep_cuda",
    "sweep_hip",
    "sweep_metal",
    "sweep_sync",
    "sweep_vulkan",
    "sweep_webgpu",
    "sweep_wgpu_native",
    "webgpu_device_info",
]
