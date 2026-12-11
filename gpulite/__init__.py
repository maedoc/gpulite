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
    out["device_used"] = f"cpu:{_gpulite_cpp.build_arch()}"
    return out


def build_arch() -> str:
    return _gpulite_cpp.build_arch()


try:
    from .webgpu_runner import sweep, sweep_webgpu, webgpu_device_info
except ImportError:
    # pyjs is only present in the emscripten-wasm32 runtime.
    async def webgpu_device_info() -> dict[str, Any]:
        return {"available": False, "reason": "not running in browser WASM runtime"}

    async def sweep_webgpu(spec: SweepSpec) -> dict[str, Any]:
        raise RuntimeError("WebGPU sweep requires the JupyterLite WASM runtime")

    async def sweep(spec: SweepSpec, *, device: str = "auto") -> dict[str, Any]:
        if device in ("auto", "cpu"):
            return sweep_cpu(spec)
        raise RuntimeError(f"Requested device {device!r} unavailable outside browser WASM")


__all__ = [
    "Connectome76",
    "SweepSpec",
    "build_arch",
    "build_mpr_sweep",
    "load_connectivity_76",
    "sweep",
    "sweep_cpu",
    "sweep_webgpu",
    "webgpu_device_info",
]
