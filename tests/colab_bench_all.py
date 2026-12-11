#!/usr/bin/env python3
"""Full native multi-backend parity + performance benchmark runner (Colab T4 / Linux GPU)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np

import gpulite


def _time_warm(
    spec: gpulite.SweepSpec, *, backend: str, reps: int = 3
) -> dict[str, Any]:
    wall_samples: list[float] = []
    exec_samples: list[float] = []
    prep_samples: list[float] = []
    unpack_samples: list[float] = []
    last_res: dict[str, Any] = {}
    for _ in range(reps):
        t0 = time.perf_counter()
        res = gpulite.sweep_sync(spec, device=backend)
        wall_s = time.perf_counter() - t0
        wall_samples.append(wall_s)
        tm = res.get("timings") or {}
        exec_samples.append(float(tm.get("gpu_exec_map_s", 0.0)))
        prep_samples.append(float(tm.get("prepare_s", 0.0)))
        unpack_samples.append(float(tm.get("unpack_s", 0.0)))
        last_res = res

    med_wall = float(statistics.median(wall_samples))
    return {
        "median_wall_ms": med_wall * 1000.0,
        "min_wall_ms": float(min(wall_samples)) * 1000.0,
        "sweeps_per_s": float(spec.n_sweep) / med_wall if med_wall > 0.0 else 0.0,
        "gpu_exec_map_ms": float(statistics.median(exec_samples)) * 1000.0,
        "prepare_ms": float(statistics.median(prep_samples)) * 1000.0,
        "unpack_ms": float(statistics.median(unpack_samples)) * 1000.0,
        "device_used": str(last_res.get("device_used", backend)),
        "gpu_batch_size": int(last_res.get("gpu_batch_size", spec.n_sweep)),
        "had_nonfinite": int(np.sum(last_res["had_nonfinite"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/colab_t4_all_backends.json")
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument("--require-backends", default="cpu,vulkan,wgpu,cuda")
    args = parser.parse_args()

    devs = gpulite.available_devices()
    print("=== Platform ===")
    print("python:", sys.version.split()[0], "machine:", platform.machine())
    print("build_arch:", gpulite.build_arch())
    print("devices:")
    for d in devs:
        print(" ", d)

    if not args.skip_pytest:
        print("\n=== Running pytest tests/test_all_backends.py ===", flush=True)
        test_file = str(Path(__file__).resolve().parent / "test_all_backends.py")
        subprocess.run(
            [sys.executable, "-m", "pytest", "-v", test_file],
            cwd="/tmp",
            check=True,
        )

    present_backends = [b for b in ("cpu", "vulkan", "wgpu", "cuda", "metal", "hip")
                        if any(d["backend"] == b for d in devs)]
    required = [x.strip() for x in args.require_backends.split(",") if x.strip()]
    missing_req = [b for b in required if b not in present_backends]
    if missing_req:
        raise RuntimeError(f"Required backends missing: {missing_req}; present={present_backends}")

    conn = gpulite.load_connectivity_76()

    # Check unavailable backends fail cleanly
    unavailable_checks: dict[str, str] = {}
    for b in ("metal", "hip", "cuda", "vulkan", "wgpu"):
        if b not in present_backends:
            try:
                gpulite.sweep_sync(gpulite.build_mpr_sweep(conn, n_sweep=2, n_steps=10), device=b)
                raise RuntimeError(f"Expected unavailable backend {b!r} to raise")
            except RuntimeError as exc:
                unavailable_checks[b] = str(exc)

    # Cold init/compile timings measured on fresh small spec BEFORE warm loops
    cold_init: dict[str, dict[str, float]] = {}
    init_spec = gpulite.build_mpr_sweep(
        conn, n_sweep=4, n_steps=20, dt=0.05, period=0.2,
        retain_traces=True, compute_features=True, noise_nsig=None,
    )
    for b in present_backends:
        t0 = time.perf_counter()
        res = gpulite.sweep_sync(init_spec, device=b)
        t1 = time.perf_counter()
        tm = res.get("timings") or {}
        cold_init[b] = {
            "first_call_wall_ms": (t1 - t0) * 1000.0,
            "init_compile_ms": float(tm.get("init_compile_s", 0.0)) * 1000.0,
            "device_used": str(res.get("device_used", b)),
        }
        print(f"cold init {b:7s}: wall={cold_init[b]['first_call_wall_ms']:.2f} ms "
              f"(init/compile={cold_init[b]['init_compile_ms']:.2f} ms) -> {cold_init[b]['device_used']}")

    # High-confidence numerical parity checks
    print("\n=== Numerical Parity vs Native CPU ===", flush=True)
    parity: dict[str, Any] = {"det_64": {}, "det_512": {}, "stoch_512": {}}

    spec_det = gpulite.build_mpr_sweep(
        conn,
        n_sweep=64,
        n_steps=200,
        dt=0.05,
        period=0.2,
        coupling_scale=np.linspace(0.2, 2.2, 64, dtype=np.float32),
        retain_traces=True,
        compute_features=True,
        noise_nsig=None,
    )
    cpu_det = gpulite.sweep_sync(spec_det, device="cpu")
    for b in present_backends:
        r = cpu_det if b == "cpu" else gpulite.sweep_sync(spec_det, device=b)
        assert np.array_equal(r["had_nonfinite"], cpu_det["had_nonfinite"])
        td = float(np.max(np.abs(r["traces"] - cpu_det["traces"])))
        fd = max(
            float(np.max(np.abs(r["features"][k] - cpu_det["features"][k])))
            for k in ("mean", "std", "skewness", "kurtosis")
        )
        assert td < 1e-3, f"det_64 {b} trace diff {td}"
        assert fd < 5e-3, f"det_64 {b} feat diff {fd}"
        parity["det_64"][b] = {
            "max_trace_abs_diff": td,
            "max_feat_abs_diff": fd,
            "had_nonfinite": int(np.sum(r["had_nonfinite"])),
        }
        print(f"  det_64   {b:7s}: trace_diff={td:.3e}, feat_diff={fd:.3e}", flush=True)

    spec_det512 = gpulite.build_mpr_sweep(
        conn,
        n_sweep=512,
        n_steps=1000,
        dt=0.05,
        period=0.2,
        coupling_scale=np.linspace(0.2, 2.2, 512, dtype=np.float32),
        retain_traces=False,
        compute_features=True,
        noise_nsig=None,
    )
    cpu_det512 = gpulite.sweep_sync(spec_det512, device="cpu")
    for b in present_backends:
        r = cpu_det512 if b == "cpu" else gpulite.sweep_sync(spec_det512, device=b)
        assert np.array_equal(r["had_nonfinite"], cpu_det512["had_nonfinite"])
        fd = max(
            float(np.max(np.abs(r["features"][k] - cpu_det512["features"][k])))
            for k in ("mean", "std", "skewness", "kurtosis")
        )
        assert fd < 5e-3, f"det_512 {b} feat diff {fd}"
        parity["det_512"][b] = {
            "max_feat_abs_diff": fd,
            "had_nonfinite": int(np.sum(r["had_nonfinite"])),
        }
        print(f"  det_512  {b:7s}: max_feat_diff={fd:.3e}", flush=True)

    spec_stoch = gpulite.build_mpr_sweep(
        conn,
        n_sweep=512,
        n_steps=1000,
        dt=0.05,
        period=0.2,
        coupling_scale=np.linspace(0.2, 2.2, 512, dtype=np.float32),
        retain_traces=False,
        compute_features=True,
        noise_nsig=(0.05, 0.05),
        noise_seed=19,
    )
    cpu_stoch = gpulite.sweep_sync(spec_stoch, device="cpu")
    for b in present_backends:
        r = cpu_stoch if b == "cpu" else gpulite.sweep_sync(spec_stoch, device=b)
        assert np.array_equal(r["had_nonfinite"], cpu_stoch["had_nonfinite"])
        diffs = {
            k: np.abs(r["features"][k] - cpu_stoch["features"][k])
            for k in ("mean", "std", "skewness", "kurtosis")
        }
        med_fd = max(float(np.median(diffs[k])) for k in diffs)
        p999_fd = max(float(np.percentile(diffs[k], 99.9)) for k in diffs)
        max_fd = max(float(np.max(diffs[k])) for k in diffs)
        assert med_fd < 1e-4, f"stoch_512 {b} median feat diff {med_fd}"
        assert p999_fd < 5e-3, f"stoch_512 {b} p99.9 feat diff {p999_fd}"
        parity["stoch_512"][b] = {
            "median_feat_abs_diff": med_fd,
            "p999_feat_abs_diff": p999_fd,
            "max_feat_abs_diff": max_fd,
            "had_nonfinite": int(np.sum(r["had_nonfinite"])),
        }
        print(
            f"  stoch512 {b:7s}: med={med_fd:.3e}, p99.9={p999_fd:.3e}, max={max_fd:.3e}",
            flush=True,
        )

    # Performance sweep matrix
    workloads = [
        (
            "MPR-Raw",
            dict(
                n_steps=400,
                dt=0.05,
                period=0.2,
                retain_traces=True,
                compute_features=False,
                noise_nsig=None,
            ),
        ),
        (
            "MPR-StochFeat",
            dict(
                n_steps=1000,
                dt=0.05,
                period=0.2,
                retain_traces=False,
                compute_features=True,
                noise_nsig=(0.05, 0.05),
                noise_seed=19,
            ),
        ),
    ]
    batches = [16, 64, 256, 512, 1024, 2048]
    results: list[dict[str, Any]] = []

    print("\n=== Benchmarks ===")
    for wname, wcfg in workloads:
        for B in batches:
            G = np.linspace(0.2, 2.2, B, dtype=np.float32)
            spec = gpulite.build_mpr_sweep(conn, n_sweep=B, coupling_scale=G, **wcfg)
            row: dict[str, Any] = {"workload": wname, "B": B, "n_steps": wcfg["n_steps"], "backends": {}}
            for b in present_backends:
                reps = 2 if (b == "cpu" and B >= 1024) else 3
                _ = gpulite.sweep_sync(spec, device=b)  # warm-up
                metrics = _time_warm(spec, backend=b, reps=reps)
                row["backends"][b] = metrics
            summary = " | ".join(
                f"{b}:{row['backends'][b]['median_wall_ms']:.1f}ms"
                for b in present_backends
            )
            print(f"  {wname:13s} B={B:4d} -> {summary}")
            results.append(row)

    report = {
        "env": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "build_arch": gpulite.build_arch(),
            "gpulite_version": getattr(gpulite, "__version__", "0.1.0"),
        },
        "available_devices": devs,
        "present_backends": present_backends,
        "unavailable_checks": unavailable_checks,
        "cold_init": cold_init,
        "parity": parity,
        "benchmarks": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
