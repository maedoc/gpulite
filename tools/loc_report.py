#!/usr/bin/env python3
"""Exact line counts: shared vs per-backend runtime code, and test code (generated files excluded)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def lines(path: str) -> list[str]:
    return (ROOT / path).read_text(encoding="utf-8").splitlines()


def n(path: str) -> int:
    return len(lines(path))


def span(path: str, start_pat: str, end_pat: str | None) -> int:
    ls = lines(path)
    a = next(i for i, l in enumerate(ls) if re.search(start_pat, l))
    b = next((i for i in range(a + 1, len(ls)) if re.search(end_pat, ls[i])), len(ls)) if end_pat else len(ls)
    return b - a


def main() -> int:
    # --- mixed files: split by anchors ------------------------------------
    mpr_total = n("src/mpr_sweep.hpp")
    mpr_cpu = span("src/mpr_sweep.hpp", r"^inline MprSweepResult run_mpr_sweep_cpu", r"^enum class GpuPipelineId")
    # the GPU planner section header precedes GpuPipelineId by a comment block
    vk_total = n("src/vk_runner.hpp")
    vk_abi = span("src/vk_runner.hpp", r"^namespace vk \{", r"^inline void vk_check")
    cu_total = n("src/cuda_hip_runner.hpp")
    cuda_rt = span("src/cuda_hip_runner.hpp", r"^namespace cuda_rt \{", r"^\}  // namespace cuda_rt")
    hip_rt = span("src/cuda_hip_runner.hpp", r"^namespace hip_rt \{", r"^\}  // namespace hip_rt")
    nbm = n("src/nb_module.cpp")

    shared_sweep = {
        "src/mpr_sweep.hpp (types, Philox, validate, GPU planner/unpack)": mpr_total - mpr_cpu,
        "src/gpu_common.hpp": n("src/gpu_common.hpp"),
        "src/nb_module.cpp": nbm,
        "gpulite/__init__.py": n("gpulite/__init__.py"),
        "gpulite/fit.py (FC/FCD fit)": n("gpulite/fit.py"),
    }
    shared_dl = {
        "gpulite/dl/ops.py (op ABI)": n("gpulite/dl/ops.py"),
        "gpulite/dl/tape.py (tape builder + autodiff)": n("gpulite/dl/tape.py"),
        "gpulite/dl/vsearch.py (reduced two-stage model)": n("gpulite/dl/vsearch.py"),
        "gpulite/dl/backends.py (dispatch)": n("gpulite/dl/backends.py"),
    }
    wgsl_sweep = sum(n(f"gpulite/shaders/{p.name}") for p in (ROOT / "gpulite/shaders").glob("*.wgsl"))
    wgsl_dl = sum(n(f"gpulite/shaders_dl/{p.name}") for p in (ROOT / "gpulite/shaders_dl").glob("*.wgsl"))
    shared_kernels = {
        "WGSL sweep kernels (WebGPU+wgpu+Vulkan+Metal)": wgsl_sweep,
        "WGSL training-tape kernels (same 4 backends)": wgsl_dl,
        "CUDA/HIP sweep kernels (src/cuda_hip_kernels.hpp)": n("src/cuda_hip_kernels.hpp"),
        "CUDA/HIP training-tape kernels (src/cuda_hip_dl_kernels.hpp)": n("src/cuda_hip_dl_kernels.hpp"),
        "CUDA/HIP shared loader/dlopen glue (cuda_hip_runner.hpp)": cu_total - cuda_rt - hip_rt,
    }
    per_backend = {
        "cpu": {"src/mpr_sweep.hpp run_mpr_sweep_cpu (C++ SIMD)": mpr_cpu, "gpulite/dl/cpu.py (numpy interpreter)": n("gpulite/dl/cpu.py")},
        "webgpu (browser, pyjs+JS)": {"gpulite/webgpu_runner.py": n("gpulite/webgpu_runner.py")},
        "wgpu (native wgpu-py)": {"gpulite/wgpu_native_runner.py": n("gpulite/wgpu_native_runner.py")},
        "vulkan": {"src/vk_runner.hpp (incl. %d lines inline Vulkan ABI)" % vk_abi: vk_total},
        "metal": {"src/metal_runner.hpp": n("src/metal_runner.hpp"), "src/metal_runner.mm": n("src/metal_runner.mm")},
        "cuda": {"src/cuda_hip_runner.hpp cuda_rt": cuda_rt},
        "hip": {"src/cuda_hip_runner.hpp hip_rt": hip_rt},
    }
    tests_shared = {p: n(p) for p in ("tests/test_host_cpp.py", "tests/test_all_backends.py", "tests/test_dl_tape.py", "tests/test_dl_backends.py", "tests/test_fit.py")}
    tests_harness = {p: n(p) for p in ("tests/colab_bench_all.py", "tests/colab_bench_usecases.py", "tests/colab_run_lite_bench.py", "tests/colab_setup.py")}

    def tot(d):
        return sum(d.values())

    rt_shared = tot(shared_sweep) + tot(shared_dl) + tot(shared_kernels)
    rt_back = sum(tot(v) for v in per_backend.values())
    out = {
        "runtime_shared": {"sweep_core": shared_sweep, "training_core": shared_dl, "kernels": shared_kernels, "total": rt_shared},
        "runtime_per_backend": {k: {"files": v, "total": tot(v)} for k, v in per_backend.items()},
        "runtime_per_backend_total": rt_back,
        "runtime_total": rt_shared + rt_back,
        "tests_shared": {"files": tests_shared, "total": tot(tests_shared)},
        "tests_harness": {"files": tests_harness, "total": tot(tests_harness)},
        "shared_fraction_runtime": rt_shared / (rt_shared + rt_back),
        "notes": "Excluded: generated src/gpulite_*_{spv,msl}*.hpp, benchmark JSON, notebooks, docs, CI/build files.",
    }
    if "--json" in sys.argv:
        print(json.dumps(out, indent=1))
        return 0
    print(f"Runtime shared  : {rt_shared}")
    for k, d in (("sweep core", shared_sweep), ("training core", shared_dl), ("kernels", shared_kernels)):
        print(f"  {k:14s}: {tot(d)}")
    print(f"Runtime per-backend: {rt_back}")
    for k, v in per_backend.items():
        print(f"  {k:28s}: {tot(v)}")
    print(f"Runtime total: {rt_shared + rt_back}  (shared {100 * out['shared_fraction_runtime']:.1f}%)")
    print(f"Tests shared: {tot(tests_shared)}   harness: {tot(tests_harness)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
