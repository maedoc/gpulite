# `gpulite` — Multi-Backend Parameter Sweeps (CPU SIMD, WebGPU, Vulkan, Metal, CUDA, HIP)

Portable C++17 / WGSL proof-of-concept porting [The Virtual Brain (TVB)](https://github.com/the-virtual-brain/tvb-root) fused **Montbrió–Pazó–Roxin (MPR) + 2-step Heun + delayed CSR connectivity + `TemporalAverage` monitor + online 4th-order Pébay moments (`mean`, `std`, `skewness`, `kurtosis`)** across desktop, datacenter, macOS, and static browser runtimes from a single 76-region source-of-truth core (`224 KB` native portable wheel, zero bundled GPU compilers).

**Live JupyterLite Notebook (GitHub Pages):**
`https://maedoc.github.io/gpulite/lab/index.html?path=mpr_cpu_vs_webgpu.ipynb`

> Open in a WebGPU-enabled browser (Chrome / Edge / Chromium) and run all cells (`Run -> Run All Cells`). Both natively and inside JupyterLite, `gpulite.sweep_sync(spec, device="auto")` runs **synchronously with zero `await`s**: picking the first hardware GPU (`metal` -> `cuda` -> `hip` -> `vulkan` -> `wgpu` natively, or browser `webgpu` via a boot-time helper WebWorker + `Atomics.wait` enabled by COOP/COEP headers injected in `service-worker.js`) and falling back to C++17 SIMD / WASM-SIMD128 CPU.

---

## Architecture & Supported Backends

| Tier / Backend | Execution Path | Shader / Kernel Format | Runtime Dependency | Verified Hardware |
|---|---|---|---|---|
| **CPU (`cpu`)** | C++17 `#pragma omp simd` (`-ffp-contract=off`), FP64 stats | Native C++ (`_gpulite_cpp`) | None (`numpy`) | x86_64 AVX2, WASM `simd128` |
| **Browser WebGPU (`webgpu`)** | JupyterLite `xeus-python` + `pyjs` -> JS `navigator.gpu` | 6 WGSL shaders (`f32` + Dekker–Knuth `ds64`) | WebGPU browser | Chrome on Tesla T4 |
| **Native `wgpu` (`wgpu`)** | `gpulite.wgpu_native_runner` (`wgpu-py` / `wgpu-native`) | Same 6 WGSL shaders (`ds64`) | Optional `pip install wgpu` | Tesla T4 & NVIDIA L4 (Vulkan), Mesa `llvmpipe` |
| **Native Vulkan 1.1 (`vulkan`)** | `src/vk_runner.hpp` (`dlopen` `libvulkan`, zero SDK build dep) | WGSL -> AOT SPIR-V 1.1 ([tools/compile_shaders.py](tools/compile_shaders.py)) | System Vulkan loader + ICD | Tesla T4, NVIDIA L4, Mesa `llvmpipe` |
| **Apple Metal (`metal`)** | `src/metal_runner.mm` (ARC Obj-C++, `MTLResourceStorageModeShared`) | WGSL -> AOT MSL 2.3 via `gpulite-naga-msl` | macOS Metal framework | Apple M1 (macOS 15.5), `macos-15` CI |
| **CUDA (`cuda`)** | `src/cuda_hip_runner.hpp` (`dlopen` driver + NVRTC), real FP64 stats | Headerless C++ kernel source ([src/cuda_hip_kernels.hpp](src/cuda_hip_kernels.hpp)) | NVIDIA Driver + NVRTC | Tesla T4 & NVIDIA L4 (CUDA 13.0) |
| **HIP / ROCm (`hip`)** | Same C++ runner + kernel source (`dlopen` `libamdhip64` + `libhiprtc`) | Shared with CUDA (`kCudaHipKernelPart*`) | AMD ROCm / HIP runtime | Clean unavailable error without ROCm |

```text
  gpulite.sweep_sync(spec, device=...)   /   await gpulite.sweep(spec, device=...)
        │
        ├──▶ gpulite._gpulite_cpp (C++17 nanobind extension: WASM SIDE_MODULE or portable cp311 / cp312-abi3)
        │      ├─ run_cpu_sweep()              ──▶ SIMD C++17 reference + IEEE binary64 stats
        │      ├─ prepare_gpu_sweep()          ──▶ CSR/state packing, Arena directory, 512-step chunk tapes
        │      ├─ unpack_gpu_sweep()           ──▶ IEEE-754 binary64 moments + f32 traces + non-finite flags
        │      ├─ run_vulkan_sweep()           ──▶ AOT SPIR-V 1.1 (`src/gpulite_vk_spv.hpp`) + dlopen libvulkan
        │      ├─ run_metal_sweep()            ──▶ AOT MSL 2.3 (`src/gpulite_metal_msl.hpp`) on macOS
        │      └─ run_cuda_sweep() / run_hip_sweep() ──▶ Runtime NVRTC / HIPRTC + real binary64 stats
        │
        ├──▶ gpulite.webgpu_runner (JupyterLite pyjs TypedArray <-> Browser WebGPU singleton)
        └──▶ gpulite.wgpu_native_runner (optional wgpu-py native WGSL runner)
```

The bundled 76-region TVB default connectome ([gpulite/data/connectivity_76.npz](gpulite/data/connectivity_76.npz)) has `1,494` off-diagonal CSR edges (`idelays` in `[33, 923]` steps at `dt = 0.05 ms`, `speed = 3.0 mm/ms`, giving ring capacity `H_cap = 1024`).

---

## Colab Tesla T4 Multi-Backend Benchmarks

### 1. Native Python Multi-Backend Parity & Throughput ([benchmarks/colab_t4_all_backends.json](benchmarks/colab_t4_all_backends.json))

Measured on Colab NVIDIA **Tesla T4** (`driver 580.82.07`, CUDA 13.0 NVRTC, Vulkan 1.4.312) vs portable C++17 CPU (`cpu:host`, `2` vCPU). Cold first-call time reflects pipeline/PTX compilation (subsequent calls reuse cached pipelines and arenas).

#### Cold First-Call Compile + Parity (`det_64`, `det_512`, `stoch_512`)

| Backend | Cold First Call (`init/compile`) | `det_64` Trace Max Diff | `det_512` (`1000` steps) Feat Max Diff | `stoch_512` Median Diff | `stoch_512` p99.9 Diff | Non-finite |
|---|---:|---:|---:|---:|---:|---:|
| **`cpu`** | `2.0 ms` (`0.0 ms`) | `0` | `0` | `0` | `0` | `0` |
| **`cuda`** | `194.1 ms` (`193.4 ms`) | `2.384e-07` | `3.829e-05` | `4.002e-07` | `1.204e-03` | `0` |
| **`vulkan`** | `124.9 ms` (`119.2 ms`) | `2.384e-07` | `3.829e-05` | `8.371e-07` | `3.499e-03` | `0` |
| **`wgpu`** | `995.9 ms` (`632.0 ms`) | `2.384e-07` | `3.829e-05` | `8.371e-07` | `3.499e-03` | `0` |

> In `stoch_512` (`1000` steps, `nsig=(0.05, 0.05)`), `99.9%` of the `77,824` series agree to `< 3.5e-03` across all GPU backends; one noise-driven critical node at `row=372, node=24` exhibits a timing shift across a saddle-node spike threshold (`max kurtosis diff = 0.293` on `cuda`, `3.850` on `vulkan`/`wgpu`). All `21/21` parity tests in [tests/test_all_backends.py](tests/test_all_backends.py) pass on T4 (`cpu`, `cuda`, `vulkan`, `wgpu`) and locally on Mesa `llvmpipe` (`20/20` tests including `tests/test_host_cpp.py`).

#### Warm Steady-State Wall Time & Speedup vs Native CPU (`B = 2048`) — Tesla T4 & NVIDIA L4

Raw sweep data: [benchmarks/colab_t4_all_backends.json](benchmarks/colab_t4_all_backends.json) (Tesla T4) and [benchmarks/colab_l4_all_backends.json](benchmarks/colab_l4_all_backends.json) (NVIDIA L4, `driver 580.82.07`, cold init: `vulkan 103.8 ms`, `cuda 334.2 ms`, `wgpu 978.1 ms`, identical parity numbers).

| GPU / Workload (`B = 2048`) | `cpu:host` (2 vCPU) | **`cuda`** (NVRTC, FP64 stats) | **`vulkan`** (AOT SPIR-V 1.1 `ds64`) | **`wgpu`** (`wgpu-py` WGSL `ds64`) |
|---|---:|---:|---:|---:|
| **T4 `MPR-Raw`** (`400` steps, `retain_traces=True`) | `1373.7 ms` (`1,491 sw/s`) | **`168.7 ms` (`12,140 sw/s`, `8.1x`)** | **`171.2 ms` (`11,965 sw/s`, `8.0x`)** | `310.9 ms` (`6,588 sw/s`, `4.4x`) |
| **T4 `MPR-StochFeat`** (`1000` steps, `nsig=0.05`, 4 moments) | `9237.1 ms` (`222 sw/s`) | **`146.6 ms` (`13,969 sw/s`, `63.0x`)** | **`187.0 ms` (`10,949 sw/s`, `49.4x`)** | `329.1 ms` (`6,222 sw/s`, `28.1x`) |
| **L4 `MPR-Raw`** (`400` steps, `retain_traces=True`) | `1452.8 ms` (`1,410 sw/s`) | `148.5 ms` (`13,789 sw/s`, `9.8x`) | **`135.2 ms` (`15,142 sw/s`, `10.7x`)** | `247.5 ms` (`8,273 sw/s`, `5.9x`) |
| **L4 `MPR-StochFeat`** (`1000` steps, `nsig=0.05`, 4 moments) | `9156.3 ms` (`224 sw/s`) | **`107.6 ms` (`19,033 sw/s`, `85.1x`)** | **`118.5 ms` (`17,282 sw/s`, `77.3x`)** | `216.2 ms` (`9,474 sw/s`, `42.4x`) |

WGSL -> AOT SPIR-V 1.1 with emulated `ds64` runs within **1.28x** of hand-written NVRTC CUDA on T4 (`187.0` vs `146.6 ms`) and **1.10x** on Ada L4 (`118.5` vs `107.6 ms`) on `MPR-StochFeat` (`B = 2048`), and edges out CUDA on L4 `MPR-Raw` (`135.2` vs `148.5 ms`), while remaining a `~104-125 ms` cold-init AOT Vulkan module with zero runtime compiler.

### 2. Browser JupyterLite WebGPU vs. WASM-SIMD128 ([benchmarks/colab_t4_results.json](benchmarks/colab_t4_results.json))

Measured end-to-end inside JupyterLite (`xeus-python` `wasm32-simd128`) running in headless Chrome (`--enable-unsafe-webgpu`, Tesla T4 via Dawn/Vulkan, `4,000` steps, `dt = 0.05 ms`, `period = 0.5 ms`):

| Benchmark / Batch | WASM `simd128` CPU | **Browser WebGPU `ds64`** | Speedup | Parity / Notes |
|---|---:|---:|---:|---|
| **Deterministic Trace (`B=64`, `2000` steps)** | `0.342 s` (`374.1 k iter/s`) | **`0.184 s` (`0.70 M iter/s`)** | `1.9x` | `trace diff = 3.123e-05`, `kurt diff = 2.773e-04` |
| **`MPR-StochFeat` (`B=512`, `4000` steps)** | `15.497 s` (`132.2 k iter/s`) | **`0.305 s` (`6.72 M iter/s`)** | **`50.8x`** | `kurt diff = 1.656e-04`, `had_nonfinite = 0` |
| **`MPR-Raw` (`B=512` / `B=2048`, `4000` steps)** | `4.884 s` (`419.3 k/s`) | **`0.147 s` (`13.90 M/s`)** / **`0.397 s` (`20.66 M/s`)** | `33.2x` (`B=512`) | — |
| **`MPR-StochFeat` (`B=512` / `B=2048`, `4000` steps)** | `16.067 s` (`127.5 k/s`) | **`0.214 s` (`9.58 M/s`)** / **`0.614 s` (`13.34 M/s`)** | `75.2x` (`B=512`) | — |

---

## Use cases: gradient/optimizer fits and training on the same backends

Two workloads were added on top of the sweep kernels. Both run through the same runners (same 7-binding layout,
same command-tape replay) and have notebooks in the JupyterLite site:
[fit_mpr_fc_fcd.ipynb](notebooks/fit_mpr_fc_fcd.ipynb) and [mhsa_vsearch_two_stage.ipynb](notebooks/mhsa_vsearch_two_stage.ipynb).

1. **MPR FC/FCD fit** ([gpulite/fit.py](gpulite/fit.py)). Fits `(G, eta)` of the 76-region MPR model to pooled-ensemble FC / FCD statistics (`n_rep = 8` common-random-number replicate streams per candidate via bits 56..63 of `noise_seed`, vs an independent 16-replicate target ensemble at `(5.0, -4.6)`). Pooling smooths the chaotic bistable switching so finite-difference gradients point cleanly downhill. Every optimizer iteration is one sweep batch (`candidates x n_rep` rows): **elitist cross-entropy-method ES** (`afit_es`) and **multi-start central-difference Adam** (`afit_fd_adam`, decaying step size & probe width). FC/FCD statistics run on the host (numpy) for every backend.
2. **Reduced two-stage CT-MHSA visual search** ([gpulite/dl/](gpulite/dl/)). Stage 1 = teacher-forced scanpaths, stage 2 = soft-fixation policy, fast-weight
   (delta-rule) multi-head memory, BPTT, AdamW. The forward pass is written once; **reverse-mode gradients are generated at tape-build time**
   (VJP rules emit the same 12-kernel op ABI) and verified against float64 finite differences. It is *reduced* relative to tvb-root PR #820: no CNN fovea,
   variational connectome, RL, hazard-RT or BOLD terms.

### Results on Colab Tesla T4 & NVIDIA L4 (2 vCPU host)

Raw data: [benchmarks/colab_t4_usecases.json](benchmarks/colab_t4_usecases.json) (native backends on T4),
[benchmarks/colab_t4_browser_fit.json](benchmarks/colab_t4_browser_fit.json) and
[benchmarks/colab_t4_browser_vsearch.json](benchmarks/colab_t4_browser_vsearch.json) (Chrome WebGPU, JupyterLite notebooks on T4).
All **55/55** non-Metal tests (sweep parity, tape autodiff, tape cross-backend parity, replicate CRN streams, `fd_gradient` descent + parity, and monotone ES/FD-Adam convergence in [tests/test_fit.py](tests/test_fit.py)) pass on T4 for `cpu`, `cuda`, `vulkan`, and `wgpu`.

**Reduced two-stage CT-MHSA vsearch** (200 + 200 BPTT iterations, batch 64, ~68k commands; chance 0.059, always-absent 0.25):

| Backend | T4 Training (it/s) | L4 Training (it/s) | Held-out accuracy (feature / conjunction) |
|---|---:|---:|---|
| `cpu` (numpy BLAS tape interpreter) | 66.0 (`1.0x`) | 70.1 (`1.0x`) | 0.486 (0.597 / 0.349) |
| `cuda` (NVRTC kernels) | 569.2 (`8.6x`) | **781.4 (`11.1x`)** | 0.502 (0.611 / 0.367) |
| `vulkan` (AOT SPIR-V from WGSL) | 281.4 (`4.3x`) | 342.2 (`4.9x`) | 0.477 (0.583 / 0.345) |
| `wgpu` (WGSL) | 293.7 (`4.5x`) | 357.5 (`5.1x`) | 0.477 (0.583 / 0.345) |
| browser WebGPU (Chrome, T4) | 67.2 (`3.5x` vs `19.1` browser CPU) | — | 0.441 (0.507 / 0.368) |

**MPR FC/FCD fit** (pooled `n_rep = 8`; ES: 10 gens x 48 candidates = 3,840 sims of 6,000 steps; FD-Adam: 10 steps x 10 starts x 5 + 10 final = 4,080 sims; truth `(5.0, -4.6)`):

| Backend (T4) | Sim time ES (s) | Sims/s ES | Sims/s FD-Adam | ES wall (s) | ES best loss / theta | FD-Adam best loss / theta |
|---|---:|---:|---:|---:|---|---|
| `cpu` (C++ SIMD) | 112.9 | 34.0 | 34.6 | 136.0 | `0.110` / `(5.034, -4.597)` | `0.108` / `(4.801, -4.589)` |
| `cuda` | 2.90 | 1,324 | 1,225 | 16.8 | `0.110` / `(5.034, -4.597)` | `0.107` / `(4.801, -4.589)` |
| `vulkan` | 3.50 | 1,097 | 1,041 | 19.6 | `0.110` / `(5.034, -4.597)` | `0.108` / `(4.801, -4.589)` |
| `wgpu` | 6.53 | 588 | 592 | 23.0 | `0.110` / `(5.034, -4.597)` | `0.108` / `(4.801, -4.589)` |
| browser WebGPU vs WASM CPU (`384` CPU sims) | 6.4 | 603 vs 20.5 (`29.5x`) | 623 | 35.2 (`28.8s` stats) | `0.110` / `(5.034, -4.597)` | `0.108` / `(4.801, -4.589)` |

* Simulation alone is 17-39x faster on GPU than native CPU (and `29.5x` on Chrome WebGPU vs WASM CPU), while host numpy FC/FCD stats take `~14-17s` natively (`28.8s` in WASM numpy); moving FC/FCD stats to the GPU is the clear next step.
* Both elitist ES (`theta = (5.034, -4.597)`, monotone `0.115 -> 0.110`) and FD-Adam (`theta = (4.801, -4.589)`, monotone `0.156 -> 0.108`) converge identically across all 5 backends (`cpu`, `cuda`, `vulkan`, `wgpu`, Chrome `webgpu`), with probe parity `1.86e-8` (CUDA), `7.23e-7` (Vulkan/wgpu), and `4.40e-5` (WebGPU). Note that on a row-normalized connectome `G` and `eta` trade off linearly along a narrow critical ridge `eta + c G ~ const`, so points along that ridge share the `~0.11` finite-sample loss floor.
* Parity after the full 200 + 200 vsearch iterations (float32 summation order differs per backend): max parameter difference vs numpy `0.112` (CUDA) / `0.119` (Vulkan, wgpu), accuracy within 1.6 points. Short runs are tight: 4 Adam iterations browser WebGPU vs CPU differ by `2.38e-7` (loss) / `7.95e-4` (weights); tape autodiff vs finite differences, max relative error `1.69e-5`.
* Not benchmarked: HIP (no AMD hardware), Metal throughput (all Metal sweep, tape, and fit parity tests pass on `macos-15` CI / Apple M1), and a GPU implementation of the FC/FCD statistics.

### Lines of code (hand-written only; generated SPIR-V/MSL headers, JSON, notebooks and docs excluded)

Produced by [tools/loc_report.py](tools/loc_report.py) ([benchmarks/loc_report.json](benchmarks/loc_report.json)):

| Group | Lines |
|---|---:|
| **Shared runtime** | **5,135** (48.8%) |
| sweep core (planner/unpack, bindings, API, fit) | 2,204 |
| training core (op ABI, tape + autodiff, model, dispatch) | 778 |
| kernels written once and reused (WGSL sweep + training for 4 backends, CUDA/HIP sweep + training, loader glue) | 2,153 |
| **Per-backend runtime** | **5,382** (51.2%) |
| cpu (C++ sweep reference 279 + numpy tape interpreter) | 483 |
| browser WebGPU (pyjs + JS, async + sync worker bridge) | 1,214 |
| native wgpu | 655 |
| Vulkan (incl. 486 lines inline Vulkan ABI) | 1,549 |
| Metal | 613 |
| CUDA | 474 |
| HIP | 394 |
| **Shared tests** (host, all-backend parity, tape autodiff, tape cross-backend, fit/gradient tests) | 782 |
| **Harnesses/benchmarks** (Colab, browser) | 723 |

Per-backend test code is ~0: backend-specific behaviour is covered by the parametrised parity tests. Adding the training workload grew the shared part
by ~2.9k lines (775 core + 1.4k kernels + wiring) and each backend runner by roughly 80-110 lines (lazy second kernel set + raw output path).

---

## Local Build & Testing

### Host Native Wheel (Linux / macOS Metal / Windows)

Zero Vulkan/CUDA/Metal SDK headers are required to build — everything compiles with standard C++17 (`+ Obj-C++` Metal framework on macOS):

```bash
python3 -m venv .venv
.venv/bin/pip install numpy pytest nanobind scikit-build-core
# Optional native WGSL runner:
.venv/bin/pip install "wgpu>=0.19"
.venv/bin/pip install --no-build-isolation --no-deps -e .

.venv/bin/python -c "import gpulite, pprint; pprint.pprint(gpulite.available_devices())"
.venv/bin/pytest -v tests/test_host_cpp.py tests/test_all_backends.py
```

On **macOS (Apple Silicon / Intel)**: build locally with the snippet above (or download the `wheels-macos-15` artifact from `.github/workflows/wheels.yml` via `gh run download`) and run `pytest -v tests/test_all_backends.py` to exercise both `cpu` and hardware `metal` (`sweep_metal`) parity.

### Regenerating AOT Shaders (`gpulite_vk_spv.hpp` / `gpulite_metal_msl.hpp`)

Precompiled SPIR-V 1.1 and MSL 2.3 headers are checked into `src/`. Regenerate them only if modifying `gpulite/shaders/*.wgsl` (`naga` + `spirv-val` + `gpulite-naga-msl`):

```bash
python3 tools/compile_shaders.py
```

### Emscripten WASM Package + JupyterLite Site

Requires `micromamba` environment from [build-environment.yml](build-environment.yml) (`jupyterlite-core`, `jupyterlite-xeus`, `rattler-build`, `pyyaml`):

```bash
python3 build_lite.py --force
python3 -m http.server -d _output 8000
```
