# `gpulite` — WebGPU vs. WASM-SIMD128 Parameter Sweeps in JupyterLite

Minimal proof-of-concept porting [The Virtual Brain (TVB)](https://github.com/the-virtual-brain/tvb-root) fused **Montbrio–Pazó–Roxin (MPR) + 2-step Heun + delayed CSR connectivity + `TemporalAverage` monitor + online 4th-order Pébay moments (`mean`, `std`, `skewness`, `kurtosis`)** from native Vulkan (`tvb-root` PR #828) into a static JupyterLite site (`xeus-python`), comparing:

1. **WASM CPU (`-O3 -msimd128 -ffp-contract=off`)** compiled via Emscripten 4.0.9 + nanobind inside `xeus-python`
2. **Browser WebGPU** orchestrated via `pyjs` + 6 WGSL compute shaders (`f32` MPR Heun2 + Dekker–Knuth `ds64` accumulation & moments)

**Live JupyterLite Notebook (GitHub Pages):**
`https://maedoc.github.io/gpulite/lab/index.html?path=mpr_cpu_vs_webgpu.ipynb`

> Open in a WebGPU-enabled browser (Chrome / Edge / Chromium with Vulkan/Metal/D3D12) and run all cells (`Run -> Run All Cells`). On browsers without WebGPU, `await gpulite.sweep(spec, device="auto")` automatically falls back to `wasm32-simd128` CPU.

---

## Architecture

Instead of compiling Dawn/WebGPU C++ calls through `-sJSPI` or `-sASYNCIFY` (unavailable in stock `xeus-python` `emscripten-forge-4x`), async WebGPU orchestration lives in a small Python/JS layer underneath the user API, while the Emscripten WASM `SIDE_MODULE` (`_gpulite_cpp`) stays synchronous and zero-overhead:

```text
User Notebook (xeus-python top-level await)
  await gpulite.sweep(spec, device="auto")
       │
       ├──▶ gpulite._gpulite_cpp (C++17 nanobind WASM SIDE_MODULE, -msimd128)
       │      ├─ run_cpu_sweep()       ──▶ 8-lane WASM SIMD128 CPU reference
       │      ├─ prepare_gpu_sweep()   ──▶ Arena layout, CSR/state packing, 512-step chunk tapes
       │      └─ unpack_gpu_sweep()    ──▶ IEEE-754 binary64 moments + f32 traces + flags
       │
       └──▶ gpulite.webgpu_runner (pyjs zero-copy TypedArray view=True <-> WebGPU JS singleton)
              ├─ navigator.gpu.requestAdapter / requestDevice
              ├─ Static, Sim, MonFeat, Out, Flags (atomic<u32>), DirectoryUBO, Dynamic PC UBO
              └─ 6 WGSL compute pipelines:
                   0_ring_init -> 1_proj_csr_2step -> 2_mpr_heun_fused
                   -> 3_mon_window_avg -> 4_feat_online_update -> 5_feat_online_finalize
```

The bundled 76-region TVB default connectome ([gpulite/data/connectivity_76.npz](gpulite/data/connectivity_76.npz)) has `1,494` off-diagonal CSR edges (`idelays` in `[33, 923]` steps at `dt = 0.05 ms`, `speed = 3.0 mm/ms`, giving ring capacity `H_cap = 1024`).

---

## Colab Tesla T4 Benchmarks (Hardware WebGPU in Headless Chrome)

Measured end-to-end inside JupyterLite (`xeus-python` `wasm32-simd128`) running in headless Chrome (`--enable-unsafe-webgpu`, NVIDIA Turing Tesla T4 via Dawn/Vulkan) — raw JSON in [benchmarks/colab_t4_results.json](benchmarks/colab_t4_results.json) — alongside native C++/Vulkan 1.1 baselines from `the-virtual-brain/tvb-root` PR #828 on the same Colab Tesla T4 GPU tier (`4,000` steps, `dt = 0.05 ms`, `period = 0.5 ms`):

### 1. Correctness Parity (WebGPU vs. WASM SIMD128 CPU)

| Benchmark | Config | Trace `max abs diff` (`rel`) | Feature `mean` | `std` | `skewness` | `kurtosis` | Non-finite |
|---|---|---:|---:|---:|---:|---:|---:|
| **Deterministic Trace Sweep** | `B=64`, `2000` steps, `(64, 200, 2, 76)` | `3.123e-05` (`1.415e-05`) | `2.24e-07` | `9.99e-07` | `7.01e-05` | `2.77e-04` | `0` |
| **Stochastic `MPR-StochFeat`** | `B=512`, `4000` steps, Philox seed `19`, `nsig=(0.01, 0.02)`, WGSL `ds64` | — | `1.09e-06` | `2.62e-06` | `2.96e-05` | `1.66e-04` | `0` |

### 2. Browser WebGPU vs. WASM CPU vs. Native Vulkan 1.1 (`B = 512`, `4,000` steps)

| Workload | WASM SIMD128 CPU (1 vCPU) | Native C++ OpenMP (`tvb-root` PR #828, 2 vCPU) | Native Vulkan 1.1 `ds64` (`tvb-root` PR #828) | **Browser WebGPU `ds64` (`gpulite`)** | Speedup vs. WASM CPU |
|---|---:|---:|---:|---:|---:|
| **`MPR-Raw`** (det, no monitor) | `3.072 s` (`666.6 k iter/s`) | `4.300 s` (`476.3 k iter/s`) | `0.175 s` (`11.68 M iter/s`) | **`0.173 s` (`11.84 M iter/s`)** | **`17.8x`** |
| **`MPR-StochFeat`** (`nsig`, `ds64` 4 moments) | `16.822 s` (`121.7 k iter/s`) | `13.510 s` (`151.6 k iter/s`) | `0.324 s` (`6.32 M iter/s`) | **`0.210 s` (`9.76 M iter/s`)** | **`80.2x`** |

> `MPR-StochFeat` in `gpulite` exceeds the earlier native Vulkan `ds64` baseline because `gpulite`'s planner + `2_mpr_heun_fused.wgsl` + `3_mon_window_avg.wgsl` perform a **2-sample fused `MonWindowAvg`** update whenever `accum_cnt + 2 <= istep`, halving monitor pass dispatches and `win_acc` `ds64` read-modify-writes.

### 3. Batch Scaling on Colab Tesla T4 (`4,000` steps, 76 regions)

| Workload | `B = 16` | `B = 64` | `B = 256` | `B = 512` | `B = 1024` | `B = 2048` |
|---|---:|---:|---:|---:|---:|---:|
| **`MPR-Raw` (WebGPU)** | `0.87 M/s` (`1.1x`) | `3.01 M/s` (`3.6x`) | `8.50 M/s` (`9.8x`) | `11.84 M/s` (`17.8x`) | `16.44 M/s` | **`20.03 M/s`** |
| **`MPR-StochFeat` (WebGPU)** | `0.55 M/s` (`5.4x`) | `1.92 M/s` (`12.8x`) | `5.94 M/s` (`47.3x`) | `9.76 M/s` (`80.2x`) | `11.98 M/s` | **`13.99 M/s`** |

---

## Key WebGPU / WGSL Lessons Learned

1. **No WGSL push constants** -> Replaced SPIR-V push constants with `@group(0) @binding(6)` 256-byte aligned dynamic-offset uniform buffer slots (`size: 64` in the bind group entry).
2. **No mixed atomic & non-atomic storage accesses** -> WGSL forbids `atomic<u32>` inside an untyped `array<u32>` buffer; split per-row `had_nonfinite` bits into dedicated `@binding(4) flags_words: array<atomic<u32>>`.
3. **No `umulExtended`, `isnan`, or `isinf` in core WGSL** -> Implemented 16-bit split `umul_extended_u32` (for bit-exact Philox4x32-10) and `bitcast<u32>` IEEE-754 finite/NaN/Inf predicates.
4. **Tint compile-time constant NaN rejection & `ds64` FMA contraction guard** -> Dawn/Tint evaluates `bitcast<f32>(0x7FC00000u)` as a compile-time invalid NaN error and lacks GLSL's `NoContraction` qualifier on Dekker–Knuth error-free sums/products. Anchoring both with a runtime-zero UBO word (`ubo.misc.w = 0u`) passes WGSL validation and preserves full `ds64` precision across 4th-order cumulants (`max kurtosis diff = 1.66e-04`).
5. **1-D `pyjs` buffer views & JupyterLite packaging** -> `pyjs.buffer_to_js_typed_array(..., view=True)` must receive 1-D arrays (`.reshape(-1)`), `xpython.js` / `pyjs_runtime_browser.js` require `RTLD_GLOBAL` (`return"global"`), `rattler-build` `cross-python` fails if `--output-dir` contains `@`, and clean `_output/` rebuilds must clear `.jupyterlite.doit.db*` so `jupyter-lite.json` patches re-apply.

---

## Local Build & Verification

### Host C++17 Extension & Unit Tests

```bash
python3 -m venv .venv
.venv/bin/pip install --no-build-isolation -e . pytest
.venv/bin/pytest -v tests/test_host_cpp.py
```

### Emscripten WASM Package + JupyterLite Site

Requires `micromamba` environment from [build-environment.yml](build-environment.yml) (`jupyterlite-core`, `jupyterlite-xeus`, `rattler-build`, `pyyaml`):

```bash
python3 build_lite.py --force
# Outputs static JupyterLite site into _output/
python3 -m http.server -d _output 8000
```
