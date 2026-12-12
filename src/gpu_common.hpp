#pragma once
// Shared native GPU device metadata, timings, and batched execution helper.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "mpr_sweep.hpp"

namespace gpulite {

struct GpuDeviceInfo {
  std::string backend;  // "vulkan", "metal", "cuda", "hip"
  int index = 0;
  std::string id;
  std::string name;
  bool is_hardware_gpu = false;
  bool supports_fp64 = false;
  uint64_t device_local_bytes = 0u;
  uint64_t max_storage_binding_bytes = 0u;
  uint64_t max_buffer_bytes = 0u;
  uint32_t max_wg_x = 65535u;
};

struct GpuTimings {
  double init_compile_s = 0.0;
  double prepare_s = 0.0;
  double gpu_exec_map_s = 0.0;
  double unpack_s = 0.0;
  uint32_t gpu_batch_size = 0u;
  std::string device_name;
};

inline MprSweepInputs slice_mpr_inputs(const MprSweepInputs &in,
                                       uint32_t start_row, uint32_t count) {
  MprSweepInputs sub;
  sub.n_sweep = count;
  sub.n_steps = in.n_steps;
  sub.n_nodes = in.n_nodes;
  sub.dt = in.dt;
  sub.istep = in.istep;
  sub.retain_traces = in.retain_traces;
  sub.compute_features = in.compute_features;
  sub.indptr = in.indptr;
  sub.indices = in.indices;
  sub.weights = in.weights;
  sub.idelays = in.idelays;
  sub.cfun_a = in.cfun_a;
  sub.cfun_b = in.cfun_b;
  sub.noise_active = in.noise_active;
  sub.noise_seed = in.noise_seed;
  sub.nsig = in.nsig;
  sub.row_seed_offset = in.row_seed_offset + start_row;

  sub.coupling_scale.assign(
      in.coupling_scale.begin() + start_row,
      in.coupling_scale.begin() + start_row + count);

  const size_t p_row = static_cast<size_t>(in.n_nodes) * 7u;
  sub.params.assign(
      in.params.begin() + static_cast<size_t>(start_row) * p_row,
      in.params.begin() + static_cast<size_t>(start_row + count) * p_row);

  const size_t x_row = static_cast<size_t>(in.n_nodes) * 2u;
  sub.x0.assign(
      in.x0.begin() + static_cast<size_t>(start_row) * x_row,
      in.x0.begin() + static_cast<size_t>(start_row + count) * x_row);
  return sub;
}

// Generic command tape (training ops, see gpulite/dl): reuses the 7-binding layout.
struct GpuTapeIn {
  std::vector<uint32_t> static_words, sim_init_words;
  std::vector<uint32_t> cmd_meta;  // n * 3: [pid, wg_x, ignored]
  std::vector<uint32_t> pc_words;  // n * 64
  uint32_t sim_total_words = 0u, mf_total_words = 0u, out_total_words = 0u;
};

struct GpuTapeOut {
  std::vector<uint32_t> out_words;
};

inline GpuPreparedPlan make_tape_plan(const GpuTapeIn &in, uint32_t max_wg_x) {
  constexpr uint32_t kChunk = 4096u;
  GpuPreparedPlan plan;
  plan.static_words = in.static_words;
  plan.sim_init_words = in.sim_init_words;
  plan.sim_total_words = in.sim_total_words;
  plan.mf_total_words = in.mf_total_words;
  plan.out_total_words = in.out_total_words;
  plan.flags_total_words = 0u;
  const size_t n = in.cmd_meta.size() / 3u;
  for (size_t s0 = 0; s0 < n; s0 += kChunk) {
    const size_t cnt = std::min<size_t>(kChunk, n - s0);
    GpuChunkTape ch;
    ch.n_cmds = static_cast<uint32_t>(cnt);
    ch.cmd_meta.resize(cnt * 3u);
    ch.pc_words.assign(in.pc_words.begin() + s0 * 64u, in.pc_words.begin() + (s0 + cnt) * 64u);
    for (size_t i = 0; i < cnt; ++i) {
      ch.cmd_meta[i * 3u + 0u] = in.cmd_meta[(s0 + i) * 3u + 0u];
      ch.cmd_meta[i * 3u + 1u] = std::min<uint32_t>(in.cmd_meta[(s0 + i) * 3u + 1u], max_wg_x);
      ch.cmd_meta[i * 3u + 2u] = static_cast<uint32_t>(i * 256u);
    }
    plan.chunks.push_back(std::move(ch));
  }
  return plan;
}

template <typename FnRunBatch>
inline MprSweepResult run_batched_gpu_sweep(
    const MprSweepInputs &in, uint64_t max_binding_bytes,
    uint64_t max_buffer_bytes, uint32_t max_wg_x, FnRunBatch &&run_batch,
    GpuTimings *timings_out = nullptr) {
  uint32_t max_d = 0u, min_d = 0u, h_cap = 4u;
  validate_inputs(in, max_d, min_d, h_cap);
  const uint32_t n_emit = (in.istep > 0u) ? (in.n_steps / in.istep) : 0u;
  const uint32_t b_cap = compute_max_batch_size(
      in.n_nodes, h_cap, n_emit, in.retain_traces, in.compute_features,
      max_binding_bytes, max_buffer_bytes, in.n_sweep);
  if (timings_out != nullptr) {
    timings_out->gpu_batch_size = b_cap;
  }

  auto prep_timed = [&](const MprSweepInputs &sub) -> GpuPreparedPlan {
    const auto t0 = std::chrono::steady_clock::now();
    GpuPreparedPlan plan = prepare_mpr_sweep_gpu(sub, max_wg_x);
    const auto t1 = std::chrono::steady_clock::now();
    if (timings_out != nullptr) {
      timings_out->prepare_s += std::chrono::duration<double>(t1 - t0).count();
    }
    return plan;
  };

  if (b_cap >= in.n_sweep) {
    GpuPreparedPlan plan = prep_timed(in);
    return run_batch(plan);
  }

  MprSweepResult merged;
  merged.n_sweep = in.n_sweep;
  merged.n_emit = n_emit;
  merged.n_nodes = in.n_nodes;
  merged.has_traces = (in.istep > 0u && n_emit > 0u) && in.retain_traces;
  merged.has_features = (in.istep > 0u && n_emit > 0u) && in.compute_features;
  merged.had_nonfinite.resize(in.n_sweep, 0u);
  const size_t n_elem = static_cast<size_t>(in.n_nodes) * 2u;
  if (merged.has_traces) {
    merged.traces.resize(static_cast<size_t>(in.n_sweep) * n_emit * n_elem);
  }
  if (merged.has_features) {
    const size_t fsz = static_cast<size_t>(in.n_sweep) * n_elem;
    merged.mean.resize(fsz);
    merged.std_dev.resize(fsz);
    merged.skewness.resize(fsz);
    merged.kurtosis.resize(fsz);
  }

  for (uint32_t start = 0u; start < in.n_sweep; start += b_cap) {
    const uint32_t count = std::min<uint32_t>(b_cap, in.n_sweep - start);
    MprSweepInputs sub = slice_mpr_inputs(in, start, count);
    GpuPreparedPlan plan = prep_timed(sub);
    MprSweepResult sr = run_batch(plan);
    std::copy(sr.had_nonfinite.begin(), sr.had_nonfinite.end(),
              merged.had_nonfinite.begin() + start);
    if (merged.has_traces) {
      const size_t row_floats = static_cast<size_t>(n_emit) * n_elem;
      std::copy(sr.traces.begin(), sr.traces.end(),
                merged.traces.begin() + static_cast<size_t>(start) * row_floats);
    }
    if (merged.has_features) {
      const size_t off = static_cast<size_t>(start) * n_elem;
      std::copy(sr.mean.begin(), sr.mean.end(), merged.mean.begin() + off);
      std::copy(sr.std_dev.begin(), sr.std_dev.end(), merged.std_dev.begin() + off);
      std::copy(sr.skewness.begin(), sr.skewness.end(), merged.skewness.begin() + off);
      std::copy(sr.kurtosis.begin(), sr.kurtosis.end(), merged.kurtosis.begin() + off);
    }
  }
  return merged;
}

}  // namespace gpulite
