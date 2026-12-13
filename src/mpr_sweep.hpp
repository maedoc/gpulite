#pragma once
// Self-contained C++17 Montbrio-Pazo-Roxin (MPR) parameter sweep engine:
//   - W=8 SIMD CPU executor (2-step CSR + fused Heun2 + Philox4x32-10 + TemporalAverage + Pebay moments)
//   - GPU arena + chunked command-tape planner & unpacker for WebGPU via pyjs
//
// Designed for bit-exact schedule and PRNG parity between WASM CPU (-msimd128)
// and browser WebGPU compute shaders.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpulite {

// ---------------------------------------------------------------------------
// Bit-exact Philox4x32-10 PRNG + SplitMix64 key schedule (matching tvb_rng.hpp)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
inline constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;
inline constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
inline constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;

inline std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr,
                                             std::array<uint32_t, 2> key) {
  for (int round = 0; round < 10; ++round) {
    const uint64_t p0 =
        static_cast<uint64_t>(kPhiloxM0) * static_cast<uint64_t>(ctr[0]);
    const uint64_t p1 =
        static_cast<uint64_t>(kPhiloxM1) * static_cast<uint64_t>(ctr[2]);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);

    ctr[0] = hi1 ^ ctr[1] ^ key[0];
    ctr[1] = lo1;
    ctr[2] = hi0 ^ ctr[3] ^ key[1];
    ctr[3] = lo0;

    if (round < 9) {
      key[0] += kPhiloxW0;
      key[1] += kPhiloxW1;
    }
  }
  return ctr;
}

inline float u32_to_uniform01_f32_full(uint32_t x) {
  const float xh = static_cast<float>(x >> 16);
  const float xl = static_cast<float>(x & 0xFFFFu) + 1.0f;
  return xh * (1.0f / 65536.0f) + xl * (1.0f / 4294967296.0f);
}

inline void box_muller_pair(uint32_t a, uint32_t b, float &z0, float &z1) {
  const float u1 = u32_to_uniform01_f32_full(a);
  const float u2 = u32_to_uniform01_f32_full(b);
  const float r = std::sqrt(-2.0f * std::log(u1));
  const float theta = 6.283185307179586476925286766559f * u2;
  z0 = r * std::cos(theta);
  z1 = r * std::sin(theta);
}

inline std::array<float, 4> philox4x32_normals(std::array<uint32_t, 4> ctr,
                                               std::array<uint32_t, 2> key) {
  const auto r = philox4x32_10(ctr, key);
  std::array<float, 4> z{};
  box_muller_pair(r[0], r[1], z[0], z[1]);
  box_muller_pair(r[2], r[3], z[2], z[3]);
  return z;
}

inline uint64_t splitmix64_mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

inline uint64_t philox4x32_sweep_key(uint64_t seed, uint64_t row) {
  if (row == 0u) return seed;
  return splitmix64_mix(seed ^ splitmix64_mix(row));
}

// ---------------------------------------------------------------------------
// Helpers & Input Contract
// ---------------------------------------------------------------------------

inline uint32_t f32_to_bits(float v) {
  uint32_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

inline uint32_t next_pow2_u32(uint32_t v) {
  uint32_t p = 1u;
  while (p < v) p <<= 1u;
  return p;
}

inline uint32_t align2(uint32_t w) { return (w + 1u) & ~1u; }

// Noise stream key for sweep row `row`. Bit 63 of noise_seed requests common random
// numbers (rows share noise streams, optionally K replicate streams in bits 56..62), which
// makes finite-difference gradients across candidate parameters well-posed.
inline constexpr uint64_t kSharedNoiseBit = 1ull << 63;

struct MprSweepInputs {
  uint32_t n_sweep = 0u;
  uint32_t n_steps = 0u;
  uint32_t n_nodes = 0u;
  float dt = 0.05f;
  uint32_t istep = 0u;  // 0 = no monitor
  bool retain_traces = false;
  bool compute_features = false;

  // CSR connectivity
  std::vector<int32_t> indptr;    // [n_nodes + 1]
  std::vector<int32_t> indices;   // [nnz]
  std::vector<float> weights;     // [nnz]
  std::vector<uint32_t> idelays;  // [nnz]

  // Linear post-coupling c = coupling_scale[row] * (cfun_a * sum + cfun_b)
  float cfun_a = 1.0f;
  float cfun_b = 0.0f;
  std::vector<float> coupling_scale;  // [n_sweep]

  // Per-row, per-node parameters flattened [n_sweep * n_nodes * 7]:
  // order per (row, node): (tau, I, Delta, J, eta, cr, cv)
  std::vector<float> params;

  // Initial states flattened [n_sweep * 2 * n_nodes]: (row, sv, node)
  std::vector<float> x0;

  // Noise
  bool noise_active = false;
  uint64_t noise_seed = 0u;
  std::array<float, 2> nsig{0.0f, 0.0f};
  uint64_t row_seed_offset = 0u;  // enables identical PRNG keys across split GPU sub-batches
};

inline auto sweep_row_key(const MprSweepInputs &in, uint32_t row) {
  // bit 63: shared noise; bits 56..62: number of noise replicates K (0 or 1 = one shared stream).
  // Shared mode maps global row g = row_seed_offset + row to replicate g % K, so candidates can
  // be laid out as (candidate, replicate) pairs and every candidate sees the same K noise streams,
  // independent of how the batch is split into sub-batches.
  const bool shared = (in.noise_seed & kSharedNoiseBit) != 0u;
  const uint64_t k = (in.noise_seed >> 56) & 0x7Fu;
  const uint64_t seed = in.noise_seed & 0x00FFFFFFFFFFFFFFull;
  const uint64_t g = in.row_seed_offset + row;
  const uint64_t r = shared ? (g % (k == 0u ? 1u : k)) : g;
  return philox4x32_sweep_key(seed, r);
}

inline void validate_inputs(const MprSweepInputs &in, uint32_t &max_idelay_out,
                            uint32_t &min_idelay_out, uint32_t &H_cap_out) {
  if (in.n_sweep == 0u || in.n_nodes == 0u) {
    throw std::invalid_argument("n_sweep and n_nodes must be positive");
  }
  if (!(in.dt > 0.0f) || !std::isfinite(in.dt)) {
    throw std::invalid_argument("dt must be positive finite");
  }
  if (in.indptr.size() != static_cast<size_t>(in.n_nodes) + 1u) {
    throw std::invalid_argument("indptr length must equal n_nodes + 1");
  }
  const size_t nnz = in.indices.size();
  if (in.weights.size() != nnz || in.idelays.size() != nnz) {
    throw std::invalid_argument("indices, weights, idelays must share length");
  }
  if (in.indptr[0] != 0 ||
      static_cast<size_t>(in.indptr[in.n_nodes]) != nnz) {
    throw std::invalid_argument("invalid CSR indptr bounds");
  }
  for (uint32_t j = 0u; j < in.n_nodes; ++j) {
    if (in.indptr[j] > in.indptr[j + 1u]) {
      throw std::invalid_argument("CSR indptr must be non-decreasing");
    }
  }
  uint32_t max_d = 0u;
  uint32_t min_d = std::numeric_limits<uint32_t>::max();
  for (size_t nz = 0u; nz < nnz; ++nz) {
    if (in.indices[nz] < 0 ||
        static_cast<uint32_t>(in.indices[nz]) >= in.n_nodes) {
      throw std::invalid_argument("CSR column index out of range");
    }
    max_d = std::max(max_d, in.idelays[nz]);
    if (in.weights[nz] != 0.0f) {
      min_d = std::min(min_d, in.idelays[nz]);
    }
  }
  if (min_d == std::numeric_limits<uint32_t>::max()) {
    min_d = 2u;
  }
  if (in.coupling_scale.size() != in.n_sweep) {
    throw std::invalid_argument("coupling_scale must have length n_sweep");
  }
  if (in.params.size() !=
      static_cast<size_t>(in.n_sweep) * static_cast<size_t>(in.n_nodes) * 7u) {
    throw std::invalid_argument("params must have shape (n_sweep, n_nodes, 7)");
  }
  if (in.x0.size() !=
      static_cast<size_t>(in.n_sweep) * 2u * static_cast<size_t>(in.n_nodes)) {
    throw std::invalid_argument("x0 must have shape (n_sweep, 2, n_nodes)");
  }
  max_idelay_out = max_d;
  min_idelay_out = min_d;
  H_cap_out = std::max<uint32_t>(4u, next_pow2_u32(max_d + 4u));
}

// ---------------------------------------------------------------------------
// CPU SIMD (W = 8) Executor
// ---------------------------------------------------------------------------

struct MprSweepResult {
  uint32_t n_sweep = 0u;
  uint32_t n_emit = 0u;
  uint32_t n_nodes = 0u;
  bool has_traces = false;
  bool has_features = false;
  std::vector<float> traces;     // [n_sweep, n_emit, 2, n_nodes]
  std::vector<double> mean;      // [n_sweep, 2, n_nodes]
  std::vector<double> std_dev;   // [n_sweep, 2, n_nodes]
  std::vector<double> skewness;  // [n_sweep, 2, n_nodes]
  std::vector<double> kurtosis;  // [n_sweep, 2, n_nodes]
  std::vector<uint8_t> had_nonfinite;  // [n_sweep]
};

template <int W>
inline void eval_mpr_vec(const float *p_node, float r[W], float V[W],
                         const float c0[W], float dr[W], float dV[W]) {
  constexpr float kPi = 3.14159265358979323846f;
  const float *tau_p = p_node + 0 * W;
  const float *I_p = p_node + 1 * W;
  const float *Delta_p = p_node + 2 * W;
  const float *J_p = p_node + 3 * W;
  const float *eta_p = p_node + 4 * W;
  const float *cr_p = p_node + 5 * W;
#pragma omp simd
  for (int l = 0; l < W; ++l) {
    const float tau = tau_p[l];
    const float inv_tau = 1.0f / tau;
    const float rl = r[l];
    const float Vl = V[l];
    const float pi_tau_r = kPi * tau * rl;
    dr[l] = inv_tau * (Delta_p[l] / (tau * kPi) + 2.0f * rl * Vl);
    dV[l] = inv_tau * (Vl * Vl - pi_tau_r * pi_tau_r + eta_p[l] +
                       J_p[l] * tau * rl + I_p[l] + cr_p[l] * c0[l]);
  }
}

template <int W>
inline void cpu_apply_csr_2step(
    uint32_t n_nodes, uint32_t H_cap, uint64_t t_abs_cur, bool two_step,
    const int32_t *indptr, const int32_t *indices, const float *weights,
    const uint32_t *idelays, float cfun_a, float cfun_b,
    const float *c_scale, const float *ring, float *c0_out, float *c1_out) {
  const uint64_t Hm1 = static_cast<uint64_t>(H_cap - 1u);
  const uint32_t Hm1_u32 = H_cap - 1u;
  const uint64_t t0_base = t_abs_cur - 1u;

  for (uint32_t j = 0u; j < n_nodes; ++j) {
    float cx0[W]{};
    float cx1[W]{};
    const int32_t i0 = indptr[j];
    const int32_t i1 = indptr[j + 1u];
    for (int32_t nz = i0; nz < i1; ++nz) {
      const uint64_t d = static_cast<uint64_t>(idelays[nz]);
      const uint32_t slot0 = static_cast<uint32_t>((t0_base - d) & Hm1);
      const uint32_t slot1 = (slot0 + 1u) & Hm1_u32;
      const uint32_t src_node = static_cast<uint32_t>(indices[nz]);
      const float wgt = weights[nz];
      const float *src_base =
          ring + static_cast<size_t>(src_node) * static_cast<size_t>(H_cap) * W;
      const float *b0 = src_base + static_cast<size_t>(slot0) * W;
      if (two_step) {
        const float *b1 = src_base + static_cast<size_t>(slot1) * W;
#pragma omp simd
        for (int l = 0; l < W; ++l) {
          cx0[l] += wgt * b0[l];
          cx1[l] += wgt * b1[l];
        }
      } else {
#pragma omp simd
        for (int l = 0; l < W; ++l) {
          cx0[l] += wgt * b0[l];
        }
      }
    }
    float *d0 = c0_out + static_cast<size_t>(j) * W;
    if (two_step) {
      float *d1 = c1_out + static_cast<size_t>(j) * W;
#pragma omp simd
      for (int l = 0; l < W; ++l) {
        d0[l] = c_scale[l] * (cfun_a * cx0[l] + cfun_b);
        d1[l] = c_scale[l] * (cfun_a * cx1[l] + cfun_b);
      }
    } else {
#pragma omp simd
      for (int l = 0; l < W; ++l) {
        d0[l] = c_scale[l] * (cfun_a * cx0[l] + cfun_b);
      }
    }
  }
}

template <int W>
inline void cpu_fill_mpr_noise(uint32_t n_nodes, uint64_t step_1based,
                               const std::array<uint64_t, W> &keys,
                               float g0, float g1, float *out_nz) {
  const uint32_t c0 = static_cast<uint32_t>(step_1based & 0xFFFFFFFFull);
  const uint32_t c1 = static_cast<uint32_t>(step_1based >> 32);
  const size_t n_elem = static_cast<size_t>(n_nodes) * 2u;
  const size_t full_blocks = n_elem / 4u;
  const size_t tail = n_elem % 4u;

  std::array<uint32_t, W> k0{}, k1{};
  for (int l = 0; l < W; ++l) {
    k0[l] = static_cast<uint32_t>(keys[l] & 0xFFFFFFFFull);
    k1[l] = static_cast<uint32_t>(keys[l] >> 32);
  }
  for (size_t blk = 0u; blk < full_blocks; ++blk) {
    const uint32_t c2 = static_cast<uint32_t>(blk);
    const size_t base = blk * 4u;
    float *p0 = out_nz + (base + 0u) * W;
    float *p1 = out_nz + (base + 1u) * W;
    float *p2 = out_nz + (base + 2u) * W;
    float *p3 = out_nz + (base + 3u) * W;
    for (int l = 0; l < W; ++l) {
      const auto z = philox4x32_normals({c0, c1, c2, 0u}, {k0[l], k1[l]});
      p0[l] = z[0];
      p1[l] = z[1];
      p2[l] = z[2];
      p3[l] = z[3];
    }
  }
  if (tail > 0u) {
    const uint32_t c2 = static_cast<uint32_t>(full_blocks);
    const size_t base = full_blocks * 4u;
    for (int l = 0; l < W; ++l) {
      const auto z = philox4x32_normals({c0, c1, c2, 0u}, {k0[l], k1[l]});
      for (size_t q = 0u; q < tail; ++q) {
        out_nz[(base + q) * W + l] = z[q];
      }
    }
  }
  const size_t n_half = static_cast<size_t>(n_nodes) * W;
#pragma omp simd
  for (size_t idx = 0u; idx < n_half; ++idx) {
    out_nz[idx] *= g0;
    out_nz[n_half + idx] *= g1;
  }
}

template <int W>
inline void cpu_fused_heun_mpr(
    uint32_t n_nodes, float dt, int n_sub, uint32_t H_cap,
    uint32_t ring_slot0, bool store_mid_xi, float *__restrict x,
    float *__restrict xi_mid, const float *__restrict c0,
    const float *__restrict c1, const float *__restrict p,
    const float *__restrict nz0, const float *__restrict nz1,
    float *__restrict ring, uint8_t *__restrict lane_nonfinite) {
  const float dt_half = 0.5f * dt;
  const uint32_t Hm1 = H_cap - 1u;
  const size_t sv_stride = static_cast<size_t>(n_nodes) * W;

  for (uint32_t j = 0u; j < n_nodes; ++j) {
    const size_t jw = static_cast<size_t>(j) * W;
    const float *p_node = p + static_cast<size_t>(j) * 7u * W;
    float xr[W], xV[W];
    float *xr_ptr = x + jw;
    float *xV_ptr = x + sv_stride + jw;
#pragma omp simd
    for (int l = 0; l < W; ++l) {
      xr[l] = xr_ptr[l];
      xV[l] = xV_ptr[l];
    }

    for (int sub = 0; sub < n_sub; ++sub) {
      const float *c_cur = ((sub == 0) ? c0 : c1) + jw;
      const float *nz_cur = (sub == 0) ? nz0 : nz1;

      float dr1[W], dV1[W];
      eval_mpr_vec<W>(p_node, xr, xV, c_cur, dr1, dV1);

      float er[W], eV[W];
      if (nz_cur != nullptr) {
        const float *nzr = nz_cur + jw;
        const float *nzV = nz_cur + sv_stride + jw;
#pragma omp simd
        for (int l = 0; l < W; ++l) {
          float r_pred = xr[l] + dt * dr1[l] + nzr[l];
          if (r_pred < 0.0f) r_pred = 0.0f;
          er[l] = r_pred;
          eV[l] = xV[l] + dt * dV1[l] + nzV[l];
        }
      } else {
#pragma omp simd
        for (int l = 0; l < W; ++l) {
          float r_pred = xr[l] + dt * dr1[l];
          if (r_pred < 0.0f) r_pred = 0.0f;
          er[l] = r_pred;
          eV[l] = xV[l] + dt * dV1[l];
        }
      }

      float dr2[W], dV2[W];
      eval_mpr_vec<W>(p_node, er, eV, c_cur, dr2, dV2);

      if (nz_cur != nullptr) {
        const float *nzr = nz_cur + jw;
        const float *nzV = nz_cur + sv_stride + jw;
#pragma omp simd
        for (int l = 0; l < W; ++l) {
          float r_nxt = xr[l] + dt_half * (dr1[l] + dr2[l]) + nzr[l];
          if (r_nxt < 0.0f) r_nxt = 0.0f;
          xr[l] = r_nxt;
          xV[l] += dt_half * (dV1[l] + dV2[l]) + nzV[l];
        }
      } else {
#pragma omp simd
        for (int l = 0; l < W; ++l) {
          float r_nxt = xr[l] + dt_half * (dr1[l] + dr2[l]);
          if (r_nxt < 0.0f) r_nxt = 0.0f;
          xr[l] = r_nxt;
          xV[l] += dt_half * (dV1[l] + dV2[l]);
        }
      }

      for (int l = 0; l < W; ++l) {
        if (!std::isfinite(xr[l]) || !std::isfinite(xV[l])) {
          lane_nonfinite[l] = 1u;
        }
      }

      const uint32_t slot = (ring_slot0 + static_cast<uint32_t>(sub)) & Hm1;
      float *dst_r =
          ring + (static_cast<size_t>(j) * H_cap + slot) * static_cast<size_t>(W);
#pragma omp simd
      for (int l = 0; l < W; ++l) {
        dst_r[l] = xr[l];
      }

      if (n_sub == 2 && sub == 0 && store_mid_xi && xi_mid != nullptr) {
        float *mr = xi_mid + jw;
        float *mV = xi_mid + sv_stride + jw;
#pragma omp simd
        for (int l = 0; l < W; ++l) {
          mr[l] = xr[l];
          mV[l] = xV[l];
        }
      }
    }

#pragma omp simd
    for (int l = 0; l < W; ++l) {
      xr_ptr[l] = xr[l];
      xV_ptr[l] = xV[l];
    }
  }
}

inline MprSweepResult run_mpr_sweep_cpu(const MprSweepInputs &in) {
  constexpr int W = 8;
  uint32_t max_d = 0u, min_d = 0u, H_cap = 4u;
  validate_inputs(in, max_d, min_d, H_cap);

  const uint32_t n_sweep = in.n_sweep;
  const uint32_t n_steps = in.n_steps;
  const uint32_t n_nodes = in.n_nodes;
  const uint32_t istep = in.istep;
  const uint32_t n_emit = (istep > 0u) ? (n_steps / istep) : 0u;
  const size_t n_elem = static_cast<size_t>(n_nodes) * 2u;
  const bool can_2step = (min_d >= 2u);
  const bool has_mon = (istep > 0u && n_emit > 0u);
  const bool need_traces = has_mon && in.retain_traces;
  const bool need_feats = has_mon && in.compute_features;

  MprSweepResult res;
  res.n_sweep = n_sweep;
  res.n_emit = n_emit;
  res.n_nodes = n_nodes;
  res.has_traces = need_traces;
  res.has_features = need_feats;
  res.had_nonfinite.assign(n_sweep, 0u);
  if (need_traces) {
    res.traces.assign(static_cast<size_t>(n_sweep) * n_emit * n_elem, 0.0f);
  }
  if (need_feats) {
    const size_t fsz = static_cast<size_t>(n_sweep) * n_elem;
    res.mean.assign(fsz, std::numeric_limits<double>::quiet_NaN());
    res.std_dev.assign(fsz, std::numeric_limits<double>::quiet_NaN());
    res.skewness.assign(fsz, std::numeric_limits<double>::quiet_NaN());
    res.kurtosis.assign(fsz, std::numeric_limits<double>::quiet_NaN());
  }

  const float sqrt_dt = std::sqrt(in.dt);
  const float g0 = std::sqrt(2.0f * std::max(0.0f, in.nsig[0])) * sqrt_dt;
  const float g1 = std::sqrt(2.0f * std::max(0.0f, in.nsig[1])) * sqrt_dt;

  // Group work buffers (reused across groups)
  std::vector<float> x(n_elem * W, 0.0f);
  std::vector<float> xi_mid(n_elem * W, 0.0f);
  std::vector<float> c0(static_cast<size_t>(n_nodes) * W, 0.0f);
  std::vector<float> c1(static_cast<size_t>(n_nodes) * W, 0.0f);
  std::vector<float> p_grp(static_cast<size_t>(n_nodes) * 7u * W, 0.0f);
  std::vector<float> ring(static_cast<size_t>(n_nodes) * H_cap * W, 0.0f);
  std::vector<float> nz0(n_elem * W, 0.0f);
  std::vector<float> nz1(n_elem * W, 0.0f);
  std::vector<double> win_acc(n_elem * W, 0.0);
  std::vector<float> stag(n_elem * W, 0.0f);
  std::vector<double> o_mu(n_elem * W, 0.0);
  std::vector<double> o_m2(n_elem * W, 0.0);
  std::vector<double> o_m3(n_elem * W, 0.0);
  std::vector<double> o_m4(n_elem * W, 0.0);
  std::vector<uint8_t> o_bad(n_elem * W, 0u);

  for (uint32_t base_row = 0u; base_row < n_sweep; base_row += W) {
    const int active = static_cast<int>(
        std::min<uint32_t>(W, n_sweep - base_row));

    std::array<uint64_t, W> lane_keys{};
    std::array<float, W> lane_cscale{};
    std::array<uint8_t, W> lane_nonfinite{};
    for (int l = 0; l < W; ++l) {
      const uint32_t row = base_row + static_cast<uint32_t>(std::min(l, active - 1));
      lane_keys[l] =
          sweep_row_key(in, row);
      lane_cscale[l] = in.coupling_scale[row];
    }

    // Pack parameters and initial state into [..., W]
    for (uint32_t j = 0u; j < n_nodes; ++j) {
      for (int k = 0; k < 7; ++k) {
        float *dst = p_grp.data() + (static_cast<size_t>(j) * 7u + k) * W;
        for (int l = 0; l < W; ++l) {
          const uint32_t row =
              base_row + static_cast<uint32_t>(std::min(l, active - 1));
          dst[l] = in.params[(static_cast<size_t>(row) * n_nodes + j) * 7u + k];
        }
      }
      for (uint32_t sv = 0u; sv < 2u; ++sv) {
        float *dst = x.data() + (sv * n_nodes + j) * static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) {
          const uint32_t row =
              base_row + static_cast<uint32_t>(std::min(l, active - 1));
          dst[l] = in.x0[(static_cast<size_t>(row) * 2u + sv) * n_nodes + j];
        }
      }
      // Broadcast x(r) across all H_cap ring slots
      const float *xr0 = x.data() + static_cast<size_t>(j) * W;
      for (uint32_t sl = 0u; sl < H_cap; ++sl) {
        float *dst =
            ring.data() + (static_cast<size_t>(j) * H_cap + sl) * W;
        for (int l = 0; l < W; ++l) dst[l] = xr0[l];
      }
    }

    std::fill(win_acc.begin(), win_acc.end(), 0.0);
    std::fill(o_mu.begin(), o_mu.end(), 0.0);
    std::fill(o_m2.begin(), o_m2.end(), 0.0);
    std::fill(o_m3.begin(), o_m3.end(), 0.0);
    std::fill(o_m4.begin(), o_m4.end(), 0.0);
    std::fill(o_bad.begin(), o_bad.end(), 0u);

    uint64_t subnet_step = 0u;
    uint32_t accum_cnt = 0u;
    uint32_t emit_cursor = 0u;
    uint64_t feat_n = 0u;

    auto on_sample = [&](const float *src_state) {
      if (!has_mon) return;
      for (size_t e = 0u; e < n_elem; ++e) {
        const float *sp = src_state + e * W;
        double *ap = win_acc.data() + e * W;
        for (int l = 0; l < W; ++l) {
          ap[l] += static_cast<double>(sp[l]);
        }
      }
      ++accum_cnt;
      if (accum_cnt < istep) return;

      const double inv_i = 1.0 / static_cast<double>(istep);
      for (size_t e = 0u; e < n_elem; ++e) {
        double *ap = win_acc.data() + e * W;
        float *stp = stag.data() + e * W;
        for (int l = 0; l < W; ++l) {
          stp[l] = static_cast<float>(ap[l] * inv_i);
          ap[l] = 0.0;
        }
      }
      if (need_traces && emit_cursor < n_emit) {
        for (int l = 0; l < active; ++l) {
          const uint32_t row = base_row + static_cast<uint32_t>(l);
          float *dst = res.traces.data() +
                       (static_cast<size_t>(row) * n_emit + emit_cursor) *
                           n_elem;
          for (size_t e = 0u; e < n_elem; ++e) {
            dst[e] = stag[e * W + l];
          }
        }
      }
      if (need_feats && emit_cursor < n_emit) {
        if (feat_n == 0u) {
          for (size_t idx = 0u; idx < n_elem * W; ++idx) {
            const double xv = static_cast<double>(stag[idx]);
            o_bad[idx] = static_cast<uint8_t>(!std::isfinite(xv));
            o_mu[idx] = xv;
          }
        } else {
          const double n0 = static_cast<double>(feat_n);
          const double n1 = static_cast<double>(feat_n + 1u);
          const double inv_n1 = 1.0 / n1;
          const double c4 = n1 * n1 - 3.0 * n1 + 3.0;
          const double c3 = n1 - 2.0;
#pragma omp simd
          for (size_t idx = 0u; idx < n_elem * W; ++idx) {
            const double xv = static_cast<double>(stag[idx]);
            if (!std::isfinite(xv)) o_bad[idx] = 1u;
            const double mu = o_mu[idx];
            const double delta = xv - mu;
            const double delta_n = delta * inv_n1;
            const double delta_n2 = delta_n * delta_n;
            const double term1 = delta * delta_n * n0;
            const double m2 = o_m2[idx];
            const double m3 = o_m3[idx];
            o_mu[idx] = mu + delta_n;
            o_m4[idx] +=
                term1 * delta_n2 * c4 + 6.0 * delta_n2 * m2 - 4.0 * delta_n * m3;
            o_m3[idx] = m3 + term1 * delta_n * c3 - 3.0 * delta_n * m2;
            o_m2[idx] = m2 + term1;
            if (!std::isfinite(o_m2[idx]) || !std::isfinite(o_m3[idx]) ||
                !std::isfinite(o_m4[idx])) {
              o_bad[idx] = 1u;
            }
          }
        }
        ++feat_n;
      }
      accum_cnt = 0u;
      ++emit_cursor;
    };

    for (uint32_t step = 0u; step < n_steps; ++step) {
      if (can_2step && (step + 1u) < n_steps) {
        cpu_apply_csr_2step<W>(
            n_nodes, H_cap, subnet_step, /*two_step=*/true, in.indptr.data(),
            in.indices.data(), in.weights.data(), in.idelays.data(),
            in.cfun_a, in.cfun_b, lane_cscale.data(), ring.data(), c0.data(),
            c1.data());

        const float *nz0_ptr = nullptr;
        const float *nz1_ptr = nullptr;
        if (in.noise_active) {
          cpu_fill_mpr_noise<W>(n_nodes, subnet_step + 1u, lane_keys, g0, g1,
                                nz0.data());
          cpu_fill_mpr_noise<W>(n_nodes, subnet_step + 2u, lane_keys, g0, g1,
                                nz1.data());
          nz0_ptr = nz0.data();
          nz1_ptr = nz1.data();
        }
        const uint32_t rslot0 =
            static_cast<uint32_t>(subnet_step & static_cast<uint64_t>(H_cap - 1u));
        cpu_fused_heun_mpr<W>(
            n_nodes, in.dt, /*n_sub=*/2, H_cap, rslot0, /*store_mid_xi=*/has_mon,
            x.data(), xi_mid.data(), c0.data(), c1.data(), p_grp.data(),
            nz0_ptr, nz1_ptr, ring.data(), lane_nonfinite.data());
        subnet_step += 2u;
        if (has_mon) {
          on_sample(xi_mid.data());
          on_sample(x.data());
        }
        ++step;
      } else {
        cpu_apply_csr_2step<W>(
            n_nodes, H_cap, subnet_step, /*two_step=*/false, in.indptr.data(),
            in.indices.data(), in.weights.data(), in.idelays.data(),
            in.cfun_a, in.cfun_b, lane_cscale.data(), ring.data(), c0.data(),
            nullptr);
        const float *nz0_ptr = nullptr;
        if (in.noise_active) {
          cpu_fill_mpr_noise<W>(n_nodes, subnet_step + 1u, lane_keys, g0, g1,
                                nz0.data());
          nz0_ptr = nz0.data();
        }
        const uint32_t rslot0 =
            static_cast<uint32_t>(subnet_step & static_cast<uint64_t>(H_cap - 1u));
        cpu_fused_heun_mpr<W>(
            n_nodes, in.dt, /*n_sub=*/1, H_cap, rslot0, /*store_mid_xi=*/false,
            x.data(), nullptr, c0.data(), nullptr, p_grp.data(), nz0_ptr,
            nullptr, ring.data(), lane_nonfinite.data());
        subnet_step += 1u;
        if (has_mon) {
          on_sample(x.data());
        }
      }
    }

    for (int l = 0; l < active; ++l) {
      res.had_nonfinite[base_row + static_cast<uint32_t>(l)] =
          lane_nonfinite[l];
    }

    if (need_feats && feat_n > 0u) {
      const double inv_n = 1.0 / static_cast<double>(feat_n);
      constexpr double kSciPyRes = 1e-15;
      const double nan_v = std::numeric_limits<double>::quiet_NaN();
      for (int l = 0; l < active; ++l) {
        const uint32_t row = base_row + static_cast<uint32_t>(l);
        const size_t row_off = static_cast<size_t>(row) * n_elem;
        for (size_t e = 0u; e < n_elem; ++e) {
          const size_t sidx = e * W + static_cast<size_t>(l);
          if (o_bad[sidx] != 0u) {
            continue;
          }
          const double mu = o_mu[sidx];
          const double m2 = o_m2[sidx] * inv_n;
          const double m3 = o_m3[sidx] * inv_n;
          const double m4 = o_m4[sidx] * inv_n;
          res.mean[row_off + e] = mu;
          res.std_dev[row_off + e] = (m2 > 0.0) ? std::sqrt(m2) : 0.0;
          const double thr = kSciPyRes * mu;
          if (feat_n > 1u && m2 > thr * thr) {
            res.skewness[row_off + e] = m3 / (m2 * std::sqrt(m2));
            res.kurtosis[row_off + e] = m4 / (m2 * m2) - 3.0;
          } else {
            res.skewness[row_off + e] = nan_v;
            res.kurtosis[row_off + e] = nan_v;
          }
        }
      }
    }
  }

  return res;
}

// ---------------------------------------------------------------------------
// GPU Arena + Chunked Command-Tape Planner & Unpacker
// ---------------------------------------------------------------------------

enum class GpuPipelineId : uint32_t {
  RingInit = 0u,
  ProjCsr = 1u,
  MprHeunFused = 2u,
  MonWindowAvg = 3u,
  FeatOnlineUpdate = 4u,
  FeatOnlineFinalize = 5u,
};

struct GpuChunkTape {
  uint32_t n_cmds = 0u;
  // 3 u32 per cmd: [pipeline_id, wg_x, pc_byte_offset_in_chunk]
  std::vector<uint32_t> cmd_meta;
  // 64 u32 (256 B) per cmd: [u0..u11, total_threads, 0..]
  std::vector<uint32_t> pc_words;
};

struct GpuPreparedPlan {
  uint32_t n_sweep = 0u;
  uint32_t b_stride = 0u;
  uint32_t n_nodes = 0u;
  uint32_t n_emit = 0u;
  uint32_t h_cap = 0u;
  bool has_traces = false;
  bool has_features = false;

  std::vector<uint32_t> static_words;
  std::vector<uint32_t> sim_init_words;  // prefix before ring_off
  uint32_t sim_total_words = 0u;
  uint32_t mf_total_words = 0u;
  uint32_t out_total_words = 0u;
  uint32_t flags_total_words = 0u;
  uint32_t feat_out_off_words = 0u;
  std::array<uint32_t, 32> ubo_words{};  // 128 B DirectoryUBO

  std::vector<GpuChunkTape> chunks;
};

inline uint32_t compute_max_batch_size(uint32_t n_nodes, uint32_t h_cap,
                                       uint32_t n_emit, bool retain_traces,
                                       bool compute_features,
                                       uint64_t max_binding_bytes,
                                       uint64_t max_buffer_bytes,
                                       uint32_t desired_rows) {
  const uint64_t lim = std::max<uint64_t>(
      4096ull, std::min(max_binding_bytes, max_buffer_bytes));
  const uint64_t n_elem = static_cast<uint64_t>(n_nodes) * 2ull;
  // Sim words per stride lane:
  // x (2*N) + xi (2*N) + c0 (N) + c1 (N) + p (7*N + 1) + pkey (2) + ring (H_cap * N)
  const uint64_t sim_per_lane =
      static_cast<uint64_t>(n_nodes) * (13ull + h_cap) + 3ull;
  // MF words per stride lane:
  // accum_ds64 (2*n_elem) + stag (n_elem) + online_ds64 (8*n_elem) + bad (n_elem) = 12 * n_elem
  const uint64_t mf_per_lane = 12ull * n_elem;
  const uint64_t out_per_row =
      (retain_traces ? static_cast<uint64_t>(n_emit) * n_elem : 0ull) +
      (compute_features ? 8ull * n_elem : 0ull);

  uint32_t cap = std::max<uint32_t>(1u, desired_rows);
  while (cap > 1u) {
    const uint64_t b_str = static_cast<uint64_t>((cap + 15u) & ~15u);
    const uint64_t sim_b = sim_per_lane * b_str * 4ull;
    const uint64_t mf_b = mf_per_lane * b_str * 4ull;
    const uint64_t out_b = (out_per_row * cap + 16ull) * 4ull;
    if (sim_b <= lim && mf_b <= lim && out_b <= lim &&
        (sim_b + mf_b + out_b) <= static_cast<uint64_t>(0.75 * 1024 * 1024 * 1024)) {
      break;
    }
    cap = std::max<uint32_t>(1u, cap / 2u);
  }
  return cap;
}

inline GpuPreparedPlan prepare_mpr_sweep_gpu(const MprSweepInputs &in,
                                             uint32_t max_wg_x = 65535u) {
  uint32_t max_d = 0u, min_d = 0u, H_cap = 4u;
  validate_inputs(in, max_d, min_d, H_cap);

  const uint32_t B_batch = in.n_sweep;
  const uint32_t B_stride = (B_batch + 15u) & ~15u;
  const uint32_t n_nodes = in.n_nodes;
  const uint32_t n_steps = in.n_steps;
  const uint32_t istep = in.istep;
  const uint32_t n_emit = (istep > 0u) ? (n_steps / istep) : 0u;
  const uint32_t n_elem = n_nodes * 2u;
  const bool can_2step = (min_d >= 2u);
  const bool has_mon = (istep > 0u && n_emit > 0u);
  const bool need_traces = has_mon && in.retain_traces;
  const bool need_feats = has_mon && in.compute_features;

  GpuPreparedPlan plan;
  plan.n_sweep = B_batch;
  plan.b_stride = B_stride;
  plan.n_nodes = n_nodes;
  plan.n_emit = n_emit;
  plan.h_cap = H_cap;
  plan.has_traces = need_traces;
  plan.has_features = need_feats;

  // 1. StaticArena
  const uint32_t indptr_off = 0u;
  for (int32_t v : in.indptr) {
    plan.static_words.push_back(static_cast<uint32_t>(v));
  }
  const uint32_t indices_off = static_cast<uint32_t>(plan.static_words.size());
  if (in.indices.empty()) {
    plan.static_words.push_back(0u);
  } else {
    for (int32_t v : in.indices) {
      plan.static_words.push_back(static_cast<uint32_t>(v));
    }
  }
  const uint32_t weights_off = static_cast<uint32_t>(plan.static_words.size());
  if (in.weights.empty()) {
    plan.static_words.push_back(0u);
  } else {
    for (float v : in.weights) {
      plan.static_words.push_back(f32_to_bits(v));
    }
  }
  const uint32_t idelays_off = static_cast<uint32_t>(plan.static_words.size());
  if (in.idelays.empty()) {
    plan.static_words.push_back(0u);
  } else {
    for (uint32_t v : in.idelays) {
      plan.static_words.push_back(v);
    }
  }
  const uint32_t nsig_off = static_cast<uint32_t>(plan.static_words.size());
  plan.static_words.push_back(f32_to_bits(std::max(0.0f, in.nsig[0])));
  plan.static_words.push_back(f32_to_bits(std::max(0.0f, in.nsig[1])));
  while (plan.static_words.size() < 16u) {
    plan.static_words.push_back(0u);
  }

  // 2. SimArena layout (row-innermost with stride B_stride)
  const uint32_t x_off = 0u;
  const uint32_t xi_off = x_off + 2u * n_nodes * B_stride;
  const uint32_t c0_off = xi_off + 2u * n_nodes * B_stride;
  const uint32_t c1_off = c0_off + n_nodes * B_stride;
  const uint32_t p_off = c1_off + n_nodes * B_stride;
  const uint32_t pkey_off = p_off + (7u * n_nodes + 1u) * B_stride;
  const uint32_t ring_off = pkey_off + 2u * B_stride;
  plan.sim_total_words = ring_off + H_cap * n_nodes * B_stride;

  plan.sim_init_words.assign(ring_off, 0u);
  for (uint32_t row = 0u; row < B_batch; ++row) {
    for (uint32_t sv = 0u; sv < 2u; ++sv) {
      for (uint32_t j = 0u; j < n_nodes; ++j) {
        const float xv = in.x0[(static_cast<size_t>(row) * 2u + sv) * n_nodes + j];
        plan.sim_init_words[x_off + (sv * n_nodes + j) * B_stride + row] =
            f32_to_bits(xv);
      }
    }
    for (uint32_t j = 0u; j < n_nodes; ++j) {
      for (uint32_t k = 0u; k < 7u; ++k) {
        const float pv =
            in.params[(static_cast<size_t>(row) * n_nodes + j) * 7u + k];
        plan.sim_init_words[p_off + (j * 7u + k) * B_stride + row] =
            f32_to_bits(pv);
      }
    }
    plan.sim_init_words[p_off + (7u * n_nodes) * B_stride + row] =
        f32_to_bits(in.coupling_scale[row]);
    const uint64_t pk =
        sweep_row_key(in, row);
    plan.sim_init_words[pkey_off + 0u * B_stride + row] =
        static_cast<uint32_t>(pk & 0xFFFFFFFFull);
    plan.sim_init_words[pkey_off + 1u * B_stride + row] =
        static_cast<uint32_t>(pk >> 32);
  }

  // 3. MonFeatArena layout (GPU zero-cleared)
  const uint32_t mon_accum_off = 0u;
  const uint32_t mon_stag_off = mon_accum_off + 2u * n_elem * B_stride;
  const uint32_t feat_online_off = mon_stag_off + n_elem * B_stride;
  const uint32_t feat_bad_off = feat_online_off + 8u * n_elem * B_stride;
  plan.mf_total_words = std::max<uint32_t>(16u, feat_bad_off + n_elem * B_stride);

  // 4. OutArena & FlagsArena layout (GPU zero-cleared)
  const uint32_t traces_words = need_traces ? (B_batch * n_emit * n_elem) : 0u;
  const uint32_t feat_off = align2(traces_words);
  const uint32_t feat_words = need_feats ? (4u * B_batch * n_elem * 2u) : 0u;
  plan.feat_out_off_words = feat_off;
  plan.out_total_words = std::max<uint32_t>(16u, feat_off + feat_words);
  plan.flags_total_words = std::max<uint32_t>(16u, B_stride);

  // 5. DirectoryUBO (32 u32 = 128 B)
  plan.ubo_words = {
      // dims: B_batch, B_stride, n_nodes, nnz
      B_batch, B_stride, n_nodes, static_cast<uint32_t>(in.indices.size()),
      // counts: H_cap, istep, n_emit, retain_traces
      H_cap, istep, n_emit, need_traces ? 1u : 0u,
      // flags: noise_active, compute_features, dt_bits, cfun_a_bits
      in.noise_active ? 1u : 0u, need_feats ? 1u : 0u, f32_to_bits(in.dt),
      f32_to_bits(in.cfun_a),
      // misc: cfun_b_bits, indptr_off, indices_off, runtime_zero (0u)
      f32_to_bits(in.cfun_b), indptr_off, indices_off, 0u,
      // st_off: weights_off, idelays_off, nsig_off, 0u
      weights_off, idelays_off, nsig_off, 0u,
      // sim_off0: x_off, xi_off, c0_off, c1_off
      x_off, xi_off, c0_off, c1_off,
      // sim_off1: p_off, pkey_off, ring_off, feat_off
      p_off, pkey_off, ring_off, feat_off,
      // mf_out_off: mon_accum_off, mon_stag_off, feat_online_off, feat_bad_off
      mon_accum_off, mon_stag_off, feat_online_off, feat_bad_off,
  };

  // 6. Chunked Command Tape
  constexpr uint32_t kChunkSteps = 512u;
  constexpr uint32_t kMaxCmdsPerChunk = 4096u;
  GpuChunkTape cur;

  auto flush_chunk = [&]() {
    if (cur.n_cmds > 0u) {
      plan.chunks.push_back(std::move(cur));
      cur = GpuChunkTape{};
    }
  };
  auto emit_cmd = [&](GpuPipelineId pid, uint32_t total_threads,
                      const std::array<uint32_t, 12> &uargs) {
    if (total_threads == 0u) return;
    if (cur.n_cmds >= kMaxCmdsPerChunk) {
      flush_chunk();
    }
    const uint32_t wg_x =
        std::min<uint32_t>((total_threads + 63u) / 64u, max_wg_x);
    const uint32_t pc_byte_off = cur.n_cmds * 256u;
    cur.cmd_meta.push_back(static_cast<uint32_t>(pid));
    cur.cmd_meta.push_back(wg_x);
    cur.cmd_meta.push_back(pc_byte_off);

    const size_t base = cur.pc_words.size();
    cur.pc_words.resize(base + 64u, 0u);
    for (size_t i = 0u; i < 12u; ++i) {
      cur.pc_words[base + i] = uargs[i];
    }
    cur.pc_words[base + 12u] = total_threads;
    cur.n_cmds += 1u;
  };

  const uint32_t nm_batch = n_nodes * B_batch;
  const uint32_t elem_batch = n_elem * B_batch;

  // Initial ring fill
  emit_cmd(GpuPipelineId::RingInit, H_cap * nm_batch, {});

  uint64_t subnet_step = 0u;
  uint32_t accum_cnt = 0u;
  uint32_t emit_cursor = 0u;
  uint32_t feat_trel = 0u;
  uint32_t steps_in_chunk = 0u;

  auto record_mon_step = [&](bool two_sample) {
    if (!has_mon) return;
    if (two_sample) {
      accum_cnt += 2u;
      const bool emit = (accum_cnt == istep);
      emit_cmd(GpuPipelineId::MonWindowAvg, elem_batch,
               {1u, emit ? 1u : 0u, emit_cursor, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                0u, 0u});
      if (emit) {
        if (need_feats) {
          emit_cmd(GpuPipelineId::FeatOnlineUpdate, elem_batch,
                   {feat_trel, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
          ++feat_trel;
        }
        accum_cnt = 0u;
        ++emit_cursor;
      }
    } else {
      accum_cnt += 1u;
      const bool emit = (accum_cnt == istep);
      emit_cmd(GpuPipelineId::MonWindowAvg, elem_batch,
               {0u, emit ? 1u : 0u, emit_cursor, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                0u, 0u});
      if (emit) {
        if (need_feats) {
          emit_cmd(GpuPipelineId::FeatOnlineUpdate, elem_batch,
                   {feat_trel, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
          ++feat_trel;
        }
        accum_cnt = 0u;
        ++emit_cursor;
      }
    }
  };

  for (uint32_t step = 0u; step < n_steps; ++step) {
    if (can_2step && (step + 1u) < n_steps) {
      const uint32_t slot_base =
          static_cast<uint32_t>((subnet_step - 1u) & static_cast<uint64_t>(H_cap - 1u));
      emit_cmd(GpuPipelineId::ProjCsr, nm_batch,
               {slot_base, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});

      const bool can_2samp_mon =
          (!has_mon) || ((accum_cnt + 2u) <= istep);
      const uint32_t rslot0 =
          static_cast<uint32_t>(subnet_step & static_cast<uint64_t>(H_cap - 1u));
      const uint64_t s1 = subnet_step + 1u;
      const uint32_t s1_lo = static_cast<uint32_t>(s1 & 0xFFFFFFFFull);
      const uint32_t s1_hi = static_cast<uint32_t>(s1 >> 32);

      if (can_2samp_mon) {
        emit_cmd(GpuPipelineId::MprHeunFused, nm_batch,
                 {2u, rslot0, has_mon ? 1u : 0u, 0u, s1_lo, s1_hi, 0u, 0u, 0u,
                  0u, 0u, 0u});
        subnet_step += 2u;
        if (has_mon) record_mon_step(true);
      } else {
        // Odd monitor window boundary: run two 1-step dispatches reusing the 2-step CSR pass
        emit_cmd(GpuPipelineId::MprHeunFused, nm_batch,
                 {1u, rslot0, 0u, 0u, s1_lo, s1_hi, 0u, 0u, 0u, 0u, 0u, 0u});
        record_mon_step(false);
        const uint32_t rslot1 = (rslot0 + 1u) & (H_cap - 1u);
        const uint64_t s2 = subnet_step + 2u;
        emit_cmd(GpuPipelineId::MprHeunFused, nm_batch,
                 {1u, rslot1, 0u, 1u, static_cast<uint32_t>(s2 & 0xFFFFFFFFull),
                  static_cast<uint32_t>(s2 >> 32), 0u, 0u, 0u, 0u, 0u, 0u});
        record_mon_step(false);
        subnet_step += 2u;
      }
      ++step;
      steps_in_chunk += 2u;
    } else {
      const uint32_t slot_base =
          static_cast<uint32_t>((subnet_step - 1u) & static_cast<uint64_t>(H_cap - 1u));
      emit_cmd(GpuPipelineId::ProjCsr, nm_batch,
               {slot_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
      const uint32_t rslot0 =
          static_cast<uint32_t>(subnet_step & static_cast<uint64_t>(H_cap - 1u));
      const uint64_t s1 = subnet_step + 1u;
      emit_cmd(GpuPipelineId::MprHeunFused, nm_batch,
               {1u, rslot0, 0u, 0u, static_cast<uint32_t>(s1 & 0xFFFFFFFFull),
                static_cast<uint32_t>(s1 >> 32), 0u, 0u, 0u, 0u, 0u, 0u});
      subnet_step += 1u;
      record_mon_step(false);
      steps_in_chunk += 1u;
    }

    if (steps_in_chunk >= kChunkSteps || cur.n_cmds >= kMaxCmdsPerChunk - 8u) {
      flush_chunk();
      steps_in_chunk = 0u;
    }
  }

  if (need_feats) {
    emit_cmd(GpuPipelineId::FeatOnlineFinalize, elem_batch,
             {feat_trel, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
  }
  flush_chunk();

  return plan;
}

inline MprSweepResult unpack_mpr_sweep_gpu(
    uint32_t n_sweep, uint32_t n_emit, uint32_t n_nodes, bool retain_traces,
    bool compute_features, uint32_t feat_out_off_words,
    const uint32_t *out_words, size_t out_len, const uint32_t *flags_words,
    size_t flags_len) {
  const uint32_t n_elem = n_nodes * 2u;
  MprSweepResult res;
  res.n_sweep = n_sweep;
  res.n_emit = n_emit;
  res.n_nodes = n_nodes;
  res.has_traces = retain_traces && n_emit > 0u;
  res.has_features = compute_features && n_emit > 0u;
  res.had_nonfinite.assign(n_sweep, 0u);

  for (uint32_t row = 0u; row < n_sweep; ++row) {
    if (row < flags_len && flags_words[row] != 0u) {
      res.had_nonfinite[row] = 1u;
    }
  }

  if (res.has_traces) {
    const size_t n_tw = static_cast<size_t>(n_sweep) * n_emit * n_elem;
    if (out_len < n_tw) {
      throw std::runtime_error("out_words truncated relative to expected traces");
    }
    res.traces.resize(n_tw);
    for (size_t i = 0u; i < n_tw; ++i) {
      float v = 0.0f;
      std::memcpy(&v, &out_words[i], sizeof(v));
      res.traces[i] = v;
    }
  }

  if (res.has_features) {
    const size_t n_f = static_cast<size_t>(n_sweep) * n_elem;
    if (out_len < static_cast<size_t>(feat_out_off_words) + 4u * n_f * 2u) {
      throw std::runtime_error("out_words truncated relative to expected features");
    }
    res.mean.resize(n_f);
    res.std_dev.resize(n_f);
    res.skewness.resize(n_f);
    res.kurtosis.resize(n_f);
    std::array<double *, 4> dsts{
        res.mean.data(),
        res.std_dev.data(),
        res.skewness.data(),
        res.kurtosis.data(),
    };
    for (size_t fi = 0u; fi < 4u; ++fi) {
      const size_t fbase = static_cast<size_t>(feat_out_off_words) + fi * n_f * 2u;
      for (size_t i = 0u; i < n_f; ++i) {
        const uint64_t bits =
            static_cast<uint64_t>(out_words[fbase + i * 2u + 0u]) |
            (static_cast<uint64_t>(out_words[fbase + i * 2u + 1u]) << 32);
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(d));
        dsts[fi][i] = d;
      }
    }
  }

  return res;
}

}  // namespace gpulite
