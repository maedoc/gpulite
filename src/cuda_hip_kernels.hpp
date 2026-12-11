#pragma once
// Shared headerless CUDA / HIP C++ kernel source compiled at runtime via NVRTC / HIPRTC.
// Shares the exact Arena layout, DirectoryUBO, and PushConstants command tape with WGSL/Vulkan/Metal.

namespace gpulite {

inline constexpr const char *kCudaHipKernelPart0 = R"GPUKERNEL(
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

struct DirectoryUBO {
  u32 dims[4];       // B_batch, B_stride, n_nodes, nnz
  u32 counts[4];     // H_cap, istep, n_emit, retain_traces
  u32 flags[4];      // noise_active, compute_features, dt_bits, cfun_a_bits
  u32 misc[4];       // cfun_b_bits, indptr_off, indices_off, runtime_zero
  u32 st_off[4];     // weights_off, idelays_off, nsig_off, 0
  u32 sim_off0[4];   // x_off, xi_off, c0_off, c1_off
  u32 sim_off1[4];   // p_off, pkey_off, ring_off, feat_off
  u32 mf_out_off[4]; // mon_accum_off, mon_stag_off, feat_online_off, feat_bad_off
};

struct PushConstants {
  u32 v0[4];
  u32 v1[4];
  u32 v2[4];
  u32 v3[4];
};

#define TVB_PI_F 3.14159265358979323846f
#define TVB_TWO_PI_F 6.283185307179586476925286766559f

__device__ __forceinline__ float bits_to_f32(u32 u) {
  return __uint_as_float(u);
}

__device__ __forceinline__ u32 f32_to_bits(float f) {
  return __float_as_uint(f);
}

__device__ __forceinline__ bool f32_isnan(float x) {
  return (f32_to_bits(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool f32_isfinite(float x) {
  return (f32_to_bits(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool f64_isfinite(double x) {
  u64 u = static_cast<u64>(__double_as_longlong(x));
  return (u & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

__device__ __forceinline__ double f64_nan() {
  return __longlong_as_double(0x7FF8000000000000ll);
}

__device__ __forceinline__ float f32_clamp_lo_nan_safe(float v, float lo) {
  if (f32_isnan(v)) return v;
  return (v < lo) ? lo : v;
}

__device__ __forceinline__ double ld_f64_words(const u32 *arr, u32 off) {
  u64 lo = static_cast<u64>(arr[off]);
  u64 hi = static_cast<u64>(arr[off + 1u]);
  return __longlong_as_double(static_cast<long long>((hi << 32) | lo));
}

__device__ __forceinline__ void st_f64_words(u32 *arr, u32 off, double v) {
  u64 b = static_cast<u64>(__double_as_longlong(v));
  arr[off] = static_cast<u32>(b & 0xFFFFFFFFull);
  arr[off + 1u] = static_cast<u32>(b >> 32);
}

__device__ __forceinline__ float rng_u32_to_uniform01_f32(u32 x) {
  float xh = static_cast<float>(x >> 16u);
  float xl = static_cast<float>(x & 0xFFFFu) + 1.0f;
  return xh * (1.0f / 65536.0f) + xl * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ float philox4x32_normal_1_f32(
    u32 c0, u32 c1, u32 c2, u32 c3, u32 k0, u32 k1, u32 lane) {
  const u32 W0 = 0x9E3779B9u;
  const u32 W1 = 0xBB67AE85u;
  const u32 M0 = 0xD2511F53u;
  const u32 M1 = 0xCD9E8D57u;
  for (int r = 0; r < 10; ++r) {
    u64 p0 = static_cast<u64>(M0) * static_cast<u64>(c0);
    u64 p1 = static_cast<u64>(M1) * static_cast<u64>(c2);
    u32 hi0 = static_cast<u32>(p0 >> 32);
    u32 lo0 = static_cast<u32>(p0);
    u32 hi1 = static_cast<u32>(p1 >> 32);
    u32 lo1 = static_cast<u32>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    if (r < 9) {
      k0 += W0;
      k1 += W1;
    }
  }
  u32 a = ((lane & 2u) != 0u) ? c2 : c0;
  u32 b = ((lane & 2u) != 0u) ? c3 : c1;
  float u1 = rng_u32_to_uniform01_f32(a);
  float u2 = rng_u32_to_uniform01_f32(b);
  float rad = sqrtf(-2.0f * logf(u1));
  float theta = TVB_TWO_PI_F * u2;
  return ((lane & 1u) != 0u) ? (rad * sinf(theta)) : (rad * cosf(theta));
}

extern "C" __global__ void k0_ring_init(
    const u32 * __restrict__ static_words,
    u32 * __restrict__ sim_words,
    u32 * __restrict__ mf_words,
    u32 * __restrict__ out_words,
    u32 * __restrict__ flags_words,
    DirectoryUBO ubo,
    PushConstants pc) {
  (void)static_words; (void)mf_words; (void)out_words; (void)flags_words;
  const u32 B_batch = ubo.dims[0];
  const u32 B_stride = ubo.dims[1];
  const u32 n_nodes = ubo.dims[2];
  const u32 x_off = ubo.sim_off0[0];
  const u32 ring_off = ubo.sim_off1[2];
  const u32 total = pc.v3[0];
  const u32 step_g = gridDim.x * blockDim.x;
  for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += step_g) {
    const u32 row = tid % B_batch;
    const u32 rem = tid / B_batch;
    const u32 node = rem % n_nodes;
    const u32 slot = rem / n_nodes;
    sim_words[ring_off + (slot * n_nodes + node) * B_stride + row] =
        sim_words[x_off + node * B_stride + row];
  }
}

extern "C" __global__ void k1_proj_csr_2step(
    const u32 * __restrict__ static_words,
    u32 * __restrict__ sim_words,
    u32 * __restrict__ mf_words,
    u32 * __restrict__ out_words,
    u32 * __restrict__ flags_words,
    DirectoryUBO ubo,
    PushConstants pc) {
  (void)mf_words; (void)out_words; (void)flags_words;
  const u32 B_batch = ubo.dims[0];
  const u32 B_stride = ubo.dims[1];
  const u32 n_nodes = ubo.dims[2];
  const u32 Hm1 = ubo.counts[0] - 1u;

  const float cfun_a = bits_to_f32(ubo.flags[3]);
  const float cfun_b = bits_to_f32(ubo.misc[0]);
  const u32 indptr_off = ubo.misc[1];
  const u32 indices_off = ubo.misc[2];
  const u32 weights_off = ubo.st_off[0];
  const u32 idelays_off = ubo.st_off[1];
  const u32 c0_off = ubo.sim_off0[2];
  const u32 c1_off = ubo.sim_off0[3];
  const u32 p_off = ubo.sim_off1[0];
  const u32 ring_off = ubo.sim_off1[2];

  const u32 slot_base = pc.v0[0];
  const bool two_step = (pc.v0[1] != 0u);
  const u32 total = pc.v3[0];
  const u32 step_g = gridDim.x * blockDim.x;

  for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += step_g) {
    const u32 row = tid % B_batch;
    const u32 node = tid / B_batch;
    const u32 i0 = static_words[indptr_off + node];
    const u32 i1 = static_words[indptr_off + node + 1u];

    float cx0 = 0.0f;
    float cx1 = 0.0f;
    for (u32 nz = i0; nz < i1; ++nz) {
      const u32 src_node = static_words[indices_off + nz];
      const float wgt = bits_to_f32(static_words[weights_off + nz]);
      const u32 d = static_words[idelays_off + nz];
      const u32 s0 = (slot_base - d) & Hm1;
      const float b0 = bits_to_f32(sim_words[ring_off + (s0 * n_nodes + src_node) * B_stride + row]);
      cx0 += wgt * b0;
      if (two_step) {
        const u32 s1 = (s0 + 1u) & Hm1;
        const float b1 = bits_to_f32(sim_words[ring_off + (s1 * n_nodes + src_node) * B_stride + row]);
        cx1 += wgt * b1;
      }
    }

    const float cscale = bits_to_f32(sim_words[p_off + (7u * n_nodes) * B_stride + row]);
    sim_words[c0_off + node * B_stride + row] =
        f32_to_bits(cscale * (cfun_a * cx0 + cfun_b));
    if (two_step) {
      sim_words[c1_off + node * B_stride + row] =
          f32_to_bits(cscale * (cfun_a * cx1 + cfun_b));
    }
  }
}

__device__ __forceinline__ void eval_mpr(
    float tau, float I, float Delta, float J, float eta, float cr,
    float r, float V, float c0, float &dr_out, float &dV_out) {
  const float inv_tau = 1.0f / tau;
  const float pi_tau_r = TVB_PI_F * tau * r;
  dr_out = inv_tau * (Delta / (tau * TVB_PI_F) + 2.0f * r * V);
  dV_out = inv_tau * (V * V - pi_tau_r * pi_tau_r + eta + J * tau * r + I + cr * c0);
}

extern "C" __global__ void k2_mpr_heun_fused(
    const u32 * __restrict__ static_words,
    u32 * __restrict__ sim_words,
    u32 * __restrict__ mf_words,
    u32 * __restrict__ out_words,
    u32 * __restrict__ flags_words,
    DirectoryUBO ubo,
    PushConstants pc) {
  (void)mf_words; (void)out_words;
  const u32 B_batch = ubo.dims[0];
  const u32 B_stride = ubo.dims[1];
  const u32 n_nodes = ubo.dims[2];
  const u32 Hm1 = ubo.counts[0] - 1u;

  const bool noise_active = (ubo.flags[0] != 0u);
  const float dt = bits_to_f32(ubo.flags[2]);
  const float dt_half = 0.5f * dt;
  const u32 nsig_off = ubo.st_off[2];

  const u32 x_off = ubo.sim_off0[0];
  const u32 xi_off = ubo.sim_off0[1];
  const u32 c0_off = ubo.sim_off0[2];
  const u32 c1_off = ubo.sim_off0[3];
  const u32 p_off = ubo.sim_off1[0];
  const u32 pkey_off = ubo.sim_off1[1];
  const u32 ring_off = ubo.sim_off1[2];

  const u32 n_sub = pc.v0[0];
  const u32 ring_slot0 = pc.v0[1];
  const bool write_mid_xi = (pc.v0[2] != 0u);
  const bool use_c1_for_single = (pc.v0[3] != 0u);
  const u32 step0_lo = pc.v1[0];
  const u32 step0_hi = pc.v1[1];

  float g0 = 0.0f;
  float g1 = 0.0f;
  if (noise_active) {
    const float sqrt_dt = sqrtf(dt);
    g0 = sqrtf(2.0f * bits_to_f32(static_words[nsig_off + 0u])) * sqrt_dt;
    g1 = sqrtf(2.0f * bits_to_f32(static_words[nsig_off + 1u])) * sqrt_dt;
  }

  const u32 sv_stride = n_nodes * B_stride;
  const u32 total = pc.v3[0];
  const u32 step_g = gridDim.x * blockDim.x;

  for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += step_g) {
    const u32 row = tid % B_batch;
    const u32 node = tid / B_batch;

    const u32 pk = p_off + node * 7u * B_stride + row;
    const float tau   = bits_to_f32(sim_words[pk + 0u * B_stride]);
    const float I     = bits_to_f32(sim_words[pk + 1u * B_stride]);
    const float Delta = bits_to_f32(sim_words[pk + 2u * B_stride]);
    const float J     = bits_to_f32(sim_words[pk + 3u * B_stride]);
    const float eta   = bits_to_f32(sim_words[pk + 4u * B_stride]);
    const float cr    = bits_to_f32(sim_words[pk + 5u * B_stride]);

    const u32 nb = node * B_stride + row;
    float xr = bits_to_f32(sim_words[x_off + nb]);
    float xV = bits_to_f32(sim_words[x_off + sv_stride + nb]);

    u32 pk0 = 0u, pk1 = 0u;
    if (noise_active) {
      pk0 = sim_words[pkey_off + row];
      pk1 = sim_words[pkey_off + B_stride + row];
    }

    for (u32 sub = 0u; sub < n_sub; ++sub) {
      const bool use_c1 = (sub == 1u) || (n_sub == 1u && use_c1_for_single);
      const float c_cur = bits_to_f32(sim_words[(use_c1 ? c1_off : c0_off) + nb]);

      float nzr = 0.0f;
      float nzV = 0.0f;
      if (noise_active) {
        const u32 slo = step0_lo + sub;
        const u32 shi = step0_hi + ((slo < step0_lo) ? 1u : 0u);
        const u32 e0 = node;
        const u32 e1 = n_nodes + node;
        nzr = g0 * philox4x32_normal_1_f32(slo, shi, e0 >> 2u, 0u, pk0, pk1, e0 & 3u);
        nzV = g1 * philox4x32_normal_1_f32(slo, shi, e1 >> 2u, 0u, pk0, pk1, e1 & 3u);
      }

      float dr1, dV1, dr2, dV2;
      eval_mpr(tau, I, Delta, J, eta, cr, xr, xV, c_cur, dr1, dV1);
      const float er = f32_clamp_lo_nan_safe(xr + dt * dr1 + nzr, 0.0f);
      const float eV = xV + dt * dV1 + nzV;
      eval_mpr(tau, I, Delta, J, eta, cr, er, eV, c_cur, dr2, dV2);

      xr = f32_clamp_lo_nan_safe(xr + dt_half * (dr1 + dr2) + nzr, 0.0f);
      xV = xV + dt_half * (dV1 + dV2) + nzV;

      if (!f32_isfinite(xr) || !f32_isfinite(xV)) {
        atomicOr(&flags_words[row], 1u);
      }

      const u32 rslot = (ring_slot0 + sub) & Hm1;
      sim_words[ring_off + (rslot * n_nodes + node) * B_stride + row] = f32_to_bits(xr);

      if (n_sub == 2u && sub == 0u && write_mid_xi) {
        sim_words[xi_off + nb] = f32_to_bits(xr);
        sim_words[xi_off + sv_stride + nb] = f32_to_bits(xV);
      }
    }

    sim_words[x_off + nb] = f32_to_bits(xr);
    sim_words[x_off + sv_stride + nb] = f32_to_bits(xV);
  }
}
)GPUKERNEL";

inline constexpr const char *kCudaHipKernelPart1 = R"GPUKERNEL(
extern "C" __global__ void k3_mon_window_avg(
    const u32 * __restrict__ static_words,
    const u32 * __restrict__ sim_words,
    u32 * __restrict__ mf_words,
    u32 * __restrict__ out_words,
    u32 * __restrict__ flags_words,
    DirectoryUBO ubo,
    PushConstants pc) {
  (void)static_words; (void)flags_words;
  const u32 B_batch = ubo.dims[0];
  const u32 B_stride = ubo.dims[1];
  const u32 n_elem = 2u * ubo.dims[2];

  const u32 istep = ubo.counts[1];
  const u32 n_emit = ubo.counts[2];
  const bool retain_traces = (ubo.counts[3] != 0u);

  const u32 x_off = ubo.sim_off0[0];
  const u32 xi_off = ubo.sim_off0[1];
  const u32 mon_accum_off = ubo.mf_out_off[0];
  const u32 mon_stag_off = ubo.mf_out_off[1];

  const bool two_sample = (pc.v0[0] != 0u);
  const bool emit = (pc.v0[1] != 0u);
  const u32 emit_idx = pc.v0[2];
  const double inv_istep = 1.0 / static_cast<double>(istep);

  const u32 total = pc.v3[0];
  const u32 step_g = gridDim.x * blockDim.x;

  for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += step_g) {
    const u32 row = tid % B_batch;
    const u32 e = tid / B_batch;
    const u32 idx = e * B_stride + row;
    const u32 aoff = mon_accum_off + idx * 2u;

    double acc = ld_f64_words(mf_words, aoff);
    if (two_sample) {
      const double s0 = static_cast<double>(bits_to_f32(sim_words[xi_off + idx]));
      const double s1 = static_cast<double>(bits_to_f32(sim_words[x_off + idx]));
      acc = (acc + s0) + s1;
    } else {
      const double s0 = static_cast<double>(bits_to_f32(sim_words[x_off + idx]));
      acc = acc + s0;
    }

    if (emit) {
      const float avg = static_cast<float>(acc * inv_istep);
      mf_words[mon_stag_off + idx] = f32_to_bits(avg);
      if (retain_traces && emit_idx < n_emit) {
        out_words[(row * n_emit + emit_idx) * n_elem + e] = f32_to_bits(avg);
      }
      st_f64_words(mf_words, aoff, 0.0);
    } else {
      st_f64_words(mf_words, aoff, acc);
    }
  }
}

extern "C" __global__ void k4_feat_online_update(
    const u32 * __restrict__ static_words,
    const u32 * __restrict__ sim_words,
    u32 * __restrict__ mf_words,
    u32 * __restrict__ out_words,
    u32 * __restrict__ flags_words,
    DirectoryUBO ubo,
    PushConstants pc) {
  (void)static_words; (void)sim_words; (void)out_words; (void)flags_words;
  const u32 B_batch = ubo.dims[0];
  const u32 B_stride = ubo.dims[1];
  const u32 n_elem = 2u * ubo.dims[2];
  const u32 stride_sr = n_elem * B_stride;

  const u32 mon_stag_off = ubo.mf_out_off[1];
  const u32 feat_online_off = ubo.mf_out_off[2];
  const u32 feat_bad_off = ubo.mf_out_off[3];
  const u32 t_rel = pc.v0[0];

  const u32 total = pc.v3[0];
  const u32 step_g = gridDim.x * blockDim.x;

  if (t_rel == 0u) {
    for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += step_g) {
      const u32 row = tid % B_batch;
      const u32 e = tid / B_batch;
      const u32 sr_idx = e * B_stride + row;
      const float xf = bits_to_f32(mf_words[mon_stag_off + sr_idx]);
      const double x = static_cast<double>(xf);
      mf_words[feat_bad_off + sr_idx] = f32_isfinite(xf) ? 0u : 1u;
      st_f64_words(mf_words, feat_online_off + (0u * stride_sr + sr_idx) * 2u, x);
      st_f64_words(mf_words, feat_online_off + (1u * stride_sr + sr_idx) * 2u, 0.0);
      st_f64_words(mf_words, feat_online_off + (2u * stride_sr + sr_idx) * 2u, 0.0);
      st_f64_words(mf_words, feat_online_off + (3u * stride_sr + sr_idx) * 2u, 0.0);
    }
    return;
  }

  const double n0 = static_cast<double>(t_rel);
  const double n1 = static_cast<double>(t_rel + 1u);
  const double inv_n1 = 1.0 / n1;
  const double c4 = n1 * n1 - 3.0 * n1 + 3.0;
  const double c3 = n1 - 2.0;

  for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += step_g) {
    const u32 row = tid % B_batch;
    const u32 e = tid / B_batch;
    const u32 sr_idx = e * B_stride + row;
    const float xf = bits_to_f32(mf_words[mon_stag_off + sr_idx]);
    const double x = static_cast<double>(xf);
    if (!f32_isfinite(xf)) {
      mf_words[feat_bad_off + sr_idx] = 1u;
    }

    const double mu = ld_f64_words(mf_words, feat_online_off + (0u * stride_sr + sr_idx) * 2u);
    const double m2 = ld_f64_words(mf_words, feat_online_off + (1u * stride_sr + sr_idx) * 2u);
    const double m3 = ld_f64_words(mf_words, feat_online_off + (2u * stride_sr + sr_idx) * 2u);
    const double m4 = ld_f64_words(mf_words, feat_online_off + (3u * stride_sr + sr_idx) * 2u);

    const double delta = x - mu;
    const double delta_n = delta * inv_n1;
    const double delta_n2 = delta_n * delta_n;
    const double term1 = delta * delta_n * n0;

    const double new_mu = mu + delta_n;
    const double new_m4 = m4 + term1 * delta_n2 * c4 + 6.0 * delta_n2 * m2 - 4.0 * delta_n * m3;
    const double new_m3 = m3 + term1 * delta_n * c3 - 3.0 * delta_n * m2;
    const double new_m2 = m2 + term1;

    if (!f64_isfinite(new_m2) || !f64_isfinite(new_m3) || !f64_isfinite(new_m4)) {
      mf_words[feat_bad_off + sr_idx] = 1u;
    }

    st_f64_words(mf_words, feat_online_off + (0u * stride_sr + sr_idx) * 2u, new_mu);
    st_f64_words(mf_words, feat_online_off + (1u * stride_sr + sr_idx) * 2u, new_m2);
    st_f64_words(mf_words, feat_online_off + (2u * stride_sr + sr_idx) * 2u, new_m3);
    st_f64_words(mf_words, feat_online_off + (3u * stride_sr + sr_idx) * 2u, new_m4);
  }
}

extern "C" __global__ void k5_feat_online_finalize(
    const u32 * __restrict__ static_words,
    const u32 * __restrict__ sim_words,
    const u32 * __restrict__ mf_words,
    u32 * __restrict__ out_words,
    u32 * __restrict__ flags_words,
    DirectoryUBO ubo,
    PushConstants pc) {
  (void)static_words; (void)sim_words; (void)flags_words;
  const u32 B_batch = ubo.dims[0];
  const u32 B_stride = ubo.dims[1];
  const u32 n_elem = 2u * ubo.dims[2];
  const u32 stride_sr = n_elem * B_stride;
  const u32 n_emit = pc.v0[0];

  const u32 feat_off = ubo.sim_off1[3];
  const u32 feat_online_off = ubo.mf_out_off[2];
  const u32 feat_bad_off = ubo.mf_out_off[3];

  const double inv_n = (n_emit > 0u) ? (1.0 / static_cast<double>(n_emit)) : 0.0;
  const double scipy_res = 1.0e-15;
  const double nan_v = f64_nan();
  const u32 row_elems = B_batch * n_elem;
  const u32 stride_out = row_elems * 2u;

  const u32 total = pc.v3[0];
  const u32 step_g = gridDim.x * blockDim.x;

  for (u32 tid = blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += step_g) {
    const u32 row = tid % B_batch;
    const u32 e = tid / B_batch;
    const u32 sr_idx = e * B_stride + row;
    const bool bad = (n_emit == 0u) || (mf_words[feat_bad_off + sr_idx] != 0u);
    const u32 out_base = feat_off + (row * n_elem + e) * 2u;

    if (bad) {
      st_f64_words(out_words, out_base + 0u * stride_out, nan_v);
      st_f64_words(out_words, out_base + 1u * stride_out, nan_v);
      st_f64_words(out_words, out_base + 2u * stride_out, nan_v);
      st_f64_words(out_words, out_base + 3u * stride_out, nan_v);
      continue;
    }

    const double mu = ld_f64_words(mf_words, feat_online_off + (0u * stride_sr + sr_idx) * 2u);
    const double m2 = ld_f64_words(mf_words, feat_online_off + (1u * stride_sr + sr_idx) * 2u) * inv_n;
    const double m3 = ld_f64_words(mf_words, feat_online_off + (2u * stride_sr + sr_idx) * 2u) * inv_n;
    const double m4 = ld_f64_words(mf_words, feat_online_off + (3u * stride_sr + sr_idx) * 2u) * inv_n;

    const double sig = (m2 > 0.0) ? sqrt(m2) : 0.0;
    const double thr = scipy_res * mu;
    double skew = nan_v;
    double kurt = nan_v;
    if (n_emit > 1u && m2 > thr * thr) {
      skew = m3 / (m2 * sig);
      kurt = m4 / (m2 * m2) - 3.0;
    }

    st_f64_words(out_words, out_base + 0u * stride_out, mu);
    st_f64_words(out_words, out_base + 1u * stride_out, sig);
    st_f64_words(out_words, out_base + 2u * stride_out, skew);
    st_f64_words(out_words, out_base + 3u * stride_out, kurt);
  }
}
)GPUKERNEL";

inline const std::string &cuda_hip_kernel_source() {
  static const std::string *s =
      new std::string(std::string(kCudaHipKernelPart0) + kCudaHipKernelPart1);
  return *s;
}

}  // namespace gpulite
