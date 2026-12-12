#pragma once
// Generic training-tape kernels for CUDA / HIP (NVRTC / HIPRTC). Semantics are
// identical to gpulite/shaders_dl/*.wgsl and gpulite/dl/cpu.py.

#include <string>

namespace gpulite {

inline constexpr const char *kCudaHipDlPart0 = R"GPUKERNEL(
typedef unsigned int u32;
struct DirectoryUBO { u32 w[32]; };
struct PushConstants { u32 v0[4]; u32 v1[4]; u32 v2[4]; u32 v3[4]; };

__device__ __forceinline__ u32 A(const PushConstants &pc, int i) { return (&pc.v0[0])[i]; }
__device__ __forceinline__ float Fb(u32 u) { return __uint_as_float(u); }
__device__ __forceinline__ float geluf(float x) {
  float u = fminf(fmaxf(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.f), 15.f);
  return 0.5f * x * (1.f + tanhf(u));
}
__device__ __forceinline__ float gelug(float x) {
  float u = fminf(fmaxf(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.f), 15.f);
  float t = tanhf(u);
  return 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * 0.7978845608028654f * (1.f + 3.f * 0.044715f * x * x);
}

#define DL_ARGS const u32 *__restrict__ st, float *__restrict__ S, float *__restrict__ MF, \
                float *__restrict__ OUT, u32 *__restrict__ FL, DirectoryUBO ubo, PushConstants pc
#define DL_LOOP(i, total) for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < (total); i += gridDim.x * blockDim.x)

extern "C" __global__ void dl00_gemm(DL_ARGS) {
  const u32 oa = A(pc, 0), ob = A(pc, 1), oc = A(pc, 2), M = A(pc, 3), N = A(pc, 4), K = A(pc, 5), fl = A(pc, 7);
  const float alpha = Fb(A(pc, 8));
  const bool tA = fl & 1u, tB = fl & 2u, acc = fl & 4u;
  DL_LOOP(t, A(pc, 12)) {
    u32 n = t % N, r = t / N, m = r % M, b = r / M;
    const float *a = S + oa + b * M * K;
    const float *bm = S + ob + b * K * N;
    float s = 0.f;
    for (u32 k = 0; k < K; ++k) {
      float av = tA ? a[k * M + m] : a[m * K + k];
      float bv = tB ? bm[n * K + k] : bm[k * N + n];
      s += av * bv;
    }
    float *c = S + oc + r * N + n;
    *c = acc ? (*c + alpha * s) : alpha * s;
  }
}

extern "C" __global__ void dl01_bin(DL_ARGS) {
  const u32 oa = A(pc, 0), ob = A(pc, 1), oc = A(pc, 2), n = A(pc, 3), opf = A(pc, 4);
  u32 nb = A(pc, 5);
  if (nb == 0) nb = n;
  const float alpha = Fb(A(pc, 6));
  const u32 op = opf & 255u;
  const bool acc = opf & 256u;
  DL_LOOP(i, A(pc, 12)) {
    float x = S[oa + i], y = S[ob + (i % nb)], r;
    switch (op) {
      case 0: r = x + alpha * y; break;
      case 1: r = x - alpha * y; break;
      case 2: r = alpha * x * y; break;
      case 3: r = alpha * x / y; break;
      case 4: r = alpha * x * (1.f - y * y); break;
      case 5: r = y > 0.f ? alpha * x : 0.f; break;
      case 6: r = alpha * x * gelug(y); break;
      default: r = alpha * x * y * (1.f - y); break;
    }
    S[oc + i] = acc ? S[oc + i] + r : r;
  }
}

extern "C" __global__ void dl02_un(DL_ARGS) {
  const u32 oa = A(pc, 0), oc = A(pc, 1), opf = A(pc, 3);
  const float alpha = Fb(A(pc, 4)), beta = Fb(A(pc, 5));
  const u32 op = opf & 255u;
  const bool acc = opf & 256u;
  DL_LOOP(i, A(pc, 12)) {
    float x = S[oa + i], r;
    switch (op) {
      case 0: r = (alpha == 0.f) ? beta : alpha * x + beta; break;
      case 1: r = tanhf(fminf(fmaxf(x, -15.f), 15.f)); break;
      case 2: r = fmaxf(x, 0.f); break;
      case 3: r = geluf(x); break;
      case 4: r = 1.f / (1.f + expf(-fminf(fmaxf(x, -60.f), 60.f))); break;
      case 5: r = expf(x); break;
      case 6: r = logf(x); break;
      default: r = x * x; break;
    }
    S[oc + i] = acc ? S[oc + i] + r : r;
  }
}

extern "C" __global__ void dl03_smax(DL_ARGS) {
  const u32 ox = A(pc, 0), oy = A(pc, 1), cols = A(pc, 3);
  const float sc = Fb(A(pc, 4));
  DL_LOOP(r, A(pc, 12)) {
    const u32 b = r * cols;
    float mx = -3.0e38f;
    for (u32 c = 0; c < cols; ++c) mx = fmaxf(mx, sc * S[ox + b + c]);
    float s = 0.f;
    for (u32 c = 0; c < cols; ++c) s += expf(sc * S[ox + b + c] - mx);
    for (u32 c = 0; c < cols; ++c) S[oy + b + c] = expf(sc * S[ox + b + c] - mx) / s;
  }
}

extern "C" __global__ void dl04_smax_bwd(DL_ARGS) {
  const u32 oy = A(pc, 0), ody = A(pc, 1), odx = A(pc, 2), cols = A(pc, 4), acc = A(pc, 6);
  const float sc = Fb(A(pc, 5));
  DL_LOOP(r, A(pc, 12)) {
    const u32 b = r * cols;
    float dot = 0.f;
    for (u32 c = 0; c < cols; ++c) dot += S[ody + b + c] * S[oy + b + c];
    for (u32 c = 0; c < cols; ++c) {
      float v = sc * S[oy + b + c] * (S[ody + b + c] - dot);
      S[odx + b + c] = acc ? S[odx + b + c] + v : v;
    }
  }
}

extern "C" __global__ void dl05_ln(DL_ARGS) {
  const u32 ox = A(pc, 0), og = A(pc, 1), ob = A(pc, 2), oy = A(pc, 3), os = A(pc, 4), cols = A(pc, 6);
  DL_LOOP(r, A(pc, 12)) {
    const u32 b = r * cols;
    float mu = 0.f;
    for (u32 c = 0; c < cols; ++c) mu += S[ox + b + c];
    mu /= (float)cols;
    float v = 0.f;
    for (u32 c = 0; c < cols; ++c) { float d = S[ox + b + c] - mu; v += d * d; }
    v /= (float)cols;
    float rs = 1.f / sqrtf(v + 1.0e-5f);
    for (u32 c = 0; c < cols; ++c) S[oy + b + c] = (S[ox + b + c] - mu) * rs * S[og + c] + S[ob + c];
    S[os + 2 * r] = mu;
    S[os + 2 * r + 1] = rs;
  }
}

extern "C" __global__ void dl06_ln_bwd(DL_ARGS) {
  const u32 ox = A(pc, 0), og = A(pc, 1), ody = A(pc, 2), odx = A(pc, 3), os = A(pc, 4), cols = A(pc, 6), acc = A(pc, 7);
  DL_LOOP(r, A(pc, 12)) {
    const u32 b = r * cols;
    const float mu = S[os + 2 * r], rs = S[os + 2 * r + 1];
    float m1 = 0.f, m2 = 0.f;
    for (u32 c = 0; c < cols; ++c) {
      float xh = (S[ox + b + c] - mu) * rs, gg = S[ody + b + c] * S[og + c];
      m1 += gg; m2 += gg * xh;
    }
    m1 /= (float)cols; m2 /= (float)cols;
    for (u32 c = 0; c < cols; ++c) {
      float xh = (S[ox + b + c] - mu) * rs, gg = S[ody + b + c] * S[og + c];
      float v = rs * (gg - m1 - xh * m2);
      S[odx + b + c] = acc ? S[odx + b + c] + v : v;
    }
  }
}

extern "C" __global__ void dl07_ln_wgrad(DL_ARGS) {
  const u32 ox = A(pc, 0), ody = A(pc, 1), os = A(pc, 2), odg = A(pc, 3), odb = A(pc, 4), rows = A(pc, 5), cols = A(pc, 6);
  DL_LOOP(c, A(pc, 12)) {
    float sg = 0.f, sb = 0.f;
    for (u32 r = 0; r < rows; ++r) {
      float xh = (S[ox + r * cols + c] - S[os + 2 * r]) * S[os + 2 * r + 1];
      float dy = S[ody + r * cols + c];
      sg += dy * xh; sb += dy;
    }
    S[odg + c] += sg;
    S[odb + c] += sb;
  }
}

extern "C" __global__ void dl08_redrows(DL_ARGS) {
  const u32 oi = A(pc, 0), oo = A(pc, 1), rows = A(pc, 2), cols = A(pc, 3), acc = A(pc, 4);
  const float alpha = Fb(A(pc, 5));
  DL_LOOP(c, A(pc, 12)) {
    float s = 0.f;
    for (u32 r = 0; r < rows; ++r) s += S[oi + r * cols + c];
    S[oo + c] = acc ? S[oo + c] + alpha * s : alpha * s;
  }
}

extern "C" __global__ void dl09_xent(DL_ARGS) {
  const u32 ol = A(pc, 0), olab = A(pc, 1), odl = A(pc, 2), oloss = A(pc, 3), cols = A(pc, 5);
  const float sc = Fb(A(pc, 6));
  DL_LOOP(r, A(pc, 12)) {
    const u32 b = r * cols;
    const u32 lab = (u32)S[olab + r];
    float mx = -3.0e38f;
    for (u32 c = 0; c < cols; ++c) mx = fmaxf(mx, S[ol + b + c]);
    float s = 0.f;
    for (u32 c = 0; c < cols; ++c) s += expf(S[ol + b + c] - mx);
    S[oloss + r] = logf(s) - (S[ol + b + lab] - mx);
    for (u32 c = 0; c < cols; ++c) {
      float d = expf(S[ol + b + c] - mx) / s;
      if (c == lab) d -= 1.f;
      S[odl + b + c] = d * sc;
    }
  }
}

extern "C" __global__ void dl10_adamw(DL_ARGS) {
  const u32 ow = A(pc, 0), og = A(pc, 1), om = A(pc, 2), ov = A(pc, 3);
  const float lr = Fb(A(pc, 5)), b1 = Fb(A(pc, 6)), b2 = Fb(A(pc, 7)), eps = Fb(A(pc, 8)), wd = Fb(A(pc, 9)),
              bc1 = Fb(A(pc, 10)), bc2 = Fb(A(pc, 11));
  DL_LOOP(i, A(pc, 12)) {
    float g = S[og + i];
    float m = b1 * MF[om + i] + (1.f - b1) * g;
    float v = b2 * MF[ov + i] + (1.f - b2) * g * g;
    MF[om + i] = m;
    MF[ov + i] = v;
    float w = S[ow + i];
    S[ow + i] = w - lr * ((m * bc1) / (sqrtf(v * bc2) + eps) + wd * w);
  }
}

extern "C" __global__ void dl11_xfer(DL_ARGS) {
  const u32 mode = A(pc, 0), so = A(pc, 1), d_o = A(pc, 2);
  DL_LOOP(i, A(pc, 12)) {
    if (mode == 0) S[d_o + i] = __uint_as_float(st[so + i]);
    else if (mode == 1) OUT[d_o + i] = S[so + i];
    else S[d_o + i] = S[so + i];
  }
}
)GPUKERNEL";

inline const std::string &cuda_hip_dl_source() {
  static const std::string *s = new std::string(kCudaHipDlPart0);
  return *s;
}

inline constexpr const char *kDlKernelNames[12] = {
    "dl00_gemm", "dl01_bin", "dl02_un", "dl03_smax", "dl04_smax_bwd", "dl05_ln",
    "dl06_ln_bwd", "dl07_ln_wgrad", "dl08_redrows", "dl09_xent", "dl10_adamw", "dl11_xfer",
};

}  // namespace gpulite
