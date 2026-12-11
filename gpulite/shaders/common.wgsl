// Shared arena bindings, DirectoryUBO, PushConstants, IEEE-754 ds64 math, and Philox4x32-10 RNG.

struct DirectoryUBO {
  dims: vec4<u32>,       // B_batch, B_stride, n_nodes, nnz
  counts: vec4<u32>,     // H_cap, istep, n_emit, retain_traces
  flags: vec4<u32>,      // noise_active, compute_features, dt_bits, cfun_a_bits
  misc: vec4<u32>,       // cfun_b_bits, indptr_off, indices_off, runtime_zero
  st_off: vec4<u32>,     // weights_off, idelays_off, nsig_off, 0
  sim_off0: vec4<u32>,   // x_off, xi_off, c0_off, c1_off
  sim_off1: vec4<u32>,   // p_off, pkey_off, ring_off, feat_off
  mf_out_off: vec4<u32>, // mon_accum_off, mon_stag_off, feat_online_off, feat_bad_off
};

struct PushConstants {
  v0: vec4<u32>,
  v1: vec4<u32>,
  v2: vec4<u32>,
  v3: vec4<u32>, // v3.x = total_threads
};

@group(0) @binding(0) var<storage, read> static_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> sim_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> mf_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags_words: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> ubo: DirectoryUBO;
@group(0) @binding(6) var<uniform> pc: PushConstants;

const TVB_PI_F: f32 = 3.14159265358979323846;

fn st_f32(off: u32) -> f32 {
  return bitcast<f32>(static_words[off]);
}

fn sim_f32(off: u32) -> f32 {
  return bitcast<f32>(sim_words[off]);
}

fn sim_store_f32(off: u32, v: f32) {
  sim_words[off] = bitcast<u32>(v);
}

fn mf_f32(off: u32) -> f32 {
  return bitcast<f32>(mf_words[off]);
}

fn mf_store_f32(off: u32, v: f32) {
  mf_words[off] = bitcast<u32>(v);
}

fn out_store_f32(off: u32, v: f32) {
  out_words[off] = bitcast<u32>(v);
}

// IEEE-754 float32 checks (isnan/isinf removed from core WGSL)
fn f32_isnan(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

fn f32_isinf(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

fn f32_isfinite(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

fn f32_clamp_lo_nan_safe(v: f32, lo: f32) -> f32 {
  if (f32_isnan(v)) {
    return v;
  }
  return select(v, lo, v < lo);
}

// ---------------------------------------------------------------------------
// Dekker-Knuth double-float (ds64 = vec2<f32>(hi, lo)) guarded with runtime_zero
// ---------------------------------------------------------------------------

fn ds64_zero() -> vec2<f32> {
  return vec2<f32>(0.0, 0.0);
}

fn ds64_one() -> vec2<f32> {
  return vec2<f32>(1.0, 0.0);
}

fn ds64_two() -> vec2<f32> {
  return vec2<f32>(2.0, 0.0);
}

fn ds64_nan() -> vec2<f32> {
  return vec2<f32>(bitcast<f32>(0x7FC00000u | ubo.misc.w), 0.0);
}

fn ds64_pos_inf() -> vec2<f32> {
  return vec2<f32>(bitcast<f32>(0x7F800000u | ubo.misc.w), 0.0);
}

fn ds64_isnan(a: vec2<f32>) -> bool {
  return f32_isnan(a.x) || f32_isnan(a.y);
}

fn ds64_isinf(a: vec2<f32>) -> bool {
  return f32_isinf(a.x) || f32_isinf(a.y);
}

fn ds64_isfinite(a: vec2<f32>) -> bool {
  return f32_isfinite(a.x) && f32_isfinite(a.y);
}

fn ds64_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
  let z = bitcast<f32>(ubo.misc.w);
  let s = (a + b) + z;
  let e = b - ((s - a) + z);
  return vec2<f32>(s, e);
}

fn ds64_two_sum(a: f32, b: f32) -> vec2<f32> {
  let z = bitcast<f32>(ubo.misc.w);
  let s = (a + b) + z;
  let bb = (s - a) + z;
  let e = (a - ((s - bb) + z)) + (b - bb);
  return vec2<f32>(s, e);
}

fn ds64_two_prod(a: f32, b: f32) -> vec2<f32> {
  let z = bitcast<f32>(ubo.misc.w);
  let p = (a * b) + z;
  let e = fma(a, b, -p);
  return vec2<f32>(p, e);
}

fn ds64_from_f32(x: f32) -> vec2<f32> {
  return vec2<f32>(x, 0.0);
}

fn ds64_to_f32(x: vec2<f32>) -> f32 {
  return x.x + x.y;
}

fn ds64_from_u32(i: u32) -> vec2<f32> {
  let hi_u = i & ~0xFFu;
  let lo_u = i - hi_u;
  return ds64_quick_two_sum(f32(hi_u), f32(lo_u));
}

fn ds64_neg(a: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(-a.x, -a.y);
}

fn ds64_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  if (ds64_isnan(a) || ds64_isnan(b)) {
    return ds64_nan();
  }
  if (f32_isinf(a.x) || f32_isinf(b.x)) {
    return vec2<f32>(a.x + b.x, 0.0);
  }
  var s = ds64_two_sum(a.x, b.x);
  let t = ds64_two_sum(a.y, b.y);
  s.y += t.x;
  s = ds64_quick_two_sum(s.x, s.y);
  s.y += t.y;
  return ds64_quick_two_sum(s.x, s.y);
}

fn ds64_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return ds64_add(a, vec2<f32>(-b.x, -b.y));
}

fn ds64_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  if (ds64_isnan(a) || ds64_isnan(b)) {
    return ds64_nan();
  }
  if (f32_isinf(a.x) || f32_isinf(b.x) || a.x == 0.0 || b.x == 0.0) {
    return vec2<f32>(a.x * b.x, 0.0);
  }
  var p = ds64_two_prod(a.x, b.x);
  p.y += a.x * b.y + a.y * b.x;
  return ds64_quick_two_sum(p.x, p.y);
}

fn ds64_sq(a: vec2<f32>) -> vec2<f32> {
  return ds64_mul(a, a);
}

fn ds64_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  if (ds64_isnan(a) || ds64_isnan(b)) {
    return ds64_nan();
  }
  if (b.x == 0.0 || f32_isinf(a.x) || f32_isinf(b.x)) {
    return vec2<f32>(a.x / b.x, 0.0);
  }
  let q1 = a.x / b.x;
  var r = ds64_sub(a, ds64_mul(vec2<f32>(q1, 0.0), b));
  let q2 = r.x / b.x;
  r = ds64_sub(r, ds64_mul(vec2<f32>(q2, 0.0), b));
  let q3 = r.x / b.x;
  let out_v = ds64_quick_two_sum(q1, q2);
  return ds64_add(out_v, vec2<f32>(q3, 0.0));
}

fn ds64_fma(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec2<f32> {
  return ds64_add(ds64_mul(a, b), c);
}

fn ds64_sqrt(a: vec2<f32>) -> vec2<f32> {
  if (ds64_isnan(a)) {
    return ds64_nan();
  }
  if (a.x <= 0.0) {
    return vec2<f32>(sqrt(a.x), 0.0);
  }
  if (f32_isinf(a.x)) {
    return a;
  }
  let x0 = 1.0 / sqrt(a.x);
  let r0 = a.x * x0;
  let r2 = ds64_sub(a, ds64_two_prod(r0, r0));
  let cor = vec2<f32>(0.5 * r2.x * x0, 0.0);
  return ds64_add(vec2<f32>(r0, 0.0), cor);
}

fn ds64_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
  if (ds64_isnan(a) || ds64_isnan(b)) {
    return false;
  }
  return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}

fn ds64_le(a: vec2<f32>, b: vec2<f32>) -> bool {
  if (ds64_isnan(a) || ds64_isnan(b)) {
    return false;
  }
  return (a.x < b.x) || (a.x == b.x && a.y <= b.y);
}

fn ds64_gt(a: vec2<f32>, b: vec2<f32>) -> bool {
  return ds64_lt(b, a);
}

fn ds64_ge(a: vec2<f32>, b: vec2<f32>) -> bool {
  return ds64_le(b, a);
}

fn ds64_ne(a: vec2<f32>, b: vec2<f32>) -> bool {
  return (a.x != b.x) || (a.y != b.y);
}

fn ds64_abs(a: vec2<f32>) -> vec2<f32> {
  return select(a, vec2<f32>(-a.x, -a.y), a.x < 0.0);
}

fn ds64_frexp(a: vec2<f32>) -> vec3<f32> {
  // Returns vec3(fract_hi, fract_lo, f32(exp))
  if (!ds64_isfinite(a) || a.x == 0.0) {
    return vec3<f32>(a.x, a.y, 0.0);
  }
  let fr = frexp(a.x);
  var e0 = fr.exp;
  let mhi = fr.fract;
  let s1 = clamp(-e0, -126, 127);
  let mlo = ldexp(ldexp(a.y, s1), (-e0) - s1);
  var m = ds64_quick_two_sum(mhi, mlo);
  let am = ds64_abs(m);
  if (ds64_ge(am, ds64_one())) {
    m *= 0.5;
    e0 += 1;
  } else if (ds64_ne(m, ds64_zero()) && ds64_lt(am, vec2<f32>(0.5, 0.0))) {
    m *= 2.0;
    e0 -= 1;
  }
  return vec3<f32>(m.x, m.y, f32(e0));
}

fn ds64_to_f64_bits(a_in: vec2<f32>) -> vec2<u32> {
  if (ds64_isnan(a_in)) {
    return vec2<u32>(0u, 0x7FF80000u);
  }
  if (ds64_isinf(a_in)) {
    let sb = select(0u, 0x80000000u, a_in.x < 0.0);
    return vec2<u32>(0u, 0x7FF00000u | sb);
  }
  let a = ds64_quick_two_sum(a_in.x, a_in.y);
  if (a.x == 0.0 && a.y == 0.0) {
    let sb = bitcast<u32>(a_in.x) & 0x80000000u;
    return vec2<u32>(0u, sb);
  }
  let sb = select(0u, 1u, a.x < 0.0);
  let p = select(a, vec2<f32>(-a.x, -a.y), sb != 0u);
  let fm = ds64_frexp(p);
  var m = vec2<f32>(fm.x, fm.y) * 2.0;
  var e = i32(fm.z) - 1;
  if (ds64_ge(m, ds64_two())) {
    m *= 0.5;
    e += 1;
  } else if (ds64_lt(m, ds64_one())) {
    m *= 2.0;
    e -= 1;
  }
  var frac = ds64_sub(m, ds64_one());
  if (ds64_lt(frac, ds64_zero())) {
    frac = ds64_zero();
  }
  let q20_f = floor(clamp(ldexp(frac.x + frac.y, 20), 0.0, 1048575.0));
  var frac_hi = u32(q20_f);
  let rem = ds64_sub(frac, vec2<f32>(ldexp(q20_f, -20), 0.0));
  var lo_f = round(ldexp(rem.x + rem.y, 52));
  if (lo_f < 0.0) {
    lo_f += 4294967296.0;
    if (frac_hi > 0u) {
      frac_hi -= 1u;
    } else {
      frac_hi = 0xFFFFFu;
      e -= 1;
    }
  }
  if (lo_f >= 4294967296.0) {
    lo_f -= 4294967296.0;
    frac_hi += 1u;
    if (frac_hi > 0xFFFFFu) {
      frac_hi = 0u;
      e += 1;
    }
  }
  let frac_lo = u32(clamp(lo_f, 0.0, 4294967295.0));
  let exp64 = e + 1023;
  if (exp64 >= 2047) {
    return vec2<u32>(0u, 0x7FF00000u | (sb << 31u));
  }
  if (exp64 <= 0) {
    return vec2<u32>(0u, sb << 31u);
  }
  return vec2<u32>(frac_lo, (sb << 31u) | (u32(exp64) << 20u) | frac_hi);
}

fn mf_ds64(off: u32) -> vec2<f32> {
  return vec2<f32>(bitcast<f32>(mf_words[off]), bitcast<f32>(mf_words[off + 1u]));
}

fn mf_store_ds64(off: u32, v: vec2<f32>) {
  mf_words[off] = bitcast<u32>(v.x);
  mf_words[off + 1u] = bitcast<u32>(v.y);
}

fn out_store_f64_bits(off: u32, v: vec2<f32>) {
  let b = ds64_to_f64_bits(v);
  out_words[off] = b.x;
  out_words[off + 1u] = b.y;
}

// ---------------------------------------------------------------------------
// Philox4x32-10 PRNG (32-bit exact via 16-bit split umul)
// ---------------------------------------------------------------------------

fn umul_extended_u32(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xFFFFu;
  let a1 = a >> 16u;
  let b0 = b & 0xFFFFu;
  let b1 = b >> 16u;
  let p00 = a0 * b0;
  let p01 = a0 * b1;
  let p10 = a1 * b0;
  let p11 = a1 * b1;
  let mid0 = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
  let lo = (p00 & 0xFFFFu) | ((mid0 & 0xFFFFu) << 16u);
  let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid0 >> 16u);
  return vec2<u32>(lo, hi);
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
  let W0 = 0x9E3779B9u;
  let W1 = 0xBB67AE85u;
  let M0 = 0xD2511F53u;
  let M1 = 0xCD9E8D57u;
  var ctr = ctr_in;
  var key = key_in;
  for (var r: i32 = 0; r < 10; r += 1) {
    let p0 = umul_extended_u32(M0, ctr.x);
    let p1 = umul_extended_u32(M1, ctr.z);
    ctr = vec4<u32>(p1.y ^ ctr.y ^ key.x, p1.x, p0.y ^ ctr.w ^ key.y, p0.x);
    if (r < 9) {
      key.x += W0;
      key.y += W1;
    }
  }
  return ctr;
}

fn rng_u32_to_uniform01_f32(x: u32) -> f32 {
  let xh = f32(x >> 16u);
  let xl = f32(x & 0xFFFFu) + 1.0;
  return xh * (1.0 / 65536.0) + xl * (1.0 / 4294967296.0);
}

fn philox4x32_normal_1_f32(ctr: vec4<u32>, key: vec2<u32>, lane: u32) -> f32 {
  let r = philox4x32_10(ctr, key);
  let a = select(r.x, r.z, (lane & 2u) != 0u);
  let b = select(r.y, r.w, (lane & 2u) != 0u);
  let u1 = rng_u32_to_uniform01_f32(a);
  let u2 = rng_u32_to_uniform01_f32(b);
  let rad = sqrt(-2.0 * log(u1));
  let theta = 6.28318530717958647692 * u2;
  return select(rad * cos(theta), rad * sin(theta), (lane & 1u) != 0u);
}
