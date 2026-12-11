#pragma once
// Auto-generated from gpulite/shaders/*.wgsl by tools/compile_shaders.py.
// Do not edit by hand.

namespace gpulite {

inline constexpr const char *kMetalShaderMsl_0 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct DirectoryUBO {
    metal::uint4 dims;
    metal::uint4 counts;
    metal::uint4 flags;
    metal::uint4 misc;
    metal::uint4 st_off;
    metal::uint4 sim_off0_;
    metal::uint4 sim_off1_;
    metal::uint4 mf_out_off;
};
struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
struct _frexp_result_f32_ {
    float fract;
    int exp;
};

_frexp_result_f32_ naga_frexp(float arg) {
    int other;
    float fract = metal::frexp(arg, other);
    return _frexp_result_f32_{ fract, other };
}
constant float TVB_PI_F = 3.1415927;

float sim_f32_(
    uint off,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[off];
    return as_type<float>(_e3);
}

void sim_store_f32_(
    uint off_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[off_1] = as_type<uint>(v);
    return;
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 num_wg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant DirectoryUBO& ubo [[buffer(5)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint tid = {};
    uint B_batch = ubo.dims.x;
    uint B_stride = ubo.dims.y;
    uint n_nodes = ubo.dims.z;
    uint H_cap = ubo.counts.x;
    uint x_off = ubo.sim_off0_.x;
    uint ring_off = ubo.sim_off1_.z;
    uint total = pc.v3_.x;
    uint step_g = num_wg.x * 64u;
    tid = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e52 = tid;
            tid = _e52 + step_g;
        }
        loop_init = false;
        uint _e35 = tid;
        if (_e35 < total) {
        } else {
            break;
        }
        {
            uint _e37 = tid;
            uint row = naga_mod(_e37, B_batch);
            uint _e39 = tid;
            uint rem = naga_div(_e39, B_batch);
            uint node = naga_mod(rem, n_nodes);
            uint slot = naga_div(rem, n_nodes);
            float _e46 = sim_f32_((x_off + (node * B_stride)) + row, sim_words, _buffer_sizes);
            sim_store_f32_((ring_off + (((slot * n_nodes) + node) * B_stride)) + row, _e46, sim_words, _buffer_sizes);
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalShaderMsl_1 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
};

struct DirectoryUBO {
    metal::uint4 dims;
    metal::uint4 counts;
    metal::uint4 flags;
    metal::uint4 misc;
    metal::uint4 st_off;
    metal::uint4 sim_off0_;
    metal::uint4 sim_off1_;
    metal::uint4 mf_out_off;
};
struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
struct _frexp_result_f32_ {
    float fract;
    int exp;
};

_frexp_result_f32_ naga_frexp(float arg) {
    int other;
    float fract = metal::frexp(arg, other);
    return _frexp_result_f32_{ fract, other };
}
constant float TVB_PI_F = 3.1415927;

float st_f32_(
    uint off,
    device type_2 const& static_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = static_words[off];
    return as_type<float>(_e3);
}

float sim_f32_(
    uint off_1,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[off_1];
    return as_type<float>(_e3);
}

void sim_store_f32_(
    uint off_2,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[off_2] = as_type<uint>(v);
    return;
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 num_wg [[threadgroups_per_grid]]
, device type_2 const& static_words [[buffer(0)]]
, device type_2& sim_words [[buffer(1)]]
, constant DirectoryUBO& ubo [[buffer(5)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint tid = {};
    float cx0_ = {};
    float cx1_ = {};
    uint nz = {};
    uint B_batch = ubo.dims.x;
    uint B_stride = ubo.dims.y;
    uint n_nodes = ubo.dims.z;
    uint H_cap = ubo.counts.x;
    uint Hm1_ = H_cap - 1u;
    uint _e23 = ubo.flags.w;
    float cfun_a = as_type<float>(_e23);
    uint _e28 = ubo.misc.x;
    float cfun_b = as_type<float>(_e28);
    uint indptr_off = ubo.misc.y;
    uint indices_off = ubo.misc.z;
    uint weights_off = ubo.st_off.x;
    uint idelays_off = ubo.st_off.y;
    uint c0_off = ubo.sim_off0_.z;
    uint c1_off = ubo.sim_off0_.w;
    uint p_off = ubo.sim_off1_.x;
    uint ring_off = ubo.sim_off1_.z;
    uint slot_base = pc.v0_.x;
    uint _e69 = pc.v0_.y;
    bool two_step = _e69 != 0u;
    uint total = pc.v3_.x;
    uint step_g = num_wg.x * 64u;
    tid = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e163 = tid;
            tid = _e163 + step_g;
        }
        loop_init = false;
        uint _e81 = tid;
        if (_e81 < total) {
        } else {
            break;
        }
        {
            uint _e83 = tid;
            uint row = naga_mod(_e83, B_batch);
            uint _e85 = tid;
            uint node = naga_div(_e85, B_batch);
            uint i0_ = static_words[indptr_off + node];
            uint i1_ = static_words[(indptr_off + node) + 1u];
            cx0_ = 0.0;
            cx1_ = 0.0;
            nz = i0_;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e140 = nz;
                    nz = _e140 + 1u;
                }
                loop_init_1 = false;
                uint _e102 = nz;
                if (_e102 < i1_) {
                } else {
                    break;
                }
                {
                    uint _e105 = nz;
                    uint src_node = static_words[indices_off + _e105];
                    uint _e109 = nz;
                    float _e111 = st_f32_(weights_off + _e109, static_words, _buffer_sizes);
                    uint _e113 = nz;
                    uint d = static_words[idelays_off + _e113];
                    uint s0_ = (slot_base - d) & Hm1_;
                    float _e124 = sim_f32_((ring_off + (((s0_ * n_nodes) + src_node) * B_stride)) + row, sim_words, _buffer_sizes);
                    float _e125 = cx0_;
                    cx0_ = _e125 + (_e111 * _e124);
                    if (two_step) {
                        uint s1_ = (s0_ + 1u) & Hm1_;
                        float _e136 = sim_f32_((ring_off + (((s1_ * n_nodes) + src_node) * B_stride)) + row, sim_words, _buffer_sizes);
                        float _e137 = cx1_;
                        cx1_ = _e137 + (_e111 * _e136);
                    }
                }
            }
            float _e148 = sim_f32_((p_off + ((7u * n_nodes) * B_stride)) + row, sim_words, _buffer_sizes);
            float _e152 = cx0_;
            sim_store_f32_((c0_off + (node * B_stride)) + row, _e148 * ((cfun_a * _e152) + cfun_b), sim_words, _buffer_sizes);
            if (two_step) {
                float _e159 = cx1_;
                sim_store_f32_((c1_off + (node * B_stride)) + row, _e148 * ((cfun_a * _e159) + cfun_b), sim_words, _buffer_sizes);
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalShaderMsl_2 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
};

struct DirectoryUBO {
    metal::uint4 dims;
    metal::uint4 counts;
    metal::uint4 flags;
    metal::uint4 misc;
    metal::uint4 st_off;
    metal::uint4 sim_off0_;
    metal::uint4 sim_off1_;
    metal::uint4 mf_out_off;
};
struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
typedef metal::atomic_uint type_4[1];
struct _frexp_result_f32_ {
    float fract;
    int exp;
};

_frexp_result_f32_ naga_frexp(float arg) {
    int other;
    float fract = metal::frexp(arg, other);
    return _frexp_result_f32_{ fract, other };
}
constant float TVB_PI_F = 3.1415927;

float st_f32_(
    uint off,
    device type_2 const& static_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = static_words[off];
    return as_type<float>(_e3);
}

float sim_f32_(
    uint off_1,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[off_1];
    return as_type<float>(_e3);
}

void sim_store_f32_(
    uint off_2,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[off_2] = as_type<uint>(v);
    return;
}

bool f32_isnan(
    float x
) {
    return (as_type<uint>(x) & 2147483647u) > 2139095040u;
}

bool f32_isfinite(
    float x_1
) {
    return (as_type<uint>(x_1) & 2139095040u) != 2139095040u;
}

float f32_clamp_lo_nan_safe(
    float v_1,
    float lo
) {
    bool _e2 = f32_isnan(v_1);
    if (_e2) {
        return v_1;
    }
    return (v_1 < lo) ? lo : v_1;
}

metal::uint2 umul_extended_u32_(
    uint a,
    uint b
) {
    uint a0_ = a & 65535u;
    uint a1_ = a >> 16u;
    uint b0_ = b & 65535u;
    uint b1_ = b >> 16u;
    uint p00_ = a0_ * b0_;
    uint p01_ = a0_ * b1_;
    uint p10_ = a1_ * b0_;
    uint p11_ = a1_ * b1_;
    uint mid0_ = ((p00_ >> 16u) + (p01_ & 65535u)) + (p10_ & 65535u);
    uint lo_1 = (p00_ & 65535u) | ((mid0_ & 65535u) << 16u);
    uint hi = ((p11_ + (p01_ >> 16u)) + (p10_ >> 16u)) + (mid0_ >> 16u);
    return metal::uint2(lo_1, hi);
}

metal::uint4 philox4x32_10_(
    metal::uint4 ctr_in,
    metal::uint2 key_in
) {
    metal::uint4 ctr = {};
    metal::uint2 key = {};
    int r = 0;
    ctr = ctr_in;
    key = key_in;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            int _e45 = r;
            r = as_type<int>(as_type<uint>(_e45) + as_type<uint>(1));
        }
        loop_init = false;
        int _e10 = r;
        if (_e10 < 10) {
        } else {
            break;
        }
        {
            uint _e14 = ctr.x;
            metal::uint2 _e15 = umul_extended_u32_(3528531795u, _e14);
            uint _e17 = ctr.z;
            metal::uint2 _e18 = umul_extended_u32_(3449720151u, _e17);
            uint _e21 = ctr.y;
            uint _e24 = key.x;
            uint _e29 = ctr.w;
            uint _e32 = key.y;
            ctr = metal::uint4((_e18.y ^ _e21) ^ _e24, _e18.x, (_e15.y ^ _e29) ^ _e32, _e15.x);
            int _e36 = r;
            if (_e36 < 9) {
                uint _e40 = key.x;
                key.x = _e40 + 2654435769u;
                uint _e43 = key.y;
                key.y = _e43 + 3144134277u;
            }
        }
    }
    metal::uint4 _e48 = ctr;
    return _e48;
}

float rng_u32_to_uniform01_f32_(
    uint x_2
) {
    float xh = static_cast<float>(x_2 >> 16u);
    float xl = static_cast<float>(x_2 & 65535u) + 1.0;
    return (xh * 0.000015258789) + (xl * 0.00000000023283064);
}

float philox4x32_normal_1_f32_(
    metal::uint4 ctr_1,
    metal::uint2 key_1,
    uint lane
) {
    metal::uint4 _e3 = philox4x32_10_(ctr_1, key_1);
    uint a_1 = ((lane & 2u) != 0u) ? _e3.z : _e3.x;
    uint b_1 = ((lane & 2u) != 0u) ? _e3.w : _e3.y;
    float _e18 = rng_u32_to_uniform01_f32_(a_1);
    float _e19 = rng_u32_to_uniform01_f32_(b_1);
    float rad = metal::sqrt(-2.0 * metal::log(_e18));
    float theta = 6.2831855 * _e19;
    return ((lane & 1u) != 0u) ? (rad * metal::sin(theta)) : (rad * metal::cos(theta));
}

metal::float2 eval_mpr(
    float tau,
    float I,
    float Delta,
    float J,
    float eta,
    float cr,
    float r_1,
    float V,
    float c0_
) {
    float inv_tau = 1.0 / tau;
    float pi_tau_r = (TVB_PI_F * tau) * r_1;
    float dr = inv_tau * ((Delta / (tau * TVB_PI_F)) + ((2.0 * r_1) * V));
    float dV = inv_tau * ((((((V * V) - (pi_tau_r * pi_tau_r)) + eta) + ((J * tau) * r_1)) + I) + (cr * c0_));
    return metal::float2(dr, dV);
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 num_wg [[threadgroups_per_grid]]
, device type_2 const& static_words [[buffer(0)]]
, device type_2& sim_words [[buffer(1)]]
, device type_4& flags_words [[buffer(4)]]
, constant DirectoryUBO& ubo [[buffer(5)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    float g0_ = 0.0;
    float g1_ = 0.0;
    uint tid = {};
    float xr = {};
    float xV = {};
    metal::uint2 pkey = {};
    uint sub = {};
    bool local = {};
    bool local_1 = {};
    float nzr = {};
    float nzV = {};
    bool local_2 = {};
    bool local_3 = {};
    bool local_4 = {};
    uint B_batch = ubo.dims.x;
    uint B_stride = ubo.dims.y;
    uint n_nodes = ubo.dims.z;
    uint H_cap = ubo.counts.x;
    uint Hm1_ = H_cap - 1u;
    uint _e23 = ubo.flags.x;
    bool noise_active = _e23 != 0u;
    uint _e29 = ubo.flags.z;
    float dt = as_type<float>(_e29);
    float dt_half = 0.5 * dt;
    uint nsig_off = ubo.st_off.z;
    uint x_off = ubo.sim_off0_.x;
    uint xi_off = ubo.sim_off0_.y;
    uint c0_off = ubo.sim_off0_.z;
    uint c1_off = ubo.sim_off0_.w;
    uint p_off = ubo.sim_off1_.x;
    uint pkey_off = ubo.sim_off1_.y;
    uint ring_off = ubo.sim_off1_.z;
    uint n_sub = pc.v0_.x;
    uint ring_slot0_ = pc.v0_.y;
    uint _e76 = pc.v0_.z;
    bool write_mid_xi = _e76 != 0u;
    uint _e82 = pc.v0_.w;
    bool use_c1_for_single = _e82 != 0u;
    uint step0_lo = pc.v1_.x;
    uint step0_hi = pc.v1_.y;
    if (noise_active) {
        float sqrt_dt = metal::sqrt(dt);
        float _e100 = st_f32_(nsig_off + 0u, static_words, _buffer_sizes);
        g0_ = metal::sqrt(2.0 * _e100) * sqrt_dt;
        float _e107 = st_f32_(nsig_off + 1u, static_words, _buffer_sizes);
        g1_ = metal::sqrt(2.0 * _e107) * sqrt_dt;
    }
    uint sv_stride = n_nodes * B_stride;
    uint total = pc.v3_.x;
    uint step_g = num_wg.x * 64u;
    tid = gid.x;
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e319 = tid;
            tid = _e319 + step_g;
        }
        loop_init_1 = false;
        uint _e122 = tid;
        if (_e122 < total) {
        } else {
            break;
        }
        {
            uint _e124 = tid;
            uint row = naga_mod(_e124, B_batch);
            uint _e126 = tid;
            uint e0_ = naga_div(_e126, B_batch);
            uint pk = (p_off + ((e0_ * 7u) * B_stride)) + row;
            float _e136 = sim_f32_(pk + (0u * B_stride), sim_words, _buffer_sizes);
            float _e140 = sim_f32_(pk + (1u * B_stride), sim_words, _buffer_sizes);
            float _e144 = sim_f32_(pk + (2u * B_stride), sim_words, _buffer_sizes);
            float _e148 = sim_f32_(pk + (3u * B_stride), sim_words, _buffer_sizes);
            float _e152 = sim_f32_(pk + (4u * B_stride), sim_words, _buffer_sizes);
            float _e156 = sim_f32_(pk + (5u * B_stride), sim_words, _buffer_sizes);
            uint nb = (e0_ * B_stride) + row;
            float _e160 = sim_f32_(x_off + nb, sim_words, _buffer_sizes);
            xr = _e160;
            float _e164 = sim_f32_((x_off + sv_stride) + nb, sim_words, _buffer_sizes);
            xV = _e164;
            pkey = metal::uint2(0u, 0u);
            if (noise_active) {
                uint _e173 = sim_words[pkey_off + row];
                uint _e178 = sim_words[(pkey_off + B_stride) + row];
                pkey = metal::uint2(_e173, _e178);
            }
            sub = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e311 = sub;
                    sub = _e311 + 1u;
                }
                loop_init_2 = false;
                uint _e182 = sub;
                if (_e182 < n_sub) {
                } else {
                    break;
                }
                {
                    uint _e184 = sub;
                    if (!((_e184 == 1u))) {
                        if (n_sub == 1u) {
                            local_1 = use_c1_for_single;
                        } else {
                            local_1 = false;
                        }
                        bool _e195 = local_1;
                        local = _e195;
                    } else {
                        local = true;
                    }
                    bool use_c1_ = local;
                    float _e200 = sim_f32_((use_c1_ ? c1_off : c0_off) + nb, sim_words, _buffer_sizes);
                    nzr = 0.0;
                    nzV = 0.0;
                    if (noise_active) {
                        uint _e205 = sub;
                        uint slo = step0_lo + _e205;
                        uint shi = step0_hi + ((slo < step0_lo) ? 1u : 0u);
                        uint e1_ = n_nodes + e0_;
                        float _e213 = g0_;
                        metal::uint2 _e218 = pkey;
                        float _e221 = philox4x32_normal_1_f32_(metal::uint4(slo, shi, e0_ >> 2u, 0u), _e218, e0_ & 3u);
                        nzr = _e213 * _e221;
                        float _e223 = g1_;
                        metal::uint2 _e228 = pkey;
                        float _e231 = philox4x32_normal_1_f32_(metal::uint4(slo, shi, e1_ >> 2u, 0u), _e228, e1_ & 3u);
                        nzV = _e223 * _e231;
                    }
                    float _e233 = xr;
                    float _e234 = xV;
                    metal::float2 _e235 = eval_mpr(_e136, _e140, _e144, _e148, _e152, _e156, _e233, _e234, _e200);
                    float _e236 = xr;
                    float _e240 = nzr;
                    float _e243 = f32_clamp_lo_nan_safe((_e236 + (dt * _e235.x)) + _e240, 0.0);
                    float _e244 = xV;
                    float _e248 = nzV;
                    float eV = (_e244 + (dt * _e235.y)) + _e248;
                    metal::float2 _e250 = eval_mpr(_e136, _e140, _e144, _e148, _e152, _e156, _e243, eV, _e200);
                    float _e251 = xr;
                    float _e257 = nzr;
                    float _e260 = f32_clamp_lo_nan_safe((_e251 + (dt_half * (_e235.x + _e250.x))) + _e257, 0.0);
                    xr = _e260;
                    float _e261 = xV;
                    float _e267 = nzV;
                    xV = (_e261 + (dt_half * (_e235.y + _e250.y))) + _e267;
                    float _e269 = xr;
                    bool _e270 = f32_isfinite(_e269);
                    if (!(!(_e270))) {
                        float _e275 = xV;
                        bool _e276 = f32_isfinite(_e275);
                        local_2 = !(_e276);
                    } else {
                        local_2 = true;
                    }
                    bool _e279 = local_2;
                    if (_e279) {
                        uint _e283 = metal::atomic_fetch_or_explicit(&flags_words[row], 1u, metal::memory_order_relaxed);
                    }
                    uint _e284 = sub;
                    uint rslot = (ring_slot0_ + _e284) & Hm1_;
                    float _e292 = xr;
                    sim_store_f32_((ring_off + (((rslot * n_nodes) + e0_) * B_stride)) + row, _e292, sim_words, _buffer_sizes);
                    if (n_sub == 2u) {
                        uint _e297 = sub;
                        local_3 = _e297 == 0u;
                    } else {
                        local_3 = false;
                    }
                    bool _e301 = local_3;
                    if (_e301) {
                        local_4 = write_mid_xi;
                    } else {
                        local_4 = false;
                    }
                    bool _e305 = local_4;
                    if (_e305) {
                        float _e307 = xr;
                        sim_store_f32_(xi_off + nb, _e307, sim_words, _buffer_sizes);
                        float _e310 = xV;
                        sim_store_f32_((xi_off + sv_stride) + nb, _e310, sim_words, _buffer_sizes);
                    }
                }
            }
            float _e315 = xr;
            sim_store_f32_(x_off + nb, _e315, sim_words, _buffer_sizes);
            float _e318 = xV;
            sim_store_f32_((x_off + sv_stride) + nb, _e318, sim_words, _buffer_sizes);
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalShaderMsl_3 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
};

struct DirectoryUBO {
    metal::uint4 dims;
    metal::uint4 counts;
    metal::uint4 flags;
    metal::uint4 misc;
    metal::uint4 st_off;
    metal::uint4 sim_off0_;
    metal::uint4 sim_off1_;
    metal::uint4 mf_out_off;
};
struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
struct _frexp_result_f32_ {
    float fract;
    int exp;
};

_frexp_result_f32_ naga_frexp(float arg) {
    int other;
    float fract = metal::frexp(arg, other);
    return _frexp_result_f32_{ fract, other };
}
constant float TVB_PI_F = 3.1415927;

float sim_f32_(
    uint off,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[off];
    return as_type<float>(_e3);
}

void mf_store_f32_(
    uint off_1,
    float v,
    device type_2& mf_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    mf_words[off_1] = as_type<uint>(v);
    return;
}

void out_store_f32_(
    uint off_2,
    float v_1,
    device type_2& out_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    out_words[off_2] = as_type<uint>(v_1);
    return;
}

bool f32_isnan(
    float x
) {
    return (as_type<uint>(x) & 2147483647u) > 2139095040u;
}

bool f32_isinf(
    float x_1
) {
    return (as_type<uint>(x_1) & 2147483647u) == 2139095040u;
}

metal::float2 ds64_zero(
) {
    return metal::float2(0.0, 0.0);
}

metal::float2 ds64_one(
) {
    return metal::float2(1.0, 0.0);
}

metal::float2 ds64_nan(
    constant DirectoryUBO& ubo
) {
    uint _e4 = ubo.misc.w;
    return metal::float2(as_type<float>(2143289344u | _e4), 0.0);
}

bool ds64_isnan(
    metal::float2 a
) {
    bool local_1 = {};
    bool _e2 = f32_isnan(a.x);
    if (!(_e2)) {
        bool _e7 = f32_isnan(a.y);
        local_1 = _e7;
    } else {
        local_1 = true;
    }
    bool _e9 = local_1;
    return _e9;
}

metal::float2 ds64_quick_two_sum(
    float a_1,
    float b,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z = as_type<float>(_e5);
    float s_1 = (a_1 + b) + z;
    float e = b - ((s_1 - a_1) + z);
    return metal::float2(s_1, e);
}

metal::float2 ds64_two_sum(
    float a_2,
    float b_1,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z_1 = as_type<float>(_e5);
    float s_2 = (a_2 + b_1) + z_1;
    float bb = (s_2 - a_2) + z_1;
    float e_1 = (a_2 - ((s_2 - bb) + z_1)) + (b_1 - bb);
    return metal::float2(s_2, e_1);
}

metal::float2 ds64_two_prod(
    float a_3,
    float b_2,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z_2 = as_type<float>(_e5);
    float p_1 = (a_3 * b_2) + z_2;
    float e_2 = metal::fma(a_3, b_2, -(p_1));
    return metal::float2(p_1, e_2);
}

metal::float2 ds64_from_f32_(
    float x_2
) {
    return metal::float2(x_2, 0.0);
}

float ds64_to_f32_(
    metal::float2 x_3
) {
    return x_3.x + x_3.y;
}

metal::float2 ds64_from_u32_(
    uint i,
    constant DirectoryUBO& ubo
) {
    uint hi_u = i & 4294967040u;
    uint lo_u = i - hi_u;
    metal::float2 _e6 = ds64_quick_two_sum(static_cast<float>(hi_u), static_cast<float>(lo_u), ubo);
    return _e6;
}

metal::float2 ds64_add(
    metal::float2 a_4,
    metal::float2 b_3,
    constant DirectoryUBO& ubo
) {
    bool local_2 = {};
    bool local_3 = {};
    metal::float2 s = {};
    bool _e2 = ds64_isnan(a_4);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_3);
        local_2 = _e6;
    } else {
        local_2 = true;
    }
    bool _e8 = local_2;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    bool _e11 = f32_isinf(a_4.x);
    if (!(_e11)) {
        bool _e16 = f32_isinf(b_3.x);
        local_3 = _e16;
    } else {
        local_3 = true;
    }
    bool _e18 = local_3;
    if (_e18) {
        return metal::float2(a_4.x + b_3.x, 0.0);
    }
    metal::float2 _e26 = ds64_two_sum(a_4.x, b_3.x, ubo);
    s = _e26;
    metal::float2 _e30 = ds64_two_sum(a_4.y, b_3.y, ubo);
    float _e32 = s.y;
    s.y = _e32 + _e30.x;
    float _e36 = s.x;
    float _e38 = s.y;
    metal::float2 _e39 = ds64_quick_two_sum(_e36, _e38, ubo);
    s = _e39;
    float _e41 = s.y;
    s.y = _e41 + _e30.y;
    float _e45 = s.x;
    float _e47 = s.y;
    metal::float2 _e48 = ds64_quick_two_sum(_e45, _e47, ubo);
    return _e48;
}

metal::float2 ds64_sub(
    metal::float2 a_5,
    metal::float2 b_4,
    constant DirectoryUBO& ubo
) {
    metal::float2 _e7 = ds64_add(a_5, metal::float2(-(b_4.x), -(b_4.y)), ubo);
    return _e7;
}

metal::float2 ds64_mul(
    metal::float2 a_6,
    metal::float2 b_5,
    constant DirectoryUBO& ubo
) {
    bool local_4 = {};
    bool local_5 = {};
    bool local_6 = {};
    bool local_7 = {};
    metal::float2 p = {};
    bool _e2 = ds64_isnan(a_6);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_5);
        local_4 = _e6;
    } else {
        local_4 = true;
    }
    bool _e8 = local_4;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    bool _e11 = f32_isinf(a_6.x);
    if (!(_e11)) {
        bool _e16 = f32_isinf(b_5.x);
        local_5 = _e16;
    } else {
        local_5 = true;
    }
    bool _e18 = local_5;
    if (!(_e18)) {
        local_6 = a_6.x == 0.0;
    } else {
        local_6 = true;
    }
    bool _e26 = local_6;
    if (!(_e26)) {
        local_7 = b_5.x == 0.0;
    } else {
        local_7 = true;
    }
    bool _e34 = local_7;
    if (_e34) {
        return metal::float2(a_6.x * b_5.x, 0.0);
    }
    metal::float2 _e42 = ds64_two_prod(a_6.x, b_5.x, ubo);
    p = _e42;
    float _e45 = p.y;
    p.y = _e45 + ((a_6.x * b_5.y) + (a_6.y * b_5.x));
    float _e55 = p.x;
    float _e57 = p.y;
    metal::float2 _e58 = ds64_quick_two_sum(_e55, _e57, ubo);
    return _e58;
}

metal::float2 ds64_div(
    metal::float2 a_7,
    metal::float2 b_6,
    constant DirectoryUBO& ubo
) {
    bool local_8 = {};
    bool local_9 = {};
    bool local_10 = {};
    metal::float2 r = {};
    bool _e2 = ds64_isnan(a_7);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_6);
        local_8 = _e6;
    } else {
        local_8 = true;
    }
    bool _e8 = local_8;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    if (!((b_6.x == 0.0))) {
        bool _e17 = f32_isinf(a_7.x);
        local_9 = _e17;
    } else {
        local_9 = true;
    }
    bool _e19 = local_9;
    if (!(_e19)) {
        bool _e24 = f32_isinf(b_6.x);
        local_10 = _e24;
    } else {
        local_10 = true;
    }
    bool _e26 = local_10;
    if (_e26) {
        return metal::float2(a_7.x / b_6.x, 0.0);
    }
    float q1_ = a_7.x / b_6.x;
    metal::float2 _e37 = ds64_mul(metal::float2(q1_, 0.0), b_6, ubo);
    metal::float2 _e38 = ds64_sub(a_7, _e37, ubo);
    r = _e38;
    float _e41 = r.x;
    float q2_ = _e41 / b_6.x;
    metal::float2 _e44 = r;
    metal::float2 _e47 = ds64_mul(metal::float2(q2_, 0.0), b_6, ubo);
    metal::float2 _e48 = ds64_sub(_e44, _e47, ubo);
    r = _e48;
    float _e50 = r.x;
    float q3_ = _e50 / b_6.x;
    metal::float2 _e53 = ds64_quick_two_sum(q1_, q2_, ubo);
    metal::float2 _e56 = ds64_add(_e53, metal::float2(q3_, 0.0), ubo);
    return _e56;
}

metal::float2 mf_ds64_(
    uint off_3,
    device type_2 const& mf_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = mf_words[off_3];
    uint _e9 = mf_words[off_3 + 1u];
    return metal::float2(as_type<float>(_e3), as_type<float>(_e9));
}

void mf_store_ds64_(
    uint off_4,
    metal::float2 v_2,
    device type_2& mf_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    mf_words[off_4] = as_type<uint>(v_2.x);
    mf_words[off_4 + 1u] = as_type<uint>(v_2.y);
    return;
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 num_wg [[threadgroups_per_grid]]
, device type_2 const& sim_words [[buffer(1)]]
, device type_2& mf_words [[buffer(2)]]
, device type_2& out_words [[buffer(3)]]
, constant DirectoryUBO& ubo [[buffer(5)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint tid = {};
    metal::float2 acc = {};
    bool local = {};
    uint B_batch = ubo.dims.x;
    uint B_stride = ubo.dims.y;
    uint n_nodes = ubo.dims.z;
    uint n_elem = 2u * n_nodes;
    uint istep = ubo.counts.y;
    uint n_emit = ubo.counts.z;
    uint _e27 = ubo.counts.w;
    bool retain_traces = _e27 != 0u;
    uint x_off = ubo.sim_off0_.x;
    uint xi_off = ubo.sim_off0_.y;
    uint mon_accum_off = ubo.mf_out_off.x;
    uint mon_stag_off = ubo.mf_out_off.y;
    uint _e49 = pc.v0_.x;
    bool two_sample = _e49 != 0u;
    uint _e55 = pc.v0_.y;
    bool emit = _e55 != 0u;
    uint emit_idx = pc.v0_.z;
    metal::float2 _e62 = ds64_one();
    metal::float2 _e63 = ds64_from_u32_(istep, ubo);
    metal::float2 _e64 = ds64_div(_e62, _e63, ubo);
    uint total = pc.v3_.x;
    uint step_g = num_wg.x * 64u;
    tid = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e116 = tid;
            tid = _e116 + step_g;
        }
        loop_init = false;
        uint _e74 = tid;
        if (_e74 < total) {
        } else {
            break;
        }
        {
            uint _e76 = tid;
            uint row = naga_mod(_e76, B_batch);
            uint _e78 = tid;
            uint e_3 = naga_div(_e78, B_batch);
            uint idx = (e_3 * B_stride) + row;
            uint aoff = mon_accum_off + (idx * 2u);
            metal::float2 _e85 = mf_ds64_(aoff, mf_words, _buffer_sizes);
            acc = _e85;
            if (two_sample) {
                float _e88 = sim_f32_(xi_off + idx, sim_words, _buffer_sizes);
                float _e90 = sim_f32_(x_off + idx, sim_words, _buffer_sizes);
                metal::float2 _e91 = acc;
                metal::float2 _e92 = ds64_from_f32_(_e88);
                metal::float2 _e93 = ds64_add(_e91, _e92, ubo);
                metal::float2 _e94 = ds64_from_f32_(_e90);
                metal::float2 _e95 = ds64_add(_e93, _e94, ubo);
                acc = _e95;
            } else {
                float _e97 = sim_f32_(x_off + idx, sim_words, _buffer_sizes);
                metal::float2 _e98 = acc;
                metal::float2 _e99 = ds64_from_f32_(_e97);
                metal::float2 _e100 = ds64_add(_e98, _e99, ubo);
                acc = _e100;
            }
            if (emit) {
                metal::float2 _e101 = acc;
                metal::float2 _e102 = ds64_mul(_e101, _e64, ubo);
                float _e103 = ds64_to_f32_(_e102);
                mf_store_f32_(mon_stag_off + idx, _e103, mf_words, _buffer_sizes);
                if (retain_traces) {
                    local = emit_idx < n_emit;
                } else {
                    local = false;
                }
                bool _e109 = local;
                if (_e109) {
                    out_store_f32_((((row * n_emit) + emit_idx) * n_elem) + e_3, _e103, out_words, _buffer_sizes);
                }
                metal::float2 _e114 = ds64_zero();
                mf_store_ds64_(aoff, _e114, mf_words, _buffer_sizes);
            } else {
                metal::float2 _e115 = acc;
                mf_store_ds64_(aoff, _e115, mf_words, _buffer_sizes);
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalShaderMsl_4 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct DirectoryUBO {
    metal::uint4 dims;
    metal::uint4 counts;
    metal::uint4 flags;
    metal::uint4 misc;
    metal::uint4 st_off;
    metal::uint4 sim_off0_;
    metal::uint4 sim_off1_;
    metal::uint4 mf_out_off;
};
struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
struct _frexp_result_f32_ {
    float fract;
    int exp;
};

_frexp_result_f32_ naga_frexp(float arg) {
    int other;
    float fract = metal::frexp(arg, other);
    return _frexp_result_f32_{ fract, other };
}
constant float TVB_PI_F = 3.1415927;

float mf_f32_(
    uint off,
    device type_2 const& mf_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = mf_words[off];
    return as_type<float>(_e3);
}

bool f32_isnan(
    float x
) {
    return (as_type<uint>(x) & 2147483647u) > 2139095040u;
}

bool f32_isinf(
    float x_1
) {
    return (as_type<uint>(x_1) & 2147483647u) == 2139095040u;
}

bool f32_isfinite(
    float x_2
) {
    return (as_type<uint>(x_2) & 2139095040u) != 2139095040u;
}

metal::float2 ds64_zero(
) {
    return metal::float2(0.0, 0.0);
}

metal::float2 ds64_one(
) {
    return metal::float2(1.0, 0.0);
}

metal::float2 ds64_two(
) {
    return metal::float2(2.0, 0.0);
}

metal::float2 ds64_nan(
    constant DirectoryUBO& ubo
) {
    uint _e4 = ubo.misc.w;
    return metal::float2(as_type<float>(2143289344u | _e4), 0.0);
}

bool ds64_isnan(
    metal::float2 a
) {
    bool local_2 = {};
    bool _e2 = f32_isnan(a.x);
    if (!(_e2)) {
        bool _e7 = f32_isnan(a.y);
        local_2 = _e7;
    } else {
        local_2 = true;
    }
    bool _e9 = local_2;
    return _e9;
}

bool ds64_isfinite(
    metal::float2 a_1
) {
    bool local_3 = {};
    bool _e2 = f32_isfinite(a_1.x);
    if (_e2) {
        bool _e6 = f32_isfinite(a_1.y);
        local_3 = _e6;
    } else {
        local_3 = false;
    }
    bool _e8 = local_3;
    return _e8;
}

metal::float2 ds64_quick_two_sum(
    float a_2,
    float b,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z = as_type<float>(_e5);
    float s_1 = (a_2 + b) + z;
    float e = b - ((s_1 - a_2) + z);
    return metal::float2(s_1, e);
}

metal::float2 ds64_two_sum(
    float a_3,
    float b_1,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z_1 = as_type<float>(_e5);
    float s_2 = (a_3 + b_1) + z_1;
    float bb = (s_2 - a_3) + z_1;
    float e_1 = (a_3 - ((s_2 - bb) + z_1)) + (b_1 - bb);
    return metal::float2(s_2, e_1);
}

metal::float2 ds64_two_prod(
    float a_4,
    float b_2,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z_2 = as_type<float>(_e5);
    float p_1 = (a_4 * b_2) + z_2;
    float e_2 = metal::fma(a_4, b_2, -(p_1));
    return metal::float2(p_1, e_2);
}

metal::float2 ds64_from_f32_(
    float x_3
) {
    return metal::float2(x_3, 0.0);
}

metal::float2 ds64_from_u32_(
    uint i,
    constant DirectoryUBO& ubo
) {
    uint hi_u = i & 4294967040u;
    uint lo_u = i - hi_u;
    metal::float2 _e6 = ds64_quick_two_sum(static_cast<float>(hi_u), static_cast<float>(lo_u), ubo);
    return _e6;
}

metal::float2 ds64_add(
    metal::float2 a_5,
    metal::float2 b_3,
    constant DirectoryUBO& ubo
) {
    bool local_4 = {};
    bool local_5 = {};
    metal::float2 s = {};
    bool _e2 = ds64_isnan(a_5);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_3);
        local_4 = _e6;
    } else {
        local_4 = true;
    }
    bool _e8 = local_4;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    bool _e11 = f32_isinf(a_5.x);
    if (!(_e11)) {
        bool _e16 = f32_isinf(b_3.x);
        local_5 = _e16;
    } else {
        local_5 = true;
    }
    bool _e18 = local_5;
    if (_e18) {
        return metal::float2(a_5.x + b_3.x, 0.0);
    }
    metal::float2 _e26 = ds64_two_sum(a_5.x, b_3.x, ubo);
    s = _e26;
    metal::float2 _e30 = ds64_two_sum(a_5.y, b_3.y, ubo);
    float _e32 = s.y;
    s.y = _e32 + _e30.x;
    float _e36 = s.x;
    float _e38 = s.y;
    metal::float2 _e39 = ds64_quick_two_sum(_e36, _e38, ubo);
    s = _e39;
    float _e41 = s.y;
    s.y = _e41 + _e30.y;
    float _e45 = s.x;
    float _e47 = s.y;
    metal::float2 _e48 = ds64_quick_two_sum(_e45, _e47, ubo);
    return _e48;
}

metal::float2 ds64_sub(
    metal::float2 a_6,
    metal::float2 b_4,
    constant DirectoryUBO& ubo
) {
    metal::float2 _e7 = ds64_add(a_6, metal::float2(-(b_4.x), -(b_4.y)), ubo);
    return _e7;
}

metal::float2 ds64_mul(
    metal::float2 a_7,
    metal::float2 b_5,
    constant DirectoryUBO& ubo
) {
    bool local_6 = {};
    bool local_7 = {};
    bool local_8 = {};
    bool local_9 = {};
    metal::float2 p = {};
    bool _e2 = ds64_isnan(a_7);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_5);
        local_6 = _e6;
    } else {
        local_6 = true;
    }
    bool _e8 = local_6;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    bool _e11 = f32_isinf(a_7.x);
    if (!(_e11)) {
        bool _e16 = f32_isinf(b_5.x);
        local_7 = _e16;
    } else {
        local_7 = true;
    }
    bool _e18 = local_7;
    if (!(_e18)) {
        local_8 = a_7.x == 0.0;
    } else {
        local_8 = true;
    }
    bool _e26 = local_8;
    if (!(_e26)) {
        local_9 = b_5.x == 0.0;
    } else {
        local_9 = true;
    }
    bool _e34 = local_9;
    if (_e34) {
        return metal::float2(a_7.x * b_5.x, 0.0);
    }
    metal::float2 _e42 = ds64_two_prod(a_7.x, b_5.x, ubo);
    p = _e42;
    float _e45 = p.y;
    p.y = _e45 + ((a_7.x * b_5.y) + (a_7.y * b_5.x));
    float _e55 = p.x;
    float _e57 = p.y;
    metal::float2 _e58 = ds64_quick_two_sum(_e55, _e57, ubo);
    return _e58;
}

metal::float2 ds64_sq(
    metal::float2 a_8,
    constant DirectoryUBO& ubo
) {
    metal::float2 _e1 = ds64_mul(a_8, a_8, ubo);
    return _e1;
}

metal::float2 ds64_div(
    metal::float2 a_9,
    metal::float2 b_6,
    constant DirectoryUBO& ubo
) {
    bool local_10 = {};
    bool local_11 = {};
    bool local_12 = {};
    metal::float2 r = {};
    bool _e2 = ds64_isnan(a_9);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_6);
        local_10 = _e6;
    } else {
        local_10 = true;
    }
    bool _e8 = local_10;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    if (!((b_6.x == 0.0))) {
        bool _e17 = f32_isinf(a_9.x);
        local_11 = _e17;
    } else {
        local_11 = true;
    }
    bool _e19 = local_11;
    if (!(_e19)) {
        bool _e24 = f32_isinf(b_6.x);
        local_12 = _e24;
    } else {
        local_12 = true;
    }
    bool _e26 = local_12;
    if (_e26) {
        return metal::float2(a_9.x / b_6.x, 0.0);
    }
    float q1_ = a_9.x / b_6.x;
    metal::float2 _e37 = ds64_mul(metal::float2(q1_, 0.0), b_6, ubo);
    metal::float2 _e38 = ds64_sub(a_9, _e37, ubo);
    r = _e38;
    float _e41 = r.x;
    float q2_ = _e41 / b_6.x;
    metal::float2 _e44 = r;
    metal::float2 _e47 = ds64_mul(metal::float2(q2_, 0.0), b_6, ubo);
    metal::float2 _e48 = ds64_sub(_e44, _e47, ubo);
    r = _e48;
    float _e50 = r.x;
    float q3_ = _e50 / b_6.x;
    metal::float2 _e53 = ds64_quick_two_sum(q1_, q2_, ubo);
    metal::float2 _e56 = ds64_add(_e53, metal::float2(q3_, 0.0), ubo);
    return _e56;
}

metal::float2 mf_ds64_(
    uint off_1,
    device type_2 const& mf_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = mf_words[off_1];
    uint _e9 = mf_words[off_1 + 1u];
    return metal::float2(as_type<float>(_e3), as_type<float>(_e9));
}

void mf_store_ds64_(
    uint off_2,
    metal::float2 v,
    device type_2& mf_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    mf_words[off_2] = as_type<uint>(v.x);
    mf_words[off_2 + 1u] = as_type<uint>(v.y);
    return;
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 num_wg [[threadgroups_per_grid]]
, device type_2& mf_words [[buffer(2)]]
, constant DirectoryUBO& ubo [[buffer(5)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint tid = {};
    uint tid_1 = {};
    bool local = {};
    bool local_1 = {};
    uint B_batch = ubo.dims.x;
    uint B_stride = ubo.dims.y;
    uint _e14 = ubo.dims.z;
    uint n_elem = 2u * _e14;
    uint stride_sr = n_elem * B_stride;
    uint mon_stag_off = ubo.mf_out_off.y;
    uint feat_online_off = ubo.mf_out_off.z;
    uint feat_bad_off = ubo.mf_out_off.w;
    uint t_rel = pc.v0_.x;
    uint total = pc.v3_.x;
    uint step_g = num_wg.x * 64u;
    if (t_rel == 0u) {
        tid = gid.x;
        uint2 loop_bound = uint2(4294967295u);
        bool loop_init = true;
        while(true) {
            if (metal::all(loop_bound == uint2(0u))) { break; }
            loop_bound -= uint2(loop_bound.y == 0u, 1u);
            if (!loop_init) {
                uint _e90 = tid;
                tid = _e90 + step_g;
            }
            loop_init = false;
            uint _e44 = tid;
            if (_e44 < total) {
            } else {
                break;
            }
            {
                uint _e46 = tid;
                uint row = naga_mod(_e46, B_batch);
                uint _e48 = tid;
                uint e_3 = naga_div(_e48, B_batch);
                uint sr_idx = (e_3 * B_stride) + row;
                float _e53 = mf_f32_(mon_stag_off + sr_idx, mf_words, _buffer_sizes);
                metal::float2 _e54 = ds64_from_f32_(_e53);
                bool _e55 = f32_isfinite(_e53);
                bool bad = !(_e55);
                mf_words[feat_bad_off + sr_idx] = bad ? 1u : 0u;
                mf_store_ds64_(feat_online_off + (((0u * stride_sr) + sr_idx) * 2u), _e54, mf_words, _buffer_sizes);
                metal::float2 _e75 = ds64_zero();
                mf_store_ds64_(feat_online_off + (((1u * stride_sr) + sr_idx) * 2u), _e75, mf_words, _buffer_sizes);
                metal::float2 _e82 = ds64_zero();
                mf_store_ds64_(feat_online_off + (((2u * stride_sr) + sr_idx) * 2u), _e82, mf_words, _buffer_sizes);
                metal::float2 _e89 = ds64_zero();
                mf_store_ds64_(feat_online_off + (((3u * stride_sr) + sr_idx) * 2u), _e89, mf_words, _buffer_sizes);
            }
        }
        return;
    }
    metal::float2 _e92 = ds64_from_u32_(t_rel, ubo);
    metal::float2 _e95 = ds64_from_u32_(t_rel + 1u, ubo);
    metal::float2 _e96 = ds64_one();
    metal::float2 _e97 = ds64_div(_e96, _e95, ubo);
    metal::float2 three = metal::float2(3.0, 0.0);
    metal::float2 four = metal::float2(4.0, 0.0);
    metal::float2 six = metal::float2(6.0, 0.0);
    metal::float2 _e107 = ds64_sq(_e95, ubo);
    metal::float2 _e108 = ds64_mul(three, _e95, ubo);
    metal::float2 _e109 = ds64_sub(_e107, _e108, ubo);
    metal::float2 _e110 = ds64_add(_e109, three, ubo);
    metal::float2 _e111 = ds64_two();
    metal::float2 _e112 = ds64_sub(_e95, _e111, ubo);
    tid_1 = gid.x;
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e226 = tid_1;
            tid_1 = _e226 + step_g;
        }
        loop_init_1 = false;
        uint _e115 = tid_1;
        if (_e115 < total) {
        } else {
            break;
        }
        {
            uint _e117 = tid_1;
            uint row_1 = naga_mod(_e117, B_batch);
            uint _e119 = tid_1;
            uint e_4 = naga_div(_e119, B_batch);
            uint sr_idx_1 = (e_4 * B_stride) + row_1;
            float _e124 = mf_f32_(mon_stag_off + sr_idx_1, mf_words, _buffer_sizes);
            metal::float2 _e125 = ds64_from_f32_(_e124);
            bool _e126 = f32_isfinite(_e124);
            if (!(_e126)) {
                mf_words[feat_bad_off + sr_idx_1] = 1u;
            }
            metal::float2 _e138 = mf_ds64_(feat_online_off + (((0u * stride_sr) + sr_idx_1) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e145 = mf_ds64_(feat_online_off + (((1u * stride_sr) + sr_idx_1) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e152 = mf_ds64_(feat_online_off + (((2u * stride_sr) + sr_idx_1) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e159 = mf_ds64_(feat_online_off + (((3u * stride_sr) + sr_idx_1) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e160 = ds64_sub(_e125, _e138, ubo);
            metal::float2 _e161 = ds64_mul(_e160, _e97, ubo);
            metal::float2 _e162 = ds64_sq(_e161, ubo);
            metal::float2 _e163 = ds64_mul(_e161, _e92, ubo);
            metal::float2 _e164 = ds64_mul(_e160, _e163, ubo);
            metal::float2 _e165 = ds64_add(_e138, _e161, ubo);
            metal::float2 _e166 = ds64_mul(_e164, _e162, ubo);
            metal::float2 _e167 = ds64_mul(_e166, _e110, ubo);
            metal::float2 _e168 = ds64_mul(_e162, _e145, ubo);
            metal::float2 _e169 = ds64_mul(six, _e168, ubo);
            metal::float2 _e170 = ds64_add(_e167, _e169, ubo);
            metal::float2 _e171 = ds64_mul(_e161, _e152, ubo);
            metal::float2 _e172 = ds64_mul(four, _e171, ubo);
            metal::float2 _e173 = ds64_sub(_e170, _e172, ubo);
            metal::float2 _e174 = ds64_add(_e159, _e173, ubo);
            metal::float2 _e175 = ds64_mul(_e164, _e161, ubo);
            metal::float2 _e176 = ds64_mul(_e175, _e112, ubo);
            metal::float2 _e177 = ds64_add(_e152, _e176, ubo);
            metal::float2 _e178 = ds64_mul(_e161, _e145, ubo);
            metal::float2 _e179 = ds64_mul(three, _e178, ubo);
            metal::float2 _e180 = ds64_sub(_e177, _e179, ubo);
            metal::float2 _e181 = ds64_add(_e145, _e164, ubo);
            bool _e182 = ds64_isfinite(_e181);
            if (!(!(_e182))) {
                bool _e187 = ds64_isfinite(_e180);
                local = !(_e187);
            } else {
                local = true;
            }
            bool _e190 = local;
            if (!(_e190)) {
                bool _e194 = ds64_isfinite(_e174);
                local_1 = !(_e194);
            } else {
                local_1 = true;
            }
            bool _e197 = local_1;
            if (_e197) {
                mf_words[feat_bad_off + sr_idx_1] = 1u;
            }
            mf_store_ds64_(feat_online_off + (((0u * stride_sr) + sr_idx_1) * 2u), _e165, mf_words, _buffer_sizes);
            mf_store_ds64_(feat_online_off + (((1u * stride_sr) + sr_idx_1) * 2u), _e181, mf_words, _buffer_sizes);
            mf_store_ds64_(feat_online_off + (((2u * stride_sr) + sr_idx_1) * 2u), _e180, mf_words, _buffer_sizes);
            mf_store_ds64_(feat_online_off + (((3u * stride_sr) + sr_idx_1) * 2u), _e174, mf_words, _buffer_sizes);
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalShaderMsl_5 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
};

struct DirectoryUBO {
    metal::uint4 dims;
    metal::uint4 counts;
    metal::uint4 flags;
    metal::uint4 misc;
    metal::uint4 st_off;
    metal::uint4 sim_off0_;
    metal::uint4 sim_off1_;
    metal::uint4 mf_out_off;
};
struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
struct _frexp_result_f32_ {
    float fract;
    int exp;
};

_frexp_result_f32_ naga_frexp(float arg) {
    int other;
    float fract = metal::frexp(arg, other);
    return _frexp_result_f32_{ fract, other };
}
constant float TVB_PI_F = 3.1415927;

bool f32_isnan(
    float x
) {
    return (as_type<uint>(x) & 2147483647u) > 2139095040u;
}

bool f32_isinf(
    float x_1
) {
    return (as_type<uint>(x_1) & 2147483647u) == 2139095040u;
}

bool f32_isfinite(
    float x_2
) {
    return (as_type<uint>(x_2) & 2139095040u) != 2139095040u;
}

metal::float2 ds64_zero(
) {
    return metal::float2(0.0, 0.0);
}

metal::float2 ds64_one(
) {
    return metal::float2(1.0, 0.0);
}

metal::float2 ds64_two(
) {
    return metal::float2(2.0, 0.0);
}

metal::float2 ds64_nan(
    constant DirectoryUBO& ubo
) {
    uint _e4 = ubo.misc.w;
    return metal::float2(as_type<float>(2143289344u | _e4), 0.0);
}

bool ds64_isnan(
    metal::float2 a
) {
    bool local_2 = {};
    bool _e2 = f32_isnan(a.x);
    if (!(_e2)) {
        bool _e7 = f32_isnan(a.y);
        local_2 = _e7;
    } else {
        local_2 = true;
    }
    bool _e9 = local_2;
    return _e9;
}

bool ds64_isinf(
    metal::float2 a_1
) {
    bool local_3 = {};
    bool _e2 = f32_isinf(a_1.x);
    if (!(_e2)) {
        bool _e7 = f32_isinf(a_1.y);
        local_3 = _e7;
    } else {
        local_3 = true;
    }
    bool _e9 = local_3;
    return _e9;
}

bool ds64_isfinite(
    metal::float2 a_2
) {
    bool local_4 = {};
    bool _e2 = f32_isfinite(a_2.x);
    if (_e2) {
        bool _e6 = f32_isfinite(a_2.y);
        local_4 = _e6;
    } else {
        local_4 = false;
    }
    bool _e8 = local_4;
    return _e8;
}

metal::float2 ds64_quick_two_sum(
    float a_3,
    float b,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z = as_type<float>(_e5);
    float s_1 = (a_3 + b) + z;
    float e_1 = b - ((s_1 - a_3) + z);
    return metal::float2(s_1, e_1);
}

metal::float2 ds64_two_sum(
    float a_4,
    float b_1,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z_1 = as_type<float>(_e5);
    float s_2 = (a_4 + b_1) + z_1;
    float bb = (s_2 - a_4) + z_1;
    float e_2 = (a_4 - ((s_2 - bb) + z_1)) + (b_1 - bb);
    return metal::float2(s_2, e_2);
}

metal::float2 ds64_two_prod(
    float a_5,
    float b_2,
    constant DirectoryUBO& ubo
) {
    uint _e5 = ubo.misc.w;
    float z_2 = as_type<float>(_e5);
    float p_1 = (a_5 * b_2) + z_2;
    float e_3 = metal::fma(a_5, b_2, -(p_1));
    return metal::float2(p_1, e_3);
}

metal::float2 ds64_from_u32_(
    uint i,
    constant DirectoryUBO& ubo
) {
    uint hi_u = i & 4294967040u;
    uint lo_u = i - hi_u;
    metal::float2 _e6 = ds64_quick_two_sum(static_cast<float>(hi_u), static_cast<float>(lo_u), ubo);
    return _e6;
}

metal::float2 ds64_add(
    metal::float2 a_6,
    metal::float2 b_3,
    constant DirectoryUBO& ubo
) {
    bool local_5 = {};
    bool local_6 = {};
    metal::float2 s = {};
    bool _e2 = ds64_isnan(a_6);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_3);
        local_5 = _e6;
    } else {
        local_5 = true;
    }
    bool _e8 = local_5;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    bool _e11 = f32_isinf(a_6.x);
    if (!(_e11)) {
        bool _e16 = f32_isinf(b_3.x);
        local_6 = _e16;
    } else {
        local_6 = true;
    }
    bool _e18 = local_6;
    if (_e18) {
        return metal::float2(a_6.x + b_3.x, 0.0);
    }
    metal::float2 _e26 = ds64_two_sum(a_6.x, b_3.x, ubo);
    s = _e26;
    metal::float2 _e30 = ds64_two_sum(a_6.y, b_3.y, ubo);
    float _e32 = s.y;
    s.y = _e32 + _e30.x;
    float _e36 = s.x;
    float _e38 = s.y;
    metal::float2 _e39 = ds64_quick_two_sum(_e36, _e38, ubo);
    s = _e39;
    float _e41 = s.y;
    s.y = _e41 + _e30.y;
    float _e45 = s.x;
    float _e47 = s.y;
    metal::float2 _e48 = ds64_quick_two_sum(_e45, _e47, ubo);
    return _e48;
}

metal::float2 ds64_sub(
    metal::float2 a_7,
    metal::float2 b_4,
    constant DirectoryUBO& ubo
) {
    metal::float2 _e7 = ds64_add(a_7, metal::float2(-(b_4.x), -(b_4.y)), ubo);
    return _e7;
}

metal::float2 ds64_mul(
    metal::float2 a_8,
    metal::float2 b_5,
    constant DirectoryUBO& ubo
) {
    bool local_7 = {};
    bool local_8 = {};
    bool local_9 = {};
    bool local_10 = {};
    metal::float2 p = {};
    bool _e2 = ds64_isnan(a_8);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_5);
        local_7 = _e6;
    } else {
        local_7 = true;
    }
    bool _e8 = local_7;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    bool _e11 = f32_isinf(a_8.x);
    if (!(_e11)) {
        bool _e16 = f32_isinf(b_5.x);
        local_8 = _e16;
    } else {
        local_8 = true;
    }
    bool _e18 = local_8;
    if (!(_e18)) {
        local_9 = a_8.x == 0.0;
    } else {
        local_9 = true;
    }
    bool _e26 = local_9;
    if (!(_e26)) {
        local_10 = b_5.x == 0.0;
    } else {
        local_10 = true;
    }
    bool _e34 = local_10;
    if (_e34) {
        return metal::float2(a_8.x * b_5.x, 0.0);
    }
    metal::float2 _e42 = ds64_two_prod(a_8.x, b_5.x, ubo);
    p = _e42;
    float _e45 = p.y;
    p.y = _e45 + ((a_8.x * b_5.y) + (a_8.y * b_5.x));
    float _e55 = p.x;
    float _e57 = p.y;
    metal::float2 _e58 = ds64_quick_two_sum(_e55, _e57, ubo);
    return _e58;
}

metal::float2 ds64_sq(
    metal::float2 a_9,
    constant DirectoryUBO& ubo
) {
    metal::float2 _e1 = ds64_mul(a_9, a_9, ubo);
    return _e1;
}

metal::float2 ds64_div(
    metal::float2 a_10,
    metal::float2 b_6,
    constant DirectoryUBO& ubo
) {
    bool local_11 = {};
    bool local_12 = {};
    bool local_13 = {};
    metal::float2 r = {};
    bool _e2 = ds64_isnan(a_10);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_6);
        local_11 = _e6;
    } else {
        local_11 = true;
    }
    bool _e8 = local_11;
    if (_e8) {
        metal::float2 _e9 = ds64_nan(ubo);
        return _e9;
    }
    if (!((b_6.x == 0.0))) {
        bool _e17 = f32_isinf(a_10.x);
        local_12 = _e17;
    } else {
        local_12 = true;
    }
    bool _e19 = local_12;
    if (!(_e19)) {
        bool _e24 = f32_isinf(b_6.x);
        local_13 = _e24;
    } else {
        local_13 = true;
    }
    bool _e26 = local_13;
    if (_e26) {
        return metal::float2(a_10.x / b_6.x, 0.0);
    }
    float q1_ = a_10.x / b_6.x;
    metal::float2 _e37 = ds64_mul(metal::float2(q1_, 0.0), b_6, ubo);
    metal::float2 _e38 = ds64_sub(a_10, _e37, ubo);
    r = _e38;
    float _e41 = r.x;
    float q2_ = _e41 / b_6.x;
    metal::float2 _e44 = r;
    metal::float2 _e47 = ds64_mul(metal::float2(q2_, 0.0), b_6, ubo);
    metal::float2 _e48 = ds64_sub(_e44, _e47, ubo);
    r = _e48;
    float _e50 = r.x;
    float q3_ = _e50 / b_6.x;
    metal::float2 _e53 = ds64_quick_two_sum(q1_, q2_, ubo);
    metal::float2 _e56 = ds64_add(_e53, metal::float2(q3_, 0.0), ubo);
    return _e56;
}

metal::float2 ds64_sqrt(
    metal::float2 a_11,
    constant DirectoryUBO& ubo
) {
    bool _e1 = ds64_isnan(a_11);
    if (_e1) {
        metal::float2 _e2 = ds64_nan(ubo);
        return _e2;
    }
    if (a_11.x <= 0.0) {
        return metal::float2(metal::sqrt(a_11.x), 0.0);
    }
    bool _e11 = f32_isinf(a_11.x);
    if (_e11) {
        return a_11;
    }
    float x0_ = 1.0 / metal::sqrt(a_11.x);
    float r0_ = a_11.x * x0_;
    metal::float2 _e18 = ds64_two_prod(r0_, r0_, ubo);
    metal::float2 _e19 = ds64_sub(a_11, _e18, ubo);
    metal::float2 cor = metal::float2((0.5 * _e19.x) * x0_, 0.0);
    metal::float2 _e28 = ds64_add(metal::float2(r0_, 0.0), cor, ubo);
    return _e28;
}

bool ds64_lt(
    metal::float2 a_12,
    metal::float2 b_7
) {
    bool local_14 = {};
    bool local_15 = {};
    bool local_16 = {};
    bool _e2 = ds64_isnan(a_12);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_7);
        local_14 = _e6;
    } else {
        local_14 = true;
    }
    bool _e8 = local_14;
    if (_e8) {
        return false;
    }
    if (!((a_12.x < b_7.x))) {
        if (a_12.x == b_7.x) {
            local_16 = a_12.y < b_7.y;
        } else {
            local_16 = false;
        }
        bool _e25 = local_16;
        local_15 = _e25;
    } else {
        local_15 = true;
    }
    bool _e27 = local_15;
    return _e27;
}

bool ds64_le(
    metal::float2 a_13,
    metal::float2 b_8
) {
    bool local_17 = {};
    bool local_18 = {};
    bool local_19 = {};
    bool _e2 = ds64_isnan(a_13);
    if (!(_e2)) {
        bool _e6 = ds64_isnan(b_8);
        local_17 = _e6;
    } else {
        local_17 = true;
    }
    bool _e8 = local_17;
    if (_e8) {
        return false;
    }
    if (!((a_13.x < b_8.x))) {
        if (a_13.x == b_8.x) {
            local_19 = a_13.y <= b_8.y;
        } else {
            local_19 = false;
        }
        bool _e25 = local_19;
        local_18 = _e25;
    } else {
        local_18 = true;
    }
    bool _e27 = local_18;
    return _e27;
}

bool ds64_gt(
    metal::float2 a_14,
    metal::float2 b_9
) {
    bool _e2 = ds64_lt(b_9, a_14);
    return _e2;
}

bool ds64_ge(
    metal::float2 a_15,
    metal::float2 b_10
) {
    bool _e2 = ds64_le(b_10, a_15);
    return _e2;
}

bool ds64_ne(
    metal::float2 a_16,
    metal::float2 b_11
) {
    bool local_20 = {};
    if (!((a_16.x != b_11.x))) {
        local_20 = a_16.y != b_11.y;
    } else {
        local_20 = true;
    }
    bool _e12 = local_20;
    return _e12;
}

metal::float2 ds64_abs(
    metal::float2 a_17
) {
    return (a_17.x < 0.0) ? metal::float2(-(a_17.x), -(a_17.y)) : a_17;
}

int naga_neg(int val) {
    return as_type<int>(-as_type<uint>(val));
}

metal::float3 ds64_frexp(
    metal::float2 a_18,
    constant DirectoryUBO& ubo
) {
    bool local_21 = {};
    int e0_ = {};
    metal::float2 m = {};
    bool local_22 = {};
    bool _e1 = ds64_isfinite(a_18);
    if (!(!(_e1))) {
        local_21 = a_18.x == 0.0;
    } else {
        local_21 = true;
    }
    bool _e10 = local_21;
    if (_e10) {
        return metal::float3(a_18.x, a_18.y, 0.0);
    }
    _frexp_result_f32_ fr = naga_frexp(a_18.x);
    e0_ = fr.exp;
    float mhi = fr.fract;
    int _e20 = e0_;
    int s1_ = metal::clamp(naga_neg(_e20), -126, 127);
    int _e27 = e0_;
    float mlo = metal::ldexp(metal::ldexp(a_18.y, s1_), as_type<int>(as_type<uint>(naga_neg(_e27)) - as_type<uint>(s1_)));
    metal::float2 _e31 = ds64_quick_two_sum(mhi, mlo, ubo);
    m = _e31;
    metal::float2 _e33 = m;
    metal::float2 _e34 = ds64_abs(_e33);
    metal::float2 _e35 = ds64_one();
    bool _e36 = ds64_ge(_e34, _e35);
    if (_e36) {
        metal::float2 _e37 = m;
        m = _e37 * 0.5;
        int _e40 = e0_;
        e0_ = as_type<int>(as_type<uint>(_e40) + as_type<uint>(1));
    } else {
        metal::float2 _e43 = m;
        metal::float2 _e44 = ds64_zero();
        bool _e45 = ds64_ne(_e43, _e44);
        if (_e45) {
            bool _e51 = ds64_lt(_e34, metal::float2(0.5, 0.0));
            local_22 = _e51;
        } else {
            local_22 = false;
        }
        bool _e53 = local_22;
        if (_e53) {
            metal::float2 _e54 = m;
            m = _e54 * 2.0;
            int _e57 = e0_;
            e0_ = as_type<int>(as_type<uint>(_e57) - as_type<uint>(1));
        }
    }
    float _e61 = m.x;
    float _e63 = m.y;
    int _e64 = e0_;
    return metal::float3(_e61, _e63, static_cast<float>(_e64));
}

int naga_f2i32(float value) {
    return static_cast<int>(metal::clamp(value, -2147483600.0, 2147483500.0));
}

uint naga_f2u32(float value) {
    return static_cast<uint>(metal::clamp(value, 0.0, 4294967000.0));
}

metal::uint2 ds64_to_f64_bits(
    metal::float2 a_in,
    constant DirectoryUBO& ubo
) {
    bool local_23 = {};
    metal::float2 m_1 = {};
    int e = {};
    metal::float2 frac = {};
    uint frac_hi = {};
    float lo_f = {};
    bool _e1 = ds64_isnan(a_in);
    if (_e1) {
        return metal::uint2(0u, 2146959360u);
    }
    bool _e5 = ds64_isinf(a_in);
    if (_e5) {
        uint sb = (a_in.x < 0.0) ? 2147483648u : 0u;
        return metal::uint2(0u, 2146435072u | sb);
    }
    metal::float2 _e18 = ds64_quick_two_sum(a_in.x, a_in.y, ubo);
    if (_e18.x == 0.0) {
        local_23 = _e18.y == 0.0;
    } else {
        local_23 = false;
    }
    bool _e28 = local_23;
    if (_e28) {
        uint sb_1 = as_type<uint>(a_in.x) & 2147483648u;
        return metal::uint2(0u, sb_1);
    }
    uint sb_2 = (_e18.x < 0.0) ? 1u : 0u;
    metal::float2 p_2 = (sb_2 != 0u) ? metal::float2(-(_e18.x), -(_e18.y)) : _e18;
    metal::float3 _e49 = ds64_frexp(p_2, ubo);
    m_1 = metal::float2(_e49.x, _e49.y) * 2.0;
    e = as_type<int>(as_type<uint>(naga_f2i32(_e49.z)) - as_type<uint>(1));
    metal::float2 _e61 = m_1;
    metal::float2 _e62 = ds64_two();
    bool _e63 = ds64_ge(_e61, _e62);
    if (_e63) {
        metal::float2 _e64 = m_1;
        m_1 = _e64 * 0.5;
        int _e67 = e;
        e = as_type<int>(as_type<uint>(_e67) + as_type<uint>(1));
    } else {
        metal::float2 _e70 = m_1;
        metal::float2 _e71 = ds64_one();
        bool _e72 = ds64_lt(_e70, _e71);
        if (_e72) {
            metal::float2 _e73 = m_1;
            m_1 = _e73 * 2.0;
            int _e76 = e;
            e = as_type<int>(as_type<uint>(_e76) - as_type<uint>(1));
        }
    }
    metal::float2 _e79 = m_1;
    metal::float2 _e80 = ds64_one();
    metal::float2 _e81 = ds64_sub(_e79, _e80, ubo);
    frac = _e81;
    metal::float2 _e83 = frac;
    metal::float2 _e84 = ds64_zero();
    bool _e85 = ds64_lt(_e83, _e84);
    if (_e85) {
        metal::float2 _e86 = ds64_zero();
        frac = _e86;
    }
    float _e88 = frac.x;
    float _e90 = frac.y;
    float q20_f = metal::floor(metal::clamp(metal::ldexp(_e88 + _e90, 20), 0.0, 1048575.0));
    frac_hi = naga_f2u32(q20_f);
    metal::float2 _e100 = frac;
    metal::float2 _e105 = ds64_sub(_e100, metal::float2(metal::ldexp(q20_f, -20), 0.0), ubo);
    lo_f = metal::rint(metal::ldexp(_e105.x + _e105.y, 52));
    float _e113 = lo_f;
    if (_e113 < 0.0) {
        float _e116 = lo_f;
        lo_f = _e116 + 4294967300.0;
        uint _e119 = frac_hi;
        if (_e119 > 0u) {
            uint _e122 = frac_hi;
            frac_hi = _e122 - 1u;
        } else {
            frac_hi = 1048575u;
            int _e126 = e;
            e = as_type<int>(as_type<uint>(_e126) - as_type<uint>(1));
        }
    }
    float _e129 = lo_f;
    if (_e129 >= 4294967300.0) {
        float _e132 = lo_f;
        lo_f = _e132 - 4294967300.0;
        uint _e135 = frac_hi;
        frac_hi = _e135 + 1u;
        uint _e138 = frac_hi;
        if (_e138 > 1048575u) {
            frac_hi = 0u;
            int _e142 = e;
            e = as_type<int>(as_type<uint>(_e142) + as_type<uint>(1));
        }
    }
    float _e145 = lo_f;
    uint frac_lo = naga_f2u32(metal::clamp(_e145, 0.0, 4294967300.0));
    int _e150 = e;
    int exp64_ = as_type<int>(as_type<uint>(_e150) + as_type<uint>(1023));
    if (exp64_ >= 2047) {
        return metal::uint2(0u, 2146435072u | (sb_2 << 31u));
    }
    if (exp64_ <= 0) {
        return metal::uint2(0u, sb_2 << 31u);
    }
    uint _e173 = frac_hi;
    return metal::uint2(frac_lo, ((sb_2 << 31u) | (static_cast<uint>(exp64_) << 20u)) | _e173);
}

metal::float2 mf_ds64_(
    uint off,
    device type_2 const& mf_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = mf_words[off];
    uint _e9 = mf_words[off + 1u];
    return metal::float2(as_type<float>(_e3), as_type<float>(_e9));
}

void out_store_f64_bits(
    uint off_1,
    metal::float2 v,
    device type_2& out_words,
    constant DirectoryUBO& ubo,
    constant _mslBufferSizes& _buffer_sizes
) {
    metal::uint2 _e2 = ds64_to_f64_bits(v, ubo);
    out_words[off_1] = _e2.x;
    out_words[off_1 + 1u] = _e2.y;
    return;
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 num_wg [[threadgroups_per_grid]]
, device type_2 const& mf_words [[buffer(2)]]
, device type_2& out_words [[buffer(3)]]
, constant DirectoryUBO& ubo [[buffer(5)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint tid = {};
    bool local = {};
    metal::float2 skew = {};
    metal::float2 kurt = {};
    bool local_1 = {};
    uint B_batch = ubo.dims.x;
    uint B_stride = ubo.dims.y;
    uint _e14 = ubo.dims.z;
    uint n_elem = 2u * _e14;
    uint stride_sr = n_elem * B_stride;
    uint n_emit = pc.v0_.x;
    uint feat_off = ubo.sim_off1_.w;
    uint feat_online_off = ubo.mf_out_off.z;
    uint feat_bad_off = ubo.mf_out_off.w;
    metal::float2 _e33 = ds64_zero();
    metal::float2 _e34 = ds64_one();
    metal::float2 _e35 = ds64_from_u32_(n_emit, ubo);
    metal::float2 _e36 = ds64_div(_e34, _e35, ubo);
    metal::float2 inv_n = (n_emit > 0u) ? _e36 : _e33;
    metal::float2 scipy_res = metal::float2(0.000000000000001, 0.0);
    metal::float2 three = metal::float2(3.0, 0.0);
    metal::float2 _e46 = ds64_nan(ubo);
    uint row_elems = B_batch * n_elem;
    uint total = pc.v3_.x;
    uint step_g = num_wg.x * 64u;
    tid = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e163 = tid;
            tid = _e163 + step_g;
        }
        loop_init = false;
        uint _e57 = tid;
        if (_e57 < total) {
        } else {
            break;
        }
        {
            uint _e59 = tid;
            uint row = naga_mod(_e59, B_batch);
            uint _e61 = tid;
            uint e_4 = naga_div(_e61, B_batch);
            uint sr_idx = (e_4 * B_stride) + row;
            if (!((n_emit == 0u))) {
                uint _e73 = mf_words[feat_bad_off + sr_idx];
                local = _e73 != 0u;
            } else {
                local = true;
            }
            bool bad = local;
            uint out_base = feat_off + (((row * n_elem) + e_4) * 2u);
            uint stride_out = row_elems * 2u;
            if (bad) {
                out_store_f64_bits(out_base + (0u * stride_out), _e46, out_words, ubo, _buffer_sizes);
                out_store_f64_bits(out_base + (1u * stride_out), _e46, out_words, ubo, _buffer_sizes);
                out_store_f64_bits(out_base + (2u * stride_out), _e46, out_words, ubo, _buffer_sizes);
                out_store_f64_bits(out_base + (3u * stride_out), _e46, out_words, ubo, _buffer_sizes);
                continue;
            }
            metal::float2 _e103 = mf_ds64_(feat_online_off + (((0u * stride_sr) + sr_idx) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e110 = mf_ds64_(feat_online_off + (((1u * stride_sr) + sr_idx) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e111 = ds64_mul(_e110, inv_n, ubo);
            metal::float2 _e118 = mf_ds64_(feat_online_off + (((2u * stride_sr) + sr_idx) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e119 = ds64_mul(_e118, inv_n, ubo);
            metal::float2 _e126 = mf_ds64_(feat_online_off + (((3u * stride_sr) + sr_idx) * 2u), mf_words, _buffer_sizes);
            metal::float2 _e127 = ds64_mul(_e126, inv_n, ubo);
            metal::float2 _e128 = ds64_zero();
            metal::float2 _e129 = ds64_sqrt(_e111, ubo);
            metal::float2 _e130 = ds64_zero();
            bool _e131 = ds64_gt(_e111, _e130);
            metal::float2 sig = _e131 ? _e129 : _e128;
            metal::float2 _e133 = ds64_mul(scipy_res, _e103, ubo);
            skew = _e46;
            kurt = _e46;
            if (n_emit > 1u) {
                metal::float2 _e140 = ds64_sq(_e133, ubo);
                bool _e141 = ds64_gt(_e111, _e140);
                local_1 = _e141;
            } else {
                local_1 = false;
            }
            bool _e143 = local_1;
            if (_e143) {
                metal::float2 _e144 = ds64_mul(_e111, sig, ubo);
                metal::float2 _e145 = ds64_div(_e119, _e144, ubo);
                skew = _e145;
                metal::float2 _e146 = ds64_sq(_e111, ubo);
                metal::float2 _e147 = ds64_div(_e127, _e146, ubo);
                metal::float2 _e148 = ds64_sub(_e147, three, ubo);
                kurt = _e148;
            }
            out_store_f64_bits(out_base + (0u * stride_out), _e103, out_words, ubo, _buffer_sizes);
            out_store_f64_bits(out_base + (1u * stride_out), sig, out_words, ubo, _buffer_sizes);
            metal::float2 _e158 = skew;
            out_store_f64_bits(out_base + (2u * stride_out), _e158, out_words, ubo, _buffer_sizes);
            metal::float2 _e162 = kurt;
            out_store_f64_bits(out_base + (3u * stride_out), _e162, out_words, ubo, _buffer_sizes);
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalShaderMsl[6] = {kMetalShaderMsl_0, kMetalShaderMsl_1, kMetalShaderMsl_2, kMetalShaderMsl_3, kMetalShaderMsl_4, kMetalShaderMsl_5};
inline constexpr const char *kMetalEntryNames[6] = {"main_", "main_", "main_", "main_", "main_", "main_"};

}  // namespace gpulite
