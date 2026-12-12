#pragma once
// Auto-generated from shaders_dl/*.wgsl by tools/compile_shaders.py. Do not edit.

namespace gpulite {

inline constexpr const char *kMetalDlMsl_0 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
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
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint t = {};
    float s = {};
    uint k = {};
    float av = {};
    float bv = {};
    uint oa = pc.v0_.x;
    uint ob = pc.v0_.y;
    uint oc = pc.v0_.z;
    uint M = pc.v0_.w;
    uint N = pc.v1_.x;
    uint K = pc.v1_.y;
    uint fl = pc.v1_.w;
    uint _e33 = pc.v2_.x;
    float _e34 = F(_e33);
    uint total = pc.v3_.x;
    bool tA = (fl & 1u) != 0u;
    bool tB = (fl & 2u) != 0u;
    bool acc = (fl & 4u) != 0u;
    uint step_g = nwg.x * 64u;
    t = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e117 = t;
            t = _e117 + step_g;
        }
        loop_init = false;
        uint _e56 = t;
        if (_e56 < total) {
        } else {
            break;
        }
        {
            uint _e58 = t;
            uint n = naga_mod(_e58, N);
            uint _e60 = t;
            uint r = naga_div(_e60, N);
            uint m = naga_mod(r, M);
            uint b = naga_div(r, M);
            uint ab = oa + ((b * M) * K);
            uint bb = ob + ((b * K) * N);
            s = 0.0;
            k = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e105 = k;
                    k = _e105 + 1u;
                }
                loop_init_1 = false;
                uint _e74 = k;
                if (_e74 < K) {
                } else {
                    break;
                }
                {
                    av = float {};
                    if (tA) {
                        uint _e78 = k;
                        float _e82 = S((ab + (_e78 * M)) + m, sim_words, _buffer_sizes);
                        av = _e82;
                    } else {
                        uint _e85 = k;
                        float _e87 = S((ab + (m * K)) + _e85, sim_words, _buffer_sizes);
                        av = _e87;
                    }
                    bv = float {};
                    if (tB) {
                        uint _e92 = k;
                        float _e94 = S((bb + (n * K)) + _e92, sim_words, _buffer_sizes);
                        bv = _e94;
                    } else {
                        uint _e95 = k;
                        float _e99 = S((bb + (_e95 * N)) + n, sim_words, _buffer_sizes);
                        bv = _e99;
                    }
                    float _e100 = s;
                    float _e101 = av;
                    float _e102 = bv;
                    s = _e100 + (_e101 * _e102);
                }
            }
            uint ci = (oc + (r * N)) + n;
            if (acc) {
                float _e111 = S(ci, sim_words, _buffer_sizes);
                float _e112 = s;
                W(ci, _e111 + (_e34 * _e112), sim_words, _buffer_sizes);
            } else {
                float _e115 = s;
                W(ci, _e34 * _e115, sim_words, _buffer_sizes);
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_1 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i_1,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i_1];
    return as_type<float>(_e3);
}

void W(
    uint i_2,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_2] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
}

float gelu_grad(
    float x
) {
    float u_1 = metal::clamp(GELU_C * (x + (((0.044715 * x) * x) * x)), -15.0, 15.0);
    float t = metal::tanh(u_1);
    return (0.5 * (1.0 + t)) + ((((0.5 * x) * (1.0 - (t * t))) * GELU_C) * (1.0 + ((0.134145 * x) * x)));
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint nb = {};
    uint i = {};
    float r = {};
    uint oa = pc.v0_.x;
    uint ob = pc.v0_.y;
    uint oc = pc.v0_.z;
    uint n = pc.v0_.w;
    uint opf = pc.v1_.x;
    uint nb0_ = pc.v1_.y;
    uint _e29 = pc.v1_.z;
    float _e30 = F(_e29);
    uint op = opf & 255u;
    bool acc = (opf & 256u) != 0u;
    nb = nb0_;
    uint _e38 = nb;
    if (_e38 == 0u) {
        nb = n;
    }
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    i = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e94 = i;
            i = _e94 + step_g;
        }
        loop_init = false;
        uint _e50 = i;
        if (_e50 < total) {
        } else {
            break;
        }
        {
            uint _e52 = i;
            float _e54 = S(oa + _e52, sim_words, _buffer_sizes);
            uint _e55 = i;
            uint _e56 = nb;
            float _e59 = S(ob + naga_mod(_e55, _e56), sim_words, _buffer_sizes);
            r = 0.0;
            switch(op) {
                case 0u: {
                    r = _e54 + (_e30 * _e59);
                    break;
                }
                case 1u: {
                    r = _e54 - (_e30 * _e59);
                    break;
                }
                case 2u: {
                    r = (_e30 * _e54) * _e59;
                    break;
                }
                case 3u: {
                    r = (_e30 * _e54) / _e59;
                    break;
                }
                case 4u: {
                    r = (_e30 * _e54) * (1.0 - (_e59 * _e59));
                    break;
                }
                case 5u: {
                    r = (_e59 > 0.0) ? (_e30 * _e54) : 0.0;
                    break;
                }
                case 6u: {
                    float _e81 = gelu_grad(_e59);
                    r = (_e30 * _e54) * _e81;
                    break;
                }
                default: {
                    r = ((_e30 * _e54) * _e59) * (1.0 - _e59);
                    break;
                }
            }
            uint _e88 = i;
            uint ci = oc + _e88;
            if (acc) {
                float _e90 = S(ci, sim_words, _buffer_sizes);
                float _e91 = r;
                W(ci, _e90 + _e91, sim_words, _buffer_sizes);
            } else {
                float _e93 = r;
                W(ci, _e93, sim_words, _buffer_sizes);
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_2 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i_1,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i_1];
    return as_type<float>(_e3);
}

void W(
    uint i_2,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_2] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
}

float gelu_f(
    float x
) {
    float u_1 = metal::clamp(GELU_C * (x + (((0.044715 * x) * x) * x)), -15.0, 15.0);
    return (0.5 * x) * (1.0 + metal::tanh(u_1));
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint i = {};
    float r = {};
    uint oa = pc.v0_.x;
    uint oc = pc.v0_.y;
    uint opf = pc.v0_.w;
    uint _e17 = pc.v1_.x;
    float _e18 = F(_e17);
    uint _e22 = pc.v1_.y;
    float _e23 = F(_e22);
    uint op = opf & 255u;
    bool acc = (opf & 256u) != 0u;
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    i = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e75 = i;
            i = _e75 + step_g;
        }
        loop_init = false;
        uint _e39 = i;
        if (_e39 < total) {
        } else {
            break;
        }
        {
            uint _e41 = i;
            float _e43 = S(oa + _e41, sim_words, _buffer_sizes);
            r = 0.0;
            switch(op) {
                case 0u: {
                    if (_e18 == 0.0) {
                        r = _e23;
                    } else {
                        r = (_e18 * _e43) + _e23;
                    }
                    break;
                }
                case 1u: {
                    r = metal::tanh(metal::clamp(_e43, -15.0, 15.0));
                    break;
                }
                case 2u: {
                    r = metal::max(_e43, 0.0);
                    break;
                }
                case 3u: {
                    float _e56 = gelu_f(_e43);
                    r = _e56;
                    break;
                }
                case 4u: {
                    r = 1.0 / (1.0 + metal::exp(-(metal::clamp(_e43, -60.0, 60.0))));
                    break;
                }
                case 5u: {
                    r = metal::exp(_e43);
                    break;
                }
                case 6u: {
                    r = metal::log(_e43);
                    break;
                }
                default: {
                    r = _e43 * _e43;
                    break;
                }
            }
            uint _e69 = i;
            uint ci = oc + _e69;
            if (acc) {
                float _e71 = S(ci, sim_words, _buffer_sizes);
                float _e72 = r;
                W(ci, _e71 + _e72, sim_words, _buffer_sizes);
            } else {
                float _e74 = r;
                W(ci, _e74, sim_words, _buffer_sizes);
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_3 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint r = {};
    float mx = {};
    uint c = {};
    float s = {};
    uint c_1 = {};
    uint c_2 = {};
    uint ox = pc.v0_.x;
    uint oy = pc.v0_.y;
    uint cols = pc.v0_.w;
    uint _e17 = pc.v1_.x;
    float _e18 = F(_e17);
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    r = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e87 = r;
            r = _e87 + step_g;
        }
        loop_init = false;
        uint _e28 = r;
        if (_e28 < total) {
        } else {
            break;
        }
        {
            uint _e30 = r;
            uint b = _e30 * cols;
            mx = -300000000000000000000000000000000000000.0;
            c = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e45 = c;
                    c = _e45 + 1u;
                }
                loop_init_1 = false;
                uint _e36 = c;
                if (_e36 < cols) {
                } else {
                    break;
                }
                {
                    float _e38 = mx;
                    uint _e40 = c;
                    float _e42 = S((ox + b) + _e40, sim_words, _buffer_sizes);
                    mx = metal::max(_e38, _e18 * _e42);
                }
            }
            s = 0.0;
            c_1 = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e64 = c_1;
                    c_1 = _e64 + 1u;
                }
                loop_init_2 = false;
                uint _e52 = c_1;
                if (_e52 < cols) {
                } else {
                    break;
                }
                {
                    float _e54 = s;
                    uint _e56 = c_1;
                    float _e58 = S((ox + b) + _e56, sim_words, _buffer_sizes);
                    float _e60 = mx;
                    s = _e54 + metal::exp((_e18 * _e58) - _e60);
                }
            }
            c_2 = 0u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e84 = c_2;
                    c_2 = _e84 + 1u;
                }
                loop_init_3 = false;
                uint _e69 = c_2;
                if (_e69 < cols) {
                } else {
                    break;
                }
                {
                    uint _e72 = c_2;
                    uint _e75 = c_2;
                    float _e77 = S((ox + b) + _e75, sim_words, _buffer_sizes);
                    float _e79 = mx;
                    float _e82 = s;
                    W((oy + b) + _e72, metal::exp((_e18 * _e77) - _e79) / _e82, sim_words, _buffer_sizes);
                }
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_4 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint r = {};
    float dot = {};
    uint c = {};
    uint c_1 = {};
    uint oy = pc.v0_.x;
    uint ody = pc.v0_.y;
    uint odx = pc.v0_.z;
    uint cols = pc.v1_.x;
    uint _e21 = pc.v1_.y;
    float _e22 = F(_e21);
    uint acc = pc.v1_.z;
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    r = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e92 = r;
            r = _e92 + step_g;
        }
        loop_init = false;
        uint _e36 = r;
        if (_e36 < total) {
        } else {
            break;
        }
        {
            uint _e38 = r;
            uint b = _e38 * cols;
            dot = 0.0;
            c = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e57 = c;
                    c = _e57 + 1u;
                }
                loop_init_1 = false;
                uint _e44 = c;
                if (_e44 < cols) {
                } else {
                    break;
                }
                {
                    float _e46 = dot;
                    uint _e48 = c;
                    float _e50 = S((ody + b) + _e48, sim_words, _buffer_sizes);
                    uint _e52 = c;
                    float _e54 = S((oy + b) + _e52, sim_words, _buffer_sizes);
                    dot = _e46 + (_e50 * _e54);
                }
            }
            c_1 = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e89 = c_1;
                    c_1 = _e89 + 1u;
                }
                loop_init_2 = false;
                uint _e62 = c_1;
                if (_e62 < cols) {
                } else {
                    break;
                }
                {
                    uint _e65 = c_1;
                    float _e67 = S((oy + b) + _e65, sim_words, _buffer_sizes);
                    uint _e70 = c_1;
                    float _e72 = S((ody + b) + _e70, sim_words, _buffer_sizes);
                    float _e73 = dot;
                    float v_1 = (_e22 * _e67) * (_e72 - _e73);
                    if (acc != 0u) {
                        uint _e79 = c_1;
                        uint _e82 = c_1;
                        float _e84 = S((odx + b) + _e82, sim_words, _buffer_sizes);
                        W((odx + b) + _e79, _e84 + v_1, sim_words, _buffer_sizes);
                    } else {
                        uint _e87 = c_1;
                        W((odx + b) + _e87, v_1, sim_words, _buffer_sizes);
                    }
                }
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_5 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v_1,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v_1);
    return;
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint r = {};
    float mu = {};
    uint c = {};
    float v = {};
    uint c_1 = {};
    uint c_2 = {};
    uint ox = pc.v0_.x;
    uint og = pc.v0_.y;
    uint ob = pc.v0_.z;
    uint oy = pc.v0_.w;
    uint os = pc.v1_.x;
    uint cols = pc.v1_.z;
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    r = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e120 = r;
            r = _e120 + step_g;
        }
        loop_init = false;
        uint _e35 = r;
        if (_e35 < total) {
        } else {
            break;
        }
        {
            uint _e37 = r;
            uint b = _e37 * cols;
            mu = 0.0;
            c = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e51 = c;
                    c = _e51 + 1u;
                }
                loop_init_1 = false;
                uint _e43 = c;
                if (_e43 < cols) {
                } else {
                    break;
                }
                {
                    float _e45 = mu;
                    uint _e47 = c;
                    float _e49 = S((ox + b) + _e47, sim_words, _buffer_sizes);
                    mu = _e45 + _e49;
                }
            }
            float _e54 = mu;
            mu = _e54 / static_cast<float>(cols);
            v = 0.0;
            c_1 = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e72 = c_1;
                    c_1 = _e72 + 1u;
                }
                loop_init_2 = false;
                uint _e61 = c_1;
                if (_e61 < cols) {
                } else {
                    break;
                }
                {
                    uint _e64 = c_1;
                    float _e66 = S((ox + b) + _e64, sim_words, _buffer_sizes);
                    float _e67 = mu;
                    float d = _e66 - _e67;
                    float _e69 = v;
                    v = _e69 + (d * d);
                }
            }
            float _e75 = v;
            v = _e75 / static_cast<float>(cols);
            float _e78 = v;
            float rs = 1.0 / metal::sqrt(_e78 + 0.00001);
            c_2 = 0u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e106 = c_2;
                    c_2 = _e106 + 1u;
                }
                loop_init_3 = false;
                uint _e86 = c_2;
                if (_e86 < cols) {
                } else {
                    break;
                }
                {
                    uint _e89 = c_2;
                    uint _e92 = c_2;
                    float _e94 = S((ox + b) + _e92, sim_words, _buffer_sizes);
                    float _e95 = mu;
                    uint _e98 = c_2;
                    float _e100 = S(og + _e98, sim_words, _buffer_sizes);
                    uint _e102 = c_2;
                    float _e104 = S(ob + _e102, sim_words, _buffer_sizes);
                    W((oy + b) + _e89, (((_e94 - _e95) * rs) * _e100) + _e104, sim_words, _buffer_sizes);
                }
            }
            uint _e110 = r;
            float _e113 = mu;
            W(os + (2u * _e110), _e113, sim_words, _buffer_sizes);
            uint _e115 = r;
            W((os + (2u * _e115)) + 1u, rs, sim_words, _buffer_sizes);
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_6 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v);
    return;
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint r = {};
    float m1_ = {};
    float m2_ = {};
    uint c = {};
    uint c_1 = {};
    uint ox = pc.v0_.x;
    uint og = pc.v0_.y;
    uint ody = pc.v0_.z;
    uint odx = pc.v0_.w;
    uint os = pc.v1_.x;
    uint cols = pc.v1_.z;
    uint acc = pc.v1_.w;
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    r = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e131 = r;
            r = _e131 + step_g;
        }
        loop_init = false;
        uint _e39 = r;
        if (_e39 < total) {
        } else {
            break;
        }
        {
            uint _e41 = r;
            uint b = _e41 * cols;
            uint _e44 = r;
            float _e47 = S(os + (2u * _e44), sim_words, _buffer_sizes);
            uint _e49 = r;
            float _e54 = S((os + (2u * _e49)) + 1u, sim_words, _buffer_sizes);
            m1_ = 0.0;
            m2_ = 0.0;
            c = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e82 = c;
                    c = _e82 + 1u;
                }
                loop_init_1 = false;
                uint _e61 = c;
                if (_e61 < cols) {
                } else {
                    break;
                }
                {
                    uint _e64 = c;
                    float _e66 = S((ox + b) + _e64, sim_words, _buffer_sizes);
                    float xh = (_e66 - _e47) * _e54;
                    uint _e70 = c;
                    float _e72 = S((ody + b) + _e70, sim_words, _buffer_sizes);
                    uint _e73 = c;
                    float _e75 = S(og + _e73, sim_words, _buffer_sizes);
                    float gg = _e72 * _e75;
                    float _e77 = m1_;
                    m1_ = _e77 + gg;
                    float _e79 = m2_;
                    m2_ = _e79 + (gg * xh);
                }
            }
            float _e85 = m1_;
            m1_ = _e85 / static_cast<float>(cols);
            float _e88 = m2_;
            m2_ = _e88 / static_cast<float>(cols);
            c_1 = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e128 = c_1;
                    c_1 = _e128 + 1u;
                }
                loop_init_2 = false;
                uint _e93 = c_1;
                if (_e93 < cols) {
                } else {
                    break;
                }
                {
                    uint _e96 = c_1;
                    float _e98 = S((ox + b) + _e96, sim_words, _buffer_sizes);
                    float xh_1 = (_e98 - _e47) * _e54;
                    uint _e102 = c_1;
                    float _e104 = S((ody + b) + _e102, sim_words, _buffer_sizes);
                    uint _e105 = c_1;
                    float _e107 = S(og + _e105, sim_words, _buffer_sizes);
                    float gg_1 = _e104 * _e107;
                    float _e109 = m1_;
                    float _e111 = m2_;
                    float v_1 = _e54 * ((gg_1 - _e109) - (xh_1 * _e111));
                    if (acc != 0u) {
                        uint _e118 = c_1;
                        uint _e121 = c_1;
                        float _e123 = S((odx + b) + _e121, sim_words, _buffer_sizes);
                        W((odx + b) + _e118, _e123 + v_1, sim_words, _buffer_sizes);
                    } else {
                        uint _e126 = c_1;
                        W((odx + b) + _e126, v_1, sim_words, _buffer_sizes);
                    }
                }
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_7 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v);
    return;
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint c = {};
    float sg = {};
    float sb = {};
    uint r = {};
    uint ox = pc.v0_.x;
    uint ody = pc.v0_.y;
    uint os = pc.v0_.z;
    uint odg = pc.v0_.w;
    uint odb = pc.v1_.x;
    uint rows = pc.v1_.y;
    uint cols = pc.v1_.z;
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    c = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e97 = c;
            c = _e97 + step_g;
        }
        loop_init = false;
        uint _e39 = c;
        if (_e39 < total) {
        } else {
            break;
        }
        {
            sg = 0.0;
            sb = 0.0;
            r = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e80 = r;
                    r = _e80 + 1u;
                }
                loop_init_1 = false;
                uint _e47 = r;
                if (_e47 < rows) {
                } else {
                    break;
                }
                {
                    uint _e49 = r;
                    uint _e52 = c;
                    float _e54 = S((ox + (_e49 * cols)) + _e52, sim_words, _buffer_sizes);
                    uint _e56 = r;
                    float _e59 = S(os + (2u * _e56), sim_words, _buffer_sizes);
                    uint _e62 = r;
                    float _e67 = S((os + (2u * _e62)) + 1u, sim_words, _buffer_sizes);
                    float xh = (_e54 - _e59) * _e67;
                    uint _e69 = r;
                    uint _e72 = c;
                    float _e74 = S((ody + (_e69 * cols)) + _e72, sim_words, _buffer_sizes);
                    float _e75 = sg;
                    sg = _e75 + (_e74 * xh);
                    float _e78 = sb;
                    sb = _e78 + _e74;
                }
            }
            uint _e83 = c;
            uint _e85 = c;
            float _e87 = S(odg + _e85, sim_words, _buffer_sizes);
            float _e88 = sg;
            W(odg + _e83, _e87 + _e88, sim_words, _buffer_sizes);
            uint _e90 = c;
            uint _e92 = c;
            float _e94 = S(odb + _e92, sim_words, _buffer_sizes);
            float _e95 = sb;
            W(odb + _e90, _e94 + _e95, sim_words, _buffer_sizes);
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_8 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint c = {};
    float s = {};
    uint r = {};
    uint oi = pc.v0_.x;
    uint oo = pc.v0_.y;
    uint rows = pc.v0_.z;
    uint cols = pc.v0_.w;
    uint acc = pc.v1_.x;
    uint _e25 = pc.v1_.y;
    float _e26 = F(_e25);
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    c = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e69 = c;
            c = _e69 + step_g;
        }
        loop_init = false;
        uint _e36 = c;
        if (_e36 < total) {
        } else {
            break;
        }
        {
            s = 0.0;
            r = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e52 = r;
                    r = _e52 + 1u;
                }
                loop_init_1 = false;
                uint _e42 = r;
                if (_e42 < rows) {
                } else {
                    break;
                }
                {
                    float _e44 = s;
                    uint _e45 = r;
                    uint _e48 = c;
                    float _e50 = S((oi + (_e45 * cols)) + _e48, sim_words, _buffer_sizes);
                    s = _e44 + _e50;
                }
            }
            if (acc != 0u) {
                uint _e57 = c;
                uint _e59 = c;
                float _e61 = S(oo + _e59, sim_words, _buffer_sizes);
                float _e62 = s;
                W(oo + _e57, _e61 + (_e26 * _e62), sim_words, _buffer_sizes);
            } else {
                uint _e65 = c;
                float _e67 = s;
                W(oo + _e65, _e26 * _e67, sim_words, _buffer_sizes);
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_9 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i];
    return as_type<float>(_e3);
}

void W(
    uint i_1,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_1] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
}
uint naga_f2u32(float value) {
    return static_cast<uint>(metal::clamp(value, 0.0, 4294967000.0));
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint r = {};
    float mx = {};
    uint c = {};
    float s = {};
    uint c_1 = {};
    uint c_2 = {};
    float d = {};
    uint ol = pc.v0_.x;
    uint olab = pc.v0_.y;
    uint odl = pc.v0_.z;
    uint oloss = pc.v0_.w;
    uint cols = pc.v1_.y;
    uint _e25 = pc.v1_.z;
    float _e26 = F(_e25);
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    r = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e114 = r;
            r = _e114 + step_g;
        }
        loop_init = false;
        uint _e36 = r;
        if (_e36 < total) {
        } else {
            break;
        }
        {
            uint _e38 = r;
            uint b = _e38 * cols;
            uint _e40 = r;
            float _e42 = S(olab + _e40, sim_words, _buffer_sizes);
            uint lab = naga_f2u32(_e42);
            mx = -300000000000000000000000000000000000000.0;
            c = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e56 = c;
                    c = _e56 + 1u;
                }
                loop_init_1 = false;
                uint _e48 = c;
                if (_e48 < cols) {
                } else {
                    break;
                }
                {
                    float _e50 = mx;
                    uint _e52 = c;
                    float _e54 = S((ol + b) + _e52, sim_words, _buffer_sizes);
                    mx = metal::max(_e50, _e54);
                }
            }
            s = 0.0;
            c_1 = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e74 = c_1;
                    c_1 = _e74 + 1u;
                }
                loop_init_2 = false;
                uint _e63 = c_1;
                if (_e63 < cols) {
                } else {
                    break;
                }
                {
                    float _e65 = s;
                    uint _e67 = c_1;
                    float _e69 = S((ol + b) + _e67, sim_words, _buffer_sizes);
                    float _e70 = mx;
                    s = _e65 + metal::exp(_e69 - _e70);
                }
            }
            uint _e77 = r;
            float _e79 = s;
            float _e83 = S((ol + b) + lab, sim_words, _buffer_sizes);
            float _e84 = mx;
            W(oloss + _e77, metal::log(_e79) - (_e83 - _e84), sim_words, _buffer_sizes);
            c_2 = 0u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e111 = c_2;
                    c_2 = _e111 + 1u;
                }
                loop_init_3 = false;
                uint _e89 = c_2;
                if (_e89 < cols) {
                } else {
                    break;
                }
                {
                    uint _e92 = c_2;
                    float _e94 = S((ol + b) + _e92, sim_words, _buffer_sizes);
                    float _e95 = mx;
                    float _e98 = s;
                    d = metal::exp(_e94 - _e95) / _e98;
                    uint _e101 = c_2;
                    if (_e101 == lab) {
                        float _e103 = d;
                        d = _e103 - 1.0;
                    }
                    uint _e107 = c_2;
                    float _e109 = d;
                    W((odl + b) + _e107, _e109 * _e26, sim_words, _buffer_sizes);
                }
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_10 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

float S(
    uint i_1,
    device type_2 const& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e3 = sim_words[i_1];
    return as_type<float>(_e3);
}

void W(
    uint i_2,
    float v,
    device type_2& sim_words,
    constant _mslBufferSizes& _buffer_sizes
) {
    sim_words[i_2] = as_type<uint>(v);
    return;
}

float F(
    uint u
) {
    return as_type<float>(u);
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2& sim_words [[buffer(1)]]
, device type_2& mf_words [[buffer(2)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint i = {};
    uint ow = pc.v0_.x;
    uint og = pc.v0_.y;
    uint om = pc.v0_.z;
    uint ov = pc.v0_.w;
    uint _e21 = pc.v1_.y;
    float _e22 = F(_e21);
    uint _e26 = pc.v1_.z;
    float _e27 = F(_e26);
    uint _e31 = pc.v1_.w;
    float _e32 = F(_e31);
    uint _e36 = pc.v2_.x;
    float _e37 = F(_e36);
    uint _e41 = pc.v2_.y;
    float _e42 = F(_e41);
    uint _e46 = pc.v2_.z;
    float _e47 = F(_e46);
    uint _e51 = pc.v2_.w;
    float _e52 = F(_e51);
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    i = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e114 = i;
            i = _e114 + step_g;
        }
        loop_init = false;
        uint _e62 = i;
        if (_e62 < total) {
        } else {
            break;
        }
        {
            uint _e64 = i;
            float _e66 = S(og + _e64, sim_words, _buffer_sizes);
            uint _e68 = i;
            uint _e71 = mf_words[om + _e68];
            float m = (_e27 * as_type<float>(_e71)) + ((1.0 - _e27) * _e66);
            uint _e79 = i;
            uint _e82 = mf_words[ov + _e79];
            float v_1 = (_e32 * as_type<float>(_e82)) + (((1.0 - _e32) * _e66) * _e66);
            uint _e91 = i;
            mf_words[om + _e91] = as_type<uint>(m);
            uint _e96 = i;
            mf_words[ov + _e96] = as_type<uint>(v_1);
            uint _e100 = i;
            float _e102 = S(ow + _e100, sim_words, _buffer_sizes);
            uint _e103 = i;
            W(ow + _e103, _e102 - (_e22 * (((m * _e47) / (metal::sqrt(v_1 * _e52) + _e37)) + (_e42 * _e102))), sim_words, _buffer_sizes);
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl_11 = R"GPULITE_MSL(
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
};

struct PushConstants {
    metal::uint4 v0_;
    metal::uint4 v1_;
    metal::uint4 v2_;
    metal::uint4 v3_;
};
typedef uint type_2[1];
constant float GELU_C = 0.7978846;

struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, metal::uint3 nwg [[threadgroups_per_grid]]
, device type_2 const& static_words [[buffer(0)]]
, device type_2& sim_words [[buffer(1)]]
, device type_2& out_words [[buffer(3)]]
, constant PushConstants& pc [[buffer(6)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]
) {
    uint i = {};
    uint mode = pc.v0_.x;
    uint so = pc.v0_.y;
    uint d_o = pc.v0_.z;
    uint total = pc.v3_.x;
    uint step_g = nwg.x * 64u;
    i = gid.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e56 = i;
            i = _e56 + step_g;
        }
        loop_init = false;
        uint _e23 = i;
        if (_e23 < total) {
        } else {
            break;
        }
        {
            if (mode == 0u) {
                uint _e28 = i;
                uint _e32 = i;
                uint _e35 = static_words[so + _e32];
                sim_words[d_o + _e28] = _e35;
            } else {
                if (mode == 1u) {
                    uint _e39 = i;
                    uint _e43 = i;
                    uint _e46 = sim_words[so + _e43];
                    out_words[d_o + _e39] = _e46;
                } else {
                    uint _e48 = i;
                    uint _e52 = i;
                    uint _e55 = sim_words[so + _e52];
                    sim_words[d_o + _e48] = _e55;
                }
            }
        }
    }
    return;
}

)GPULITE_MSL";

inline constexpr const char *kMetalDlMsl[12] = {kMetalDlMsl_0, kMetalDlMsl_1, kMetalDlMsl_2, kMetalDlMsl_3, kMetalDlMsl_4, kMetalDlMsl_5, kMetalDlMsl_6, kMetalDlMsl_7, kMetalDlMsl_8, kMetalDlMsl_9, kMetalDlMsl_10, kMetalDlMsl_11};
inline constexpr const char *kMetalDlMslEntries[12] = {"main_", "main_", "main_", "main_", "main_", "main_", "main_", "main_", "main_", "main_", "main_", "main_"};

}  // namespace gpulite
