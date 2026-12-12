// Generic training-tape kernels: shared bindings + helpers (same 7-binding layout as the sweep kernels).
struct PushConstants {
  v0: vec4<u32>,
  v1: vec4<u32>,
  v2: vec4<u32>,
  v3: vec4<u32>, // v3.x = total threads
};

@group(0) @binding(0) var<storage, read> static_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> sim_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> mf_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(6) var<uniform> pc: PushConstants;

fn S(i: u32) -> f32 { return bitcast<f32>(sim_words[i]); }
fn W(i: u32, v: f32) { sim_words[i] = bitcast<u32>(v); }
fn F(u: u32) -> f32 { return bitcast<f32>(u); }

const GELU_C: f32 = 0.7978845608028654;

fn gelu_f(x: f32) -> f32 {
  let u = clamp(GELU_C * (x + 0.044715 * x * x * x), -15.0, 15.0);
  return 0.5 * x * (1.0 + tanh(u));
}

fn gelu_grad(x: f32) -> f32 {
  let u = clamp(GELU_C * (x + 0.044715 * x * x * x), -15.0, 15.0);
  let t = tanh(u);
  return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * 0.044715 * x * x);
}
