// y[i] (+)= f(x[i]); op in low byte, bit 8 = accumulate.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let oa = pc.v0.x; let oc = pc.v0.y; let opf = pc.v0.w;
  let alpha = F(pc.v1.x); let beta = F(pc.v1.y);
  let op = opf & 255u;
  let acc = (opf & 256u) != 0u;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var i: u32 = gid.x; i < total; i += step_g) {
    let x = S(oa + i);
    var r: f32 = 0.0;
    switch (op) {
      case 0u: { if (alpha == 0.0) { r = beta; } else { r = alpha * x + beta; } }
      case 1u: { r = tanh(clamp(x, -15.0, 15.0)); }
      case 2u: { r = max(x, 0.0); }
      case 3u: { r = gelu_f(x); }
      case 4u: { r = 1.0 / (1.0 + exp(-clamp(x, -60.0, 60.0))); }
      case 5u: { r = exp(x); }
      case 6u: { r = log(x); }
      default: { r = x * x; }
    }
    let ci = oc + i;
    if (acc) { W(ci, S(ci) + r); } else { W(ci, r); }
  }
}
