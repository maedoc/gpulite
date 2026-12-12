// Softmax cross-entropy: per-row loss and scaled dlogits. One thread per row.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let ol = pc.v0.x; let olab = pc.v0.y; let odl = pc.v0.z; let oloss = pc.v0.w;
  let cols = pc.v1.y; let sc = F(pc.v1.z);
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    let lab = u32(S(olab + r));
    var mx: f32 = -3.0e38;
    for (var c: u32 = 0u; c < cols; c += 1u) { mx = max(mx, S(ol + b + c)); }
    var s: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) { s += exp(S(ol + b + c) - mx); }
    W(oloss + r, log(s) - (S(ol + b + lab) - mx));
    for (var c: u32 = 0u; c < cols; c += 1u) {
      var d = exp(S(ol + b + c) - mx) / s;
      if (c == lab) { d = d - 1.0; }
      W(odl + b + c, d * sc);
    }
  }
}
