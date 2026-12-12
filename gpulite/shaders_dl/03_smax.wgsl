// Row softmax of scale*x. One thread per row.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let ox = pc.v0.x; let oy = pc.v0.y; let cols = pc.v0.w; let sc = F(pc.v1.x);
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    var mx: f32 = -3.0e38;
    for (var c: u32 = 0u; c < cols; c += 1u) { mx = max(mx, sc * S(ox + b + c)); }
    var s: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) { s += exp(sc * S(ox + b + c) - mx); }
    for (var c: u32 = 0u; c < cols; c += 1u) { W(oy + b + c, exp(sc * S(ox + b + c) - mx) / s); }
  }
}
