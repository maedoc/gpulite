// out[c] (+)= alpha * sum_r in[r, c]. One thread per column.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let oi = pc.v0.x; let oo = pc.v0.y; let rows = pc.v0.z; let cols = pc.v0.w;
  let acc = pc.v1.x; let alpha = F(pc.v1.y);
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var c: u32 = gid.x; c < total; c += step_g) {
    var s: f32 = 0.0;
    for (var r: u32 = 0u; r < rows; r += 1u) { s += S(oi + r * cols + c); }
    if (acc != 0u) { W(oo + c, S(oo + c) + alpha * s); } else { W(oo + c, alpha * s); }
  }
}
