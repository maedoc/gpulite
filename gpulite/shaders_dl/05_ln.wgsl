// LayerNorm forward, one thread per row. stats[row] = (mean, rstd).
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let ox = pc.v0.x; let og = pc.v0.y; let ob = pc.v0.z; let oy = pc.v0.w;
  let os = pc.v1.x; let cols = pc.v1.z;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    var mu: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) { mu += S(ox + b + c); }
    mu = mu / f32(cols);
    var v: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) { let d = S(ox + b + c) - mu; v += d * d; }
    v = v / f32(cols);
    let rs = 1.0 / sqrt(v + 1.0e-5);
    for (var c: u32 = 0u; c < cols; c += 1u) {
      W(oy + b + c, (S(ox + b + c) - mu) * rs * S(og + c) + S(ob + c));
    }
    W(os + 2u * r, mu);
    W(os + 2u * r + 1u, rs);
  }
}
