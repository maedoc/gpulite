// LayerNorm input gradient, one thread per row.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let ox = pc.v0.x; let og = pc.v0.y; let ody = pc.v0.z; let odx = pc.v0.w;
  let os = pc.v1.x; let cols = pc.v1.z; let acc = pc.v1.w;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    let mu = S(os + 2u * r);
    let rs = S(os + 2u * r + 1u);
    var m1: f32 = 0.0;
    var m2: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) {
      let xh = (S(ox + b + c) - mu) * rs;
      let gg = S(ody + b + c) * S(og + c);
      m1 += gg;
      m2 += gg * xh;
    }
    m1 = m1 / f32(cols);
    m2 = m2 / f32(cols);
    for (var c: u32 = 0u; c < cols; c += 1u) {
      let xh = (S(ox + b + c) - mu) * rs;
      let gg = S(ody + b + c) * S(og + c);
      let v = rs * (gg - m1 - xh * m2);
      if (acc != 0u) { W(odx + b + c, S(odx + b + c) + v); } else { W(odx + b + c, v); }
    }
  }
}
