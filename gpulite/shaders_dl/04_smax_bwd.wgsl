// dx (+)= scale * y * (dy - sum(dy*y)). One thread per row.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let oy = pc.v0.x; let ody = pc.v0.y; let odx = pc.v0.z; let cols = pc.v1.x;
  let sc = F(pc.v1.y); let acc = pc.v1.z;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    var dot: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) { dot += S(ody + b + c) * S(oy + b + c); }
    for (var c: u32 = 0u; c < cols; c += 1u) {
      let v = sc * S(oy + b + c) * (S(ody + b + c) - dot);
      if (acc != 0u) { W(odx + b + c, S(odx + b + c) + v); } else { W(odx + b + c, v); }
    }
  }
}
