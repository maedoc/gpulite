// LayerNorm gamma/beta gradients accumulated over rows. One thread per column.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let ox = pc.v0.x; let ody = pc.v0.y; let os = pc.v0.z; let odg = pc.v0.w;
  let odb = pc.v1.x; let rows = pc.v1.y; let cols = pc.v1.z;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var c: u32 = gid.x; c < total; c += step_g) {
    var sg: f32 = 0.0;
    var sb: f32 = 0.0;
    for (var r: u32 = 0u; r < rows; r += 1u) {
      let xh = (S(ox + r * cols + c) - S(os + 2u * r)) * S(os + 2u * r + 1u);
      let dy = S(ody + r * cols + c);
      sg += dy * xh;
      sb += dy;
    }
    W(odg + c, S(odg + c) + sg);
    W(odb + c, S(odb + c) + sb);
  }
}
