// c[i] (+)= f(a[i], b[i % nb]); op in low byte, bit 8 = accumulate.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let oa = pc.v0.x; let ob = pc.v0.y; let oc = pc.v0.z; let n = pc.v0.w;
  let opf = pc.v1.x; let nb0 = pc.v1.y; let alpha = F(pc.v1.z);
  let op = opf & 255u;
  let acc = (opf & 256u) != 0u;
  var nb = nb0;
  if (nb == 0u) { nb = n; }
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var i: u32 = gid.x; i < total; i += step_g) {
    let x = S(oa + i);
    let y = S(ob + (i % nb));
    var r: f32 = 0.0;
    switch (op) {
      case 0u: { r = x + alpha * y; }
      case 1u: { r = x - alpha * y; }
      case 2u: { r = alpha * x * y; }
      case 3u: { r = alpha * x / y; }
      case 4u: { r = alpha * x * (1.0 - y * y); }
      case 5u: { r = select(0.0, alpha * x, y > 0.0); }
      case 6u: { r = alpha * x * gelu_grad(y); }
      default: { r = alpha * x * y * (1.0 - y); }
    }
    let ci = oc + i;
    if (acc) { W(ci, S(ci) + r); } else { W(ci, r); }
  }
}
