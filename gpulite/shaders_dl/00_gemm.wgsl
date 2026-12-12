// C[b] (+)= alpha * op(A[b]) op(B[b]); flags: 1=transA 2=transB 4=accumulate. One thread per C element.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let oa = pc.v0.x; let ob = pc.v0.y; let oc = pc.v0.z; let M = pc.v0.w;
  let N = pc.v1.x; let K = pc.v1.y; let fl = pc.v1.w;
  let alpha = F(pc.v2.x);
  let total = pc.v3.x;
  let tA = (fl & 1u) != 0u; let tB = (fl & 2u) != 0u; let acc = (fl & 4u) != 0u;
  let step_g = nwg.x * 64u;
  for (var t: u32 = gid.x; t < total; t += step_g) {
    let n = t % N;
    let r = t / N;
    let m = r % M;
    let b = r / M;
    let ab = oa + b * M * K;
    let bb = ob + b * K * N;
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < K; k += 1u) {
      var av: f32;
      if (tA) { av = S(ab + k * M + m); } else { av = S(ab + m * K + k); }
      var bv: f32;
      if (tB) { bv = S(bb + n * K + k); } else { bv = S(bb + k * N + n); }
      s += av * bv;
    }
    let ci = oc + r * N + n;
    if (acc) { W(ci, S(ci) + alpha * s); } else { W(ci, alpha * s); }
  }
}
