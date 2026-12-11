// Pipeline 1: 1-step / 2-step delayed CSR connectivity coupling + Linear(a, b) * coupling_scale.
// pc.v0.x = slot_base, pc.v0.y = two_step (0 or 1), pc.v3.x = total_threads (n_nodes * B_batch)

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
  let B_batch = ubo.dims.x;
  let B_stride = ubo.dims.y;
  let n_nodes = ubo.dims.z;
  let H_cap = ubo.counts.x;
  let Hm1 = H_cap - 1u;

  let cfun_a = bitcast<f32>(ubo.flags.w);
  let cfun_b = bitcast<f32>(ubo.misc.x);
  let indptr_off = ubo.misc.y;
  let indices_off = ubo.misc.z;
  let weights_off = ubo.st_off.x;
  let idelays_off = ubo.st_off.y;
  let c0_off = ubo.sim_off0.z;
  let c1_off = ubo.sim_off0.w;
  let p_off = ubo.sim_off1.x;
  let ring_off = ubo.sim_off1.z;

  let slot_base = pc.v0.x;
  let two_step = pc.v0.y != 0u;
  let total = pc.v3.x;
  let step_g = num_wg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row = tid % B_batch;
    let node = tid / B_batch;

    let i0 = static_words[indptr_off + node];
    let i1 = static_words[indptr_off + node + 1u];

    var cx0: f32 = 0.0;
    var cx1: f32 = 0.0;
    for (var nz: u32 = i0; nz < i1; nz += 1u) {
      let src_node = static_words[indices_off + nz];
      let wgt = st_f32(weights_off + nz);
      let d = static_words[idelays_off + nz];
      let s0 = (slot_base - d) & Hm1;
      let b0 = sim_f32(ring_off + (s0 * n_nodes + src_node) * B_stride + row);
      cx0 += wgt * b0;
      if (two_step) {
        let s1 = (s0 + 1u) & Hm1;
        let b1 = sim_f32(ring_off + (s1 * n_nodes + src_node) * B_stride + row);
        cx1 += wgt * b1;
      }
    }

    let cscale = sim_f32(p_off + (7u * n_nodes) * B_stride + row);
    sim_store_f32(c0_off + node * B_stride + row, cscale * (cfun_a * cx0 + cfun_b));
    if (two_step) {
      sim_store_f32(c1_off + node * B_stride + row, cscale * (cfun_a * cx1 + cfun_b));
    }
  }
}
