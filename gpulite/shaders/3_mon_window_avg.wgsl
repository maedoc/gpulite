// Pipeline 3: TemporalAverage monitor (ds64 accumulation across istep window).
// pc.v0 = (two_sample, emit, emit_idx, 0), pc.v3.x = total_threads (2 * n_nodes * B_batch)

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
  let B_batch = ubo.dims.x;
  let B_stride = ubo.dims.y;
  let n_nodes = ubo.dims.z;
  let n_elem = 2u * n_nodes;

  let istep = ubo.counts.y;
  let n_emit = ubo.counts.z;
  let retain_traces = ubo.counts.w != 0u;

  let x_off = ubo.sim_off0.x;
  let xi_off = ubo.sim_off0.y;
  let mon_accum_off = ubo.mf_out_off.x;
  let mon_stag_off = ubo.mf_out_off.y;

  let two_sample = pc.v0.x != 0u;
  let emit = pc.v0.y != 0u;
  let emit_idx = pc.v0.z;
  let inv_istep = ds64_div(ds64_one(), ds64_from_u32(istep));

  let total = pc.v3.x;
  let step_g = num_wg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row = tid % B_batch;
    let e = tid / B_batch;
    let idx = e * B_stride + row;
    let aoff = mon_accum_off + idx * 2u;

    var acc = mf_ds64(aoff);
    if (two_sample) {
      let s0 = sim_f32(xi_off + idx);
      let s1 = sim_f32(x_off + idx);
      acc = ds64_add(ds64_add(acc, ds64_from_f32(s0)), ds64_from_f32(s1));
    } else {
      let s0 = sim_f32(x_off + idx);
      acc = ds64_add(acc, ds64_from_f32(s0));
    }

    if (emit) {
      let avg = ds64_to_f32(ds64_mul(acc, inv_istep));
      mf_store_f32(mon_stag_off + idx, avg);
      if (retain_traces && emit_idx < n_emit) {
        out_store_f32((row * n_emit + emit_idx) * n_elem + e, avg);
      }
      mf_store_ds64(aoff, ds64_zero());
    } else {
      mf_store_ds64(aoff, acc);
    }
  }
}
