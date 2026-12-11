// Pipeline 0: Broadcast initial r = x[0] across all H_cap ring buffer slots.

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
  let B_batch = ubo.dims.x;
  let B_stride = ubo.dims.y;
  let n_nodes = ubo.dims.z;
  let H_cap = ubo.counts.x;
  let x_off = ubo.sim_off0.x;
  let ring_off = ubo.sim_off1.z;

  let total = pc.v3.x;
  let step_g = num_wg.x * 64u;
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row = tid % B_batch;
    let rem = tid / B_batch;
    let node = rem % n_nodes;
    let slot = rem / n_nodes;
    let val = sim_f32(x_off + node * B_stride + row);
    sim_store_f32(ring_off + (slot * n_nodes + node) * B_stride + row, val);
  }
}
