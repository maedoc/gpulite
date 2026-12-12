// Bulk copy: mode 0 static->sim, 1 sim->out, 2 sim->sim.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let mode = pc.v0.x; let so = pc.v0.y; let d_o = pc.v0.z;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;
  for (var i: u32 = gid.x; i < total; i += step_g) {
    if (mode == 0u) { sim_words[d_o + i] = static_words[so + i]; }
    else if (mode == 1u) { out_words[d_o + i] = sim_words[so + i]; }
    else { sim_words[d_o + i] = sim_words[so + i]; }
  }
}
