// Pipeline 2: Fused 1-step / 2-step Heun Montbrio-Pazo-Roxin + Philox4x32-10 additive noise.
// pc.v0 = (n_sub, ring_slot0, write_mid_xi, use_c1_when_1step)
// pc.v1 = (step_lo, step_hi, 0, 0)
// pc.v3.x = total_threads (n_nodes * B_batch)

fn eval_mpr(tau: f32, I: f32, Delta: f32, J: f32, eta: f32, cr: f32,
            r: f32, V: f32, c0: f32) -> vec2<f32> {
  let inv_tau = 1.0 / tau;
  let pi_tau_r = TVB_PI_F * tau * r;
  let dr = inv_tau * (Delta / (tau * TVB_PI_F) + 2.0 * r * V);
  let dV = inv_tau * (V * V - pi_tau_r * pi_tau_r + eta + J * tau * r + I + cr * c0);
  return vec2<f32>(dr, dV);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
  let B_batch = ubo.dims.x;
  let B_stride = ubo.dims.y;
  let n_nodes = ubo.dims.z;
  let H_cap = ubo.counts.x;
  let Hm1 = H_cap - 1u;

  let noise_active = ubo.flags.x != 0u;
  let dt = bitcast<f32>(ubo.flags.z);
  let dt_half = 0.5 * dt;
  let nsig_off = ubo.st_off.z;

  let x_off = ubo.sim_off0.x;
  let xi_off = ubo.sim_off0.y;
  let c0_off = ubo.sim_off0.z;
  let c1_off = ubo.sim_off0.w;
  let p_off = ubo.sim_off1.x;
  let pkey_off = ubo.sim_off1.y;
  let ring_off = ubo.sim_off1.z;

  let n_sub = pc.v0.x;
  let ring_slot0 = pc.v0.y;
  let write_mid_xi = pc.v0.z != 0u;
  let use_c1_for_single = pc.v0.w != 0u;
  let step0_lo = pc.v1.x;
  let step0_hi = pc.v1.y;

  var g0: f32 = 0.0;
  var g1: f32 = 0.0;
  if (noise_active) {
    let sqrt_dt = sqrt(dt);
    g0 = sqrt(2.0 * st_f32(nsig_off + 0u)) * sqrt_dt;
    g1 = sqrt(2.0 * st_f32(nsig_off + 1u)) * sqrt_dt;
  }

  let sv_stride = n_nodes * B_stride;
  let total = pc.v3.x;
  let step_g = num_wg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row = tid % B_batch;
    let node = tid / B_batch;

    let pk = p_off + node * 7u * B_stride + row;
    let tau   = sim_f32(pk + 0u * B_stride);
    let I     = sim_f32(pk + 1u * B_stride);
    let Delta = sim_f32(pk + 2u * B_stride);
    let J     = sim_f32(pk + 3u * B_stride);
    let eta   = sim_f32(pk + 4u * B_stride);
    let cr    = sim_f32(pk + 5u * B_stride);

    let nb = node * B_stride + row;
    var xr = sim_f32(x_off + nb);
    var xV = sim_f32(x_off + sv_stride + nb);

    var pkey = vec2<u32>(0u, 0u);
    if (noise_active) {
      pkey = vec2<u32>(sim_words[pkey_off + row],
                       sim_words[pkey_off + B_stride + row]);
    }

    for (var sub: u32 = 0u; sub < n_sub; sub += 1u) {
      let use_c1 = (sub == 1u) || (n_sub == 1u && use_c1_for_single);
      let c_cur = sim_f32(select(c0_off, c1_off, use_c1) + nb);

      var nzr: f32 = 0.0;
      var nzV: f32 = 0.0;
      if (noise_active) {
        let slo = step0_lo + sub;
        let shi = step0_hi + select(0u, 1u, slo < step0_lo);
        let e0 = node;
        let e1 = n_nodes + node;
        nzr = g0 * philox4x32_normal_1_f32(vec4<u32>(slo, shi, e0 >> 2u, 0u), pkey, e0 & 3u);
        nzV = g1 * philox4x32_normal_1_f32(vec4<u32>(slo, shi, e1 >> 2u, 0u), pkey, e1 & 3u);
      }

      let d1 = eval_mpr(tau, I, Delta, J, eta, cr, xr, xV, c_cur);
      let er = f32_clamp_lo_nan_safe(xr + dt * d1.x + nzr, 0.0);
      let eV = xV + dt * d1.y + nzV;
      let d2 = eval_mpr(tau, I, Delta, J, eta, cr, er, eV, c_cur);

      xr = f32_clamp_lo_nan_safe(xr + dt_half * (d1.x + d2.x) + nzr, 0.0);
      xV = xV + dt_half * (d1.y + d2.y) + nzV;

      if (!f32_isfinite(xr) || !f32_isfinite(xV)) {
        atomicOr(&flags_words[row], 1u);
      }

      let rslot = (ring_slot0 + sub) & Hm1;
      sim_store_f32(ring_off + (rslot * n_nodes + node) * B_stride + row, xr);

      if (n_sub == 2u && sub == 0u && write_mid_xi) {
        sim_store_f32(xi_off + nb, xr);
        sim_store_f32(xi_off + sv_stride + nb, xV);
      }
    }

    sim_store_f32(x_off + nb, xr);
    sim_store_f32(x_off + sv_stride + nb, xV);
  }
}
