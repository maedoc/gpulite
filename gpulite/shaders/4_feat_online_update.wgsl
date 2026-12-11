// Pipeline 4: 1-pass Pebay ds64 online moment accumulation (mu, M2, M3, M4).
// pc.v0.x = t_rel (0 .. n_emit - 1), pc.v3.x = total_threads (2 * n_nodes * B_batch)

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
  let B_batch = ubo.dims.x;
  let B_stride = ubo.dims.y;
  let n_elem = 2u * ubo.dims.z;
  let stride_sr = n_elem * B_stride;

  let mon_stag_off = ubo.mf_out_off.y;
  let feat_online_off = ubo.mf_out_off.z;
  let feat_bad_off = ubo.mf_out_off.w;
  let t_rel = pc.v0.x;

  let total = pc.v3.x;
  let step_g = num_wg.x * 64u;

  if (t_rel == 0u) {
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row = tid % B_batch;
      let e = tid / B_batch;
      let sr_idx = e * B_stride + row;
      let xf = mf_f32(mon_stag_off + sr_idx);
      let x = ds64_from_f32(xf);
      let bad = !f32_isfinite(xf);
      mf_words[feat_bad_off + sr_idx] = select(0u, 1u, bad);
      mf_store_ds64(feat_online_off + (0u * stride_sr + sr_idx) * 2u, x);
      mf_store_ds64(feat_online_off + (1u * stride_sr + sr_idx) * 2u, ds64_zero());
      mf_store_ds64(feat_online_off + (2u * stride_sr + sr_idx) * 2u, ds64_zero());
      mf_store_ds64(feat_online_off + (3u * stride_sr + sr_idx) * 2u, ds64_zero());
    }
    return;
  }

  let n0 = ds64_from_u32(t_rel);
  let n1 = ds64_from_u32(t_rel + 1u);
  let inv_n1 = ds64_div(ds64_one(), n1);
  let three = vec2<f32>(3.0, 0.0);
  let four = vec2<f32>(4.0, 0.0);
  let six = vec2<f32>(6.0, 0.0);
  let c4 = ds64_add(ds64_sub(ds64_sq(n1), ds64_mul(three, n1)), three);
  let c3 = ds64_sub(n1, ds64_two());

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row = tid % B_batch;
    let e = tid / B_batch;
    let sr_idx = e * B_stride + row;
    let xf = mf_f32(mon_stag_off + sr_idx);
    let x = ds64_from_f32(xf);
    if (!f32_isfinite(xf)) {
      mf_words[feat_bad_off + sr_idx] = 1u;
    }

    let mu = mf_ds64(feat_online_off + (0u * stride_sr + sr_idx) * 2u);
    let m2 = mf_ds64(feat_online_off + (1u * stride_sr + sr_idx) * 2u);
    let m3 = mf_ds64(feat_online_off + (2u * stride_sr + sr_idx) * 2u);
    let m4 = mf_ds64(feat_online_off + (3u * stride_sr + sr_idx) * 2u);

    let delta = ds64_sub(x, mu);
    let delta_n = ds64_mul(delta, inv_n1);
    let delta_n2 = ds64_sq(delta_n);
    let term1 = ds64_mul(delta, ds64_mul(delta_n, n0));

    let new_mu = ds64_add(mu, delta_n);
    let new_m4 = ds64_add(
        m4,
        ds64_sub(
            ds64_add(ds64_mul(ds64_mul(term1, delta_n2), c4),
                     ds64_mul(six, ds64_mul(delta_n2, m2))),
            ds64_mul(four, ds64_mul(delta_n, m3))));
    let new_m3 = ds64_sub(
        ds64_add(m3, ds64_mul(ds64_mul(term1, delta_n), c3)),
        ds64_mul(three, ds64_mul(delta_n, m2)));
    let new_m2 = ds64_add(m2, term1);

    if (!ds64_isfinite(new_m2) || !ds64_isfinite(new_m3) || !ds64_isfinite(new_m4)) {
      mf_words[feat_bad_off + sr_idx] = 1u;
    }

    mf_store_ds64(feat_online_off + (0u * stride_sr + sr_idx) * 2u, new_mu);
    mf_store_ds64(feat_online_off + (1u * stride_sr + sr_idx) * 2u, new_m2);
    mf_store_ds64(feat_online_off + (2u * stride_sr + sr_idx) * 2u, new_m3);
    mf_store_ds64(feat_online_off + (3u * stride_sr + sr_idx) * 2u, new_m4);
  }
}
