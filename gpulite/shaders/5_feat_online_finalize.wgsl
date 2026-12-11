// Pipeline 5: Finalize (mean, std, skewness, kurtosis) in ds64 -> IEEE-754 binary64 uvec2 in OutArena.
// pc.v0.x = n_emit_actual, pc.v3.x = total_threads (2 * n_nodes * B_batch)

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>) {
  let B_batch = ubo.dims.x;
  let B_stride = ubo.dims.y;
  let n_elem = 2u * ubo.dims.z;
  let stride_sr = n_elem * B_stride;
  let n_emit = pc.v0.x;

  let feat_off = ubo.sim_off1.w;
  let feat_online_off = ubo.mf_out_off.z;
  let feat_bad_off = ubo.mf_out_off.w;

  let inv_n = select(ds64_zero(), ds64_div(ds64_one(), ds64_from_u32(n_emit)), n_emit > 0u);
  let scipy_res = vec2<f32>(1.0e-15, 0.0);
  let three = vec2<f32>(3.0, 0.0);
  let nan_v = ds64_nan();
  let row_elems = B_batch * n_elem;

  let total = pc.v3.x;
  let step_g = num_wg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row = tid % B_batch;
    let e = tid / B_batch;
    let sr_idx = e * B_stride + row;
    let bad = (n_emit == 0u) || (mf_words[feat_bad_off + sr_idx] != 0u);

    let out_base = feat_off + (row * n_elem + e) * 2u;
    let stride_out = row_elems * 2u;

    if (bad) {
      out_store_f64_bits(out_base + 0u * stride_out, nan_v);
      out_store_f64_bits(out_base + 1u * stride_out, nan_v);
      out_store_f64_bits(out_base + 2u * stride_out, nan_v);
      out_store_f64_bits(out_base + 3u * stride_out, nan_v);
      continue;
    }

    let mu = mf_ds64(feat_online_off + (0u * stride_sr + sr_idx) * 2u);
    let m2 = ds64_mul(mf_ds64(feat_online_off + (1u * stride_sr + sr_idx) * 2u), inv_n);
    let m3 = ds64_mul(mf_ds64(feat_online_off + (2u * stride_sr + sr_idx) * 2u), inv_n);
    let m4 = ds64_mul(mf_ds64(feat_online_off + (3u * stride_sr + sr_idx) * 2u), inv_n);

    let sig = select(ds64_zero(), ds64_sqrt(m2), ds64_gt(m2, ds64_zero()));
    let thr = ds64_mul(scipy_res, mu);
    var skew = nan_v;
    var kurt = nan_v;
    if (n_emit > 1u && ds64_gt(m2, ds64_sq(thr))) {
      skew = ds64_div(m3, ds64_mul(m2, sig));
      kurt = ds64_sub(ds64_div(m4, ds64_sq(m2)), three);
    }

    out_store_f64_bits(out_base + 0u * stride_out, mu);
    out_store_f64_bits(out_base + 1u * stride_out, sig);
    out_store_f64_bits(out_base + 2u * stride_out, skew);
    out_store_f64_bits(out_base + 3u * stride_out, kurt);
  }
}
