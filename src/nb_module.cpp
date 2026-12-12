#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "gpu_common.hpp"
#include "cuda_hip_runner.hpp"
#include "metal_runner.hpp"
#include "mpr_sweep.hpp"
#include "vk_runner.hpp"

namespace nb = nanobind;

namespace {

template <typename T>
nb::ndarray<nb::numpy, T> vec_to_ndarray(std::vector<T> &&vec,
                                         std::initializer_list<size_t> shape) {
  auto *heap = new std::vector<T>(std::move(vec));
  nb::capsule owner(heap, [](void *p) noexcept {
    delete static_cast<std::vector<T> *>(p);
  });
  return nb::ndarray<nb::numpy, T>(heap->data(), shape.size(), shape.begin(),
                                   owner);
}

template <typename T>
std::vector<T> copy_1d(const nb::ndarray<const T, nb::ndim<1>, nb::c_contig> &arr) {
  const size_t n = arr.shape(0);
  std::vector<T> out(n);
  if (n > 0u) {
    std::memcpy(out.data(), arr.data(), n * sizeof(T));
  }
  return out;
}

nb::dict result_to_dict(gpulite::MprSweepResult &&res) {
  nb::dict d;
  d["n_sweep"] = res.n_sweep;
  d["n_emit"] = res.n_emit;
  d["n_nodes"] = res.n_nodes;
  d["had_nonfinite"] = vec_to_ndarray<uint8_t>(std::move(res.had_nonfinite),
                                               {res.n_sweep});
  if (res.has_traces) {
    d["traces"] = vec_to_ndarray<float>(
        std::move(res.traces),
        {res.n_sweep, res.n_emit, 2u, res.n_nodes});
  } else {
    d["traces"] = nb::none();
  }
  if (res.has_features) {
    nb::dict feats;
    const size_t ns = res.n_sweep;
    const size_t nn = res.n_nodes;
    feats["mean"] = vec_to_ndarray<double>(std::move(res.mean), {ns, 2u, nn});
    feats["std"] = vec_to_ndarray<double>(std::move(res.std_dev), {ns, 2u, nn});
    feats["skewness"] =
        vec_to_ndarray<double>(std::move(res.skewness), {ns, 2u, nn});
    feats["kurtosis"] =
        vec_to_ndarray<double>(std::move(res.kurtosis), {ns, 2u, nn});
    d["features"] = feats;
  } else {
    d["features"] = nb::none();
  }
  return d;
}

gpulite::MprSweepInputs make_inputs(
    uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes, float dt,
    uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset) {
  gpulite::MprSweepInputs in;
  in.n_sweep = n_sweep;
  in.n_steps = n_steps;
  in.n_nodes = n_nodes;
  in.dt = dt;
  in.istep = istep;
  in.retain_traces = retain_traces;
  in.compute_features = compute_features;
  in.indptr = copy_1d(indptr);
  in.indices = copy_1d(indices);
  in.weights = copy_1d(weights);
  in.idelays = copy_1d(idelays);
  in.cfun_a = cfun_a;
  in.cfun_b = cfun_b;
  in.coupling_scale = copy_1d(coupling_scale);
  in.params = copy_1d(params);
  in.x0 = copy_1d(x0);
  in.noise_active = noise_active;
  in.noise_seed = noise_seed;
  in.nsig = {nsig0, nsig1};
  in.row_seed_offset = row_seed_offset;
  return in;
}

nb::dict py_run_cpu_sweep(
    uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes, float dt,
    uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset) {
  auto in = make_inputs(n_sweep, n_steps, n_nodes, dt, istep, retain_traces,
                        compute_features, indptr, indices, weights, idelays,
                        cfun_a, cfun_b, coupling_scale, params, x0,
                        noise_active, noise_seed, nsig0, nsig1,
                        row_seed_offset);
  gpulite::MprSweepResult res;
  {
    nb::gil_scoped_release release;
    res = gpulite::run_mpr_sweep_cpu(in);
  }
  return result_to_dict(std::move(res));
}

nb::dict py_prepare_gpu_sweep(
    uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes, float dt,
    uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset, uint32_t max_wg_x) {
  auto in = make_inputs(n_sweep, n_steps, n_nodes, dt, istep, retain_traces,
                        compute_features, indptr, indices, weights, idelays,
                        cfun_a, cfun_b, coupling_scale, params, x0,
                        noise_active, noise_seed, nsig0, nsig1,
                        row_seed_offset);
  gpulite::GpuPreparedPlan plan;
  {
    nb::gil_scoped_release release;
    plan = gpulite::prepare_mpr_sweep_gpu(in, max_wg_x);
  }

  nb::dict out;
  out["n_sweep"] = plan.n_sweep;
  out["b_stride"] = plan.b_stride;
  out["n_nodes"] = plan.n_nodes;
  out["n_emit"] = plan.n_emit;
  out["h_cap"] = plan.h_cap;
  out["has_traces"] = plan.has_traces;
  out["has_features"] = plan.has_features;
  out["sim_total_words"] = plan.sim_total_words;
  out["mf_total_words"] = plan.mf_total_words;
  out["out_total_words"] = plan.out_total_words;
  out["flags_total_words"] = plan.flags_total_words;
  out["feat_out_off_words"] = plan.feat_out_off_words;

  const size_t st_len = plan.static_words.size();
  out["static_words"] = vec_to_ndarray<uint32_t>(std::move(plan.static_words), {st_len});
  const size_t sim_init_len = plan.sim_init_words.size();
  out["sim_init_words"] = vec_to_ndarray<uint32_t>(std::move(plan.sim_init_words), {sim_init_len});

  std::vector<uint32_t> ubo_vec(plan.ubo_words.begin(), plan.ubo_words.end());
  out["ubo_words"] = vec_to_ndarray<uint32_t>(std::move(ubo_vec), {32u});

  nb::list chunks_list;
  for (auto &ch : plan.chunks) {
    nb::dict cd;
    cd["n_cmds"] = ch.n_cmds;
    const size_t n_c = ch.n_cmds;
    cd["cmd_meta"] = vec_to_ndarray<uint32_t>(std::move(ch.cmd_meta), {n_c, 3u});
    const size_t pc_len = ch.pc_words.size();
    cd["pc_words"] = vec_to_ndarray<uint32_t>(std::move(ch.pc_words), {pc_len});
    chunks_list.append(cd);
  }
  out["chunks"] = chunks_list;
  return out;
}

nb::dict gpu_device_info_to_dict(const gpulite::GpuDeviceInfo &info) {
  nb::dict d;
  d["backend"] = info.backend;
  d["index"] = info.index;
  d["id"] = info.id;
  d["name"] = info.name;
  d["is_hardware_gpu"] = info.is_hardware_gpu;
  d["supports_fp64"] = info.supports_fp64;
  d["device_local_bytes"] = info.device_local_bytes;
  d["max_storage_binding_bytes"] = info.max_storage_binding_bytes;
  d["max_buffer_bytes"] = info.max_buffer_bytes;
  d["max_wg_x"] = info.max_wg_x;
  return d;
}

nb::dict gpu_timings_to_dict(const gpulite::GpuTimings &tm) {
  nb::dict d;
  d["init_compile_s"] = tm.init_compile_s;
  d["prepare_s"] = tm.prepare_s;
  d["gpu_exec_map_s"] = tm.gpu_exec_map_s;
  d["unpack_s"] = tm.unpack_s;
  return d;
}

nb::list py_available_native_devices() {
  nb::list out;
  auto append_vec = [&](const std::vector<gpulite::GpuDeviceInfo> &devs) {
    for (const auto &dev : devs) {
      out.append(gpu_device_info_to_dict(dev));
    }
  };
  try { append_vec(gpulite::enumerate_metal_devices()); } catch (...) {}
  try { append_vec(gpulite::enumerate_cuda_devices()); } catch (...) {}
  try { append_vec(gpulite::enumerate_hip_devices()); } catch (...) {}
  try { append_vec(gpulite::enumerate_vulkan_devices()); } catch (...) {}
  return out;
}

template <typename FnRun>
nb::dict run_native_gpu_backend(
    FnRun fn_run, uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes,
    float dt, uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset, int device_index) {
  auto in = make_inputs(n_sweep, n_steps, n_nodes, dt, istep, retain_traces,
                        compute_features, indptr, indices, weights, idelays,
                        cfun_a, cfun_b, coupling_scale, params, x0,
                        noise_active, noise_seed, nsig0, nsig1,
                        row_seed_offset);
  gpulite::MprSweepResult res;
  gpulite::GpuTimings tm;
  {
    nb::gil_scoped_release release;
    res = fn_run(in, device_index, &tm);
  }
  nb::dict out = result_to_dict(std::move(res));
  out["timings"] = gpu_timings_to_dict(tm);
  out["gpu_batch_size"] = tm.gpu_batch_size;
  out["device_name"] = tm.device_name;
  return out;
}

nb::dict py_run_vulkan_sweep(
    uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes, float dt,
    uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset, int device_index) {
  return run_native_gpu_backend(
      gpulite::run_mpr_sweep_vulkan, n_sweep, n_steps, n_nodes, dt, istep,
      retain_traces, compute_features, indptr, indices, weights, idelays,
      cfun_a, cfun_b, coupling_scale, params, x0, noise_active, noise_seed,
      nsig0, nsig1, row_seed_offset, device_index);
}

nb::dict py_run_metal_sweep(
    uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes, float dt,
    uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset, int device_index) {
  return run_native_gpu_backend(
      gpulite::run_mpr_sweep_metal, n_sweep, n_steps, n_nodes, dt, istep,
      retain_traces, compute_features, indptr, indices, weights, idelays,
      cfun_a, cfun_b, coupling_scale, params, x0, noise_active, noise_seed,
      nsig0, nsig1, row_seed_offset, device_index);
}

nb::dict py_run_cuda_sweep(
    uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes, float dt,
    uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset, int device_index) {
  return run_native_gpu_backend(
      gpulite::run_mpr_sweep_cuda, n_sweep, n_steps, n_nodes, dt, istep,
      retain_traces, compute_features, indptr, indices, weights, idelays,
      cfun_a, cfun_b, coupling_scale, params, x0, noise_active, noise_seed,
      nsig0, nsig1, row_seed_offset, device_index);
}

nb::dict py_run_hip_sweep(
    uint32_t n_sweep, uint32_t n_steps, uint32_t n_nodes, float dt,
    uint32_t istep, bool retain_traces, bool compute_features,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indptr,
    const nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig> &indices,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &weights,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &idelays,
    float cfun_a, float cfun_b,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &coupling_scale,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &params,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &x0,
    bool noise_active, uint64_t noise_seed, float nsig0, float nsig1,
    uint64_t row_seed_offset, int device_index) {
  return run_native_gpu_backend(
      gpulite::run_mpr_sweep_hip, n_sweep, n_steps, n_nodes, dt, istep,
      retain_traces, compute_features, indptr, indices, weights, idelays,
      cfun_a, cfun_b, coupling_scale, params, x0, noise_active, noise_seed,
      nsig0, nsig1, row_seed_offset, device_index);
}

template <typename FnRun>
nb::dict run_tape_backend(
    FnRun fn_run, const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &static_f,
    const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &sim_init_f,
    const nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig> &cmd_meta,
    const nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig> &pc_words,
    uint32_t sim_total, uint32_t mf_total, uint32_t out_total, int device_index) {
  gpulite::GpuTapeIn in;
  in.static_words.resize(static_f.shape(0));
  if (!in.static_words.empty()) std::memcpy(in.static_words.data(), static_f.data(), static_f.shape(0) * 4u);
  in.sim_init_words.resize(sim_init_f.shape(0));
  if (!in.sim_init_words.empty()) std::memcpy(in.sim_init_words.data(), sim_init_f.data(), sim_init_f.shape(0) * 4u);
  in.cmd_meta.assign(cmd_meta.data(), cmd_meta.data() + cmd_meta.shape(0) * 3u);
  in.pc_words.assign(pc_words.data(), pc_words.data() + pc_words.shape(0) * 64u);
  in.sim_total_words = sim_total;
  in.mf_total_words = mf_total;
  in.out_total_words = out_total;
  gpulite::GpuTapeOut out;
  gpulite::GpuTimings tm;
  {
    nb::gil_scoped_release release;
    out = fn_run(in, device_index, &tm);
  }
  nb::dict d;
  std::vector<float> o(out.out_words.size());
  if (!o.empty()) std::memcpy(o.data(), out.out_words.data(), o.size() * 4u);
  d["out"] = vec_to_ndarray<float>(std::move(o), {out.out_words.size()});
  d["timings"] = gpu_timings_to_dict(tm);
  d["device_name"] = tm.device_name;
  return d;
}

#define GPULITE_TAPE_BINDING(NAME, FN)                                                         \
  nb::dict NAME(const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &s,                  \
                const nb::ndarray<const float, nb::ndim<1>, nb::c_contig> &i,                  \
                const nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig> &m,               \
                const nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig> &p,               \
                uint32_t st, uint32_t mt, uint32_t ot, int dev) {                              \
    return run_tape_backend(FN, s, i, m, p, st, mt, ot, dev);                                  \
  }
GPULITE_TAPE_BINDING(py_run_tape_vulkan, gpulite::run_tape_vulkan)
GPULITE_TAPE_BINDING(py_run_tape_metal, gpulite::run_tape_metal)
GPULITE_TAPE_BINDING(py_run_tape_cuda, gpulite::run_tape_cuda)
GPULITE_TAPE_BINDING(py_run_tape_hip, gpulite::run_tape_hip)

nb::dict py_unpack_gpu_sweep(
    uint32_t n_sweep, uint32_t n_emit, uint32_t n_nodes, bool retain_traces,
    bool compute_features, uint32_t feat_out_off_words,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &out_words,
    const nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig> &flags_words) {
  auto res = gpulite::unpack_mpr_sweep_gpu(
      n_sweep, n_emit, n_nodes, retain_traces, compute_features,
      feat_out_off_words, out_words.data(), out_words.shape(0),
      flags_words.data(), flags_words.shape(0));
  return result_to_dict(std::move(res));
}

std::string build_arch() {
#if defined(__EMSCRIPTEN__)
#if defined(__wasm_simd128__)
  return "wasm32-simd128";
#else
  return "wasm32";
#endif
#elif defined(__AVX2__)
  return "x86_64-avx2";
#elif defined(__aarch64__)
  return "arm64-neon";
#else
  return "host";
#endif
}

}  // namespace

NB_MODULE(_gpulite_cpp, m) {
  m.doc() = "C++17 SIMD CPU and WebGPU planner extension for gpulite MPR sweeps";
  m.def("build_arch", &build_arch);
  m.def("compute_max_batch_size", &gpulite::compute_max_batch_size,
        nb::arg("n_nodes"), nb::arg("h_cap"), nb::arg("n_emit"),
        nb::arg("retain_traces"), nb::arg("compute_features"),
        nb::arg("max_binding_bytes"), nb::arg("max_buffer_bytes"),
        nb::arg("desired_rows"));
  m.def("available_native_devices", &py_available_native_devices);
  m.def("run_cpu_sweep", &py_run_cpu_sweep);
  m.def("run_vulkan_sweep", &py_run_vulkan_sweep);
  m.def("run_metal_sweep", &py_run_metal_sweep);
  m.def("run_cuda_sweep", &py_run_cuda_sweep);
  m.def("run_hip_sweep", &py_run_hip_sweep);
  m.def("run_tape_vulkan", &py_run_tape_vulkan);
  m.def("run_tape_metal", &py_run_tape_metal);
  m.def("run_tape_cuda", &py_run_tape_cuda);
  m.def("run_tape_hip", &py_run_tape_hip);
  m.def("prepare_gpu_sweep", &py_prepare_gpu_sweep);
  m.def("unpack_gpu_sweep", &py_unpack_gpu_sweep);
}
