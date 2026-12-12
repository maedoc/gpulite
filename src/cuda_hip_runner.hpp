#pragma once
// Self-contained runtime-loaded CUDA (Driver API + NVRTC) and HIP (ROCm + HIPRTC)
// GPU compute executors for gpulite MPR sweeps.
// Zero compile-time CUDA or ROCm SDK dependency via dlopen / LoadLibraryA.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu_common.hpp"
#include "mpr_sweep.hpp"

#if defined(__EMSCRIPTEN__)

namespace gpulite {

inline std::vector<GpuDeviceInfo> enumerate_cuda_devices() { return {}; }
inline std::vector<GpuDeviceInfo> enumerate_hip_devices() { return {}; }

inline MprSweepResult run_mpr_sweep_cuda(
    const MprSweepInputs &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native CUDA backend is unavailable under Emscripten WASM");
}

inline MprSweepResult run_mpr_sweep_hip(
    const MprSweepInputs &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native HIP backend is unavailable under Emscripten WASM");
}

inline GpuTapeOut run_tape_cuda(const GpuTapeIn &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native CUDA backend is unavailable under Emscripten WASM");
}

inline GpuTapeOut run_tape_hip(const GpuTapeIn &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native HIP backend is unavailable under Emscripten WASM");
}

}  // namespace gpulite

#else  // !__EMSCRIPTEN__

#include "cuda_hip_dl_kernels.hpp"
#include "cuda_hip_kernels.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <dlfcn.h>
#endif

namespace gpulite {
namespace gpu_dyn {

#if defined(_WIN32) && !defined(_WIN64)
#define GPULITE_GPU_CALL __stdcall
#else
#define GPULITE_GPU_CALL
#endif

struct HostDirectoryUBO {
  uint32_t dims[4];
  uint32_t counts[4];
  uint32_t flags[4];
  uint32_t misc[4];
  uint32_t st_off[4];
  uint32_t sim_off0[4];
  uint32_t sim_off1[4];
  uint32_t mf_out_off[4];
};
static_assert(sizeof(HostDirectoryUBO) == 128u, "DirectoryUBO must be 128 bytes");

struct HostPushConstants {
  uint32_t v0[4];
  uint32_t v1[4];
  uint32_t v2[4];
  uint32_t v3[4];
};
static_assert(sizeof(HostPushConstants) == 64u, "PushConstants must be 64 bytes");

inline constexpr const char *kKernelNames[6] = {
    "k0_ring_init",
    "k1_proj_csr_2step",
    "k2_mpr_heun_fused",
    "k3_mon_window_avg",
    "k4_feat_online_update",
    "k5_feat_online_finalize",
};

inline void *open_lib_any(const std::vector<std::string> &candidates) {
  for (const auto &path : candidates) {
    if (path.empty()) continue;
#if defined(_WIN32)
    HMODULE h = LoadLibraryA(path.c_str());
    if (h != nullptr) return static_cast<void *>(h);
#else
    void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h != nullptr) return h;
#endif
  }
  return nullptr;
}

template <typename Fn>
inline bool load_sym(void *lib, const char *name, Fn &out) {
  if (lib == nullptr) return false;
#if defined(_WIN32)
  FARPROC p = GetProcAddress(static_cast<HMODULE>(lib), name);
  std::memcpy(&out, &p, sizeof(p));
#else
  void *p = dlsym(lib, name);
  std::memcpy(&out, &p, sizeof(p));
#endif
  return out != nullptr;
}

template <typename Fn>
inline bool load_sym_either(void *lib, const char *primary,
                            const char *fallback, Fn &out) {
  return load_sym(lib, primary, out) || load_sym(lib, fallback, out);
}

inline void append_dir_matches(const std::string &dir,
                               const std::string &prefix,
                               std::vector<std::string> &out) {
#if !defined(_WIN32)
  DIR *dp = opendir(dir.c_str());
  if (dp == nullptr) return;
  std::vector<std::string> hits;
  struct dirent *ent = nullptr;
  while ((ent = readdir(dp)) != nullptr) {
    std::string fname(ent->d_name);
    if (fname.rfind(prefix, 0u) == 0u) {
      hits.push_back(dir + "/" + fname);
    }
  }
  closedir(dp);
  std::sort(hits.begin(), hits.end());
  for (const auto &h : hits) {
    out.push_back(h);
  }
#else
  std::string pat = dir + "\\" + prefix + "*.dll";
  WIN32_FIND_DATAA fd;
  HANDLE h = FindFirstFileA(pat.c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) return;
  std::vector<std::string> hits;
  do {
    hits.push_back(dir + "\\" + fd.cFileName);
  } while (FindNextFileA(h, &fd));
  FindClose(h);
  std::sort(hits.begin(), hits.end());
  for (const auto &item : hits) {
    out.push_back(item);
  }
#endif
}

// =========================================================================
// CUDA Driver API + NVRTC
// =========================================================================
namespace cuda_rt {

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUcontext = void *;
using CUmodule = void *;
using CUfunction = void *;
using CUstream = void *;
using nvrtcResult = int;
using nvrtcProgram = void *;

struct CudaApi {
  void *cuda_lib = nullptr;
  void *nvrtc_lib = nullptr;
  bool ok = false;

  CUresult(GPULITE_GPU_CALL *cuInit)(unsigned int) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuDeviceGetCount)(int *) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuDeviceGet)(CUdevice *, int) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuDeviceGetName)(char *, int, CUdevice) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuDeviceTotalMem)(size_t *, CUdevice) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuDeviceGetAttribute)(int *, int, CUdevice) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuModuleLoadData)(CUmodule *, const void *) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuStreamCreate)(CUstream *, unsigned int) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuMemAlloc)(CUdeviceptr *, size_t) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuMemFree)(CUdeviceptr) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuLaunchKernel)(
      CUfunction, unsigned int, unsigned int, unsigned int,
      unsigned int, unsigned int, unsigned int,
      unsigned int, CUstream, void **, void **) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuStreamSynchronize)(CUstream) = nullptr;
  CUresult(GPULITE_GPU_CALL *cuGetErrorString)(CUresult, const char **) = nullptr;

  nvrtcResult(GPULITE_GPU_CALL *nvrtcCreateProgram)(
      nvrtcProgram *, const char *, const char *, int, const char **, const char **) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcDestroyProgram)(nvrtcProgram *) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcCompileProgram)(
      nvrtcProgram, int, const char **) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcGetProgramLogSize)(nvrtcProgram, size_t *) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcGetProgramLog)(nvrtcProgram, char *) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcGetPTXSize)(nvrtcProgram, size_t *) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcGetPTX)(nvrtcProgram, char *) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcGetCUBINSize)(nvrtcProgram, size_t *) = nullptr;
  nvrtcResult(GPULITE_GPU_CALL *nvrtcGetCUBIN)(nvrtcProgram, char *) = nullptr;
  const char *(GPULITE_GPU_CALL *nvrtcGetErrorString)(nvrtcResult) = nullptr;

  CudaApi() {
#if defined(_WIN32)
    cuda_lib = open_lib_any({"nvcuda.dll"});
    std::vector<std::string> nvrtc_cands = {
        "nvrtc64_130_0.dll", "nvrtc64_128_0.dll", "nvrtc64_126_0.dll",
        "nvrtc64_125_0.dll", "nvrtc64_124_0.dll", "nvrtc64_123_0.dll",
        "nvrtc64_122_0.dll", "nvrtc64_121_0.dll", "nvrtc64_120_0.dll",
        "nvrtc64_118_0.dll", "nvrtc64_112_0.dll",
    };
    if (const char *cp = std::getenv("CUDA_PATH")) {
      append_dir_matches(std::string(cp) + "\\bin", "nvrtc64_", nvrtc_cands);
    }
    nvrtc_lib = open_lib_any(nvrtc_cands);
#else
    cuda_lib = open_lib_any({"libcuda.so.1", "libcuda.so"});
    std::vector<std::string> nvrtc_cands = {
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "libnvrtc.so.11.2",
        "libnvrtc.so",
    };
    if (const char *ch = std::getenv("CUDA_HOME")) {
      append_dir_matches(std::string(ch) + "/lib64", "libnvrtc.so", nvrtc_cands);
    }
    if (const char *cp = std::getenv("CUDA_PATH")) {
      append_dir_matches(std::string(cp) + "/lib64", "libnvrtc.so", nvrtc_cands);
    }
    append_dir_matches("/usr/local/cuda/lib64", "libnvrtc.so", nvrtc_cands);
    append_dir_matches("/usr/lib/x86_64-linux-gnu", "libnvrtc.so", nvrtc_cands);
    append_dir_matches("/usr/lib/aarch64-linux-gnu", "libnvrtc.so", nvrtc_cands);
    nvrtc_lib = open_lib_any(nvrtc_cands);
#endif
    if (cuda_lib == nullptr || nvrtc_lib == nullptr) return;

    const bool syms_ok =
        load_sym(cuda_lib, "cuInit", cuInit) &&
        load_sym(cuda_lib, "cuDeviceGetCount", cuDeviceGetCount) &&
        load_sym(cuda_lib, "cuDeviceGet", cuDeviceGet) &&
        load_sym(cuda_lib, "cuDeviceGetName", cuDeviceGetName) &&
        load_sym_either(cuda_lib, "cuDeviceTotalMem_v2", "cuDeviceTotalMem", cuDeviceTotalMem) &&
        load_sym(cuda_lib, "cuDeviceGetAttribute", cuDeviceGetAttribute) &&
        load_sym(cuda_lib, "cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain) &&
        load_sym(cuda_lib, "cuCtxSetCurrent", cuCtxSetCurrent) &&
        load_sym(cuda_lib, "cuModuleLoadData", cuModuleLoadData) &&
        load_sym(cuda_lib, "cuModuleGetFunction", cuModuleGetFunction) &&
        load_sym(cuda_lib, "cuStreamCreate", cuStreamCreate) &&
        load_sym_either(cuda_lib, "cuMemAlloc_v2", "cuMemAlloc", cuMemAlloc) &&
        load_sym_either(cuda_lib, "cuMemFree_v2", "cuMemFree", cuMemFree) &&
        load_sym_either(cuda_lib, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync", cuMemcpyHtoDAsync) &&
        load_sym_either(cuda_lib, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync", cuMemcpyDtoHAsync) &&
        load_sym(cuda_lib, "cuMemsetD32Async", cuMemsetD32Async) &&
        load_sym(cuda_lib, "cuLaunchKernel", cuLaunchKernel) &&
        load_sym(cuda_lib, "cuStreamSynchronize", cuStreamSynchronize) &&
        load_sym(nvrtc_lib, "nvrtcCreateProgram", nvrtcCreateProgram) &&
        load_sym(nvrtc_lib, "nvrtcDestroyProgram", nvrtcDestroyProgram) &&
        load_sym(nvrtc_lib, "nvrtcCompileProgram", nvrtcCompileProgram) &&
        load_sym(nvrtc_lib, "nvrtcGetProgramLogSize", nvrtcGetProgramLogSize) &&
        load_sym(nvrtc_lib, "nvrtcGetProgramLog", nvrtcGetProgramLog) &&
        load_sym(nvrtc_lib, "nvrtcGetPTXSize", nvrtcGetPTXSize) &&
        load_sym(nvrtc_lib, "nvrtcGetPTX", nvrtcGetPTX);

    load_sym(cuda_lib, "cuGetErrorString", cuGetErrorString);
    load_sym(nvrtc_lib, "nvrtcGetCUBINSize", nvrtcGetCUBINSize);
    load_sym(nvrtc_lib, "nvrtcGetCUBIN", nvrtcGetCUBIN);
    load_sym(nvrtc_lib, "nvrtcGetErrorString", nvrtcGetErrorString);

    if (!syms_ok) return;
    if (cuInit(0u) != 0) return;
    ok = true;
  }

  std::string err_str(CUresult r) const {
    const char *s = nullptr;
    if (cuGetErrorString != nullptr && cuGetErrorString(r, &s) == 0 && s != nullptr) {
      return std::string(s);
    }
    return "CUresult=" + std::to_string(r);
  }
};

inline const CudaApi &api() {
  static const CudaApi *a = new CudaApi();
  return *a;
}

inline void cu_check(CUresult r, const char *what) {
  if (r != 0) {
    throw std::runtime_error(std::string(what) + " failed (" + api().err_str(r) + ")");
  }
}

struct CudaDeviceRunner {
  int device_index = 0;
  std::string device_name;
  uint64_t total_mem_bytes = 0u;
  uint32_t max_wg_x = 65535u;
  std::mutex mtx;

  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  CUmodule mod = nullptr;
  CUstream stream = nullptr;
  CUfunction fns[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  CUmodule dl_mod = nullptr;
  CUfunction dl_fns[12] = {};
  bool dl_ready = false;
  const CUfunction *cur_fns = nullptr;
  uint32_t cur_n = 6u;
  int cc_major = 7, cc_minor = 0;

  CUdeviceptr d_static = 0u, d_sim = 0u, d_mf = 0u, d_out = 0u, d_flags = 0u;
  size_t cap_static = 0u, cap_sim = 0u, cap_mf = 0u, cap_out = 0u, cap_flags = 0u;
  std::vector<uint32_t> host_out;
  std::vector<uint32_t> host_flags;

  void ensure_dev_buf(CUdeviceptr &ptr, size_t &cap, size_t req_bytes) {
    const size_t target = std::max<size_t>(req_bytes, 256u);
    if (ptr != 0u && cap >= target) return;
    if (ptr != 0u) {
      api().cuMemFree(ptr);
      ptr = 0u;
      cap = 0u;
    }
    size_t alloc = target + target / 4u;
    alloc = std::max<size_t>((alloc + 255u) & ~size_t(255u), 256u);
    cu_check(api().cuMemAlloc(&ptr, alloc), "cuMemAlloc");
    cap = alloc;
  }

  std::string compile_with_nvrtc(const std::string &ksrc, const char *arch_flag, bool use_cubin,
                                 std::vector<char> &image_out) {
    nvrtcProgram prog = nullptr;
    nvrtcResult nr = api().nvrtcCreateProgram(
        &prog, ksrc.c_str(), "gpulite_kernels.cu", 0, nullptr, nullptr);
    if (nr != 0 || prog == nullptr) {
      return "nvrtcCreateProgram failed";
    }
    const char *opts[1] = {arch_flag};
    nr = api().nvrtcCompileProgram(prog, 1, opts);
    size_t log_sz = 0u;
    api().nvrtcGetProgramLogSize(prog, &log_sz);
    std::string log(log_sz, '\0');
    if (log_sz > 0u) {
      api().nvrtcGetProgramLog(prog, log.data());
    }
    if (nr != 0) {
      api().nvrtcDestroyProgram(&prog);
      return std::string("NVRTC compile failed (") + arch_flag + "): " + log;
    }
    if (use_cubin && api().nvrtcGetCUBINSize != nullptr && api().nvrtcGetCUBIN != nullptr) {
      size_t sz = 0u;
      if (api().nvrtcGetCUBINSize(prog, &sz) == 0 && sz > 0u) {
        image_out.resize(sz);
        if (api().nvrtcGetCUBIN(prog, image_out.data()) == 0) {
          api().nvrtcDestroyProgram(&prog);
          return {};
        }
      }
    }
    size_t ptx_sz = 0u;
    if (api().nvrtcGetPTXSize(prog, &ptx_sz) != 0 || ptx_sz == 0u) {
      api().nvrtcDestroyProgram(&prog);
      return "nvrtcGetPTXSize failed";
    }
    image_out.resize(ptx_sz);
    if (api().nvrtcGetPTX(prog, image_out.data()) != 0) {
      api().nvrtcDestroyProgram(&prog);
      return "nvrtcGetPTX failed";
    }
    api().nvrtcDestroyProgram(&prog);
    return {};
  }

  CUmodule load_module(const std::string &src) {
    const auto &a = api();
    const std::string arch_ptx = "--gpu-architecture=compute_" + std::to_string(cc_major) + std::to_string(cc_minor);
    const std::string arch_sm = "--gpu-architecture=sm_" + std::to_string(cc_major) + std::to_string(cc_minor);
    struct Attempt {
      std::string flag;
      bool cubin;
    };
    const Attempt attempts[3] = {{arch_ptx, false}, {arch_sm, true}, {"--gpu-architecture=compute_70", false}};
    std::vector<char> img;
    std::string last_err;
    for (const auto &att : attempts) {
      std::string comp_err = compile_with_nvrtc(src, att.flag.c_str(), att.cubin, img);
      if (!comp_err.empty()) {
        last_err = comp_err;
        continue;
      }
      CUmodule m = nullptr;
      CUresult lr = a.cuModuleLoadData(&m, img.data());
      if (lr == 0) return m;
      last_err = "cuModuleLoadData failed (" + a.err_str(lr) + ") for " + att.flag;
    }
    throw std::runtime_error(last_err);
  }

  void ensure_dl() {
    if (dl_ready) return;
    cu_check(api().cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    dl_mod = load_module(cuda_hip_dl_source());
    for (int i = 0; i < 12; ++i) {
      cu_check(api().cuModuleGetFunction(&dl_fns[i], dl_mod, kDlKernelNames[i]), "cuModuleGetFunction(dl)");
    }
    dl_ready = true;
  }

  void init(int idx) {
    const auto &a = api();
    if (!a.ok) {
      throw std::runtime_error("CUDA Driver API or NVRTC library unavailable");
    }
    int count = 0;
    cu_check(a.cuDeviceGetCount(&count), "cuDeviceGetCount");
    if (count <= 0) {
      throw std::runtime_error("No CUDA GPU devices found");
    }
    int resolved = (idx < 0) ? 0 : idx;
    if (resolved < 0 || resolved >= count) {
      throw std::runtime_error("Invalid CUDA device_index");
    }
    device_index = resolved;
    cu_check(a.cuDeviceGet(&dev, resolved), "cuDeviceGet");

    char name_buf[256] = {};
    cu_check(a.cuDeviceGetName(name_buf, sizeof(name_buf), dev), "cuDeviceGetName");
    device_name = name_buf;

    size_t tot_mem = 0u;
    cu_check(a.cuDeviceTotalMem(&tot_mem, dev), "cuDeviceTotalMem");
    total_mem_bytes = static_cast<uint64_t>(tot_mem);

    int mgx = 65535;
    if (a.cuDeviceGetAttribute(&mgx, 5 /*MAX_GRID_DIM_X*/, dev) == 0 && mgx > 0) {
      max_wg_x = static_cast<uint32_t>(
          std::min<int64_t>(mgx, static_cast<int64_t>(0x7FFFFFFFull)));
    }
    int cc_maj = 7, cc_min = 0;
    a.cuDeviceGetAttribute(&cc_maj, 75 /*COMPUTE_CAPABILITY_MAJOR*/, dev);
    a.cuDeviceGetAttribute(&cc_min, 76 /*COMPUTE_CAPABILITY_MINOR*/, dev);
    cc_major = cc_maj;
    cc_minor = cc_min;

    cu_check(a.cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    cu_check(a.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    cu_check(a.cuStreamCreate(&stream, 1u /*CU_STREAM_NON_BLOCKING*/), "cuStreamCreate");

    mod = load_module(cuda_hip_kernel_source());
    for (int i = 0; i < 6; ++i) {
      cu_check(a.cuModuleGetFunction(&fns[i], mod, kKernelNames[i]), "cuModuleGetFunction");
    }
  }

  MprSweepResult run_plan(const GpuPreparedPlan &plan, GpuTimings *timings,
                          std::vector<uint32_t> *raw_out = nullptr) {
    const auto t_g0 = std::chrono::steady_clock::now();
    const auto &a = api();
    const CUfunction *pf = cur_fns ? cur_fns : fns;
    const uint32_t pn = cur_fns ? cur_n : 6u;
    cu_check(a.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

    const size_t st_b = plan.static_words.size() * sizeof(uint32_t);
    const size_t sim_init_b = plan.sim_init_words.size() * sizeof(uint32_t);
    const size_t sim_tot_b = static_cast<size_t>(plan.sim_total_words) * sizeof(uint32_t);
    const size_t mf_tot_b = static_cast<size_t>(plan.mf_total_words) * sizeof(uint32_t);
    const size_t out_tot_b = static_cast<size_t>(plan.out_total_words) * sizeof(uint32_t);
    const size_t flg_tot_b = static_cast<size_t>(plan.flags_total_words) * sizeof(uint32_t);

    ensure_dev_buf(d_static, cap_static, st_b);
    ensure_dev_buf(d_sim, cap_sim, sim_tot_b);
    ensure_dev_buf(d_mf, cap_mf, mf_tot_b);
    ensure_dev_buf(d_out, cap_out, out_tot_b);
    ensure_dev_buf(d_flags, cap_flags, flg_tot_b);

    if (st_b > 0u) {
      cu_check(a.cuMemcpyHtoDAsync(d_static, plan.static_words.data(), st_b, stream),
               "cuMemcpyHtoDAsync(static)");
    }
    if (sim_init_b > 0u) {
      cu_check(a.cuMemcpyHtoDAsync(d_sim, plan.sim_init_words.data(), sim_init_b, stream),
               "cuMemcpyHtoDAsync(sim_init)");
    }
    if (plan.mf_total_words > 0u) {
      cu_check(a.cuMemsetD32Async(d_mf, 0u, plan.mf_total_words, stream), "cuMemsetD32Async(mf)");
    }
    if (plan.out_total_words > 0u) {
      cu_check(a.cuMemsetD32Async(d_out, 0u, plan.out_total_words, stream), "cuMemsetD32Async(out)");
    }
    if (plan.flags_total_words > 0u) {
      cu_check(a.cuMemsetD32Async(d_flags, 0u, plan.flags_total_words, stream),
               "cuMemsetD32Async(flags)");
    }

    HostDirectoryUBO ubo{};
    std::memcpy(&ubo, plan.ubo_words.data(), sizeof(ubo));

    for (const auto &ch : plan.chunks) {
      for (uint32_t k = 0u; k < ch.n_cmds; ++k) {
        const uint32_t pid = ch.cmd_meta[k * 3u + 0u];
        const uint32_t wg_x = ch.cmd_meta[k * 3u + 1u];
        const uint32_t pc_off = ch.cmd_meta[k * 3u + 2u];
        if (wg_x == 0u || pid >= pn) continue;
        HostPushConstants pc{};
        const uint8_t *pc_ptr =
            reinterpret_cast<const uint8_t *>(ch.pc_words.data()) + pc_off;
        std::memcpy(&pc, pc_ptr, sizeof(pc));
        void *args[7] = {
            &d_static, &d_sim, &d_mf, &d_out, &d_flags, &ubo, &pc,
        };
        cu_check(a.cuLaunchKernel(pf[pid], std::min(wg_x, max_wg_x), 1u, 1u,
                                  64u, 1u, 1u, 0u, stream, args, nullptr),
                 "cuLaunchKernel");
      }
    }

    host_out.resize(std::max<size_t>(plan.out_total_words, 1u));
    host_flags.resize(std::max<size_t>(plan.flags_total_words, 1u));
    if (out_tot_b > 0u) {
      cu_check(a.cuMemcpyDtoHAsync(host_out.data(), d_out, out_tot_b, stream),
               "cuMemcpyDtoHAsync(out)");
    }
    if (flg_tot_b > 0u) {
      cu_check(a.cuMemcpyDtoHAsync(host_flags.data(), d_flags, flg_tot_b, stream),
               "cuMemcpyDtoHAsync(flags)");
    }
    cu_check(a.cuStreamSynchronize(stream), "cuStreamSynchronize");

    const auto t_g1 = std::chrono::steady_clock::now();
    if (timings != nullptr) {
      timings->gpu_exec_map_s += std::chrono::duration<double>(t_g1 - t_g0).count();
    }

    if (raw_out != nullptr) {
      raw_out->assign(host_out.begin(), host_out.begin() + plan.out_total_words);
      return MprSweepResult{};
    }
    if (raw_out != nullptr) {
      raw_out->assign(host_out.begin(), host_out.begin() + plan.out_total_words);
      return MprSweepResult{};
    }
    const auto t_u0 = std::chrono::steady_clock::now();
    MprSweepResult res = unpack_mpr_sweep_gpu(
        plan.n_sweep, plan.n_emit, plan.n_nodes, plan.has_traces,
        plan.has_features, plan.feat_out_off_words, host_out.data(),
        plan.out_total_words, host_flags.data(), plan.flags_total_words);
    const auto t_u1 = std::chrono::steady_clock::now();
    if (timings != nullptr) {
      timings->unpack_s += std::chrono::duration<double>(t_u1 - t_u0).count();
    }
    return res;
  }
};

class CudaRunnerCache {
 public:
  static CudaRunnerCache &instance() {
    static CudaRunnerCache *c = new CudaRunnerCache();
    return *c;
  }

  std::vector<GpuDeviceInfo> enumerate() {
    std::vector<GpuDeviceInfo> out;
    const auto &a = api();
    if (!a.ok) return out;
    int count = 0;
    if (a.cuDeviceGetCount(&count) != 0 || count <= 0) return out;
    for (int i = 0; i < count; ++i) {
      CUdevice dev = 0;
      if (a.cuDeviceGet(&dev, i) != 0) continue;
      char name_buf[256] = {};
      if (a.cuDeviceGetName(name_buf, sizeof(name_buf), dev) != 0) {
        std::snprintf(name_buf, sizeof(name_buf), "CUDA Device %d", i);
      }
      size_t tot_mem = 0u;
      a.cuDeviceTotalMem(&tot_mem, dev);
      int mgx = 65535;
      a.cuDeviceGetAttribute(&mgx, 5, dev);
      GpuDeviceInfo info;
      info.backend = "cuda";
      info.index = i;
      info.id = "cuda:" + std::to_string(i);
      info.name = name_buf;
      info.is_hardware_gpu = true;
      info.supports_fp64 = true;
      info.device_local_bytes = static_cast<uint64_t>(tot_mem);
      info.max_storage_binding_bytes = static_cast<uint64_t>(tot_mem);
      info.max_buffer_bytes = static_cast<uint64_t>(tot_mem);
      info.max_wg_x = (mgx > 0)
                          ? static_cast<uint32_t>(std::min<int64_t>(
                                mgx, static_cast<int64_t>(0x7FFFFFFFull)))
                          : 65535u;
      out.push_back(std::move(info));
    }
    return out;
  }

  std::shared_ptr<CudaDeviceRunner> get_or_create(int device_index,
                                                  double *init_s_out) {
    std::lock_guard<std::mutex> lk(mtx_);
    int key = (device_index < 0) ? 0 : device_index;
    auto it = runners_.find(key);
    if (it != runners_.end()) {
      return it->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto r = std::make_shared<CudaDeviceRunner>();
    r->init(key);
    const auto t1 = std::chrono::steady_clock::now();
    if (init_s_out != nullptr) {
      *init_s_out = std::chrono::duration<double>(t1 - t0).count();
    }
    runners_[key] = r;
    return r;
  }

 private:
  std::mutex mtx_;
  std::unordered_map<int, std::shared_ptr<CudaDeviceRunner>> runners_;
};

}  // namespace cuda_rt

// =========================================================================
// HIP Runtime API + HIPRTC (ROCm / Windows HIP)
// =========================================================================
namespace hip_rt {

using hipError_t = int;
using hipModule_t = void *;
using hipFunction_t = void *;
using hipStream_t = void *;
using hiprtcResult = int;
using hiprtcProgram = void *;

struct HipApi {
  void *hip_lib = nullptr;
  void *hiprtc_lib = nullptr;
  bool ok = false;

  hipError_t(GPULITE_GPU_CALL *hipGetDeviceCount)(int *) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipSetDevice)(int) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipDeviceGetName)(char *, int, int) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipDeviceTotalMem)(size_t *, int) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipMalloc)(void **, size_t) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipFree)(void *) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipMemcpyAsync)(void *, const void *, size_t, int, hipStream_t) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipMemsetAsync)(void *, int, size_t, hipStream_t) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipStreamCreateWithFlags)(hipStream_t *, unsigned int) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipStreamSynchronize)(hipStream_t) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipModuleLoadData)(hipModule_t *, const void *) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *) = nullptr;
  hipError_t(GPULITE_GPU_CALL *hipModuleLaunchKernel)(
      hipFunction_t, unsigned int, unsigned int, unsigned int,
      unsigned int, unsigned int, unsigned int,
      unsigned int, hipStream_t, void **, void **) = nullptr;
  const char *(GPULITE_GPU_CALL *hipGetErrorString)(hipError_t) = nullptr;

  hiprtcResult(GPULITE_GPU_CALL *hiprtcCreateProgram)(
      hiprtcProgram *, const char *, const char *, int, const char **, const char **) = nullptr;
  hiprtcResult(GPULITE_GPU_CALL *hiprtcDestroyProgram)(hiprtcProgram *) = nullptr;
  hiprtcResult(GPULITE_GPU_CALL *hiprtcCompileProgram)(
      hiprtcProgram, int, const char **) = nullptr;
  hiprtcResult(GPULITE_GPU_CALL *hiprtcGetProgramLogSize)(hiprtcProgram, size_t *) = nullptr;
  hiprtcResult(GPULITE_GPU_CALL *hiprtcGetProgramLog)(hiprtcProgram, char *) = nullptr;
  hiprtcResult(GPULITE_GPU_CALL *hiprtcGetCodeSize)(hiprtcProgram, size_t *) = nullptr;
  hiprtcResult(GPULITE_GPU_CALL *hiprtcGetCode)(hiprtcProgram, char *) = nullptr;

  HipApi() {
#if defined(_WIN32)
    hip_lib = open_lib_any({"amdhip64.dll", "amdhip64_6.dll", "amdhip64_5.dll"});
    std::vector<std::string> hrtc_cands = {"hiprtc.dll", "hiprtc0602.dll", "hiprtc0601.dll"};
    if (const char *hp = std::getenv("HIP_PATH")) {
      append_dir_matches(std::string(hp) + "\\bin", "hiprtc", hrtc_cands);
    }
    hiprtc_lib = open_lib_any(hrtc_cands);
#else
    std::vector<std::string> hip_cands = {
        "libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5",
        "/opt/rocm/lib/libamdhip64.so",
    };
    std::vector<std::string> hrtc_cands = {
        "libhiprtc.so", "libhiprtc.so.6", "libhiprtc.so.5",
        "/opt/rocm/lib/libhiprtc.so",
    };
    if (const char *rp = std::getenv("ROCM_PATH")) {
      hip_cands.push_back(std::string(rp) + "/lib/libamdhip64.so");
      hrtc_cands.push_back(std::string(rp) + "/lib/libhiprtc.so");
    }
    hip_lib = open_lib_any(hip_cands);
    hiprtc_lib = open_lib_any(hrtc_cands);
#endif
    if (hip_lib == nullptr || hiprtc_lib == nullptr) return;

    const bool syms_ok =
        load_sym(hip_lib, "hipGetDeviceCount", hipGetDeviceCount) &&
        load_sym(hip_lib, "hipSetDevice", hipSetDevice) &&
        load_sym(hip_lib, "hipDeviceGetName", hipDeviceGetName) &&
        load_sym(hip_lib, "hipDeviceTotalMem", hipDeviceTotalMem) &&
        load_sym(hip_lib, "hipMalloc", hipMalloc) &&
        load_sym(hip_lib, "hipFree", hipFree) &&
        load_sym(hip_lib, "hipMemcpyAsync", hipMemcpyAsync) &&
        load_sym(hip_lib, "hipMemsetAsync", hipMemsetAsync) &&
        load_sym(hip_lib, "hipStreamCreateWithFlags", hipStreamCreateWithFlags) &&
        load_sym(hip_lib, "hipStreamSynchronize", hipStreamSynchronize) &&
        load_sym(hip_lib, "hipModuleLoadData", hipModuleLoadData) &&
        load_sym(hip_lib, "hipModuleGetFunction", hipModuleGetFunction) &&
        load_sym(hip_lib, "hipModuleLaunchKernel", hipModuleLaunchKernel) &&
        load_sym(hiprtc_lib, "hiprtcCreateProgram", hiprtcCreateProgram) &&
        load_sym(hiprtc_lib, "hiprtcDestroyProgram", hiprtcDestroyProgram) &&
        load_sym(hiprtc_lib, "hiprtcCompileProgram", hiprtcCompileProgram) &&
        load_sym(hiprtc_lib, "hiprtcGetProgramLogSize", hiprtcGetProgramLogSize) &&
        load_sym(hiprtc_lib, "hiprtcGetProgramLog", hiprtcGetProgramLog) &&
        load_sym(hiprtc_lib, "hiprtcGetCodeSize", hiprtcGetCodeSize) &&
        load_sym(hiprtc_lib, "hiprtcGetCode", hiprtcGetCode);
    load_sym(hip_lib, "hipGetErrorString", hipGetErrorString);
    ok = syms_ok;
  }

  std::string err_str(hipError_t e) const {
    if (hipGetErrorString != nullptr) {
      const char *s = hipGetErrorString(e);
      if (s != nullptr) return std::string(s);
    }
    return "hipError=" + std::to_string(e);
  }
};

inline const HipApi &api() {
  static const HipApi *a = new HipApi();
  return *a;
}

inline void hip_check(hipError_t r, const char *what) {
  if (r != 0) {
    throw std::runtime_error(std::string(what) + " failed (" + api().err_str(r) + ")");
  }
}

struct HipDeviceRunner {
  int device_index = 0;
  std::string device_name;
  uint64_t total_mem_bytes = 0u;
  uint32_t max_wg_x = 65535u;
  std::mutex mtx;

  hipModule_t mod = nullptr;
  hipStream_t stream = nullptr;
  hipFunction_t fns[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  hipModule_t dl_mod = nullptr;
  hipFunction_t dl_fns[12] = {};
  bool dl_ready = false;
  const hipFunction_t *cur_fns = nullptr;
  uint32_t cur_n = 6u;

  void *d_static = nullptr, *d_sim = nullptr, *d_mf = nullptr;
  void *d_out = nullptr, *d_flags = nullptr;
  size_t cap_static = 0u, cap_sim = 0u, cap_mf = 0u, cap_out = 0u, cap_flags = 0u;
  std::vector<uint32_t> host_out;
  std::vector<uint32_t> host_flags;

  void ensure_dev_buf(void *&ptr, size_t &cap, size_t req_bytes) {
    const size_t target = std::max<size_t>(req_bytes, 256u);
    if (ptr != nullptr && cap >= target) return;
    if (ptr != nullptr) {
      api().hipFree(ptr);
      ptr = nullptr;
      cap = 0u;
    }
    size_t alloc = target + target / 4u;
    alloc = std::max<size_t>((alloc + 255u) & ~size_t(255u), 256u);
    hip_check(api().hipMalloc(&ptr, alloc), "hipMalloc");
    cap = alloc;
  }

  void init(int idx) {
    const auto &a = api();
    if (!a.ok) {
      throw std::runtime_error("HIP runtime or HIPRTC library unavailable");
    }
    int count = 0;
    hip_check(a.hipGetDeviceCount(&count), "hipGetDeviceCount");
    if (count <= 0) {
      throw std::runtime_error("No HIP GPU devices found");
    }
    int resolved = (idx < 0) ? 0 : idx;
    if (resolved < 0 || resolved >= count) {
      throw std::runtime_error("Invalid HIP device_index");
    }
    device_index = resolved;
    hip_check(a.hipSetDevice(resolved), "hipSetDevice");

    char name_buf[256] = {};
    hip_check(a.hipDeviceGetName(name_buf, sizeof(name_buf), resolved), "hipDeviceGetName");
    device_name = name_buf;
    size_t tot_mem = 0u;
    hip_check(a.hipDeviceTotalMem(&tot_mem, resolved), "hipDeviceTotalMem");
    total_mem_bytes = static_cast<uint64_t>(tot_mem);
    hip_check(a.hipStreamCreateWithFlags(&stream, 1u), "hipStreamCreateWithFlags");

    const std::string &ksrc = cuda_hip_kernel_source();
    hiprtcProgram prog = nullptr;
    if (a.hiprtcCreateProgram(&prog, ksrc.c_str(), "gpulite_kernels.hip",
                              0, nullptr, nullptr) != 0 ||
        prog == nullptr) {
      throw std::runtime_error("hiprtcCreateProgram failed");
    }
    hiprtcResult cr = a.hiprtcCompileProgram(prog, 0, nullptr);
    size_t log_sz = 0u;
    a.hiprtcGetProgramLogSize(prog, &log_sz);
    std::string log(log_sz, '\0');
    if (log_sz > 0u) a.hiprtcGetProgramLog(prog, log.data());
    if (cr != 0) {
      a.hiprtcDestroyProgram(&prog);
      throw std::runtime_error("HIPRTC compile failed: " + log);
    }
    size_t code_sz = 0u;
    if (a.hiprtcGetCodeSize(prog, &code_sz) != 0 || code_sz == 0u) {
      a.hiprtcDestroyProgram(&prog);
      throw std::runtime_error("hiprtcGetCodeSize failed");
    }
    std::vector<char> code(code_sz);
    if (a.hiprtcGetCode(prog, code.data()) != 0) {
      a.hiprtcDestroyProgram(&prog);
      throw std::runtime_error("hiprtcGetCode failed");
    }
    a.hiprtcDestroyProgram(&prog);

    hip_check(a.hipModuleLoadData(&mod, code.data()), "hipModuleLoadData");
    for (int i = 0; i < 6; ++i) {
      hip_check(a.hipModuleGetFunction(&fns[i], mod, kKernelNames[i]), "hipModuleGetFunction");
    }
  }

  hipModule_t compile_module(const std::string &ksrc) {
    const auto &a = api();
    hiprtcProgram prog = nullptr;
    if (a.hiprtcCreateProgram(&prog, ksrc.c_str(), "gpulite_dl.hip", 0, nullptr, nullptr) != 0 || prog == nullptr) {
      throw std::runtime_error("hiprtcCreateProgram(dl) failed");
    }
    hiprtcResult cr = a.hiprtcCompileProgram(prog, 0, nullptr);
    size_t log_sz = 0u;
    a.hiprtcGetProgramLogSize(prog, &log_sz);
    std::string log(log_sz, '\0');
    if (log_sz > 0u) a.hiprtcGetProgramLog(prog, log.data());
    if (cr != 0) {
      a.hiprtcDestroyProgram(&prog);
      throw std::runtime_error("HIPRTC compile(dl) failed: " + log);
    }
    size_t code_sz = 0u;
    a.hiprtcGetCodeSize(prog, &code_sz);
    std::vector<char> code(code_sz);
    a.hiprtcGetCode(prog, code.data());
    a.hiprtcDestroyProgram(&prog);
    hipModule_t m = nullptr;
    hip_check(a.hipModuleLoadData(&m, code.data()), "hipModuleLoadData(dl)");
    return m;
  }

  void ensure_dl() {
    if (dl_ready) return;
    hip_check(api().hipSetDevice(device_index), "hipSetDevice");
    dl_mod = compile_module(cuda_hip_dl_source());
    for (int i = 0; i < 12; ++i) {
      hip_check(api().hipModuleGetFunction(&dl_fns[i], dl_mod, kDlKernelNames[i]), "hipModuleGetFunction(dl)");
    }
    dl_ready = true;
  }

  MprSweepResult run_plan(const GpuPreparedPlan &plan, GpuTimings *timings,
                          std::vector<uint32_t> *raw_out = nullptr) {
    const auto t_g0 = std::chrono::steady_clock::now();
    const auto &a = api();
    const hipFunction_t *pf = cur_fns ? cur_fns : fns;
    const uint32_t pn = cur_fns ? cur_n : 6u;
    hip_check(a.hipSetDevice(device_index), "hipSetDevice");

    const size_t st_b = plan.static_words.size() * sizeof(uint32_t);
    const size_t sim_init_b = plan.sim_init_words.size() * sizeof(uint32_t);
    const size_t sim_tot_b = static_cast<size_t>(plan.sim_total_words) * sizeof(uint32_t);
    const size_t mf_tot_b = static_cast<size_t>(plan.mf_total_words) * sizeof(uint32_t);
    const size_t out_tot_b = static_cast<size_t>(plan.out_total_words) * sizeof(uint32_t);
    const size_t flg_tot_b = static_cast<size_t>(plan.flags_total_words) * sizeof(uint32_t);

    ensure_dev_buf(d_static, cap_static, st_b);
    ensure_dev_buf(d_sim, cap_sim, sim_tot_b);
    ensure_dev_buf(d_mf, cap_mf, mf_tot_b);
    ensure_dev_buf(d_out, cap_out, out_tot_b);
    ensure_dev_buf(d_flags, cap_flags, flg_tot_b);

    if (st_b > 0u) {
      hip_check(a.hipMemcpyAsync(d_static, plan.static_words.data(), st_b, 1, stream),
                "hipMemcpyAsync(static)");
    }
    if (sim_init_b > 0u) {
      hip_check(a.hipMemcpyAsync(d_sim, plan.sim_init_words.data(), sim_init_b, 1, stream),
                "hipMemcpyAsync(sim_init)");
    }
    if (mf_tot_b > 0u) {
      hip_check(a.hipMemsetAsync(d_mf, 0, mf_tot_b, stream), "hipMemsetAsync(mf)");
    }
    if (out_tot_b > 0u) {
      hip_check(a.hipMemsetAsync(d_out, 0, out_tot_b, stream), "hipMemsetAsync(out)");
    }
    if (flg_tot_b > 0u) {
      hip_check(a.hipMemsetAsync(d_flags, 0, flg_tot_b, stream), "hipMemsetAsync(flags)");
    }

    HostDirectoryUBO ubo{};
    std::memcpy(&ubo, plan.ubo_words.data(), sizeof(ubo));

    for (const auto &ch : plan.chunks) {
      for (uint32_t k = 0u; k < ch.n_cmds; ++k) {
        const uint32_t pid = ch.cmd_meta[k * 3u + 0u];
        const uint32_t wg_x = ch.cmd_meta[k * 3u + 1u];
        const uint32_t pc_off = ch.cmd_meta[k * 3u + 2u];
        if (wg_x == 0u || pid >= pn) continue;
        HostPushConstants pc{};
        const uint8_t *pc_ptr =
            reinterpret_cast<const uint8_t *>(ch.pc_words.data()) + pc_off;
        std::memcpy(&pc, pc_ptr, sizeof(pc));
        void *args[7] = {
            &d_static, &d_sim, &d_mf, &d_out, &d_flags, &ubo, &pc,
        };
        hip_check(a.hipModuleLaunchKernel(pf[pid], std::min(wg_x, max_wg_x), 1u, 1u,
                                          64u, 1u, 1u, 0u, stream, args, nullptr),
                  "hipModuleLaunchKernel");
      }
    }

    host_out.resize(std::max<size_t>(plan.out_total_words, 1u));
    host_flags.resize(std::max<size_t>(plan.flags_total_words, 1u));
    if (out_tot_b > 0u) {
      hip_check(a.hipMemcpyAsync(host_out.data(), d_out, out_tot_b, 2, stream),
                "hipMemcpyAsync(out)");
    }
    if (flg_tot_b > 0u) {
      hip_check(a.hipMemcpyAsync(host_flags.data(), d_flags, flg_tot_b, 2, stream),
                "hipMemcpyAsync(flags)");
    }
    hip_check(a.hipStreamSynchronize(stream), "hipStreamSynchronize");

    const auto t_g1 = std::chrono::steady_clock::now();
    if (timings != nullptr) {
      timings->gpu_exec_map_s += std::chrono::duration<double>(t_g1 - t_g0).count();
    }

    const auto t_u0 = std::chrono::steady_clock::now();
    MprSweepResult res = unpack_mpr_sweep_gpu(
        plan.n_sweep, plan.n_emit, plan.n_nodes, plan.has_traces,
        plan.has_features, plan.feat_out_off_words, host_out.data(),
        plan.out_total_words, host_flags.data(), plan.flags_total_words);
    const auto t_u1 = std::chrono::steady_clock::now();
    if (timings != nullptr) {
      timings->unpack_s += std::chrono::duration<double>(t_u1 - t_u0).count();
    }
    return res;
  }
};

class HipRunnerCache {
 public:
  static HipRunnerCache &instance() {
    static HipRunnerCache *c = new HipRunnerCache();
    return *c;
  }

  std::vector<GpuDeviceInfo> enumerate() {
    std::vector<GpuDeviceInfo> out;
    const auto &a = api();
    if (!a.ok) return out;
    int count = 0;
    if (a.hipGetDeviceCount(&count) != 0 || count <= 0) return out;
    for (int i = 0; i < count; ++i) {
      char name_buf[256] = {};
      if (a.hipDeviceGetName(name_buf, sizeof(name_buf), i) != 0) {
        std::snprintf(name_buf, sizeof(name_buf), "HIP Device %d", i);
      }
      size_t tot_mem = 0u;
      a.hipDeviceTotalMem(&tot_mem, i);
      GpuDeviceInfo info;
      info.backend = "hip";
      info.index = i;
      info.id = "hip:" + std::to_string(i);
      info.name = name_buf;
      info.is_hardware_gpu = true;
      info.supports_fp64 = true;
      info.device_local_bytes = static_cast<uint64_t>(tot_mem);
      info.max_storage_binding_bytes = static_cast<uint64_t>(tot_mem);
      info.max_buffer_bytes = static_cast<uint64_t>(tot_mem);
      info.max_wg_x = 65535u;
      out.push_back(std::move(info));
    }
    return out;
  }

  std::shared_ptr<HipDeviceRunner> get_or_create(int device_index,
                                                 double *init_s_out) {
    std::lock_guard<std::mutex> lk(mtx_);
    int key = (device_index < 0) ? 0 : device_index;
    auto it = runners_.find(key);
    if (it != runners_.end()) {
      return it->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto r = std::make_shared<HipDeviceRunner>();
    r->init(key);
    const auto t1 = std::chrono::steady_clock::now();
    if (init_s_out != nullptr) {
      *init_s_out = std::chrono::duration<double>(t1 - t0).count();
    }
    runners_[key] = r;
    return r;
  }

 private:
  std::mutex mtx_;
  std::unordered_map<int, std::shared_ptr<HipDeviceRunner>> runners_;
};

}  // namespace hip_rt

}  // namespace gpu_dyn

inline std::vector<GpuDeviceInfo> enumerate_cuda_devices() {
  return gpu_dyn::cuda_rt::CudaRunnerCache::instance().enumerate();
}

inline std::vector<GpuDeviceInfo> enumerate_hip_devices() {
  return gpu_dyn::hip_rt::HipRunnerCache::instance().enumerate();
}

inline GpuTapeOut run_tape_cuda(const GpuTapeIn &in, int device_index = -1,
                                GpuTimings *timings = nullptr) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner = gpu_dyn::cuda_rt::CudaRunnerCache::instance().get_or_create(device_index, &init_s);
  std::lock_guard<std::mutex> lk(runner->mtx);
  const auto t0 = std::chrono::steady_clock::now();
  runner->ensure_dl();
  const auto t1 = std::chrono::steady_clock::now();
  if (timings != nullptr) {
    timings->init_compile_s = init_s + std::chrono::duration<double>(t1 - t0).count();
    timings->device_name = runner->device_name;
  }
  GpuPreparedPlan plan = make_tape_plan(in, runner->max_wg_x);
  runner->cur_fns = runner->dl_fns;
  runner->cur_n = 12u;
  GpuTapeOut out;
  try {
    runner->run_plan(plan, timings, &out.out_words);
  } catch (...) {
    runner->cur_fns = nullptr;
    runner->cur_n = 6u;
    throw;
  }
  runner->cur_fns = nullptr;
  runner->cur_n = 6u;
  return out;
}

inline GpuTapeOut run_tape_hip(const GpuTapeIn &in, int device_index = -1,
                               GpuTimings *timings = nullptr) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner = gpu_dyn::hip_rt::HipRunnerCache::instance().get_or_create(device_index, &init_s);
  std::lock_guard<std::mutex> lk(runner->mtx);
  const auto t0 = std::chrono::steady_clock::now();
  runner->ensure_dl();
  const auto t1 = std::chrono::steady_clock::now();
  if (timings != nullptr) {
    timings->init_compile_s = init_s + std::chrono::duration<double>(t1 - t0).count();
    timings->device_name = runner->device_name;
  }
  GpuPreparedPlan plan = make_tape_plan(in, runner->max_wg_x);
  runner->cur_fns = runner->dl_fns;
  runner->cur_n = 12u;
  GpuTapeOut out;
  try {
    runner->run_plan(plan, timings, &out.out_words);
  } catch (...) {
    runner->cur_fns = nullptr;
    runner->cur_n = 6u;
    throw;
  }
  runner->cur_fns = nullptr;
  runner->cur_n = 6u;
  return out;
}

inline MprSweepResult run_mpr_sweep_cuda(
    const MprSweepInputs &in, int device_index = -1,
    GpuTimings *timings = nullptr) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner =
      gpu_dyn::cuda_rt::CudaRunnerCache::instance().get_or_create(device_index, &init_s);
  if (timings != nullptr) {
    timings->init_compile_s = init_s;
    timings->device_name = runner->device_name;
  }

  std::lock_guard<std::mutex> lk(runner->mtx);
  const uint64_t lim = std::max<uint64_t>(4096ull, runner->total_mem_bytes);
  return run_batched_gpu_sweep(
      in, lim, lim, runner->max_wg_x,
      [&](const GpuPreparedPlan &plan) {
        return runner->run_plan(plan, timings);
      },
      timings);
}

inline MprSweepResult run_mpr_sweep_hip(
    const MprSweepInputs &in, int device_index = -1,
    GpuTimings *timings = nullptr) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner =
      gpu_dyn::hip_rt::HipRunnerCache::instance().get_or_create(device_index, &init_s);
  if (timings != nullptr) {
    timings->init_compile_s = init_s;
    timings->device_name = runner->device_name;
  }

  std::lock_guard<std::mutex> lk(runner->mtx);
  const uint64_t lim = std::max<uint64_t>(4096ull, runner->total_mem_bytes);
  return run_batched_gpu_sweep(
      in, lim, lim, runner->max_wg_x,
      [&](const GpuPreparedPlan &plan) {
        return runner->run_plan(plan, timings);
      },
      timings);
}

}  // namespace gpulite

#endif  // !__EMSCRIPTEN__
