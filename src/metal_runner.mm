#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpulite_metal_msl.hpp"
#include "gpulite_metal_msl_dl.hpp"
#include "metal_runner.hpp"

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)

namespace gpulite {
namespace mtl {

inline NSArray<id<MTLDevice>> *copy_all_metal_devices() {
  NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
  if (devs != nil && devs.count > 0) {
    return devs;
  }
  id<MTLDevice> def_dev = MTLCreateSystemDefaultDevice();
  if (def_dev != nil) {
    return [NSArray arrayWithObject:def_dev];
  }
  return @[];
}

struct MetalDeviceRunner {
  int device_index = 0;
  std::string device_name;
  uint64_t max_buffer_bytes = 0u;
  uint64_t recommended_ws_bytes = 0u;
  uint32_t max_wg_x = 65535u;
  std::mutex mtx;

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pipelines[6] = {nil, nil, nil, nil, nil, nil};
  id<MTLComputePipelineState> dl_pipelines[12] = {};
  bool dl_ready = false;
  bool use_dl = false;

  void ensure_dl() {
    if (dl_ready) return;
    std::string err_msg;
    @autoreleasepool {
      MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
      opts.fastMathEnabled = NO;
      for (int i = 0; i < 12 && err_msg.empty(); ++i) {
        NSString *src = [NSString stringWithUTF8String:kMetalDlMsl[i]];
        NSError *ns_err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&ns_err];
        if (lib == nil) {
          err_msg = std::string("Metal DL shader compile failed: ") +
                    (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
          break;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kMetalDlMslEntries[i]]];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&ns_err];
        if (pso == nil) {
          err_msg = "Metal DL pipeline creation failed";
          break;
        }
        dl_pipelines[i] = pso;
      }
    }
    if (!err_msg.empty()) throw std::runtime_error(err_msg);
    dl_ready = true;
  }

  id<MTLBuffer> static_buf = nil;
  id<MTLBuffer> sim_buf = nil;
  id<MTLBuffer> mf_buf = nil;
  id<MTLBuffer> out_buf = nil;
  id<MTLBuffer> flags_buf = nil;
  id<MTLBuffer> dummy_sizes_buf = nil;

  size_t cap_static = 0u;
  size_t cap_sim = 0u;
  size_t cap_mf = 0u;
  size_t cap_out = 0u;
  size_t cap_flags = 0u;

  id<MTLBuffer> ensure_shared_buf(id<MTLBuffer> cur, size_t &cur_cap,
                                  size_t req_bytes) {
    const size_t target = std::max<size_t>(req_bytes, 256u);
    if (cur != nil && cur_cap >= target) {
      return cur;
    }
    size_t alloc = target + target / 4u;
    alloc = std::max<size_t>((alloc + 255u) & ~size_t(255u), 256u);
    id<MTLBuffer> nb =
        [device newBufferWithLength:alloc
                            options:MTLResourceStorageModeShared];
    if (nb == nil) {
      throw std::runtime_error("Metal newBufferWithLength failed");
    }
    cur_cap = alloc;
    return nb;
  }

  void ensure_buffers(size_t st_b, size_t sim_b, size_t mf_b, size_t out_b,
                      size_t flg_b) {
    static_buf = ensure_shared_buf(static_buf, cap_static, st_b);
    sim_buf = ensure_shared_buf(sim_buf, cap_sim, sim_b);
    mf_buf = ensure_shared_buf(mf_buf, cap_mf, mf_b);
    out_buf = ensure_shared_buf(out_buf, cap_out, out_b);
    flags_buf = ensure_shared_buf(flags_buf, cap_flags, flg_b);
    if (dummy_sizes_buf == nil) {
      dummy_sizes_buf =
          [device newBufferWithLength:64
                              options:MTLResourceStorageModeShared];
      if (dummy_sizes_buf == nil) {
        throw std::runtime_error("Metal dummy_sizes_buf allocation failed");
      }
      std::memset(dummy_sizes_buf.contents, 0, 64);
    }
  }

  void init(int idx) {
    std::string err_msg;
    @autoreleasepool {
      NSArray<id<MTLDevice>> *devs = copy_all_metal_devices();
      if (devs.count == 0) {
        err_msg = "No Metal GPU devices found";
      } else {
        int resolved = idx;
        if (resolved < 0) {
          resolved = 0;
          for (NSUInteger i = 0; i < devs.count; ++i) {
            if (![devs[i] isLowPower]) {
              resolved = static_cast<int>(i);
              break;
            }
          }
        }
        if (resolved < 0 ||
            static_cast<NSUInteger>(resolved) >= devs.count) {
          err_msg = "Invalid Metal device_index";
        } else {
          device_index = resolved;
          device = devs[static_cast<NSUInteger>(resolved)];
          device_name = [[device name] UTF8String];
          max_buffer_bytes = static_cast<uint64_t>([device maxBufferLength]);
          recommended_ws_bytes =
              static_cast<uint64_t>([device recommendedMaxWorkingSetSize]);
          queue = [device newCommandQueue];
          if (queue == nil) {
            err_msg = "Metal newCommandQueue failed";
          } else {
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.fastMathEnabled = NO;
            for (int i = 0; i < 6; ++i) {
              NSString *src = [NSString stringWithUTF8String:kMetalShaderMsl[i]];
              NSError *ns_err = nil;
              id<MTLLibrary> lib =
                  [device newLibraryWithSource:src
                                       options:opts
                                         error:&ns_err];
              if (lib == nil) {
                const char *desc =
                    ns_err ? [[ns_err localizedDescription] UTF8String]
                           : "unknown";
                err_msg = "Metal shader compilation failed for kernel " +
                          std::to_string(i) + ": " + desc;
                break;
              }
              NSString *entry =
                  [NSString stringWithUTF8String:kMetalShaderMslEntries[i]];
              id<MTLFunction> fn = [lib newFunctionWithName:entry];
              if (fn == nil) {
                err_msg = "Metal entry function missing for kernel " +
                          std::to_string(i);
                break;
              }
              id<MTLComputePipelineState> pso =
                  [device newComputePipelineStateWithFunction:fn error:&ns_err];
              if (pso == nil) {
                const char *desc =
                    ns_err ? [[ns_err localizedDescription] UTF8String]
                           : "unknown";
                err_msg = "Metal compute pipeline creation failed for kernel " +
                          std::to_string(i) + ": " + desc;
                break;
              }
              pipelines[i] = pso;
            }
          }
        }
      }
    }
    if (!err_msg.empty()) {
      throw std::runtime_error(err_msg);
    }
  }

  MprSweepResult run_plan(const GpuPreparedPlan &plan, GpuTimings *timings,
                          std::vector<uint32_t> *raw_out = nullptr) {
    const auto t_g0 = std::chrono::steady_clock::now();
    const uint32_t pn = use_dl ? 12u : 6u;

    const size_t st_b = plan.static_words.size() * sizeof(uint32_t);
    const size_t sim_init_b = plan.sim_init_words.size() * sizeof(uint32_t);
    const size_t sim_tot_b =
        static_cast<size_t>(plan.sim_total_words) * sizeof(uint32_t);
    const size_t mf_tot_b =
        static_cast<size_t>(plan.mf_total_words) * sizeof(uint32_t);
    const size_t out_tot_b =
        static_cast<size_t>(plan.out_total_words) * sizeof(uint32_t);
    const size_t flg_tot_b =
        static_cast<size_t>(plan.flags_total_words) * sizeof(uint32_t);

    std::string err_msg;
    @autoreleasepool {
      try {
        ensure_buffers(st_b, sim_tot_b, mf_tot_b, out_tot_b, flg_tot_b);
      } catch (const std::exception &e) {
        err_msg = e.what();
      }
      if (err_msg.empty()) {
        if (st_b > 0u) {
          std::memcpy(static_buf.contents, plan.static_words.data(), st_b);
        }
        if (sim_init_b > 0u) {
          std::memcpy(sim_buf.contents, plan.sim_init_words.data(), sim_init_b);
        }
        if (mf_tot_b > 0u) {
          std::memset(mf_buf.contents, 0, mf_tot_b);
        }
        if (out_tot_b > 0u) {
          std::memset(out_buf.contents, 0, out_tot_b);
        }
        if (flg_tot_b > 0u) {
          std::memset(flags_buf.contents, 0, flg_tot_b);
        }

        const size_t n_chunks = plan.chunks.size();
        for (size_t ci = 0u; ci < n_chunks; ++ci) {
          const auto &ch = plan.chunks[ci];
          id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
          if (cmd_buf == nil) {
            err_msg = "Metal commandBuffer creation failed";
            break;
          }
          id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoder];
          if (enc == nil) {
            err_msg = "Metal computeCommandEncoder creation failed";
            break;
          }

          [enc setBuffer:static_buf offset:0 atIndex:0];
          [enc setBuffer:sim_buf offset:0 atIndex:1];
          [enc setBuffer:mf_buf offset:0 atIndex:2];
          [enc setBuffer:out_buf offset:0 atIndex:3];
          [enc setBuffer:flags_buf offset:0 atIndex:4];
          [enc setBytes:plan.ubo_words.data() length:128 atIndex:5];
          [enc setBuffer:dummy_sizes_buf offset:0 atIndex:7];

          uint32_t last_pid = 0xFFFFFFFFu;
          for (uint32_t k = 0u; k < ch.n_cmds; ++k) {
            const uint32_t pid = ch.cmd_meta[k * 3u + 0u];
            const uint32_t wg_x = ch.cmd_meta[k * 3u + 1u];
            const uint32_t pc_off = ch.cmd_meta[k * 3u + 2u];
            if (wg_x == 0u || pid >= pn) continue;
            if (pid != last_pid) {
              [enc setComputePipelineState:(use_dl ? dl_pipelines[pid] : pipelines[pid])];
              last_pid = pid;
            }
            const uint8_t *pc_ptr =
                reinterpret_cast<const uint8_t *>(ch.pc_words.data()) + pc_off;
            [enc setBytes:pc_ptr length:64 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(std::min(wg_x, max_wg_x), 1,
                                                  1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          }
          [enc endEncoding];
          [cmd_buf commit];
          [cmd_buf waitUntilCompleted];
          if ([cmd_buf error] != nil) {
            err_msg = std::string("Metal command buffer execution failed: ") +
                      [[[cmd_buf error] localizedDescription] UTF8String];
            break;
          }
        }
      }
    }
    if (!err_msg.empty()) {
      throw std::runtime_error(err_msg);
    }

    const uint32_t *out_ptr =
        static_cast<const uint32_t *>(out_buf.contents);
    const uint32_t *flg_ptr =
        static_cast<const uint32_t *>(flags_buf.contents);
    const auto t_g1 = std::chrono::steady_clock::now();
    if (timings != nullptr) {
      timings->gpu_exec_map_s +=
          std::chrono::duration<double>(t_g1 - t_g0).count();
    }

    if (raw_out != nullptr) {
      raw_out->assign(out_ptr, out_ptr + plan.out_total_words);
      return MprSweepResult{};
    }
    const auto t_u0 = std::chrono::steady_clock::now();
    MprSweepResult res = unpack_mpr_sweep_gpu(
        plan.n_sweep, plan.n_emit, plan.n_nodes, plan.has_traces,
        plan.has_features, plan.feat_out_off_words, out_ptr,
        plan.out_total_words, flg_ptr, plan.flags_total_words);
    const auto t_u1 = std::chrono::steady_clock::now();
    if (timings != nullptr) {
      timings->unpack_s += std::chrono::duration<double>(t_u1 - t_u0).count();
    }
    return res;
  }
};

class MetalRunnerCache {
 public:
  static MetalRunnerCache &instance() {
    static MetalRunnerCache *c = new MetalRunnerCache();
    return *c;
  }

  std::vector<GpuDeviceInfo> enumerate() {
    std::vector<GpuDeviceInfo> out;
    @autoreleasepool {
      NSArray<id<MTLDevice>> *devs = copy_all_metal_devices();
      for (NSUInteger i = 0; i < devs.count; ++i) {
        id<MTLDevice> dev = devs[i];
        GpuDeviceInfo info;
        info.backend = "metal";
        info.index = static_cast<int>(i);
        info.id = "metal:" + std::to_string(i);
        info.name = [[dev name] UTF8String];
        info.is_hardware_gpu = true;
        info.supports_fp64 = false;
        info.device_local_bytes =
            static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
        info.max_storage_binding_bytes =
            static_cast<uint64_t>([dev maxBufferLength]);
        info.max_buffer_bytes = static_cast<uint64_t>([dev maxBufferLength]);
        info.max_wg_x = 65535u;
        out.push_back(std::move(info));
      }
    }
    return out;
  }

  std::shared_ptr<MetalDeviceRunner> get_or_create(int device_index,
                                                   double *init_s_out) {
    std::lock_guard<std::mutex> lk(mtx_);
    int key = device_index;
    if (key < 0) {
      @autoreleasepool {
        NSArray<id<MTLDevice>> *devs = copy_all_metal_devices();
        if (devs.count == 0) {
          throw std::runtime_error("No Metal GPU devices found");
        }
        key = 0;
        for (NSUInteger i = 0; i < devs.count; ++i) {
          if (![devs[i] isLowPower]) {
            key = static_cast<int>(i);
            break;
          }
        }
      }
    }
    auto it = runners_.find(key);
    if (it != runners_.end()) {
      return it->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto r = std::make_shared<MetalDeviceRunner>();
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
  std::unordered_map<int, std::shared_ptr<MetalDeviceRunner>> runners_;
};

}  // namespace mtl

std::vector<GpuDeviceInfo> enumerate_metal_devices() {
  return mtl::MetalRunnerCache::instance().enumerate();
}

GpuTapeOut run_tape_metal(const GpuTapeIn &in, int device_index, GpuTimings *timings) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner = mtl::MetalRunnerCache::instance().get_or_create(device_index, &init_s);
  std::lock_guard<std::mutex> lk(runner->mtx);
  const auto t0 = std::chrono::steady_clock::now();
  runner->ensure_dl();
  if (timings != nullptr) {
    timings->init_compile_s = init_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    timings->device_name = runner->device_name;
  }
  GpuPreparedPlan plan = make_tape_plan(in, runner->max_wg_x);
  GpuTapeOut out;
  runner->use_dl = true;
  try {
    runner->run_plan(plan, timings, &out.out_words);
  } catch (...) {
    runner->use_dl = false;
    throw;
  }
  runner->use_dl = false;
  return out;
}

MprSweepResult run_mpr_sweep_metal(const MprSweepInputs &in, int device_index,
                                   GpuTimings *timings) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner =
      mtl::MetalRunnerCache::instance().get_or_create(device_index, &init_s);
  if (timings != nullptr) {
    timings->init_compile_s = init_s;
    timings->device_name = runner->device_name;
  }

  std::lock_guard<std::mutex> lk(runner->mtx);
  const uint64_t lim_bind =
      std::max<uint64_t>(4096ull, runner->max_buffer_bytes);
  const uint64_t lim_vram = (runner->recommended_ws_bytes > 0u)
                                ? std::max<uint64_t>(
                                      4096ull,
                                      std::min<uint64_t>(
                                          lim_bind, runner->recommended_ws_bytes))
                                : lim_bind;
  return run_batched_gpu_sweep(
      in, lim_bind, lim_vram, runner->max_wg_x,
      [&](const GpuPreparedPlan &plan) {
        return runner->run_plan(plan, timings);
      },
      timings);
}

}  // namespace gpulite

#endif  // __APPLE__ && !__EMSCRIPTEN__
