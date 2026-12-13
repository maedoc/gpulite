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

inline std::string ns_str_or(NSString *s, const char *fallback) {
  const char *u = (s != nil) ? [s UTF8String] : nullptr;
  return (u != nullptr && u[0] != '\0') ? std::string(u) : std::string(fallback);
}

inline std::string ns_err_str(NSError *err) {
  if (err == nil) return "unknown";
  return ns_str_or([err localizedDescription], "unknown");
}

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

inline int resolve_device_index(NSArray<id<MTLDevice>> *devs, int idx,
                                std::string &err_msg) {
  if (devs == nil || devs.count == 0) {
    err_msg = "No Metal GPU devices found";
    return -1;
  }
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
  if (resolved < 0 || static_cast<NSUInteger>(resolved) >= devs.count) {
    err_msg = "Invalid Metal device_index " + std::to_string(idx) +
              " (available: " + std::to_string(devs.count) + ")";
    return -1;
  }
  return resolved;
}

inline MTLCompileOptions *make_strict_compile_options() {
  MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0)
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else
#endif
  {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
  }
  return opts;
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

  id<MTLComputePipelineState> compile_pipeline(const char *msl_src,
                                               const char *entry_name,
                                               const char *group, int idx,
                                               MTLCompileOptions *opts,
                                               std::string &err_msg) {
    NSString *src = [NSString stringWithUTF8String:msl_src];
    if (src == nil) {
      err_msg = std::string("Metal ") + group + " shader UTF-8 decode failed for kernel " +
                std::to_string(idx);
      return nil;
    }
    NSError *ns_err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&ns_err];
    if (lib == nil) {
      err_msg = std::string("Metal ") + group + " shader compilation failed for kernel " +
                std::to_string(idx) + ": " + ns_err_str(ns_err);
      return nil;
    }
    NSString *entry = [NSString stringWithUTF8String:entry_name];
    id<MTLFunction> fn = (entry != nil) ? [lib newFunctionWithName:entry] : nil;
    if (fn == nil) {
      err_msg = std::string("Metal ") + group + " entry function '" + entry_name +
                "' missing for kernel " + std::to_string(idx);
      return nil;
    }
    ns_err = nil;
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:fn error:&ns_err];
    if (pso == nil) {
      err_msg = std::string("Metal ") + group + " compute pipeline creation failed for kernel " +
                std::to_string(idx) + ": " + ns_err_str(ns_err);
      return nil;
    }
    if ([pso maxTotalThreadsPerThreadgroup] < 64u) {
      err_msg = std::string("Metal ") + group + " kernel " + std::to_string(idx) +
                " maxTotalThreadsPerThreadgroup (" +
                std::to_string(static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup])) +
                ") < 64";
      return nil;
    }
    return pso;
  }

  void ensure_dl() {
    if (dl_ready) return;
    std::string err_msg;
    @autoreleasepool {
      MTLCompileOptions *opts = make_strict_compile_options();
      for (int i = 0; i < 12; ++i) {
        id<MTLComputePipelineState> pso = compile_pipeline(
            kMetalDlMsl[i], kMetalDlMslEntries[i], "DL", i, opts, err_msg);
        if (pso == nil) break;
        dl_pipelines[i] = pso;
      }
    }
    if (!err_msg.empty()) {
      for (int i = 0; i < 12; ++i) dl_pipelines[i] = nil;
      throw std::runtime_error(err_msg);
    }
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

  void ensure_shared_buf(id<MTLBuffer> __strong &cur, size_t &cur_cap,
                         size_t req_bytes) {
    const size_t target = std::max<size_t>(req_bytes, 256u);
    if (cur != nil && cur_cap >= target) {
      return;
    }
    if (max_buffer_bytes > 0u && target > max_buffer_bytes) {
      throw std::runtime_error(
          "Metal buffer request (" + std::to_string(target) +
          " B) exceeds device maxBufferLength (" +
          std::to_string(max_buffer_bytes) + " B)");
    }
    size_t alloc = target + target / 4u;
    if (alloc < target) alloc = target;
    alloc = std::max<size_t>((alloc + 255u) & ~size_t(255u), 256u);
    if (max_buffer_bytes > 0u && alloc > max_buffer_bytes) {
      alloc = static_cast<size_t>(max_buffer_bytes);
    }
    // Release old backing storage before allocating the larger replacement to avoid 2x peak RAM.
    cur = nil;
    cur_cap = 0u;
    id<MTLBuffer> nb =
        [device newBufferWithLength:alloc
                            options:MTLResourceStorageModeShared];
    if (nb == nil) {
      throw std::runtime_error("Metal newBufferWithLength(" +
                               std::to_string(alloc) + ") failed");
    }
    cur = nb;
    cur_cap = alloc;
  }

  void ensure_buffers(size_t st_b, size_t sim_b, size_t mf_b, size_t out_b,
                      size_t flg_b) {
    ensure_shared_buf(static_buf, cap_static, st_b);
    ensure_shared_buf(sim_buf, cap_sim, sim_b);
    ensure_shared_buf(mf_buf, cap_mf, mf_b);
    ensure_shared_buf(out_buf, cap_out, out_b);
    ensure_shared_buf(flags_buf, cap_flags, flg_b);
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

  void init(int resolved, id<MTLDevice> dev) {
    std::string err_msg;
    @autoreleasepool {
      if (dev == nil) {
        err_msg = "No Metal GPU device available";
      } else {
        device_index = resolved;
        device = dev;
        device_name = ns_str_or([device name], "Metal GPU");
        max_buffer_bytes = static_cast<uint64_t>([device maxBufferLength]);
        recommended_ws_bytes =
            static_cast<uint64_t>([device recommendedMaxWorkingSetSize]);
        queue = [device newCommandQueue];
        if (queue == nil) {
          err_msg = "Metal newCommandQueue failed";
        } else {
          MTLCompileOptions *opts = make_strict_compile_options();
          for (int i = 0; i < 6; ++i) {
            id<MTLComputePipelineState> pso = compile_pipeline(
                kMetalShaderMsl[i], kMetalShaderMslEntries[i], "sweep", i, opts,
                err_msg);
            if (pso == nil) break;
            pipelines[i] = pso;
          }
        }
      }
    }
    if (!err_msg.empty()) {
      throw std::runtime_error(err_msg);
    }
  }

  MprSweepResult run_plan(const GpuPreparedPlan &plan, GpuTimings *timings,
                          bool is_dl = false,
                          std::vector<uint32_t> *raw_out = nullptr) {
    const auto t_g0 = std::chrono::steady_clock::now();
    const uint32_t pn = is_dl ? 12u : 6u;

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
    if (sim_init_b > sim_tot_b) {
      throw std::invalid_argument(
          "Metal plan sim_init_words exceeds sim_total_words");
    }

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
        if (is_dl && sim_tot_b > sim_init_b) {
          std::memset(static_cast<uint8_t *>(sim_buf.contents) + sim_init_b, 0,
                      sim_tot_b - sim_init_b);
        }

        const size_t n_chunks = plan.chunks.size();
        if (n_chunks == 0u) {
          if (mf_tot_b > 0u) std::memset(mf_buf.contents, 0, mf_tot_b);
          if (out_tot_b > 0u) std::memset(out_buf.contents, 0, out_tot_b);
          if (flg_tot_b > 0u) std::memset(flags_buf.contents, 0, flg_tot_b);
        } else {
          constexpr NSUInteger kMaxInFlight = 3u;
          NSMutableArray<id<MTLCommandBuffer>> *in_flight =
              [NSMutableArray arrayWithCapacity:kMaxInFlight];

          auto wait_oldest = [&]() {
            id<MTLCommandBuffer> cb = in_flight[0];
            [in_flight removeObjectAtIndex:0];
            [cb waitUntilCompleted];
            if (err_msg.empty() &&
                ([cb status] == MTLCommandBufferStatusError ||
                 [cb error] != nil)) {
              err_msg = "Metal command buffer execution failed: " +
                        ns_err_str([cb error]);
            }
          };

          for (size_t ci = 0u; ci < n_chunks; ++ci) {
            const auto &ch = plan.chunks[ci];
            const size_t pc_bytes = ch.pc_words.size() * sizeof(uint32_t);
            if (ch.cmd_meta.size() < static_cast<size_t>(ch.n_cmds) * 3u) {
              err_msg = "Metal chunk cmd_meta truncated";
              break;
            }
            id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
            if (cmd_buf == nil) {
              err_msg = "Metal commandBuffer creation failed";
              break;
            }

            if (ci == 0u &&
                (mf_tot_b > 0u || out_tot_b > 0u || flg_tot_b > 0u)) {
              id<MTLBlitCommandEncoder> blit = [cmd_buf blitCommandEncoder];
              if (blit == nil) {
                err_msg = "Metal blitCommandEncoder creation failed";
                break;
              }
              if (mf_tot_b > 0u) {
                [blit fillBuffer:mf_buf
                           range:NSMakeRange(0, mf_tot_b)
                           value:0];
              }
              if (out_tot_b > 0u) {
                [blit fillBuffer:out_buf
                           range:NSMakeRange(0, out_tot_b)
                           value:0];
              }
              if (flg_tot_b > 0u) {
                [blit fillBuffer:flags_buf
                           range:NSMakeRange(0, flg_tot_b)
                           value:0];
              }
              [blit endEncoding];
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
              if (static_cast<size_t>(pc_off) + 64u > pc_bytes) {
                err_msg = "Metal chunk pc_words out of bounds";
                break;
              }
              if (pid != last_pid) {
                [enc setComputePipelineState:(is_dl ? dl_pipelines[pid]
                                                    : pipelines[pid])];
                last_pid = pid;
              }
              const uint8_t *pc_ptr =
                  reinterpret_cast<const uint8_t *>(ch.pc_words.data()) +
                  pc_off;
              [enc setBytes:pc_ptr length:64 atIndex:6];
              [enc dispatchThreadgroups:MTLSizeMake(std::min(wg_x, max_wg_x), 1,
                                                    1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc endEncoding];
            if (!err_msg.empty()) break;
            [cmd_buf commit];
            [in_flight addObject:cmd_buf];

            if (in_flight.count >= kMaxInFlight) {
              wait_oldest();
              if (!err_msg.empty()) break;
            }
          }

          while (in_flight.count > 0) {
            wait_oldest();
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
        info.name = ns_str_or([dev name], "Metal GPU");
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
    id<MTLDevice> dev = nil;
    std::string err_msg;
    @autoreleasepool {
      NSArray<id<MTLDevice>> *devs = copy_all_metal_devices();
      key = resolve_device_index(devs, device_index, err_msg);
      if (key >= 0) {
        dev = devs[static_cast<NSUInteger>(key)];
      }
    }
    if (!err_msg.empty()) {
      throw std::runtime_error(err_msg);
    }
    auto it = runners_.find(key);
    if (it != runners_.end()) {
      return it->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto r = std::make_shared<MetalDeviceRunner>();
    r->init(key, dev);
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

GpuTapeOut run_tape_metal(const GpuTapeIn &in, int device_index,
                          GpuTimings *timings) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner =
      mtl::MetalRunnerCache::instance().get_or_create(device_index, &init_s);
  std::lock_guard<std::mutex> lk(runner->mtx);
  const auto t0 = std::chrono::steady_clock::now();
  runner->ensure_dl();
  if (timings != nullptr) {
    timings->init_compile_s =
        init_s +
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    timings->device_name = runner->device_name;
  }
  GpuPreparedPlan plan = make_tape_plan(in, runner->max_wg_x);
  GpuTapeOut out;
  runner->run_plan(plan, timings, /*is_dl=*/true, &out.out_words);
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
        return runner->run_plan(plan, timings, /*is_dl=*/false);
      },
      timings);
}

}  // namespace gpulite

#endif  // __APPLE__ && !__EMSCRIPTEN__
