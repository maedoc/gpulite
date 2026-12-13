#pragma once
// Self-contained Apple Metal GPU compute executor for gpulite MPR sweeps and DL tapes.
// Consumes MSL 2.3 shaders compiled offline from gpulite/shaders/*.wgsl and shaders_dl/*.wgsl.

#include <stdexcept>
#include <vector>

#include "gpu_common.hpp"
#include "mpr_sweep.hpp"

#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)

namespace gpulite {

inline std::vector<GpuDeviceInfo> enumerate_metal_devices() { return {}; }

inline MprSweepResult run_mpr_sweep_metal(
    const MprSweepInputs &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native Metal backend is only available on macOS");
}

inline GpuTapeOut run_tape_metal(const GpuTapeIn &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native Metal backend is only available on macOS");
}

}  // namespace gpulite

#else  // __APPLE__ && !__EMSCRIPTEN__

namespace gpulite {

std::vector<GpuDeviceInfo> enumerate_metal_devices();

MprSweepResult run_mpr_sweep_metal(
    const MprSweepInputs &in, int device_index = -1,
    GpuTimings *timings = nullptr);

GpuTapeOut run_tape_metal(const GpuTapeIn &in, int device_index = -1,
                          GpuTimings *timings = nullptr);

}  // namespace gpulite

#endif  // __APPLE__ && !__EMSCRIPTEN__
