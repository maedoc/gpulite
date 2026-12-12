#pragma once
// Self-contained Vulkan 1.1 GPU compute executor for gpulite MPR sweeps.
// Consumes SPIR-V 1.1 blobs compiled offline from gpulite/shaders/*.wgsl
// and uses VK_NO_PROTOTYPES + dlopen/LoadLibrary (zero compile-time Vulkan SDK).

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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

inline std::vector<GpuDeviceInfo> enumerate_vulkan_devices() { return {}; }

inline MprSweepResult run_mpr_sweep_vulkan(
    const MprSweepInputs &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native Vulkan backend is unavailable under Emscripten WASM");
}

inline GpuTapeOut run_tape_vulkan(const GpuTapeIn &, int = -1, GpuTimings * = nullptr) {
  throw std::runtime_error("Native Vulkan backend is unavailable under Emscripten WASM");
}

}  // namespace gpulite

#else  // !__EMSCRIPTEN__

#include "gpulite_vk_spv.hpp"
#include "gpulite_vk_spv_dl.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#ifdef MemoryBarrier
#undef MemoryBarrier
#endif
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
#else
#include <dlfcn.h>
#endif

#if defined(_WIN32) && !defined(_WIN64)
#define GPULITE_VK_PTR __stdcall
#else
#define GPULITE_VK_PTR
#endif

namespace gpulite {
namespace vk {

using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkFlags = uint32_t;

using VkInstance = struct VkInstance_T *;
using VkPhysicalDevice = struct VkPhysicalDevice_T *;
using VkDevice = struct VkDevice_T *;
using VkQueue = struct VkQueue_T *;
using VkCommandBuffer = struct VkCommandBuffer_T *;

#if defined(__LP64__) || defined(_WIN64) || \
    (defined(__x86_64__) && !defined(__ILP32__)) || defined(__aarch64__)
using VkDeviceMemory = struct VkDeviceMemory_T *;
using VkBuffer = struct VkBuffer_T *;
using VkShaderModule = struct VkShaderModule_T *;
using VkDescriptorSetLayout = struct VkDescriptorSetLayout_T *;
using VkPipelineLayout = struct VkPipelineLayout_T *;
using VkPipeline = struct VkPipeline_T *;
using VkPipelineCache = struct VkPipelineCache_T *;
using VkDescriptorPool = struct VkDescriptorPool_T *;
using VkDescriptorSet = struct VkDescriptorSet_T *;
using VkCommandPool = struct VkCommandPool_T *;
using VkFence = struct VkFence_T *;
using VkSemaphore = struct VkSemaphore_T *;
using VkSampler = struct VkSampler_T *;
using VkBufferView = struct VkBufferView_T *;
constexpr std::nullptr_t kNullHandle = nullptr;
#else
using VkDeviceMemory = uint64_t;
using VkBuffer = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkPipelineCache = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkFence = uint64_t;
using VkSemaphore = uint64_t;
using VkSampler = uint64_t;
using VkBufferView = uint64_t;
constexpr uint64_t kNullHandle = 0ull;
#endif

constexpr uint32_t make_api_version(uint32_t v, uint32_t maj, uint32_t min,
                                    uint32_t pat) {
  return (v << 29u) | (maj << 22u) | (min << 12u) | pat;
}

constexpr uint32_t kApiVersion10 = make_api_version(0u, 1u, 0u, 0u);
constexpr uint32_t kApiVersion11 = make_api_version(0u, 1u, 1u, 0u);
constexpr VkBool32 kFalse = 0u;
constexpr VkBool32 kTrue = 1u;

using PFN_vkVoidFunction = void(GPULITE_VK_PTR *)(void);

enum VkResult : int32_t {
  VK_SUCCESS = 0,
  VK_ERROR_FEATURE_NOT_PRESENT = -8,
};

enum VkStructureType : int32_t {
  VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
  VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
  VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
  VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
  VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
  VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
  VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
  VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
  VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
  VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
  VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
  VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
  VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
  VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
  VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
  VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES = 1000168000,
};

enum VkPhysicalDeviceType : int32_t {
  VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
  VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
  VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
  VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
  VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
};

enum VkQueueFlagBits : uint32_t {
  VK_QUEUE_GRAPHICS_BIT = 0x00000001u,
  VK_QUEUE_COMPUTE_BIT = 0x00000002u,
};

enum VkMemoryPropertyFlagBits : uint32_t {
  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001u,
  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u,
  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u,
  VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008u,
};

enum VkMemoryHeapFlagBits : uint32_t {
  VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001u,
};

enum VkBufferUsageFlagBits : uint32_t {
  VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001u,
  VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002u,
  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x00000010u,
  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020u,
};

enum VkInstanceCreateFlagBits : uint32_t {
  VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR = 0x00000001u,
};

enum VkCommandPoolCreateFlagBits : uint32_t {
  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u,
};

enum VkCommandBufferUsageFlagBits : uint32_t {
  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001u,
};

enum VkAccessFlagBits : uint32_t {
  VK_ACCESS_SHADER_READ_BIT = 0x00000020u,
  VK_ACCESS_SHADER_WRITE_BIT = 0x00000040u,
  VK_ACCESS_TRANSFER_READ_BIT = 0x00000800u,
  VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000u,
  VK_ACCESS_HOST_READ_BIT = 0x00002000u,
};

enum VkPipelineStageFlagBits : uint32_t {
  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800u,
  VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000u,
  VK_PIPELINE_STAGE_HOST_BIT = 0x00004000u,
};

enum VkSharingMode : int32_t { VK_SHARING_MODE_EXCLUSIVE = 0 };
enum VkShaderStageFlagBits : uint32_t { VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u };
enum VkDescriptorType : int32_t {
  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6,
  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC = 8,
};
enum VkPipelineBindPoint : int32_t { VK_PIPELINE_BIND_POINT_COMPUTE = 1 };
enum VkCommandBufferLevel : int32_t { VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0 };

struct VkExtent3D { uint32_t width, height, depth; };
struct VkPhysicalDeviceFeatures { VkBool32 words[55]; };
static_assert(sizeof(VkPhysicalDeviceFeatures) == 220u, "VkPhysicalDeviceFeatures size");

struct VkDescriptorImageInfo { VkSampler sampler; uint64_t imageView; int32_t imageLayout; };
struct VkAllocationCallbacks;
struct VkSpecializationInfo;
struct VkCommandBufferInheritanceInfo;

struct VkApplicationInfo {
  VkStructureType sType;
  const void *pNext;
  const char *pApplicationName;
  uint32_t applicationVersion;
  const char *pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  const VkApplicationInfo *pApplicationInfo;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
};

struct VkPhysicalDeviceLimits {
  uint32_t maxImageDimension1D, maxImageDimension2D, maxImageDimension3D, maxImageDimensionCube;
  uint32_t maxImageArrayLayers, maxTexelBufferElements, maxUniformBufferRange, maxStorageBufferRange;
  uint32_t maxPushConstantsSize, maxMemoryAllocationCount, maxSamplerAllocationCount;
  VkDeviceSize bufferImageGranularity, sparseAddressSpaceSize;
  uint32_t maxBoundDescriptorSets, maxPerStageDescriptorSamplers, maxPerStageDescriptorUniformBuffers;
  uint32_t maxPerStageDescriptorStorageBuffers, maxPerStageDescriptorSampledImages, maxPerStageDescriptorStorageImages;
  uint32_t maxPerStageDescriptorInputAttachments, maxPerStageResources;
  uint32_t maxDescriptorSetSamplers, maxDescriptorSetUniformBuffers, maxDescriptorSetUniformBuffersDynamic;
  uint32_t maxDescriptorSetStorageBuffers, maxDescriptorSetStorageBuffersDynamic;
  uint32_t maxDescriptorSetSampledImages, maxDescriptorSetStorageImages, maxDescriptorSetInputAttachments;
  uint32_t maxVertexInputAttributes, maxVertexInputBindings, maxVertexInputAttributeOffset, maxVertexInputBindingStride;
  uint32_t maxVertexOutputComponents, maxTessellationGenerationLevel, maxTessellationPatchSize;
  uint32_t maxTessellationControlPerVertexInputComponents, maxTessellationControlPerVertexOutputComponents;
  uint32_t maxTessellationControlPerPatchOutputComponents, maxTessellationControlTotalOutputComponents;
  uint32_t maxTessellationEvaluationInputComponents, maxTessellationEvaluationOutputComponents;
  uint32_t maxGeometryShaderInvocations, maxGeometryInputComponents, maxGeometryOutputComponents;
  uint32_t maxGeometryOutputVertices, maxGeometryTotalOutputComponents;
  uint32_t maxFragmentInputComponents, maxFragmentOutputAttachments, maxFragmentDualSrcAttachments, maxFragmentCombinedOutputResources;
  uint32_t maxComputeSharedMemorySize, maxComputeWorkGroupCount[3], maxComputeWorkGroupInvocations, maxComputeWorkGroupSize[3];
  uint32_t subPixelPrecisionBits, subTexelPrecisionBits, mipmapPrecisionBits, maxDrawIndexedIndexValue, maxDrawIndirectCount;
  float maxSamplerLodBias, maxSamplerAnisotropy;
  uint32_t maxViewports, maxViewportDimensions[2];
  float viewportBoundsRange[2];
  uint32_t viewportSubPixelBits;
  size_t minMemoryMapAlignment;
  VkDeviceSize minTexelBufferOffsetAlignment, minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment;
  int32_t minTexelOffset; uint32_t maxTexelOffset; int32_t minTexelGatherOffset; uint32_t maxTexelGatherOffset;
  float minInterpolationOffset, maxInterpolationOffset; uint32_t subPixelInterpolationOffsetBits;
  uint32_t maxFramebufferWidth, maxFramebufferHeight, maxFramebufferLayers, framebufferColorSampleCounts;
  uint32_t framebufferDepthSampleCounts, framebufferStencilSampleCounts, framebufferNoAttachmentsSampleCounts;
  uint32_t maxColorAttachments, sampledImageColorSampleCounts, sampledImageIntegerSampleCounts;
  uint32_t sampledImageDepthSampleCounts, sampledImageStencilSampleCounts, storageImageSampleCounts, maxSampleMaskWords;
  VkBool32 timestampComputeAndGraphics; float timestampPeriod;
  uint32_t maxClipDistances, maxCullDistances, maxCombinedClipAndCullDistances, discreteQueuePriorities;
  float pointSizeRange[2], lineWidthRange[2], pointSizeGranularity, lineWidthGranularity;
  VkBool32 strictLines, standardSampleLocations;
  VkDeviceSize optimalBufferCopyOffsetAlignment, optimalBufferCopyRowPitchAlignment, nonCoherentAtomSize;
};

struct VkPhysicalDeviceSparseProperties { VkBool32 words[5]; };

struct VkPhysicalDeviceProperties {
  uint32_t apiVersion, driverVersion, vendorID, deviceID;
  VkPhysicalDeviceType deviceType;
  char deviceName[256];
  uint8_t pipelineCacheUUID[16];
  VkPhysicalDeviceLimits limits;
  VkPhysicalDeviceSparseProperties sparseProperties;
};

struct VkPhysicalDeviceProperties2 {
  VkStructureType sType;
  void *pNext;
  VkPhysicalDeviceProperties properties;
};

struct VkPhysicalDeviceMaintenance3Properties {
  VkStructureType sType;
  void *pNext;
  uint32_t maxPerSetDescriptors;
  VkDeviceSize maxMemoryAllocationSize;
};

struct VkQueueFamilyProperties {
  VkFlags queueFlags;
  uint32_t queueCount, timestampValidBits;
  VkExtent3D minImageTransferGranularity;
};

struct VkDeviceQueueCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex, queueCount;
  const float *pQueuePriorities;
};

struct VkDeviceCreateInfo {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo *pQueueCreateInfos;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
  const VkPhysicalDeviceFeatures *pEnabledFeatures;
};

struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
  uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
};
struct VkMemoryRequirements { VkDeviceSize size, alignment; uint32_t memoryTypeBits; };

struct VkBufferCreateInfo {
  VkStructureType sType; const void *pNext; VkFlags flags;
  VkDeviceSize size; VkFlags usage; VkSharingMode sharingMode;
  uint32_t queueFamilyIndexCount; const uint32_t *pQueueFamilyIndices;
};

struct VkMemoryAllocateInfo {
  VkStructureType sType; const void *pNext; VkDeviceSize allocationSize; uint32_t memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
  VkStructureType sType; const void *pNext; VkFlags flags; size_t codeSize; const uint32_t *pCode;
};

struct VkDescriptorSetLayoutBinding {
  uint32_t binding; VkDescriptorType descriptorType; uint32_t descriptorCount;
  VkFlags stageFlags; const VkSampler *pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
  VkStructureType sType; const void *pNext; VkFlags flags;
  uint32_t bindingCount; const VkDescriptorSetLayoutBinding *pBindings;
};

struct VkPipelineLayoutCreateInfo {
  VkStructureType sType; const void *pNext; VkFlags flags;
  uint32_t setLayoutCount; const VkDescriptorSetLayout *pSetLayouts;
  uint32_t pushConstantRangeCount; const void *pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
  VkStructureType sType; const void *pNext; VkFlags flags;
  VkShaderStageFlagBits stage; VkShaderModule module; const char *pName;
  const VkSpecializationInfo *pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
  VkStructureType sType; const void *pNext; VkFlags flags;
  VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout;
  VkPipeline basePipelineHandle; int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize { VkDescriptorType type; uint32_t descriptorCount; };
struct VkDescriptorPoolCreateInfo {
  VkStructureType sType; const void *pNext; VkFlags flags;
  uint32_t maxSets, poolSizeCount; const VkDescriptorPoolSize *pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
  VkStructureType sType; const void *pNext; VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount; const VkDescriptorSetLayout *pSetLayouts;
};

struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset, range; };

struct VkWriteDescriptorSet {
  VkStructureType sType; const void *pNext; VkDescriptorSet dstSet;
  uint32_t dstBinding, dstArrayElement, descriptorCount; VkDescriptorType descriptorType;
  const VkDescriptorImageInfo *pImageInfo; const VkDescriptorBufferInfo *pBufferInfo;
  const VkBufferView *pTexelBufferView;
};

struct VkCommandPoolCreateInfo { VkStructureType sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex; };
struct VkCommandBufferAllocateInfo {
  VkStructureType sType; const void *pNext; VkCommandPool commandPool;
  VkCommandBufferLevel level; uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
  VkStructureType sType; const void *pNext; VkFlags flags; const VkCommandBufferInheritanceInfo *pInheritanceInfo;
};
struct VkMemoryBarrier { VkStructureType sType; const void *pNext; VkFlags srcAccessMask, dstAccessMask; };
struct VkBufferCopy { VkDeviceSize srcOffset, dstOffset, size; };
struct VkSubmitInfo {
  VkStructureType sType; const void *pNext; uint32_t waitSemaphoreCount;
  const VkSemaphore *pWaitSemaphores; const VkFlags *pWaitDstStageMask;
  uint32_t commandBufferCount; const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount; const VkSemaphore *pSignalSemaphores;
};
struct VkFenceCreateInfo { VkStructureType sType; const void *pNext; VkFlags flags; };

using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction(GPULITE_VK_PTR *)(VkInstance, const char *);
using PFN_vkEnumerateInstanceVersion = VkResult(GPULITE_VK_PTR *)(uint32_t *);
using PFN_vkCreateInstance = VkResult(GPULITE_VK_PTR *)(const VkInstanceCreateInfo *, const VkAllocationCallbacks *, VkInstance *);
using PFN_vkDestroyInstance = void(GPULITE_VK_PTR *)(VkInstance, const VkAllocationCallbacks *);
using PFN_vkEnumeratePhysicalDevices = VkResult(GPULITE_VK_PTR *)(VkInstance, uint32_t *, VkPhysicalDevice *);
using PFN_vkGetPhysicalDeviceProperties = void(GPULITE_VK_PTR *)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
using PFN_vkGetPhysicalDeviceProperties2 = void(GPULITE_VK_PTR *)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void(GPULITE_VK_PTR *)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
using PFN_vkGetPhysicalDeviceMemoryProperties = void(GPULITE_VK_PTR *)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
using PFN_vkCreateDevice = VkResult(GPULITE_VK_PTR *)(VkPhysicalDevice, const VkDeviceCreateInfo *, const VkAllocationCallbacks *, VkDevice *);
using PFN_vkDestroyDevice = void(GPULITE_VK_PTR *)(VkDevice, const VkAllocationCallbacks *);
using PFN_vkGetDeviceQueue = void(GPULITE_VK_PTR *)(VkDevice, uint32_t, uint32_t, VkQueue *);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction(GPULITE_VK_PTR *)(VkDevice, const char *);
using PFN_vkCreateBuffer = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkBufferCreateInfo *, const VkAllocationCallbacks *, VkBuffer *);
using PFN_vkDestroyBuffer = void(GPULITE_VK_PTR *)(VkDevice, VkBuffer, const VkAllocationCallbacks *);
using PFN_vkGetBufferMemoryRequirements = void(GPULITE_VK_PTR *)(VkDevice, VkBuffer, VkMemoryRequirements *);
using PFN_vkAllocateMemory = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkMemoryAllocateInfo *, const VkAllocationCallbacks *, VkDeviceMemory *);
using PFN_vkFreeMemory = void(GPULITE_VK_PTR *)(VkDevice, VkDeviceMemory, const VkAllocationCallbacks *);
using PFN_vkBindBufferMemory = VkResult(GPULITE_VK_PTR *)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult(GPULITE_VK_PTR *)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
using PFN_vkUnmapMemory = void(GPULITE_VK_PTR *)(VkDevice, VkDeviceMemory);
using PFN_vkCreateShaderModule = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *, VkShaderModule *);
using PFN_vkDestroyShaderModule = void(GPULITE_VK_PTR *)(VkDevice, VkShaderModule, const VkAllocationCallbacks *);
using PFN_vkCreateDescriptorSetLayout = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const VkAllocationCallbacks *, VkDescriptorSetLayout *);
using PFN_vkDestroyDescriptorSetLayout = void(GPULITE_VK_PTR *)(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks *);
using PFN_vkCreatePipelineLayout = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkPipelineLayoutCreateInfo *, const VkAllocationCallbacks *, VkPipelineLayout *);
using PFN_vkDestroyPipelineLayout = void(GPULITE_VK_PTR *)(VkDevice, VkPipelineLayout, const VkAllocationCallbacks *);
using PFN_vkCreateComputePipelines = VkResult(GPULITE_VK_PTR *)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const VkAllocationCallbacks *, VkPipeline *);
using PFN_vkDestroyPipeline = void(GPULITE_VK_PTR *)(VkDevice, VkPipeline, const VkAllocationCallbacks *);
using PFN_vkCreateDescriptorPool = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkDescriptorPoolCreateInfo *, const VkAllocationCallbacks *, VkDescriptorPool *);
using PFN_vkDestroyDescriptorPool = void(GPULITE_VK_PTR *)(VkDevice, VkDescriptorPool, const VkAllocationCallbacks *);
using PFN_vkAllocateDescriptorSets = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
using PFN_vkUpdateDescriptorSets = void(GPULITE_VK_PTR *)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
using PFN_vkCreateCommandPool = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkCommandPoolCreateInfo *, const VkAllocationCallbacks *, VkCommandPool *);
using PFN_vkDestroyCommandPool = void(GPULITE_VK_PTR *)(VkDevice, VkCommandPool, const VkAllocationCallbacks *);
using PFN_vkAllocateCommandBuffers = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
using PFN_vkBeginCommandBuffer = VkResult(GPULITE_VK_PTR *)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
using PFN_vkEndCommandBuffer = VkResult(GPULITE_VK_PTR *)(VkCommandBuffer);
using PFN_vkResetCommandBuffer = VkResult(GPULITE_VK_PTR *)(VkCommandBuffer, VkFlags);
using PFN_vkCmdBindPipeline = void(GPULITE_VK_PTR *)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void(GPULITE_VK_PTR *)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
using PFN_vkCmdDispatch = void(GPULITE_VK_PTR *)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkCmdPipelineBarrier = void(GPULITE_VK_PTR *)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
using PFN_vkCmdCopyBuffer = void(GPULITE_VK_PTR *)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
using PFN_vkCmdFillBuffer = void(GPULITE_VK_PTR *)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
using PFN_vkCreateFence = VkResult(GPULITE_VK_PTR *)(VkDevice, const VkFenceCreateInfo *, const VkAllocationCallbacks *, VkFence *);
using PFN_vkDestroyFence = void(GPULITE_VK_PTR *)(VkDevice, VkFence, const VkAllocationCallbacks *);
using PFN_vkResetFences = VkResult(GPULITE_VK_PTR *)(VkDevice, uint32_t, const VkFence *);
using PFN_vkWaitForFences = VkResult(GPULITE_VK_PTR *)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
using PFN_vkQueueSubmit = VkResult(GPULITE_VK_PTR *)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
using PFN_vkDeviceWaitIdle = VkResult(GPULITE_VK_PTR *)(VkDevice);

inline void vk_check(VkResult r, const char *what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string("Vulkan error in ") + what +
                             " (VkResult=" + std::to_string(static_cast<int>(r)) + ")");
  }
}

struct VkLibrary {
  std::mutex mtx;
  void *handle = nullptr;
  PFN_vkGetInstanceProcAddr gipa = nullptr;

  bool load() {
    std::lock_guard<std::mutex> lk(mtx);
    if (gipa != nullptr) return true;
#if defined(_WIN32)
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
    handle = static_cast<void *>(
        LoadLibraryExA("vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (handle != nullptr) {
      gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          GetProcAddress(static_cast<HMODULE>(handle), "vkGetInstanceProcAddr"));
    }
#elif defined(__APPLE__)
    const char *cands[] = {
        "libvulkan.1.dylib",
        "libvulkan.dylib",
        "libMoltenVK.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
        "/usr/local/lib/libMoltenVK.dylib",
    };
    for (const char *c : cands) {
      handle = dlopen(c, RTLD_NOW | RTLD_LOCAL);
      if (handle != nullptr) break;
    }
    if (handle != nullptr) {
      gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          dlsym(handle, "vkGetInstanceProcAddr"));
    }
#else
    const char *cands[] = {"libvulkan.so.1", "libvulkan.so"};
    for (const char *c : cands) {
      handle = dlopen(c, RTLD_NOW | RTLD_LOCAL);
      if (handle != nullptr) break;
    }
    if (handle != nullptr) {
      gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          dlsym(handle, "vkGetInstanceProcAddr"));
    }
#endif
    if (gipa == nullptr && handle != nullptr) {
#if defined(_WIN32)
      FreeLibrary(static_cast<HMODULE>(handle));
#else
      dlclose(handle);
#endif
      handle = nullptr;
    }
    return gipa != nullptr;
  }
};

inline VkLibrary &global_vk_lib() {
  static VkLibrary *lib = new VkLibrary();
  return *lib;
}

inline VkInstance create_vk_inst(PFN_vkGetInstanceProcAddr gipa) {
  auto enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
      gipa(nullptr, "vkEnumerateInstanceVersion"));
  uint32_t ver = kApiVersion10;
  if (enum_ver != nullptr) {
    uint32_t p = kApiVersion10;
    if (enum_ver(&p) == VK_SUCCESS) {
      ver = (p >= kApiVersion11) ? kApiVersion11 : kApiVersion10;
    }
  }
  auto create_inst =
      reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
  if (create_inst == nullptr) return nullptr;

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "gpulite";
  app.applicationVersion = 1u;
  app.pEngineName = "gpulite_vk";
  app.engineVersion = 1u;
  app.apiVersion = ver;

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance inst = nullptr;
#if defined(__APPLE__)
  const char *port_ext = "VK_KHR_portability_enumeration";
  ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  ici.enabledExtensionCount = 1u;
  ici.ppEnabledExtensionNames = &port_ext;
  if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
    ici.flags = 0u;
    ici.enabledExtensionCount = 0u;
    ici.ppEnabledExtensionNames = nullptr;
    if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return nullptr;
  }
#else
  if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
    if (ver != kApiVersion10) {
      app.apiVersion = kApiVersion10;
      if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return nullptr;
    } else {
      return nullptr;
    }
  }
#endif
  return inst;
}

struct VkBufferObj {
  VkDevice dev = nullptr;
  PFN_vkDestroyBuffer fn_destroy_buf = nullptr;
  PFN_vkFreeMemory fn_free_mem = nullptr;
  PFN_vkUnmapMemory fn_unmap_mem = nullptr;

  VkBuffer buf = kNullHandle;
  VkDeviceMemory mem = kNullHandle;
  VkDeviceSize size = 0u;
  void *mapped = nullptr;
  bool host_visible = false;

  void release() noexcept {
    if (dev != nullptr) {
      if (mapped != nullptr && fn_unmap_mem != nullptr) {
        fn_unmap_mem(dev, mem);
        mapped = nullptr;
      }
      if (buf != kNullHandle && fn_destroy_buf != nullptr) {
        fn_destroy_buf(dev, buf, nullptr);
        buf = kNullHandle;
      }
      if (mem != kNullHandle && fn_free_mem != nullptr) {
        fn_free_mem(dev, mem, nullptr);
        mem = kNullHandle;
      }
    }
    dev = nullptr;
    size = 0u;
    host_visible = false;
  }

  ~VkBufferObj() { release(); }
  VkBufferObj() = default;
  VkBufferObj(const VkBufferObj &) = delete;
  VkBufferObj &operator=(const VkBufferObj &) = delete;
};

inline int find_mem_type(const VkPhysicalDeviceMemoryProperties &mp,
                         uint32_t type_bits, uint32_t req_flags,
                         uint32_t pref_flags, bool prefer_non_hv_fallback) {
  for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
        (mp.memoryTypes[i].propertyFlags & (req_flags | pref_flags)) ==
            (req_flags | pref_flags)) {
      return static_cast<int>(i);
    }
  }
  if (prefer_non_hv_fallback) {
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) != 0u &&
          (mp.memoryTypes[i].propertyFlags &
           (req_flags | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) == req_flags) {
        return static_cast<int>(i);
      }
    }
  }
  for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
        (mp.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

class VkDeviceRunner {
 public:
  std::mutex mtx;
  std::string device_name;
  bool is_hardware_gpu = false;
  uint32_t max_wg_x = 65535u;
  uint64_t max_ssbo_range = 128ull * 1024ull * 1024ull;
  uint64_t max_alloc_size = 256ull * 1024ull * 1024ull;
  uint64_t dev_local_bytes = 256ull * 1024ull * 1024ull;

  VkPhysicalDevice pd = nullptr;
  VkDevice dev = nullptr;
  VkQueue queue = nullptr;
  uint32_t queue_family = 0u;
  VkPhysicalDeviceMemoryProperties mem_props{};

  VkDescriptorSetLayout dsl = kNullHandle;
  VkPipelineLayout pipe_layout = kNullHandle;
  VkPipeline pipelines[6]{};
  VkPipeline dl_pipelines[12]{};
  bool dl_ready = false;
  const VkPipeline *cur_pipes = nullptr;
  uint32_t cur_n = 6u;
  VkDescriptorPool desc_pool = kNullHandle;
  VkDescriptorSet desc_set = kNullHandle;
  VkCommandPool cmd_pool = kNullHandle;
  VkCommandBuffer cmd_buf = nullptr;
  VkFence fence = kNullHandle;

  // Persistent high-water-mark buffers
  VkBufferObj static_dev, static_stage;
  VkBufferObj sim_dev, sim_stage;
  VkBufferObj mf_dev;
  VkBufferObj out_dev, out_stage;
  VkBufferObj flags_dev, flags_stage;
  VkBufferObj ubo_dev, ubo_stage;
  VkBufferObj pc_dev, pc_stage;
  bool need_rebind = true;

  PFN_vkDestroyDevice fn_destroy_dev = nullptr;
  PFN_vkGetDeviceQueue fn_get_queue = nullptr;
  PFN_vkDeviceWaitIdle fn_wait_idle = nullptr;
  PFN_vkCreateBuffer fn_create_buf = nullptr;
  PFN_vkDestroyBuffer fn_destroy_buf = nullptr;
  PFN_vkGetBufferMemoryRequirements fn_get_buf_reqs = nullptr;
  PFN_vkAllocateMemory fn_alloc_mem = nullptr;
  PFN_vkFreeMemory fn_free_mem = nullptr;
  PFN_vkBindBufferMemory fn_bind_mem = nullptr;
  PFN_vkMapMemory fn_map_mem = nullptr;
  PFN_vkUnmapMemory fn_unmap_mem = nullptr;
  PFN_vkCreateShaderModule fn_create_sm = nullptr;
  PFN_vkDestroyShaderModule fn_destroy_sm = nullptr;
  PFN_vkCreateDescriptorSetLayout fn_create_dsl = nullptr;
  PFN_vkDestroyDescriptorSetLayout fn_destroy_dsl = nullptr;
  PFN_vkCreatePipelineLayout fn_create_pl = nullptr;
  PFN_vkDestroyPipelineLayout fn_destroy_pl = nullptr;
  PFN_vkCreateComputePipelines fn_create_cp = nullptr;
  PFN_vkDestroyPipeline fn_destroy_pipe = nullptr;
  PFN_vkCreateDescriptorPool fn_create_dp = nullptr;
  PFN_vkDestroyDescriptorPool fn_destroy_dp = nullptr;
  PFN_vkAllocateDescriptorSets fn_alloc_ds = nullptr;
  PFN_vkUpdateDescriptorSets fn_update_ds = nullptr;
  PFN_vkCreateCommandPool fn_create_cpool = nullptr;
  PFN_vkDestroyCommandPool fn_destroy_cpool = nullptr;
  PFN_vkAllocateCommandBuffers fn_alloc_cb = nullptr;
  PFN_vkBeginCommandBuffer fn_begin_cb = nullptr;
  PFN_vkEndCommandBuffer fn_end_cb = nullptr;
  PFN_vkResetCommandBuffer fn_reset_cb = nullptr;
  PFN_vkCmdBindPipeline fn_cmd_bind_pipe = nullptr;
  PFN_vkCmdBindDescriptorSets fn_cmd_bind_ds = nullptr;
  PFN_vkCmdDispatch fn_cmd_dispatch = nullptr;
  PFN_vkCmdPipelineBarrier fn_cmd_barrier = nullptr;
  PFN_vkCmdCopyBuffer fn_cmd_copy = nullptr;
  PFN_vkCmdFillBuffer fn_cmd_fill = nullptr;
  PFN_vkCreateFence fn_create_fence = nullptr;
  PFN_vkDestroyFence fn_destroy_fence = nullptr;
  PFN_vkResetFences fn_reset_fences = nullptr;
  PFN_vkWaitForFences fn_wait_fences = nullptr;
  PFN_vkQueueSubmit fn_queue_submit = nullptr;

  void alloc_buf(VkDeviceSize bytes, VkFlags usage, uint32_t req_mem,
                 uint32_t pref_mem, bool map_it, bool require_cached_direct,
                 VkBufferObj &out) {
    out.release();
    out.dev = dev;
    out.fn_destroy_buf = fn_destroy_buf;
    out.fn_free_mem = fn_free_mem;
    out.fn_unmap_mem = fn_unmap_mem;
    out.size = std::max<VkDeviceSize>(bytes, 64ull);

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = out.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(fn_create_buf(dev, &bci, nullptr, &out.buf), "vkCreateBuffer");

    VkMemoryRequirements reqs{};
    fn_get_buf_reqs(dev, out.buf, &reqs);
    const int mt = find_mem_type(mem_props, reqs.memoryTypeBits, req_mem,
                                 pref_mem, require_cached_direct);
    if (mt < 0) {
      out.release();
      throw std::runtime_error("Vulkan: no compatible memory type");
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = static_cast<uint32_t>(mt);
    vk_check(fn_alloc_mem(dev, &mai, nullptr, &out.mem), "vkAllocateMemory");
    vk_check(fn_bind_mem(dev, out.buf, out.mem, 0u), "vkBindBufferMemory");

    const uint32_t pflags = mem_props.memoryTypes[mt].propertyFlags;
    constexpr uint32_t kCachedDirect =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (require_cached_direct) {
      out.host_visible = map_it && ((pflags & kCachedDirect) == kCachedDirect);
    } else {
      out.host_visible = (pflags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u;
    }
    if (map_it && out.host_visible) {
      vk_check(fn_map_mem(dev, out.mem, 0u, out.size, 0u, &out.mapped),
               "vkMapMemory");
    }
  }

  void ensure_pair(VkDeviceSize need_bytes, VkFlags dev_usage,
                   bool map_dev, bool need_stage, VkFlags stage_usage,
                   bool grow_by_doubling, VkBufferObj &dev_buf,
                   VkBufferObj &stage_buf) {
    const VkDeviceSize aligned = std::max<VkDeviceSize>(64ull, (need_bytes + 63ull) & ~63ull);
    if (aligned > dev_buf.size) {
      const VkDeviceSize cap =
          grow_by_doubling
              ? std::max<VkDeviceSize>(aligned, dev_buf.size * 2u)
              : aligned;
      const uint32_t dl_req = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
      const uint32_t hv_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      const uint32_t cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
      alloc_buf(cap, dev_usage, dl_req, hv_req | cached, map_dev, true, dev_buf);
      need_rebind = true;
    }
    if (need_stage && !dev_buf.host_visible && aligned > stage_buf.size) {
      const uint32_t hv_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      alloc_buf(dev_buf.size, stage_usage, hv_req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                true, false, stage_buf);
    }
  }

  void ensure_buffers(size_t static_b, size_t sim_b, size_t mf_b, size_t out_b,
                      size_t flags_b, size_t pc_b) {
    const VkFlags ssbo_use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkFlags ubo_use = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    ensure_pair(static_b, ssbo_use, true, true, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                true, static_dev, static_stage);
    ensure_pair(sim_b, ssbo_use, true, true, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                false, sim_dev, sim_stage);
    if (mf_b > mf_dev.size) {
      const VkDeviceSize aligned = std::max<VkDeviceSize>(64ull, (mf_b + 63ull) & ~63ull);
      alloc_buf(aligned, ssbo_use, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u,
                false, false, mf_dev);
      need_rebind = true;
    }
    ensure_pair(out_b, ssbo_use, true, true, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                false, out_dev, out_stage);
    ensure_pair(flags_b, ssbo_use, true, true, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                true, flags_dev, flags_stage);
    ensure_pair(128u, ubo_use, true, true, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                false, ubo_dev, ubo_stage);
    ensure_pair(std::max<size_t>(256u, pc_b), ubo_use, true, true,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, pc_dev, pc_stage);

    if (need_rebind) {
      VkDescriptorBufferInfo dbis[7]{};
      dbis[0] = {static_dev.buf, 0u, static_dev.size};
      dbis[1] = {sim_dev.buf, 0u, sim_dev.size};
      dbis[2] = {mf_dev.buf, 0u, mf_dev.size};
      dbis[3] = {out_dev.buf, 0u, out_dev.size};
      dbis[4] = {flags_dev.buf, 0u, flags_dev.size};
      dbis[5] = {ubo_dev.buf, 0u, 128u};
      dbis[6] = {pc_dev.buf, 0u, 64u};

      VkWriteDescriptorSet writes[7]{};
      for (uint32_t b = 0u; b < 7u; ++b) {
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = desc_set;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1u;
        writes[b].descriptorType =
            (b < 5u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                     : (b == 5u ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
        writes[b].pBufferInfo = &dbis[b];
      }
      fn_update_ds(dev, 7u, writes, 0u, nullptr);
      need_rebind = false;
    }
  }

  void begin_cmd() {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(fn_begin_cb(cmd_buf, &bi), "vkBeginCommandBuffer");
  }

  void transfer_to_compute_barrier() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    fn_cmd_barrier(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &mb, 0u,
                   nullptr, 0u, nullptr);
  }

  void compute_barrier() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    fn_cmd_barrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &mb, 0u,
                   nullptr, 0u, nullptr);
  }

  void submit_and_wait() {
    vk_check(fn_end_cb(cmd_buf), "vkEndCommandBuffer");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd_buf;
    vk_check(fn_queue_submit(queue, 1u, &si, fence), "vkQueueSubmit");
    vk_check(fn_wait_fences(dev, 1u, &fence, kTrue,
                            std::numeric_limits<uint64_t>::max()),
             "vkWaitForFences");
    vk_check(fn_reset_fences(dev, 1u, &fence), "vkResetFences");
    vk_check(fn_reset_cb(cmd_buf, 0u), "vkResetCommandBuffer");
  }

  VkPipeline make_pipe(const uint32_t *code, size_t words) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = words * sizeof(uint32_t);
    smci.pCode = code;
    VkShaderModule sm = kNullHandle;
    vk_check(fn_create_sm(dev, &smci, nullptr, &sm), "vkCreateShaderModule");
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pipe_layout;
    cpci.basePipelineIndex = -1;
    VkPipeline out{};
    const VkResult pr = fn_create_cp(dev, kNullHandle, 1u, &cpci, nullptr, &out);
    fn_destroy_sm(dev, sm, nullptr);
    vk_check(pr, "vkCreateComputePipelines");
    return out;
  }

  void ensure_dl() {
    if (dl_ready) return;
    for (size_t i = 0u; i < 12u; ++i) dl_pipelines[i] = make_pipe(kVkDlSpv[i], kVkDlSpvWords[i]);
    dl_ready = true;
  }

  MprSweepResult run_plan(const GpuPreparedPlan &plan, GpuTimings *timings,
                          std::vector<uint32_t> *raw_out = nullptr) {
    const auto t_g0 = std::chrono::steady_clock::now();
    const VkPipeline *pp = cur_pipes ? cur_pipes : pipelines;
    const uint32_t pn = cur_pipes ? cur_n : 6u;

    size_t max_pc_words = 64u;
    for (const auto &ch : plan.chunks) {
      max_pc_words = std::max(max_pc_words, ch.pc_words.size());
    }
    const size_t st_b = plan.static_words.size() * sizeof(uint32_t);
    const size_t sim_init_b = plan.sim_init_words.size() * sizeof(uint32_t);
    const size_t sim_tot_b = static_cast<size_t>(plan.sim_total_words) * sizeof(uint32_t);
    const size_t mf_tot_b = static_cast<size_t>(plan.mf_total_words) * sizeof(uint32_t);
    const size_t out_tot_b = static_cast<size_t>(plan.out_total_words) * sizeof(uint32_t);
    const size_t flg_tot_b = static_cast<size_t>(plan.flags_total_words) * sizeof(uint32_t);

    ensure_buffers(st_b, sim_tot_b, mf_tot_b, out_tot_b, flg_tot_b,
                   max_pc_words * sizeof(uint32_t));

    // Upload static, pre-ring sim init prefix, and DirectoryUBO
    void *st_dst = static_dev.host_visible ? static_dev.mapped : static_stage.mapped;
    std::memcpy(st_dst, plan.static_words.data(), st_b);
    void *sim_dst = sim_dev.host_visible ? sim_dev.mapped : sim_stage.mapped;
    if (sim_init_b > 0u) {
      std::memcpy(sim_dst, plan.sim_init_words.data(), sim_init_b);
    }
    void *ubo_dst = ubo_dev.host_visible ? ubo_dev.mapped : ubo_stage.mapped;
    std::memcpy(ubo_dst, plan.ubo_words.data(), 128u);

    const size_t n_chunks = plan.chunks.size();
    for (size_t ci = 0u; ci < n_chunks; ++ci) {
      const auto &ch = plan.chunks[ci];
      const size_t pc_b = ch.pc_words.size() * sizeof(uint32_t);
      if (pc_b > 0u) {
        void *pc_dst = pc_dev.host_visible ? pc_dev.mapped : pc_stage.mapped;
        std::memcpy(pc_dst, ch.pc_words.data(), pc_b);
      }

      begin_cmd();
      bool need_tbar = false;
      if (ci == 0u) {
        if (!static_dev.host_visible && st_b > 0u) {
          VkBufferCopy cp{0u, 0u, st_b};
          fn_cmd_copy(cmd_buf, static_stage.buf, static_dev.buf, 1u, &cp);
          need_tbar = true;
        }
        if (!sim_dev.host_visible && sim_init_b > 0u) {
          VkBufferCopy cp{0u, 0u, sim_init_b};
          fn_cmd_copy(cmd_buf, sim_stage.buf, sim_dev.buf, 1u, &cp);
          need_tbar = true;
        }
        if (!ubo_dev.host_visible) {
          VkBufferCopy cp{0u, 0u, 128u};
          fn_cmd_copy(cmd_buf, ubo_stage.buf, ubo_dev.buf, 1u, &cp);
          need_tbar = true;
        }
        if (mf_tot_b > 0u) {
          fn_cmd_fill(cmd_buf, mf_dev.buf, 0u, mf_tot_b, 0u);
          need_tbar = true;
        }
        if (out_tot_b > 0u) {
          fn_cmd_fill(cmd_buf, out_dev.buf, 0u, out_tot_b, 0u);
          need_tbar = true;
        }
        if (flg_tot_b > 0u) {
          fn_cmd_fill(cmd_buf, flags_dev.buf, 0u, flg_tot_b, 0u);
          need_tbar = true;
        }
      }
      if (!pc_dev.host_visible && pc_b > 0u) {
        VkBufferCopy cp{0u, 0u, pc_b};
        fn_cmd_copy(cmd_buf, pc_stage.buf, pc_dev.buf, 1u, &cp);
        need_tbar = true;
      }
      if (need_tbar) {
        transfer_to_compute_barrier();
      }

      uint32_t last_pid = 0xFFFFFFFFu;
      for (uint32_t k = 0u; k < ch.n_cmds; ++k) {
        const uint32_t pid = ch.cmd_meta[k * 3u + 0u];
        const uint32_t wg_x = ch.cmd_meta[k * 3u + 1u];
        const uint32_t pc_off = ch.cmd_meta[k * 3u + 2u];
        if (wg_x == 0u || pid >= pn) continue;
        if (k > 0u) {
          compute_barrier();
        }
        if (pid != last_pid) {
          fn_cmd_bind_pipe(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pp[pid]);
          last_pid = pid;
        }
        fn_cmd_bind_ds(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout,
                       0u, 1u, &desc_set, 1u, &pc_off);
        fn_cmd_dispatch(cmd_buf, std::min(wg_x, max_wg_x), 1u, 1u);
      }

      const bool is_last = (ci + 1u == n_chunks);
      if (is_last) {
        const bool cp_out = !out_dev.host_visible && out_tot_b > 0u;
        const bool cp_flg = !flags_dev.host_visible && flg_tot_b > 0u;
        if (cp_out || cp_flg) {
          VkMemoryBarrier mb{};
          mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
          mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
          fn_cmd_barrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 1u, &mb, 0u,
                         nullptr, 0u, nullptr);
          if (cp_out) {
            VkBufferCopy cp{0u, 0u, out_tot_b};
            fn_cmd_copy(cmd_buf, out_dev.buf, out_stage.buf, 1u, &cp);
          }
          if (cp_flg) {
            VkBufferCopy cp{0u, 0u, flg_tot_b};
            fn_cmd_copy(cmd_buf, flags_dev.buf, flags_stage.buf, 1u, &cp);
          }
          VkMemoryBarrier mb2{};
          mb2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
          mb2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          mb2.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
          fn_cmd_barrier(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &mb2, 0u, nullptr,
                         0u, nullptr);
        } else {
          VkMemoryBarrier mb{};
          mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
          mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
          fn_cmd_barrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &mb, 0u, nullptr,
                         0u, nullptr);
        }
      }
      submit_and_wait();
    }

    const uint32_t *out_ptr = static_cast<const uint32_t *>(
        out_dev.host_visible ? out_dev.mapped : out_stage.mapped);
    const uint32_t *flg_ptr = static_cast<const uint32_t *>(
        flags_dev.host_visible ? flags_dev.mapped : flags_stage.mapped);
    const auto t_g1 = std::chrono::steady_clock::now();
    if (timings != nullptr) {
      timings->gpu_exec_map_s += std::chrono::duration<double>(t_g1 - t_g0).count();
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

class VkRunnerCache {
 public:
  static VkRunnerCache &instance() {
    static VkRunnerCache *c = new VkRunnerCache();
    return *c;
  }

  std::vector<GpuDeviceInfo> enumerate() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!ensure_inst_locked()) return {};

    uint32_t n_pd = 0u;
    if (fn_enum_pd_(inst_, &n_pd, nullptr) != VK_SUCCESS || n_pd == 0u) {
      return {};
    }
    std::vector<VkPhysicalDevice> pds(n_pd);
    if (fn_enum_pd_(inst_, &n_pd, pds.data()) != VK_SUCCESS) {
      return {};
    }

    std::vector<GpuDeviceInfo> out;
    for (uint32_t i = 0u; i < n_pd; ++i) {
      VkPhysicalDeviceProperties props{};
      fn_get_pd_props_(pds[i], &props);
      uint32_t n_qf = 0u;
      fn_get_pd_qfam_(pds[i], &n_qf, nullptr);
      std::vector<VkQueueFamilyProperties> qfams(n_qf);
      if (n_qf > 0u) fn_get_pd_qfam_(pds[i], &n_qf, qfams.data());
      bool has_comp = false;
      for (uint32_t q = 0u; q < n_qf; ++q) {
        if (qfams[q].queueCount > 0u &&
            (qfams[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
          has_comp = true;
          break;
        }
      }
      if (!has_comp || props.limits.minUniformBufferOffsetAlignment > 256u) {
        continue;
      }

      VkPhysicalDeviceMemoryProperties mp{};
      fn_get_pd_mem_(pds[i], &mp);
      uint64_t dl_bytes = 0u;
      for (uint32_t h = 0u; h < mp.memoryHeapCount; ++h) {
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
          dl_bytes += mp.memoryHeaps[h].size;
        }
      }
      if (dl_bytes == 0u && mp.memoryHeapCount > 0u) {
        dl_bytes = mp.memoryHeaps[0].size;
      }
      uint64_t max_alloc = dl_bytes;
      if (props.apiVersion >= kApiVersion11 && fn_get_pd_props2_ != nullptr) {
        VkPhysicalDeviceMaintenance3Properties m3{};
        m3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &m3;
        fn_get_pd_props2_(pds[i], &p2);
        if (m3.maxMemoryAllocationSize > 0u) max_alloc = m3.maxMemoryAllocationSize;
      }

      GpuDeviceInfo info;
      info.backend = "vulkan";
      info.index = static_cast<int>(i);
      info.id = "vulkan:" + std::to_string(i);
      info.name = props.deviceName;
      info.is_hardware_gpu =
          (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
           props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
           props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);
      info.supports_fp64 = false;  // WGSL->SPIR-V standardized on ds64
      info.device_local_bytes = dl_bytes;
      info.max_storage_binding_bytes = props.limits.maxStorageBufferRange;
      info.max_buffer_bytes = std::min<uint64_t>(max_alloc, dl_bytes);
      info.max_wg_x =
          std::min<uint32_t>(props.limits.maxComputeWorkGroupCount[0], 65535u);
      out.push_back(std::move(info));
    }
    return out;
  }

  std::shared_ptr<VkDeviceRunner> get_or_create(int requested_idx,
                                                double *init_s_out) {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mtx_);
    if (!ensure_inst_locked()) {
      throw std::runtime_error("Vulkan loader library not available");
    }

    uint32_t n_pd = 0u;
    vk_check(fn_enum_pd_(inst_, &n_pd, nullptr), "vkEnumeratePhysicalDevices");
    if (n_pd == 0u) {
      throw std::runtime_error("No Vulkan physical devices available");
    }
    std::vector<VkPhysicalDevice> pds(n_pd);
    vk_check(fn_enum_pd_(inst_, &n_pd, pds.data()), "vkEnumeratePhysicalDevices");

    int dev_idx = requested_idx;
    if (dev_idx < 0) {
      int fallback = -1;
      for (uint32_t i = 0u; i < n_pd; ++i) {
        VkPhysicalDeviceProperties pr{};
        fn_get_pd_props_(pds[i], &pr);
        if (pr.limits.minUniformBufferOffsetAlignment > 256u) continue;
        if (fallback < 0) fallback = static_cast<int>(i);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) {
          dev_idx = static_cast<int>(i);
          break;
        }
      }
      if (dev_idx < 0) dev_idx = fallback;
    }
    if (dev_idx < 0 || static_cast<uint32_t>(dev_idx) >= n_pd) {
      throw std::runtime_error("Vulkan device index out of range");
    }

    auto it = runners_.find(dev_idx);
    if (it != runners_.end()) {
      const auto t1 = std::chrono::steady_clock::now();
      if (init_s_out) *init_s_out = std::chrono::duration<double>(t1 - t0).count();
      return it->second;
    }

    auto r = std::make_shared<VkDeviceRunner>();
    r->pd = pds[static_cast<size_t>(dev_idx)];
    VkPhysicalDeviceProperties props{};
    fn_get_pd_props_(r->pd, &props);
    r->device_name = props.deviceName;
    r->is_hardware_gpu =
        (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
         props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
         props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);
    r->max_wg_x =
        std::min<uint32_t>(props.limits.maxComputeWorkGroupCount[0], 65535u);
    r->max_ssbo_range = props.limits.maxStorageBufferRange;
    fn_get_pd_mem_(r->pd, &r->mem_props);

    uint64_t dl_bytes = 0u;
    for (uint32_t h = 0u; h < r->mem_props.memoryHeapCount; ++h) {
      if (r->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        dl_bytes += r->mem_props.memoryHeaps[h].size;
      }
    }
    if (dl_bytes == 0u && r->mem_props.memoryHeapCount > 0u) {
      dl_bytes = r->mem_props.memoryHeaps[0].size;
    }
    r->dev_local_bytes = dl_bytes;
    r->max_alloc_size = dl_bytes;
    if (props.apiVersion >= kApiVersion11 && fn_get_pd_props2_ != nullptr) {
      VkPhysicalDeviceMaintenance3Properties m3{};
      m3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
      VkPhysicalDeviceProperties2 p2{};
      p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      p2.pNext = &m3;
      fn_get_pd_props2_(r->pd, &p2);
      if (m3.maxMemoryAllocationSize > 0u) r->max_alloc_size = m3.maxMemoryAllocationSize;
    }

    uint32_t n_qf = 0u;
    fn_get_pd_qfam_(r->pd, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfams(n_qf);
    fn_get_pd_qfam_(r->pd, &n_qf, qfams.data());
    int best_qf = -1;
    for (uint32_t q = 0u; q < n_qf; ++q) {
      if (qfams[q].queueCount > 0u &&
          (qfams[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        if (best_qf < 0) best_qf = static_cast<int>(q);
        if (!(qfams[q].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
          best_qf = static_cast<int>(q);
          break;
        }
      }
    }
    if (best_qf < 0) {
      throw std::runtime_error("Vulkan device has no compute queue family");
    }
    r->queue_family = static_cast<uint32_t>(best_qf);

    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = r->queue_family;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &q_prio;

    VkPhysicalDeviceFeatures enabled{};
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &enabled;
    vk_check(fn_create_dev_(r->pd, &dci, nullptr, &r->dev), "vkCreateDevice");

    auto ld = [&](const char *nm) -> PFN_vkVoidFunction {
      auto f = fn_get_dev_proc_(r->dev, nm);
      if (f == nullptr) {
        throw std::runtime_error(std::string("Missing Vulkan proc ") + nm);
      }
      return f;
    };
    r->fn_destroy_dev = reinterpret_cast<PFN_vkDestroyDevice>(ld("vkDestroyDevice"));
    r->fn_get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(ld("vkGetDeviceQueue"));
    r->fn_wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(ld("vkDeviceWaitIdle"));
    r->fn_create_buf = reinterpret_cast<PFN_vkCreateBuffer>(ld("vkCreateBuffer"));
    r->fn_destroy_buf = reinterpret_cast<PFN_vkDestroyBuffer>(ld("vkDestroyBuffer"));
    r->fn_get_buf_reqs = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(ld("vkGetBufferMemoryRequirements"));
    r->fn_alloc_mem = reinterpret_cast<PFN_vkAllocateMemory>(ld("vkAllocateMemory"));
    r->fn_free_mem = reinterpret_cast<PFN_vkFreeMemory>(ld("vkFreeMemory"));
    r->fn_bind_mem = reinterpret_cast<PFN_vkBindBufferMemory>(ld("vkBindBufferMemory"));
    r->fn_map_mem = reinterpret_cast<PFN_vkMapMemory>(ld("vkMapMemory"));
    r->fn_unmap_mem = reinterpret_cast<PFN_vkUnmapMemory>(ld("vkUnmapMemory"));
    r->fn_create_sm = reinterpret_cast<PFN_vkCreateShaderModule>(ld("vkCreateShaderModule"));
    r->fn_destroy_sm = reinterpret_cast<PFN_vkDestroyShaderModule>(ld("vkDestroyShaderModule"));
    r->fn_create_dsl = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(ld("vkCreateDescriptorSetLayout"));
    r->fn_destroy_dsl = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(ld("vkDestroyDescriptorSetLayout"));
    r->fn_create_pl = reinterpret_cast<PFN_vkCreatePipelineLayout>(ld("vkCreatePipelineLayout"));
    r->fn_destroy_pl = reinterpret_cast<PFN_vkDestroyPipelineLayout>(ld("vkDestroyPipelineLayout"));
    r->fn_create_cp = reinterpret_cast<PFN_vkCreateComputePipelines>(ld("vkCreateComputePipelines"));
    r->fn_destroy_pipe = reinterpret_cast<PFN_vkDestroyPipeline>(ld("vkDestroyPipeline"));
    r->fn_create_dp = reinterpret_cast<PFN_vkCreateDescriptorPool>(ld("vkCreateDescriptorPool"));
    r->fn_destroy_dp = reinterpret_cast<PFN_vkDestroyDescriptorPool>(ld("vkDestroyDescriptorPool"));
    r->fn_alloc_ds = reinterpret_cast<PFN_vkAllocateDescriptorSets>(ld("vkAllocateDescriptorSets"));
    r->fn_update_ds = reinterpret_cast<PFN_vkUpdateDescriptorSets>(ld("vkUpdateDescriptorSets"));
    r->fn_create_cpool = reinterpret_cast<PFN_vkCreateCommandPool>(ld("vkCreateCommandPool"));
    r->fn_destroy_cpool = reinterpret_cast<PFN_vkDestroyCommandPool>(ld("vkDestroyCommandPool"));
    r->fn_alloc_cb = reinterpret_cast<PFN_vkAllocateCommandBuffers>(ld("vkAllocateCommandBuffers"));
    r->fn_begin_cb = reinterpret_cast<PFN_vkBeginCommandBuffer>(ld("vkBeginCommandBuffer"));
    r->fn_end_cb = reinterpret_cast<PFN_vkEndCommandBuffer>(ld("vkEndCommandBuffer"));
    r->fn_reset_cb = reinterpret_cast<PFN_vkResetCommandBuffer>(ld("vkResetCommandBuffer"));
    r->fn_cmd_bind_pipe = reinterpret_cast<PFN_vkCmdBindPipeline>(ld("vkCmdBindPipeline"));
    r->fn_cmd_bind_ds = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(ld("vkCmdBindDescriptorSets"));
    r->fn_cmd_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(ld("vkCmdDispatch"));
    r->fn_cmd_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(ld("vkCmdPipelineBarrier"));
    r->fn_cmd_copy = reinterpret_cast<PFN_vkCmdCopyBuffer>(ld("vkCmdCopyBuffer"));
    r->fn_cmd_fill = reinterpret_cast<PFN_vkCmdFillBuffer>(ld("vkCmdFillBuffer"));
    r->fn_create_fence = reinterpret_cast<PFN_vkCreateFence>(ld("vkCreateFence"));
    r->fn_destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(ld("vkDestroyFence"));
    r->fn_reset_fences = reinterpret_cast<PFN_vkResetFences>(ld("vkResetFences"));
    r->fn_wait_fences = reinterpret_cast<PFN_vkWaitForFences>(ld("vkWaitForFences"));
    r->fn_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(ld("vkQueueSubmit"));

    r->fn_get_queue(r->dev, r->queue_family, 0u, &r->queue);

    // 5 storage buffers (0..4) + 1 uniform buffer (5) + 1 dynamic uniform buffer (6)
    VkDescriptorSetLayoutBinding bindings[7]{};
    for (uint32_t b = 0u; b < 7u; ++b) {
      bindings[b].binding = b;
      bindings[b].descriptorType =
          (b < 5u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                   : (b == 5u ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                              : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
      bindings[b].descriptorCount = 1u;
      bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 7u;
    dslci.pBindings = bindings;
    vk_check(r->fn_create_dsl(r->dev, &dslci, nullptr, &r->dsl),
             "vkCreateDescriptorSetLayout");

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &r->dsl;
    vk_check(r->fn_create_pl(r->dev, &plci, nullptr, &r->pipe_layout),
             "vkCreatePipelineLayout");

    for (size_t i = 0u; i < 6u; ++i) {
      VkShaderModuleCreateInfo smci{};
      smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      smci.codeSize = kVkShaderSpvWords[i] * sizeof(uint32_t);
      smci.pCode = kVkShaderSpv[i];
      VkShaderModule sm = kNullHandle;
      vk_check(r->fn_create_sm(r->dev, &smci, nullptr, &sm), "vkCreateShaderModule");

      VkComputePipelineCreateInfo cpci{};
      cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
      cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
      cpci.stage.module = sm;
      cpci.stage.pName = "main";
      cpci.layout = r->pipe_layout;
      cpci.basePipelineIndex = -1;
      const VkResult pr = r->fn_create_cp(r->dev, kNullHandle, 1u, &cpci,
                                          nullptr, &r->pipelines[i]);
      r->fn_destroy_sm(r->dev, sm, nullptr);
      vk_check(pr, "vkCreateComputePipelines");
    }

    VkDescriptorPoolSize pool_sizes[3]{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5u};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1u;
    dpci.poolSizeCount = 3u;
    dpci.pPoolSizes = pool_sizes;
    vk_check(r->fn_create_dp(r->dev, &dpci, nullptr, &r->desc_pool),
             "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = r->desc_pool;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts = &r->dsl;
    vk_check(r->fn_alloc_ds(r->dev, &dsai, &r->desc_set),
             "vkAllocateDescriptorSets");

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = r->queue_family;
    vk_check(r->fn_create_cpool(r->dev, &cpci, nullptr, &r->cmd_pool),
             "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = r->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    vk_check(r->fn_alloc_cb(r->dev, &cbai, &r->cmd_buf),
             "vkAllocateCommandBuffers");

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vk_check(r->fn_create_fence(r->dev, &fci, nullptr, &r->fence), "vkCreateFence");

    runners_.emplace(dev_idx, r);
    const auto t1 = std::chrono::steady_clock::now();
    if (init_s_out) *init_s_out = std::chrono::duration<double>(t1 - t0).count();
    return r;
  }

 private:
  bool ensure_inst_locked() {
    if (inst_ != nullptr) return true;
    VkLibrary &lib = global_vk_lib();
    if (!lib.load() || lib.gipa == nullptr) return false;
    inst_ = create_vk_inst(lib.gipa);
    if (inst_ == nullptr) return false;

    auto li = [&](const char *nm) { return lib.gipa(inst_, nm); };
    fn_enum_pd_ = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(li("vkEnumeratePhysicalDevices"));
    fn_get_pd_props_ = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(li("vkGetPhysicalDeviceProperties"));
    fn_get_pd_props2_ = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(li("vkGetPhysicalDeviceProperties2"));
    fn_get_pd_qfam_ = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(li("vkGetPhysicalDeviceQueueFamilyProperties"));
    fn_get_pd_mem_ = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(li("vkGetPhysicalDeviceMemoryProperties"));
    fn_create_dev_ = reinterpret_cast<PFN_vkCreateDevice>(li("vkCreateDevice"));
    fn_get_dev_proc_ = reinterpret_cast<PFN_vkGetDeviceProcAddr>(li("vkGetDeviceProcAddr"));
    return fn_enum_pd_ && fn_get_pd_props_ && fn_get_pd_qfam_ && fn_get_pd_mem_ &&
           fn_create_dev_ && fn_get_dev_proc_;
  }

  std::mutex mtx_;
  VkInstance inst_ = nullptr;
  PFN_vkEnumeratePhysicalDevices fn_enum_pd_ = nullptr;
  PFN_vkGetPhysicalDeviceProperties fn_get_pd_props_ = nullptr;
  PFN_vkGetPhysicalDeviceProperties2 fn_get_pd_props2_ = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties fn_get_pd_qfam_ = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties fn_get_pd_mem_ = nullptr;
  PFN_vkCreateDevice fn_create_dev_ = nullptr;
  PFN_vkGetDeviceProcAddr fn_get_dev_proc_ = nullptr;
  std::unordered_map<int, std::shared_ptr<VkDeviceRunner>> runners_;
};

}  // namespace vk

inline std::vector<GpuDeviceInfo> enumerate_vulkan_devices() {
  return vk::VkRunnerCache::instance().enumerate();
}

inline GpuTapeOut run_tape_vulkan(const GpuTapeIn &in, int device_index = -1,
                                  GpuTimings *timings = nullptr) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner = vk::VkRunnerCache::instance().get_or_create(device_index, &init_s);
  std::lock_guard<std::mutex> lk(runner->mtx);
  const auto t0 = std::chrono::steady_clock::now();
  runner->ensure_dl();
  const auto t1 = std::chrono::steady_clock::now();
  if (timings != nullptr) {
    timings->init_compile_s = init_s + std::chrono::duration<double>(t1 - t0).count();
    timings->device_name = runner->device_name;
  }
  GpuPreparedPlan plan = make_tape_plan(in, runner->max_wg_x);
  runner->cur_pipes = runner->dl_pipelines;
  runner->cur_n = 12u;
  GpuTapeOut out;
  try {
    runner->run_plan(plan, timings, &out.out_words);
  } catch (...) {
    runner->cur_pipes = nullptr;
    runner->cur_n = 6u;
    throw;
  }
  runner->cur_pipes = nullptr;
  runner->cur_n = 6u;
  return out;
}

inline MprSweepResult run_mpr_sweep_vulkan(
    const MprSweepInputs &in, int device_index = -1,
    GpuTimings *timings = nullptr) {
  if (timings != nullptr) *timings = GpuTimings{};
  double init_s = 0.0;
  auto runner = vk::VkRunnerCache::instance().get_or_create(device_index, &init_s);
  if (timings != nullptr) {
    timings->init_compile_s = init_s;
    timings->device_name = runner->device_name;
  }

  std::lock_guard<std::mutex> lk(runner->mtx);
  const uint64_t lim_bind = std::max<uint64_t>(
      4096ull, std::min(runner->max_ssbo_range, runner->max_alloc_size));
  const uint64_t lim_vram = std::min<uint64_t>(lim_bind, runner->dev_local_bytes);
  return run_batched_gpu_sweep(
      in, lim_bind, lim_vram, runner->max_wg_x,
      [&](const GpuPreparedPlan &plan) {
        return runner->run_plan(plan, timings);
      },
      timings);
}

}  // namespace gpulite

#endif  // !__EMSCRIPTEN__
