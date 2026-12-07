// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader_recompiler/virtual_wave_gpu_abi.h"
#include "video_core/renderer_vulkan/vk_storage_compute_kernel.h"

namespace Vulkan {

class VirtualWaveReference {
public:
    using Dispatch = Shader::Virtual::Gpu::Dispatch;

    VkResult Initialize(VkDevice dev, PFN_vkGetDeviceProcAddr get, VkPhysicalDeviceLimits caps,
                        std::span<const std::uint32_t> spirv, bool cooperative = false) {
        if (cooperative &&
            (caps.maxComputeWorkGroupInvocations < 64 || caps.maxComputeWorkGroupSize[0] < 64)) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        return kernel.Initialize(dev, get, caps, spirv, sizeof(Dispatch));
    }

    bool BindBuffers(VkDescriptorBufferInfo program, VkDescriptorBufferInfo state) {
        return kernel.BindBuffers(program, state);
    }

    bool Record(VkCommandBuffer cmd, const Dispatch& params) const {
        using namespace Shader::Virtual::Gpu;
        const auto group_words = GroupWords(params.invocations, params.lds_words);
        if (params.version != AbiVersion || params.discover_resources > 1 || !group_words ||
            !params.groups || !params.instructions || !params.budget ||
            params.instructions >
                kernel.InputBytes() / (InstructionWords * sizeof(Shader::Virtual::Word)) ||
            params.groups > kernel.OutputBytes() /
                                (VkDeviceSize{group_words} * sizeof(Shader::Virtual::Word))) {
            return false;
        }
        const bool parallel_read_only = params.serial_group == ParallelReadOnlyGroups;
        if (parallel_read_only && params.gds_group)
            return false;
        if (params.buffer_words != 0) {
            const auto count = std::max(1u, params.buffer_count);
            if ((!parallel_read_only && params.serial_group >= params.groups) ||
                (parallel_read_only && params.buffer_count == 0) || count > MaxRawBuffers ||
                (VkDeviceSize{group_words} * params.groups + RawBufferHeader * count +
                 params.buffer_words) *
                        sizeof(Shader::Virtual::Word) >
                    kernel.OutputBytes()) {
                return false;
            }
            // One group at a time when resources are shared. The caller must
            // order subsequent group dispatches with storage-buffer dependencies.
            return kernel.Record(cmd, std::as_bytes(std::span{&params, 1}),
                                 parallel_read_only ? params.groups : 1u);
        }
        if (parallel_read_only)
            return !params.buffer_count && !params.gds_group &&
                   kernel.Record(cmd, std::as_bytes(std::span{&params, 1}), params.groups);
        if (params.discover_resources) {
            return !params.buffer_count && !params.gds_group && params.serial_group < params.groups &&
                   kernel.Record(cmd, std::as_bytes(std::span{&params, 1}), 1);
        }
        return params.serial_group == 0 && params.buffer_count == 0 && params.gds_group == 0 &&
               kernel.Record(cmd, std::as_bytes(std::span{&params, 1}), params.groups);
    }

private:
    StorageComputeKernel kernel;
};

} // namespace Vulkan
