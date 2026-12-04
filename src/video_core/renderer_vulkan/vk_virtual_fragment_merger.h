// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader_recompiler/fragment_merger_gpu_abi.h"
#include "video_core/renderer_vulkan/vk_storage_compute_kernel.h"

namespace Vulkan {

class VirtualFragmentMerger {
public:
    using Dispatch = Shader::Fragment::GpuMerge::Dispatch;

    VkResult Initialize(VkDevice dev, PFN_vkGetDeviceProcAddr get, VkPhysicalDeviceLimits caps,
                        std::span<const std::uint32_t> spirv) {
        using Shader::Fragment::GpuMerge::LocalSize;
        if (caps.maxComputeWorkGroupInvocations < LocalSize ||
            caps.maxComputeWorkGroupSize[0] < LocalSize) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        return kernel.Initialize(dev, get, caps, spirv, sizeof(Dispatch));
    }

    bool BindBuffers(VkDescriptorBufferInfo input, VkDescriptorBufferInfo output) {
        return kernel.BindBuffers(input, output);
    }

    bool Record(VkCommandBuffer cmd, const Dispatch& params) const {
        using namespace Shader::Fragment::GpuMerge;
        if (params.version != AbiVersion || !params.samples || params.reserved0 ||
            params.reserved1 || params.reserved2) {
            return false;
        }
        const std::uint64_t input_words = ConfigWords +
                                          std::uint64_t{params.samples} * SampleWords +
                                          std::uint64_t{params.events} * EventWords;
        if (input_words > kernel.InputBytes() / 4 ||
            params.samples > kernel.OutputBytes() / (OutputWords * 4)) {
            return false;
        }
        return kernel.Record(cmd, std::as_bytes(std::span{&params, 1}),
                             (params.samples - 1) / Shader::Fragment::GpuMerge::LocalSize + 1);
    }

private:
    StorageComputeKernel kernel;
};

} // namespace Vulkan
