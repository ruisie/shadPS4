// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader_recompiler/fragment_raster_gpu_abi.h"
#include "video_core/renderer_vulkan/vk_storage_compute_kernel.h"

namespace Vulkan {

class VirtualFragmentRaster {
public:
    using Dispatch = Shader::Fragment::Gpu::Dispatch;

    VkResult Initialize(VkDevice dev, PFN_vkGetDeviceProcAddr get, VkPhysicalDeviceLimits caps,
                        std::span<const std::uint32_t> spirv) {
        using Shader::Fragment::Gpu::LocalSize;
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
        using namespace Shader::Fragment::Gpu;
        if (params.version != AbiVersion || !params.quads || !params.samples ||
            params.samples > 16 ||
            params.coverage_mode > static_cast<Word>(CoverageMode::DiamondExitLine) ||
            params.reserved1) {
            return false;
        }
        const std::uint64_t input_words =
            HeaderWords + params.samples * 2u + std::uint64_t{params.quads} * 2u;
        if (input_words > kernel.InputBytes() / 4 ||
            params.quads > kernel.OutputBytes() / (QuadWords * 4)) {
            return false;
        }
        const auto groups = (params.quads - 1) / LocalSize + 1;
        return kernel.Record(cmd, std::as_bytes(std::span{&params, 1}), groups);
    }

private:
    StorageComputeKernel kernel;
};

} // namespace Vulkan
