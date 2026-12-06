// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "vk_storage_compute_kernel.h"

namespace Vulkan {

class VirtualAttachmentSamples {
    static constexpr std::uint32_t LocalSize = 64;

public:
    struct Dispatch {
        std::uint32_t width, height, samples, upload;
        std::uint32_t origin_x{}, origin_y{};
    };

    VkResult Initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkPhysicalDeviceLimits caps,
                        std::span<const std::uint32_t> module, bool depth = false) {
        if (caps.maxComputeWorkGroupInvocations < LocalSize ||
            caps.maxComputeWorkGroupSize[0] < LocalSize)
            return VK_ERROR_FEATURE_NOT_PRESENT;
        const auto result = kernel.Initialize(device, get, caps, module, sizeof(Dispatch),
                                              depth ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                                    : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        if (result == VK_SUCCESS)
            read_only = depth;
        return result;
    }

    bool BindImage(VkImageView image, VkDescriptorBufferInfo buffer) {
        return kernel.BindImage({{}, image, VK_IMAGE_LAYOUT_GENERAL}, buffer);
    }

    bool Record(VkCommandBuffer cmd, Dispatch info) const {
        const std::uint64_t pixels = std::uint64_t{info.width} * info.height;
        if (!pixels || pixels > 0xffffffffu || info.upload > 1 || (read_only && info.upload) ||
            std::uint64_t{info.origin_x} + info.width > 0x7fffffffu ||
            std::uint64_t{info.origin_y} + info.height > 0x7fffffffu ||
            (info.samples != 2 && info.samples != 4 && info.samples != 8 && info.samples != 16) ||
            pixels * info.samples * 4 > kernel.OutputBytes()) {
            return false;
        }
        return kernel.Record(cmd, std::as_bytes(std::span{&info, 1}),
                             static_cast<std::uint32_t>((pixels + LocalSize - 1) / LocalSize));
    }

private:
    StorageComputeKernel kernel;
    bool read_only{};
};

} // namespace Vulkan
