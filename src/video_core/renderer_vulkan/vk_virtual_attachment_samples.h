// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "vk_storage_compute_kernel.h"

namespace Vulkan {

class VirtualAttachmentSamples {
    static constexpr std::uint32_t LocalSize = 64;

public:
    struct Dispatch {
        std::uint32_t width, height, layers, samples, upload;
        std::uint32_t origin_x{}, origin_y{};
    };

    VkResult Initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkPhysicalDeviceLimits caps,
                        std::span<const std::uint32_t> module, bool depth = false,
                        std::uint32_t bytes_per_sample = 4) {
        if (caps.maxComputeWorkGroupInvocations < LocalSize ||
            caps.maxComputeWorkGroupSize[0] < LocalSize ||
            (bytes_per_sample != 4 && bytes_per_sample != 8 && bytes_per_sample != 16))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        const auto result = kernel.Initialize(device, get, caps, module, sizeof(Dispatch),
                                              depth ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                                    : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        if (result == VK_SUCCESS) {
            read_only = depth;
            sample_bytes = bytes_per_sample;
        }
        return result;
    }

    bool BindImage(VkImageView image, VkDescriptorBufferInfo buffer) {
        return kernel.BindImage({{}, image, VK_IMAGE_LAYOUT_GENERAL}, buffer);
    }

    bool Record(VkCommandBuffer cmd, Dispatch info) const {
        const std::uint64_t pixels = std::uint64_t{info.width} * info.height;
        const std::uint64_t layer_pixels = pixels * info.layers;
        if (!pixels || !info.layers || layer_pixels > 0xffffffffu || info.upload > 1 ||
            (read_only && info.upload) ||
            std::uint64_t{info.origin_x} + info.width > 0x7fffffffu ||
            std::uint64_t{info.origin_y} + info.height > 0x7fffffffu ||
            (info.samples != 2 && info.samples != 4 && info.samples != 8 && info.samples != 16) ||
            layer_pixels * info.samples * sample_bytes > kernel.OutputBytes()) {
            return false;
        }
        return kernel.Record(cmd, std::as_bytes(std::span{&info, 1}),
                             static_cast<std::uint32_t>((layer_pixels + LocalSize - 1) / LocalSize));
    }

private:
    StorageComputeKernel kernel;
    std::uint32_t sample_bytes = 4;
    bool read_only{};
};

} // namespace Vulkan
