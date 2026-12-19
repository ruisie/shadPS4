// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vulkan/vulkan.h>

namespace Vulkan {

// Writes changed depth or stencil samples after the caller transitions the attachment for rendering.
class VirtualDepthWriteback {
public:
    static constexpr std::uint32_t PreserveSample = 0xffffffffu;

    static constexpr std::optional<std::uint32_t> EncodeSample(std::uint32_t previous,
                                                               std::uint32_t next,
                                                               bool unorm16 = false,
                                                               bool unorm24 = false) {
        if ((unorm16 && (previous > 0xffffu || next > 0xffffu)) ||
            (unorm24 && (previous > 0xffffffu || next > 0xffffffu)))
            return std::nullopt;
        if (next == previous)
            return PreserveSample;
        if (unorm16 || unorm24 || next == 0 ||
            (next >= 0x00800000u && next <= 0x3f800000u))
            return next;
        return std::nullopt;
    }

    VirtualDepthWriteback() = default;
    VirtualDepthWriteback(const VirtualDepthWriteback&) = delete;
    VirtualDepthWriteback& operator=(const VirtualDepthWriteback&) = delete;

    ~VirtualDepthWriteback() {
        if (pool)
            destroy_pool(device, pool, nullptr);
        if (pipeline)
            destroy_pipeline(device, pipeline, nullptr);
        if (layout)
            destroy_layout(device, layout, nullptr);
        if (set_layout)
            destroy_set_layout(device, set_layout, nullptr);
    }

    VkResult Initialize(VkDevice dev, PFN_vkGetDeviceProcAddr get, VkPhysicalDeviceLimits limits,
                        std::span<const std::uint32_t> vertex,
                        std::span<const std::uint32_t> fragment, VkExtent2D size,
                        VkSampleCountFlagBits samples, VkFormat format = VK_FORMAT_D32_SFLOAT,
                        bool stencil_only = false, VkOffset2D origin = {},
                        std::uint32_t layers = 1) {
        if (device || !dev || !get || vertex.empty() || fragment.empty() || !size.width ||
            !size.height || origin.x < 0 || origin.y < 0 ||
            std::uint64_t{static_cast<std::uint32_t>(origin.x)} + size.width >
                limits.maxFramebufferWidth ||
            std::uint64_t{static_cast<std::uint32_t>(origin.y)} + size.height >
                limits.maxFramebufferHeight ||
            size.width > limits.maxViewportDimensions[0] ||
            size.height > limits.maxViewportDimensions[1] ||
            !layers || layers > limits.maxFramebufferLayers ||
            (samples != VK_SAMPLE_COUNT_2_BIT && samples != VK_SAMPLE_COUNT_4_BIT &&
             samples != VK_SAMPLE_COUNT_8_BIT) ||
            (format != VK_FORMAT_D32_SFLOAT && format != VK_FORMAT_D32_SFLOAT_S8_UINT &&
             format != VK_FORMAT_D16_UNORM && format != VK_FORMAT_D16_UNORM_S8_UINT &&
             format != VK_FORMAT_D24_UNORM_S8_UINT) ||
            (stencil_only && format != VK_FORMAT_D32_SFLOAT_S8_UINT &&
             format != VK_FORMAT_D16_UNORM_S8_UINT && format != VK_FORMAT_D24_UNORM_S8_UINT) ||
            !((stencil_only ? limits.framebufferStencilSampleCounts
                            : limits.framebufferDepthSampleCounts) & samples))
            return VK_ERROR_INITIALIZATION_FAILED;

        const std::uint64_t pixels = std::uint64_t{size.width} * size.height;
        if (pixels > limits.maxStorageBufferRange /
                         (std::uint64_t{layers} * samples * sizeof(std::uint32_t)) ||
            limits.maxPushConstantsSize < sizeof(PushConstants) ||
            !limits.maxPerStageDescriptorStorageBuffers || !limits.maxDescriptorSetStorageBuffers)
            return VK_ERROR_FEATURE_NOT_PRESENT;
        bytes = pixels * layers * samples * sizeof(std::uint32_t);
        region = {origin, size};
        constants = {size.width, static_cast<std::uint32_t>(samples), 0,
                     static_cast<std::uint32_t>(origin.x), static_cast<std::uint32_t>(origin.y),
                     size.height, layers};
        write_stencil = stencil_only;
        buffer_alignment = limits.minStorageBufferOffsetAlignment;
        device = dev;

        const auto load = [dev, get](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(get(dev, name));
            return fn != nullptr;
        };
        PFN_vkCreateDescriptorSetLayout create_set_layout{};
        PFN_vkCreatePipelineLayout create_layout{};
        PFN_vkCreateShaderModule create_module{};
        PFN_vkDestroyShaderModule destroy_module{};
        PFN_vkCreateGraphicsPipelines create_pipeline{};
        PFN_vkCreateDescriptorPool create_pool{};
        PFN_vkAllocateDescriptorSets allocate_sets{};
        if (!load(create_set_layout, "vkCreateDescriptorSetLayout") ||
            !load(destroy_set_layout, "vkDestroyDescriptorSetLayout") ||
            !load(create_layout, "vkCreatePipelineLayout") ||
            !load(destroy_layout, "vkDestroyPipelineLayout") ||
            !load(create_module, "vkCreateShaderModule") ||
            !load(destroy_module, "vkDestroyShaderModule") ||
            !load(create_pipeline, "vkCreateGraphicsPipelines") ||
            !load(destroy_pipeline, "vkDestroyPipeline") ||
            !load(create_pool, "vkCreateDescriptorPool") ||
            !load(destroy_pool, "vkDestroyDescriptorPool") ||
            !load(allocate_sets, "vkAllocateDescriptorSets") ||
            !load(update_sets, "vkUpdateDescriptorSets") ||
            !load(begin_rendering, "vkCmdBeginRendering") ||
            !load(end_rendering, "vkCmdEndRendering") ||
            !load(bind_pipeline, "vkCmdBindPipeline") ||
            !load(bind_sets, "vkCmdBindDescriptorSets") ||
            !load(push_constants, "vkCmdPushConstants") || !load(draw, "vkCmdDraw") ||
            (write_stencil && !load(set_stencil_write_mask, "vkCmdSetStencilWriteMask")))
            return VK_ERROR_INITIALIZATION_FAILED;

        const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        const VkDescriptorSetLayoutCreateInfo set_info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &binding};
        auto result = create_set_layout(device, &set_info, nullptr, &set_layout);
        if (result != VK_SUCCESS)
            return result;
        const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants)};
        const VkPipelineLayoutCreateInfo layout_info{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout, 1, &push};
        result = create_layout(device, &layout_info, nullptr, &layout);
        if (result != VK_SUCCESS)
            return result;

        const std::span<const std::uint32_t> programs[]{vertex, fragment};
        VkPipelineShaderStageCreateInfo stages[]{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             nullptr,
             0,
             VK_SHADER_STAGE_VERTEX_BIT,
             {},
             "main",
             nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             nullptr,
             0,
             VK_SHADER_STAGE_FRAGMENT_BIT,
             {},
             "main",
             nullptr}};
        for (std::size_t i = 0; i < 2; ++i) {
            const VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                                nullptr, 0, programs[i].size_bytes(),
                                                programs[i].data()};
            result = create_module(device, &info, nullptr, &stages[i].module);
            if (result != VK_SUCCESS) {
                if (i != 0)
                    destroy_module(device, stages[0].module, nullptr);
                return result;
            }
        }
        const VkViewport viewport{
            static_cast<float>(origin.x), static_cast<float>(origin.y),
            static_cast<float>(size.width), static_cast<float>(size.height), 0, 1};
        const VkPipelineViewportStateCreateInfo viewport_info{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            nullptr,
            0,
            1,
            &viewport,
            1,
            &region};
        const VkPipelineVertexInputStateCreateInfo input{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            nullptr,
            0,
            0,
            nullptr,
            0,
            nullptr};
        const VkPipelineInputAssemblyStateCreateInfo assembly{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        const VkPipelineRasterizationStateCreateInfo raster{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            nullptr,
            0,
            VK_FALSE,
            VK_FALSE,
            VK_POLYGON_MODE_FILL,
            VK_CULL_MODE_NONE,
            VK_FRONT_FACE_COUNTER_CLOCKWISE,
            VK_FALSE,
            0,
            0,
            0,
            1};
        const VkPipelineMultisampleStateCreateInfo msaa{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            nullptr,
            0,
            samples,
            VK_TRUE,
            1,
            nullptr,
            VK_FALSE,
            VK_FALSE};
        const VkStencilOpState invert{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_INVERT,
                                      VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, 0};
        const VkPipelineDepthStencilStateCreateInfo depth{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            nullptr,
            0,
            write_stencil ? VK_FALSE : VK_TRUE,
            write_stencil ? VK_FALSE : VK_TRUE,
            VK_COMPARE_OP_ALWAYS,
            VK_FALSE,
            write_stencil ? VK_TRUE : VK_FALSE,
            invert,
            invert,
            0,
            1};
        const VkDynamicState stencil_dynamic = VK_DYNAMIC_STATE_STENCIL_WRITE_MASK;
        const VkPipelineDynamicStateCreateInfo dynamic{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &stencil_dynamic};
        const VkPipelineRenderingCreateInfo rendering{
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            nullptr,
            0,
            0,
            nullptr,
            write_stencil ? VK_FORMAT_UNDEFINED : format,
            write_stencil ? format : VK_FORMAT_UNDEFINED};
        const VkGraphicsPipelineCreateInfo pipeline_info{
            VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            &rendering,
            0,
            2,
            stages,
            &input,
            &assembly,
            nullptr,
            &viewport_info,
            &raster,
            &msaa,
            &depth,
            nullptr,
            write_stencil ? &dynamic : nullptr,
            layout,
            VK_NULL_HANDLE,
            0,
            VK_NULL_HANDLE,
            -1};
        result = create_pipeline(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
        for (const auto& stage : stages)
            destroy_module(device, stage.module, nullptr);
        if (result != VK_SUCCESS)
            return result;

        const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        const VkDescriptorPoolCreateInfo pool_info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &pool_size};
        result = create_pool(device, &pool_info, nullptr, &pool);
        if (result != VK_SUCCESS)
            return result;
        const VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                nullptr, pool, 1, &set_layout};
        return allocate_sets(device, &alloc, &set);
    }

    bool BindBuffer(VkDescriptorBufferInfo buffer) {
        if (!set || !buffer.buffer || buffer.offset % buffer_alignment || buffer.range < bytes)
            return false;
        buffer.range = bytes;
        const VkWriteDescriptorSet write{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set,     0,      0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &buffer, nullptr};
        update_sets(device, 1, &write, 0, nullptr);
        bound = true;
        return true;
    }

    bool Record(VkCommandBuffer cmd, VkImageView target,
                std::uint32_t changed_bits = 0xffu) const {
        if (!cmd || !target || !bound || (write_stencil && (changed_bits & ~0xffu)))
            return false;
        const VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                                   nullptr,
                                                   target,
                                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                                   VK_RESOLVE_MODE_NONE,
                                                   VK_NULL_HANDLE,
                                                   VK_IMAGE_LAYOUT_UNDEFINED,
                                                   VK_ATTACHMENT_LOAD_OP_LOAD,
                                                   VK_ATTACHMENT_STORE_OP_STORE,
                                                   {}};
        const VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO,
                                        nullptr,
                                        0,
                                        region,
                                        constants.layers,
                                        0,
                                        0,
                                        nullptr,
                                        write_stencil ? nullptr : &attachment,
                                        write_stencil ? &attachment : nullptr};
        begin_rendering(cmd, &rendering);
        bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        bind_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
        if (write_stencil) {
            auto pass = constants;
            for (std::uint32_t bit = 1; bit <= 0x80u; bit <<= 1) {
                if (!(changed_bits & bit))
                    continue;
                pass.bit = bit;
                set_stencil_write_mask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, bit);
                push_constants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pass), &pass);
                draw(cmd, 3, constants.layers, 0, 0);
            }
        } else {
            push_constants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(constants),
                           &constants);
            draw(cmd, 3, constants.layers, 0, 0);
        }
        end_rendering(cmd);
        return true;
    }

private:
    struct PushConstants {
        std::uint32_t width, samples, bit, origin_x, origin_y, height, layers;
    };
    PushConstants constants{};
    VkRect2D region{};
    VkDeviceSize bytes{}, buffer_alignment{};
    VkDevice device{};
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    bool bound{}, write_stencil{};

    PFN_vkDestroyDescriptorSetLayout destroy_set_layout{};
    PFN_vkDestroyPipelineLayout destroy_layout{};
    PFN_vkDestroyPipeline destroy_pipeline{};
    PFN_vkDestroyDescriptorPool destroy_pool{};
    PFN_vkUpdateDescriptorSets update_sets{};
    PFN_vkCmdBeginRendering begin_rendering{};
    PFN_vkCmdEndRendering end_rendering{};
    PFN_vkCmdBindPipeline bind_pipeline{};
    PFN_vkCmdBindDescriptorSets bind_sets{};
    PFN_vkCmdPushConstants push_constants{};
    PFN_vkCmdSetStencilWriteMask set_stencil_write_mask{};
    PFN_vkCmdDraw draw{};
};

} // namespace Vulkan
