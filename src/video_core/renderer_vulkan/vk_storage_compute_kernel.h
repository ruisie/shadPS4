// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vulkan/vulkan.h>

namespace Vulkan {

// Core Vulkan compute dispatch for a storage buffer paired with a buffer or image. The caller owns
// the device, command buffer, queue synchronization and backing buffers. All submitted commands
// must finish before destroying or reusing this object. No optional subgroup, shaderInt64 or
// push-descriptor features are needed.
class StorageComputeKernel {
public:
    StorageComputeKernel() = default;
    StorageComputeKernel(const StorageComputeKernel&) = delete;
    StorageComputeKernel& operator=(const StorageComputeKernel&) = delete;

    ~StorageComputeKernel() {
        if (pool) {
            destroy_pool(device, pool, nullptr);
        }
        if (pipeline) {
            destroy_pipeline(device, pipeline, nullptr);
        }
        if (layout) {
            destroy_layout(device, layout, nullptr);
        }
        if (set_layout) {
            destroy_set_layout(device, set_layout, nullptr);
        }
    }

    VkResult Initialize(VkDevice dev, PFN_vkGetDeviceProcAddr get, VkPhysicalDeviceLimits caps,
                        std::span<const std::uint32_t> spirv, std::uint32_t push_size,
                        VkDescriptorType source_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
        const bool storage_image = source_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        const bool sampled_image = source_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        const bool image_input = storage_image || sampled_image;
        if (device || !dev || !get || spirv.empty() || !push_size || push_size % 4 ||
            (!image_input && source_type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        device = dev;
        limits = caps;
        push_bytes = push_size;
        input_type = source_type;
        const auto load = [dev, get](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(get(dev, name));
            return fn != nullptr;
        };
        PFN_vkCreateDescriptorSetLayout create_set_layout{};
        PFN_vkCreatePipelineLayout create_layout{};
        PFN_vkCreateShaderModule create_module{};
        PFN_vkDestroyShaderModule destroy_module{};
        PFN_vkCreateComputePipelines create_pipeline{};
        PFN_vkCreateDescriptorPool create_pool{};
        PFN_vkAllocateDescriptorSets allocate_sets{};
        if (!load(create_set_layout, "vkCreateDescriptorSetLayout") ||
            !load(destroy_set_layout, "vkDestroyDescriptorSetLayout") ||
            !load(create_layout, "vkCreatePipelineLayout") ||
            !load(destroy_layout, "vkDestroyPipelineLayout") ||
            !load(create_module, "vkCreateShaderModule") ||
            !load(destroy_module, "vkDestroyShaderModule") ||
            !load(create_pipeline, "vkCreateComputePipelines") ||
            !load(destroy_pipeline, "vkDestroyPipeline") ||
            !load(create_pool, "vkCreateDescriptorPool") ||
            !load(destroy_pool, "vkDestroyDescriptorPool") ||
            !load(allocate_sets, "vkAllocateDescriptorSets") ||
            !load(update_sets, "vkUpdateDescriptorSets") ||
            !load(bind_pipeline, "vkCmdBindPipeline") ||
            !load(bind_sets, "vkCmdBindDescriptorSets") ||
            !load(push_constants, "vkCmdPushConstants") || !load(dispatch, "vkCmdDispatch")) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const std::uint32_t storage_buffers = image_input ? 1 : 2;
        if (limits.maxPushConstantsSize < push_bytes ||
            limits.maxPerStageDescriptorStorageBuffers < storage_buffers ||
            limits.maxDescriptorSetStorageBuffers < storage_buffers ||
            (storage_image && (!limits.maxPerStageDescriptorStorageImages ||
                               !limits.maxDescriptorSetStorageImages)) ||
            (sampled_image && (!limits.maxPerStageDescriptorSampledImages ||
                               !limits.maxDescriptorSetSampledImages))) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, input_type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        const VkDescriptorSetLayoutCreateInfo set_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
        auto result = create_set_layout(device, &set_ci, nullptr, &set_layout);
        if (result != VK_SUCCESS) {
            return result;
        }
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        const VkPipelineLayoutCreateInfo layout_ci{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout, 1, &range};
        result = create_layout(device, &layout_ci, nullptr, &layout);
        if (result != VK_SUCCESS) {
            return result;
        }
        const VkShaderModuleCreateInfo module_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                                 nullptr, 0, spirv.size_bytes(), spirv.data()};
        VkShaderModule module{};
        result = create_module(device, &module_ci, nullptr, &module);
        if (result != VK_SUCCESS) {
            return result;
        }
        const VkPipelineShaderStageCreateInfo stage{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            nullptr,
            0,
            VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            "main",
            nullptr};
        const VkComputePipelineCreateInfo pipeline_ci{
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, stage, layout, {}, -1};
        result = create_pipeline(device, {}, 1, &pipeline_ci, nullptr, &pipeline);
        destroy_module(device, module, nullptr);
        if (result != VK_SUCCESS) {
            return result;
        }
        const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storage_buffers},
            {input_type, 1},
        };
        const VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                                 nullptr,
                                                 0,
                                                 1,
                                                 image_input ? 2u : 1u,
                                                 sizes};
        result = create_pool(device, &pool_ci, nullptr, &pool);
        if (result != VK_SUCCESS) {
            return result;
        }
        const VkDescriptorSetAllocateInfo alloc_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                   nullptr, pool, 1, &set_layout};
        return allocate_sets(device, &alloc_ci, &set);
    }

    // Descriptors are reused; do not call BindBuffers while previous work is
    // pending. Different program/state buffers are required to prevent aliasing.
    bool BindBuffers(VkDescriptorBufferInfo program, VkDescriptorBufferInfo state) {
        if (!set || input_type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || !program.buffer ||
            !state.buffer || program.buffer == state.buffer || !ValidRange(program) ||
            !ValidRange(state)) {
            return false;
        }
        const VkWriteDescriptorSet writes[] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &program, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &state, nullptr},
        };
        update_sets(device, 2, writes, 0, nullptr);
        program_bytes = program.range;
        state_bytes = state.range;
        return true;
    }

    bool BindImage(VkDescriptorImageInfo image, VkDescriptorBufferInfo state) {
        if (!set || input_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || !image.imageView ||
            image.imageLayout != VK_IMAGE_LAYOUT_GENERAL || !state.buffer || !ValidRange(state)) {
            return false;
        }
        const VkWriteDescriptorSet writes[] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, input_type, &image,
             nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &state, nullptr},
        };
        update_sets(device, 2, writes, 0, nullptr);
        state_bytes = state.range;
        return true;
    }

    VkDeviceSize InputBytes() const {
        return program_bytes;
    }

    VkDeviceSize OutputBytes() const {
        return state_bytes;
    }

    // The typed caller validates the kernel-specific ABI and bounds before
    // recording. This layer owns only Vulkan resources and common limits.
    bool Record(VkCommandBuffer cmd, std::span<const std::byte> params,
                std::uint32_t groups) const {
        if (!cmd || !set || !state_bytes || params.size() != push_bytes || !groups ||
            groups > limits.maxComputeWorkGroupCount[0]) {
            return false;
        }
        bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        bind_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        push_constants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, params.data());
        dispatch(cmd, groups, 1, 1);
        return true;
    }

private:
    bool ValidRange(const VkDescriptorBufferInfo& info) const {
        return info.range >= sizeof(std::uint32_t) && info.range % sizeof(std::uint32_t) == 0 &&
               info.range <= limits.maxStorageBufferRange &&
               info.offset % limits.minStorageBufferOffsetAlignment == 0;
    }

    VkDevice device{};
    VkPhysicalDeviceLimits limits{};
    VkDescriptorType input_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    std::uint32_t push_bytes{};
    VkDeviceSize program_bytes{};
    VkDeviceSize state_bytes{};
    PFN_vkDestroyDescriptorSetLayout destroy_set_layout{};
    PFN_vkDestroyPipelineLayout destroy_layout{};
    PFN_vkDestroyPipeline destroy_pipeline{};
    PFN_vkDestroyDescriptorPool destroy_pool{};
    PFN_vkUpdateDescriptorSets update_sets{};
    PFN_vkCmdBindPipeline bind_pipeline{};
    PFN_vkCmdBindDescriptorSets bind_sets{};
    PFN_vkCmdPushConstants push_constants{};
    PFN_vkCmdDispatch dispatch{};
};

} // namespace Vulkan
