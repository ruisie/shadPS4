// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <type_traits>
#include <vulkan/vulkan.h>
#include "shader_recompiler/virtual_wave_gpu_abi.h"

namespace Vulkan {

// Core Vulkan compute dispatch for the reference VM. The caller owns the
// device, command buffer, queue synchronization and backing buffers. All
// submitted commands must finish before destroying or reusing this object.
// No optional subgroup, shaderInt64 or push-descriptor features are needed.
class VirtualWaveReference {
public:
    using Dispatch = Shader::Virtual::Gpu::Dispatch;

    VirtualWaveReference() = default;
    VirtualWaveReference(const VirtualWaveReference&) = delete;
    VirtualWaveReference& operator=(const VirtualWaveReference&) = delete;

    ~VirtualWaveReference() {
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
                        std::span<const std::uint32_t> spirv) {
        if (device || !dev || !get || spirv.empty()) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        device = dev;
        limits = caps;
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
        if (limits.maxPushConstantsSize < sizeof(Dispatch) ||
            limits.maxPerStageDescriptorStorageBuffers < 2 ||
            limits.maxDescriptorSetStorageBuffers < 2) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        const VkDescriptorSetLayoutCreateInfo set_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
        auto result = create_set_layout(device, &set_ci, nullptr, &set_layout);
        if (result != VK_SUCCESS) {
            return result;
        }
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Dispatch)};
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
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        const VkDescriptorPoolCreateInfo pool_ci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &size};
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
        if (!set || !program.buffer || !state.buffer || program.buffer == state.buffer ||
            !ValidRange(program) || !ValidRange(state)) {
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

    // Caller records memory dependencies between writes, dispatches and reads.
    bool Record(VkCommandBuffer cmd, const Dispatch& params) const {
        using namespace Shader::Virtual::Gpu;
        const auto group_words = GroupWords(params.invocations, params.lds_words);
        if (!cmd || !set || params.version != AbiVersion || !group_words || !params.groups ||
            params.groups > limits.maxComputeWorkGroupCount[0] || !params.instructions ||
            !params.budget ||
            params.instructions >
                program_bytes / (InstructionWords * sizeof(Shader::Virtual::Word)) ||
            params.groups >
                state_bytes / (VkDeviceSize{group_words} * sizeof(Shader::Virtual::Word))) {
            return false;
        }
        bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        bind_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        push_constants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
        dispatch(cmd, params.groups, 1, 1);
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
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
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
