// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cassert>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#include "video_core/renderer_vulkan/vk_virtual_wave_reference.h"

using namespace Shader::Virtual;
namespace Gpu = Shader::Virtual::Gpu;

static void Check(VkResult result) {
    if (result != VK_SUCCESS) {
        std::cerr << "Vulkan error: " << result << '\n';
        std::abort();
    }
}

struct Device {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};

    Device() {
        const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "virtual-wave-test",
                                    1, nullptr, 0, VK_API_VERSION_1_1};
        const VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app,
                                      0, nullptr, 0, nullptr};
        Check(vkCreateInstance(&ci, nullptr, &instance));
        uint32_t count{};
        Check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        assert(count);
        std::vector<VkPhysicalDevice> devices(count);
        Check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
        uint32_t family = 0;
        for (auto candidate : devices) {
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.apiVersion < VK_API_VERSION_1_1) continue;
            uint32_t n{};
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
            std::vector<VkQueueFamilyProperties> queues(n);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, queues.data());
            for (uint32_t f = 0; f < n; ++f) {
                if (queues[f].queueCount && (queues[f].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                    physical = candidate;
                    family = f;
                    break;
                }
            }
            if (physical) break;
        }
        assert(physical);
        std::cout << "Vulkan device: " << props.deviceName << '\n';
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        const float priority = 1.0f;
        const VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0,
                                         family, 1, &priority};
        const VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci,
                                     0, nullptr, 0, nullptr, nullptr};
        Check(vkCreateDevice(physical, &dci, nullptr, &device));
        vkGetDeviceQueue(device, family, 0, &queue);
        const VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                          VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family};
        Check(vkCreateCommandPool(device, &pci, nullptr, &pool));
        const VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                              nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        Check(vkAllocateCommandBuffers(device, &cai, &cmd));
        const VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        Check(vkCreateFence(device, &fci, nullptr, &fence));
    }

    ~Device() {
        Check(vkDeviceWaitIdle(device));
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
    }

    void Execute(Vulkan::VirtualWaveReference& vm, const Gpu::Dispatch& dispatch) {
        Check(vkResetFences(device, 1, &fence));
        Check(vkResetCommandBuffer(cmd, 0));
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                              VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        Check(vkBeginCommandBuffer(cmd, &begin));
        const VkMemoryBarrier input{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &input, 0, nullptr, 0,
                             nullptr);
        assert(vm.Record(cmd, dispatch));
        const VkMemoryBarrier output{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &output, 0, nullptr, 0, nullptr);
        Check(vkEndCommandBuffer(cmd));
        const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr,
                                  1, &cmd, 0, nullptr};
        Check(vkQueueSubmit(queue, 1, &submit, fence));
        Check(vkWaitForFences(device, 1, &fence, VK_TRUE, 30000000000ull));
    }
};

struct Buffer {
    VkDevice device{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    Word* mapped{};
    VkDeviceSize bytes{};

    Buffer(Device& d, std::span<const Word> data) : device(d.device), bytes(data.size_bytes()) {
        const VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE,
                                     0, nullptr};
        Check(vkCreateBuffer(device, &bci, nullptr, &buffer));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer, &req);
        uint32_t type = d.memory.memoryTypeCount;
        constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < d.memory.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (d.memory.memoryTypes[i].propertyFlags & flags) == flags) {
                type = i;
                break;
            }
        }
        assert(type < d.memory.memoryTypeCount);
        const VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size,
                                        type};
        Check(vkAllocateMemory(device, &mai, nullptr, &memory));
        Check(vkBindBufferMemory(device, buffer, memory, 0));
        void* ptr{};
        Check(vkMapMemory(device, memory, 0, bytes, 0, &ptr));
        mapped = static_cast<Word*>(ptr);
        std::memcpy(mapped, data.data(), bytes);
    }

    ~Buffer() {
        vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    }

    VkDescriptorBufferInfo Descriptor() const {
        return {buffer, 0, bytes};
    }
};

static unsigned Compare(Device& device, Vulkan::VirtualWaveReference& vm, Word invocations,
                        std::span<const Instruction> code, WorkgroupState& group,
                        std::span<const Word> budgets, Status expected_final) {
    const auto packed = Gpu::PackProgram(code);
    const auto initial = Gpu::PackWorkgroup(invocations, group, Status::Advanced);
    assert(!initial.empty() && !packed.empty());
    Buffer program(device, packed);
    Buffer state(device, initial);
    assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
    Status status = Status::Advanced;
    unsigned checks = 0;
    for (const Word budget : budgets) {
        status = group.Run(code, budget);
        device.Execute(vm, {Gpu::AbiVersion, 1, invocations, static_cast<Word>(group.LdsWords()),
                            static_cast<Word>(code.size()), budget});
        const auto expected = Gpu::PackWorkgroup(invocations, group, status);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] != state.mapped[i]) {
                std::cerr << "Mismatch at word " << i << " expected " << expected[i] << " actual "
                          << state.mapped[i] << " invocations " << invocations << '\n';
                std::abort();
            }
        }
        ++checks;
        if (status != Status::BudgetExhausted) break;
    }
    assert(status == expected_final);
    return checks;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    assert(file);
    const auto bytes = static_cast<std::streamoff>(file.tellg());
    assert(bytes > 0 && bytes % 4 == 0);
    std::vector<Word> spirv(static_cast<std::size_t>(bytes) / 4);
    file.seekg(0);
    assert(file.read(reinterpret_cast<char*>(spirv.data()), bytes));

    Device device;
    Vulkan::VirtualWaveReference vm;
    Check(vm.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits, spirv));
    unsigned checks = 0;
    const Instruction code[] = {
        {Op::LaneId, 0}, {Op::VImm, 1, 0, 0, 0}, {Op::VImm, 2, 0, 0, 1},
        {Op::LdsAtomicAdd32, 3, 1, 2}, {Op::Barrier}, {Op::LdsRead32, 4, 1},
        {Op::SaveExec, 0}, {Op::SetExec, 0, 0, 0, 1ull << 63},
        {Op::ReadFirstLane, 2, 0}, {Op::RestoreExec, 0, 0},
        {Op::SImm, 3, 0, 0, 7}, {Op::SImm, 4, 0, 0, 0},
        {Op::SetExec, 0, 0, 0, 0}, {Op::WriteLane, 0, 3, 4},
        {Op::ReadLane, 5, 0, 4}, {Op::RestoreExec, 0, 0}, {Op::Barrier}, {Op::Halt},
    };
    const Word budgets[] = {1, 2, 3, 7, 9, 37, 512};
    for (Word n : {1u, 31u, 32u, 33u, 63u, 64u, 65u, 128u, 1024u}) {
        WorkgroupState group(n, 4);
        assert(group.InitializeLds(0, 0));
        checks += Compare(device, vm, n, code, group, budgets, Status::Halted);
        assert(group.LdsValue(0) == n);
    }
    const Word short_budget[] = {1, 1, 4};
    const Instruction bad[] = {{Op::VImm, 0, 0, 0, 4}, {Op::LdsRead32, 1, 0}};
    WorkgroupState fault(65, 4);
    checks += Compare(device, vm, 65, bad, fault, short_budget, Status::MemoryFault);
    const Instruction mismatch[] = {{Op::Barrier}, {Op::Barrier}, {Op::Halt}};
    WorkgroupState diverged(65, 0);
    diverged.Waves()[1].pc = 1;
    checks += Compare(device, vm, 65, mismatch, diverged, short_budget, Status::BarrierMismatch);
    const Instruction early_end[] = {{Op::Barrier}, {Op::Halt}};
    WorkgroupState early(65, 0);
    early.Waves()[1].pc = 1;
    checks += Compare(device, vm, 65, early_end, early, short_budget, Status::Halted);
    // Raw vertex/fragment output storage preserves inactive lanes and missing
    // components over multiple execution slices, including partial waves.
    const Instruction exports[] = {
        {Op::LaneId, 0}, {Op::VImm, 1, 0, 0, 0x3f800000u},
        {Op::SaveExec, 0}, {Op::SetExec, 0, 0, 0, 0x8000000080000001ull},
        {Op::Export, 12, 3, 0, 0x00000100u}, {Op::RestoreExec, 0, 0},
        {Op::Export, 32, 1, 1, 0}, {Op::Halt},
    };
    for (Word n : {1u, 32u, 64u, 65u, 128u}) {
        WorkgroupState stage(n, 0);
        checks += Compare(device, vm, n, exports, stage, budgets, Status::Halted);
        const auto packed = Gpu::PackWorkgroup(n, stage, Status::Halted);
        for (Word invocation = 0; invocation < n; ++invocation) {
            assert(Gpu::ReadExport(packed, n, 0, invocation, 32, 0) == invocation % 64);
            assert(!Gpu::ReadExport(packed, n, 0, invocation, 32, 1));
            const Word lane = invocation % 64;
            const auto value = Gpu::ReadExport(packed, n, 0, invocation, 12, 1);
            assert(value.has_value() == (lane == 0 || lane == 31 || lane == 63));
            if (value) assert(*value == 0x3f800000u);
        }
    }
    const Instruction undefined_export[] = {{Op::Export, 0, 1, 1, 0}, {Op::Halt}};
    WorkgroupState undefined(64, 0);
    checks += Compare(device, vm, 64, undefined_export, undefined, short_budget,
                      Status::UndefinedInput);
    const Instruction loop[] = {{Op::Branch, 0, 0, 0, 0}};
    WorkgroupState bounded(64, 0);
    checks += Compare(device, vm, 64, loop, bounded, short_budget, Status::BudgetExhausted);
    std::cout << "CPU/GPU full-state comparisons: " << checks << '\n';
}
