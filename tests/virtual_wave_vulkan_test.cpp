// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cassert>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#include "shader_recompiler/virtual_graphics_draw.h"
#include "shader_recompiler/tessellation_geometry.h"
#include "shader_recompiler/virtual_compute_inputs.h"
#include "shader_recompiler/virtual_stage_replay.h"
#include "video_core/renderer_vulkan/vk_virtual_attachment_samples.h"
#include "video_core/renderer_vulkan/vk_virtual_depth_writeback.h"
#include "video_core/renderer_vulkan/vk_virtual_wave_reference.h"
#include "video_core/renderer_vulkan/vk_virtual_fragment_raster.h"
#include "video_core/renderer_vulkan/vk_virtual_fragment_merger.h"
#include "shader_recompiler/fragment_eqaa.h"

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
    VkBool32 storage_msaa{};
    bool depth_upload{};

    Device() {
        std::uint32_t loader_version{};
        Check(vkEnumerateInstanceVersion(&loader_version));
        const auto api_version = std::min(loader_version, VK_API_VERSION_1_3);
        const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "virtual-wave-test",
                                    1, nullptr, 0, api_version};
        const VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app,
                                      0, nullptr, 0, nullptr};
        Check(vkCreateInstance(&ci, nullptr, &instance));
        uint32_t count{};
        Check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        assert(count);
        std::vector<VkPhysicalDevice> devices(count);
        Check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
        uint32_t family = 0;
        bool graphics_queue = false;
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
                    graphics_queue = (queues[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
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
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(physical, &supported);
        storage_msaa = supported.shaderStorageImageMultisample;
        VkPhysicalDeviceFeatures enabled{};
        enabled.shaderStorageImageMultisample = storage_msaa;
        VkPhysicalDeviceDynamicRenderingFeatures dynamic{};
        dynamic.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
        if (graphics_queue && api_version >= VK_API_VERSION_1_3 &&
            props.apiVersion >= VK_API_VERSION_1_3 && supported.sampleRateShading) {
            VkPhysicalDeviceFeatures2 extension_features{};
            extension_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            extension_features.pNext = &dynamic;
            vkGetPhysicalDeviceFeatures2(physical, &extension_features);
            depth_upload = dynamic.dynamicRendering != 0;
        }
        enabled.sampleRateShading = depth_upload;
        const VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                     depth_upload ? &dynamic : nullptr, 0, 1, &qci,
                                     0, nullptr, 0, nullptr, &enabled};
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

    template <typename Record>
    void ExecuteKernel(Record record) {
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
        assert(record(cmd));
        const VkMemoryBarrier output{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &output, 0, nullptr, 0, nullptr);
        Check(vkEndCommandBuffer(cmd));
        const VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr,
                                  1, &cmd, 0, nullptr};
        Check(vkQueueSubmit(queue, 1, &submit, fence));
        // Software drivers may compile the reference interpreter on first dispatch.
        const uint64_t timeout_ns = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU
                                        ? 180'000'000'000ull
                                        : 30'000'000'000ull;
        Check(vkWaitForFences(device, 1, &fence, VK_TRUE, timeout_ns));
    }

    void Execute(Vulkan::VirtualWaveReference& vm, const Gpu::Dispatch& dispatch) {
        ExecuteKernel([&](VkCommandBuffer cmd) { return vm.Record(cmd, dispatch); });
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
                        std::span<const Word> budgets, Status expected_final,
                        std::vector<Word>* final_gpu_state = nullptr) {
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
                          << state.mapped[i] << " invocations " << invocations << " first opcode "
                          << static_cast<Word>(code.front().op) << " control " << code.front().imm
                          << '\n';
                std::abort();
            }
        }
        ++checks;
        if (status != Status::BudgetExhausted) break;
    }
    assert(status == expected_final);
    if (final_gpu_state) {
        final_gpu_state->assign(state.mapped, state.mapped + initial.size());
    }
    return checks;
}

static std::vector<Shader::Fragment::QuadRecord>
Raster(Device& device, Vulkan::VirtualFragmentRaster& raster,
       const Shader::Fragment::Triangle& triangle, Shader::Fragment::QuadContext context,
       Shader::Fragment::Scissor clip, std::span<const Shader::Fragment::Point> samples,
       Word sample_mask, std::span<const Shader::Fragment::Gpu::QuadOrigin> origins,
       std::uint64_t& checks) {
    namespace F = Shader::Fragment;
    namespace G = Shader::Fragment::Gpu;
    const auto input = G::PackInput(triangle, clip, samples, origins);
    assert(!input.empty());
    std::vector<Word> output(origins.size() * G::QuadWords, ~Word{0});
    Buffer in(device, input);
    Buffer out(device, output);
    assert(raster.BindBuffers(in.Descriptor(), out.Descriptor()));
    const G::Dispatch dispatch{G::AbiVersion, static_cast<Word>(origins.size()),
                               static_cast<Word>(samples.size()), sample_mask};
    device.ExecuteKernel([&](VkCommandBuffer cmd) { return raster.Record(cmd, dispatch); });
    const auto words = std::span<const Word>{out.mapped, output.size()};
    std::vector<F::QuadRecord> quads;
    for (Word q = 0; q < origins.size(); ++q) {
        const auto ref = F::RasterizeQuad(triangle, context, origins[q].x, origins[q].y, clip,
                                          samples, sample_mask);
        const auto got = G::ReadQuad(words, q, dispatch, triangle, context, origins[q]);
        assert(ref.status == got.status && got.status != F::RasterStatus::InvalidInput);
        assert(ref.quad.covered == got.quad.covered && ref.quad.helpers == got.quad.helpers);
        for (Word lane = 0; lane < 4; ++lane) {
            assert(ref.quad.lanes[lane].coverage == got.quad.lanes[lane].coverage);
            assert(ref.quad.lanes[lane].center_weights == got.quad.lanes[lane].center_weights);
            checks += samples.size();
        }
        if (got.status == F::RasterStatus::Success) {
            quads.push_back(got.quad);
        }
    }
    return quads;
}

static void RasterLine(Device& device, Vulkan::VirtualFragmentRaster& raster,
                       const Shader::Fragment::Triangle& interpolation_triangle,
                       Shader::Fragment::QuadContext context,
                       const Shader::Fragment::SampleLine& line,
                       Shader::Fragment::Scissor clip,
                       std::span<const Shader::Fragment::Point> samples, Word sample_mask,
                       std::span<const Shader::Fragment::Gpu::QuadOrigin> origins,
                       std::uint64_t& checks) {
    namespace F = Shader::Fragment;
    namespace G = Shader::Fragment::Gpu;
    const auto input = G::PackLineInput(line, clip, samples, origins);
    assert(!input.empty());
    std::vector<Word> output(origins.size() * G::QuadWords, ~Word{0});
    Buffer in(device, input);
    Buffer out(device, output);
    assert(raster.BindBuffers(in.Descriptor(), out.Descriptor()));
    G::Dispatch dispatch{G::AbiVersion, static_cast<Word>(origins.size()),
                         static_cast<Word>(samples.size()), sample_mask};
    dispatch.coverage_mode = static_cast<Word>(G::CoverageMode::DiamondExitLine);
    device.ExecuteKernel([&](VkCommandBuffer cmd) { return raster.Record(cmd, dispatch); });
    const auto words = std::span<const Word>{out.mapped, output.size()};
    for (Word q = 0; q < origins.size(); ++q) {
        const auto ref = F::RasterizeQuad(interpolation_triangle, context, origins[q].x,
            origins[q].y, clip, samples, sample_mask, {}, F::AllQuadSamples, nullptr, false,
            nullptr, &line, &line);
        const auto got = G::ReadQuad(words, q, dispatch, interpolation_triangle, context,
                                     origins[q]);
        assert(ref.status == got.status && got.status != F::RasterStatus::InvalidInput);
        assert(ref.quad.covered == got.quad.covered && ref.quad.helpers == got.quad.helpers);
        for (Word lane = 0; lane < 4; ++lane) {
            assert(ref.quad.lanes[lane].coverage == got.quad.lanes[lane].coverage);
            checks += samples.size();
        }
    }
}

static void TestRaster(Device& device, Vulkan::VirtualFragmentRaster& raster) {
    namespace F = Shader::Fragment;
    namespace G = Shader::Fragment::Gpu;
    const F::Point samples[] = {{128, 128}, {0, 0}, {64, 192}, {255, 255}, {192, 64}};
    std::uint64_t checks = 0;
    const auto v = [](std::int64_t x, std::int64_t y) {
        return F::Vertex{{x, y}, 1.0, 0.5};
    };
    for (int offset : {-8, 0, 8}) {
        const auto a = F::SetupTriangle({v(offset * 256, offset * 256),
            v((offset + 16) * 256, offset * 256),
            v((offset + 16) * 256, (offset + 16) * 256)}, 0);
        const auto b = F::SetupTriangle({v(offset * 256, offset * 256),
            v((offset + 16) * 256, (offset + 16) * 256),
            v(offset * 256, (offset + 16) * 256)}, 0);
        assert(a && b);
        std::vector<G::QuadOrigin> origins;
        for (int y = offset - 2; y < offset + 18; y += 2) {
            for (int x = offset - 2; x < offset + 18; x += 2) origins.push_back({x, y});
        }
        const F::Scissor clip{offset, offset, offset + 16, offset + 16};
        for (Word mask : {1u, 7u, 31u}) {
            Raster(device, raster, *a, {}, clip, samples, mask, origins, checks);
            Raster(device, raster, *b, {}, clip, samples, mask, origins, checks);
        }
    }
    // Edge products exceed 32 bits by many orders of magnitude, and both
    // signs are exercised; no shaderInt64 feature is enabled in this test.
    const auto huge = F::SetupTriangle({v(-F::CoordLimit, -F::CoordLimit),
        v(F::CoordLimit, -F::CoordLimit), v(0, F::CoordLimit)}, 0);
    assert(huge);
    const G::QuadOrigin extreme[] = {{-524288, -524288}, {524286, -524288}, {0, 0},
                                     {-2, 524286}, {0, 524286}, {524286, 524286}};
    Raster(device, raster, *huge, {}, {-524288, -524288, 524288, 524288},
           samples, 31, extreme, checks);

    const auto interpolation_triangle = F::SetupTriangle({
        v(-4096, -4096), v(4096, -4096), v(0, 4096)}, 0);
    assert(interpolation_triangle);
    const F::Point line_samples[] = {{128, 128}, {0, 0}, {255, 255}, {64, 192}};
    const G::QuadOrigin line_origins[] = {{-2, -2}, {0, -2}, {2, -2}, {4, -2},
                                          {-2, 0}, {0, 0}, {2, 0}, {4, 0},
                                          {-2, 2}, {0, 2}, {2, 2}, {4, 2}};
    const F::SampleLine endpoint_lines[] = {
        {{128, 128}, {4 * F::Subpixel + 128, 128}, false},
        {{128, 128}, {4 * F::Subpixel + 128, 128}, true},
        {{0, F::Subpixel}, {6 * F::Subpixel, F::Subpixel}, true},
        {{0, F::Subpixel / 2}, {F::Subpixel, F::Subpixel / 2}, true},
        {{-F::CoordLimit, 128}, {F::CoordLimit, 128}, false},
    };
    for (const auto& line : endpoint_lines) {
        RasterLine(device, raster, *interpolation_triangle, {}, line, {0, 0, 6, 4},
                   line_samples, 15, line_origins, checks);
    }
    const F::SampleLine wide_line{{-F::Subpixel, 128}, {5 * F::Subpixel, 128},
                                  true, 3 * F::Subpixel / 2};
    RasterLine(device, raster, *interpolation_triangle, {}, wide_line, {0, 0, 6, 4},
               line_samples, 15, line_origins, checks);
    for (const F::LineStipple stipple : {
             F::LineStipple{true, 0xaaaau, 1, false},
             F::LineStipple{true, 0x0001u, 2, false},
             F::LineStipple{true, 0x8001u, 1, true},
             F::LineStipple{true, 0x0000u, 3, false},
             F::LineStipple{true, 0xffffu, 0xffu, true},
         }) {
        F::SampleLine stippled_line = endpoint_lines[0];
        stippled_line.stipple = stipple;
        assert(!G::PackLineInput(stippled_line, {0, 0, 6, 4}, line_samples, line_origins).empty());
        RasterLine(device, raster, *interpolation_triangle, {}, stippled_line, {0, 0, 6, 4},
                   line_samples, 15, line_origins, checks);
        std::swap(stippled_line.first, stippled_line.last);
        RasterLine(device, raster, *interpolation_triangle, {}, stippled_line, {0, 0, 6, 4},
                   line_samples, 15, line_origins, checks);
    }
    F::SampleLine invalid_stipple_line = endpoint_lines[0];
    invalid_stipple_line.stipple = {true, 0xaaaa, 0, false};
    assert(G::PackLineInput(invalid_stipple_line, {0, 0, 6, 4}, line_samples, line_origins).empty());
    invalid_stipple_line.stipple.repeat_count = 0x100;
    assert(G::PackLineInput(invalid_stipple_line, {0, 0, 6, 4}, line_samples, line_origins).empty());
    std::cout << "Vulkan raster sample comparisons: " << checks << '\n';
}

static Shader::Fragment::BatchResult
MergeGpu(Device& device, Vulkan::VirtualFragmentMerger& gpu,
         const Shader::Fragment::MergerState& state,
         std::span<Shader::Fragment::SampleState> samples,
         std::span<const Shader::Fragment::OrderedSampleEvent> events) {
    namespace G = Shader::Fragment::GpuMerge;
    namespace F = Shader::Fragment;
    const auto input = G::Pack(state, samples, events, device.props.limits.maxStorageBufferRange / 4);
    if (input.status != F::MergeStatus::Success) return {input.status};
    std::vector<Word> output(samples.size() * G::OutputWords, ~Word{0});
    Buffer in(device, input.words);
    Buffer out(device, output);
    assert(gpu.BindBuffers(in.Descriptor(), out.Descriptor()));
    device.ExecuteKernel([&](VkCommandBuffer cmd) { return gpu.Record(cmd, input.dispatch); });
    return G::Commit(state, input.dispatch, std::span<const Word>{out.mapped, output.size()},
                     samples);
}

static void TestEqaaMerger(Device& device,Vulkan::VirtualFragmentMerger& gpu) {
    namespace F=Shader::Fragment;
    const auto map=[](Word coverage,Word slots) {
        F::EqaaMap result;
        result.fill(F::UndefinedEqaaSlot);
        for(Word c=0;c<coverage;++c)result[c]=c%slots;
        return result;
    };
    for(Word coverage:{2u,4u,8u,16u}) {
        for(Word fragments=1;fragments<=coverage;fragments*=2) {
            for(Word anchors=1;anchors<=coverage;anchors*=2) {
                F::MergerState state;
                state.targets[0].format=F::ColorFormat::Unorm8;
                state.targets[1].format=F::ColorFormat::Uint32;
                state.depth_format=F::DepthFormat::Unorm16;
                state.depth_test=state.depth_write=true;
                state.depth_compare=F::Compare::Less;
                state.stencil_test=true;
                state.front.pass=F::StencilOp::ReplaceOp;
                state.front.op_ref=23;
                F::EqaaFrame frame;
                frame.width=3;frame.height=2;frame.coverage=coverage;
                constexpr Word pixels=6;
                frame.colors[0]={fragments,std::vector<F::EqaaMap>(pixels,map(coverage,fragments)),
                                 std::vector<F::RawColor>(pixels*fragments)};
                frame.colors[1]={1,std::vector<F::EqaaMap>(pixels,map(coverage,1)),
                                 std::vector<F::RawColor>(pixels)};
                frame.depth={anchors,std::vector<F::EqaaMap>(pixels,map(coverage,anchors)),
                             std::vector<F::EqaaAnchor>(pixels*anchors,{65535,0})};
                std::vector<F::OrderedSampleEvent> events;
                std::vector<F::EqaaEpoch> epochs;
                for(Word epoch=0;epoch<2;++epoch) {
                    const auto first=events.size();
                    for(Word p=0;p<pixels;++p)for(Word c=0;c<coverage;++c) {
                        F::ShaderResult shader;
                        shader.colors[0]={float(p)/5.f,epoch?0.25f:0.75f,0.5f,1.f};
                        shader.integer_targets=2;
                        shader.integer_colors[1]={p+epoch*100u,123u,456u,0xffffffffu};
                        shader.written[0]=shader.written[1]=15;
                        events.push_back({events.size(),p*coverage+c,
                            {epoch?0.25f:0.5f,true,true},shader});
                    }
                    epochs.push_back({first,events.size()-first,{}});
                }
                auto cpu=frame,actual=frame;
                const auto expected=F::ReplayEqaaCpu(state,cpu,events,epochs);
                const auto result=F::ReplayEqaa(state,actual,events,epochs,
                    [&](const auto& st,auto samples,auto batch){
                        return MergeGpu(device,gpu,st,samples,batch);
                    });
                assert(expected.status==F::EqaaReplayStatus::Success);
                assert(result.status==expected.status&&result.passed==expected.passed);
                assert(actual==cpu);
                assert(result.events==events.size()&&result.epochs==epochs.size());
                auto invalid=events;
                // A partial update of a shared physical slot cannot be
                // silently averaged or assigned to another unobserved slot.
                invalid.back().shader.colors[0][0]=0.f;
                invalid.back().shader.integer_colors[1][0]=999u;
                auto failed=frame;
                auto rejected=F::ReplayEqaa(state,failed,invalid,epochs,
                    [&](const auto& st,auto samples,auto batch){
                        return MergeGpu(device,gpu,st,samples,batch);
                    });
                assert(rejected.status==F::EqaaReplayStatus::ConflictingSlots);
                assert(failed==frame);
            }
        }
    }
}

static void TestMerger(Device& device, Vulkan::VirtualFragmentMerger& gpu) {
    namespace F = Shader::Fragment;
    F::MergerState state;
    state.depth_format = F::DepthFormat::Unorm16;
    state.depth_test = state.depth_write = true;
    state.depth_compare = F::Compare::LessEqual;
    state.stencil_test = state.backface_stencil = true;
    state.front.pass = F::StencilOp::AddClamp;
    state.front.depth_fail = F::StencilOp::ReplaceOp;
    state.front.op_ref = 77;
    state.back.pass = F::StencilOp::Xor;
    state.back.op_ref = 0x55;
    state.targets[0].format = F::ColorFormat::Unorm8;
    state.targets[1].format = F::ColorFormat::Srgb8;
    state.targets[2].format = F::ColorFormat::Float32;
    state.targets[0].blend = true;
    state.targets[0].rgb = {F::BlendFactor::SrcAlpha, F::BlendFactor::OneMinusSrcAlpha,
                            F::BlendOp::Add};
    state.targets[0].separate_alpha = true;
    state.targets[2].blend = true;
    state.targets[2].rgb = {F::BlendFactor::Src1Alpha, F::BlendFactor::One,
                            F::BlendOp::Add};
    std::vector<F::SampleState> initial(130);
    for (Word i = 0; i < initial.size(); ++i) {
        initial[i].depth = 65535;
        initial[i].stencil = static_cast<std::uint8_t>(i);
    }
    std::vector<F::OrderedSampleEvent> events;
    for (Word layer = 0; layer < 3; ++layer) {
        for (Word i = 0; i < initial.size(); ++i) {
            F::ShaderResult shader;
            shader.colors[0] = {layer == 0 ? 1.f : 0.f, 0.25f, 0.5f, 0.5f};
            shader.colors[1] = {0.25f, 0.5f, 0.75f, 1.f};
            shader.colors[2] = {0.5f, 1.f, -0.5f, 1.f};
            shader.source1 = F::Color{0, 0, 0, 0.25f};
            shader.written[0] = 15;
            shader.written[1] = 13;
            shader.written[2] = 15;
            shader.killed = (i + layer) % 13 == 0;
            shader.sample_enabled = i % 11 != 0;
            events.push_back({events.size(), i,
                {layer == 1 ? 0.75f : 0.5f, i % 7 != 0, i % 2 != 0}, shader});
        }
    }
    auto expected = initial, actual = initial;
    const auto ref = F::MergeLateBatch(state, expected, events);
    const auto got = MergeGpu(device, gpu, state, actual, events);
    assert(ref.status == F::MergeStatus::Success && got.status == ref.status &&
           got.passed == ref.passed);
    for (Word i = 0; i < actual.size(); ++i) {
        assert(actual[i].depth == expected[i].depth && actual[i].stencil == expected[i].stencil);
        assert(actual[i].colors == expected[i].colors);
    }
    // Fail after some earlier events were processed: no sample is published.
    events.back().shader.source1.reset();
    events.back().shader.killed = false;
    events.back().shader.sample_enabled = true;
    events.back().input.covered = true;
    events.back().input.depth = 0.1f;
    actual = initial;
    const auto rejected = MergeGpu(device, gpu, state, actual, events);
    assert(rejected.status == F::MergeStatus::InvalidExport);
    for (Word i = 0; i < actual.size(); ++i) {
        assert(actual[i].depth == initial[i].depth && actual[i].stencil == initial[i].stencil);
        assert(actual[i].colors == initial[i].colors);
    }
    // Compare expanded color formats, partial component writes, and blend
    // operations using identical raw component storage on both backends.
    F::MergerState formats;
    const F::ColorFormat kinds[] = {F::ColorFormat::Unorm16,F::ColorFormat::Float16,
        F::ColorFormat::Unorm1010102,F::ColorFormat::Snorm8,F::ColorFormat::Snorm16};
    for (Word t=0;t<5;++t) {
        formats.targets[t].format = kinds[t];
        formats.targets[t].write_mask = 13;
        formats.targets[t].blend = true;
        formats.targets[t].rgb = {F::BlendFactor::SrcAlpha,F::BlendFactor::OneMinusSrcAlpha,
                                  F::BlendOp::Add};
    }
    std::vector<F::SampleState> format_initial(257);
    std::vector<F::OrderedSampleEvent> format_events;
    for (Word i=0;i<format_initial.size();++i) {
        F::ShaderResult output;
        for (Word t=0;t<5;++t) {
            for (Word c=0;c<4;++c)
                format_initial[i].colors[t][c] =
                    F::EncodeColor(kinds[t], float((i+c)%17)/16.f,c);
            output.written[t] = 15;
            output.colors[t] = {float(i%17)/16.f-0.5f,0.25f,0.75f,0.5f};
        }
        format_events.push_back({i,i,{0.f,true,true},output});
    }
    auto format_cpu = format_initial, format_gpu = format_initial;
    assert(F::MergeLateBatch(formats,format_cpu,format_events).status == F::MergeStatus::Success);
    assert(MergeGpu(device,gpu,formats,format_gpu,format_events).status == F::MergeStatus::Success);
    for (Word i=0;i<format_cpu.size();++i)
        assert(format_cpu[i].colors == format_gpu[i].colors);

    std::uint64_t comparisons = 0;
    F::MergerState logic;
    logic.targets[0].format = F::ColorFormat::Unorm8;
    logic.targets[0].logic = true;
    logic.targets[0].brush = {0x5au, 0xa5u, 0x0fu, 0xf0u};
    F::SampleState sample{};
    sample.colors[0] = {0x33u, 0x55u, 0xaau, 0xccu};
    F::ShaderResult shader;
    shader.written[0] = 15;
    shader.colors[0] = {0.25f, 0.5f, 0.75f, 1.f};
    const F::OrderedSampleEvent event{0, 0, {0.f, true, true}, shader};
    for (Word op = 0; op < 256; ++op) {
        logic.targets[0].rop3 = static_cast<std::uint8_t>(op);
        auto a = sample, b = sample;
        assert(F::MergeLateBatch(logic, std::span{&a, 1}, std::span{&event, 1}).status ==
               F::MergeStatus::Success);
        assert(MergeGpu(device, gpu, logic, std::span{&b, 1}, std::span{&event, 1}).status ==
               F::MergeStatus::Success);
        assert(a.colors == b.colors);
        comparisons += 4;
    }
    std::cout << "Vulkan merger ROP3 component comparisons: " << comparisons
              << ", ordered sample events: " << events.size() << '\n';
}

struct VulkanDrawBackend {
    Device& device;
    Vulkan::VirtualWaveReference& vm;
    Vulkan::VirtualFragmentMerger& merger;
    unsigned checks{};
    std::vector<Word>* record_invocations{};
    std::optional<std::vector<Word>> Execute(WorkgroupState& group,
                                             std::span<const Instruction> code, Word budget,
                                             Shader::Replay::ReadOnlyBufferSet resources = {},
                                             std::span<Word> factors = {}) {
        const Word n=group.InvocationCount();
        if (record_invocations)
            record_invocations->push_back(n);
        if (resources.bindings.empty()) {
            std::vector<Word> state;
            checks+=Compare(device,vm,n,code,group,std::span{&budget,1},Status::Halted,&state);
            return state;
        }
        auto initial = Gpu::PackWorkgroup(n, group, Status::Advanced);
        assert(Gpu::AppendRawBuffers(initial, resources.bindings, resources.storage));
        Buffer program(device, Gpu::PackProgram(code)), state(device, initial);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        const auto gds_group = resources.AllocateGdsGroup();
        if (!gds_group)
            return std::nullopt;
        std::vector<Word> storage(resources.storage.begin(), resources.storage.end());
        std::vector<RawBufferView> views;
        for (const auto& binding : resources.bindings)
            views.push_back({binding.descriptor,
                std::span{storage}.subspan(binding.first, resources.StorageWords(binding)),
                binding.sgpr, binding.kind, binding.scalar_readable, *gds_group,
                binding.read_only, binding.image_alias});
        const auto status=group.Run(code,budget,std::span{views});
        auto expected=Gpu::PackWorkgroup(n,group,status);
        device.Execute(vm, {Gpu::AbiVersion, 1, n, static_cast<Word>(group.LdsWords()),
                            static_cast<Word>(code.size()), budget,
                            static_cast<Word>(resources.storage.size()), 0,
                            static_cast<Word>(resources.bindings.size()), *gds_group});
        assert(std::equal(expected.begin(),expected.end(),state.mapped));
        const auto actual=std::span{state.mapped,initial.size()}.last(resources.storage.size());
        assert(std::equal(storage.begin(),storage.end(),actual.begin()));
        ++checks;
        if(status!=Status::Halted)
            return std::nullopt;
        std::vector<Word> expected_factors(factors.size());
        if(!resources.AcceptOutput(storage,expected_factors))
            return std::nullopt;
        assert(resources.AcceptOutput(actual,factors));
        assert(std::equal(factors.begin(),factors.end(),expected_factors.begin()));
        return expected;
    }
    std::optional<Shader::Replay::DrawSynchronizedBatch::Output> ExecuteSynchronizedBatch(
        std::span<const WorkgroupState> groups, std::span<const Instruction> code,
        Word budget, GwsPartition partition, std::span<const Word> gds,
        Shader::Replay::ReadOnlyBufferSet resources, Word quantum,
        std::span<const Shader::Replay::ReadOnlyBufferSet> scratch,
        Shader::Replay::DrawSynchronizedBatch::SharedMemoryOrder order,
        std::span<const Shader::Replay::DrawSynchronizedBatch::MemoryFence> fences) {
        using Batch = Shader::Replay::DrawSynchronizedBatch;
        auto cpu = Batch::Create(groups, partition, gds, Batch::MaxCheckpointBytes,
                                 resources, scratch, order);
        auto gpu = Batch::Create(groups, partition, gds, Batch::MaxCheckpointBytes,
                                 resources, scratch, order);
        assert(bool(cpu) == bool(gpu));
        if (!gpu)
            return std::nullopt;
        const auto expected = cpu->ExecuteReference(groups, code, budget, quantum, fences);
        auto actual = gpu->Execute(code, budget, quantum, [&](const auto& dispatch,
                                    auto program_words, auto packed) {
            Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
            Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            device.Execute(vm, dispatch);
            std::copy_n(state.mapped, packed.size(), packed.begin());
            ++checks;
            return true;
        }, fences);
        assert(bool(expected) == bool(actual));
        if (actual) {
            assert(expected->groups == actual->groups);
            assert(expected->gds == actual->gds);
            assert(expected->shared_resources == actual->shared_resources);
            assert(expected->stage_outputs == actual->stage_outputs);
        }
        return actual;
    }
    bool ExecutePrivateStageBatch(
        std::span<const Shader::Replay::DrawPrivateStageGroup> groups,
        std::span<const Instruction> code, Word budget) {
        namespace R = Shader::Replay;
        // Compare the very same packed execution helper used by the
        // real rasterizer against the independent CPU oracle.
        std::vector<std::vector<Word>> outputs(groups.size()), checkpoints(groups.size());
        std::vector<R::DrawPrivateStageGroup> oracle;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            outputs[i].resize(groups[i].output.size());
            oracle.push_back({groups[i].state, groups[i].resources, outputs[i],
                              groups[i].checkpoint ? &checkpoints[i] : nullptr});
        }
        R::CpuDrawBackend cpu;
        const bool expected = cpu.ExecutePrivateStageBatch(oracle, code, budget);
        const bool actual = R::ExecutePackedPrivateStageBatch(
            groups, code, budget, 64ull * 1024 * 1024,
            R::DrawSynchronizedBatch::MaxCheckpointBytes,
            [&](const auto& dispatch, auto program_words, auto packed) {
                Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
                Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                device.Execute(vm, dispatch);
                std::copy_n(state.mapped, packed.size(), packed.begin());
                ++checks;
                return true;
            }, [](auto, auto, auto) {});
        assert(expected == actual);
        if (actual) {
            for (std::size_t i = 0; i < groups.size(); ++i) {
                assert(std::ranges::equal(outputs[i], groups[i].output));
                if (groups[i].checkpoint)
                    assert(checkpoints[i] == *groups[i].checkpoint);
            }
        }
        return actual;
    }
    Shader::Fragment::BatchResult Merge(const Shader::Fragment::MergerState& state,
        std::span<Shader::Fragment::SampleState> framebuffer,
        std::span<const Shader::Fragment::OrderedSampleEvent> events) {
        auto cpu=std::vector<Shader::Fragment::SampleState>(framebuffer.begin(),framebuffer.end());
        const auto expected=Shader::Fragment::MergeLateBatch(state,cpu,events);
        const auto result=MergeGpu(device,merger,state,framebuffer,events);
        assert(expected.status==result.status&&expected.passed==result.passed);
        for(Word i=0;i<cpu.size();++i)
            assert(cpu[i].colors==framebuffer[i].colors&&cpu[i].depth==framebuffer[i].depth&&
                   cpu[i].stencil==framebuffer[i].stencil);
        return result;
    }
};

static unsigned ReplayDraw(Device& device, Vulkan::VirtualWaveReference& vm,
                           Vulkan::VirtualWaveReference& draw_vm,
                           Vulkan::VirtualFragmentRaster& raster,
                           Vulkan::VirtualFragmentMerger& gpu_merger) {
    namespace T = Shader::Tessellation;
    namespace F = Shader::Fragment;
    namespace R = Shader::Replay;
    T::TessInput input;
    input.patch = {1, 0, 0, 3, 0, 0};
    input.domain = T::Domain::Quad;
    input.outer_bits.fill(std::bit_cast<Word>(1.f));
    input.inner_bits.fill(std::bit_cast<Word>(1.f));
    input.outer_written = 15;
    input.inner_written = 3;
    const auto mesh = T::GenerateGeometry(T::PrepareFactors(input), {5000, 25000});
    assert(mesh.status == T::GeometryStatus::Success);
    const auto view = mesh.View();
    const auto plan = T::BuildReplay(std::span{&view, 1}, {}, {10000, 1000, 10000, 30000}, false);
    assert(plan && plan.primitives.size() == 2);
    const Instruction tes[] = {
        {Op::VImm, 4, 0, 0, std::bit_cast<Word>(0.5f)},
        {Op::VImm, 5, 0, 0, std::bit_cast<Word>(1.f)},
        {Op::Export, 12, 15, 0, 0x05040100u},
        {Op::Export, 32, 3, 0, 0x00000302u},
        {Op::VImm, 6, 0, 0, std::bit_cast<Word>(0.25f)},
        {Op::VImm, 7, 0, 0, std::bit_cast<Word>(0.5f)},
        {Op::VImm, 8, 0, 0, std::bit_cast<Word>(0.75f)},
        {Op::VImm, 9, 0, 0, std::bit_cast<Word>(1.f)},
        {Op::Export, 33, 15, 1, 0x09080706u},
        {Op::Halt},
    };
    const Word budget[] = {1, 1, 16};
    unsigned checks = 0;
    std::vector<std::vector<Word>> states(plan.waves.size());
    for (Word w = 0; w < plan.waves.size(); ++w) {
        auto group = R::PrepareTesWave(plan, w, {input.patch, 19, {}}, false);
        assert(group);
        assert(!R::PrepareTesWave(plan, w, {input.patch, 19, {}}, true));
        checks += Compare(device, vm, plan.waves[w].count, tes, *group, budget, Status::Halted,
                          &states[w]);
    }
    const Word parameters[] = {32,33};
    auto vertices = R::GatherTesOutputs(plan, states, parameters);
    assert(vertices && vertices->size() == plan.invocations.size());
    for (const auto& vertex : *vertices) {
        assert(vertex.parameters[0].written == 3 && vertex.parameters[0].values[0] == 19);
        assert(vertex.parameters[0].values[1] == input.patch.patch);
    }
    // No guest clipping is needed for these synthetic [0,1] clip coordinates.
    // Use an explicit viewport, fixed single-sample layout, and late merger.
    constexpr int size = 8;
    const R::Viewport viewport{size, size, 1, 0, 0, 0};
    const F::Point samples[] = {{128, 128}};
    F::MergerState merger;
    merger.depth_format = F::DepthFormat::Float32;
    merger.depth_test = merger.depth_write = true;
    merger.depth_compare = F::Compare::Less;
    merger.targets[0].format = F::ColorFormat::Unorm8;
    std::vector<F::SampleState> framebuffer(size * size);
    for (auto& pixel : framebuffer) pixel.depth = std::bit_cast<Word>(1.f);
    std::vector<F::OrderedSampleEvent> events;
    std::array<unsigned, size * size> coverage{};
    std::uint64_t ordinal = 0;
    for (const auto& primitive : plan.primitives) {
        std::array<R::VertexOutput,3> original{
            (*vertices)[primitive.output_slots[0]],(*vertices)[primitive.output_slots[1]],
            (*vertices)[primitive.output_slots[2]]};
        const auto clipped=R::ClipPrimitive(original,primitive.provoking_slot,viewport);
        assert(clipped.status==F::RasterStatus::Success&&clipped.triangles.size()==1);
        const auto& clipped_triangle=clipped.triangles[0];
        const auto* triangle=&clipped_triangle.raster;
        std::vector<F::Gpu::QuadOrigin> origins;
        for (int y = 0; y < size; y += 2) {
            for (int x = 0; x < size; x += 2) {
                origins.push_back({x, y});
            }
        }
        const F::QuadContext context{input.patch.draw, 0, primitive.ordinal, 0, 0, 0, 0};
        std::uint64_t raster_checks = 0;
        const auto quads = Raster(device, raster, *triangle, context, {0, 0, size, size},
                                  samples, 1, origins, raster_checks);
        assert(raster_checks == origins.size() * 4);
        const auto wave_plan = F::PackWaves(quads, 16, false);
        assert(wave_plan.status == F::RasterStatus::Success);
        std::vector<Instruction> fs{{Op::SpecialMove,132,7,0}};
        for(Word c=0;c<4;++c) {
            fs.push_back({Op::Interpolate,3+c,7,0,c|(12u<<9)});
            fs.push_back({Op::Interpolate,3+c,8,0,c|(1u<<7)|(12u<<9)});
        }
        fs.push_back({Op::Export,0,15,1,0x06050403u});
        fs.push_back({Op::Halt});
        const R::VintrpAttribute inputs[]={{0,33,false}};
        const R::BarycentricInput coords[]={{7,8}};
        for (const auto& wave : wave_plan.waves) {
            auto group = R::PrepareVintrpFragmentWave(quads,wave,{0,1,2},{},original,
                clipped_triangle,inputs,coords,samples,7,false);
            assert(group);
            std::vector<Word> state;
            checks += Compare(device, vm, wave.quad_count * 4, fs, *group, budget, Status::Halted,
                              &state);
            for (Word lane = 0; lane < wave.quad_count * 4; ++lane) {
                auto result = R::ReadFragmentColor(state, wave.quad_count * 4, lane);
                assert(result);
                if (!(wave.coverage & LaneBit(lane))) {
                    assert(result->written[0] == 0);
                    continue;
                }
                assert(result->written[0] == 15);
                const auto& pixel = quads[wave.first_quad + lane / 4].lanes[lane % 4];
                const Word slot = static_cast<Word>(pixel.y * size + pixel.x);
                assert(slot < coverage.size());
                ++coverage[slot];
                events.push_back({ordinal++, slot, {0.5f, true, triangle->positive_winding},
                                  *result});
            }
        }
    }
    assert(events.size() == size * size);
    auto cpu_framebuffer = framebuffer;
    const auto cpu_merged = F::MergeLateBatch(merger, cpu_framebuffer, events);
    const auto merged = MergeGpu(device, gpu_merger, merger, framebuffer, events);
    assert(merged.status == F::MergeStatus::Success && merged.passed == size * size);
    assert(cpu_merged.status == merged.status && cpu_merged.passed == merged.passed);
    for (Word i = 0; i < coverage.size(); ++i) {
        assert(coverage[i] == 1);
        const F::RawColor expected{64, 128, 191, 255};
        assert(framebuffer[i].colors[0] == expected);
        assert(framebuffer[i].colors == cpu_framebuffer[i].colors);
        assert(framebuffer[i].depth == cpu_framebuffer[i].depth);
        assert(std::bit_cast<float>(framebuffer[i].depth) == 0.5f);
    }
    const Instruction replay_fs[]={{Op::SpecialMove,132,7,0},
        {Op::Interpolate,3,2,0,(12u<<9)|(2u<<7)},
        {Op::Interpolate,4,2,0,(12u<<9)|(2u<<7)|1u},
        {Op::Interpolate,5,2,0,(12u<<9)|(2u<<7)|2u},
        {Op::Interpolate,6,2,0,(12u<<9)|(2u<<7)|3u},
        {Op::Export,0,15,1,0x06050403u},{Op::Halt}};
    const R::VintrpAttribute replay_attrs[]={{0,33,true}};
    const R::FragmentStage fragment{replay_fs,{},replay_attrs,{},{},7};
    const R::DrawRasterState draw_raster{viewport,{},{0,0,size,size},samples,1,size,size};
    std::vector<F::SampleState> replay_fb(size*size);
    for(auto& pixel:replay_fb)pixel.depth=std::bit_cast<Word>(1.f);
    VulkanDrawBackend backend{device,draw_vm,gpu_merger};
    const auto replay=R::ExecuteTriangleFragments(*vertices,plan.primitives,fragment,
                                                  draw_raster,merger,replay_fb,backend);
    assert(replay.status==R::DrawStatus::Success&&replay.passed==size*size);
    for(Word i=0;i<replay_fb.size();++i) {
        assert(replay_fb[i].colors==framebuffer[i].colors&&replay_fb[i].depth==framebuffer[i].depth);
    }
    const Word batch_indices[] = {0, 1, 2, 1, 3, 2};
    R::TriangleDrawInput batch_input;
    batch_input.indices = batch_indices;
    batch_input.strict = false;
    const auto first_plan = R::BuildTriangleDraw(batch_input);
    batch_input.draw = 1;
    const auto second_plan = R::BuildTriangleDraw(batch_input);
    constexpr Word fp_one = 0x3f800000u;
    constexpr auto vi = OperandKind::Vector, ii = OperandKind::Immediate;
    const Instruction batch_vs[] = {
        {Op::VectorAlu, 1, 0, 1, AluControl(AluFunction::And, vi, ii)},
        {Op::VectorCompare, 0, 1, 0, CompareControl(5, false, false, vi, ii)},
        {Op::VectorAlu, 4, 0, fp_one, AluControl(AluFunction::Select, ii, ii)},
        {Op::VectorAlu, 1, 0, 2, AluControl(AluFunction::And, vi, ii)},
        {Op::VectorCompare, 0, 1, 0, CompareControl(5, false, false, vi, ii)},
        {Op::VectorAlu, 5, 0, fp_one, AluControl(AluFunction::Select, ii, ii)},
        {Op::VImm, 6, 0, 0, 0x3f000000u},
        {Op::VImm, 7, 0, 0, fp_one},
        {Op::Export, 12, 15, 0, 0x07060504u},
        {Op::VMove, 8, 0, 1},
        {Op::VImm, 9, 0, 0, 0},
        {Op::Export, 33, 15, 1, 0x07090908u},
        {Op::Halt},
    };
    const Word batch_param[] = {33};
    const Word first_user[] = {0x3e800000u};
    const Word second_user[] = {0x3f400000u};
    const R::TriangleDrawSubmission draws[] = {
        {first_plan, {batch_vs, first_user, batch_param, 0}},
        {second_plan, {batch_vs, second_user, batch_param, 0}},
    };
    auto batch_fb = replay_fb;
    for (auto& sample : batch_fb)
        sample.depth = fp_one;
    auto batch_merger = merger;
    batch_merger.depth_compare = F::Compare::LessEqual;
    const auto batch = R::ExecuteTriangleDrawBatch(draws, fragment, draw_raster, batch_merger,
                                                  batch_fb, backend);
    assert(batch.status == R::DrawStatus::Success && batch.passed == 2 * size * size);
    for (const auto& sample : batch_fb)
        assert(sample.colors[0] == (F::RawColor{191, 0, 0, 255}));

    std::array<std::array<Word, 4>, 4> packed_locations{};
    for (auto& pixel : packed_locations)
        pixel[0] = 0x44c44cccu;
    const auto msaa_locations = F::DecodeQuadSamplePositions(packed_locations, 4);
    assert(msaa_locations);
    auto msaa_raster = draw_raster;
    msaa_raster.samples = std::span{*msaa_locations}.first(4);
    msaa_raster.sample_mask = 15;
    const Instruction interpolation_fs[] = {
        {Op::Export, 0, 15, 1, 0x03020100u}, {Op::Halt}};
    const R::BarycentricInput interpolation_bary[] = {
        {0, 1, F::Interpolation::Linear, R::SampleLocation::Sample, 0},
        {2, 3, F::Interpolation::Perspective, R::SampleLocation::Centroid, 0}};
    const R::FragmentStage interpolation_stage{interpolation_fs, {}, {},
                                                interpolation_bary, {}, 0};
    auto interpolation_raster = msaa_raster;
    interpolation_raster.sample_rate = true;
    interpolation_raster.centroid_priority = F::DecodeCentroidPriority(0x0123u, 4);
    assert(interpolation_raster.centroid_priority);
    interpolation_raster.per_lane_masks = {15, 5, 10, 3};
    F::MergerState interpolation_merger;
    interpolation_merger.targets[0].format = F::ColorFormat::Float32;
    for (const bool before_mask : {false, true}) {
        interpolation_raster.centroid_before_mask = before_mask;
        std::vector<F::SampleState> actual(4 * size * size);
        auto expected = actual;
        R::CpuDrawBackend cpu;
        const auto cpu_result = R::ExecuteTriangleDrawBatch(
            std::span{draws}.first(1), interpolation_stage, interpolation_raster,
            interpolation_merger, expected, cpu);
        const auto gpu_result = R::ExecuteTriangleDrawBatch(
            std::span{draws}.first(1), interpolation_stage, interpolation_raster,
            interpolation_merger, actual, backend);
        assert(cpu_result.status == R::DrawStatus::Success &&
               gpu_result.status == R::DrawStatus::Success);
        assert(cpu_result.passed == gpu_result.passed &&
               cpu_result.sample_events == gpu_result.sample_events &&
               cpu_result.fragment_waves == gpu_result.fragment_waves);
        for (std::size_t i = 0; i < expected.size(); ++i)
            assert(actual[i].colors == expected[i].colors);
    }
    const Instruction msaa_fs[] = {
        {Op::VImm, 0, 0, 0, 0xau},
        {Op::Export, 8, 4, 0, 0},
        {Op::VImm, 1, 0, 0, fp_one},
        {Op::Export, 0, 15, 1, 0x01010101u},
        {Op::Halt},
    };
    const R::FragmentStage msaa_fragment{msaa_fs, {}, {}, {}, {}, 0, {false, true, 2}};
    F::MergerState color_merger;
    color_merger.targets[0].format = F::ColorFormat::Unorm8;
    std::vector<F::SampleState> msaa_fb(4 * size * size);
    const F::RawColor original_color{7, 13, 27, 42};
    for (auto& sample : msaa_fb)
        sample.colors[0] = original_color;
    const auto masked_msaa = R::ExecuteTriangleDrawBatch(std::span{draws}.first(1), msaa_fragment,
                                                        msaa_raster, color_merger, msaa_fb,
                                                        backend);
    assert(masked_msaa.status == R::DrawStatus::Success && masked_msaa.passed == 2 * size * size);
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        assert(msaa_fb[i].colors[0] ==
               (i & 1 ? F::RawColor{255, 255, 255, 255} : original_color));
    }

    const auto masks = F::DecodeQuadSampleMasks({0x5555, 0x8888, 0x2222, 0}, 4);
    assert(masks && !F::DecodeQuadSampleMasks({0x5555, 0x8888, 0x2220, 0}, 4));
    msaa_raster.per_lane_masks = *masks;
    for (auto& sample : msaa_fb)
        sample.colors[0] = original_color;
    const auto quad_masked = R::ExecuteTriangleDrawBatch(std::span{draws}.first(1), msaa_fragment,
                                                         msaa_raster, color_merger, msaa_fb,
                                                         backend);
    assert(quad_masked.status == R::DrawStatus::Success && quad_masked.passed == size * size / 2);
    const Word expected_masks[] = {0, 8, 2, 0};
    for (Word y = 0; y < size; ++y) {
        for (Word x = 0; x < size; ++x) {
            const auto expected = expected_masks[(x & 1) + 2 * (y & 1)];
            for (Word sample = 0; sample < 4; ++sample) {
                assert(msaa_fb[(y * size + x) * 4 + sample].colors[0] ==
                       ((expected & (1u << sample)) ? F::RawColor{255, 255, 255, 255}
                                                    : original_color));
            }
        }
    }
    msaa_raster.per_lane_masks = F::AllQuadSamples;

    packed_locations[1][0] = 0x4444cc44u;
    packed_locations[2][0] = 0xcc444444u;
    const auto parity_locations = F::DecodeQuadSamplePositions(packed_locations, 4);
    assert(parity_locations);
    msaa_raster.samples = std::span{*parity_locations}.first(4);
    msaa_raster.per_lane_samples = std::span{*parity_locations}.first(16);
    auto partial_plan = first_plan;
    partial_plan.primitives.resize(1);
    const R::TriangleDrawSubmission partial_draw{partial_plan, draws[0].vertex};
    for (auto& sample : msaa_fb)
        sample.colors[0] = original_color;
    const auto patterned_msaa = R::ExecuteTriangleDrawBatch(std::span{&partial_draw, 1},
                                                           msaa_fragment, msaa_raster, color_merger,
                                                           msaa_fb, backend);
    assert(patterned_msaa.status == R::DrawStatus::Success && patterned_msaa.passed == size * size);
    for (Word y = 0; y < size; ++y) {
        for (Word x = 0; x < size; ++x) {
            for (Word sample = 0; sample < 4; ++sample) {
                const bool changed = (sample & 1) &&
                    (x + y < size - 1 || (x + y == size - 1 && sample == (x & 1 ? 1u : 3u)));
                assert(msaa_fb[(y * size + x) * 4 + sample].colors[0] ==
                       (changed ? F::RawColor{255, 255, 255, 255} : original_color));
            }
        }
    }

    auto stencil_merger = color_merger;
    stencil_merger.stencil_test = true;
    stencil_merger.front = {F::Compare::Equal, F::StencilOp::Zero, F::StencilOp::Keep,
                            F::StencilOp::ReplaceOp, 0x33, 0x5a, 0xff, 0x0f};
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        msaa_fb[i].colors[0] = original_color;
        msaa_fb[i].stencil = i % 4 == 3 ? 0x33 : 0x22;
    }
    const auto sample_stencil = R::ExecuteTriangleDrawBatch(
        std::span{draws}.first(1), msaa_fragment, msaa_raster, stencil_merger, msaa_fb, backend);
    assert(sample_stencil.status == R::DrawStatus::Success && sample_stencil.passed == size * size);
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        const auto sample = i % 4;
        assert(msaa_fb[i].stencil == (sample == 3 ? 0x3a : sample == 1 ? 0x20 : 0x22));
        assert(msaa_fb[i].colors[0] ==
               (sample == 3 ? F::RawColor{255, 255, 255, 255} : original_color));
    }

    auto depth_merger = color_merger;
    depth_merger.depth_test = true;
    depth_merger.depth_format = F::DepthFormat::Float32;
    depth_merger.depth_compare = F::Compare::Less;
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        msaa_fb[i].colors[0] = original_color;
        msaa_fb[i].depth = std::bit_cast<Word>(i % 4 == 3 ? 0.75f : 0.25f);
    }
    const auto sample_depth = R::ExecuteTriangleDrawBatch(std::span{draws}.first(1), msaa_fragment,
                                                           msaa_raster, depth_merger, msaa_fb,
                                                           backend);
    assert(sample_depth.status == R::DrawStatus::Success && sample_depth.passed == size * size);
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        assert(msaa_fb[i].colors[0] ==
               (i % 4 == 3 ? F::RawColor{255, 255, 255, 255} : original_color));
        assert(msaa_fb[i].depth == std::bit_cast<Word>(i % 4 == 3 ? 0.75f : 0.25f));
    }
    depth_merger.depth_write = true;
    const auto sample_depth_write = R::ExecuteTriangleDrawBatch(
        std::span{draws}.first(1), msaa_fragment, msaa_raster, depth_merger, msaa_fb, backend);
    assert(sample_depth_write.status == R::DrawStatus::Success &&
           sample_depth_write.passed == size * size);
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        const auto original = std::bit_cast<Word>(i % 4 == 3 ? 0.75f : 0.25f);
        const auto encoded = Vulkan::VirtualDepthWriteback::EncodeSample(original, msaa_fb[i].depth);
        const auto expected = i % 4 == 3 ? std::bit_cast<Word>(0.5f)
                                         : Vulkan::VirtualDepthWriteback::PreserveSample;
        assert(encoded == expected);
    }

    const Instruction depth_export_fs[] = {
        {Op::VImm, 0, 0, 0, 0xau},
        {Op::VImm, 2, 0, 0, std::bit_cast<Word>(0.125f)},
        {Op::Export, 8, 5, 0, 2u},
        {Op::VImm, 1, 0, 0, fp_one},
        {Op::Export, 0, 15, 1, 0x01010101u},
        {Op::Halt},
    };
    auto depth_export_fragment = msaa_fragment;
    depth_export_fragment.code = depth_export_fs;
    depth_export_fragment.exports.depth = true;
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        msaa_fb[i].colors[0] = original_color;
        msaa_fb[i].depth = std::bit_cast<Word>(i % 4 == 3 ? 0.0625f : 0.25f);
    }
    const auto depth_export_result = R::ExecuteTriangleDrawBatch(
        std::span{draws}.first(1), depth_export_fragment, msaa_raster, depth_merger, msaa_fb,
        backend);
    assert(depth_export_result.status == R::DrawStatus::Success &&
           depth_export_result.passed == size * size);
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        const auto sample = i % 4;
        const auto expected = sample == 1 ? 0.125f : (sample == 3 ? 0.0625f : 0.25f);
        assert(msaa_fb[i].depth == std::bit_cast<Word>(expected));
        assert(msaa_fb[i].colors[0] ==
               (sample == 1 ? F::RawColor{255, 255, 255, 255} : original_color));
    }
    auto invalid_export = std::to_array(depth_export_fs);
    invalid_export[1].imm = std::bit_cast<Word>(-0.25f);
    depth_export_fragment.code = invalid_export;
    depth_merger.depth_write = false;
    const auto before_invalid = msaa_fb;
    const auto rejected_export = R::ExecuteTriangleDrawBatch(
        std::span{draws}.first(1), depth_export_fragment, msaa_raster, depth_merger, msaa_fb,
        backend);
    assert(rejected_export.status == R::DrawStatus::ShaderFailed);
    for (std::size_t i = 0; i < msaa_fb.size(); ++i) {
        assert(msaa_fb[i].depth == before_invalid[i].depth);
        assert(msaa_fb[i].colors == before_invalid[i].colors);
    }

    // Exercise the shared prepared-TES draw orchestration rather than
    // manually assembling its intermediate state in the test.
    std::vector<R::TesContext> contexts(plan.waves.size(), {input.patch, 19, {}});
    const R::TessellationStage stage{tes, parameters, contexts};
    // Two LS waves store disjoint LDS words and meet at a barrier; HS then
    // obtains the factors from the preserved LDS state. The TES consumes a
    // patch constant from that same snapshot rather than a fabricated value.
    const Instruction ls_code[] = {
        {Op::LdsWrite32,0,0,1,0},{Op::Barrier},{Op::Halt}};
    std::vector<R::PatchRegister> ls_inputs;
    for (Word i=0; i<65; ++i) {
        ls_inputs.push_back({i,0,i*4,false});
        ls_inputs.push_back({i,1,std::bit_cast<Word>(1.f),false});
    }
    const Instruction hs_code[] = {
        {Op::VImm,0,0,0,0},{Op::LdsRead32,1,0,0,256},
        {Op::LdsWrite32,0,0,1,0},{Op::VImm,1,0,0,std::bit_cast<Word>(0.5f)},
        {Op::LdsWrite32,0,0,1,260},{Op::Halt}};
    R::PatchWork patch;
    patch.mode=input;
    patch.local={ls_code,65,ls_inputs};
    patch.hull={hs_code,1,{}};
    patch.lds_words=66;
    patch.outer_address={0,4,8,12};
    patch.inner_address={16,20};
    patch.relative_patch=19;
    const auto evaluated=R::EvaluatePatch(patch,backend,64);
    assert(evaluated.status==R::DrawStatus::Success&&evaluated.factors.outer_written==15&&
           evaluated.factors.inner_written==3&&evaluated.lds[65].defined_bytes==15&&
           evaluated.lds[65].value==std::bit_cast<Word>(0.5f));
    auto tes_lds=std::vector<Instruction>(std::begin(tes),std::end(tes));
    tes_lds[0]={Op::VImm,4,0,0,0};
    tes_lds.insert(tes_lds.begin()+1,{Op::LdsRead32,4,4,0,260});
    auto patch_fb=std::vector<F::SampleState>(size*size);
    for(auto& pixel:patch_fb)pixel.depth=std::bit_cast<Word>(1.f);
    const auto patch_result=R::ExecutePatchTriangleDraw(std::span{&patch,1},tes_lds,parameters,{},
        fragment,draw_raster,merger,patch_fb,backend,false);
    assert(patch_result.status==R::DrawStatus::Success&&patch_result.passed==size*size);
    for(Word i=0;i<patch_fb.size();++i) {
        assert(patch_fb[i].colors==framebuffer[i].colors&&patch_fb[i].depth==framebuffer[i].depth);
    }
    // The real hull export path writes a dedicated factor V# instead of
    // redundantly storing factors in LDS. Keep the two resources separate.
    const Word one=std::bit_cast<Word>(1.f);
    const Instruction hs_factors[] = {
        {Op::VImm,0,0,0,0},
        {Op::VImm,1,0,0,one},{Op::VImm,2,0,0,one},
        {Op::VImm,3,0,0,one},{Op::VImm,4,0,0,one},
        {Op::TessFactorStore,1,0,0,(3u<<12)|(4u<<14)},
        {Op::TessFactorStore,1,0,0,16u|(1u<<12)|(4u<<14)},
        {Op::VImm,1,0,0,std::bit_cast<Word>(0.5f)},
        {Op::LdsWrite32,0,0,1,260},{Op::Halt}};
    const R::PatchRegister hs_inputs[] = {
        {0,0,1,true},{0,1,2,true},{0,2,3,true},{0,3,4,true},{0,4,128,true}};
    auto exported_patch=patch;
    exported_patch.hull={hs_factors,1,hs_inputs};
    exported_patch.factor_surface=R::FactorSurface{{1,2,3,4},0,128,6};
    auto exported=R::EvaluatePatch(exported_patch,backend,64);
    assert(exported.status==R::DrawStatus::Success&&exported.factors.outer_written==15&&
           exported.factors.inner_written==3&&exported.factors.outer_bits[3]==one);
    for(auto& pixel:patch_fb)pixel.depth=one;
    assert(R::ExecutePatchTriangleDraw(std::span{&exported_patch,1},tes_lds,parameters,{},
        fragment,draw_raster,merger,patch_fb,backend,false).status==R::DrawStatus::Success);
    for(Word i=0;i<patch_fb.size();++i)
        assert(patch_fb[i].colors==framebuffer[i].colors&&patch_fb[i].depth==framebuffer[i].depth);
    auto invalid_patch=patch;
    invalid_patch.outer_address[0]=264;
    const auto old_patch_fb=patch_fb;
    assert(R::ExecutePatchTriangleDraw(std::span{&invalid_patch,1},tes_lds,parameters,{},
        fragment,draw_raster,merger,patch_fb,backend,false).status!=R::DrawStatus::Success);
    for(Word i=0;i<patch_fb.size();++i)
        assert(patch_fb[i].colors==old_patch_fb[i].colors&&patch_fb[i].depth==old_patch_fb[i].depth);
    std::vector<F::SampleState> integrated_fb(size * size);
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    const auto initial_fb = integrated_fb;
    assert(R::ExecuteTessellatedTriangleDraw(plan, stage, fragment, draw_raster, merger,
                                            integrated_fb, backend, true).status ==
           R::DrawStatus::UnverifiedTopology);
    auto bad_contexts = contexts;
    ++bad_contexts[0].patch.patch;
    const R::TessellationStage bad_stage{tes, parameters, bad_contexts};
    assert(R::ExecuteTessellatedTriangleDraw(plan, bad_stage, fragment, draw_raster, merger,
                                            integrated_fb, backend, false).status ==
           R::DrawStatus::InvalidInput);
    for (Word i = 0; i < integrated_fb.size(); ++i)
        assert(integrated_fb[i].colors == initial_fb[i].colors &&
               integrated_fb[i].depth == initial_fb[i].depth);
    const auto integrated = R::ExecuteTessellatedTriangleDraw(
        plan, stage, fragment, draw_raster, merger, integrated_fb, backend, false);
    assert(integrated.status == R::DrawStatus::Success && integrated.passed == size * size &&
           integrated.vertex_waves == plan.waves.size());
    for (Word i = 0; i < integrated_fb.size(); ++i)
        assert(integrated_fb[i].colors == framebuffer[i].colors &&
               integrated_fb[i].depth == framebuffer[i].depth);
    // Exercise the certified TES stage through the actual draw entry
    // point, not merely through the stand-alone scheduler.
    std::vector<Word> tes_lanes;
    for (const auto& wave : plan.waves)
        tes_lanes.push_back(wave.count);
    R::SynchronizedStageContract tes_contract{{0, 1}, tes_lanes, {}, {}, 3};
    auto certified_tes = stage;
    certified_tes.synchronized = &tes_contract;
    auto certified_fb = initial_fb;
    const auto certified_result = R::ExecuteTessellatedTriangleDraw(
        plan, certified_tes, fragment, draw_raster, merger, certified_fb, backend, false);
    assert(certified_result.status == R::DrawStatus::Success &&
           certified_result.vertex_waves == plan.waves.size());
    for (Word i = 0; i < certified_fb.size(); ++i)
        assert(certified_fb[i].colors == integrated_fb[i].colors &&
               certified_fb[i].depth == integrated_fb[i].depth);
    auto invalid_tes_contract = tes_contract;
    invalid_tes_contract.wave_lanes = {};
    certified_tes.synchronized = &invalid_tes_contract;
    certified_fb = initial_fb;
    assert(R::ExecuteTessellatedTriangleDraw(plan, certified_tes, fragment, draw_raster,
        merger, certified_fb, backend, false).status == R::DrawStatus::InvalidInput);
    for (Word i = 0; i < certified_fb.size(); ++i)
        assert(certified_fb[i].colors == initial_fb[i].colors &&
               certified_fb[i].depth == initial_fb[i].depth);
    // Capture only the test fixture's replay topology, then submit it
    // as an explicit contract. Production code never derives hardware
    // GWS membership from this software rasterization order.
    std::vector<Word> fs_lanes;
    backend.record_invocations = &fs_lanes;
    auto ordinary_fs_fb = initial_fb;
    const auto ordinary_fs_result = R::ExecuteTriangleFragments(
        *vertices, plan.primitives, fragment, draw_raster, merger, ordinary_fs_fb, backend);
    backend.record_invocations = nullptr;
    assert(ordinary_fs_result.status == R::DrawStatus::Success && !fs_lanes.empty());
    R::SynchronizedStageContract fs_contract{{0, 1}, fs_lanes, {}, {}, 3};
    auto certified_fs = fragment;
    certified_fs.synchronized = &fs_contract;
    auto certified_fs_fb = initial_fb;
    const auto certified_fs_result = R::ExecuteTriangleFragments(
        *vertices, plan.primitives, certified_fs, draw_raster, merger, certified_fs_fb, backend);
    assert(certified_fs_result.status == R::DrawStatus::Success &&
           certified_fs_result.fragment_waves == ordinary_fs_result.fragment_waves &&
           certified_fs_result.passed == ordinary_fs_result.passed);
    for (Word i = 0; i < ordinary_fs_fb.size(); ++i)
        assert(certified_fs_fb[i].colors == ordinary_fs_fb[i].colors &&
               certified_fs_fb[i].depth == ordinary_fs_fb[i].depth &&
               certified_fs_fb[i].stencil == ordinary_fs_fb[i].stencil);
    auto invalid_fs_contract = fs_contract;
    invalid_fs_contract.wave_lanes = std::span<const Word>{fs_lanes}.subspan(1);
    certified_fs.synchronized = &invalid_fs_contract;
    certified_fs_fb = initial_fb;
    assert(R::ExecuteTriangleFragments(*vertices, plan.primitives, certified_fs, draw_raster,
        merger, certified_fs_fb, backend).status == R::DrawStatus::InvalidInput);
    for (Word i = 0; i < certified_fs_fb.size(); ++i)
        assert(certified_fs_fb[i].colors == initial_fb[i].colors &&
               certified_fs_fb[i].depth == initial_fb[i].depth);
    const Instruction mrtz_fs[] = {
        {Op::VImm, 0, 0, 0, std::bit_cast<Word>(0.25f)},
        {Op::VImm, 1, 0, 0, 1},
        {Op::Export, 8, 5, 0, 0x00010000u},
        {Op::VImm, 2, 0, 0, std::bit_cast<Word>(1.f)},
        {Op::Export, 0, 15, 1, 0x02020202u}, {Op::Halt},
    };
    const R::FragmentStage mrtz{mrtz_fs, {}, {}, {}, {}, 0, {true, true, 0}};
    const auto mrtz_result = R::ExecuteTessellatedTriangleDraw(
        plan, stage, mrtz, draw_raster, merger, integrated_fb, backend, false);
    assert(mrtz_result.status == R::DrawStatus::Success && mrtz_result.passed == size * size);
    for (const auto& pixel : integrated_fb) {
        assert(pixel.depth == std::bit_cast<Word>(0.25f));
        assert(pixel.colors[0] == (F::RawColor{255, 255, 255, 255}));
    }
    const std::array<Word,4> descriptor{0,0,16,0};
    const std::array<Word,4> data{std::bit_cast<Word>(0.25f),std::bit_cast<Word>(0.5f),
                                  std::bit_cast<Word>(0.75f),std::bit_cast<Word>(1.f)};
    const Gpu::RawBinding binding{descriptor,0,4,0};
    const Instruction read_fs[] = {
        {Op::ScalarBufferRead,4,0,0,4},
        {Op::VMove,0,4,1},{Op::VMove,1,5,1},{Op::VMove,2,6,1},{Op::VMove,3,7,1},
        {Op::Export,0,15,1,0x03020100u},{Op::Halt}};
    const R::FragmentStage read_fragment{read_fs,descriptor,{},{},{},0,{},
                                         {std::span{&binding,1},data}};
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    const auto buffered = R::ExecuteTessellatedTriangleDraw(
        plan,stage,read_fragment,draw_raster,merger,integrated_fb,backend,false);
    assert(buffered.status == R::DrawStatus::Success && buffered.passed == size * size);
    for (const auto& pixel : integrated_fb)
        assert(pixel.colors[0] == (F::RawColor{64,128,191,255}));
    const Instruction packed_fs[] = {
        {Op::VImm,0,0,0,0x38003400u}, {Op::VImm,1,0,0,0x3c003a00u},
        {Op::Export,0,5,1,0x00010000u}, {Op::Halt}};
    const R::FragmentStage packed_stage{packed_fs,{},{},{},{},0,{false,false,0,1}};
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,packed_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status ==
           R::DrawStatus::Success);
    for (const auto& pixel : integrated_fb)
        assert(pixel.colors[0] == (F::RawColor{64,128,191,255}));
    // GS reads ES/TES attributes, emits independent triangle strips and
    // replays the resulting primitive stream through the same fragment path.
    std::vector<Instruction> gs_code;
    for (Word corner=0;corner<3;++corner) {
        const Word address = corner==2 ? 3 : corner;
        for (Word c=0;c<4;++c) {
            gs_code.push_back({Op::GeometryRead,4+c,address,0,c});
            gs_code.push_back({Op::GeometryRead,8+c,address,0,4+c});
        }
        gs_code.push_back({Op::Export,12,15,0,0x07060504u});
        gs_code.push_back({Op::Export,33,15,0,0x0b0a0908u});
        gs_code.push_back({Op::GeometryEmit,0,0,4,corner==2?3u:2u});
    }
    gs_code.push_back({Op::Halt});
    const R::GeometryStage geometry{.code = gs_code,
                                   .input_targets = 2,
                                   .input_corners = 2,
                                   .output_targets = 2,
                                   .input_slot = 0,
                                   .output_slot = 4,
                                   .max_vertices = 3};
    const auto expanded=R::ExecuteGeometryStage(*vertices,plan.primitives,geometry,backend,false);
    assert(expanded.status==R::DrawStatus::Success&&expanded.vertices.size()==6&&
           expanded.primitives.size()==2);
    auto vertices_with_clip = *vertices;
    for (auto& vertex : vertices_with_clip) {
        vertex.clip_distance_mask = 1;
        vertex.clip_distances[0] = 0x3e800000u;
    }
    std::vector<Instruction> packed_special_gs;
    for (Word corner = 0; corner < 3; ++corner) {
        const Word address = corner == 2 ? 3 : corner;
        for (Word component = 0; component < 4; ++component)
            packed_special_gs.push_back({Op::GeometryRead, 4 + component, address, 0,
                                         component});
        packed_special_gs.push_back({Op::GeometryRead, 8, address, 0, 8});
        packed_special_gs.push_back({Op::Export, 12, 15, 0, 0x07060504u});
        packed_special_gs.push_back({Op::Export, 14, 1, 0, 8u});
        packed_special_gs.push_back({Op::GeometryEmit, 0, 0, 4, 2});
    }
    packed_special_gs.push_back({Op::Halt});
    R::GeometryStage packed_special_stage{
        .code = packed_special_gs,
        .input_corners = 3,
        .input_special_targets = GeometrySpecialMisc | GeometrySpecialClipCull0,
        .output_special_targets = GeometrySpecialClipCull0,
        .input_special_components = 1u << 4,
        .output_special_components = 1u << 4,
        .input_slot = 0,
        .output_slot = 4,
        .max_vertices = 3,
        .clip_distance_mask = 1,
    };
    packed_special_stage.output_layout = Shader::GraphicsOutputLayout::Create(false, true, false);
    assert(vertices_with_clip.size() >= 3);
    const auto special_patch = vertices_with_clip[0].patch;
    const std::array<R::VertexOutput, 3> special_inputs{
        vertices_with_clip[0], vertices_with_clip[1], vertices_with_clip[2]};
    const std::array<T::ReplayPrimitive, 1> special_primitives{{
        {special_patch, 0, 3, {0, 1, 2}, 2},
    }};
    const auto packed_special = R::ExecuteGeometryStage(
        special_inputs, special_primitives, packed_special_stage, backend, false);
    assert(packed_special.status == R::DrawStatus::Success &&
           packed_special.vertices.size() == 3);
    for (const auto& vertex : packed_special.vertices)
        assert(vertex.clip_distance_mask == 1 && vertex.clip_distances[0] == 0x3e800000u);
    auto geometry_fb=initial_fb;
    assert(R::ExecuteGeometryTriangleDraw(*vertices,plan.primitives,geometry,fragment,draw_raster,
                                          merger,geometry_fb,backend,false).status==
           R::DrawStatus::Success);
    for(Word i=0;i<geometry_fb.size();++i)
        assert(geometry_fb[i].colors==framebuffer[i].colors&&geometry_fb[i].depth==framebuffer[i].depth);
    assert(R::ExecuteGeometryStage(*vertices,plan.primitives,geometry,backend,true).status==
           R::DrawStatus::UnverifiedTopology);
    const Word gs_lanes[] = {2};
    R::SynchronizedStageContract gs_contract{{0, 1}, gs_lanes, {}, {}, 2};
    auto certified_gs = geometry;
    certified_gs.synchronized = &gs_contract;
    const auto certified_expansion =
        R::ExecuteGeometryStage(*vertices, plan.primitives, certified_gs, backend, false);
    assert(certified_expansion.status == R::DrawStatus::Success &&
           certified_expansion.vertices.size() == expanded.vertices.size() &&
           certified_expansion.primitives.size() == expanded.primitives.size());
    for (Word i = 0; i < expanded.vertices.size(); ++i)
        assert(certified_expansion.vertices[i].position == expanded.vertices[i].position);
    geometry_fb = initial_fb;
    assert(R::ExecuteGeometryTriangleDraw(*vertices, plan.primitives, certified_gs,
        fragment, draw_raster, merger, geometry_fb, backend, false).status ==
        R::DrawStatus::Success);
    for (Word i = 0; i < geometry_fb.size(); ++i)
        assert(geometry_fb[i].colors == framebuffer[i].colors &&
               geometry_fb[i].depth == framebuffer[i].depth);
    const Word wrong_gs_lanes[] = {1, 1};
    auto invalid_gs_contract = gs_contract;
    invalid_gs_contract.wave_lanes = wrong_gs_lanes;
    certified_gs.synchronized = &invalid_gs_contract;
    assert(R::ExecuteGeometryStage(*vertices, plan.primitives, certified_gs, backend, false).status ==
           R::DrawStatus::InvalidInput);
    // Two patch residencies share one LS/HS wave and one LDS/factor
    // surface. The second patch's addresses are not normalized back to zero.
    const Instruction group_ls[]={{Op::LdsWrite32,0,0,1,0},{Op::Barrier},{Op::Halt}};
    const Instruction group_hs[]={
        {Op::TessFactorStore,1,0,0,(3u<<12)|(4u<<14)},
        {Op::TessFactorStore,1,0,0,16u|(1u<<12)|(4u<<14)},{Op::Halt}};
    const R::PatchRegister group_ls0[]={{0,0,0,false},{0,1,one,false}};
    const R::PatchRegister group_ls1[]={{0,0,4,false},{0,1,2*one,false}};
    const R::PatchRegister group_hs0[]={
        {0,0,1,true},{0,1,2,true},{0,2,3,true},{0,3,4,true},{0,4,128,true},
        {0,0,0,false},{0,1,one,false},{0,2,one,false},{0,3,one,false},{0,4,one,false}};
    const Word two=std::bit_cast<Word>(2.f);
    const R::PatchRegister group_hs1[]={
        {0,0,1,true},{0,1,2,true},{0,2,3,true},{0,3,4,true},{0,4,128,true},
        {0,0,24,false},{0,1,two,false},{0,2,two,false},{0,3,two,false},{0,4,two,false}};
    auto p0=exported_patch,p1=exported_patch;
    p0.local={group_ls,1,group_ls0};p1.local={group_ls,1,group_ls1};
    p0.hull={group_hs,1,group_hs0};p1.hull={group_hs,1,group_hs1};
    p0.lds_words=p1.lds_words=2;
    p0.relative_patch=0;p1.relative_patch=1;++p1.mode.patch.patch;
    const R::PatchWork grouped[]={p0,p1};
    const auto residency=R::EvaluatePatchResidency(grouped,backend,64);
    assert(residency&&residency->size()==2);
    assert((*residency)[0].factors.outer_bits[0]==one&&
           (*residency)[1].factors.outer_bits[0]==two);
    for(const auto& e:*residency)
        assert(e.lds[0].value==one&&e.lds[1].value==2*one&&e.lds[1].defined_bytes==15);
    auto grouped_fb=initial_fb;
    assert(R::ExecutePatchTriangleDraw(grouped,tes,parameters,{},fragment,draw_raster,merger,
        grouped_fb,backend,false,{},&geometry,2).status==R::DrawStatus::Success);
    // Off-chip memory is not an LDS address alias: write a dword above
    // the on-chip 64 KiB limit, preserve it through HS, and consume it in TES.
    constexpr Word off_addr=65536,off_index=off_addr/4;
    constexpr Word immediate_base=128u<<15;
    const Word half=std::bit_cast<Word>(0.5f);
    const Instruction off_ls[]={
        {Op::VImm,0,0,0,off_addr},{Op::VImm,1,0,0,half},
        {Op::PatchMemoryTransfer,1,0,0,immediate_base|16384u},{Op::Halt}};
    const Instruction off_hs[]={
        {Op::VImm,0,0,0,off_addr},
        {Op::PatchMemoryTransfer,5,0,8,immediate_base},
        {Op::PatchMemoryTransfer,5,0,8,immediate_base|16384u},
        {Op::VImm,0,0,0,0},{Op::VImm,1,0,0,one},{Op::VImm,2,0,0,one},
        {Op::VImm,3,0,0,one},{Op::VImm,4,0,0,one},
        {Op::TessFactorStore,1,0,0,(3u<<12)|(4u<<14)},
        {Op::TessFactorStore,1,0,0,16u|(1u<<12)|(4u<<14)},{Op::Halt}};
    const R::PatchRegister off_ls_inputs[]={{0,0,5,true},{0,1,6,true},{0,2,7,true},{0,3,8,true}};
    const R::PatchRegister off_hs_inputs[]={
        {0,0,1,true},{0,1,2,true},{0,2,3,true},{0,3,4,true},{0,4,128,true},
        {0,8,5,true},{0,9,6,true},{0,10,7,true},{0,11,8,true}};
    const Word off_tes_user[]={5,6,7,8};
    auto off_patch=exported_patch;
    off_patch.local={off_ls,1,off_ls_inputs};
    off_patch.hull={off_hs,1,off_hs_inputs};
    off_patch.lds_words=1;
    off_patch.tes_user_data=off_tes_user;
    off_patch.offchip=R::OffchipSurface{off_index+1,
        R::OffchipBinding{{5,6,7,8},0,0},R::OffchipBinding{{5,6,7,8},8,0},
        R::OffchipBinding{{5,6,7,8},0,0}};
    const auto off_evaluated=R::EvaluatePatch(off_patch,backend,64);
    assert(off_evaluated.status==R::DrawStatus::Success&&
           off_evaluated.offchip_words[2+2*off_index]==half&&
           off_evaluated.offchip_words[3+2*off_index]==1);
    // Independent LS/HS residencies have separate LDS and offchip
    // surfaces even when their shader and descriptor values are identical.
    auto independent_a = off_patch, independent_b = off_patch;
    independent_a.relative_patch = independent_b.relative_patch = 0;
    ++independent_b.mode.patch.patch;
    std::vector<Instruction> independent_ls(std::begin(off_ls), std::end(off_ls));
    independent_ls[1] = {Op::VMove, 1, 6, 0};
    const R::PatchRegister local_a[] = {
        {0,0,5,true},{0,1,6,true},{0,2,7,true},{0,3,8,true},{0,6,half,false}};
    const R::PatchRegister local_b[] = {
        {0,0,5,true},{0,1,6,true},{0,2,7,true},{0,3,8,true},{0,6,one,false}};
    independent_a.local = {independent_ls, 1, local_a};
    independent_b.local = {independent_ls, 1, local_b};
    const std::array<R::PatchWork, 2> independent{independent_a, independent_b};
    const auto independent_results = R::EvaluateIndependentPatches(independent, backend, 64);
    assert(independent_results && independent_results->size() == 2);
    assert((*independent_results)[0].offchip_words[2 + 2 * off_index] == half);
    assert((*independent_results)[1].offchip_words[2 + 2 * off_index] == one);
    for (Word i = 0; i < independent.size(); ++i) {
        const auto single = R::EvaluatePatch(independent[i], backend, 64);
        assert(single.status == R::DrawStatus::Success);
        const auto& batched = (*independent_results)[i];
        assert(single.offchip_words == batched.offchip_words &&
               single.factor_words == batched.factor_words);
        assert(single.lds.size() == batched.lds.size());
        for (Word k = 0; k < single.lds.size(); ++k)
            assert(single.lds[k].value == batched.lds[k].value &&
                   single.lds[k].defined_bytes == batched.lds[k].defined_bytes);
    }
    const Word patch_lanes[] = {1, 1};
    R::SynchronizedStageContract ls_contract{{0, 1}, patch_lanes, {}, {}, 2};
    R::SynchronizedStageContract hs_contract{{1, 1}, patch_lanes, {}, {}, 3};
    const R::SynchronizedPatchStages patch_contract{&ls_contract, &hs_contract};
    const auto certified_patches = R::EvaluateCertifiedPatches(independent, patch_contract, backend, 64);
    assert(certified_patches && certified_patches->size() == independent_results->size());
    for (Word i = 0; i < independent.size(); ++i) {
        const auto& actual = (*certified_patches)[i];
        const auto& expected = (*independent_results)[i];
        assert(actual.offchip_words == expected.offchip_words &&
               actual.factor_words == expected.factor_words);
        assert(actual.lds.size() == expected.lds.size());
        for (Word k = 0; k < actual.lds.size(); ++k)
            assert(actual.lds[k].value == expected.lds[k].value &&
                   actual.lds[k].defined_bytes == expected.lds[k].defined_bytes);
    }
    // LS mutates one canonical counter across both patch residencies.
    // HS must observe the completed value, not its old scratch prefix.
    const std::array<Word, 4> shared_descriptor{0x2000, 0, 16, 0};
    std::array<Word, 4> shared_vmem{10, 20, 30, 40};
    const auto shared_initial = shared_vmem;
    const Gpu::RawBinding shared_writer{shared_descriptor, 0, 4, 12, ResourceKind::Buffer, false, true};
    const Gpu::RawBinding shared_reader{shared_descriptor, 0, 4, 12, ResourceKind::Buffer, false, false, true};
    const R::ReadOnlyBufferSet ls_shared{std::span{&shared_writer, 1}, shared_vmem, shared_vmem};
    const R::ReadOnlyBufferSet hs_shared{std::span{&shared_reader, 1}, shared_vmem};
    auto ls_vmem = independent_ls;
    ls_vmem.insert(ls_vmem.end() - 1, {
        {Op::VImm, 7, 0, 0, 1},
        {Op::BufferAtomic32, 7, 0, 12,
         BufferAddress::NoVector | (EncodeBufferImageAtomic(AtomicFunction::Add) << 13)}
    });
    std::vector<Instruction> hs_vmem(std::begin(off_hs), std::end(off_hs));
    hs_vmem.insert(hs_vmem.end() - 1, {
        {Op::BufferRead32, 7, 0, 12, BufferAddress::NoVector},
        {Op::VImm, 0, 0, 0, off_addr},
        {Op::PatchMemoryTransfer, 7, 0, 8, immediate_base | 16384u}
    });
    std::array<std::vector<R::PatchRegister>, 2> ls_regs{
        std::vector<R::PatchRegister>(std::begin(local_a), std::end(local_a)),
        std::vector<R::PatchRegister>(std::begin(local_b), std::end(local_b))};
    std::vector<R::PatchRegister> hs_regs(std::begin(off_hs_inputs), std::end(off_hs_inputs));
    for (Word reg = 0; reg < 4; ++reg) {
        for (auto& inputs : ls_regs)
            inputs.push_back({0, reg + 12, shared_descriptor[reg], true});
        hs_regs.push_back({0, reg + 12, shared_descriptor[reg], true});
    }
    auto mutable_patches = independent;
    for (Word i = 0; i < mutable_patches.size(); ++i) {
        mutable_patches[i].local = {ls_vmem, 1, ls_regs[i], ls_shared};
        mutable_patches[i].hull = {hs_vmem, 1, hs_regs, hs_shared};
    }
    const auto mutable_results = R::EvaluateCertifiedPatches(mutable_patches, patch_contract, backend, 64);
    assert(mutable_results && shared_vmem[0] == 12);
    for (const auto& output : *mutable_results)
        assert(output.offchip_words[2 + 2 * off_index] == 12);
    shared_vmem = shared_initial;
    // A runtime failure in HS occurs after the LS counter update.
    // Both the counter and the caller's other words must roll back.
    auto broken_hs = hs_vmem;
    broken_hs.insert(broken_hs.end() - 1, {Op::VMove, 7, 250, 0});
    for (auto& work : mutable_patches)
        work.hull.code = broken_hs;
    assert(!R::EvaluateCertifiedPatches(mutable_patches, patch_contract, backend, 64));
    assert(shared_vmem == shared_initial);
    // Distinct physical snapshots cannot hide a cross-stage alias.
    auto stale_vmem = shared_vmem;
    for (auto& work : mutable_patches) {
        work.hull.code = hs_vmem;
        work.hull.resources = {std::span{&shared_reader, 1}, stale_vmem};
    }
    assert(!R::EvaluateCertifiedPatches(mutable_patches, patch_contract, backend, 64));
    assert(shared_vmem == shared_initial && stale_vmem == shared_initial);
    auto broken = independent;
    const R::PatchRegister missing_value[] = {
        {0,0,5,true},{0,1,6,true},{0,2,7,true},{0,3,8,true}};
    broken[1].local.inputs = missing_value;
    assert(!R::EvaluateIndependentPatches(broken, backend, 64));
    assert(!R::EvaluateCertifiedPatches(broken, patch_contract, backend, 64));
    auto off_tes=std::vector<Instruction>(std::begin(tes),std::end(tes));
    off_tes[0]={Op::VImm,4,0,0,off_addr};
    off_tes.insert(off_tes.begin()+1,{Op::PatchMemoryTransfer,4,4,0,immediate_base});
    auto off_fb=initial_fb;
    assert(R::ExecutePatchTriangleDraw(std::span{&off_patch,1},off_tes,parameters,{},
        fragment,draw_raster,merger,off_fb,backend,false,{},&geometry).status==
        R::DrawStatus::Success);
    for(Word i=0;i<off_fb.size();++i)
        assert(off_fb[i].colors==framebuffer[i].colors&&off_fb[i].depth==framebuffer[i].depth);
    // LS -> HS -> TES -> GS through the integrated draw adapter.
    const Word single_patch_lanes[] = {1};
    auto single_ls = ls_contract, single_hs = hs_contract;
    single_ls.wave_lanes = single_hs.wave_lanes = single_patch_lanes;
    const R::SynchronizedPatchStages full_contract{&single_ls, &single_hs, &tes_contract};
    auto full_geometry = geometry;
    full_geometry.synchronized = &gs_contract;
    off_fb = initial_fb;
    assert(R::ExecutePatchTriangleDraw(std::span{&off_patch, 1}, off_tes, parameters, {},
        fragment, draw_raster, merger, off_fb, backend, false, {}, &full_geometry, 1,
        &full_contract).status == R::DrawStatus::Success);
    for (Word i = 0; i < off_fb.size(); ++i)
        assert(off_fb[i].colors == framebuffer[i].colors &&
               off_fb[i].depth == framebuffer[i].depth);
    off_tes[0].imm=off_addr-4;
    off_fb=initial_fb;
    assert(R::ExecutePatchTriangleDraw(std::span{&off_patch,1},off_tes,parameters,{},
        fragment,draw_raster,merger,off_fb,backend,false,{},&geometry).status!=
        R::DrawStatus::Success);
    for(Word i=0;i<off_fb.size();++i)
        assert(off_fb[i].colors==initial_fb[i].colors&&off_fb[i].depth==initial_fb[i].depth);
    // LS/HS/TES and GS are part of the same transaction, including a late
    // GS rejection. No earlier patch or triangle may commit framebuffer effects.
    auto compound_fb = initial_fb;
    assert(R::ExecutePatchTriangleDraw(std::span{&exported_patch,1},tes_lds,parameters,{},
        fragment,draw_raster,merger,compound_fb,backend,false,{},&geometry).status==
        R::DrawStatus::Success);
    for(Word i=0;i<compound_fb.size();++i)
        assert(compound_fb[i].colors==framebuffer[i].colors&&compound_fb[i].depth==framebuffer[i].depth);
    auto bad_geometry=geometry;
    bad_geometry.max_vertices=2;
    compound_fb=initial_fb;
    assert(R::ExecutePatchTriangleDraw(std::span{&exported_patch,1},tes_lds,parameters,{},
        fragment,draw_raster,merger,compound_fb,backend,false,{},&bad_geometry).status!=
        R::DrawStatus::Success);
    for(Word i=0;i<compound_fb.size();++i)
        assert(compound_fb[i].colors==initial_fb[i].colors&&compound_fb[i].depth==initial_fb[i].depth);
    // Read a specific texel through the complete descriptor and dmask contract.
    const std::array<Word,8> image_desc{1,2,3,4,5,6,7,8};
    const Word texels[] = {2,1,0,0,0,0,std::bit_cast<Word>(0.25f),
                           std::bit_cast<Word>(0.5f),std::bit_cast<Word>(0.75f),
                           std::bit_cast<Word>(1.f)};
    const Gpu::RawBinding image_bindings[] = {
        {{1,2,3,4},0,10,0,ResourceKind::ImageLow},
        {{5,6,7,8},0,10,4,ResourceKind::ImageHigh}};
    const Instruction image_fs[] = {
        {Op::VImm,0,0,0,1},{Op::VImm,1,0,0,0},
        {Op::ImageLoad2D,0,0,0,15},
        {Op::Export,0,15,1,0x03020100u},{Op::Halt}};
    const R::FragmentStage image_stage{image_fs,image_desc,{},{},{},0,{},
                                       {image_bindings,texels}};
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,image_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status ==
           R::DrawStatus::Success);
    for (const auto& pixel : integrated_fb)
        assert(pixel.colors[0] == (F::RawColor{64,128,191,255}));
    // A shared sampler descriptor drives point and bilinear normalized reads.
    std::array<Word,12> sampled_user{1,2,3,4,5,6,7,8,18,0,0,0};
    const Instruction sampled_fs[] = {
        {Op::VImm,0,0,0,std::bit_cast<Word>(0.5f)},
        {Op::VImm,1,0,0,std::bit_cast<Word>(0.5f)},
        {Op::ImageLoad2D,0,0,0,15u|16u|(8u<<8)},
        {Op::Export,0,15,1,0x03020100u},{Op::Halt}};
    const R::FragmentStage sampled_stage{sampled_fs,sampled_user,{},{},{},0,{},
                                         {image_bindings,texels}};
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,sampled_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status ==
           R::DrawStatus::Success);
    for (const auto& pixel : integrated_fb)
        assert(pixel.colors[0] == (F::RawColor{64,128,191,255}));
    sampled_user[10] = (1u<<20)|(1u<<22);
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,sampled_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status ==
           R::DrawStatus::Success);
    for (const auto& pixel : integrated_fb)
        assert(pixel.colors[0] == (F::RawColor{32,64,96,128}));
    // Complete mip chain, with a differently colored level-one texel.
    std::vector<Word> mips(std::begin(texels),std::end(texels));
    mips.insert(mips.end(),{std::bit_cast<Word>(1.f),0,0,std::bit_cast<Word>(1.f)});
    const Gpu::RawBinding mip_bindings[] = {
        {{1,2,3,4},0,14,0,ResourceKind::ImageLow},
        {{5,6,7,8},0,14,4,ResourceKind::ImageHigh}};
    const Instruction mip_fs[] = {
        {Op::VImm,0,0,0,0},{Op::VImm,1,0,0,0},{Op::VImm,2,0,0,1},
        {Op::ImageLoad2D,0,0,0,15u|64u},{Op::Export,0,15,1,0x03020100u},{Op::Halt}};
    const R::FragmentStage mip_stage{mip_fs,image_desc,{},{},{},0,{},{mip_bindings,mips}};
    for(auto& pixel:integrated_fb)pixel.depth=std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,mip_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status ==
           R::DrawStatus::Success);
    for(const auto& pixel:integrated_fb)
        assert(pixel.colors[0]==(F::RawColor{255,0,0,255}));
    auto lz_code=std::vector<Instruction>(std::begin(sampled_fs),std::end(sampled_fs));
    lz_code[2].imm|=128u;
    auto lz_stage=sampled_stage;
    lz_stage.code=lz_code;
    lz_stage.resources={mip_bindings,mips};
    for(auto& pixel:integrated_fb)pixel.depth=std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,lz_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status ==
           R::DrawStatus::Success);
    for(const auto& pixel:integrated_fb)
        assert(pixel.colors[0]==(F::RawColor{32,64,96,128}));
    auto xor_merger = merger;
    auto& xor_target = xor_merger.targets[0];
    assert(F::SupportsGuestColorLogic(0x66, xor_target.format, xor_target.blend, false));
    xor_target.logic = true;
    xor_target.rop3 = 0x66;
    xor_target.write_mask = 0xb;
    auto xor_fb = integrated_fb;
    for (auto& pixel : xor_fb) {
        pixel.depth = std::bit_cast<Word>(1.f);
        pixel.colors[0] = {0x33, 0x55, 0xaa, 0xcc};
    }
    assert(R::ExecuteTessellatedTriangleDraw(plan, stage, lz_stage, draw_raster, xor_merger,
                                             xor_fb, backend, false)
               .status == R::DrawStatus::Success);
    for (const auto& pixel : xor_fb)
        assert(pixel.colors[0] == (F::RawColor{0x13, 0x15, 0xaa, 0x4c}));

    // Explicit fractional LOD combines the point-filtered level zero
    // texel with the red level-one texel, independent of host sampler.
    sampled_user[9]=256u<<12;
    sampled_user[10]=2u<<26;
    const Instruction lod_code[] = {
        {Op::VImm,0,0,0,std::bit_cast<Word>(0.75f)},
        {Op::VImm,1,0,0,std::bit_cast<Word>(0.5f)},
        {Op::VImm,2,0,0,std::bit_cast<Word>(0.5f)},
        {Op::ImageLoad2D,0,0,0,15u|16u|32768u|(8u<<8)},
        {Op::Export,0,15,1,0x03020100u},{Op::Halt}};
    const R::FragmentStage lod_stage{lod_code,sampled_user,{},{},{},0,{},{mip_bindings,mips}};
    for(auto& pixel:integrated_fb)pixel.depth=std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,lod_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status==
           R::DrawStatus::Success);
    for(const auto& pixel:integrated_fb)
        assert(pixel.colors[0]==(F::RawColor{159,64,96,255}));
    sampled_user[10] = (2u << 26) | 128u;
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan, stage, lod_stage, draw_raster, merger,
                                             integrated_fb, backend, false).status ==
           R::DrawStatus::Success);
    for (const auto& pixel : integrated_fb)
        assert(pixel.colors[0] == (F::RawColor{255, 0, 0, 255}));

    sampled_user[10] = (2u << 26) | (0x4000u - 128u);
    for (auto& pixel : integrated_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan, stage, lod_stage, draw_raster, merger,
                                             integrated_fb, backend, false).status ==
           R::DrawStatus::Success);
    auto zero_lod = std::to_array(lod_code);
    zero_lod[2].imm = 0;
    auto zero_lod_stage = lod_stage;
    zero_lod_stage.code = zero_lod;
    sampled_user[10] = 2u << 26;
    auto base_fb = integrated_fb;
    for (auto& pixel : base_fb)
        pixel.depth = std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan, stage, zero_lod_stage, draw_raster, merger,
                                             base_fb, backend, false).status ==
           R::DrawStatus::Success);
    for (std::size_t i = 0; i < base_fb.size(); ++i)
        assert(integrated_fb[i].colors[0] == base_fb[i].colors[0]);

    const auto check_filter = [&](Word lod_flags, bool linear_mag, float lod, float dx,
                                  Word lod_range, Word bias, bool expected_linear) {
        WorkgroupState group(4, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[9] = lod_range;
        user[10] = (linear_mag ? (1u << 20) : (1u << 22)) | bias;
        for (Word sgpr = 0; sgpr < user.size(); ++sgpr)
            wave.SetScalar(sgpr, user[sgpr]);
        for (Word lane = 0; lane < 4; ++lane) {
            wave.SetVector(0, lane, std::bit_cast<Word>(0.5f + ((lane & 1u) ? dx : 0.f)));
            wave.SetVector(1, lane, std::bit_cast<Word>(0.5f));
            wave.SetVector(2, lane, std::bit_cast<Word>(lod));
        }
        const Instruction code[] = {
            {Op::ImageLoad2D, 4, 0, 0, 15u | 16u | lod_flags | (8u << 8)},
            {Op::Export, 0, 15, 1, 0x07060504u},
            {Op::Halt},
        };
        const auto result = backend.Execute(group, code, 32, {image_bindings, texels});
        assert(result);
        const auto expected = expected_linear ? std::array{0.125f, 0.25f, 0.375f, 0.5f}
                                              : std::array{0.25f, 0.5f, 0.75f, 1.f};
        const auto expected_bits = std::bit_cast<std::array<Word, 4>>(expected);
        assert(R::ReadTarget(*result, 4, 0, 0)->values == expected_bits);
        auto snapshot = std::to_array(texels);
        RawBufferView views[] = {
            {{1, 2, 3, 4}, snapshot, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, snapshot, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) == Status::Halted);
        for (Word component = 0; component < 4; ++component)
            assert(wave.vgpr[4 + component][0] == expected_bits[component]);
    };
    constexpr Word explicit_lod = 32768u, implicit_lod = 65536u, level_zero = 128u;
    constexpr Word max_one = 256u << 12;
    check_filter(explicit_lod, false, -0.5f, 0, max_one, 0, false);
    check_filter(explicit_lod, false, 0.f, 0, max_one, 0, false);
    check_filter(explicit_lod, false, 0.5f, 0, max_one, 0, true);
    check_filter(explicit_lod, false, 0.5f, 0, max_one, 0x4000u - 128u, false);
    check_filter(explicit_lod, false, -0.5f, 0, max_one | 1u, 0, true);
    check_filter(explicit_lod, false, 0.5f, 0, 0, 0, false);
    check_filter(explicit_lod, true, 0.5f, 0, max_one, 0, false);
    check_filter(level_zero, true, 1.f, 0, 0, 0, true);
    check_filter(implicit_lod, false, 0.f, 0.25f, max_one, 0, false);
    check_filter(implicit_lod, false, 0.f, 0.75f, max_one, 0, true);

    sampled_user[10]=1u<<26;
    for(auto& pixel:integrated_fb)pixel.depth=std::bit_cast<Word>(1.f);
    assert(R::ExecuteTessellatedTriangleDraw(plan,stage,lod_stage,draw_raster,merger,
                                             integrated_fb,backend,false).status==
           R::DrawStatus::Success);
    for(const auto& pixel:integrated_fb)
        assert(pixel.colors[0]==(F::RawColor{255,0,0,255}));
    // Quad-local gradients of two texels/pixel select mip 1 exactly.
    std::vector<Word> gradient_texels{4,4};
    for(Word level=0;level<3;++level) {
        const Word dim=4u>>level;
        for(Word texel=0;texel<dim*dim;++texel)
            for(Word component=0;component<4;++component)
                gradient_texels.push_back(component==level||component==3?one:0u);
    }
    const Gpu::RawBinding gradient_bindings[]={
        {{1,2,3,4},0,86,0,ResourceKind::ImageLow},
        {{5,6,7,8},0,86,4,ResourceKind::ImageHigh}};
    WorkgroupState gradient_group(4,0);
    auto& gw=gradient_group.Waves()[0];
    sampled_user[9]=512u<<12;sampled_user[10]=1u<<26;
    for(Word s=0;s<sampled_user.size();++s)gw.SetScalar(s,sampled_user[s]);
    for(Word lane=0;lane<4;++lane) {
        gw.SetVector(0,lane,std::bit_cast<Word>((lane&1u)?0.5f:0.f));
        gw.SetVector(1,lane,std::bit_cast<Word>((lane&2u)?0.5f:0.f));
    }
    const Instruction gradient_code[]={
        {Op::ImageLoad2D,4,0,0,15u|16u|65536u|(8u<<8)},
        {Op::Export,0,15,0,0x07060504u},
        {Op::VImm,8,0,0,1},
        {Op::ImageLoad2D,8,8,0,131072u|15u},
        {Op::Export,1,15,1,0x0b0a0908u},{Op::Halt}};
    auto gradient_result=backend.Execute(gradient_group,gradient_code,32,
                                          {gradient_bindings,gradient_texels});
    assert(gradient_result);
    for(Word lane=0;lane<4;++lane) {
        assert(R::ReadTarget(*gradient_result,4,lane,0)->values==
               (std::array<Word,4>{0,one,0,one}));
        assert(R::ReadTarget(*gradient_result,4,lane,1)->values==
               (std::array<Word,4>{2,2,0,3}));
    }
    // CD selects the upper-left lane's explicit gradient tuple and shares
    // that gradient LOD. Other lanes may carry different explicit gradients.
    const auto check_coarse_gradient = [&](float upper_left_gradient, float other_gradient,
                                           const std::array<Word, 4>& expected) {
        WorkgroupState group(4, 0);
        auto& wave = group.Waves()[0];
        for (Word sgpr = 0; sgpr < sampled_user.size(); ++sgpr)
            wave.SetScalar(sgpr, sampled_user[sgpr]);
        for (Word lane = 0; lane < 4; ++lane) {
            const Word gradient = std::bit_cast<Word>(lane ? other_gradient : upper_left_gradient);
            wave.SetVector(0, lane, gradient);
            wave.SetVector(1, lane, 0);
            wave.SetVector(2, lane, 0);
            wave.SetVector(3, lane, gradient);
            wave.SetVector(4, lane, std::bit_cast<Word>(0.5f));
            wave.SetVector(5, lane, std::bit_cast<Word>(0.5f));
        }
        const Instruction code[] = {
            {Op::ImageLoad2D, 8, 0, 0,
             15u | 16u | ImageExplicitGradients | ImageCoarseGradients |
                 (8u << 8)},
            {Op::Export, 0, 15, 1, 0x0b0a0908u},
            {Op::Halt},
        };
        const auto result = backend.Execute(group, code, 32, {gradient_bindings, gradient_texels});
        assert(result);
        RawBufferView views[] = {
            {{1, 2, 3, 4}, gradient_texels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, gradient_texels, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) == Status::Halted);
        for (Word lane = 0; lane < 4; ++lane) {
            const auto target = R::ReadTarget(*result, 4, lane, 0);
            assert(target && target->values == expected);
            for (Word component = 0; component < 4; ++component)
                assert(wave.vgpr[8 + component][lane] == expected[component]);
        }
    };
    check_coarse_gradient(0.5f, 0.125f, std::array<Word, 4>{0, one, 0, one});
    check_coarse_gradient(0.125f, 0.5f, std::array<Word, 4>{one, 0, 0, one});
    const std::array<Word, 4> per_lane_clamp{
        std::bit_cast<Word>(0.f), std::bit_cast<Word>(2.f),
        std::bit_cast<Word>(2.f), std::bit_cast<Word>(2.f)};
    // The shared gradient LOD is 1; the trailing shader clamp independently
    // raises the other lanes to mip 2.
    {
        WorkgroupState group(4, 0);
        auto& wave = group.Waves()[0];
        for (Word sgpr = 0; sgpr < sampled_user.size(); ++sgpr)
            wave.SetScalar(sgpr, sampled_user[sgpr]);
        for (Word lane = 0; lane < 4; ++lane) {
            const Word gradient = std::bit_cast<Word>(lane ? 0.125f : 0.5f);
            wave.SetVector(0, lane, gradient);
            wave.SetVector(1, lane, 0);
            wave.SetVector(2, lane, 0);
            wave.SetVector(3, lane, gradient);
            wave.SetVector(4, lane, std::bit_cast<Word>(0.5f));
            wave.SetVector(5, lane, std::bit_cast<Word>(0.5f));
            wave.SetVector(6, lane, per_lane_clamp[lane]);
        }
        const Instruction code[] = {
            {Op::ImageLoad2D, 8, 0, 0,
             15u | 16u | ImageExplicitGradients | ImageCoarseGradients |
                 ImageShaderLodClamp | (8u << 8)},
            {Op::Export, 0, 15, 1, 0x0b0a0908u},
            {Op::Halt},
        };
        const auto result = backend.Execute(group, code, 32, {gradient_bindings, gradient_texels});
        assert(result);
        RawBufferView views[] = {
            {{1, 2, 3, 4}, gradient_texels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, gradient_texels, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) == Status::Halted);
        for (Word lane = 0; lane < 4; ++lane) {
            const std::array<Word, 4> expected = lane == 0
                                                    ? std::array<Word, 4>{0, one, 0, one}
                                                    : std::array<Word, 4>{0, 0, one, one};
            const auto target = R::ReadTarget(*result, 4, lane, 0);
            assert(target && target->values == expected);
            for (Word component = 0; component < 4; ++component)
                assert(wave.vgpr[8 + component][lane] == expected[component]);
        }
    }
    const auto check_explicit_gradient = [&](std::span<const Word> data, Word kind,
                                             std::span<const Word> vaddr,
                                             std::optional<std::array<Word, 4>> expected) {
        const auto count = static_cast<Word>(data.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        const Instruction code[] = {
            {Op::ImageLoad2D, 10, 0, 0,
             15u | 16u | ImageExplicitGradients | (8u << 8) | (kind == 1 ? 262144u : 0u)},
            {Op::Export, 0, 15, 1, 0x0d0c0b0au},
            {Op::Halt},
        };
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word sgpr = 0; sgpr < sampled_user.size(); ++sgpr)
            wave.SetScalar(sgpr, sampled_user[sgpr]);
        for (Word reg = 0; reg < vaddr.size(); ++reg)
            wave.SetVector(reg, 0, vaddr[reg]);
        const auto result = backend.Execute(group, code, 32, {bindings, data});
        assert(result.has_value() == expected.has_value());
        if (expected)
            assert(R::ReadTarget(*result, 1, 0, 0)->values == *expected);
    };
    constexpr Word negative_half = 0xbf000000u;
    const Word horizontal[] = {negative_half, 0, 0, 0, 0, 0};
    const Word vertical[] = {0, 0, 0, half, 0, 0};
    const Word nan_gradient[] = {0, 0, 0, 0x7fc00000u, 0, 0};
    const std::array<Word, 4> green{0, one, 0, one}, blue{0, 0, one, one};
    check_explicit_gradient(gradient_texels, 0, horizontal, green);
    check_explicit_gradient(gradient_texels, 0, vertical, green);
    check_explicit_gradient(gradient_texels, 0, nan_gradient, std::nullopt);
    check_explicit_gradient(gradient_texels, 0, std::span{vertical}.first(5), std::nullopt);

    std::vector<Word> gradient_layers{0x80000002u, 1, 2, 1};
    const std::array<Word, 4> red{one, 0, 0, one};
    for (Word texel = 0; texel < 4; ++texel)
        gradient_layers.insert(gradient_layers.end(), red.begin(), red.end());
    gradient_layers.insert(gradient_layers.end(), green.begin(), green.end());
    gradient_layers.insert(gradient_layers.end(), blue.begin(), blue.end());
    const Word layer_vaddr[] = {one, 0, 0, 0, 0, 0, one};
    check_explicit_gradient(gradient_layers, 1, layer_vaddr, blue);
    gradient_layers[3] = 2;
    gradient_layers.resize(gradient_layers.size() - green.size());
    std::copy(blue.begin(), blue.end(), gradient_layers.end() - blue.size());
    const Word volume_vaddr[] = {0, 0, 0, 0, 0, one, 0, 0, half};
    check_explicit_gradient(gradient_layers, 2, volume_vaddr, blue);
    const Word volume_magnify[] = {0, 0, 0, 0, 0, 0, 0, 0, half};
    check_explicit_gradient(gradient_layers, 2, volume_magnify, red);
    const Word large_gradient[] = {two, 0, 0, 0, 0, 0};
    check_explicit_gradient(gradient_texels, 0, large_gradient, blue);

    const auto check_shader_bias = [&](Word sampler_bias, Word mip_filter, bool valid_bias,
                                       Word max_lod = 512) {
        WorkgroupState group(4, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[9] = max_lod << 12;
        user[10] = (mip_filter << 26) | sampler_bias;
        for (Word sgpr = 0; sgpr < user.size(); ++sgpr)
            wave.SetScalar(sgpr, user[sgpr]);
        const Word biases[] = {0xbf800000u, 0u, one, valid_bias ? 0u : 0x7fc00000u};
        for (Word lane = 0; lane < 4; ++lane) {
            wave.SetVector(0, lane, biases[lane]);
            wave.SetVector(1, lane, (lane & 1u) ? half : 0u);
            wave.SetVector(2, lane, (lane & 2u) ? half : 0u);
        }
        const Instruction code[] = {
            {Op::ImageLoad2D, 4, 0, 0, 15u | 16u | 65536u | ImageShaderLodBias | (8u << 8)},
            {Op::Export, 0, 15, 1, 0x07060504u},
            {Op::Halt},
        };
        return backend.Execute(group, code, 32, {gradient_bindings, gradient_texels});
    };
    const auto biased_mips = check_shader_bias(0, 1, true);
    assert(biased_mips);
    const std::array mip_colors{red, green, blue, green};
    for (Word lane = 0; lane < 4; ++lane)
        assert(R::ReadTarget(*biased_mips, 4, lane, 0)->values == mip_colors[lane]);
    const auto blended_biases = check_shader_bias(128, 2, true);
    assert(blended_biases);
    assert(R::ReadTarget(*blended_biases, 4, 0, 0)->values == (std::array{half, half, 0u, one}));
    assert(R::ReadTarget(*blended_biases, 4, 1, 0)->values == (std::array{0u, half, half, one}));
    assert(R::ReadTarget(*blended_biases, 4, 2, 0)->values == blue);
    const auto clamped_biases = check_shader_bias(128, 1, true, 256);
    assert(clamped_biases && R::ReadTarget(*clamped_biases, 4, 2, 0)->values == green);
    assert(!check_shader_bias(0, 1, false));

    const auto check_texel_offset = [&](std::span<const Word> pixels, Word flags,
                                       std::span<const Word> vaddr, Word sampler_flags,
                                       std::optional<std::array<Word, 4>> expected,
                                       Word address_modes = 0) {
        const auto count = static_cast<Word>(pixels.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[8] = address_modes;
        user[9] = 512u << 12;
        user[10] = sampler_flags;
        for (Word sgpr = 0; sgpr < user.size(); ++sgpr)
            wave.SetScalar(sgpr, user[sgpr]);
        for (Word reg = 0; reg < vaddr.size(); ++reg)
            wave.SetVector(reg, 0, vaddr[reg]);
        const Instruction code[] = {
            {Op::ImageLoad2D, 12, 0, 0, 15u | 16u | ImageTexelOffset | flags | (8u << 8)},
            {Op::Export, 0, 15, 1, 0x0f0e0d0cu},
            {Op::Halt},
        };
        const auto result = backend.Execute(group, code, 32, {bindings, pixels});
        assert(result.has_value() == expected.has_value());
        if (expected)
            assert(R::ReadTarget(*result, 1, 0, 0)->values == *expected);
    };
    constexpr Word quarter = 0x3e800000u, eighth = 0x3e000000u;
    const std::array<Word, 4> white{one, one, one, one};
    std::vector<Word> offset_pixels{2, 2};
    for (const auto& color : {red, green, blue, white})
        offset_pixels.insert(offset_pixels.end(), color.begin(), color.end());
    const Word positive_x[] = {0xc0c0c001u, quarter, quarter};
    const Word negative_y[] = {0x3f00, quarter, quarter};
    const Word extreme_xy[] = {0x1f20, quarter, quarter};
    check_texel_offset(offset_pixels, level_zero, positive_x, 0, green);
    check_texel_offset(offset_pixels, level_zero, negative_y, 0, blue);
    check_texel_offset(offset_pixels, level_zero, negative_y, 0, red, 2u << 3);
    check_texel_offset(offset_pixels, level_zero, extreme_xy, 0, blue);
    const Word linear_x[] = {1, half, quarter};
    check_texel_offset(offset_pixels, level_zero, linear_x, (1u << 20) | (1u << 22),
                       std::array{half, half, 0u, one});
    check_texel_offset(offset_pixels, level_zero, std::span{positive_x}.first(2), 0, std::nullopt);

    offset_pixels = {4, 1};
    for (const auto& color : {red, green, blue, white, green, blue, white})
        offset_pixels.insert(offset_pixels.end(), color.begin(), color.end());
    const Word mip_offset[] = {1, eighth, half, half};
    check_texel_offset(offset_pixels, explicit_lod, mip_offset, 2u << 26,
                       std::array{0u, half, half, one});
    const Word gradient_offset[] = {1, half, 0, 0, 0, eighth, half};
    check_texel_offset(offset_pixels, ImageExplicitGradients, gradient_offset, 1u << 26, blue);

    offset_pixels = {0x80000001u, 1, 2, 1};
    for (const auto& color : {red, green})
        offset_pixels.insert(offset_pixels.end(), color.begin(), color.end());
    const Word positive_z[] = {1u << 16, half, half, quarter};
    check_texel_offset(offset_pixels, level_zero | 262144u, positive_z, 0, red);
    offset_pixels[3] = 2;
    check_texel_offset(offset_pixels, level_zero, positive_z, 0, green);
    offset_pixels[2] = 6;
    offset_pixels[3] = 3;
    offset_pixels.resize(4 + 6 * 4, 0);
    check_texel_offset(offset_pixels, level_zero, positive_z, 0, std::nullopt);

    // Array layers remain constant across mips; volume depth shrinks.
    // Test integer loads, layer selection, dimension query, and Z interpolation.
    const auto check_extended = [&](Word kind) {
        std::vector<Word> pixels{0x80000002u,2,2,kind};
        const Word red[]={one,0,0,one},green[]={0,one,0,one},blue[]={0,0,one,one};
        for(Word layer=0;layer<2;++layer)
            for(Word i=0;i<4;++i) {
                const auto* color=layer?green:red;
                pixels.insert(pixels.end(),color,color+4);
            }
        pixels.insert(pixels.end(),blue,blue+4);
        if(kind==1) pixels.insert(pixels.end(),green,green+4);
        const Gpu::RawBinding bindings[]={
            {{1,2,3,4},0,static_cast<Word>(pixels.size()),0,ResourceKind::ImageLow},
            {{5,6,7,8},0,static_cast<Word>(pixels.size()),4,ResourceKind::ImageHigh}};
        const Word flags=kind==1?262144u:0u;
        WorkgroupState group(1,0);
        auto& w=group.Waves()[0];
        auto user=sampled_user;
        user[9]=256u<<12;
        user[10]=(1u<<20)|(1u<<22);
        for(Word i=0;i<user.size();++i)w.SetScalar(i,user[i]);
        const Instruction code[]={
            {Op::VImm,0,0,0,1},{Op::VImm,1,0,0,0},{Op::VImm,2,0,0,1},
            {Op::ImageLoad2D,4,0,0,flags|15u},{Op::Export,0,15,0,0x07060504u},
            {Op::VImm,0,0,0,1},{Op::ImageLoad2D,4,0,0,flags|131072u|15u},
            {Op::Export,1,15,0,0x07060504u},
            {Op::VImm,0,0,0,std::bit_cast<Word>(0.5f)},
            {Op::VImm,1,0,0,std::bit_cast<Word>(0.5f)},
            {Op::VImm,2,0,0,std::bit_cast<Word>(kind==1?1.f:0.5f)},
            {Op::ImageLoad2D,4,0,0,flags|15u|16u|128u|(8u<<8)},
            {Op::Export,2,15,1,0x07060504u},{Op::Halt}};
        const auto result=backend.Execute(group,code,32,{bindings,pixels});
        assert(result);
        assert(R::ReadTarget(*result,1,0,0)->values==(std::array<Word,4>{0,one,0,one}));
        assert(R::ReadTarget(*result,1,0,1)->values==
               (std::array<Word,4>{1,1,kind==1?2u:1u,2}));
        const Word half_bits=std::bit_cast<Word>(0.5f);
        assert(R::ReadTarget(*result,1,0,2)->values==
               (kind==1?std::array<Word,4>{0,one,0,one}:
                         std::array<Word,4>{half_bits,half_bits,0,one}));
    };
    check_extended(1);
    check_extended(2);

    const auto check_border = [&](bool layered, bool admitted, Word type, bool linear, Word axis,
                                  std::array<float, 3> uvw,
                                  std::optional<std::array<Word, 4>> expected) {
        const Word width = 1u | (admitted ? ImageSnapshotFixedBorder : 0u);
        std::vector<Word> pixels = layered ? std::vector<Word>{width | 0x80000000u, 1, 2, 1}
                                           : std::vector<Word>{width, 1};
        pixels.insert(pixels.end(), red.begin(), red.end());
        if (layered)
            pixels.insert(pixels.end(), green.begin(), green.end());
        const auto count = static_cast<Word>(pixels.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        auto user = sampled_user;
        user[8] = 6u << (axis * 3u);
        user[10] = linear ? (1u << 20) | (1u << 22) : 0;
        user[11] = type << 30u;
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word sgpr = 0; sgpr < user.size(); ++sgpr)
            wave.SetScalar(sgpr, user[sgpr]);
        for (Word reg = 0; reg < uvw.size(); ++reg)
            wave.SetVector(reg, 0, std::bit_cast<Word>(uvw[reg]));
        const Instruction code[] = {
            {Op::ImageLoad2D, 4, 0, 0, 15u | 16u | level_zero | (8u << 8) |
                                           (layered ? 262144u : 0u)},
            {Op::Export, 0, 15, 1, 0x07060504u},
            {Op::Halt},
        };
        const auto result = backend.Execute(group, code, 32, {bindings, pixels});
        assert(result.has_value() == expected.has_value());
        RawBufferView views[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) ==
               (expected ? Status::Halted : Status::InvalidProgram));
        if (expected) {
            assert(R::ReadTarget(*result, 1, 0, 0)->values == *expected);
            for (Word component = 0; component < 4; ++component)
                assert(wave.vgpr[4 + component][0] == (*expected)[component]);
        }
    };
    check_border(false, true, 0, false, 0, {-0.25f, 0.5f, 0}, std::array<Word, 4>{});
    check_border(false, true, 0, false, 0, {0, 0.5f, 0}, red);
    check_border(false, true, 1, false, 0, {1, 0.5f, 0}, std::array{0u, 0u, 0u, one});
    check_border(false, true, 2, false, 1, {0.5f, 1.25f, 0}, white);
    check_border(false, true, 0, true, 0, {0, 0.5f, 0}, std::array{half, 0u, 0u, half});
    check_border(false, true, 1, true, 1, {0.5f, 1, 0}, std::array{half, 0u, 0u, one});
    check_border(false, true, 2, true, 0, {1, 0.5f, 0}, std::array{one, half, half, one});
    check_border(true, true, 2, true, 0, {0, 0.5f, 1}, std::array{half, one, half, one});
    check_border(false, true, 3, false, 0, {1, 0.5f, 0}, std::nullopt);
    check_border(false, false, 2, false, 0, {1, 0.5f, 0}, std::nullopt);

    const auto check_gather = [&](bool layered, bool offset, std::array<Word, 4> expected) {
        const Word flags = ImageSnapshotFixedBorder | (layered ? 0x80000000u : 0u);
        std::vector<Word> pixels = layered ? std::vector<Word>{flags | 2u, 2, 2, 1}
                                           : std::vector<Word>{flags | 2u, 2};
        if (layered)
            pixels.resize(pixels.size() + 16);
        for (const Word value : {2u, 11u, 23u, 37u}) {
            pixels.insert(pixels.end(), {one, value, 0, one});
        }
        const auto count = static_cast<Word>(pixels.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[8] = 2u | (6u << 3);
        user[10] = 0;
        user[11] = 2u << 30;
        for (Word sgpr = 0; sgpr < user.size(); ++sgpr)
            wave.SetScalar(sgpr, user[sgpr]);
        if (offset)
            wave.SetVector(0, 0, 63u << 8);
        wave.SetVector(Word(offset), 0, half);
        wave.SetVector(Word(offset) + 1, 0, half);
        if (layered)
            wave.SetVector(Word(offset) + 2, 0, one);
        const Instruction code[] = {
            {Op::ImageLoad2D, 0, 0, 0, 2u | 16u | level_zero | (8u << 8) | ImageGather |
                                           (offset ? ImageTexelOffset : 0u) | (layered ? 262144u : 0u)},
            {Op::Export, 0, 15, 1, 0x03020100u},
            {Op::Halt},
        };
        const auto result = backend.Execute(group, code, 32, {bindings, pixels});
        assert(result && R::ReadTarget(*result, 1, 0, 0)->values == expected);
        RawBufferView views[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) == Status::Halted);
        for (Word reg = 0; reg < expected.size(); ++reg)
            assert(wave.vgpr[reg][0] == expected[reg]);
    };
    check_gather(false, false, {23, 37, 11, 2});
    check_gather(true, false, {23, 37, 11, 2});
    check_gather(true, true, {2, 11, one, one});

    // Shadow sampling must compare each tap before filtering, not compare
    // the filtered depth. Use unequal values, exact binary fractions and
    // both sampler filter choices so either incorrect order is observable.
    struct ShadowCase {
        Word function;
        Word flags;
        Word dmask;
        bool layered;
        bool linear;
        bool marked_depth;
        Word reference;
        Word lod;
        std::array<Word, 4> coordinates;
        std::optional<std::array<Word, 4>> expected;
        Status failure = Status::UndefinedInput;
    };
    const auto check_shadow = [&](const ShadowCase& test) {
        const Word quarter = std::bit_cast<Word>(0.25f);
        const Word three_quarters = std::bit_cast<Word>(0.75f);
        const Word header_flags = ImageSnapshotFixedBorder |
                                  (test.marked_depth ? ImageSnapshotDepth : 0u) |
                                  (test.layered ? ImageSnapshotLayout::Extended : 0u);
        std::vector<Word> pixels{header_flags | 2u, 2};
        if (test.layered)
            pixels.insert(pixels.end(), {2, 1});
        const auto append_pixel = [&](Word depth) {
            pixels.insert(pixels.end(), {depth, 0, 0, one});
        };
        if (test.layered)
            for (Word i = 0; i < 4; ++i)
                append_pixel(0);
        for (Word value : {quarter, half, three_quarters, one})
            append_pixel(value);
        // Level one has a different value in each layer.
        if (test.layered)
            append_pixel(one);
        append_pixel(quarter);
        const Word count = static_cast<Word>(pixels.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[8] = 2u | (6u << 3) | (test.function << 12);
        user[9] = 256u << 12;
        user[10] = (test.linear ? (1u << 20) | (1u << 22) : 0u) |
                   ((test.flags & 32768u) ? (1u << 26) : 0u);
        user[11] = 2u << 30;
        for (Word sgpr = 0; sgpr < user.size(); ++sgpr)
            wave.SetScalar(sgpr, user[sgpr]);

        Word reg = 0;
        if (test.flags & ImageTexelOffset)
            wave.SetVector(reg++, 0, 63u << 8);
        if (test.flags & ImageShaderLodBias)
            wave.SetVector(reg++, 0, 0);
        wave.SetVector(reg++, 0, test.reference);
        if (test.flags & ImageExplicitGradients) {
            wave.SetVector(reg++, 0, half);
            wave.SetVector(reg++, 0, 0);
            wave.SetVector(reg++, 0, 0);
            wave.SetVector(reg++, 0, half);
        }
        wave.SetVector(reg++, 0, test.coordinates[0]);
        wave.SetVector(reg++, 0, test.coordinates[1]);
        if (test.layered)
            wave.SetVector(reg++, 0, test.coordinates[2]);
        if (test.flags & 32768u)
            wave.SetVector(reg++, 0, test.lod);

        // A sentinel destination must survive a rejected instruction,
        // and the exported registers overlap the input address tuple.
        constexpr Word sentinel = 0xdeadbeefu;
        for (Word i = 0; i < 4; ++i)
            wave.SetVector(16 + i, 0, sentinel);
        const Word dest_count = (test.flags & ImageGather) ? 4u : std::popcount(test.dmask);
        const Word export_mask = (1u << dest_count) - 1;
        const Instruction code[] = {
            {Op::ImageLoad2D, 16, 0, 0, test.dmask | 16u | ImageDepthCompare |
                                           test.flags | (8u << 8) |
                                           (test.layered ? ImageArrayView : 0u)},
            {Op::Export, 0, export_mask, 1, 0x13121110u},
            {Op::Halt},
        };
        const auto original = pixels;
        const auto result = backend.Execute(group, code, 32, {bindings, pixels});
        RawBufferView views[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageHigh},
        };
        assert(result.has_value() == test.expected.has_value());
        assert(group.Run(code, 32, std::span{views}) ==
               (test.expected ? Status::Halted : test.failure));
        assert(pixels == original);
        if (!test.expected) {
            for (Word i = 0; i < 4; ++i)
                assert(wave.vgpr[16 + i][0] == sentinel);
            return;
        }
        const auto target = R::ReadTarget(*result, 1, 0, 0);
        assert(target);
        for (Word i = 0; i < dest_count; ++i) {
            assert(target->values[i] == (*test.expected)[i]);
            assert(wave.vgpr[16 + i][0] == (*test.expected)[i]);
        }
        for (Word i = dest_count; i < 4; ++i)
            assert(wave.vgpr[16 + i][0] == sentinel);
    };
    {
        const Word quarter = std::bit_cast<Word>(0.25f);
        const Word three_quarters = std::bit_cast<Word>(0.75f);
        constexpr Word lz = 128u;
        constexpr Word lod = 32768u;
        constexpr Word gather = ImageGather;
        const std::array<Word, 4> center{half, half, one, 0};
        const std::array<Word, 4> first{quarter, quarter, one, 0};
        // Reference = 0.5, four taps = 0.25, 0.5, 0.75, 1.
        const std::array<Word, 8> pcf{
            0u, half, quarter, three_quarters, quarter, three_quarters, half, one};
        const std::array<std::array<Word, 4>, 8> gathered{{
            {0, 0, 0, 0}, {one, one, 0, 0}, {0, 0, one, 0},
            {one, one, one, 0}, {0, 0, 0, one}, {one, one, 0, one},
            {0, 0, one, one}, {one, one, one, one},
        }};
        for (Word fn = 0; fn < 8; ++fn) {
            check_shadow({fn, lz, 15, false, true, true, half, 0, center,
                          std::array{pcf[fn], pcf[fn], pcf[fn], one}});
            check_shadow({fn, lz | gather, 1, false, false, true, half, 0, center,
                          gathered[fn]});
            check_shadow({fn, lz | gather, 1, true, false, true, half, 0, center,
                          gathered[fn]});
            const Word point = gathered[fn][3];
            check_shadow({fn, lz, 5, false, false, true, half, 0, first,
                          std::array{point, point, 0u, 0u}});
        }
        // Mip 1 and layer 1 contain 0.25, so reference 0.5 is not less.
        check_shadow({1, lod, 1, true, false, true, half, one, center,
                      std::array<Word, 4>{}});
        // Negative packed Y offset: first two taps come from the first row,
        // remaining taps are substituted with the white border depth.
        check_shadow({1, lz | gather | ImageTexelOffset, 1, true, false, true,
                      half, 0, center, std::array{0u, 0u, one, one}});
        // Explicit gradients preserve the operand position after the dref.
        check_shadow({1, ImageExplicitGradients, 1, false, true, true,
                      half, 0, center, std::array{half, 0u, 0u, 0u}});
        // Invalid reference and a missing depth marker are rejected without
        // writing a destination register or modifying the source snapshot.
        for (Word invalid : {0x7fc00000u, 0x7f800000u, 0xbf800000u, 0x40000000u}) {
            check_shadow({1, lz, 1, false, false, true, invalid, 0, first, std::nullopt});
        }
        check_shadow({1, lz, 1, false, false, false, half, 0, first, std::nullopt,
                      Status::MemoryFault});
        // Signed zero compares equal to zero, not below it.
        check_shadow({2, lz, 1, false, false, true, 0x80000000u, 0, first,
                      std::array<Word, 4>{}});
    }

    // 1D snapshots carry an explicit kind, not a synthetic Y coordinate.
    // Each lane tests a distinct X and array layer; there must be no
    // dependency on an unused Y or array-layer derivative.
    struct LineCase {
        bool array;
        Word flags;
        Word sampler0;
        Word sampler1;
        Word sampler2;
        Word x;
        Word layer;
        Word mip_or_lod;
        Word expected;
        bool linear = false;
    };
    const auto check_line = [&](const LineCase& test) {
        constexpr Word quarter = 0x3e800000u;
        constexpr Word three_quarters = 0x3f400000u;
        const Word layers = test.array ? 2u : 1u;
        const auto kind = test.array ? ImageSnapshotLayout::Kind::Array1D
                                     : ImageSnapshotLayout::Kind::Image1D;
        const auto layout = ImageSnapshotLayout::Create(4, 1, layers, kind, 3);
        assert(layout);
        const auto header = layout->Header();
        std::vector<Word> pixels(layout->words);
        std::ranges::copy(header, pixels.begin());
        pixels[0] |= ImageSnapshotFixedBorder;
        constexpr std::array<Word, 4> colors{0, quarter, half, one};
        constexpr std::array<Word, 4> other{one, half, quarter, 0};
        for (Word mip = 0; mip < layout->levels; ++mip) {
            for (Word layer = 0; layer < layers; ++layer) {
                for (Word x = 0; x < layout->Width(mip); ++x) {
                    const Word at = *layout->Texel(mip, x, 0, layer);
                    pixels[at] = mip == 0 ? (layer ? other[x] : colors[x])
                                          : mip == 1 ? (layer ? one : three_quarters)
                                                     : (layer ? half : quarter);
                    pixels[at + 3] = one;
                }
            }
        }
        const Word count = static_cast<Word>(pixels.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[8] = test.sampler0;
        user[9] = test.sampler1;
        user[10] = test.sampler2 | (test.linear ? (1u << 20) | (1u << 22) : 0u);
        user[11] = 2u << 30;
        for (Word i = 0; i < user.size(); ++i)
            wave.SetScalar(i, user[i]);
        Word at = 0;
        if (test.flags & ImageTexelOffset)
            wave.SetVector(at++, 0, 1u | (23u << 8));
        if (test.flags & ImageExplicitGradients) {
            wave.SetVector(at++, 0, half);
            wave.SetVector(at++, 0, quarter);
        }
        wave.SetVector(at++, 0, test.x);
        if (test.array)
            wave.SetVector(at++, 0, test.layer);
        if (test.flags & (64u | 32768u))
            wave.SetVector(at++, 0, test.mip_or_lod);
        // The source register immediately after the real address is undefined.
        // A 2D or 3D operand-count assumption would reject this wave.
        const Word flags = test.flags | (test.array ? ImageArrayView : 0u) | 1u |
                           ((test.flags & 16u) ? (8u << 8) : 0u);
        const Instruction code[] = {
            {Op::ImageLoad2D, 8, 0, 0, flags},
            {Op::Export, 0, 15, 1, 0x08080808u},
            {Op::Halt},
        };
        const auto result = backend.Execute(group, code, 32, {bindings, pixels});
        assert(result && R::ReadTarget(*result, 1, 0, 0)->values[0] == test.expected);
        RawBufferView views[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) == Status::Halted);
        assert(wave.vgpr[8][0] == test.expected);
    };
    {
        constexpr Word quarter = 0x3e800000u;
        constexpr Word three_quarters = 0x3f400000u;
        constexpr Word three_eighths = 0x3ec00000u;
        constexpr Word seven_eighths = 0x3f600000u;
        constexpr Word lz = 16u | 128u;
        constexpr Word explicit_lod = 16u | 32768u;
        constexpr Word explicit_mip = 64u;
        constexpr Word point_mip = 1u << 26;
        constexpr Word max_lod = 512u << 12;
        for (bool array : {false, true}) {
            const Word layer = array ? one : 0u;
            check_line({array, 0, 0, 0, 0, 2, array ? 1u : 0u, 0,
                        array ? quarter : half});
            check_line({array, explicit_mip, 0, 0, 0, 0, array ? 1u : 0u, 1,
                        array ? one : three_quarters});
            check_line({array, lz, 2, 0, 0, half, layer, 0, array ? quarter : half});
            check_line({array, lz, 2, 0, 0, half, layer, 0, three_eighths, true});
            check_line({array, lz | ImageTexelOffset, 2, 0, 0, quarter, layer, 0,
                        array ? quarter : half});
            check_line({array, explicit_lod, 2, max_lod, point_mip, half, layer, one,
                        array ? one : three_quarters});
            check_line({array, explicit_lod, 2, max_lod, point_mip, half, layer, 0x40000000u,
                        array ? half : quarter});
            check_line({array, 16u | ImageExplicitGradients, 2, max_lod, point_mip,
                        half, layer, 0, array ? one : three_quarters});
            check_line({array, 131072u, 0, 0, 0, 1, 0, 0, 2});
        }
        // Repeat, mirror, clamp-to-edge and border use only the horizontal mode.
        check_line({false, lz, 0, 0, 0, 0x3fa00000u, 0, 0, quarter});
        check_line({false, lz, 1, 0, 0, 0x3fa00000u, 0, 0, half});
        check_line({false, lz, 2, 0, 0, 0xbf000000u, 0, 0, 0});
        check_line({false, lz, 6, 0, 0, 0xbf000000u, 0, 0, one});
        // Filtering against the white border and across the last texel.
        check_line({false, lz, 6, 0, 0, 0, 0, 0, half, true});
        check_line({false, lz, 2, 0, 0, seven_eighths, 0, 0, one, true});
        // Unnormalized point sampling is valid for a non-array 1D view.
        check_line({false, lz | 32u, 2u | (1u << 15), 0, 0,
                    0x40200000u, 0, 0, half});
    }

    // Integer image words are not floating-point values even when their
    // bit pattern looks like infinity, NaN, a denormal or negative zero.
    // Preserve them through point sampling, gather, loads and swizzled
    // border substitution, and reject any request to interpolate them.
    struct IntegerImageCase {
        Word flags;
        Word sampler0;
        Word sampler1;
        Word sampler2;
        Word dmask;
        Word x;
        Word y;
        Word layer;
        Word mip;
        bool array;
        bool integer_marker;
        std::optional<std::array<Word, 4>> expected;
        Status failure = Status::InvalidProgram;
    };
    const auto check_integer_image = [&](const IntegerImageCase& test) {
        const Word header = 2u | ImageSnapshotFixedBorder |
                            (test.integer_marker ? ImageSnapshotInteger : 0u) |
                            (test.array ? ImageSnapshotLayout::Extended : 0u);
        std::vector<Word> pixels{header, 2};
        if (test.array)
            pixels.insert(pixels.end(), {2, 1});
        constexpr std::array<std::array<Word, 4>, 4> values{{
            {0x7fc12345u, 0xffffffffu, 0x00000001u, 0x80000000u},
            {0x7f800000u, 0x80000001u, 0xdeadbeefu, 0u},
            {0x00000001u, 0x80000000u, 0x7fffffffu, 1u},
            {0xff800000u, 0u, 0x12345678u, 0x7f812345u},
        }};
        if (test.array)
            for (Word i = 0; i < 4; ++i)
                pixels.insert(pixels.end(), {11, 22, 33, 44});
        for (const auto& value : values)
            pixels.insert(pixels.end(), value.begin(), value.end());
        if (test.array)
            pixels.insert(pixels.end(), {0, 1, 2, 3});
        pixels.insert(pixels.end(), {0x01234567u, 0xfedcba98u, 0x80000000u, 1});
        const Word count = static_cast<Word>(pixels.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[8] = test.sampler0;
        user[9] = test.sampler1;
        user[10] = test.sampler2;
        user[11] = 2u << 30;
        for (Word i = 0; i < user.size(); ++i)
            wave.SetScalar(i, user[i]);
        Word at = 0;
        if (test.flags & ImageTexelOffset)
            wave.SetVector(at++, 0, 63u << 8);
        wave.SetVector(at++, 0, test.x);
        wave.SetVector(at++, 0, test.y);
        if (test.array)
            wave.SetVector(at++, 0, test.layer);
        if (test.flags & (64u | 32768u))
            wave.SetVector(at++, 0, test.mip);
        constexpr Word sentinel = 0xccccccccu;
        for (Word reg = 8; reg < 12; ++reg)
            wave.SetVector(reg, 0, sentinel);
        const Word outputs = (test.flags & ImageGather) ? 4u : std::popcount(test.dmask);
        const Instruction code[] = {
            {Op::ImageLoad2D, 8, 0, 0,
             test.flags | test.dmask | (test.array ? ImageArrayView : 0u) |
             ((test.flags & 16u) ? (8u << 8) : 0u)},
            {Op::Export, 0, (1u << outputs) - 1, 1, 0x0b0a0908u},
            {Op::Halt},
        };
        const auto original = pixels;
        const auto result = backend.Execute(group, code, 32, {bindings, pixels});
        assert(result.has_value() == test.expected.has_value());
        RawBufferView views[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) ==
               (test.expected ? Status::Halted : test.failure));
        assert(pixels == original);
        if (test.expected) {
            const auto target = R::ReadTarget(*result, 1, 0, 0);
            assert(target);
            for (Word reg = 0; reg < outputs; ++reg) {
                assert(target->values[reg] == (*test.expected)[reg]);
                assert(wave.vgpr[8 + reg][0] == (*test.expected)[reg]);
            }
        }
        for (Word reg = test.expected ? outputs : 0; reg < 4; ++reg)
            assert(wave.vgpr[8 + reg][0] == sentinel);
    };
    {
        constexpr Word quarter = 0x3e800000u;
        constexpr Word lz = 16u | 128u;
        constexpr Word lod = 16u | 32768u;
        constexpr Word gather = lz | ImageGather;
        constexpr Word point_mip = 1u << 26;
        constexpr Word max_lod = 256u << 12;
        constexpr Word clamp = 2u | (2u << 3);
        constexpr std::array<Word, 4> first{0x7fc12345u, 0xffffffffu, 1u, 0x80000000u};
        constexpr std::array<Word, 4> last{0xff800000u, 0, 0x12345678u, 0x7f812345u};
        constexpr std::array<Word, 4> mip{0x01234567u, 0xfedcba98u, 0x80000000u, 1};
        for (bool array : {false, true}) {
            const Word layer = array ? one : 0u;
            const Word raw_layer = array ? 1u : 0u;
            check_integer_image({0, 0, 0, 0, 15, 0, 0, raw_layer, 0, array, true, first});
            check_integer_image({0, 0, 0, 0, 15, 1, 1, raw_layer, 0, array, true, last});
            check_integer_image({64u, 0, 0, 0, 15, 0, 0, raw_layer, 1, array, true, mip});
            check_integer_image({lz, clamp, 0, 0, 15, quarter, quarter, layer, 0,
                                 array, true, first});
            check_integer_image({lz, clamp, 0, 0, 10, quarter, quarter, layer, 0,
                                 array, true, std::array{0xffffffffu, 0x80000000u, 0u, 0u}});
            check_integer_image({lod, clamp, max_lod, point_mip, 15, half, half, layer, one,
                                 array, true, mip});
            check_integer_image({gather, clamp, 0, 0, 1, half, half, layer, 0, array, true,
                                 std::array{1u, 0xff800000u, 0x7f800000u, 0x7fc12345u}});
            check_integer_image({gather, clamp, 0, 0, 2, half, half, layer, 0, array, true,
                                 std::array{0x80000000u, 0u, 0x80000001u, 0xffffffffu}});
            check_integer_image({lz, clamp, 0, 1u << 20, 15, half, half, layer, 0,
                                 array, true, std::nullopt});
            check_integer_image({lz, clamp, 0, 1u << 22, 15, half, half, layer, 0,
                                 array, true, std::nullopt});
            check_integer_image({lod, clamp, max_lod, 2u << 26, 15, half, half, layer, half,
                                 array, true, std::nullopt});
            // The same white border uses integer 1 or floating 1.0 depending
            // on the snapshot representation, not on the bit pattern sampled.
            for (bool integer : {false, true}) {
                const Word border = integer ? 1u : one;
                check_integer_image({lz, 6u | (2u << 3), 0, 0, 15, 0xbf000000u,
                                     half, layer, 0, array, integer,
                                     std::array{border, border, border, border}});
            }
        }
    }

    // Gather selects one mip first and returns the four taps at that
    // mip. The sampler's XY filter must not change the tap footprint.
    // Multi-mip trilinear gather is deliberately outside admission.
    struct SelectedGatherCase {
        Word flags;
        Word lod;
        Word bias;
        Word mip_filter;
        Word min_lod;
        Word max_lod;
        bool depth;
        bool array;
        bool single_level;
        bool linear;
        std::optional<std::array<Word, 4>> expected;
        Status failure = Status::InvalidProgram;
    };
    const auto check_selected_gather = [&](const SelectedGatherCase& test) {
        const Word layers = test.array ? 2u : 1u;
        const auto kind = test.array ? ImageSnapshotLayout::Kind::Array2D
                                     : ImageSnapshotLayout::Kind::Image2D;
        const auto layout =
            ImageSnapshotLayout::Create(4, 4, layers, kind, test.single_level ? 1 : 3);
        assert(layout);
        const auto header = layout->Header();
        std::vector<Word> pixels(layout->words);
        std::ranges::copy(std::span{header}.first(layout->HeaderWords()), pixels.begin());
        pixels[0] |= ImageSnapshotFixedBorder | (test.depth ? ImageSnapshotDepth : 0u);
        for (Word mip = 0; mip < layout->levels; ++mip) {
            for (Word layer = 0; layer < layers; ++layer) {
                for (Word y = 0; y < layout->Height(mip); ++y) {
                    for (Word x = 0; x < layout->Width(mip); ++x) {
                        const Word at = *layout->Texel(mip, x, y, layer);
                        const float value = test.array && !layer ? 0.0f :
                            mip == 0 ? float(y * 4 + x + 1) / 32.f :
                            mip == 1 ? float(y * 2 + x + 1) / 4.f : 0.125f;
                        pixels[at] = std::bit_cast<Word>(value);
                        pixels[at + 1] = std::bit_cast<Word>(1.f - value);
                        pixels[at + 3] = one;
                    }
                }
            }
        }
        const Word count = static_cast<Word>(pixels.size());
        const Gpu::RawBinding bindings[] = {
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
        };
        const bool implicit = (test.flags & 65536u) != 0;
        const Word lanes = implicit ? 4 : 1;
        WorkgroupState group(lanes, 0);
        auto& wave = group.Waves()[0];
        auto user = sampled_user;
        user[8] = 2u | (6u << 3) | (test.depth ? (1u << 12) : 0u);
        user[9] = test.min_lod | (test.max_lod << 12);
        user[10] = test.mip_filter << 26;
        if (test.linear)
            user[10] |= (1u << 20) | (1u << 22);
        user[11] = 2u << 30;
        for (Word i = 0; i < user.size(); ++i)
            wave.SetScalar(i, user[i]);
        for (Word lane = 0; lane < lanes; ++lane) {
            Word at = 0;
            if (test.flags & ImageTexelOffset)
                wave.SetVector(at++, lane, 63u << 8);
            if (test.flags & ImageShaderLodBias)
                wave.SetVector(at++, lane, test.bias);
            if (test.depth)
                wave.SetVector(at++, lane, half);
            // A half-unit difference on a 4-texel base gives rho=2,
            // hence LOD=1. The lane-zero gather is centered in the view.
            wave.SetVector(at++, lane, lane & 1u ? one : half);
            wave.SetVector(at++, lane, lane & 2u ? one : half);
            if (test.array)
                wave.SetVector(at++, lane, one);
            if (test.flags & 32768u)
                wave.SetVector(at++, lane, test.lod);
            for (Word reg = 16; reg < 20; ++reg)
                wave.SetVector(reg, lane, 0xdeadbeefu);
        }
        const Instruction code[] = {
            {Op::ImageLoad2D, 16, 0, 0, 1u | 16u | ImageGather | test.flags |
                                            (test.array ? ImageArrayView : 0u) |
                                            (test.depth ? ImageDepthCompare : 0u) | (8u << 8)},
            {Op::Export, 0, 15, 1, 0x13121110u},
            {Op::Halt},
        };
        const auto original = pixels;
        const auto result = backend.Execute(group, code, 32, {bindings, pixels});
        assert(result.has_value() == test.expected.has_value());
        RawBufferView views[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageHigh},
        };
        assert(group.Run(code, 32, std::span{views}) ==
               (test.expected ? Status::Halted : test.failure));
        assert(pixels == original);
        if (!test.expected) {
            for (Word lane = 0; lane < lanes; ++lane)
                for (Word reg = 16; reg < 20; ++reg)
                    assert(wave.vgpr[reg][lane] == 0xdeadbeefu);
            return;
        }
        assert(R::ReadTarget(*result, lanes, 0, 0)->values == *test.expected);
        for (Word lane = 0; lane < lanes; ++lane) {
            const auto actual = R::ReadTarget(*result, lanes, lane, 0);
            assert(actual);
            for (Word component = 0; component < 4; ++component) {
                assert(actual->values[component] == wave.vgpr[16 + component][lane]);
                if (!lane)
                    assert(actual->values[component] == (*test.expected)[component]);
            }
        }
    };
    {
        const auto bits = [](float value) { return std::bit_cast<Word>(value); };
        const std::array<Word, 4> level0{bits(10.f / 32), bits(11.f / 32),
                                        bits(7.f / 32), bits(6.f / 32)};
        const std::array<Word, 4> level1{bits(.75f), one, half, bits(.25f)};
        const std::array<Word, 4> compare0{};
        const std::array<Word, 4> compare1{one, one, 0, 0};
        constexpr Word explicit_lod = 32768u, implicit_lod = 65536u, lz = 128u;
        for (bool array : {false, true}) {
            for (bool linear : {false, true}) {
                check_selected_gather({lz, 0, 0, 1, 0, 512, false, array,
                                       false, linear, level0});
                check_selected_gather({explicit_lod, one, 0, 1, 0, 512, false, array,
                                       false, linear, level1});
                check_selected_gather({implicit_lod, 0, 0, 1, 0, 512, false, array,
                                       false, linear, level1});
                check_selected_gather({explicit_lod, bits(.25f), 0, 1, 0, 512,
                                       false, array, false, linear, level0});
                check_selected_gather({explicit_lod, bits(.75f), 0, 1, 0, 512,
                                       false, array, false, linear, level1});
                check_selected_gather({explicit_lod, 0, 0, 1, 256, 512,
                                       false, array, false, linear, level1});
                check_selected_gather({explicit_lod, one, 0, 1, 0, 64,
                                       false, array, false, linear, level0});
                check_selected_gather({implicit_lod | ImageShaderLodBias, 0, bits(-1.f),
                                       1, 0, 512, false, array, false, linear, level0});
                check_selected_gather({explicit_lod | ImageTexelOffset, one, 0, 1,
                                       0, 512, false, array, false, linear,
                                       std::array{bits(.25f), half, one, one}});
                check_selected_gather({explicit_lod, one, 0, 1, 0, 512,
                                       true, array, false, linear, compare1});
                check_selected_gather({implicit_lod | ImageShaderLodBias, 0, bits(-1.f),
                                       1, 0, 512, true, array, false, linear, compare0});
                check_selected_gather({explicit_lod, half, 0, 2, 0, 512,
                                       false, array, false, linear, std::nullopt});
                check_selected_gather({0, 0, 0, 0, 0, 0, false, array, false,
                                       linear, std::nullopt, Status::MemoryFault});
                check_selected_gather({0, 0, 0, 0, 0, 0, false, array, true,
                                       linear, level0});
            }
        }
    }

    // Guest face IDs 0..5, 8..13 map to dense layers 0..11.
    // Distinct face and mip values make wrong face/LOD selection observable.
    {
        std::vector<Word> pixels{0x80000002u,2,12,3};
        for (Word level=0;level<2;++level) {
            Word dim=2u>>level;
            for (Word face=0;face<12;++face)
                for (Word i=0;i<dim*dim;++i) {
                    pixels.push_back(std::bit_cast<Word>(float(face+16*level)));
                    pixels.push_back(std::bit_cast<Word>(float(i)));
                    pixels.push_back(0);
                    pixels.push_back(one);
                }
        }
        const Gpu::RawBinding bindings[]={
            {{1,2,3,4},0,static_cast<Word>(pixels.size()),0,ResourceKind::ImageLow},
            {{5,6,7,8},0,static_cast<Word>(pixels.size()),4,ResourceKind::ImageHigh}};
        for (Word da : {0u,262144u}) {
            WorkgroupState group(12,0);
            auto& w=group.Waves()[0];
            auto user=sampled_user;
            user[8]=2u|(2u<<3u)|(1u<<28u);user[9]=256u<<12;user[10]=1u<<26;user[11]=0;
            for (Word i=0;i<user.size();++i)w.SetScalar(i,user[i]);
            for (Word lane=0;lane<12;++lane) {
                w.SetVector(0,lane,std::bit_cast<Word>(1.75f));
                w.SetVector(1,lane,std::bit_cast<Word>(1.25f));
                w.SetVector(2,lane,std::bit_cast<Word>(float((lane/6)*8+lane%6)));
                w.SetVector(3,lane,one);
                w.SetVector(8,lane,1);
            }
            const Instruction code[]={
                {Op::ImageLoad2D,4,0,0,da|15u|16u|128u|(8u<<8)},
                {Op::Export,0,15,0,0x07060504u},
                {Op::ImageLoad2D,4,0,0,da|15u|16u|32768u|(8u<<8)},
                {Op::Export,1,15,0,0x07060504u},
                {Op::ImageLoad2D,4,8,0,da|15u|131072u},
                {Op::Export,2,15,1,0x07060504u},
                {Op::ImageLoad2D,4,0,0,da|1u|16u|32768u|ImageGather|(8u<<8)},
                {Op::Export,3,15,1,0x07060504u},{Op::Halt}};
            const auto result=backend.Execute(group,code,32,{bindings,pixels});
            assert(result);
            for (Word lane=0;lane<12;++lane) {
                assert(R::ReadTarget(*result,12,lane,0)->values==
                       (std::array<Word,4>{std::bit_cast<Word>(float(lane)),one,0,one}));
                assert(R::ReadTarget(*result,12,lane,1)->values==
                       (std::array<Word,4>{std::bit_cast<Word>(float(lane+16)),0,0,one}));
                assert(R::ReadTarget(*result,12,lane,2)->values==
                       (std::array<Word,4>{1,1,12,2}));
                assert(R::ReadTarget(*result,12,lane,3)->values==
                       (std::array<Word,4>{std::bit_cast<Word>(float(lane+16)),
                                           std::bit_cast<Word>(float(lane+16)),
                                           std::bit_cast<Word>(float(lane+16)),
                                           std::bit_cast<Word>(float(lane+16))}));
            }
        }
        // Implicit cube gather shares the guest quad LOD, then selects one
        // nearest mip for the four face-local taps.
        WorkgroupState implicit_group(4,0);
        auto& implicit_wave=implicit_group.Waves()[0];
        auto implicit_user=sampled_user;
        implicit_user[8]=2u|(2u<<3u)|(1u<<28u);
        implicit_user[9]=256u|(512u<<12u);
        implicit_user[10]=1u<<26u;
        implicit_user[11]=0;
        for(Word i=0;i<implicit_user.size();++i)implicit_wave.SetScalar(i,implicit_user[i]);
        for(Word lane=0;lane<4;++lane) {
            implicit_wave.SetVector(0,lane,std::bit_cast<Word>(lane&1u?1.75f:1.25f));
            implicit_wave.SetVector(1,lane,std::bit_cast<Word>(lane&2u?1.75f:1.25f));
            implicit_wave.SetVector(2,lane,0);
        }
        const Instruction implicit_code[]={
            {Op::ImageLoad2D,4,0,0,1u|16u|65536u|ImageGather|(8u<<8)},
            {Op::Export,0,15,0,0x07060504u},{Op::Halt}};
        const auto original=pixels;
        const auto implicit_result=backend.Execute(implicit_group,implicit_code,32,
                                                   {bindings,pixels});
        assert(implicit_result);
        RawBufferView implicit_views[]={
            {{1,2,3,4},pixels,0,ResourceKind::ImageLow},
            {{5,6,7,8},pixels,4,ResourceKind::ImageHigh}};
        assert(implicit_group.Run(implicit_code,32,std::span{implicit_views})==Status::Halted);
        assert(pixels==original);
        const Word mip_value=std::bit_cast<Word>(16.0f);
        for(Word lane=0;lane<4;++lane) {
            const std::array<Word,4> expected{mip_value,mip_value,mip_value,mip_value};
            assert(R::ReadTarget(*implicit_result,4,lane,0)->values==expected);
            for(Word component=0;component<4;++component)
                assert(implicit_wave.vgpr[4+component][lane]==mip_value);
        }

        // Comparison gather evaluates the reference independently at each
        // face-local depth tap. Its bounded cube path uses explicit LOD and
        // ordinary clamp-to-edge addressing (no seamless face publication).
        const auto depth_layout=ImageSnapshotLayout::Create(
            2,2,12,ImageSnapshotLayout::Kind::Cube,2);
        assert(depth_layout);
        std::vector<Word> depth_pixels(depth_layout->words);
        const auto depth_header=depth_layout->Header();
        std::ranges::copy(depth_header,depth_pixels.begin());
        depth_pixels[0]|=ImageSnapshotDepth;
        constexpr std::array<Word,4> depth_face0{
            0x3dcccccd,0x3e4ccccd,0x3e99999a,0x3ecccccd};
        for(Word mip=0;mip<depth_layout->levels;++mip) {
            const Word dim=depth_layout->Width(mip);
            for(Word face=0;face<depth_layout->slices;++face)
                for(Word y=0;y<dim;++y)
                    for(Word x=0;x<dim;++x) {
                        const Word at=*depth_layout->Texel(mip,x,y,face);
                        const Word index=y*dim+x;
                        depth_pixels[at]=mip==0&&face==0?depth_face0[index]:0x3f000000u;
                    }
        }
        const Gpu::RawBinding depth_bindings[]={
            {{1,2,3,4},0,static_cast<Word>(depth_pixels.size()),0,ResourceKind::ImageLow},
            {{5,6,7,8},0,static_cast<Word>(depth_pixels.size()),4,ResourceKind::ImageHigh}};
        WorkgroupState compare_group(4,0);
        auto& compare_wave=compare_group.Waves()[0];
        auto compare_user=sampled_user;
        compare_user[8]=2u|(2u<<3u)|(1u<<12u)|(1u<<28u);
        compare_user[9]=0;
        compare_user[10]=0;
        compare_user[11]=0;
        for(Word i=0;i<compare_user.size();++i)compare_wave.SetScalar(i,compare_user[i]);
        for(Word lane=0;lane<4;++lane) {
            compare_wave.SetVector(0,lane,0x3e800000u);
            compare_wave.SetVector(1,lane,0x3fc00000u);
            compare_wave.SetVector(2,lane,0x3fc00000u);
            compare_wave.SetVector(3,lane,0);
            compare_wave.SetVector(4,lane,0);
        }
        const Instruction compare_code[]={
            {Op::ImageLoad2D,4,0,0,1u|16u|32768u|ImageGather|ImageDepthCompare|(8u<<8)},
            {Op::Export,0,15,0,0x07060504u},{Op::Halt}};
        const auto compare_original=depth_pixels;
        const auto compare_result=backend.Execute(compare_group,compare_code,32,
                                                  {depth_bindings,depth_pixels});
        assert(compare_result);
        RawBufferView compare_views[]={
            {{1,2,3,4},depth_pixels,0,ResourceKind::ImageLow},
            {{5,6,7,8},depth_pixels,4,ResourceKind::ImageHigh}};
        assert(compare_group.Run(compare_code,32,std::span{compare_views})==Status::Halted);
        assert(depth_pixels==compare_original);
        const std::array<Word,4> compare_expected{one,one,0,0};
        for(Word lane=0;lane<4;++lane) {
            assert(R::ReadTarget(*compare_result,4,lane,0)->values==compare_expected);
            for(Word component=0;component<4;++component)
                assert(compare_wave.vgpr[4+component][lane]==compare_expected[component]);
        }

        // The ordinary non-seamless cube path compares each depth tap before
        // point or PCF filtering, matching the 2D comparison operation.
        for(const bool linear:{false,true}) {
            WorkgroupState sample_group(4,0);
            auto& sample_wave=sample_group.Waves()[0];
            auto sample_user=compare_user;
            sample_user[10]=linear?((1u<<20u)|(1u<<22u)):0u;
            for(Word i=0;i<sample_user.size();++i)sample_wave.SetScalar(i,sample_user[i]);
            for(Word lane=0;lane<4;++lane) {
                sample_wave.SetVector(0,lane,0x3e800000u);
                sample_wave.SetVector(1,lane,std::bit_cast<Word>(linear?1.5f:
                    (lane&1u?1.75f:1.25f)));
                sample_wave.SetVector(2,lane,std::bit_cast<Word>(linear?1.5f:
                    (lane&2u?1.75f:1.25f)));
                sample_wave.SetVector(3,lane,0);
                sample_wave.SetVector(4,lane,0);
            }
            const Instruction sample_code[]={
                {Op::ImageLoad2D,4,0,0,15u|16u|32768u|ImageDepthCompare|(8u<<8)},
                {Op::Export,0,15,0,0x07060504u},{Op::Halt}};
            const auto sample_result=backend.Execute(sample_group,sample_code,32,
                                                      {depth_bindings,depth_pixels});
            assert(sample_result);
            RawBufferView sample_views[]={
                {{1,2,3,4},depth_pixels,0,ResourceKind::ImageLow},
                {{5,6,7,8},depth_pixels,4,ResourceKind::ImageHigh}};
            assert(sample_group.Run(sample_code,32,std::span{sample_views})==Status::Halted);
            assert(depth_pixels==compare_original);
            for(Word lane=0;lane<4;++lane) {
                const std::array<Word,4> miss{0,0,0,one};
                const std::array<Word,4> hit{one,one,one,one};
                const Word half_value=0x3f000000u;
                const std::array<Word,4> pcf{half_value,half_value,half_value,one};
                const auto& expected=linear?pcf:lane<2?miss:hit;
                const auto target=R::ReadTarget(*sample_result,4,lane,0);
                assert(target&&target->values==expected);
                for(Word component=0;component<4;++component)
                    assert(sample_wave.vgpr[4+component][lane]==expected[component]);
            }
        }

        // Seamless cube comparison maps each crossing depth tap to its
        // adjacent face before evaluating gather or PCF results.
        auto seamless_depth=depth_pixels;
        for(Word mip=0;mip<depth_layout->levels;++mip) {
            const Word dim=depth_layout->Width(mip);
            for(Word face=1;face<depth_layout->slices;++face)
                for(Word y=0;y<dim;++y)
                    for(Word x=0;x<dim;++x)
                        seamless_depth[*depth_layout->Texel(mip,x,y,face)]=0x3dcccccd;
        }
        auto seamless_user=compare_user;
        seamless_user[8]&=~(1u<<28u);
        WorkgroupState seamless_gather_group(4,0);
        auto& seamless_gather_wave=seamless_gather_group.Waves()[0];
        for(Word i=0;i<seamless_user.size();++i)
            seamless_gather_wave.SetScalar(i,seamless_user[i]);
        for(Word lane=0;lane<4;++lane) {
            seamless_gather_wave.SetVector(0,lane,0x3e800000u);
            seamless_gather_wave.SetVector(1,lane,0x3fe00000u); // face-local u = 0.75
            seamless_gather_wave.SetVector(2,lane,0x3fa00000u); // face-local v = 0.25
            seamless_gather_wave.SetVector(3,lane,0);
            seamless_gather_wave.SetVector(4,lane,0);
        }
        const auto seamless_gather_result=backend.Execute(
            seamless_gather_group,compare_code,32,{depth_bindings,seamless_depth});
        assert(seamless_gather_result);
        RawBufferView seamless_gather_views[]={
            {{1,2,3,4},seamless_depth,0,ResourceKind::ImageLow},
            {{5,6,7,8},seamless_depth,4,ResourceKind::ImageHigh}};
        assert(seamless_gather_group.Run(compare_code,32,
            std::span{seamless_gather_views})==Status::Halted);
        const std::array<Word,4> seamless_gather_expected{one,0,0,0};
        for(Word lane=0;lane<4;++lane) {
            assert(R::ReadTarget(*seamless_gather_result,4,lane,0)->values==
                   seamless_gather_expected);
            for(Word component=0;component<4;++component)
                assert(seamless_gather_wave.vgpr[4+component][lane]==
                       seamless_gather_expected[component]);
        }

        WorkgroupState seamless_pcf_group(4,0);
        auto& seamless_pcf_wave=seamless_pcf_group.Waves()[0];
        auto seamless_pcf_user=seamless_user;
        seamless_pcf_user[10]=(1u<<20u)|(1u<<22u);
        for(Word i=0;i<seamless_pcf_user.size();++i)
            seamless_pcf_wave.SetScalar(i,seamless_pcf_user[i]);
        for(Word lane=0;lane<4;++lane) {
            seamless_pcf_wave.SetVector(0,lane,0x3e800000u);
            seamless_pcf_wave.SetVector(1,lane,0x3ff00000u); // face-local u = 0.875
            seamless_pcf_wave.SetVector(2,lane,0x3fe00000u); // face-local v = 0.75
            seamless_pcf_wave.SetVector(3,lane,0);
            seamless_pcf_wave.SetVector(4,lane,0);
        }
        const Instruction seamless_pcf_code[]={
            {Op::ImageLoad2D,4,0,0,15u|16u|32768u|ImageDepthCompare|(8u<<8)},
            {Op::Export,0,15,0,0x07060504u},{Op::Halt}};
        const auto seamless_pcf_result=backend.Execute(
            seamless_pcf_group,seamless_pcf_code,32,{depth_bindings,seamless_depth});
        assert(seamless_pcf_result);
        RawBufferView seamless_pcf_views[]={
            {{1,2,3,4},seamless_depth,0,ResourceKind::ImageLow},
            {{5,6,7,8},seamless_depth,4,ResourceKind::ImageHigh}};
        assert(seamless_pcf_group.Run(seamless_pcf_code,32,
            std::span{seamless_pcf_views})==Status::Halted);
        const Word pcf_edge=0x3f400000u; // 3/4 of the bilinear weight passes.
        const std::array<Word,4> seamless_pcf_expected{pcf_edge,pcf_edge,pcf_edge,one};
        for(Word lane=0;lane<4;++lane) {
            assert(R::ReadTarget(*seamless_pcf_result,4,lane,0)->values==
                   seamless_pcf_expected);
            for(Word component=0;component<4;++component)
                assert(seamless_pcf_wave.vgpr[4+component][lane]==
                       seamless_pcf_expected[component]);
        }
    }
    // Candidate seamless edges: +X left meets +Z, top meets +Y.
    // Nearest and disable_cube_wrap retain the selected face.
    {
        std::vector<Word> pixels{0x80000001u,1,12,3};
        for (Word face=0;face<12;++face) {
            pixels.push_back(std::bit_cast<Word>(float(face)*3.f));
            pixels.push_back(0);pixels.push_back(0);pixels.push_back(one);
        }
        const Gpu::RawBinding bindings[]={
            {{1,2,3,4},0,static_cast<Word>(pixels.size()),0,ResourceKind::ImageLow},
            {{5,6,7,8},0,static_cast<Word>(pixels.size()),4,ResourceKind::ImageHigh}};
        for(bool disabled:{false,true})for(bool linear:{false,true}) {
            WorkgroupState group(6,0);
            auto& w=group.Waves()[0];
            auto user=sampled_user;
            user[8]=2u|(2u<<3u)|(disabled?1u<<28u:0u);
            user[9]=0;user[10]=linear?((1u<<20u)|(1u<<22u)):0u;user[11]=0;
            for(Word i=0;i<user.size();++i)w.SetScalar(i,user[i]);
            for(Word lane=0;lane<6;++lane) {
                w.SetVector(0,lane,std::bit_cast<Word>(1.f));
                w.SetVector(1,lane,std::bit_cast<Word>((lane%3)==1?1.f:1.5f));
                w.SetVector(2,lane,std::bit_cast<Word>(lane<3?0.f:8.f));
            }
            const Instruction code[]={
                {Op::ImageLoad2D,4,0,0,1u|16u|128u|(8u<<8)},
                {Op::Export,0,1,1,4u},{Op::Halt}};
            const auto result=backend.Execute(group,code,32,{bindings,pixels});
            assert(result);
            for(Word lane=0;lane<6;++lane) {
                const float own=lane<3?0.f:18.f;
                const float expected=own+(!disabled&&linear?6.f:0.f);
                const auto actual=std::bit_cast<float>(R::ReadTarget(*result,6,lane,0)->values[0]);
                // Both the left edge and the (+X,+Y,+Z) corner have mean 6.
                assert(actual>=expected-0.00001f&&actual<=expected+0.00001f);
            }
        }
    }
    std::cout << "Tessellation-to-fragment Vulkan replay: " << events.size()
              << " framebuffer samples verified\n";
    return checks+backend.checks;
}

static unsigned TestImageWrites(Device& device, Vulkan::VirtualWaveReference& vm) {
    WorkgroupState group(4,0);
    auto& wave=group.Waves()[0];
    for(Word k=0;k<8;++k)wave.SetScalar(k,k+1);
    for(Word lane=0;lane<4;++lane) {
        wave.SetVector(0,lane,lane%2);
        wave.SetVector(1,lane,0);
        wave.SetVector(2,lane,10+lane%2);
        wave.SetVector(3,lane,1);
        wave.SetVector(5, lane, 8);
        wave.SetVector(6, lane, 3);
    }
    const Instruction code[] = {
        {Op::ImageStore2D,2,0,0,1},
        {Op::ImageAtomic2D,3,0,0,Word(AtomicFunction::Add)|16u},
        {Op::ImageAtomic2D,5,0,0,Word(AtomicFunction::Sub)|16u},
        {Op::ImageAtomic2D,6,0,0,Word(AtomicFunction::Sub)},
        {Op::ImageLoad2D,4,0,0,1},{Op::Halt}};
    Word data[]={2,1,0,0,0,1,0,0,0,1};
    const Gpu::RawBinding bindings[] = {
        {{1,2,3,4},0,10,0,ResourceKind::ImageWriteLow},
        {{5,6,7,8},0,10,4,ResourceKind::ImageWriteHigh}};
    RawBufferView views[] = {
        {{1,2,3,4},data,0,ResourceKind::ImageWriteLow},
        {{5,6,7,8},data,4,ResourceKind::ImageWriteHigh}};
    auto initial=Gpu::PackWorkgroup(4,group,Status::Advanced);
    assert(Gpu::AppendRawBuffers(initial,bindings,data));
    Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
    assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
    assert(group.Run(code,8,std::span{views})==Status::Halted);
    auto expected=Gpu::PackWorkgroup(4,group,Status::Halted);
    assert(Gpu::AppendRawBuffers(expected,bindings,data));
    device.Execute(vm,{Gpu::AbiVersion,1,4,0,std::size(code),8,10,0,2});
    assert(std::equal(expected.begin(),expected.end(),state.mapped));
    assert(wave.vgpr[3][0] == 10 && wave.vgpr[3][2] == 11);
    assert(wave.vgpr[5][0] == 12 && wave.vgpr[5][2] == 4 && wave.vgpr[6][2] == 3);
    assert(data[2] == 0xfffffff6u && data[6] == 0xfffffff7u);
    assert(wave.vgpr[4][0] == data[2] && wave.vgpr[4][1] == data[6]);
    return 1;
}

static unsigned TestImmutableDrawReadPolicy(Device& device, Vulkan::VirtualWaveReference& vm) {
    using K = ResourceKind;
    constexpr Word n = 64, count = 16;
    unsigned checks = 0;
    const std::array<Gpu::RawBinding, 2> bindings{{
        {{0x1000, 0, count * 4, 0}, 0, count, 0, K::Buffer, false, true},
        {{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true},
    }};
    for (const bool skip : {false, true}) {
        for (const auto op : {Op::BufferRead32, Op::BufferWrite32, Op::ScalarBufferRead}) {
            for (const bool full : {false, true}) {
                std::vector<Word> storage(count + DrawTraceWords);
                storage[0] = 19;
                auto policy = std::span{storage}.subspan(count);
                if (skip) assert(SetDrawTraceSkipRead(policy, 0));
                if (full) policy[0] = DrawTraceCapacity;
                WorkgroupState group(n, 0);
                auto& wave = group.Waves()[0];
                wave.exec = LaneBit(32);
                for (Word i = 0; i < 4; ++i) wave.SetScalar(i, bindings[0].descriptor[i]);
                wave.SetVector(0, 32, 0);
                wave.SetVector(1, 32, 77);
                const bool scalar = op == Op::ScalarBufferRead;
                const bool writes = op == Op::BufferWrite32;
                const Instruction code[] = {
                    {op, scalar ? 8u : 1u, 0, 0, scalar ? 1u : 0u}, {Op::Halt},
                };
                auto cpu = group;
                auto actual = storage;
                std::array<RawBufferView, 2> views{{
                    {bindings[0].descriptor, std::span{actual}.first(count), 0, K::Buffer},
                    {{}, std::span{actual}.subspan(count), 0, K::DrawBufferTrace},
                }};
                const bool recorded = writes || !skip;
                const auto status = cpu.Run(code, 4, views);
                assert(status == (full && recorded ? Status::InvalidProgram : Status::Halted));
                assert(std::ranges::equal(std::span{actual}.last(DrawTracePolicyWords),
                                          std::span{storage}.last(DrawTracePolicyWords)));
                if (full && recorded) {
                    assert(actual == storage);
                } else {
                    assert(actual[count] == (full ? DrawTraceCapacity : Word(recorded)));
                    if (writes) assert(actual[0] == 77);
                    else if (scalar) assert(cpu.Waves()[0].sgpr[8] == 19);
                    else assert(cpu.Waves()[0].vgpr[1][32] == 19);
                }
                auto packed = Gpu::PackWorkgroup(n, group, Status::Advanced);
                assert(Gpu::AppendRawBuffers(packed, bindings, storage));
                Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                device.Execute(vm, {Gpu::AbiVersion, 1, n, 0, Word(std::size(code)), 4,
                                    Word(storage.size()), 0, Word(bindings.size()), 0});
                auto expected = Gpu::PackWorkgroup(n, cpu, status);
                assert(Gpu::AppendRawBuffers(expected, bindings, actual));
                assert(std::equal(expected.begin(), expected.end(), state.mapped));
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestSampledImageFootprints(Device& device, Vulkan::VirtualWaveReference& vm) {
    using Layout = ImageSnapshotLayout;
    using Kind = Layout::Kind;
    constexpr Word n = 64;
    constexpr Mask lanes = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
    unsigned checks = 0;
    struct Scenario {
        Kind kind;
        Word width, height, slices, levels;
        float x, y, z, lod;
        Word sampler, filter, flags;
        bool fixed_border;
        std::vector<std::array<Word, 4>> taps; // mip, x, y, slice
    };
    constexpr Word linear = (1u << 20) | (1u << 22);
    constexpr Word lz = 128u, explicit_lod = 32768u;
    constexpr Word clamp = 2u | (2u << 3) | (2u << 6);
    const std::vector<Scenario> cases{
        {Kind::Image2D, 4, 4, 1, 1, .5f, .5f, 0, 0, clamp, 0, lz, false,
            {{0, 2, 2, 0}}},
        {Kind::Image2D, 4, 4, 1, 1, .5f, .5f, 0, 0, clamp, linear, lz, false,
            {{0, 1, 1, 0}, {0, 2, 1, 0}, {0, 1, 2, 0}, {0, 2, 2, 0}}},
        {Kind::Image2D, 4, 4, 1, 1, .5f, .5f, 0, 0, clamp, 0, lz | ImageGather, false,
            {{0, 1, 1, 0}, {0, 2, 1, 0}, {0, 1, 2, 0}, {0, 2, 2, 0}}},
        {Kind::Image2D, 4, 4, 1, 3, .5f, .5f, 0, .5f, clamp, 2u << 26, explicit_lod, false,
            {{0, 2, 2, 0}, {1, 1, 1, 0}}},
        {Kind::Image1D, 4, 1, 1, 1, .5f, 0, 0, 0, clamp, linear, lz, false,
            {{0, 1, 0, 0}, {0, 2, 0, 0}}},
        {Kind::Array1D, 4, 1, 2, 1, .5f, 1.f, 0, 0, clamp, linear, lz | 262144u, false,
            {{0, 1, 0, 1}, {0, 2, 0, 1}}},
        {Kind::Volume, 2, 2, 2, 1, .5f, .5f, .5f, 0, clamp, linear, lz, false,
            {{0, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 1, 1, 0},
             {0, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {0, 1, 1, 1}}},
        {Kind::Cube, 1, 1, 6, 1, 1.f, 1.f, 0, 0, clamp, linear, lz, false,
            {{0, 0, 0, 0}, {0, 0, 0, 2}, {0, 0, 0, 4}}},
        {Kind::Image2D, 4, 4, 1, 1, -1.f, -1.f, 0, 0, 6u | (6u << 3), 0, lz, true,
            {}},
    };
    for (const auto& test : cases) {
        const auto layout = Layout::Create(test.width, test.height, test.slices, test.kind, test.levels);
        assert(layout);
        const Word count = layout->words;
        std::vector<Word> initial(count + DrawTraceWords);
        const auto header = layout->Header();
        std::copy_n(header.begin(), layout->HeaderWords(), initial.begin());
        if (test.fixed_border) initial[0] |= Layout::FixedBorder;
        std::fill(initial.begin() + layout->HeaderWords(), initial.begin() + count, 0x3f800000u);
        const std::array<Gpu::RawBinding, 3> bindings{{
            {{1, 2, 3, 4}, 0, count, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageHigh},
            {{}, count, DrawTraceWords, 0, ResourceKind::DrawBufferTrace, false, true},
        }};
        WorkgroupState group(n, 0);
        auto& wave = group.Waves()[0];
        wave.exec = lanes;
        for (Word i = 0; i < 8; ++i) wave.SetScalar(i, i + 1);
        wave.SetScalar(8, test.sampler);
        wave.SetScalar(9, test.levels > 1 ? 512u << 12 : 0u);
        wave.SetScalar(10, test.filter);
        wave.SetScalar(11, 0);
        for (Word lane = 0; lane < n; ++lane) {
            if (!(lanes & LaneBit(lane))) continue;
            wave.SetVector(0, lane, std::bit_cast<Word>(test.x));
            wave.SetVector(1, lane, std::bit_cast<Word>(test.y));
            wave.SetVector(2, lane, std::bit_cast<Word>(
                test.kind == Kind::Image2D ? test.lod : test.z));
        }
        const Word dmask = test.flags & ImageGather ? 1u : 15u;
        const Instruction code[] = {
            {Op::ImageLoad2D, 8, 0, 0, dmask | 16u | (8u << 8) | test.flags},
            {Op::Halt},
        };
        std::vector<Word> offsets;
        for (const auto& t : test.taps) {
            const auto at = layout->Texel(t[0], t[1], t[2], t[3]);
            assert(at);
            offsets.push_back(*at);
        }
        std::ranges::sort(offsets);
        std::vector<std::array<Word, 4>> records;
        for (Word i = 0; i < offsets.size();) {
            const Word start = offsets[i++];
            Word end = start;
            while (i < offsets.size() && offsets[i] == end + 4)
                end = offsets[i++];
            records.push_back({0, DrawTraceImageTag | ((end - start) / 4), start, DrawTraceRead});
        }
        for (Word scenario = 0; scenario < 3; ++scenario) {
            const bool exhausted = scenario == 1, skip = scenario == 2;
            if (exhausted && records.empty()) continue;
            auto storage = initial;
            if (exhausted || skip) storage[count] = DrawTraceCapacity;
            if (skip) assert(SetDrawTraceSkipRead(std::span{storage}.subspan(count), 0));
            auto cpu_data = storage;
            auto cpu = group;
            std::array<RawBufferView, 3> views{{
                {bindings[0].descriptor, std::span{cpu_data}.first(count), 0, ResourceKind::ImageLow},
                {bindings[1].descriptor, std::span{cpu_data}.first(count), 4, ResourceKind::ImageHigh},
                {{}, std::span{cpu_data}.subspan(count), 0, ResourceKind::DrawBufferTrace},
            }};
            const auto status = cpu.Run(code, 4, views);
            assert(status == (exhausted ? Status::InvalidProgram : Status::Halted));
            if (exhausted) {
                assert(cpu_data == storage && cpu.Waves()[0].pc == 0);
            } else if (skip) {
                assert(cpu_data == storage);
            } else {
                assert(cpu_data[count] == records.size());
                for (Word i = 0; i < records.size(); ++i)
                    assert(std::ranges::equal(records[i],
                        std::span{cpu_data}.subspan(count + 1 + i * DrawTraceRecordWords, 4)));
            }
            auto packed = Gpu::PackWorkgroup(n, group, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, bindings, storage));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            device.Execute(vm, {Gpu::AbiVersion, 1, n, 0, Word(std::size(code)), 4,
                                Word(storage.size()), 0, Word(bindings.size()), 0});
            auto expected = Gpu::PackWorkgroup(n, cpu, status);
            assert(Gpu::AppendRawBuffers(expected, bindings, cpu_data));
            assert(std::equal(expected.begin(), expected.end(), state.mapped));
            ++checks;
        }
    }
    return checks;
}

static unsigned TestGraphicsImageOrderingTrace(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    constexpr Word count = 18, invocations = 64;
    const Word gw = Gpu::GroupWords(invocations, 0);
    unsigned checks = 0;
    for (Word mode = 0; mode < 13; ++mode) {
        const std::array<Gpu::RawBinding, 3> bindings{{
            {{1, (4u << 20) | (4u << 26), 3, 4}, 0, count, 0, ResourceKind::ImageWriteLow},
            {{5, 6, 7, 8}, 0, count, 4, ResourceKind::ImageWriteHigh},
            {{}, count, DrawTraceWords, 0, ResourceKind::DrawBufferTrace, false, true},
        }};
        std::array<std::vector<Word>, 2> cpu_storage, gpu_storage;
        R::DrawExactCoherence cpu_domain, gpu_domain;
        const auto key = R::DrawExactCoherence::Image(bindings[0], bindings[1]);
        for (Word stage = 0; stage < 2; ++stage) {
            cpu_storage[stage].resize(count + DrawTraceWords);
            cpu_storage[stage][0] = cpu_storage[stage][1] = 2;
            gpu_storage[stage] = cpu_storage[stage];
            assert(cpu_domain.Register(key, std::span{cpu_storage[stage]}.first(count), true, 2));
            assert(gpu_domain.Register(key, std::span{gpu_storage[stage]}.first(count), true, 2));
        }
        cpu_domain.Seal();
        gpu_domain.Seal();
        const auto run = [&](Word stage, Op op, Word flags, Word x, bool admitted, Word value = 0) {
            const bool writes = op != Op::ImageLoad2D;
            WorkgroupState cpu(invocations, 0), gpu(invocations, 0);
            for (auto* group : {&cpu, &gpu}) {
                auto& wave = group->Waves()[0];
                wave.exec = LaneBit(32);
                for (Word k = 0; k < 8; ++k)
                    wave.SetScalar(k, bindings[k / 4].descriptor[k % 4]);
                wave.SetVector(0, 32, x);
                wave.SetVector(1, 32, 0);
                wave.SetVector(2, 32, value ? value : 42 + stage);
            }
            const Instruction code[] = {
                {op, 2, 0, 0, flags},
                {Op::Halt},
            };
            R::ReadOnlyBufferSet cv{bindings, cpu_storage[stage], cpu_storage[stage],
                                    {}, nullptr, &cpu_domain};
            R::ReadOnlyBufferSet gv{bindings, gpu_storage[stage], gpu_storage[stage],
                                    {}, nullptr, &gpu_domain};
            auto actual_cpu = cpu_storage[stage];
            std::vector<RawBufferView> views;
            for (const auto& binding : bindings)
                views.push_back({binding.descriptor,
                    std::span{actual_cpu}.subspan(binding.first, binding.count),
                    binding.sgpr, binding.kind});
            const auto status = cpu.Run(code, 4, views);
            assert(status == Status::Halted);
            assert(actual_cpu[count] == 1 && actual_cpu[count + 1] == 0 &&
                   actual_cpu[count + 2] == DrawTraceImageTag &&
                   actual_cpu[count + 3] == 2 + x * 4 &&
                   actual_cpu[count + 4] == (op == Op::ImageAtomic2D ?
                       DrawImageAtomicAccess(DecodeBufferImageAtomic(flags & 15u), flags & 16u,
                           bindings[0].descriptor[1], bindings[0].descriptor[3]) :
                       writes ? DrawTraceStore : DrawTraceRead));
            auto packed = Gpu::PackWorkgroup(invocations, gpu, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, bindings, gv.storage));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            device.Execute(vm, {Gpu::AbiVersion, 1, invocations, 0, Word(std::size(code)),
                                4, Word(gv.storage.size()), 0, Word(bindings.size()), 0});
            const auto expected = Gpu::PackWorkgroup(invocations, cpu, status);
            assert(std::equal(expected.begin(), expected.end(), state.mapped));
            const auto actual_gpu = std::span{state.mapped + gw + 3 * Gpu::RawBufferHeader,
                                               actual_cpu.size()};
            assert(std::ranges::equal(actual_cpu, actual_gpu));
            const auto before_cpu = cpu_storage, before_gpu = gpu_storage;
            assert(cv.AcceptOutput(actual_cpu) == admitted);
            assert(gv.AcceptOutput(actual_gpu) == admitted);
            assert(cpu_storage == gpu_storage);
            if (!admitted)
                assert(cpu_storage == before_cpu && gpu_storage == before_gpu);
            assert(cpu_storage[stage][count] == 0);
            ++checks;
        };
        if (mode >= 9) {
            const Word swap = EncodeBufferImageAtomic(AtomicFunction::Swap);
            run(0, Op::ImageStore2D, 1, 0, true, 42);
            const bool exchange = mode >= 11;
            const bool equal = mode == 9 || mode == 11;
            run(1, exchange ? Op::ImageAtomic2D : Op::ImageStore2D,
                exchange ? swap : 1u, 0, equal, equal ? 42u : 43u);
            assert(cpu_storage[0][2] == 42);
        } else if (mode < 4) {
            run(0, mode != 1 && mode != 2 ? Op::ImageStore2D : Op::ImageLoad2D,
                1, 0, true);
            run(1, mode != 2 && mode != 3 ? Op::ImageStore2D : Op::ImageLoad2D,
                1, mode == 0 ? 1u : 0u, mode == 0 || mode == 2);
        } else {
            const Word add = EncodeBufferImageAtomic(AtomicFunction::Add);
            const Word sub = EncodeBufferImageAtomic(AtomicFunction::Sub);
            const Word min = EncodeBufferImageAtomic(AtomicFunction::MinU);
            run(0, Op::ImageAtomic2D, add, 0, true);
            switch (mode) {
            case 4: run(1, Op::ImageAtomic2D, sub, 0, true); break;
            case 5: run(1, Op::ImageAtomic2D, min, 0, false); break;
            case 6: run(1, Op::ImageAtomic2D, add | 16u, 0, false); break;
            case 7: run(1, Op::ImageLoad2D, 1, 0, false); break;
            case 8: run(1, Op::ImageAtomic2D, add, 0, true); break;
            }
            assert(cpu_storage[0][2] == (mode == 4 ? Word(-1) : mode == 8 ? 85u : 42u));
        }
    }
    return checks;
}

static unsigned TestIndependentImageViews(Device& device, Vulkan::VirtualWaveReference& vm) {
    using K = ResourceKind;
    using Layout = ImageSnapshotLayout;
    const auto first = Layout::Create(2, 2, 2, Layout::Kind::Array2D, 2);
    const auto second = Layout::Create(2, 2, 1, Layout::Kind::Array2D, 2);
    assert(first && second);
    const Word split = first->words;
    const Word total = split + second->words;
    constexpr std::array<Word, 8> a{1, 2, 3, 4, 5, 6, 7, 8};
    constexpr std::array<Word, 8> b{1, 2, 3, 4, 5, 9, 7, 8};
    constexpr Word control = ImageArrayView | ImageMipOperand | 1u;
    unsigned checks = 0;
    for (bool second_writable : {false, true}) {
        for (bool reverse : {false, true}) {
            for (Word mip : {0u, 1u}) {
                std::vector<Word> data(total);
                const auto seed = [&](const Layout& layout, Word start, Word base) {
                    const auto header = layout.Header();
                    std::ranges::copy(header, data.begin() + start);
                    for (Word m = 0; m < layout.levels; ++m)
                        for (Word z = 0; z < layout.Slices(m); ++z)
                            for (Word y = 0; y < layout.Height(m); ++y)
                                for (Word x = 0; x < layout.Width(m); ++x) {
                                    const Word at = start + *layout.Texel(m, x, y, z);
                                    data[at] = base + 1000 * m + 100 * z + 10 * y + x;
                                    data[at + 1] = 0;
                                    data[at + 2] = 0;
                                    data[at + 3] = 1;
                                }
                };
                seed(*first, 0, 10000);
                seed(*second, split, 20000);
                auto expected_pixels = data;
                const Gpu::RawBinding bindings[] = {
                    {{a[0],a[1],a[2],a[3]},0,split,0,K::ImageWriteLow},
                    {{a[4],a[5],a[6],a[7]},0,split,4,K::ImageWriteHigh},
                    {{b[0],b[1],b[2],b[3]},split,second->words,8,
                     second_writable ? K::ImageWriteLow : K::ImageLow},
                    {{b[4],b[5],b[6],b[7]},split,second->words,12,
                     second_writable ? K::ImageWriteHigh : K::ImageHigh},
                };
                RawBufferView views[] = {
                    {bindings[0].descriptor,std::span{data}.first(split),0,bindings[0].kind},
                    {bindings[1].descriptor,std::span{data}.first(split),4,bindings[1].kind},
                    {bindings[2].descriptor,std::span{data}.subspan(split),8,bindings[2].kind},
                    {bindings[3].descriptor,std::span{data}.subspan(split),12,bindings[3].kind},
                };
                WorkgroupState group(64, 0);
                auto& wave = group.Waves()[0];
                wave.exec = LaneBit(31) | LaneBit(32);
                for (Word k = 0; k < 8; ++k) {
                    wave.SetScalar(k, a[k]);
                    wave.SetScalar(8 + k, b[k]);
                }
                for (Word lane : {31u, 32u}) {
                    const Word z = lane - 31;
                    const Word x = mip ? 0u : z;
                    wave.SetVector(0, lane, x);
                    wave.SetVector(1, lane, 0);
                    wave.SetVector(2, lane, z);
                    wave.SetVector(3, lane, mip);
                    wave.SetVector(4, lane, x);
                    wave.SetVector(5, lane, 0);
                    wave.SetVector(6, lane, 0);
                    wave.SetVector(7, lane, mip);
                    wave.SetVector(8, lane, 77);
                    wave.SetVector(9, lane, 88);
                    expected_pixels[*first->Texel(mip, x, 0, z)] = 77;
                    if (second_writable)
                        expected_pixels[split + *second->Texel(mip, x, 0, 0)] = 88;
                }
                std::vector<Instruction> code{
                    {Op::ImageLoad2D,10,0,0,control},
                    {Op::ImageLoad2D,11,4,8,control},
                };
                const Instruction store_a{Op::ImageStore2D,8,0,0,control};
                const Instruction store_b{Op::ImageStore2D,9,4,8,control};
                if (reverse && second_writable)
                    code.push_back(store_b);
                code.push_back(store_a);
                if (!reverse && second_writable)
                    code.push_back(store_b);
                code.push_back({Op::ImageLoad2D,12,0,0,control});
                code.push_back({Op::ImageLoad2D,13,4,8,control});
                code.push_back({Op::Halt});
                auto initial = Gpu::PackWorkgroup(64, group, Status::Advanced);
                assert(Gpu::AppendRawBuffers(initial, bindings, data));
                Buffer program(device, Gpu::PackProgram(code)), state(device, initial);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                assert(group.Run(code, 16, std::span{views}) == Status::Halted);
                assert(data == expected_pixels);
                for (Word lane : {31u, 32u}) {
                    const Word z = lane - 31;
                    const Word x = mip ? 0u : z;
                    assert(wave.vgpr[10][lane] == 10000 + 1000*mip + 100*z + x);
                    assert(wave.vgpr[11][lane] == 20000 + 1000*mip + x);
                    assert(wave.vgpr[12][lane] == 77);
                    assert(wave.vgpr[13][lane] == (second_writable ? 88u : 20000 + 1000*mip + x));
                }
                auto expected = Gpu::PackWorkgroup(64, group, Status::Halted);
                assert(Gpu::AppendRawBuffers(expected, bindings, data));
                device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0,
                                    static_cast<Word>(code.size()), 16, total, 0, 4});
                assert(std::equal(expected.begin(), expected.end(), state.mapped));
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestCoherentImageAliases(Device& device, Vulkan::VirtualWaveReference& vm) {
    using K = ResourceKind;
    using Layout = ImageSnapshotLayout;
    using Flat = FlatImageSnapshot;
    const auto descriptor = [](bool one_d, Word base_mip, Word first, Word last) {
        return Flat::Descriptor{0x100u,0u,3u | ((one_d ? 0u : 3u) << 14u),
            ((one_d ? 12u : 13u) << 28u) | (2u << 16u) | (base_mip << 12u),
            3u,first | (last << 13u),0u,0u};
    };
    enum class Case { ReadOnly, ReadWrite, AtomicCollision, StoreCollision, Stale, BadHeader,
                      ReadOnlyStore };
    unsigned checks = 0;
    for (bool one_d : {false, true}) {
        const auto kind = one_d ? Layout::Kind::Array1D : Layout::Kind::Array2D;
        const Word coords = one_d ? 2u : 3u;
        const auto a = Layout::Create(4,one_d?1u:4u,3,kind,3);
        const auto b = Layout::Create(2,one_d?1u:2u,3,kind,2);
        const auto c = Layout::Create(4,one_d?1u:4u,1,kind,3);
        assert(a && b && c);
        const auto da = descriptor(one_d,0,0,2);
        const auto db = descriptor(one_d,1,1,3);
        const auto dc = descriptor(one_d,0,3,3);
        const Word bfirst = a->words, cfirst = bfirst + b->words;
        for (auto scenario : {Case::ReadOnly,Case::ReadWrite,Case::AtomicCollision,
                              Case::StoreCollision,Case::Stale,Case::BadHeader,Case::ReadOnlyStore}) {
            for (bool reverse : {false,true}) {
                const bool bw = scenario == Case::ReadWrite || scenario == Case::AtomicCollision;
                const bool same = scenario == Case::AtomicCollision || scenario == Case::StoreCollision;
                std::vector<Word> data(cfirst+c->words);
                const auto seed = [&](const Layout& layout, Word first, Word bm, Word bl) {
                    const auto header = layout.Header();
                    std::ranges::copy(header,data.begin()+first);
                    for (Word m=0;m<layout.levels;++m)
                        for (Word z=0;z<layout.Slices(m);++z)
                            for (Word y=0;y<layout.Height(m);++y)
                                for (Word x=0;x<layout.Width(m);++x) {
                                    const Word at=first+*layout.Texel(m,x,y,z);
                                    data[at]=10000u*(m+bm)+1000u*(z+bl)+10u*y+x;
                                    data[at+1]=0x11111111u;
                                    data[at+2]=0x22222222u;
                                    data[at+3]=0x33333333u;
                                }
                };
                seed(*a,0,0,0);
                seed(*b,bfirst,1,1);
                seed(*c,cfirst,0,3);
                assert(Flat::FromDescriptor(da,std::span{data}.first(a->words)));
                assert(Flat::FromDescriptor(db,std::span{data}.subspan(bfirst,b->words)));
                if (scenario==Case::Stale)
                    data[bfirst+*b->Texel(0,0,0,0)]^=1u;
                if (scenario==Case::BadHeader)
                    data[bfirst+3]=Word(Layout::Kind::Cube);
                const auto original=data;
                auto expected_pixels=data;
                std::vector<Gpu::RawBinding> bindings;
                const auto bind = [&](const Flat::Descriptor& d,Word first,Word count,
                                      Word sgpr,bool writable) {
                    std::array<Word,4> low{},high{};
                    std::copy_n(d.begin(),4,low.begin());
                    std::copy_n(d.begin()+4,4,high.begin());
                    bindings.push_back({low,first,count,sgpr,writable?K::ImageWriteLow:K::ImageLow});
                    bindings.back().image_alias=true;
                    bindings.push_back({high,first,count,sgpr+4,writable?K::ImageWriteHigh:K::ImageHigh});
                    bindings.back().image_alias=true;
                };
                if (reverse) {
                    bind(db,bfirst,b->words,8,bw);
                    bind(dc,cfirst,c->words,16,false);
                    bind(da,0,a->words,0,true);
                } else {
                    bind(da,0,a->words,0,true);
                    bind(db,bfirst,b->words,8,bw);
                    bind(dc,cfirst,c->words,16,false);
                }
                // Duplicate SGPR binding to the same canonical snapshot
                // must never apply an atomic operation a second time.
                bind(db,bfirst,b->words,24,false);
                std::vector<RawBufferView> views;
                for (const auto& binding:bindings)
                    views.push_back({binding.descriptor,
                        std::span{data}.subspan(binding.first,binding.count),binding.sgpr,
                        binding.kind,false,0,false,true});
                WorkgroupState group(64,0);
                auto& wave=group.Waves()[0];
                wave.exec=LaneBit(31)|LaneBit(32);
                for (Word k=0;k<8;++k) {
                    wave.SetScalar(k,da[k]);
                    wave.SetScalar(8+k,db[k]);
                    wave.SetScalar(16+k,dc[k]);
                    wave.SetScalar(24+k,db[k]);
                }
                for (Word lane:{31u,32u}) {
                    const Word x=same?0u:lane-31;
                    // Both views address the same physical texels in
                    // mip 1, layer 1, despite different local tuples.
                    wave.SetVector(0,lane,x);
                    if (!one_d) wave.SetVector(1,lane,0);
                    wave.SetVector(coords-1,lane,1);
                    wave.SetVector(coords,lane,1);
                    wave.SetVector(4,lane,x);
                    if (!one_d) wave.SetVector(5,lane,0);
                    wave.SetVector(4+coords-1,lane,0);
                    wave.SetVector(4+coords,lane,0);
                    wave.SetVector(8,lane,scenario==Case::StoreCollision?100u+lane:100u);
                    wave.SetVector(9,lane,1u);
                    wave.SetVector(10,lane,0xdeadbeefu);
                    wave.SetVector(11,lane,0xdeadbeefu);
                    wave.SetVector(12,lane,0xdeadbeefu);
                    wave.SetVector(13,lane,0xdeadbeefu);
                }
                const Word flags=ImageArrayView|ImageMipOperand|1u;
                std::vector<Instruction> code;
                if (scenario==Case::ReadOnlyStore) {
                    code.push_back({Op::ImageStore2D,8,4,8,flags});
                } else {
                    code.push_back({Op::ImageStore2D,8,0,0,flags});
                    code.push_back({Op::ImageLoad2D,10,4,8,flags});
                    code.push_back({Op::ImageLoad2D,11,4,24,flags});
                    if (bw)
                        code.push_back({Op::ImageAtomic2D,9,4,8,
                            ImageArrayView|Word(AtomicFunction::Add)|16u});
                    code.push_back({Op::ImageLoad2D,12,0,0,flags});
                    code.push_back({Op::ImageLoad2D,13,4,8,flags});
                }
                code.push_back({Op::Halt});
                auto initial=Gpu::PackWorkgroup(64,group,Status::Advanced);
                assert(Gpu::AppendRawBuffers(initial,bindings,data));
                Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
                assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                const auto status=scenario==Case::StoreCollision?Status::ConflictingWrites:
                    scenario==Case::Stale||scenario==Case::BadHeader||scenario==Case::ReadOnlyStore?
                    Status::MemoryFault:Status::Halted;
                assert(group.Run(code,16,std::span{views})==status);
                if (status==Status::Halted) {
                    for (Word lane:{31u,32u}) {
                        const Word x=same?0u:lane-31;
                        const Word result=bw?(same?102u:101u):100u;
                        expected_pixels[*a->Texel(1,x,0,1)]=result;
                        expected_pixels[bfirst+*b->Texel(0,x,0,0)]=result;
                        assert(wave.vgpr[10][lane]==100u && wave.vgpr[11][lane]==100u);
                        assert(wave.vgpr[12][lane]==result && wave.vgpr[13][lane]==result);
                        if (bw)
                            assert(wave.vgpr[9][lane]==(same && lane==32?101u:100u));
                    }
                } else {
                    assert(wave.vgpr[9][31]==1u && wave.vgpr[9][32]==1u);
                    assert(wave.vgpr[10][31]==0xdeadbeefu && wave.vgpr[10][32]==0xdeadbeefu);
                }
                assert(data==expected_pixels);
                assert(std::ranges::equal(std::span{data}.subspan(cfirst),
                                          std::span{original}.subspan(cfirst)));
                auto expected=Gpu::PackWorkgroup(64,group,status);
                assert(Gpu::AppendRawBuffers(expected,bindings,data));
                device.Execute(vm,{Gpu::AbiVersion,1,64,0,Word(code.size()),16,
                                   Word(data.size()),0,Word(bindings.size())});
                assert(std::equal(expected.begin(),expected.end(),state.mapped));
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestFormattedStorageImageWrites(Device& device, Vulkan::VirtualWaveReference& vm) {
    using Layout = ImageSnapshotLayout;
    using K = ResourceKind;
    using Descriptor = FlatImageSnapshot::Descriptor;
    struct FormatCase {
        Word data, number, components;
        std::array<Word,4> input;
    };
    const FormatCase formats[] = {
        {1,0,1,{0x3f000000u,0,0,0}},
        {2,0,1,{0x3eaaaaabu,0,0,0}},
        {3,0,2,{0x3f000000u,0xbf800000u,0,0}},
        {5,0,2,{0x3eaaaaabu,0x40000000u,0,0}},
        {10,0,4,{0x3f000000u,0x3e800000u,0x40000000u,0xbf800000u}},
        {12,0,4,{0x3f000000u,0x3eaaaaabu,0x3f800000u,0x3dcccccd}},
        {14,0,4,{0x3f000000u,0x3e800000u,0x40000000u,0xbf800000u}},
        {14,1,4,{0x3f000000u,0x3e800000u,0x40000000u,0xbf800000u}},
        {2,7,1,{0x3f801000u,0,0,0}},
        {5,7,2,{0xbf803000u,0x00000001u,0,0}},
        {12,7,4,{0x3f803000u,0x3dcccccd,0x80000000u,0x3f000000u}},
        {9,0,4,{0x3f000000u,0x3eaaaaabu,0x3f800000u,0x3f000000u}},
        {6,7,3,{0x3f812345u,0x3eaaaaabu,0x3f123456u,0}},
        {1,4,1,{255u,0,0,0}},
        {1,5,1,{0xffffff80u,0,0,0}},
        {2,4,1,{65535u,0,0,0}},
        {2,5,1,{0xffff8000u,0,0,0}},
        {3,4,2,{255u,127u,0,0}},
        {3,5,2,{0xffffff80u,127u,0,0}},
        {5,4,2,{65535u,32767u,0,0}},
        {5,5,2,{0xffff8000u,32767u,0,0}},
        {10,4,4,{255u,1u,127u,255u}},
        {10,5,4,{0xffffff80u,127u,0xffffffffu,1u}},
        {12,4,4,{65535u,1u,32767u,65535u}},
        {12,5,4,{0xffff8000u,32767u,0xffffffffu,1u}},
        {9,4,4,{1023u,511u,1u,3u}},
        {9,5,4,{0xfffffe00u,511u,0xffffffffu,1u}},
    };
    enum class Scenario { Store, Shared, CollisionSame, CollisionDifferent, PartialFirst,
                          PartialPrefix, PartialPrefix3, NaN, Infinity, WrongMask,
                          WrongCoordinate };
    unsigned checks=0;
    for (const auto& test:formats) {
        const Word descriptor1=(test.data<<20u)|(test.number<<26u);
        const auto codec=StorageImageFormat::Decode(descriptor1);
        assert(codec && codec->format.components==test.components);
        const Word mask=(1u<<test.components)-1u;
        const Descriptor da{0x100u,descriptor1,3u|(3u<<14u),
                            (13u<<28u)|(1u<<16u),1u,1u<<13u,0,0};
        const Descriptor db{0x100u,descriptor1,3u|(3u<<14u),
                            (13u<<28u)|(1u<<16u)|(1u<<12u),1u,1u|(1u<<13u),0,0};
        const auto al=Layout::Create(4,4,2,Layout::Kind::Array2D,2);
        const auto bl=Layout::Create(2,2,1,Layout::Kind::Array2D,1);
        assert(al && bl);
        const Word split=al->words;
        for (auto scenario:{Scenario::Store,Scenario::Shared,Scenario::CollisionSame,
                            Scenario::CollisionDifferent,Scenario::PartialFirst,
                            Scenario::PartialPrefix,Scenario::PartialPrefix3,Scenario::NaN,
                            Scenario::Infinity,Scenario::WrongMask,Scenario::WrongCoordinate}) {
            const Word partial_mask = scenario==Scenario::PartialFirst ? 1u :
                                      scenario==Scenario::PartialPrefix ? 3u : 7u;
            const Word partial_components=static_cast<Word>(std::popcount(partial_mask));
            const bool partial = scenario==Scenario::PartialFirst ||
                                 scenario==Scenario::PartialPrefix ||
                                 scenario==Scenario::PartialPrefix3;
            if (partial && partial_components>=test.components)
                continue;
            if (test.data == 14 && test.number <= 1 &&
                (scenario == Scenario::NaN || scenario == Scenario::Infinity))
                continue;
            const bool shared=scenario!=Scenario::Store;
            const bool collision=scenario==Scenario::CollisionSame ||
                                 scenario==Scenario::CollisionDifferent;
            const bool success=scenario==Scenario::Store || scenario==Scenario::Shared ||
                               scenario==Scenario::CollisionSame ||
                               partial;
            std::vector<Word> pixels(split+(shared?bl->words:0u));
            const auto seed=[&](const Layout& layout,Word first) {
                const auto header=layout.Header();
                std::ranges::copy(header,pixels.begin()+first);
                for (Word at=first+layout.HeaderWords();at<first+layout.words;at+=4)
                    pixels[at+3]=test.components==4?0u:codec->MissingComponent(3);
            };
            seed(*al,0);
            if (shared) seed(*bl,split);
            auto expected_pixels=pixels;
            std::vector<Gpu::RawBinding> bindings;
            const auto bind=[&](const Descriptor& d,Word first,Word count,Word sgpr,bool write) {
                std::array<Word,4> low{},high{};
                std::copy_n(d.begin(),4,low.begin());
                std::copy_n(d.begin()+4,4,high.begin());
                bindings.push_back({low,first,count,sgpr,write?K::ImageWriteLow:K::ImageLow});
                bindings.back().image_alias=shared;
                bindings.push_back({high,first,count,sgpr+4,write?K::ImageWriteHigh:K::ImageHigh});
                bindings.back().image_alias=shared;
            };
            bind(da,0,split,0,true);
            if(shared)bind(db,split,bl->words,8,false);
            std::vector<RawBufferView> views;
            for(const auto& binding:bindings)
                views.push_back({binding.descriptor,std::span{pixels}.subspan(binding.first,
                    binding.count),binding.sgpr,binding.kind,false,0,false,binding.image_alias});
            WorkgroupState group(64,0);
            auto& wave=group.Waves()[0];
            wave.exec=LaneBit(31)|LaneBit(32);
            for(Word k=0;k<8;++k) {
                wave.SetScalar(k,da[k]);
                wave.SetScalar(8+k,db[k]);
            }
            // Clamp-to-edge, point sampling at view-relative mip zero.
            wave.SetScalar(16,2u|(2u<<3u)|(2u<<6u));
            wave.SetScalar(17,0);
            wave.SetScalar(18,0);
            wave.SetScalar(19,0);
            const Word write_mask=scenario==Scenario::WrongMask ? 1u << test.components :
                                  partial ? partial_mask : mask;
            const Word write_components=static_cast<Word>(std::popcount(write_mask));
            for(Word lane:{31u,32u}) {
                const bool last=lane==32u;
                const Word x=collision?0u:lane-31u;
                wave.SetVector(0,lane,last&&scenario==Scenario::WrongCoordinate?2u:x);
                wave.SetVector(1,lane,0);
                wave.SetVector(2,lane,1);
                wave.SetVector(3,lane,1);
                wave.SetVector(4,lane,x);
                wave.SetVector(5,lane,0);
                wave.SetVector(6,lane,0);
                wave.SetVector(7,lane,0);
                auto values=test.input;
                if(last && scenario==Scenario::NaN)values[0]=0x7fc00000u;
                if(last && scenario==Scenario::Infinity)values[0]=0x7f800000u;
                if(last && scenario==Scenario::CollisionDifferent)values[0]=0;
                if(last && scenario==Scenario::CollisionSame) {
                    // Two distinct binary32 source operands that collapse
                    // to the same stored representation are not a conflict.
                    for(Word c=0;c<test.components;++c) {
                        const auto next=codec->Canonical(values[c]^1u,c);
                        if(next && next==codec->Canonical(values[c],c))
                            values[c]^=1u;
                    }
                }
                for(Word c=0;c<test.components;++c)wave.SetVector(8+c,lane,values[c]);
                for(Word c=0;c<4;++c) {
                    wave.SetVector(16+c,lane,0xdeadbeefu);
                    wave.SetVector(20+c,lane,0xdeadbeefu);
                    wave.SetVector(24+c,lane,0xdeadbeefu);
                }
                // Normalized coordinates at the centers of the shared
                // mip's two x texels; array layer is view-relative.
                wave.SetVector(28,lane,x?0x3f400000u:0x3e800000u);
                wave.SetVector(29,lane,0x3e800000u);
                wave.SetVector(30,lane,0);
                if(success) {
                    assert(codec->Convert(values,write_mask));
                    const Word ai=*al->Texel(1,x,0,1);
                    for(Word c=0;c<write_components;++c)
                        expected_pixels[ai+c]=values[c];
                    if(shared) {
                        const Word bi=split+*bl->Texel(0,x,0,0);
                        for(Word c=0;c<write_components;++c)
                            expected_pixels[bi+c]=values[c];
                    }
                }
            }
            const Word flags=ImageArrayView|ImageMipOperand;
            std::vector<Instruction> code{
                {Op::ImageStore2D,8,0,0,flags|write_mask},
                {Op::ImageLoad2D,16,0,0,flags|mask},
            };
            if(shared) {
                code.push_back({Op::ImageLoad2D,20,4,8,flags|mask});
                if(test.components==4 && !codec->Integer())
                    code.push_back({Op::ImageLoad2D,24,28,8,
                        ImageArrayView|16u|128u|(16u<<8u)|15u});
            }
            code.push_back({Op::Halt});
            auto initial=Gpu::PackWorkgroup(64,group,Status::Advanced);
            assert(Gpu::AppendRawBuffers(initial,bindings,pixels));
            Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
            assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
            const auto status=success?Status::Halted:
                scenario==Scenario::CollisionDifferent?Status::ConflictingWrites:
                scenario==Scenario::WrongCoordinate?Status::MemoryFault:
                scenario==Scenario::WrongMask?Status::InvalidProgram:Status::UndefinedInput;
            assert(group.Run(code,16,std::span{views})==status);
            assert(pixels==expected_pixels);
            for(Word lane:{31u,32u})for(Word c=0;c<test.components;++c) {
                const Word x=collision?0u:lane-31u;
                const Word expected=success?expected_pixels[*al->Texel(1,x,0,1)+c]:0xdeadbeefu;
                assert(wave.vgpr[16+c][lane]==expected);
                if(shared)assert(wave.vgpr[20+c][lane]==expected);
                if(shared&&test.components==4&&!codec->Integer())assert(wave.vgpr[24+c][lane]==expected);
            }
            auto expected=Gpu::PackWorkgroup(64,group,status);
            assert(Gpu::AppendRawBuffers(expected,bindings,pixels));
            device.Execute(vm,{Gpu::AbiVersion,1,64,0,Word(code.size()),16,
                               Word(pixels.size()),0,Word(bindings.size())});
            assert(std::equal(expected.begin(),expected.end(),state.mapped));
            ++checks;
        }
    }
    return checks;
}

static unsigned TestRaw32ImageReinterpretation(Device& device, Vulkan::VirtualWaveReference& vm) {
    using Layout = ImageSnapshotLayout;
    using K = ResourceKind;
    using Flat = FlatImageSnapshot;
    struct Format {
        Word data, components;
    };
    const Format formats[]={{4,1},{11,2},{14,4}};
    unsigned checks=0;
    for(const auto format:formats)for(Word a_number:{4u,5u,7u})
        for(Word b_number:{4u,5u,7u}) {
        if(a_number==b_number)continue;
        const auto descriptor=[&](Word number,Word bm,Word bl,Word ll) {
            return Flat::Descriptor{0x100u,(format.data<<20u)|(number<<26u),3u|(3u<<14u),
                (13u<<28u)|(2u<<16u)|(bm<<12u),2u,bl|(ll<<13u),0u,0u};
        };
        const auto da=descriptor(a_number,0,0,1);
        const auto db=descriptor(b_number,1,1,2);
        const auto dc=descriptor(4,1,1,2);
        assert(Flat::Raw32Components(da)==format.components);
        assert(Flat::RawBackingDescriptor(da)==Flat::RawBackingDescriptor(db));
        assert(Flat::BackingDescriptor(da)!=Flat::BackingDescriptor(db));
        const auto al=Layout::Create(4,4,2,Layout::Kind::Array2D,3);
        const auto bl=Layout::Create(2,2,2,Layout::Kind::Array2D,2);
        assert(al&&bl);
        const bool third=b_number!=4u && a_number!=4u;
        const Word split=al->words, cfirst=split+bl->words;
        const Word mask=(1u<<format.components)-1u;
        for(bool reverse:{false,true})for(bool writes_b:{false,true}) {
            std::vector<Word> pixels(cfirst+(third?bl->words:0u));
            const auto seed=[&](const Layout& layout,Word first,Word bm,Word blayer) {
                const auto header=layout.Header();
                std::ranges::copy(header,pixels.begin()+first);
                for(Word m=0;m<layout.levels;++m)
                    for(Word z=0;z<layout.slices;++z)
                        for(Word y=0;y<layout.Height(m);++y)
                            for(Word x=0;x<layout.Width(m);++x) {
                                const Word at=first+*layout.Texel(m,x,y,z);
                                for(Word c=0;c<4;++c)
                                    pixels[at+c]=c<format.components?
                                        0x12340000u+1000u*(m+bm)+100u*(z+blayer)+10u*y+x+c:
                                        (c==3?1u:0u);
                            }
            };
            seed(*al,0,0,0);
            seed(*bl,split,1,1);
            if(third)seed(*bl,cfirst,1,1);
            auto expected_pixels=pixels;
            std::vector<Gpu::RawBinding> bindings;
            const auto bind=[&](const Flat::Descriptor& d,Word first,Word count,Word sgpr,bool write) {
                std::array<Word,4> lo{},hi{};
                std::copy_n(d.begin(),4,lo.begin());std::copy_n(d.begin()+4,4,hi.begin());
                bindings.push_back({lo,first,count,sgpr,write?K::ImageWriteLow:K::ImageLow});
                bindings.back().image_alias=true;
                bindings.push_back({hi,first,count,sgpr+4,write?K::ImageWriteHigh:K::ImageHigh});
                bindings.back().image_alias=true;
            };
            if(reverse) {
                bind(db,split,bl->words,8,writes_b);
                if(third)bind(dc,cfirst,bl->words,16,false);
                bind(da,0,split,0,true);
            } else {
                bind(da,0,split,0,true);
                bind(db,split,bl->words,8,writes_b);
                if(third)bind(dc,cfirst,bl->words,16,false);
            }
            std::vector<RawBufferView> views;
            for(const auto& binding:bindings)
                views.push_back({binding.descriptor,std::span{pixels}.subspan(binding.first,
                    binding.count),binding.sgpr,binding.kind,false,0,false,true});
            WorkgroupState group(64,0);
            auto& wave=group.Waves()[0];
            wave.exec=LaneBit(31)|LaneBit(32);
            for(Word k=0;k<8;++k) {
                wave.SetScalar(k,da[k]);
                wave.SetScalar(8+k,db[k]);
                wave.SetScalar(16+k,dc[k]);
            }
            const std::array<Word,4> first_bits{0x7fc01234u,0x80000000u,0xffffffffu,0x3f800000u};
            const std::array<Word,4> second_bits{0xdeadbeefu,0x7f800000u,0x00000001u,0x80000000u};
            for(Word lane:{31u,32u}) {
                const Word x=lane-31u;
                wave.SetVector(0,lane,x);
                wave.SetVector(1,lane,0);
                wave.SetVector(2,lane,1);
                wave.SetVector(3,lane,1);
                wave.SetVector(4,lane,x);
                wave.SetVector(5,lane,0);
                wave.SetVector(6,lane,0);
                wave.SetVector(7,lane,0);
                for(Word c=0;c<format.components;++c) {
                    wave.SetVector(8+c,lane,first_bits[c]+x);
                    wave.SetVector(12+c,lane,second_bits[c]+x);
                    const Word result=(writes_b?second_bits[c]:first_bits[c])+x;
                    expected_pixels[*al->Texel(1,x,0,1)+c]=result;
                    expected_pixels[split+*bl->Texel(0,x,0,0)+c]=result;
                    if(third)expected_pixels[cfirst+*bl->Texel(0,x,0,0)+c]=result;
                }
            }
            const Word flags=ImageArrayView|ImageMipOperand|mask;
            std::vector<Instruction> code{
                {Op::ImageStore2D,8,0,0,flags},
                {Op::ImageLoad2D,16,4,8,flags},
            };
            if(writes_b)code.push_back({Op::ImageStore2D,12,4,8,flags});
            code.push_back({Op::ImageLoad2D,20,0,0,flags});
            if(third)code.push_back({Op::ImageLoad2D,24,4,16,flags});
            code.push_back({Op::Halt});
            auto initial=Gpu::PackWorkgroup(64,group,Status::Advanced);
            assert(Gpu::AppendRawBuffers(initial,bindings,pixels));
            Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
            assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
            assert(group.Run(code,16,std::span{views})==Status::Halted);
            assert(pixels==expected_pixels);
            for(Word lane:{31u,32u})for(Word c=0;c<format.components;++c) {
                const Word x=lane-31u;
                assert(wave.vgpr[16+c][lane]==first_bits[c]+x);
                const Word result=(writes_b?second_bits[c]:first_bits[c])+x;
                assert(wave.vgpr[20+c][lane]==result);
                if(third)assert(wave.vgpr[24+c][lane]==result);
            }
            auto expected=Gpu::PackWorkgroup(64,group,Status::Halted);
            assert(Gpu::AppendRawBuffers(expected,bindings,pixels));
            device.Execute(vm,{Gpu::AbiVersion,1,64,0,Word(code.size()),16,
                Word(pixels.size()),0,Word(bindings.size())});
            assert(std::equal(expected.begin(),expected.end(),state.mapped));
            ++checks;
        }
    }
    return checks;
}

static unsigned TestConvertedImageReinterpretation(Device& device,
                                                   Vulkan::VirtualWaveReference& vm) {
    using Flat = FlatImageSnapshot;
    using Layout = ImageSnapshotLayout;
    using K = ResourceKind;
    struct Format {
        Word data, number;
        Word Word1() const { return (data << 20u) | (number << 26u); }
    };
    struct Case { Format a, b; };
    const Case cases[] = {
        {{1,0},{1,4}}, {{1,4},{1,5}},
        {{2,4},{3,0}}, {{3,5},{2,0}},
        {{4,4},{10,0}}, {{4,7},{10,5}},
        {{5,0},{9,4}}, {{9,5},{10,0}},
        {{10,4},{4,5}}, {{12,0},{11,7}},
        {{11,4},{12,5}}, {{14,7},{14,4}},
    };
    enum class Scenario { ReadOnly, BothWrite, Stale, Atomic };
    unsigned checks = 0;
    for (const auto& test : cases) {
        const auto ac = CoherentImageCodec::Decode(test.a.Word1());
        const auto bc = CoherentImageCodec::Decode(test.b.Word1());
        assert(ac && bc && ac->Bytes() == bc->Bytes());
        const Word amask = (1u << ac->codec.format.components) - 1u;
        const Word bmask = (1u << bc->codec.format.components) - 1u;
        const Flat::Descriptor da{0x100u,test.a.Word1(),3u|(3u<<14u),
                                  (13u<<28u)|(1u<<16u),1u,1u<<13u,0,0};
        const Flat::Descriptor db{0x100u,test.b.Word1(),3u|(3u<<14u),
                                  (13u<<28u)|(1u<<16u)|(1u<<12u),1u,1u|(1u<<13u),0,0};
        assert(Flat::CoherentBackingDescriptor(da) == Flat::CoherentBackingDescriptor(db));
        const auto al = Layout::Create(4,4,2,Layout::Kind::Array2D,2);
        const auto bl = Layout::Create(2,2,1,Layout::Kind::Array2D,1);
        assert(al && bl);
        const Word split = al->words;
        const auto physical = [&](Word m, Word x, Word y, Word z, Word seed) {
            std::array<std::uint8_t,16> bytes{};
            for (Word c = 0; c < ac->Bytes(); ++c)
                bytes[c] = static_cast<std::uint8_t>(seed + m*17u + x*23u + y*71u + z*91u + c*47u);
            return bytes;
        };
        for (bool reverse : {false,true})
            for (auto scenario : {Scenario::ReadOnly,Scenario::BothWrite,Scenario::Stale,Scenario::Atomic}) {
                if (scenario == Scenario::Atomic &&
                    !(test.a.data == 4u && (test.a.number == 4u || test.a.number == 5u)))
                    continue;
                const bool writes_b = scenario == Scenario::BothWrite;
                std::vector<Word> pixels(split + bl->words);
                const auto fill = [&](const Layout& layout, const CoherentImageCodec& codec,
                                      Word first, Word mip, Word layer) {
                    const auto header=layout.Header();
                    std::ranges::copy(header,pixels.begin()+first);
                    for (Word m=0;m<layout.levels;++m)
                        for (Word z=0;z<layout.slices;++z)
                            for (Word y=0;y<layout.Height(m);++y)
                                for (Word x=0;x<layout.Width(m);++x) {
                                    const auto bytes=physical(m+mip,x,y,z+layer,19);
                                    const auto value=codec.Decode(std::span{bytes}.first(codec.Bytes()));
                                    assert(value);
                                    std::ranges::copy(*value,pixels.begin()+first+*layout.Texel(m,x,y,z));
                                }
                };
                fill(*al,*ac,0,0,0);
                fill(*bl,*bc,split,1,1);
                if (scenario==Scenario::Stale) {
                    const auto bytes=physical(1,1,0,1,20);
                    const auto value=bc->Decode(std::span{bytes}.first(bc->Bytes()));
                    assert(value);
                    std::ranges::copy(*value,pixels.begin()+split+*bl->Texel(0,1,0,0));
                }
                auto expected_pixels=pixels;
                std::vector<Gpu::RawBinding> bindings;
                const auto bind=[&](const Flat::Descriptor& d,Word first,Word count,Word sgpr,bool write) {
                    std::array<Word,4> low{},high{};
                    std::copy_n(d.begin(),4,low.begin());
                    std::copy_n(d.begin()+4,4,high.begin());
                    bindings.push_back({low,first,count,sgpr,write?K::ImageWriteLow:K::ImageLow});
                    bindings.back().image_alias=true;
                    bindings.push_back({high,first,count,sgpr+4,write?K::ImageWriteHigh:K::ImageHigh});
                    bindings.back().image_alias=true;
                };
                if(reverse) {
                    bind(db,split,bl->words,8,writes_b);
                    bind(da,0,split,0,true);
                } else {
                    bind(da,0,split,0,true);
                    bind(db,split,bl->words,8,writes_b);
                }
                std::vector<RawBufferView> views;
                for (const auto& binding : bindings)
                    views.push_back({binding.descriptor,std::span{pixels}.subspan(binding.first,
                        binding.count),binding.sgpr,binding.kind,false,0,false,true});
                WorkgroupState group(64,0);
                auto& wave=group.Waves()[0];
                wave.exec=LaneBit(31)|LaneBit(32);
                const bool sample_peer = test.b.number==0u && scenario!=Scenario::Atomic;
                wave.SetScalar(16,2u|(2u<<3u)|(2u<<6u));
                wave.SetScalar(17,0);wave.SetScalar(18,0);wave.SetScalar(19,0);
                for (Word k=0;k<8;++k) {
                    wave.SetScalar(k,da[k]);wave.SetScalar(8+k,db[k]);
                }
                const bool atom=scenario==Scenario::Atomic;
                // Image atomics have no explicit mip operand. Use the
                // non-atomic cases for the shared mip, and keep the atomic
                // case in mip zero (outside the alias's view).
                std::array<std::array<Word,4>,2> first_read{},second_read{},last_read{};
                for (Word lane : {31u,32u}) {
                    const Word x=lane-31u;
                    wave.SetVector(0,lane,x);wave.SetVector(1,lane,0);
                    wave.SetVector(2,lane,1);wave.SetVector(3,lane,atom?0u:1u);
                    wave.SetVector(4,lane,x);wave.SetVector(5,lane,0);
                    wave.SetVector(6,lane,0);wave.SetVector(7,lane,0);
                    wave.SetVector(28,lane,x?0x3f400000u:0x3e800000u);
                    wave.SetVector(29,lane,0x3e800000u);
                    wave.SetVector(30,lane,0);
                    auto bytes=physical(1,x,0,1,201);
                    const auto av=ac->Decode(std::span{bytes}.first(ac->Bytes()));
                    const auto bv=bc->Decode(std::span{bytes}.first(bc->Bytes()));
                    assert(av && bv);
                    first_read[x]=*av;second_read[x]=*bv;
                    for (Word c=0;c<4;++c) {
                        wave.SetVector(8+c,lane,(*av)[c]);
                        wave.SetVector(16+c,lane,0xfeedfaceu);
                        wave.SetVector(20+c,lane,0xfeedfaceu);
                        wave.SetVector(24+c,lane,0xfeedfaceu);
                        wave.SetVector(32+c,lane,0xfeedfaceu);
                    }
                    bytes=physical(1,x,0,1,93);
                    const auto next_a=ac->Decode(std::span{bytes}.first(ac->Bytes()));
                    const auto next_b=bc->Decode(std::span{bytes}.first(bc->Bytes()));
                    assert(next_a && next_b);
                    for (Word c=0;c<4;++c)wave.SetVector(12+c,lane,(*next_b)[c]);
                    last_read[x]=writes_b?*next_a:*av;
                    if (scenario==Scenario::Stale)
                        continue;
                    const Word ai=*al->Texel(atom?0u:1u,x,0,1);
                    const Word bi=split+*bl->Texel(0,x,0,0);
                    if (atom) {
                        const Word old=pixels[ai];
                        wave.SetVector(8,lane,0xffffffffu);
                        last_read[x][0]=old+0xffffffffu;
                        expected_pixels[ai]=last_read[x][0];
                    } else {
                        std::ranges::copy(last_read[x],expected_pixels.begin()+ai);
                        const auto final_b=writes_b?*next_b:*bv;
                        std::ranges::copy(final_b,expected_pixels.begin()+bi);
                    }
                }
                const Word flags=ImageArrayView|ImageMipOperand;
                std::vector<Instruction> code;
                if (atom) {
                    code.push_back({Op::ImageAtomic2D,8,0,0,
                        ImageArrayView|16u|Word(AtomicFunction::Add)});
                    code.push_back({Op::ImageLoad2D,24,0,0,ImageArrayView|amask});
                } else {
                    code.push_back({Op::ImageStore2D,8,0,0,flags|amask});
                    code.push_back({Op::ImageLoad2D,16,0,0,flags|amask});
                    code.push_back({Op::ImageLoad2D,20,4,8,flags|bmask});
                    if(sample_peer)code.push_back({Op::ImageLoad2D,32,28,8,
                        ImageArrayView|16u|128u|(16u<<8u)|bmask});
                    if(writes_b)code.push_back({Op::ImageStore2D,12,4,8,flags|bmask});
                    code.push_back({Op::ImageLoad2D,24,0,0,flags|amask});
                }
                code.push_back({Op::Halt});
                auto initial=Gpu::PackWorkgroup(64,group,Status::Advanced);
                assert(Gpu::AppendRawBuffers(initial,bindings,pixels));
                Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
                assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                const auto status=scenario==Scenario::Stale?Status::MemoryFault:Status::Halted;
                assert(group.Run(code,16,std::span{views})==status);
                assert(pixels==expected_pixels);
                for (Word lane : {31u,32u}) {
                    const Word x=lane-31u;
                    for (Word c=0;c<ac->codec.format.components;++c) {
                        assert(wave.vgpr[24+c][lane]==(status==Status::Halted?
                            last_read[x][c]:0xfeedfaceu));
                        if(!atom)assert(wave.vgpr[16+c][lane]==(status==Status::Halted?
                            first_read[x][c]:0xfeedfaceu));
                    }
                    if(!atom)for (Word c=0;c<bc->codec.format.components;++c) {
                        assert(wave.vgpr[20+c][lane]==(status==Status::Halted?
                            second_read[x][c]:0xfeedfaceu));
                        if(sample_peer)assert(wave.vgpr[32+c][lane]==(status==Status::Halted?
                            second_read[x][c]:0xfeedfaceu));
                    }
                }
                auto expected=Gpu::PackWorkgroup(64,group,status);
                assert(Gpu::AppendRawBuffers(expected,bindings,pixels));
                device.Execute(vm,{Gpu::AbiVersion,1,64,0,Word(code.size()),16,
                    Word(pixels.size()),0,Word(bindings.size())});
                assert(std::equal(expected.begin(),expected.end(),state.mapped));
                ++checks;
            }
    }
    return checks;
}

static unsigned TestPackedImageTransfers(Device& device, Vulkan::VirtualWaveReference& vm) {
    using Layout = ImageSnapshotLayout;
    using K = ResourceKind;
    constexpr Word identity = 4u | (5u << 3) | (6u << 6) | (7u << 9);
    struct Case {
        Word data;
        Word number;
        std::array<Word,4> initial;
        std::array<Word,4> changed;
    };
    const Case cases[] = {
        {1, 4, {0x80, 0, 0, 0}, {0xfe, 0, 0, 0}},
        {2, 5, {0x8001, 0, 0, 0}, {0x7ffe, 0, 0, 0}},
        {3, 4, {0x807f, 0, 0, 0}, {0xfedc, 0, 0, 0}},
        {5, 7, {0x40003c00, 0, 0, 0}, {0x4400bc00, 0, 0, 0}},
        {9, 4, {0x837fde12, 0, 0, 0}, {0xa592c417, 0, 0, 0}},
        {10, 0, {0x010280ff, 0, 0, 0}, {0xdeadbeef, 0, 0, 0}},
        {12, 5, {0x80017fff, 0x0000ffff, 0, 0}, {0xdead1234, 0x8123beef, 0, 0}},
        {4, 7, {0x7fc12345, 0, 0, 0}, {0x80000000, 0, 0, 0}},
        {14, 4, {0x11223344, 0x55667788, 0x9900aabb, 0xdeadbeef},
                {0x89abcdef, 0x01234567, 0xfedcba98, 0x76543210}},
    };
    unsigned checks = 0;
    for (const auto& c : cases) {
        const Word format = (c.data << 20) | (c.number << 26);
        const auto transfer = PackedImageTransfer::Describe(format, identity);
        assert(transfer);
        const Word n = transfer->WordCount();
        const auto initial = transfer->Store(std::span{c.initial}.first(n));
        const auto changed = transfer->Store(std::span{c.changed}.first(n));
        assert(initial && changed);
        for (bool array : {false, true}) for (bool explicit_mip : {false, true})
            for (bool write : {false, true}) for (bool sign : {false, true}) {
                const auto kind = array ? Layout::Kind::Array2D : Layout::Kind::Image2D;
                const Word layers = array ? 2u : 1u;
                const Word levels = explicit_mip ? 2u : 1u;
                const auto layout = Layout::Create(4, 2, layers, kind, levels);
                assert(layout);
                const std::array<Word,8> descriptor{0x100, format, 3u | (1u << 14),
                    identity | ((array ? 13u : 9u) << 28) | ((levels-1) << 16),
                    layers-1, (layers-1) << 13, 0, 0};
                for (Word mask = 1; mask <= transfer->FullMask(); ++mask) {
                    std::vector<Word> pixels(layout->words);
                    const auto header = layout->Header();
                    std::ranges::copy(std::span{header}.first(layout->HeaderWords()), pixels.begin());
                    for (Word m = 0; m < levels; ++m)
                        for (Word z = 0; z < layers; ++z)
                            for (Word y = 0; y < layout->Height(m); ++y)
                                for (Word x = 0; x < layout->Width(m); ++x) {
                                    const Word at = *layout->Texel(m, x, y, z);
                                    std::ranges::copy(*initial, pixels.begin() + at);
                                }
                    const auto before = pixels;
                    std::array<Word,4> lo{}, hi{};
                    std::copy_n(descriptor.begin(), 4, lo.begin());
                    std::copy_n(descriptor.begin()+4, 4, hi.begin());
                    const std::vector<Gpu::RawBinding> bindings = {
                        {lo,0,layout->words,0,write?K::ImageWriteLow:K::ImageLow},
                        {hi,0,layout->words,4,write?K::ImageWriteHigh:K::ImageHigh},
                    };
                    RawBufferView views[] = {
                        {lo,pixels,0,write?K::ImageWriteLow:K::ImageLow},
                        {hi,pixels,4,write?K::ImageWriteHigh:K::ImageHigh},
                    };
                    WorkgroupState group(64,0);
                    auto& wave = group.Waves()[0];
                    wave.exec = LaneBit(31) | LaneBit(32);
                    for (Word k = 0; k < 8; ++k) wave.SetScalar(k,descriptor[k]);
                    const Word flags = ImagePacked | (array?ImageArrayView:0u) |
                                       (explicit_mip?ImageMipOperand:0u);
                    std::vector<Instruction> code;
                    for (Word lane : {31u,32u}) {
                        wave.SetVector(0,lane,lane-31u);
                        wave.SetVector(1,lane,0);
                        if (array) wave.SetVector(2,lane,lane-31u);
                        if (explicit_mip) wave.SetVector(array?3u:2u,lane,1);
                        for (Word k=0;k<n;++k) {
                            wave.SetVector(8+k,lane,c.changed[k]);
                            wave.SetVector(16+k,lane,0xfeedfaceu);
                        }
                    }
                    if (write)
                        code.push_back({Op::ImageStore2D,8,0,0,flags|mask});
                    code.push_back({Op::ImageLoad2D,16,0,0,
                                    flags|mask|(sign?ImagePackedSigned:0u)});
                    code.push_back({Op::Halt});
                    auto initial_state=Gpu::PackWorkgroup(64,group,Status::Advanced);
                    assert(Gpu::AppendRawBuffers(initial_state,bindings,pixels));
                    Buffer program(device,Gpu::PackProgram(code)),state(device,initial_state);
                    assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                    const bool valid=!write||mask==transfer->FullMask();
                    const auto status=valid?Status::Halted:Status::InvalidProgram;
                    assert(group.Run(code,8,std::span{views})==status);
                    if(!valid)assert(pixels==before);
                    else {
                        auto expected=write?c.changed:c.initial;
                        if(sign&&transfer->codec.Bytes()<4) {
                            const Word bits=transfer->codec.Bytes()*8;
                            if(expected[0]&(1u<<(bits-1)))expected[0]|=~0u<<bits;
                        }
                        for(Word lane:{31u,32u}) {
                            Word reg=16;
                            for(Word k=0;k<n;++k)
                                if(mask&(1u<<k))assert(wave.vgpr[reg++][lane]==expected[k]);
                        }
                    }
                    auto expected=Gpu::PackWorkgroup(64,group,status);
                    assert(Gpu::AppendRawBuffers(expected,bindings,pixels));
                    device.Execute(vm,{Gpu::AbiVersion,1,64,0,Word(code.size()),8,
                        Word(pixels.size()),0,Word(bindings.size())});
                    assert(std::equal(expected.begin(),expected.end(),state.mapped));
                    ++checks;
                }
            }
    }
    return checks;
}

static unsigned TestConditionalImageAliasAtomicity(Device& device,
                                                   Vulkan::VirtualWaveReference& vm) {
    using Flat=FlatImageSnapshot;
    using Layout=ImageSnapshotLayout;
    using K=ResourceKind;
    constexpr Word uint32_format=(4u<<20u)|(4u<<26u);
    struct Case { Word target_format, initial, first, second; };
    const Case cases[]={
        // The second atomic produces a nonfinite half. The first result
        // was representable; both results and both returning VGPRs must
        // nevertheless remain unchanged on failure.
        {(5u<<20u)|(7u<<26u),0x00003c00u,0x00003d00u,0x00007c00u},
        {(10u<<20u)|(1u<<26u),0x00000001u,0x0000007fu,0x00000080u},
        {(6u<<20u)|(7u<<26u),0x000003c0u,0x00000400u,0x000007c0u},
    };
    unsigned checks=0;
    for(const auto& test:cases) {
        const auto codec=CoherentImageCodec::Decode(test.target_format);
        const auto transfer=CoherentImageTransfer::Describe(uint32_format,test.target_format);
        assert(codec&&transfer&&codec->Bytes()==4);
        const auto make_texel=[](Word bits) {return std::array<Word,4>{bits,0,0,1};};
        const auto before=make_texel(test.initial);
        const auto first=make_texel(test.first);
        const auto second=make_texel(test.second);
        const auto target_before=transfer->Texel(before);
        const auto target_first=transfer->Texel(first);
        assert(target_before&&target_first&&!transfer->Texel(second));
        const auto layout=Layout::Create(2,2,1,Layout::Kind::Image2D,1);
        assert(layout);
        const Flat::Descriptor a{0x100u,uint32_format,1u|(1u<<14u),9u<<28u,0,0,0,0};
        const Flat::Descriptor b{0x100u,test.target_format,1u|(1u<<14u),9u<<28u,0,0,0,0};
        const Word split=layout->words;
        for(bool atomic:{false,true})for(bool collision:{false,true})for(bool invalid:{false,true}) {
            if(!atomic&&collision)continue;
            for(bool reverse:{false,true}) {
                std::vector<Word> pixels(split*2);
                const auto header=layout->Header();
                std::ranges::copy(std::span{header}.first(layout->HeaderWords()),pixels.begin());
                std::ranges::copy(std::span{header}.first(layout->HeaderWords()),pixels.begin()+split);
                for(Word y=0;y<2;++y)for(Word x=0;x<2;++x) {
                    const Word at=*layout->Texel(0,x,y,0);
                    std::ranges::copy(before,pixels.begin()+at);
                    std::ranges::copy(*target_before,pixels.begin()+split+at);
                }
                auto expected_pixels=pixels;
                std::vector<Gpu::RawBinding> bindings;
                const auto bind=[&](const Flat::Descriptor& d,Word offset,Word sgpr,bool write) {
                    std::array<Word,4> low{},high{};
                    std::copy_n(d.begin(),4,low.begin());
                    std::copy_n(d.begin()+4,4,high.begin());
                    bindings.push_back({low,offset,split,sgpr,write?K::ImageWriteLow:K::ImageLow});
                    bindings.back().image_alias=true;
                    bindings.push_back({high,offset,split,sgpr+4,write?K::ImageWriteHigh:K::ImageHigh});
                    bindings.back().image_alias=true;
                };
                if(reverse){bind(b,split,8,false);bind(a,0,0,true);}
                else {bind(a,0,0,true);bind(b,split,8,false);}
                std::vector<RawBufferView> views;
                for(const auto& binding:bindings)
                    views.push_back({binding.descriptor,std::span{pixels}.subspan(binding.first,
                        binding.count),binding.sgpr,binding.kind,false,0,false,true});
                WorkgroupState group(64,0);
                auto& wave=group.Waves()[0];
                wave.exec=LaneBit(31)|LaneBit(32);
                for(Word k=0;k<8;++k){wave.SetScalar(k,a[k]);wave.SetScalar(8+k,b[k]);}
                for(Word lane:{31u,32u}) {
                    const bool last=lane==32;
                    const Word x=collision?0u:lane-31u;
                    const Word result=invalid&&last?test.second:test.first;
                    wave.SetVector(0,lane,x);
                    wave.SetVector(1,lane,0);
                    const Word old=collision&&last?test.first:test.initial;
                    wave.SetVector(4,lane,atomic?result-old:result);
                    for(Word c=0;c<4;++c)wave.SetVector(12+c,lane,0xdeadbeefu);
                    if(!invalid) {
                        const Word at=*layout->Texel(0,x,0,0);
                        std::ranges::copy(first,expected_pixels.begin()+at);
                        std::ranges::copy(*target_first,expected_pixels.begin()+split+at);
                    }
                }
                const auto input4=wave.vgpr[4];
                const Word target_mask=(1u<<codec->codec.format.components)-1u;
                const Instruction code[]={
                    atomic?Instruction{Op::ImageAtomic2D,4,0,0,16u|Word(AtomicFunction::Add)}:
                           Instruction{Op::ImageStore2D,4,0,0,1u},
                    {Op::ImageLoad2D,12,0,8,target_mask},{Op::Halt}};
                auto packed=Gpu::PackWorkgroup(64,group,Status::Advanced);
                assert(Gpu::AppendRawBuffers(packed,bindings,pixels));
                Buffer program(device,Gpu::PackProgram(code)),state(device,packed);
                assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                const auto status=invalid?Status::MemoryFault:Status::Halted;
                assert(group.Run(code,16,std::span{views})==status);
                assert(pixels==expected_pixels);
                for(Word lane:{31u,32u}) {
                    assert(wave.vgpr[4][lane]==(!invalid&&atomic?
                        (collision&&lane==32?test.first:test.initial):input4[lane]));
                    for(Word c=0;c<codec->codec.format.components;++c)
                        assert(wave.vgpr[12+c][lane]==(invalid?0xdeadbeefu:(*target_first)[c]));
                }
                auto expected=Gpu::PackWorkgroup(64,group,status);
                assert(Gpu::AppendRawBuffers(expected,bindings,pixels));
                device.Execute(vm,{Gpu::AbiVersion,1,64,0,Word(std::size(code)),16,
                    Word(pixels.size()),0,Word(bindings.size())});
                assert(std::equal(expected.begin(),expected.end(),state.mapped));
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestStorageImageDimensions(Device& device, Vulkan::VirtualWaveReference& vm) {
    using Layout = ImageSnapshotLayout;
    using K = ResourceKind;
    struct Shape {
        Layout::Kind kind;
        Word width, height, slices;
    };
    const Shape shapes[] = {
        {Layout::Kind::Image1D, 8, 1, 1},
        {Layout::Kind::Array1D, 8, 1, 3},
        {Layout::Kind::Image2D, 8, 4, 1},
        {Layout::Kind::Array2D, 8, 4, 3},
        {Layout::Kind::Volume, 8, 4, 4},
    };
    enum class Operation { Store, Atomic, BadX, BadY, BadSlice, BadMip, Undefined, WrongArray };
    const Operation operations[] = {
        Operation::Store, Operation::Atomic, Operation::BadX, Operation::BadY,
        Operation::BadSlice, Operation::BadMip, Operation::Undefined, Operation::WrongArray,
    };
    constexpr Word lanes[] = {0, 31, 32, 63};
    unsigned checks = 0;
    for (const auto& shape : shapes) {
        const auto layout = Layout::Create(shape.width, shape.height, shape.slices, shape.kind, 3);
        assert(layout);
        const bool one_d = layout->Is1D();
        const bool array = layout->IsArray();
        const bool volume = shape.kind == Layout::Kind::Volume;
        const Word coords = one_d ? 1u + Word(array) : 2u + Word(array || volume);
        for (Word mip : {0u, 1u}) {
            for (Operation operation : operations) {
                const bool atomic = operation == Operation::Atomic;
                if ((atomic && mip) || (operation == Operation::BadY && one_d) ||
                    (operation == Operation::BadSlice && !array && !volume))
                    continue;
                const bool wrong_array = operation == Operation::WrongArray;
                const bool valid = operation == Operation::Store || atomic;
                const Word flags = (array != wrong_array ? ImageArrayView : 0u) |
                                   (atomic ? 0u : ImageMipOperand);
                std::vector<Word> pixels(layout->words);
                const auto header = layout->Header();
                std::ranges::copy(std::span{header}.first(layout->HeaderWords()), pixels.begin());
                for (Word level = 0; level < layout->levels; ++level)
                    for (Word z = 0; z < layout->Slices(level); ++z)
                        for (Word y = 0; y < layout->Height(level); ++y)
                            for (Word x = 0; x < layout->Width(level); ++x) {
                                const Word at = *layout->Texel(level, x, y, z);
                                pixels[at] = 10000 + 1000*level + 100*z + 10*y + x;
                                pixels[at + 1] = 0x11223344u;
                                pixels[at + 2] = 0x55667788u;
                                pixels[at + 3] = 0x99aabbccu;
                            }
                auto expected_pixels = pixels;
                const Gpu::RawBinding bindings[] = {
                    {{1,2,3,4},0,layout->words,0,K::ImageWriteLow},
                    {{5,6,7,8},0,layout->words,4,K::ImageWriteHigh},
                };
                RawBufferView views[] = {
                    {bindings[0].descriptor,pixels,0,K::ImageWriteLow},
                    {bindings[1].descriptor,pixels,4,K::ImageWriteHigh},
                };
                WorkgroupState group(64, 0);
                auto& wave = group.Waves()[0];
                wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
                for (Word k = 0; k < 8; ++k)
                    wave.SetScalar(k,k+1);
                for (Word i = 0; i < std::size(lanes); ++i) {
                    const Word lane = lanes[i];
                    const Word x = i;
                    const Word y = one_d ? 0u : i % layout->Height(mip);
                    const Word z = array || volume ? i % layout->Slices(mip) : 0u;
                    const Word at = *layout->Texel(mip,x,y,z);
                    const Word input = atomic ? 100u+i : 777u+i;
                    // The last active lane supplies the invalid operand.
                    // Earlier lanes must not modify either the image or VGPRs.
                    const bool last = i + 1 == std::size(lanes);
                    wave.SetVector(0,lane,last && operation == Operation::BadX ?
                                   layout->Width(mip) : x);
                    Word reg = 1;
                    if (!one_d)
                        wave.SetVector(reg++,lane,last && operation == Operation::BadY ?
                                       layout->Height(mip) : y);
                    if (array || volume)
                        wave.SetVector(reg++,lane,last && operation == Operation::BadSlice ?
                                       layout->Slices(mip) : z);
                    assert(reg == coords);
                    if (!atomic && !(last && operation == Operation::Undefined))
                        wave.SetVector(reg,lane,last && operation == Operation::BadMip ?
                                       layout->levels : mip);
                    // Wrong DA may change the minimum register check; keep
                    // the unused tuple members defined to test the layout gate.
                    if (wrong_array)
                        for (Word k=0; k<4; ++k)
                            wave.SetVector(k,lane,0);
                    wave.SetVector(8,lane,input);
                    wave.SetVector(9,lane,0xdeadc0deu);
                    if (valid)
                        expected_pixels[at] = atomic ? pixels[at] + input : input;
                }
                std::vector<Instruction> code{
                    {atomic ? Op::ImageAtomic2D : Op::ImageStore2D,8,0,0,
                     flags | (atomic ? Word(AtomicFunction::Add) | 16u : 1u)},
                    {Op::ImageLoad2D,9,0,0,(array ? ImageArrayView : 0u) |
                                            (atomic ? 0u : ImageMipOperand) | 1u},
                    {Op::Halt},
                };
                auto initial = Gpu::PackWorkgroup(64,group,Status::Advanced);
                assert(Gpu::AppendRawBuffers(initial,bindings,pixels));
                Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
                assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                const auto status = valid ? Status::Halted :
                    operation == Operation::Undefined ? Status::UndefinedInput : Status::MemoryFault;
                assert(group.Run(code,8,std::span{views}) == status);
                assert(pixels == expected_pixels);
                for (Word i=0; i<std::size(lanes); ++i) {
                    const Word lane = lanes[i], x = i;
                    const Word y = one_d ? 0u : i % layout->Height(mip);
                    const Word z = array || volume ? i % layout->Slices(mip) : 0u;
                    const Word at = *layout->Texel(mip,x,y,z);
                    if (valid) {
                        assert(wave.vgpr[9][lane] == expected_pixels[at]);
                        if (atomic)
                            assert(wave.vgpr[8][lane] == 10000 + 100*z + 10*y + x);
                    } else {
                        assert(wave.vgpr[8][lane] == 777u+i);
                        assert(wave.vgpr[9][lane] == 0xdeadc0deu);
                    }
                }
                auto expected = Gpu::PackWorkgroup(64,group,status);
                assert(Gpu::AppendRawBuffers(expected,bindings,pixels));
                device.Execute(vm,{Gpu::AbiVersion,1,64,0,static_cast<Word>(code.size()),
                                   8,layout->words,0,2});
                assert(std::equal(expected.begin(),expected.end(),state.mapped));
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestFormattedBufferStores(Device& device, Vulkan::VirtualWaveReference& vm) {
    struct FormatCase {
        Word format, number, components, stride;
        std::array<Word,4> inputs;
        std::array<Word,4> expected;
    };
    const auto bits=[](float value){return std::bit_cast<Word>(value);};
    const FormatCase cases[]={
        {10,0,4,4,{bits(0.5f),bits(1.f),bits(-1.f),bits(0.f)},{0x0000ff80u}},
        {8,4,4,4,{3,257,513,1023},{3u|(257u<<2)|(513u<<12)|(1023u<<22)}},
        {9,4,4,4,{1,257,513,3},{1u|(257u<<10)|(513u<<20)|(3u<<30)}},
        {8,0,4,4,{bits(0.5f),bits(1.f),bits(0.f),bits(0.5f)},
            {2u|(1023u<<2)|(512u<<22)}},
        {9,0,4,4,{bits(0.5f),bits(1.f),bits(0.f),bits(0.5f)},
            {512u|(1023u<<10)|(2u<<30)}},
        {8,5,4,4,{0xffffffffu,0xfffffe00u,511,0xffffffffu},
            {3u|(512u<<2)|(511u<<12)|(1023u<<22)}},
        {9,5,4,4,{0xfffffe00u,511,0xffffffffu,0xfffffffeu},
            {512u|(511u<<10)|(1023u<<20)|(2u<<30)}},
        {8,1,4,4,{bits(-1.f),bits(0.5f),bits(-0.5f),bits(1.f)},
            {3u|(256u<<2)|(768u<<12)|(511u<<22)}},
        {9,1,4,4,{bits(-1.f),bits(0.5f),bits(-0.5f),bits(1.f)},
            {513u|(256u<<10)|(768u<<20)|(1u<<30)}},
        {6,7,3,4,{bits(1.f),bits(2.f),bits(0.5f)},
            {0x3c0u|(0x400u<<11)|(0x1c0u<<22)}},
        {7,7,3,4,{bits(1.f),bits(2.f),bits(0.5f)},
            {0x1e0u|(0x400u<<10)|(0x380u<<21)}},
        {3,1,2,4,{bits(-1.f),bits(0.5f)},{0xa5a54081u}},
        {5,7,2,4,{bits(-0.5f),bits(1.f)},{0x3c00b800u}},
        {12,4,4,8,{1,256,65535,42},{0x01000001u,0x002affffu}},
        {12,5,4,8,{0xffff8000u,0xffffffffu,0x7fffu,0},{0xffff8000u,0x00007fffu}},
        {13,4,3,12,{0x12345678u,0x87654321u,0xffffffffu},{0x12345678u,0x87654321u,0xffffffffu}},
        {14,7,4,16,{bits(1.f),0x80000000u,bits(0.25f),bits(-2.f)},
            {bits(1.f),0x80000000u,bits(0.25f),bits(-2.f)}},
    };
    unsigned checks=0;
    for(const auto& test:cases) {
        for(Word n:{1u,32u,33u,64u,65u,128u}) {
            const Word words_per_element=test.stride/4;
            std::vector<Word> data(n*words_per_element,0xa5a5a5a5u);
            const std::array<Word,4> descriptor{0x1000,test.stride<<16,n,0};
            const Gpu::RawBinding binding{descriptor,0,Word(data.size()),0,
                                          ResourceKind::Buffer,false,true};
            RawBufferView view{descriptor,data,0};
            WorkgroupState group(n,0);
            Word index=0;
            for(auto& wave:group.Waves()) {
                for(Word r=0;r<4;++r)wave.SetScalar(r,descriptor[r]);
                for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                    wave.SetVector(0,lane,index++);
                    for(Word c=0;c<test.components;++c)
                        wave.SetVector(4+c,lane,test.inputs[c]);
                }
            }
            const Mask flags=BufferAddress::Indexed | (Mask{test.components-1}<<13) |
                (Mask{test.format|(test.number<<4)}<<BufferFormatShift);
            const Instruction code[]={
                {Op::FormattedBufferRead,4,0,0,flags|BufferTransferStore},
                {Op::FormattedBufferRead,8,0,0,flags},
                {Op::Halt}};
            auto initial=Gpu::PackWorkgroup(n,group,Status::Advanced);
            assert(Gpu::AppendRawBuffers(initial,std::span{&binding,1},data));
            Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
            assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
            assert(group.Run(code,32,&view)==Status::Halted);
            for(Word i=0;i<n;++i)
                for(Word w=0;w<words_per_element;++w)
                    assert(data[i*words_per_element+w]==test.expected[w]);
            auto expected=Gpu::PackWorkgroup(n,group,Status::Halted);
            assert(Gpu::AppendRawBuffers(expected,std::span{&binding,1},data));
            device.Execute(vm,{Gpu::AbiVersion,1,n,0,std::size(code),32,Word(data.size()),0,1});
            assert(std::equal(expected.begin(),expected.end(),state.mapped));
            ++checks;
        }
    }

    // Test failures before any lane can publish a packed write.
    for(Word mode=0;mode<4;++mode) {
        WorkgroupState group(2,0);
        const std::array<Word,4> descriptor{0x1000,0,4,0};
        std::array<Word,1> data{0x11223344u};
        auto& wave=group.Waves()[0];
        for(Word r=0;r<4;++r)wave.SetScalar(r,descriptor[r]);
        wave.SetVector(0,0,0);
        wave.SetVector(0,1,mode==0?0u:mode==1?4u:2u);
        wave.SetVector(4,0,1);
        wave.SetVector(4,1,mode==2?65536u:2u);
        const Instruction code[]={
            {Op::FormattedBufferRead,4,0,0,
             (Mask{2u|(4u<<4)}<<BufferFormatShift)|BufferTransferStore},
            {Op::Halt}};
        const Gpu::RawBinding binding{descriptor,0,1,0,ResourceKind::Buffer,
                                      false,mode!=3,mode==3};
        RawBufferView view{descriptor,data,0,ResourceKind::Buffer,false,0,mode==3};
        const auto expected_status=mode==0?Status::ConflictingWrites:
                                   mode==2?Status::InvalidProgram:Status::MemoryFault;
        auto initial=Gpu::PackWorkgroup(2,group,Status::Advanced);
        assert(Gpu::AppendRawBuffers(initial,std::span{&binding,1},data));
        Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
        assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
        assert(group.Run(code,8,&view)==expected_status);
        assert(data[0]==0x11223344u);
        auto expected=Gpu::PackWorkgroup(2,group,expected_status);
        assert(Gpu::AppendRawBuffers(expected,std::span{&binding,1},data));
        device.Execute(vm,{Gpu::AbiVersion,1,2,0,std::size(code),8,1,0,1});
        assert(std::equal(expected.begin(),expected.end(),state.mapped));
        ++checks;
    }
    return checks;
}

static unsigned TestBoundedImageAtomics(Device& device, Vulkan::VirtualWaveReference& vm) {
    unsigned checks=0;
    for(auto fn:{AtomicFunction::Inc,AtomicFunction::Dec}) {
        for(bool returns:{false,true}) {
            for(Word n:{1u,33u,64u,65u}) {
                WorkgroupState group(n,0);
                for(auto& wave:group.Waves()) {
                    for(Word r=0;r<8;++r)wave.SetScalar(r,r+1);
                    for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                        wave.SetVector(0,lane,0);
                        wave.SetVector(1,lane,0);
                        wave.SetVector(2,lane,7);
                    }
                }
                std::array<Word,6> data{1,1,3,0,0,1};
                const Gpu::RawBinding bindings[]={
                    {{1,2,3,4},0,6,0,ResourceKind::ImageWriteLow},
                    {{5,6,7,8},0,6,4,ResourceKind::ImageWriteHigh}};
                RawBufferView views[]={
                    {{1,2,3,4},data,0,ResourceKind::ImageWriteLow},
                    {{5,6,7,8},data,4,ResourceKind::ImageWriteHigh}};
                const Instruction code[]={
                    {Op::ImageAtomic2D,2,0,0,Word(fn)|(returns?16u:0u)},
                    {Op::Halt}};
                auto initial=Gpu::PackWorkgroup(n,group,Status::Advanced);
                assert(Gpu::AppendRawBuffers(initial,bindings,data));
                Buffer program(device,Gpu::PackProgram(code)),state(device,initial);
                assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                assert(group.Run(code,16,std::span{views})==Status::Halted);
                auto expected=Gpu::PackWorkgroup(n,group,Status::Halted);
                assert(Gpu::AppendRawBuffers(expected,bindings,data));
                device.Execute(vm,{Gpu::AbiVersion,1,n,0,std::size(code),16,6,0,2});
                assert(std::equal(expected.begin(),expected.end(),state.mapped));
                ++checks;
            }
        }
    }
    return checks;
}

static std::vector<Word> ReadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    assert(file);
    const auto bytes = static_cast<std::streamoff>(file.tellg());
    assert(bytes > 0 && bytes % 4 == 0);
    std::vector<Word> spirv(static_cast<std::size_t>(bytes) / 4);
    file.seekg(0);
    assert(file.read(reinterpret_cast<char*>(spirv.data()), bytes));
    return spirv;
}

static void TestDepthWriteback(Device& device, VkImage image, VkImageView view,
                               VkImageSubresourceRange region, VkExtent2D extent,
                               VkSampleCountFlagBits samples, std::span<const Word> vertex,
                               std::span<const Word> fragment,
                               Vulkan::VirtualAttachmentSamples& download, Buffer& readback,
                               VkFormat format = VK_FORMAT_D32_SFLOAT) {
    const bool unorm16 = format == VK_FORMAT_D16_UNORM;
    using Vulkan::VirtualDepthWriteback;
    assert(VirtualDepthWriteback::EncodeSample(0x3f800000u, 0u) == 0u);
    assert(VirtualDepthWriteback::EncodeSample(0u, 0x3f800000u) == 0x3f800000u);
    assert(VirtualDepthWriteback::EncodeSample(0x80000000u, 0x80000000u) ==
           VirtualDepthWriteback::PreserveSample);
    for (const Word bad : {0x00000001u, 0x80000000u, 0x3f800001u, 0x7f800000u, 0x7fc00000u})
        assert(!VirtualDepthWriteback::EncodeSample(0u, bad));
    VirtualDepthWriteback upload;
    Check(upload.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits,
                            vertex, fragment, extent, samples, format));
    const Word count = extent.width * extent.height * samples;
    std::vector<Word> expected(count);
    for (Word i = 0; i < count; ++i)
        expected[i] = unorm16 ? (i * 257u + 1u) & 0xffffu
                              : std::bit_cast<Word>(static_cast<float>(i + 1) / 512.f);
    Buffer input(device, expected);
    assert(!upload.BindBuffer({input.buffer, 0, sizeof(Word)}));
    assert(upload.BindBuffer(input.Descriptor()));
    const auto record = [&](VkCommandBuffer cmd) {
        const auto depth_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        const VkImageMemoryBarrier to_depth{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, region};
        const VkMemoryBarrier host_upload{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                          VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             depth_stage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 1, &host_upload, 0, nullptr, 1, &to_depth);
        if (!upload.Record(cmd, view))
            return false;
        const VkImageMemoryBarrier to_read{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, region};
        vkCmdPipelineBarrier(cmd, depth_stage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_read);
        return download.Record(cmd, {extent.width, extent.height, samples, 0});
    };
    device.ExecuteKernel(record);
    assert(std::equal(expected.begin(), expected.end(), readback.mapped));

    for (Word i = 0; i < count; ++i) {
        if ((i / samples + i % samples) % 3 == 0) {
            expected[i] = unorm16 ? 0xffffu - expected[i]
                                  : std::bit_cast<Word>(1.f - static_cast<float>(i + 1) / 512.f);
            input.mapped[i] = expected[i];
        } else {
            input.mapped[i] = VirtualDepthWriteback::PreserveSample;
        }
    }
    device.ExecuteKernel(record);
    assert(std::equal(expected.begin(), expected.end(), readback.mapped));
    std::cout << (unorm16 ? "Multisample D16" : "Multisample D32")
              << " writeback comparisons: " << 2 * count << '\n';
}

static void TestAttachmentSamples(Device& device, std::span<const Word> spirv, bool depth,
                                  std::span<const Word> vertex = {},
                                  std::span<const Word> fragment = {}, bool unorm16 = false) {
    const auto format = depth ? (unorm16 ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT)
                              : VK_FORMAT_R8G8B8A8_UNORM;
    const bool writeback = depth && !vertex.empty() && !fragment.empty() && device.depth_upload;
    const VkImageUsageFlags usage =
        depth ? VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                    (writeback ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0)
              : VK_IMAGE_USAGE_STORAGE_BIT;
    constexpr auto samples = VK_SAMPLE_COUNT_4_BIT;
    VkImageFormatProperties supported{};
    if ((!depth && !device.storage_msaa) ||
        vkGetPhysicalDeviceImageFormatProperties(device.physical, format, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, usage, 0,
                                                 &supported) != VK_SUCCESS ||
        !(supported.sampleCounts & samples)) {
        std::cout << (depth ? "D32 multisample sampled image" : "RGBA8 multisample storage image")
                  << " unavailable\n";
        return;
    }
    const Word width = unorm16 ? 128u : 11u, height = unorm16 ? 128u : 7u;
    const VkImageCreateInfo image_info{
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, format,
        {width, height, 1}, 1, 1, samples, VK_IMAGE_TILING_OPTIMAL, usage,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};
    Check(vkCreateImage(device.device, &image_info, nullptr, &image));
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device.device, image, &requirements);
    assert(requirements.memoryTypeBits != 0);
    const VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr,
                                        requirements.size,
                                        static_cast<Word>(
                                            std::countr_zero(requirements.memoryTypeBits))};
    Check(vkAllocateMemory(device.device, &allocate, nullptr, &memory));
    Check(vkBindImageMemory(device.device, image, memory, 0));
    const VkImageSubresourceRange region{depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
                                          0, 1, 0, 1};
    const VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr,
                                          0, image, VK_IMAGE_VIEW_TYPE_2D, format, {}, region};
    Check(vkCreateImageView(device.device, &view_info, nullptr, &view));
    {
        Vulkan::VirtualAttachmentSamples transfer;
        Check(transfer.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits, spirv,
                                  depth));
        std::vector<Word> colors(width * height * samples);
        constexpr float clear_depth = 0.625f;
        for (Word i = 0; i < colors.size(); ++i)
            colors[i] = depth ? (unorm16 ? 40959u : std::bit_cast<Word>(clear_depth))
                              : 0x07131f53u * (i + 1);
        Buffer buffer(device, colors);
        assert(transfer.BindImage(view, buffer.Descriptor()));
        device.ExecuteKernel([&](VkCommandBuffer cmd) {
            const VkImageMemoryBarrier init{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0,
                depth ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, region};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 depth ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                       : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr,
                                 1, &init);
            if (depth) {
                assert(!transfer.Record(cmd, {width, height, samples, 1}));
                const VkClearDepthStencilValue clear{clear_depth, 0};
                vkCmdClearDepthStencilImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &region);
                const VkMemoryBarrier cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                              VK_ACCESS_TRANSFER_WRITE_BIT,
                                              VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cleared,
                                     0, nullptr, 0, nullptr);
                return true;
            }
            return transfer.Record(cmd, {width, height, samples, 1});
        });
        std::fill_n(buffer.mapped, colors.size(), 0);
        device.ExecuteKernel([&](VkCommandBuffer cmd) {
            return transfer.Record(cmd, {width, height, samples, 0});
        });
        assert(std::equal(colors.begin(), colors.end(), buffer.mapped));
        std::cout << (depth ? (unorm16 ? "Multisample D16" : "Multisample D32")
                            : "Multisample RGBA8")
                  << " transfer comparisons: " << colors.size() << '\n';
        if (writeback)
            TestDepthWriteback(device, image, view, region, {width, height}, samples, vertex,
                               fragment, transfer, buffer, format);
        else if (!vertex.empty())
            std::cout << "Multisample D32 writeback unavailable\n";
    }
    vkDestroyImageView(device.device, view, nullptr);
    vkDestroyImage(device.device, image, nullptr);
    vkFreeMemory(device.device, memory, nullptr);
}

static void TestStencilWriteback(Device& device, std::span<const Word> stencil_spirv,
                                 std::span<const Word> depth_spirv,
                                 std::span<const Word> vertex,
                                 std::span<const Word> fragment,
                                 std::span<const Word> depth_fragment, bool unorm16 = false) {
    const VkFormat format = unorm16 ? VK_FORMAT_D16_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT;
    constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    VkImageFormatProperties supported{};
    if (!device.depth_upload ||
        vkGetPhysicalDeviceImageFormatProperties(device.physical, format, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, usage, 0,
                                                 &supported) != VK_SUCCESS) {
        std::cout << "Multisample stencil writeback unavailable\n";
        return;
    }
    constexpr Word width = 11, height = 7;
    constexpr Word initial_stencil = 0xa5u;
    constexpr float initial_depth = 0.625f;
    constexpr VkImageSubresourceRange both{VK_IMAGE_ASPECT_DEPTH_BIT |
                                           VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    for (const auto samples : {VK_SAMPLE_COUNT_2_BIT, VK_SAMPLE_COUNT_4_BIT,
                               VK_SAMPLE_COUNT_8_BIT}) {
        if (!(supported.sampleCounts & samples) ||
            !(device.props.limits.sampledImageStencilSampleCounts & samples) ||
            !(device.props.limits.sampledImageDepthSampleCounts & samples) ||
            !(device.props.limits.framebufferStencilSampleCounts & samples) ||
            !(device.props.limits.framebufferDepthSampleCounts & samples))
            continue;
        const Word sample_count = static_cast<Word>(samples);
        const Word count = width * height * sample_count;
        const VkImageCreateInfo image_info{
            VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, format,
            {width, height, 1}, 1, 1, samples, VK_IMAGE_TILING_OPTIMAL, usage,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        VkImage image{};
        VkDeviceMemory memory{};
        Check(vkCreateImage(device.device, &image_info, nullptr, &image));
        VkMemoryRequirements requirements{};
        vkGetImageMemoryRequirements(device.device, image, &requirements);
        assert(requirements.memoryTypeBits);
        const VkMemoryAllocateInfo alloc{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size,
            static_cast<Word>(std::countr_zero(requirements.memoryTypeBits))};
        Check(vkAllocateMemory(device.device, &alloc, nullptr, &memory));
        Check(vkBindImageMemory(device.device, image, memory, 0));
        const auto make_view = [&](VkImageAspectFlags aspect) {
            const VkImageViewCreateInfo info{
                VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, image,
                VK_IMAGE_VIEW_TYPE_2D, format, {}, {aspect, 0, 1, 0, 1}};
            VkImageView view{};
            Check(vkCreateImageView(device.device, &info, nullptr, &view));
            return view;
        };
        const auto stencil_view = make_view(VK_IMAGE_ASPECT_STENCIL_BIT);
        const auto depth_view = make_view(VK_IMAGE_ASPECT_DEPTH_BIT);
        {
            Vulkan::VirtualAttachmentSamples read_stencil, read_depth;
            Vulkan::VirtualDepthWriteback write, write_depth;
            Check(read_stencil.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits,
                                          stencil_spirv, true));
            Check(read_depth.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits,
                                        depth_spirv, true));
            Check(write.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits,
                                   vertex, fragment, {width, height}, samples, format, true));
            Check(write_depth.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits,
                                         vertex, depth_fragment, {width, height}, samples, format));
            std::vector<Word> expected(count, initial_stencil), zeros(count);
            std::vector<Word> expected_depth(count, unorm16 ? 40959u :
                                                           std::bit_cast<Word>(initial_depth));
            Buffer input(device, zeros), stencil_output(device, zeros), depth_output(device, zeros);
            assert(read_stencil.BindImage(stencil_view, stencil_output.Descriptor()));
            assert(read_depth.BindImage(depth_view, depth_output.Descriptor()));
            assert(write.BindBuffer(input.Descriptor()));
            assert(write_depth.BindBuffer(input.Descriptor()));
            const auto transition = [&](VkCommandBuffer cmd, VkImageLayout old_layout,
                                        VkImageLayout new_layout, VkAccessFlags src,
                                        VkAccessFlags dst, VkPipelineStageFlags src_stage,
                                        VkPipelineStageFlags dst_stage) {
                const VkImageMemoryBarrier barrier{
                    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, src, dst, old_layout,
                    new_layout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, both};
                vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr,
                                     1, &barrier);
            };
            constexpr VkPipelineStageFlags tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            const auto read = [&](VkCommandBuffer cmd) {
                return read_stencil.Record(cmd, {width, height, sample_count, 0}) &&
                       read_depth.Record(cmd, {width, height, sample_count, 0});
            };
            const auto compare = [&] {
                assert(std::equal(expected.begin(), expected.end(), stencil_output.mapped));
                assert(std::equal(expected_depth.begin(), expected_depth.end(), depth_output.mapped));
            };
            device.ExecuteKernel([&](VkCommandBuffer cmd) {
                transition(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                const VkClearDepthStencilValue clear{initial_depth, initial_stencil};
                vkCmdClearDepthStencilImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &both);
                transition(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                return read(cmd);
            });
            compare();
            for (Word pass = 0; pass < 2; ++pass) {
                Word changed = 0;
                for (Word i = 0; i < count; ++i) {
                    const Word next = pass == 0 ? (i * 73u + 19u) & 0xffu
                                      : i % 3u == 0 ? expected[i] ^ 0x81u : expected[i];
                    const Word diff = expected[i] ^ next;
                    input.mapped[i] = diff;
                    changed |= diff;
                    expected[i] = next;
                }
                device.ExecuteKernel([&](VkCommandBuffer cmd) {
                    transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tests);
                    const VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                               VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &host,
                                         0, nullptr, 0, nullptr);
                    if (!write.Record(cmd, stencil_view, changed))
                        return false;
                    transition(cmd, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT, tests, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    return read(cmd);
                });
                compare();
            }
            for (Word i = 0; i < count; ++i) {
                if (i % 3u == 1) {
                    expected_depth[i] = unorm16 ? 16384u : std::bit_cast<Word>(0.25f);
                    input.mapped[i] = expected_depth[i];
                } else {
                    input.mapped[i] = Vulkan::VirtualDepthWriteback::PreserveSample;
                }
            }
            device.ExecuteKernel([&](VkCommandBuffer cmd) {
                transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_ACCESS_SHADER_READ_BIT,
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tests);
                const VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &host,
                                     0, nullptr, 0, nullptr);
                if (!write_depth.Record(cmd, depth_view))
                    return false;
                transition(cmd, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT, tests, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                return read(cmd);
            });
            compare();
            std::cout << (unorm16 ? "Multisample D16S8" : "Multisample D32S8")
                      << " stencil and depth comparisons: "
                      << 8 * count << " (" << sample_count << " samples)\n";
        }
        vkDestroyImageView(device.device, depth_view, nullptr);
        vkDestroyImageView(device.device, stencil_view, nullptr);
        vkDestroyImage(device.device, image, nullptr);
        vkFreeMemory(device.device, memory, nullptr);
    }
}

static unsigned TestExtendedAlu(Device& device, Vulkan::VirtualWaveReference& vm) {
    using F = Float32::Function;
    using T = Float32::Ternary;
    using K = OperandKind;
    constexpr Word budgets[] = {1, 3, 16};
    constexpr Mask active = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
    unsigned checks = 0;
    constexpr Word one = 0x3f800000u, half = 0x3f000000u, two = 0x40000000u;
    constexpr Word sentinel = 0x12345678u;
    const auto control = [](F fn, K a, K b, Word mode, Word modifiers = 0) {
        return Mask{static_cast<Word>(fn) | (static_cast<Word>(a) << 8) |
                    (static_cast<Word>(b) << 10) | (mode << 12)} |
               (Mask{modifiers} << 32);
    };
    struct Case32 {
        F fn;
        Word lhs;
        Word rhs;
        Word result;
        Word modifiers;
    };
    constexpr Case32 cases[] = {
        {F::Min, one, two, one, 0},
        {F::Max, one, two, two, 0},
        {F::Min, 0x80000000u, 0, 0x80000000u, 0},
        {F::Max, 0x80000000u, 0, 0, 0},
        {F::Fract, 0xbfc00000u, 0, half, 0},
        {F::FrexpExponent, 0x41000000u, 0, 4, 0},
        {F::FrexpMantissa, 0x41000000u, 0, half, 0},
        {F::Ldexp, one, 0xffffffffu, half, 0},
        {F::Ldexp, one, 0x7fffffffu, 0x7f800000u, 0},
        {F::FloorToI32, 0xbfc00000u, 0, 0xfffffffeu, 0},
        {F::RoundPlusHalfToI32, 0xbfc00000u, 0, 0xffffffffu, 0},
        {F::Add, 0xbf000000u, half, one, 1},
        {F::Add, half, half, two, 16},
        {F::Add, one, one, one, 64},
        {F::Sub, half, one, 0, 64},
        {F::Mul, one, one, half, 48},
        {F::Mul, 0xbf000000u, two, one, 1 | 64},
    };
    for (const auto& test : cases) {
        for (const K rhs : {K::Vector, K::Scalar, K::Immediate}) {
            WorkgroupState group(64, 0);
            auto& wave = group.Waves()[0];
            wave.exec = active;
            wave.SetScalar(1, test.rhs);
            for (Word lane = 0; lane < 64; ++lane) {
                wave.SetVector(0, lane, (active & LaneBit(lane)) ? test.lhs : sentinel);
                if (active & LaneBit(lane))
                    wave.SetVector(1, lane, test.rhs);
            }
            const Instruction code[] = {
                {Op::FloatAlu, 0, 0, rhs == K::Immediate ? test.rhs : 1u,
                 control(test.fn, K::Vector, rhs, 12, test.modifiers)},
                {Op::Halt},
            };
            checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
            for (Word lane = 0; lane < 64; ++lane)
                assert(wave.vgpr[0][lane] == ((active & LaneBit(lane)) ? test.result : sentinel));
            assert(wave.exec == active);
        }
    }
    for (const bool bad_modifier : {false, true}) {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.exec = active;
        for (Word lane = 0; lane < 64; ++lane) {
            wave.SetVector(0, lane, sentinel);
            if (active & LaneBit(lane))
                wave.SetVector(1, lane, lane == 63 ? 0x7fc00001u : one);
        }
        const Instruction code[] = {
            {Op::FloatAlu, 0, 1, 0, control(bad_modifier ? F::FloorToI32 : F::Fract,
                                            K::Vector, K::Immediate, 12, bad_modifier ? 64 : 0)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets,
                          bad_modifier ? Status::InvalidProgram : Status::UndefinedInput);
        for (Word lane = 0; lane < 64; ++lane) assert(wave.vgpr[0][lane] == sentinel);
    }
    struct Case3 {
        T fn;
        Word result;
        Word modifiers;
    };
    constexpr Case3 ternary[] = {
        {T::Fused, 0x40400000u, 0},
        {T::MultiplyAdd, 0x40400000u, 0},
        {T::Min3, one, 0},
        {T::Max3, two, 0},
        {T::Median3, one, 0},
        {T::MultiplyAdd, one, 4u << 6},
        {T::Max3, 0x40800000u, 1u << 6},
    };
    for (const auto& test : ternary) {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.exec = active;
        for (Word lane = 0; lane < 64; ++lane) {
            wave.SetVector(0, lane, (active & LaneBit(lane)) ? one : sentinel);
            if (active & LaneBit(lane)) {
                wave.SetVector(1, lane, two);
                wave.SetVector(2, lane, one);
            }
        }
        const Word packed = 42u | (12u << 6) | (static_cast<Word>(test.fn) << 10) |
                            (test.modifiers << 13);
        const Instruction code[] = {
            {Op::FloatFma, 0, 0, 1, Mask{2} | (Mask{packed} << 32)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        for (Word lane = 0; lane < 64; ++lane)
            assert(wave.vgpr[0][lane] == ((active & LaneBit(lane)) ? test.result : sentinel));
    }
    using D = Float64::Function;
    struct Case64 {
        D fn;
        Mask input;
        Word integer;
        Mask result;
    };
    constexpr Mask double_one = 0x3ff0000000000000ull, double_half = 0x3fe0000000000000ull;
    constexpr Mask double_qnan = 0x7ff8000000000000ull;
    constexpr Case64 doubles[] = {
        {D::Fract, 0xbff8000000000000ull, 0, double_half},
        {D::FrexpExponent, double_one, 0, 1},
        {D::FrexpExponent, 1, 0, 0xfffffbcfull},
        {D::FrexpMantissa, double_one, 0, double_half},
        {D::Ldexp, double_one, 0xffffffffu, double_half},
        {D::Ldexp, double_one, 0x7fffffffu, 0x7ff0000000000000ull},
        {D::Ldexp, 0x0010000000000000ull, 0xffffffffu, 0x0008000000000000ull},
        {D::Sqrt, 0xbff0000000000000ull, 0, double_qnan},
        {D::Sqrt, 0xfff0000000000000ull, 0, double_qnan},
        {D::Sqrt, 0x7ff0000000000001ull, 0, 0x7ff8000000000001ull},
        {D::ReciprocalSqrt, 0xbff0000000000000ull, 0, double_qnan},
        {D::ReciprocalSqrt, 0x8000000000000000ull, 0, 0xfff0000000000000ull},
    };
    for (const auto& test : doubles) {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.exec = active;
        for (Word lane = 0; lane < 64; ++lane) {
            wave.SetVector(0, lane, sentinel);
            wave.SetVector(1, lane, sentinel);
            if (active & LaneBit(lane)) {
                wave.SetVector(2, lane, Word(test.input));
                wave.SetVector(3, lane, Word(test.input >> 32));
                wave.SetVector(4, lane, test.integer);
            }
        }
        const bool integer = Float64::IntegerOperand(test.fn);
        const Word packed = Float64::EncodeFunction(test.fn) | 8u | (12u << 5) |
                            (integer ? static_cast<Word>(K::Vector) << 10 : 0u);
        const Instruction code[] = {
            {Op::Float64Alu, 0, 2, integer ? 4u : 0u, packed},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        for (Word lane = 0; lane < 64; ++lane) {
            const bool enabled = (active & LaneBit(lane)) != 0;
            assert(wave.vgpr[0][lane] == (enabled ? Word(test.result) : sentinel));
            assert(wave.vgpr[1][lane] ==
                   (enabled && !Float64::NarrowResult(test.fn) ? Word(test.result >> 32) : sentinel));
        }
    }
    for (const bool defined : {false, true}) {
        for (const bool condition : {false, true}) {
            WorkgroupState group(64, 0);
            auto& wave = group.Waves()[0];
            wave.exec = 0;
            wave.scc = condition;
            wave.scc_defined = defined;
            wave.SetScalar(0, sentinel);
            const Instruction code[] = {
                {Op::ScalarAlu, 0, 0xffffff80u, 0,
                 AluControl(AluFunction::ConditionalMove, K::Immediate, K::Immediate)},
                {Op::Halt},
            };
            checks += Compare(device, vm, 64, code, group, budgets,
                              defined ? Status::Halted : Status::UndefinedInput);
            assert(wave.sgpr[0] == (defined && condition ? 0xffffff80u : sentinel));
            assert(wave.scc == condition && wave.scc_defined == defined);
        }
    }
    return checks;
}

static unsigned TestExtendedSfuAndPacking(Device& device, Vulkan::VirtualWaveReference& vm) {
    using F=Float32::Function;
    constexpr Word budgets[]={1,3,32};
    constexpr Word sentinel=0xdeadcafeu;
    const auto bits=[](float x){return std::bit_cast<Word>(x);};
    struct Operation {
        F fn;
        std::array<Word,8> operands;
    };
    const Operation tests[]={
        {F::ReciprocalClamp,{0,0x80000000u,bits(0.5f),bits(-2.f),bits(4.f),bits(1024.f),0x7f800000u,0xff800000u}},
        {F::ReciprocalLegacy,{0,0x80000000u,bits(0.5f),bits(-2.f),bits(4.f),bits(1024.f),0x7f800000u,0xff800000u}},
        {F::ReciprocalSqrtClamp,{0,0x80000000u,bits(0.5f),bits(2.f),bits(4.f),bits(1024.f),0x7f800000u,1}},
        {F::ReciprocalSqrtLegacy,{0,0x80000000u,bits(0.5f),bits(2.f),bits(4.f),bits(1024.f),0x7f800000u,1}},
        {F::Exp2,{bits(-149.f),bits(-150.f),bits(-1.5f),bits(0.25f),bits(127.f),bits(128.f),0,0xff800000u}},
        {F::Log2,{0,0x80000000u,1,0x00800000u,bits(0.75f),bits(1.f),bits(2.f),0x7f800000u}},
        {F::Log2Clamp,{0,0x80000000u,1,0x00800000u,bits(0.75f),bits(1.f),bits(2.f),0x7f800000u}},
        {F::SinTurns,{bits(-255.75f),bits(255.75f),bits(-0.125f),bits(0.25f),bits(0.5f),bits(0.875f),0x80000000u,1}},
        {F::CosTurns,{bits(-255.75f),bits(255.75f),bits(-0.125f),bits(0.25f),bits(0.5f),bits(0.875f),0x80000000u,1}},
        {F::PackUnorm16,{bits(-1.f),bits(0.f),bits(0.5f),bits(1.f),bits(2.f),bits(-2.f),0x7f800000u,0xff800000u}},
        {F::PackSnorm16,{bits(-1.f),bits(0.f),bits(0.5f),bits(1.f),bits(2.f),bits(-2.f),0x7f800000u,0xff800000u}}
    };
    unsigned checks=0;
    for(const auto& test:tests) {
        for(Word mode:{0u,4u,8u,12u}) {
            for(Word n:{1u,32u,33u,64u,65u}) {
                WorkgroupState group(n,0);
                const bool binary=Float32::IsNormalizedPack(test.fn);
                for(auto& wave:group.Waves()) {
                    wave.exec &= LaneBit(0)|LaneBit(7)|LaneBit(31)|LaneBit(32)|LaneBit(63);
                    for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                        wave.SetVector(0,lane,sentinel);
                        if(wave.exec&LaneBit(lane)) {
                            wave.SetVector(1,lane,test.operands[(lane+lane/8)%8]);
                            if(binary)wave.SetVector(2,lane,test.operands[(lane+3)%8]);
                        }
                    }
                }
                const Mask flags=Word(test.fn)|(2u<<8)|(binary?2u<<10:0u)|(Mask{mode}<<12);
                const Instruction code[]={{Op::FloatAlu,0,1,binary?2u:0u,flags},{Op::Halt}};
                checks+=Compare(device,vm,n,code,group,budgets,Status::Halted);
                for(const auto& wave:group.Waves())
                    for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                        const Word expected=wave.exec&LaneBit(lane)?
                            Float32::Evaluate(test.fn,test.operands[(lane+lane/8)%8],
                            binary?test.operands[(lane+3)%8]:0u,mode):sentinel;
                        assert(wave.vgpr[0][lane]==expected);
                    }
            }
        }
    }
    // Check byte insertion with source/destination aliasing across the
    // physical subgroup boundary and with an inactive high lane.
    for(Word n:{33u,64u,65u}) {
        WorkgroupState group(n,0);
        for(auto& wave:group.Waves()) {
            wave.exec &= ~LaneBit(31);
            for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                wave.SetVector(0,lane,sentinel);
                wave.SetVector(1,lane,bits(float(lane)+0.5f));
                wave.SetVector(2,lane,lane);
            }
        }
        const Instruction code[]={
            {Op::VectorTernary,0,1,2,TernaryControl(TernaryFunction::PackByte,
                  OperandKind::Vector,OperandKind::Vector,OperandKind::Vector,0)},
            {Op::Halt}};
        checks+=Compare(device,vm,n,code,group,budgets,Status::Halted);
        for(const auto& wave:group.Waves())
            for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                Word shift=(lane&3u)*8u;
                Word expected=(sentinel&~(255u<<shift))|((lane+(lane&1u))<<shift);
                assert(wave.vgpr[0][lane]==((wave.exec&LaneBit(lane))?expected:sentinel));
            }
    }
    for(F fn:{F::Exp2,F::Log2,F::SinTurns,F::PackUnorm16}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        for(Word lane=0;lane<Width;++lane) {
            wave.SetVector(0,lane,sentinel);
            wave.SetVector(1,lane,lane==63?0x7fc00000u:bits(1.f));
            wave.SetVector(2,lane,bits(0.25f));
        }
        const Instruction code[]={{Op::FloatAlu,0,1,2,
            Word(fn)|(2u<<8)|(2u<<10)|(12u<<12)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::UndefinedInput);
        for(Word lane=0;lane<Width;++lane)assert(wave.vgpr[0][lane]==sentinel);
    }
    return checks;
}

static unsigned TestLdsSourceTwo(Device& device,Vulkan::VirtualWaveReference& vm) {
    constexpr Word budgets[]={1,2,4,16};
    constexpr Word sentinel=0xdeadbeefu;
    constexpr AtomicFunction integer_functions[]={
        AtomicFunction::Swap,AtomicFunction::Add,AtomicFunction::Sub,AtomicFunction::RSub,
        AtomicFunction::Inc,AtomicFunction::Dec,AtomicFunction::MinS,AtomicFunction::MaxS,
        AtomicFunction::MinU,AtomicFunction::MaxU,AtomicFunction::And,AtomicFunction::Or,
        AtomicFunction::Xor};
    unsigned checks=0;
    for(bool wide:{false,true}) {
        const Word width=wide?2u:1u;
        for(auto fn:integer_functions) {
            for(bool reverse:{false,true})for(Word n:{1u,33u,64u,65u}) {
                WorkgroupState group(n,1024);
                const Word target_base=reverse?128:0;
                const Word source_base=reverse?0:128;
                const Word offset=reverse?0x7f80u:128u;
                std::array<Mask,4> target{0,0xffffffffu,0x80000000u,0x7fffffffu};
                std::array<Mask,4> source{1,2,0x7fffffffu,0x80000000u};
                if(wide) {
                    target={0,0xffffffffffffffffull,0x8000000000000000ull,0x7fffffffffffffffull};
                    source={1,2,0x7fffffffffffffffull,0x8000000000000000ull};
                }
                for(Word k=0;k<4;++k) {
                    for(Word p=0;p<width;++p) {
                        assert(group.InitializeLds((target_base+k*width+p)*4,Word(target[k]>>(32*p))));
                        assert(group.InitializeLds((source_base+k*width+p)*4,Word(source[k]>>(32*p))));
                    }
                }
                for(auto& wave:group.Waves()) {
                    wave.exec&=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
                    for(Word lane=0;lane<Width;++lane) {
                        if(!(wave.exec&LaneBit(lane)))continue;
                        const Word k=lane==0?0:lane==31?1:lane==32?2:3;
                        wave.SetVector(0,lane,(target_base+k*width)*4);
                        target[k]=wide?AtomicValue64(fn,target[k],source[k],0):
                            AtomicValue(fn,Word(target[k]),Word(source[k]),0);
                    }
                }
                const Instruction code[]={
                    {Op::LdsSource2,0,0,0,offset|(wide?LdsSource2Wide:0u)|
                        (Word(fn)<<LdsSource2FunctionShift)},
                    {Op::Halt}};
                checks+=Compare(device,vm,n,code,group,budgets,Status::Halted);
                for(Word k=0;k<4;++k)for(Word p=0;p<width;++p) {
                    assert(group.LdsValue(target_base+k*width+p)==Word(target[k]>>(32*p)));
                    assert(group.LdsValue(source_base+k*width+p)==Word(source[k]>>(32*p)));
                }
            }
        }
    }
    for(auto fn:{AtomicFunction::MinF,AtomicFunction::MaxF}) {
        constexpr Word values[]={0xff800000u,0xc0000000u,0x80000000u,0,
                                  0x40000000u,0x7f800000u};
        WorkgroupState group(64,128);
        auto& wave=group.Waves()[0];
        wave.exec=ValidMask(6);
        for(Word k=0;k<6;++k) {
            assert(group.InitializeLds(k*4,values[k]));
            assert(group.InitializeLds(64+k*4,values[5-k]));
            wave.SetVector(0,k,k*4);
        }
        const Instruction code[]={
            {Op::LdsSource2,0,0,0,16u|(Word(fn)<<LdsSource2FunctionShift)},
            {Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        for(Word k=0;k<6;++k) {
            assert(group.LdsValue(k)==AtomicValue(fn,values[k],values[5-k],0));
            assert(group.LdsValue(16+k)==values[5-k]);
        }
    }
    // Many lanes may update the same destination from a disjoint source;
    // the source value remains stable and the update count is Wave64-wide.
    {
        WorkgroupState group(65,8);
        assert(group.InitializeLds(0,10));
        assert(group.InitializeLds(4,3));
        for(auto& wave:group.Waves())
            for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane))
                wave.SetVector(0,lane,0);
        const Instruction code[]={
            {Op::LdsSource2,0,0,0,1u|(Word(AtomicFunction::Add)<<LdsSource2FunctionShift)},
            {Op::Halt}};
        checks+=Compare(device,vm,65,code,group,budgets,Status::Halted);
        assert(group.LdsValue(0)==10+65*3);
        assert(group.LdsValue(1)==3);
    }
    // Copy may define a previously undefined destination, but an atomic
    // operation cannot read undefined source or destination bytes.
    for(bool copy:{false,true}) {
        WorkgroupState group(64,8);
        assert(group.InitializeLds(4,sentinel));
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(63);
        wave.SetVector(0,63,0);
        const Instruction code[]={
            {Op::LdsSource2,0,0,0,1u|(Word(copy?AtomicFunction::Swap:AtomicFunction::Add)
                <<LdsSource2FunctionShift)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,
                        copy?Status::Halted:Status::UndefinedInput);
        assert(group.LdsDefined(0)==copy);
        if(copy)assert(group.LdsValue(0)==sentinel);
    }
    for(Word failure=0;failure<12;++failure) {
        WorkgroupState group(64,64);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(0)|LaneBit(63);
        for(Word k=0;k<16;++k)assert(group.InitializeLds(k*4,k+10));
        wave.SetVector(0,0,0);
        wave.SetVector(0,63,4);
        Instruction inst{Op::LdsSource2,0,0,0,8u|
                         (Word(AtomicFunction::Add)<<LdsSource2FunctionShift)};
        Status expected=Status::InvalidProgram;
        if(failure==0){wave.SetVector(0,63,2);expected=Status::MemoryFault;}
        if(failure==1){wave.SetVector(0,63,60);expected=Status::MemoryFault;}
        if(failure==2){inst.imm=(inst.imm&~0x7fffu)|0x7fffu;expected=Status::MemoryFault;}
        if(failure==3){wave.vector_defined[0]&=~LaneBit(63);expected=Status::UndefinedInput;}
        if(failure==4){assert(group.InitializeLds(36,0,7));expected=Status::UndefinedInput;}
        if(failure==5){wave.SetVector(0,63,32);inst.imm=(inst.imm&~0x7fffu)|4u;
                       wave.SetVector(0,0,16);expected=Status::ConflictingWrites;}
        if(failure==6)inst.imm|=Mask{1}<<20;
        if(failure==7)inst.dst=1;
        if(failure==8)inst.b=1;
        if(failure==9)inst.imm=8u|(Word(AtomicFunction::CmpSwap)<<LdsSource2FunctionShift);
        if(failure==10){inst.imm=8u|(Word(AtomicFunction::MinF)<<LdsSource2FunctionShift);
                        assert(group.InitializeLds(36,0x7fc00000u));expected=Status::UndefinedInput;}
        if(failure==11)inst.imm=8u|LdsSource2Wide|(Word(AtomicFunction::MaxF)<<LdsSource2FunctionShift);
        std::array<Word,16> before{},defined{};
        for(Word k=0;k<16;++k){before[k]=group.LdsValue(k);defined[k]=group.LdsState(k);}
        const Instruction code[]={inst,{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,expected);
        for(Word k=0;k<16;++k)assert(group.LdsValue(k)==before[k]&&group.LdsState(k)==defined[k]);
    }
    return checks;
}

static unsigned TestLdsConditionalExchange128(Device& device,
                                              Vulkan::VirtualWaveReference& vm) {
    constexpr Word budgets[] = {1, 2, 8};
    const Mask extension = DataShareAtomicExtension(AtomicFunction::ConditionalExchange) |
                           LdsAtomicWide128;
    const Instruction code[] = {
        {Op::LdsWideAccess, 8, 0, 8,
         (1u << 16) | (2u << 17) | (1u << 19) |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << 20) |
             (extension << 32)},
        {Op::Halt},
    };
    unsigned checks = 0;
    {
        WorkgroupState group(64, 16);
        constexpr std::array<Word, 4> initial{0x11111111u, 0x22222222u, 0x33333333u,
                                               0x44444444u};
        for (Word i = 0; i < initial.size(); ++i)
            assert(group.InitializeLds(i * sizeof(Word), initial[i]));
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(31) | LaneBit(32);
        wave.SetVector(0, 31, 0);
        wave.SetVector(0, 32, 0);
        constexpr std::array<Word, 4> lane31{0x80000031u, 0x00000031u, 0x80000033u,
                                              0x00000033u};
        constexpr std::array<Word, 4> lane32{0x80000032u, 0x80000042u, 0x00000032u,
                                              0x80000043u};
        for (Word i = 0; i < lane31.size(); ++i) {
            wave.SetVector(8 + i, 31, lane31[i]);
            wave.SetVector(8 + i, 32, lane32[i]);
        }
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        const std::array<Word, 4> after31{lane31[0], initial[1], lane31[2], initial[3]};
        const std::array<Word, 4> final{lane32[0], lane32[1], lane31[2], lane32[3]};
        for (Word i = 0; i < initial.size(); ++i) {
            assert(wave.vgpr[8 + i][31] == initial[i]);
            assert(wave.vgpr[8 + i][32] == after31[i]);
            assert(group.LdsValue(i) == final[i]);
        }
    }
    {
        WorkgroupState group(64, 16);
        constexpr std::array<Word, 4> initial{0x11111111u, 0x22222222u, 0x33333333u,
                                               0x44444444u};
        for (Word i = 0; i < initial.size(); ++i)
            assert(group.InitializeLds(i * sizeof(Word), initial[i]));
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(0) | LaneBit(32);
        wave.SetVector(0, 0, 0);
        wave.SetVector(0, 32, 4);
        for (Word i = 0; i < 4; ++i) {
            wave.SetVector(8 + i, 0, 0x80000010u + i);
            wave.SetVector(8 + i, 32, 0x80000020u + i);
        }
        checks += Compare(device, vm, 64, code, group, budgets, Status::MemoryFault);
        assert(wave.pc == 0);
        for (Word i = 0; i < initial.size(); ++i) {
            assert(group.LdsValue(i) == initial[i]);
            assert(wave.vgpr[8 + i][0] == 0x80000010u + i);
            assert(wave.vgpr[8 + i][32] == 0x80000020u + i);
        }
    }
    {
        WorkgroupState group(1, 16);
        constexpr std::array<Word, 4> initial{0x11111111u, 0x22222222u, 0x33333333u,
                                               0x44444444u};
        for (Word i = 0; i < initial.size(); ++i)
            assert(group.InitializeLds(i * sizeof(Word), initial[i], i == 3 ? 7u : 15u));
        auto& wave = group.Waves()[0];
        wave.SetVector(0, 0, 0);
        for (Word i = 0; i < 4; ++i) {
            wave.SetVector(8 + i, 0, 0x80000030u + i);
        }
        checks += Compare(device, vm, 1, code, group, budgets, Status::UndefinedInput);
        assert(wave.pc == 0);
        for (Word i = 0; i < initial.size(); ++i) {
            assert(group.LdsValue(i) == initial[i]);
            assert(wave.vgpr[8 + i][0] == 0x80000030u + i);
        }
    }
    // Every source component is part of the transaction preflight. A missing
    // fourth replacement must leave both LDS and all four return registers
    // untouched, even when the first three components are defined.
    {
        WorkgroupState group(64, 16);
        constexpr std::array<Word, 4> initial{0x11111111u, 0x22222222u,
                                               0x33333333u, 0x44444444u};
        for (Word i = 0; i < initial.size(); ++i)
            assert(group.InitializeLds(i * sizeof(Word), initial[i]));
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(31) | LaneBit(32);
        wave.SetVector(0, 31, 0);
        wave.SetVector(0, 32, 0);
        for (Word i = 0; i < 4; ++i) {
            wave.SetVector(8 + i, 31, 0xdead0031u + i);
            wave.SetVector(8 + i, 32, 0xdead0032u + i);
        }
        wave.vector_defined[11] &= ~LaneBit(32);
        checks += Compare(device, vm, 64, code, group, budgets, Status::UndefinedInput);
        for (Word i = 0; i < initial.size(); ++i) {
            assert(group.LdsValue(i) == initial[i]);
            assert(wave.vgpr[8 + i][31] == 0xdead0031u + i);
            assert(wave.vgpr[8 + i][32] == 0xdead0032u + i);
        }
    }
    // A structurally valid operation with an empty EXEC does not read LDS or
    // require address/source registers to be defined.
    {
        WorkgroupState group(1, 16);
        auto& wave = group.Waves()[0];
        wave.exec = 0;
        for (Word i = 0; i < 4; ++i) wave.SetVector(8 + i, 0, 0xbeef0000u + i);
        checks += Compare(device, vm, 1, code, group, budgets, Status::Halted);
        for (Word i = 0; i < 4; ++i) {
            assert(!group.LdsDefined(i));
            assert(wave.vgpr[8 + i][0] == 0xbeef0000u + i);
        }
    }
    return checks;
}

static unsigned TestGdsConditionalExchange128(Device& device,
                                              Vulkan::VirtualWaveReference& vm) {
    constexpr Word budgets[] = {1, 2, 8};
    constexpr Word sentinel = 0xdeadbeefu;
    const Mask extension = GdsWideTransfer | GdsWide128 |
                           DataShareAtomicExtension(AtomicFunction::ConditionalExchange);
    const Instruction code[] = {
        {Op::GdsAccess64, 8, 0, 4,
         GdsWrite | GdsAtomic | GdsReturn |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << GdsFunctionShift) |
             (extension << 32)},
        {Op::Halt},
    };
    unsigned checks = 0;
    for (Word failure = 0; failure < 3; ++failure) {
        WorkgroupState group(64, 0);
        std::vector<Word> data(16, sentinel);
        constexpr std::array<Word, 4> initial{0x11111111u, 0x22222222u,
                                               0x33333333u, 0x44444444u};
        std::copy(initial.begin(), initial.end(), data.begin() + 4);
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(31) | LaneBit(32);
        wave.m0 = (16u << 16u) | 32u;
        wave.m0_defined = true;
        wave.SetVector(0, 31, 0);
        wave.SetVector(0, 32, failure == 1 ? 4u : 0u);
        constexpr std::array<Word, 4> lane31{0x80000031u, 0x00000031u,
                                              0x80000033u, 0x00000033u};
        constexpr std::array<Word, 4> lane32{0x80000032u, 0x80000042u,
                                              0x00000032u, 0x80000043u};
        for (Word i = 0; i < 4; ++i) {
            wave.SetVector(4 + i, 31, lane31[i]);
            wave.SetVector(4 + i, 32, lane32[i]);
            wave.SetVector(8 + i, 31, sentinel);
            wave.SetVector(8 + i, 32, sentinel);
        }
        if (failure == 2) wave.vector_defined[6] &= ~LaneBit(32);

        const Status expected = failure == 1 ? Status::MemoryFault :
                                failure == 2 ? Status::UndefinedInput : Status::Halted;
        const auto expected_initial_data = data;
        const auto kind = ResourceKind::GdsAtomicSnapshot;
        const Gpu::RawBinding binding{{}, 0, Word(data.size()), 0, kind, false, true};
        RawBufferView view{{}, data, 0, kind};
        auto initial_state = Gpu::PackWorkgroup(64, group, Status::Advanced);
        assert(Gpu::AppendRawBuffers(initial_state, std::span{&binding, 1}, data));
        Buffer program(device, Gpu::PackProgram(code)), state(device, initial_state);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));

        Status status = Status::Advanced;
        for (const Word budget : budgets) {
            status = group.Run(code, budget, &view);
            device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)), budget,
                                Word(data.size()), 0, 1});
            auto cpu = Gpu::PackWorkgroup(64, group, status);
            assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
            assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
            ++checks;
            if (status != Status::BudgetExhausted) break;
        }
        assert(status == expected);
        if (failure == 0) {
            constexpr std::array<Word, 4> after31{lane31[0], initial[1], lane31[2], initial[3]};
            constexpr std::array<Word, 4> after32{lane32[0], lane32[1], lane31[2], lane32[3]};
            for (Word i = 0; i < 4; ++i) {
                assert(wave.vgpr[8 + i][31] == initial[i]);
                assert(wave.vgpr[8 + i][32] == after31[i]);
                assert(data[4 + i] == after32[i]);
            }
        } else {
            assert(data == expected_initial_data);
            for (Word i = 0; i < 4; ++i) {
                assert(wave.vgpr[8 + i][31] == sentinel);
                assert(wave.vgpr[8 + i][32] == sentinel);
            }
        }
    }
    return checks;
}

static unsigned TestGwsFenceRetirement(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word groups = 3, count = 16, invocations = 64;
    constexpr Word gw = Gpu::GroupWords(invocations, 0);
    unsigned checks = 0;
    for (bool certified : {false, true}) {
        std::vector<Word> gds(count * 4, 0);
        auto gws = MakeGwsStorage(groups, 1, 1);
        const Instruction code[] = {
            {Op::Gws, 0, 2, 0, GwsControl(GwsFunction::Init, 0)},
            {Op::GdsAccess32, 0, 0, 1, GdsWrite},
            {Op::Gws, 0, 2, 0, GwsControl(GwsFunction::Barrier, 0, certified)},
            {Op::GdsAccess32, 0, 0, 1, GdsWrite},
            {Op::Halt},
        };
        std::array<WorkgroupState, groups> cpu{
            WorkgroupState(invocations, 0), WorkgroupState(invocations, 0),
            WorkgroupState(invocations, 0)};
        std::array<Status, groups> statuses{};
        std::vector<Word> packed;
        for (Word i = 0; i < groups; ++i) {
            auto& wave = cpu[i].Waves()[0];
            wave.exec = LaneBit(32);
            wave.m0_defined = true;
            wave.m0 = count * 4;
            wave.pc = i ? 2 : 0;
            wave.SetVector(0, 32, 0);
            wave.SetVector(1, 32, 42 + i);
            wave.SetVector(2, 32, groups - 1);
            const auto state = Gpu::PackWorkgroup(invocations, cpu[i], Status::Advanced);
            packed.insert(packed.end(), state.begin(), state.end());
        }
        const std::array<Gpu::RawBinding, 2> bindings{{
            {{}, 0, count, 0, ResourceKind::GdsDispatchSnapshot},
            {{}, Word(gds.size()), Word(gws.size()), 0, ResourceKind::GwsSnapshot},
        }};
        auto storage = gds;
        storage.insert(storage.end(), gws.begin(), gws.end());
        assert(Gpu::AppendRawBuffers(packed, bindings, storage));
        Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        const auto step = [&](Word group, Status expected = Status::BudgetExhausted) {
            std::array<RawBufferView, 2> views{{
                {{}, gds, 0, ResourceKind::GdsDispatchSnapshot, false, group + 1},
                {{}, gws, 0, ResourceKind::GwsSnapshot, false, group + 1},
            }};
            statuses[group] = cpu[group].Run(code, 1, views);
            assert(statuses[group] == expected);
            device.Execute(vm, {Gpu::AbiVersion, groups, invocations, 0,
                                Word(std::size(code)), 1, Word(storage.size()), group, 2, group + 1});
            for (Word i = 0; i < groups; ++i) {
                const auto expected_state = Gpu::PackWorkgroup(invocations, cpu[i], statuses[i]);
                assert(std::equal(expected_state.begin(), expected_state.end(),
                                  state.mapped + i * gw));
            }
            const auto* data = state.mapped + groups * gw + 2 * Gpu::RawBufferHeader;
            assert(std::equal(gds.begin(), gds.end(), data));
            assert(std::equal(gws.begin(), gws.end(), data + gds.size()));
            ++checks;
        };
        step(0); // initialize
        step(0); // producer store
        const auto producer = gds;
        assert(producer[0] == 42 && producer[count * 2] != 0);
        step(0);
        step(1);
        step(0); // retry a pending barrier without releasing it
        assert(gds == producer);
        step(2);
        assert(gds[0] == 42);
        if (!certified) {
            assert(gds == producer);
            step(2, Status::ConflictingWrites);
            assert(gds == producer);
            continue;
        }
        assert(std::ranges::all_of(std::span{gds}.subspan(count),
                                   [](Word value) { return value == 0; }));
        step(2); // last arrival may execute in the next phase
        const auto consumer = gds;
        assert(consumer[0] == 44 && consumer[count * 2] != 0);
        step(0); // retire the earlier arrival; must not reset again
        step(1);
        assert(gds == consumer && GwsQuiescent(gws));
        step(0, Status::ConflictingWrites);
        assert(gds == consumer);
    }

    // Host-side ABI validation rejects metadata overlaps even if the
    // logical GDS payload and the GWS table do not intersect.
    const auto sync = MakeGwsStorage(1, 1, 1);
    const Word total = count * 4 + Word(sync.size()) + 1;
    const Gpu::RawBinding gds{{}, 0, count, 0, ResourceKind::GdsDispatchSnapshot};
    Gpu::RawBinding gws{{}, count * 4, Word(sync.size()), 0, ResourceKind::GwsSnapshot};
    assert(Gpu::RawBindingsFit(std::array{gds, gws}, total));
    assert(Gpu::RawBindingsFit(std::array{gws, gds}, total));
    Gpu::RawBinding overlap{{}, count * 3, 1, 4, ResourceKind::Buffer};
    assert(!Gpu::RawBindingsFit(std::array{gds, gws, overlap}, total));
    assert(!Gpu::RawBindingsFit(std::array{overlap, gws, gds}, total));
    overlap.first = total - 1;
    assert(Gpu::RawBindingsFit(std::array{gds, gws, overlap}, total));
    gws.first = count;
    assert(!Gpu::RawBindingsFit(std::array{gds, gws}, total));
    return checks;
}

static unsigned TestPartialGwsGroupFences(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word groups = 2, invocations = 128, waves = 2, count = 16;
    const Word gw = Gpu::GroupWords(invocations, 0);
    unsigned checks = 0;
    for (bool certified : {false, true}) {
        std::vector<Word> gds(count * 4);
        auto gws = MakeGwsStorage(groups, waves, 1);
        // Model the state immediately after an initializer has retired.
        gws[GwsResourceBase] = Word(GwsResourceMode::Neutral);
        gws[GwsResourceBase + 1] = waves - 1;
        const Instruction code[] = {
            {Op::GdsAccess32, 0, 0, 1, GdsWrite},
            {Op::Gws, 0, 2, 0, GwsControl(GwsFunction::Barrier, 0, certified)},
            {Op::GdsAccess32, 3, 0, 0, 0},
            {Op::Halt},
        };
        std::array<WorkgroupState, groups> cpu{
            WorkgroupState(invocations, 0), WorkgroupState(invocations, 0)};
        std::array<Status, groups> statuses{};
        statuses.fill(Status::Advanced);
        std::vector<Word> packed;
        for (Word group = 0; group < groups; ++group) {
            for (Word w = 0; w < waves; ++w) {
                auto& wave = cpu[group].Waves()[w];
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                wave.m0 = count * 4;
                // Group zero is the only barrier participant.
                wave.pc = w ? (group ? 2u : 1u) : 0u;
                wave.SetVector(0, 32, group && !w ? 4u : 0u);
                wave.SetVector(1, 32, 100u + group);
                wave.SetVector(2, 32, waves - 1);
            }
            const auto initial = Gpu::PackWorkgroup(invocations, cpu[group], Status::Advanced);
            packed.insert(packed.end(), initial.begin(), initial.end());
        }
        const std::array<Gpu::RawBinding, 2> bindings{{
            {{}, 0, count, 0, ResourceKind::GdsDispatchSnapshot},
            {{}, Word(gds.size()), Word(gws.size()), 0, ResourceKind::GwsSnapshot},
        }};
        auto storage = gds;
        storage.insert(storage.end(), gws.begin(), gws.end());
        assert(Gpu::AppendRawBuffers(packed, bindings, storage));
        Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        const auto step = [&](Word group, Status expected = Status::BudgetExhausted) {
            std::array<RawBufferView, 2> views{{
                {{}, gds, 0, ResourceKind::GdsDispatchSnapshot, false, group + 1},
                {{}, gws, 0, ResourceKind::GwsSnapshot, false, group + 1},
            }};
            statuses[group] = cpu[group].Run(code, 1, views);
            assert(statuses[group] == expected);
            device.Execute(vm, {Gpu::AbiVersion, groups, invocations, 0,
                                Word(std::size(code)), 1, Word(storage.size()), group, 2, group + 1});
            for (Word i = 0; i < groups; ++i) {
                const auto expected_state = Gpu::PackWorkgroup(invocations, cpu[i], statuses[i]);
                assert(std::equal(expected_state.begin(), expected_state.end(),
                                  state.mapped + i * gw));
            }
            const auto* data = state.mapped + groups * gw + 2 * Gpu::RawBufferHeader;
            assert(std::equal(gds.begin(), gds.end(), data));
            assert(std::equal(gws.begin(), gws.end(), data + gds.size()));
            ++checks;
        };
        step(0); // first group writes word zero
        step(1); // nonparticipant writes word one
        const auto producer = gds;
        assert(gds[0] == 100 && gds[1] == 101);
        assert(gds[count] && gds[count + 1]);
        step(0); // wave one waits
        assert(gds == producer);
        step(0); // wave zero releases the partial rendezvous
        auto expected = producer;
        if (certified)
            expected[count] = 0;
        assert(gds == expected);
        step(0); // wave one retires, without clearing any ledger again
        assert(gds == expected && GwsQuiescent(gws));
        step(0); // wave zero reads its own write
        step(0, certified ? Status::BudgetExhausted : Status::ConflictingWrites);
        if (certified)
            assert(cpu[0].Waves()[1].vgpr[3][32] == 100);
        // Group one's wave must never obtain cross-group read permission
        // merely because the producer's group had an internal rendezvous.
        const auto before_conflict = gds;
        step(1, Status::ConflictingWrites);
        assert(gds == before_conflict);
    }
    return checks;
}

static unsigned TestScopedGwsHandoffs(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word groups = 3, invocations = 64, count = 16;
    const Word gw = Gpu::GroupWords(invocations, 0);
    unsigned checks = 0;
    for (bool full_fence : {false, true}) {
        std::vector<Word> gds(count * 4);
        auto gws = MakeGwsStorage(groups, 1, 2);
        for (Word rid = 0; rid < 2; ++rid) {
            const Word at = GwsResourceBase + rid * GwsResourceWords;
            gws[at] = Word(GwsResourceMode::Neutral);
            gws[at + 1] = rid + 1;
        }
        const Instruction partial{Op::Gws, 0, 2, 0, GwsControl(GwsFunction::Barrier, 0, true)};
        const Instruction full{Op::Gws, 0, 4, 0, GwsControl(GwsFunction::Barrier, 1, true)};
        const Instruction store{Op::GdsAccess32, 0, 0, 1, GdsWrite};
        const Instruction read{Op::GdsAccess32, 3, 0, 0, 0};
        const Instruction code[] = {
            store, partial, read, partial, {Op::Branch, 0, 0, 0, 10},
            partial, read, partial, store, {Op::Branch, 0, 0, 0, 10},
            full, read, {Op::Halt},
        };
        std::array<WorkgroupState, groups> cpu{
            WorkgroupState(invocations, 0), WorkgroupState(invocations, 0),
            WorkgroupState(invocations, 0)};
        std::array<Status, groups> statuses{};
        statuses.fill(Status::Advanced);
        std::vector<Word> packed;
        for (Word group = 0; group < groups; ++group) {
            auto& wave = cpu[group].Waves()[0];
            wave.exec = LaneBit(32);
            wave.m0_defined = true;
            wave.m0 = count * 4;
            wave.pc = group == 0 ? 0u : group == 1 ? 5u : full_fence ? 10u : 11u;
            wave.SetVector(0, 32, 0);
            wave.SetVector(1, 32, 100u + group);
            wave.SetVector(2, 32, 1);
            wave.SetVector(4, 32, 2);
            const auto initial = Gpu::PackWorkgroup(invocations, cpu[group], Status::Advanced);
            packed.insert(packed.end(), initial.begin(), initial.end());
        }
        const std::array<Gpu::RawBinding, 2> bindings{{
            {{}, 0, count, 0, ResourceKind::GdsDispatchSnapshot},
            {{}, Word(gds.size()), Word(gws.size()), 0, ResourceKind::GwsSnapshot},
        }};
        auto storage = gds;
        storage.insert(storage.end(), gws.begin(), gws.end());
        assert(Gpu::AppendRawBuffers(packed, bindings, storage));
        Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        const auto step = [&](Word group, Status expected = Status::BudgetExhausted) {
            std::array<RawBufferView, 2> views{{
                {{}, gds, 0, ResourceKind::GdsDispatchSnapshot, false, group + 1},
                {{}, gws, 0, ResourceKind::GwsSnapshot, false, group + 1},
            }};
            statuses[group] = cpu[group].Run(code, 1, views);
            assert(statuses[group] == expected);
            device.Execute(vm, {Gpu::AbiVersion, groups, invocations, 0,
                                Word(std::size(code)), 1, Word(storage.size()), group, 2, group + 1});
            for (Word i = 0; i < groups; ++i) {
                const auto expected_state = Gpu::PackWorkgroup(invocations, cpu[i], statuses[i]);
                assert(std::equal(expected_state.begin(), expected_state.end(),
                                  state.mapped + i * gw));
            }
            const auto* data = state.mapped + groups * gw + 2 * Gpu::RawBufferHeader;
            assert(std::equal(gds.begin(), gds.end(), data));
            assert(std::equal(gws.begin(), gws.end(), data + gds.size()));
            ++checks;
        };
        step(0); // producer
        step(0); // first arrival
        step(1); // release, establish cohort {0, 1}
        assert(gws[3] == 2 && gds[count * 2] == 0);
        assert(GwsScopeAllows(gws, 0, 0) && GwsScopeAllows(gws, 1, 0));
        assert(!GwsScopeAllows(gws, 2, 0) && GwsScopeAllows(gws, 2, 1));
        step(0); // retire without another release
        step(1); // peer reads producer
        step(0); // shared reads now have no unique owner
        assert(cpu[1].Waves()[0].vgpr[3][32] == 100);
        assert(gds[count * 2] == GdsReadAccess);
        step(1); // second partial arrival
        step(0); // release the protected shared read history
        assert(gds[count * 2] == 0 && !GwsScopeAllows(gws, 2, 0));
        step(1);
        step(1); // new writer
        assert(gds[0] == 101);
        step(1);
        step(0);
        if (!full_fence) {
            const auto before = gds;
            const auto sync_before = gws;
            step(2, Status::ConflictingWrites);
            assert(gds == before && gws == sync_before);
            continue;
        }
        step(2);
        step(0);
        step(1); // full fence resets the cohort and all three metadata planes
        assert(gws[3] == 0 && GwsScopeAllows(gws, 2, 0));
        assert(std::ranges::all_of(std::span{gds}.subspan(count),
                                   [](Word value) { return value == 0; }));
        step(2);
        step(0);
        assert(GwsQuiescent(gws));
        step(2);
        assert(cpu[2].Waves()[0].vgpr[3][32] == 101);
    }
    return checks;
}

static unsigned TestCertifiedGwsSemaphoreHandoffs(Device& device,
                                                     Vulkan::VirtualWaveReference& vm) {
    constexpr Word groups = 3, invocations = 64, count = 16;
    const Word gw = Gpu::GroupWords(invocations, 0);
    unsigned checks = 0;
    // An acquire can be issued before or after the producer's release.
    // A token with ambiguous origin or a post-release producer access
    // must never authorize a cross-group GDS read.
    for (bool queued : {false, true}) {
        for (Word mode = 0; mode < 5; ++mode) {
            std::vector<Word> gds(count * 4);
            auto gws = MakeGwsStorage(groups, 1, 1);
            gws[GwsResourceBase] = Word(GwsResourceMode::Neutral);
            gws[GwsResourceBase + 1] = mode == 4 ? 1u : 0u;
            const Instruction store{Op::GdsAccess32, 0, 0, 1, GdsWrite};
            const Instruction read{Op::GdsAccess32, 3, 0, 0, 0};
            const Instruction signal{Op::Gws, 0, 0, 0,
                GwsControl(GwsFunction::Signal, 0, mode != 1)};
            const Instruction acquire{Op::Gws, 0, 0, 0, GwsControl(GwsFunction::Acquire, 0)};
            const Instruction code[] = {
                store, signal,
                mode == 2 ? store : mode == 3 ? signal : Instruction{Op::Nop},
                {Op::Halt}, acquire, read, {Op::Halt}, read, {Op::Halt},
            };
            std::array<WorkgroupState, groups> cpu{
                WorkgroupState(invocations, 0), WorkgroupState(invocations, 0),
                WorkgroupState(invocations, 0)};
            std::array<Status, groups> statuses{};
            statuses.fill(Status::Advanced);
            std::vector<Word> packed;
            for (Word group = 0; group < groups; ++group) {
                auto& wave = cpu[group].Waves()[0];
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                wave.m0 = count * 4;
                wave.pc = group == 0 ? 0u : group == 1 ? 4u : 7u;
                wave.SetVector(0, 32, 0);
                wave.SetVector(1, 32, 100u + group);
                const auto initial = Gpu::PackWorkgroup(invocations, cpu[group], Status::Advanced);
                packed.insert(packed.end(), initial.begin(), initial.end());
            }
            const std::array<Gpu::RawBinding, 2> bindings{{
                {{}, 0, count, 0, ResourceKind::GdsDispatchSnapshot},
                {{}, Word(gds.size()), Word(gws.size()), 0, ResourceKind::GwsSnapshot},
            }};
            auto storage = gds;
            storage.insert(storage.end(), gws.begin(), gws.end());
            assert(Gpu::AppendRawBuffers(packed, bindings, storage));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            const auto step = [&](Word group, Status expected = Status::BudgetExhausted) {
                std::array<RawBufferView, 2> views{{
                    {{}, gds, 0, ResourceKind::GdsDispatchSnapshot, false, group + 1},
                    {{}, gws, 0, ResourceKind::GwsSnapshot, false, group + 1},
                }};
                statuses[group] = cpu[group].Run(code, 1, views);
                assert(statuses[group] == expected);
                device.Execute(vm, {Gpu::AbiVersion, groups, invocations, 0,
                                    Word(std::size(code)), 1, Word(storage.size()), group, 2,
                                    group + 1});
                for (Word i = 0; i < groups; ++i) {
                    const auto expected_state = Gpu::PackWorkgroup(invocations, cpu[i], statuses[i]);
                    assert(std::equal(expected_state.begin(), expected_state.end(),
                                      state.mapped + i * gw));
                }
                const auto* data = state.mapped + groups * gw + 2 * Gpu::RawBufferHeader;
                assert(std::equal(gds.begin(), gds.end(), data));
                assert(std::equal(gws.begin(), gws.end(), data + gds.size()));
                ++checks;
            };
            // An initial token is not a producer release. In that case
            // force the acquire to occur after the signal for both schedules.
            const bool waits = queued && mode != 4;
            step(0);
            if (waits) {
                step(1);
                assert(cpu[1].Waves()[0].pc == 4);
            }
            step(0);
            const bool unique = mode == 0 || mode == 2 || mode == 3;
            assert(gws[GwsResourceBase + 2] == (unique ? 1u : 0u));
            if (mode == 2 || mode == 3) {
                step(0);
                assert(gws[GwsResourceBase + 2] == 0);
            }
            step(1);
            assert(cpu[1].Waves()[0].pc == 5 && GwsQuiescent(gws));
            assert(gws[GwsResourceBase + 2] == 0);
            if (mode == 0) {
                assert(gws[3] == 2 && gds[count * 2] == 0);
                assert(!GwsScopeAllows(gws, 2, 0));
                step(1);
                assert(cpu[1].Waves()[0].vgpr[3][32] == 100);
                const auto before = gds;
                step(2, Status::ConflictingWrites);
                assert(gds == before);
            } else {
                assert(gws[3] == 0 && gds[count * 2] != 0);
                const auto before = gds;
                step(1, Status::ConflictingWrites);
                assert(gds == before);
            }
        }
    }
    return checks;
}

static unsigned TestPhysicalGwsPartitions(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word invocations = 64, groups = 1;
    const Word gw = Gpu::GroupWords(invocations, 0);
    unsigned checks = 0;
    assert(MakeGwsStorage(groups, 1, GwsPartition{63, 2}).empty());
    assert(MakeGwsStorage(groups, 1, GwsPartition{64, 1}).empty());
    assert(MakeGwsStorage(groups, 1, GwsPartition{0, 0}).empty());
    for (const auto partition : {GwsPartition{0, 64}, GwsPartition{13, 4},
                                 GwsPartition{63, 1}}) {
        for (Word selector : {0u, 1u, 3u, 4u, 63u}) {
            for (Word base : {0u, 1u, 63u}) {
                auto gws = MakeGwsStorage(groups, 1, partition);
                const Instruction code[] = {
                    {Op::Gws, 0, 2, 0, GwsControl(GwsFunction::Init, selector)},
                    {Op::Gws, 0, 0, 0, GwsControl(GwsFunction::Signal, selector, true)},
                    {Op::Gws, 0, 0, 0, GwsControl(GwsFunction::Acquire, selector)},
                    {Op::Halt},
                };
                WorkgroupState cpu(invocations, 0);
                auto& wave = cpu.Waves()[0];
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                wave.m0 = base << 16;
                wave.SetVector(2, 32, 0);
                const Word relative = (base + selector) & 63u;
                const bool valid = relative < partition.count;
                auto packed = Gpu::PackWorkgroup(invocations, cpu, Status::Advanced);
                const Gpu::RawBinding binding{{}, 0, Word(gws.size()), 0,
                                               ResourceKind::GwsSnapshot};
                assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, gws));
                Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                RawBufferView view{{}, gws, 0, ResourceKind::GwsSnapshot, false, 1};
                const auto step = [&](Status expected) {
                    const auto status = cpu.Run(code, 1, &view);
                    assert(status == expected);
                    device.Execute(vm, {Gpu::AbiVersion, groups, invocations, 0,
                        Word(std::size(code)), 1, Word(gws.size()), 0, 1, 1});
                    const auto expected_state = Gpu::PackWorkgroup(invocations, cpu, status);
                    assert(std::equal(expected_state.begin(), expected_state.end(), state.mapped));
                    assert(std::equal(gws.begin(), gws.end(),
                                      state.mapped + gw + Gpu::RawBufferHeader));
                    ++checks;
                };
                const auto initial = gws;
                step(valid ? Status::BudgetExhausted : Status::MemoryFault);
                if (!valid) {
                    assert(gws == initial);
                    continue;
                }
                const Word resource = GwsResourceBase +
                                      (partition.base + relative) * GwsResourceWords;
                assert(gws[resource] == Word(GwsResourceMode::Neutral));
                step(Status::BudgetExhausted);
                assert(gws[resource + 1] == 1 && gws[resource + 2] == 1);
                step(Status::BudgetExhausted);
                assert(gws[resource + 1] == 0 && gws[resource + 2] == 0);
                for (Word rid = 0; rid < GwsMaxResources; ++rid) {
                    const Word at = GwsResourceBase + rid * GwsResourceWords;
                    if (at != resource)
                        assert(std::ranges::all_of(std::span{gws}.subspan(at, GwsResourceWords),
                                                   [](Word value) { return value == 0; }));
                }
                assert(GwsQuiescent(gws));
            }
        }
    }
    return checks;
}

static unsigned TestGwsGdsDispatchFences(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word groups = 3, count = 64;
    unsigned checks = 0;
    // A producer owns each location in phase one. Every consumer belongs
    // to a different workgroup. A second rendezvous then allows consumers
    // to overwrite those locations. Exercise both resident and spilled
    // replay without assuming a fixed physical subgroup width.
    for (Word invocations : {1u, 64u, 65u, 128u}) {
        const Word waves = Gpu::WaveCount(invocations);
        const Word participants = groups * waves;
        const Word gw = Gpu::GroupWords(invocations, 0);
        for (bool wide : {false, true}) {
            const Word width = wide ? 2u : 1u;
            const auto op = wide ? Op::GdsAccess64 : Op::GdsAccess32;
            for (Word mode = 0; mode < 4; ++mode) {
                // mode 0: all waves have a drain certificate.
                // mode 1: no drain certificate.
                // mode 2: only a subset participates in each generation.
                // mode 3: one participant bypasses the draining entry.
                const Word capacity = mode == 0 ? (invocations == 65 ? 1u : 2u) : groups;
                std::vector<Word> gds(count * 4, 0);
                std::fill_n(gds.begin(), count, 0xfedcba98u);
                auto gws = MakeGwsStorage(groups, waves, 1);
                const Word initial = mode == 2 ? waves - 1 : participants - 1;
                const Instruction code[] = {
                    {Op::Gws, 0, 4, 0, GwsControl(GwsFunction::Init, 0)},
                    {op, 0, 0, 1, GdsWrite},
                    {Op::Gws, 0, 4, 0, GwsControl(GwsFunction::Barrier, 0, mode != 1)},
                    {op, 5, 2, 0, 0},
                    {Op::Gws, 0, 4, 0, GwsControl(GwsFunction::Barrier, 0, true)},
                    {op, 0, 2, 3, GdsWrite},
                    {Op::Halt},
                    {op, 0, 0, 1, GdsWrite},
                    {Op::Gws, 0, 4, 0, GwsControl(GwsFunction::Barrier, 0)},
                    {Op::Branch, 0, 0, 0, 3},
                };
                std::array<WorkgroupState, groups> cpu{
                    WorkgroupState(invocations, 0), WorkgroupState(invocations, 0),
                    WorkgroupState(invocations, 0)};
                std::array<Status, groups> statuses{};
                std::array<std::vector<Word>, groups> initial_state;
                for (Word group = 0; group < groups; ++group) {
                    for (Word w = 0; w < waves; ++w) {
                        auto& wave = cpu[group].Waves()[w];
                        const Word index = group * waves + w;
                        const Word other = (index + waves) % participants;
                        wave.exec = LaneBit(0);
                        wave.m0_defined = true;
                        wave.m0 = count * 4;
                        wave.pc = index ? 1u : 0u;
                        if (mode == 3 && index == participants - 1)
                            wave.pc = 7;
                        // v1 and v2 must not overlap a 64-bit store operand.
                        wave.SetVector(0, 0, index * width * 4);
                        wave.SetVector(1, 0, 100u + index);
                        wave.SetVector(2, 0, other * width * 4);
                        wave.SetVector(3, 0, 200u + index);
                        wave.SetVector(4, 0, initial);
                        if (wide) {
                            wave.SetVector(7, 0, 100u + index);
                            wave.SetVector(8, 0, 1000u + index);
                            wave.SetVector(9, 0, 200u + index);
                            wave.SetVector(10, 0, 2000u + index);
                        }
                    }
                    initial_state[group] = Gpu::PackWorkgroup(invocations, cpu[group], Status::Advanced);
                }
                auto executable = std::vector<Instruction>(std::begin(code), std::end(code));
                if (wide) {
                    executable[1].b = executable[7].b = 7;
                    executable[5].b = 9;
                }
                const std::array<Gpu::RawBinding, 2> bindings{{
                    {{}, 0, count, 0, ResourceKind::GdsDispatchSnapshot},
                    {{}, Word(gds.size()), Word(gws.size()), 0, ResourceKind::GwsSnapshot},
                }};
                std::vector<Word> storage = gds;
                storage.insert(storage.end(), gws.begin(), gws.end());
                constexpr Word slices = 32;
                const auto plan = PlanComputeBatches({groups, 1, 1}, gw, 2,
                    storage.size() * sizeof(Word),
                    (Mask{capacity} * gw + 2 * Gpu::RawBufferHeader + storage.size()) * sizeof(Word));
                assert(plan && plan->capacity == capacity);
                auto schedule = ComputeReplaySchedule::Create(*plan, slices, false,
                    ComputeReplaySchedule::MaxCheckpointBytes, true);
                assert(schedule && schedule->Interleaved());
                std::vector<Word> packed(capacity * gw);
                assert(Gpu::AppendRawBuffers(packed, bindings, storage));
                Buffer program(device, Gpu::PackProgram(executable)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                bool failed = false;
                for (Word round = 0; round < slices && !schedule->Done() && !failed; ++round) {
                    for (Word first = 0; first < groups && !failed;) {
                        const auto batch = schedule->GetBatch(first);
                        if (!schedule->BatchLive(batch)) {
                            first += batch.count;
                            continue;
                        }
                        auto resident = std::span{state.mapped, std::size_t{batch.count} * gw};
                        if (!round) {
                            for (Word i = 0; i < batch.count; ++i)
                                std::ranges::copy(initial_state[first + i], resident.begin() + i * gw);
                        } else if (schedule->Spilled()) {
                            assert(schedule->Restore(batch, resident));
                        }
                        for (Word i = 0; i < batch.count; ++i) {
                            const Word absolute = first + i;
                            if (!schedule->Live(absolute))
                                continue;
                            assert(schedule->Issue(absolute));
                            const auto old_gds = gds;
                            const auto old_gws = gws;
                            std::array<RawBufferView, 2> views{{
                                {{}, gds, 0, ResourceKind::GdsDispatchSnapshot, false, absolute + 1},
                                {{}, gws, 0, ResourceKind::GwsSnapshot, false, absolute + 1},
                            }};
                            statuses[absolute] = cpu[absolute].Run(executable, 1, views);
                            device.Execute(vm, {Gpu::AbiVersion, capacity, invocations, 0,
                                Word(executable.size()), 1, Word(storage.size()), i, 2, absolute + 1});
                            const auto expected = Gpu::PackWorkgroup(invocations, cpu[absolute],
                                                                     statuses[absolute]);
                            assert(std::equal(expected.begin(), expected.end(), resident.begin() + i * gw));
                            const auto* data = state.mapped + plan->resource_offset / sizeof(Word);
                            assert(std::equal(gds.begin(), gds.end(), data));
                            assert(std::equal(gws.begin(), gws.end(), data + gds.size()));
                            assert(schedule->Observe(absolute, resident[i * gw]));
                            ++checks;
                            if (schedule->Failed(absolute)) {
                                assert(mode != 0 && statuses[absolute] == Status::ConflictingWrites);
                                assert(gds == old_gds && gws == old_gws);
                                failed = true;
                                break;
                            }
                            assert(!schedule->Exhausted(absolute));
                        }
                        if (!failed && schedule->Spilled())
                            assert(schedule->Save(batch, resident));
                        first += batch.count;
                    }
                }
                if (mode) {
                    assert(failed);
                    continue;
                }
                assert(schedule->Done() && !failed && GwsQuiescent(gws));
                assert(gws[GwsResourceBase + 2] == 2u);
                for (Word group = 0; group < groups; ++group) {
                    for (Word w = 0; w < waves; ++w) {
                        const Word index = group * waves + w;
                        const Word other = (index + waves) % participants;
                        const auto& wave = cpu[group].Waves()[w];
                        assert(wave.vgpr[5][0] == 100u + other);
                        assert(gds[other * width] == 200u + index);
                        if (wide) {
                            assert(wave.vgpr[6][0] == 1000u + other);
                            assert(gds[other * width + 1] == 2000u + index);
                        }
                    }
                }
            }
        }
    }
    return checks;
}

static unsigned TestGraphicsSynchronizedBatch(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    constexpr Word count = 3, invocations = 64;
    const Instruction code[] = {
        {Op::Gws, 0, 1, 0, GwsControl(GwsFunction::Init, 0)},
        {Op::GdsAccess32, 0, 0, 2, GdsWrite},
        {Op::Gws, 0, 1, 0, GwsControl(GwsFunction::Barrier, 0, true)},
        {Op::GdsAccess32, 3, 0, 0, 0},
        {Op::PatchMemoryTransfer, 3, 0, 8, (ScalarRegisters << 15) | 16384u | 4096u},
        {Op::Gws, 0, 1, 0, GwsControl(GwsFunction::Barrier, 0, true)},
        {Op::Halt},
    };
    unsigned checks = 0;
    for (Word quantum : {1u, 2u, 5u}) {
        std::vector<WorkgroupState> groups;
        for (Word i = 0; i < count; ++i) {
            groups.emplace_back(invocations, 0);
            auto& wave = groups.back().Waves()[0];
            wave.exec = LaneBit(32);
            wave.m0_defined = true;
            wave.m0 = 4 * sizeof(Word);
            wave.SetVector(0, 32, 0);
            wave.SetVector(1, 32, count - 1);
            wave.SetVector(2, 32, 99);
            wave.SetVector(4, 32, 100u + i);
            for (Word reg = 8; reg < 12; ++reg)
                wave.SetScalar(reg, 0);
            wave.pc = i ? 2 : 0;
        }
        const std::array<Word, 4> gds{10, 20, 30, 40};
        const std::array<Word, 4> input{11, 22, 33, 44};
        const Gpu::RawBinding input_binding{{0x1000, 0, 16, 0}, 0, 4, 4,
                                            ResourceKind::Buffer, false, false, true};
        const R::ReadOnlyBufferSet immutable{std::span{&input_binding, 1}, input};
        const std::array<Word, 6> patch{0, 2, 0, 0, 0, 0};
        const Gpu::RawBinding patch_binding{{}, 0, static_cast<Word>(patch.size()), 8,
                                           ResourceKind::PatchMemory};
        std::array<R::ReadOnlyBufferSet, count> scratch;
        scratch.fill({std::span{&patch_binding, 1}, patch});
        assert(!R::DrawSynchronizedBatch::Create(groups, {0, 1}, gds, 0));
        auto batch = R::DrawSynchronizedBatch::Create(groups, {0, 1}, gds,
            R::DrawSynchronizedBatch::MaxCheckpointBytes, immutable, scratch);
        auto cpu_batch = R::DrawSynchronizedBatch::Create(groups, {0, 1}, gds,
            R::DrawSynchronizedBatch::MaxCheckpointBytes, immutable, scratch);
        assert(batch && cpu_batch);
        const auto run = [&](const Gpu::Dispatch& dispatch, std::span<const Word> program_words,
                             std::span<Word> packed) {
            Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
            Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            device.Execute(vm, dispatch);
            std::copy_n(state.mapped, packed.size(), packed.begin());
            ++checks;
            return true;
        };
        // The scheduler retains a stable participant ID across yields,
        // even when the first group consumes a different number of slices.
        auto output = batch->Execute(code, 32, quantum, run);
        auto reference = cpu_batch->ExecuteReference(groups, code, 32, quantum);
        assert(output && reference && output->groups.size() == count);
        assert(output->groups == reference->groups && output->gds == reference->gds);
        assert(output->stage_outputs == reference->stage_outputs);
        for (Word i = 0; i < count; ++i)
            assert((output->stage_outputs[i] == std::vector<Word>{0, 2, 99, 1, 100 + i, 1}));
        const std::array<Word, 4> expected_gds{99, 20, 30, 40};
        assert(std::ranges::equal(output->gds, expected_gds));
        for (const auto& packed : output->groups) {
            assert(packed[0] == Word(Status::Halted));
            assert(packed[Gpu::HeaderWords + Gpu::Vgpr + 3 * Width + 32] == 99);
        }
        assert(!batch->Execute(code, 32, quantum, run)); // single-use transaction
        // A budget failure never returns the private shared GDS backing.
        auto exhausted = R::DrawSynchronizedBatch::Create(groups, {0, 1}, gds,
            R::DrawSynchronizedBatch::MaxCheckpointBytes, immutable, scratch);
        assert(exhausted && !exhausted->Execute(code, 1, quantum, run));
        auto corrupt = R::DrawSynchronizedBatch::Create(groups, {0, 1}, gds,
            R::DrawSynchronizedBatch::MaxCheckpointBytes, immutable, scratch);
        assert(corrupt);
        assert(!corrupt->Execute(code, 32, quantum, [&](const auto& dispatch, auto program,
                                                       std::span<Word> packed) {
            if (!run(dispatch, program, packed))
                return false;
            // GDS has four tracking planes; immutable data follows it.
            packed[packed.size() - dispatch.buffer_words + gds.size() * 4] ^= 1;
            return true;
        }));
        auto corrupt_scratch = R::DrawSynchronizedBatch::Create(groups, {0, 1}, gds,
            R::DrawSynchronizedBatch::MaxCheckpointBytes, immutable, scratch);
        assert(corrupt_scratch);
        assert(!corrupt_scratch->Execute(code, 32, quantum, [&](const auto& dispatch, auto program,
                                                               std::span<Word> packed) {
            if (!run(dispatch, program, packed))
                return false;
            packed[packed.size() - patch.size()] ^= 1;
            return true;
        }));
    }
    return checks;
}

static unsigned TestOrderedGdsGraphicsParticipants(Device& device,
                                                    Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    using Batch = R::DrawSynchronizedBatch;
    constexpr Word participants = 3, base = 16, size = 32, offset = 8;
    constexpr Word counter = (base + offset) / sizeof(Word);
    constexpr Word swap = GdsWrite | GdsAtomic | GdsReturn |
                          (Word(AtomicFunction::Swap) << GdsFunctionShift);
    const Instruction code[] = {
        {Op::GdsAccess32, 9, 1, 0,
         offset | swap | (Mask{GdsOrderedCount | GdsOrderedRelease | GdsOrderedDone |
                               GdsOrderedSwap} << 32)},
        {Op::Halt},
    };
    std::vector<WorkgroupState> groups;
    groups.reserve(participants);
    for (Word group = 0; group < participants; ++group) {
        groups.emplace_back(64, 0);
        auto& wave = groups.back().Waves()[0];
        wave.m0 = (base << 16) | size;
        wave.m0_defined = true;
        wave.exec = group == 0 ? LaneBit(31) | LaneBit(32) :
                    group == 1 ? LaneBit(0) | LaneBit(63) : LaneBit(32);
        const Word first_lane = group == 0 ? 31u : group == 1 ? 0u : 32u;
        for (Word lane = 0; lane < Width; ++lane) {
            wave.SetVector(1, lane, lane == first_lane ? 0x11111111u * (group + 1)
                                                       : 0xdead0000u + lane);
            wave.SetVector(9, lane, 0xdeadbeefu);
        }
    }
    std::vector<Word> initial_gds(16);
    initial_gds[counter] = 7;
    const auto create = [&] {
        return Batch::Create(groups, {0, 1}, initial_gds, Batch::MaxCheckpointBytes,
                             R::ReadOnlyBufferSet{}, {}, Batch::SharedMemoryOrder::ReadOnly,
                             {}, true);
    };
    auto reference = create();
    auto replay = create();
    assert(reference && replay);
    const auto expected = reference->ExecuteReference(groups, code, 32, 1);
    unsigned checks = 0;
    const auto run = [&](const Gpu::Dispatch& dispatch, std::span<const Word> program_words,
                         std::span<Word> packed) {
        Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
        Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        device.Execute(vm, dispatch);
        std::copy_n(state.mapped, packed.size(), packed.begin());
        ++checks;
        return true;
    };
    const auto actual = replay->Execute(code, 32, 1, run);
    assert(expected && actual);
    assert(actual->groups == expected->groups && actual->gds == expected->gds);
    assert(actual->gds[counter] == 0x33333333u);
    constexpr std::array expected_old{7u, 0x11111111u, 0x22222222u};
    constexpr std::array lane_sets{LaneBit(31) | LaneBit(32),
                                   LaneBit(0) | LaneBit(63), LaneBit(32)};
    for (Word group = 0; group < participants; ++group) {
        const auto& packed = actual->groups[group];
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(lane_sets[group] & LaneBit(lane)))
                continue;
            assert(packed[Gpu::HeaderWords + Gpu::Vgpr + 9 * Width + lane] ==
                   expected_old[group]);
        }
    }
    return checks;
}

static unsigned TestSynchronizedSharedVmem(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    using Batch = R::DrawSynchronizedBatch;
    constexpr Word invocations = 64, count = 2;
    unsigned checks = 0;
    for (bool image : {false, true}) {
        for (Word quantum : {1u, 3u, 8u}) {
            std::vector<Word> memory(image ? 18u : 4u);
            if (image)
                memory[0] = memory[1] = 2;
            std::vector<Gpu::RawBinding> bindings;
            if (image) {
                bindings.push_back({{1, (4u << 20) | (4u << 26), 3, 4},
                                    0, 18, 0, ResourceKind::ImageWriteLow});
                bindings.push_back({{5, 6, 7, 8}, 0, 18, 4, ResourceKind::ImageWriteHigh});
            } else {
                bindings.push_back({{0x1000, 0, 16, 0}, 0, 4, 0,
                                    ResourceKind::Buffer, false, true});
            }
            const R::ReadOnlyBufferSet shared{bindings, memory, memory};
            const Instruction store = image ? Instruction{Op::ImageStore2D, 2, 0, 0, 1} :
                                               Instruction{Op::BufferWrite32, 2, 0, 0, 0};
            const Instruction load = image ? Instruction{Op::ImageLoad2D, 4, 0, 0, 1} :
                                              Instruction{Op::BufferRead32, 4, 0, 0, 0};
            const Instruction code[] = {
                {Op::Gws, 0, 3, 0, GwsControl(GwsFunction::Init, 0)},
                store,
                {Op::Gws, 0, 3, 0, GwsControl(GwsFunction::Barrier, 0)},
                load,
                {Op::Halt},
            };
            std::vector<WorkgroupState> groups;
            for (Word i = 0; i < count; ++i) {
                groups.emplace_back(invocations, 0);
                auto& wave = groups.back().Waves()[0];
                wave.pc = i ? 2 : 0;
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                wave.m0 = 0;
                for (Word k = 0; k < (image ? 8u : 4u); ++k)
                    wave.SetScalar(k, bindings[k / 4].descriptor[k % 4]);
                wave.SetVector(0, 32, 0);
                wave.SetVector(1, 32, 0);
                wave.SetVector(2, 32, 71);
                wave.SetVector(3, 32, count - 1);
            }
            const auto original = memory;
            assert(!Batch::Create(groups, {0, 1}, {}, Batch::MaxCheckpointBytes, shared));
            const auto create = [&] {
                return Batch::Create(groups, {0, 1}, {}, Batch::MaxCheckpointBytes, shared, {},
                                     Batch::SharedMemoryOrder::CallerCertified);
            };
            auto cpu = create(), gpu = create();
            assert(cpu && gpu);
            const auto run = [&](const auto& dispatch, auto program_words, auto packed) {
                Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
                Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                device.Execute(vm, dispatch);
                std::copy_n(state.mapped, packed.size(), packed.begin());
                ++checks;
                return true;
            };
            const auto expected = cpu->ExecuteReference(groups, code, 32, quantum);
            const auto actual = gpu->Execute(code, 32, quantum, run);
            assert(expected && actual && expected->groups == actual->groups &&
                   expected->shared_resources == actual->shared_resources);
            assert(actual->shared_resources[image ? 2u : 0u] == 71);
            for (const auto& checkpoint : actual->groups)
                assert(checkpoint[Gpu::HeaderWords + Gpu::Vgpr + 4 * Width + 32] == 71);
            assert(memory == original); // never publish directly to the caller
            auto failed = create();
            assert(failed && !failed->Execute(code, 1, quantum, run));
            assert(memory == original);
            if (image) {
                auto corrupt = create();
                assert(corrupt);
                assert(!corrupt->Execute(code, 32, quantum, [&](const auto& dispatch,
                                                               auto program, auto packed) {
                    if (!run(dispatch, program, packed))
                        return false;
                    // Header dimensions must remain immutable.
                    packed[packed.size() - dispatch.buffer_words] ^= 1u;
                    return true;
                }));
            } else {
                // A separately backed physical alias is not a canonical
                // snapshot, even when both initial values are identical.
                auto alias = bindings.front();
                alias.sgpr = 4;
                alias.first = 4;
                std::vector<Word> duplicated(8);
                std::array<Gpu::RawBinding, 2> split{bindings.front(), alias};
                assert(!Batch::Create(groups, {0, 1}, {}, Batch::MaxCheckpointBytes,
                    {split, duplicated, duplicated}, {}, Batch::SharedMemoryOrder::CallerCertified));
            }
        }
    }
    return checks;
}

static unsigned TestSynchronizedIndependentVmem(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    using Batch = R::DrawSynchronizedBatch;
    constexpr Word invocations = 64;
    unsigned checks = 0;
    for (bool image : {false, true}) {
        for (Word mode = 0; mode < 8; ++mode) {
            std::vector<Word> memory(image ? 18u : 4u);
            if (image)
                memory[0] = memory[1] = 2;
            std::vector<Gpu::RawBinding> bindings;
            if (image) {
                bindings.push_back({{1, (4u << 20) | (4u << 26), 3, 4},
                                    0, 18, 0, ResourceKind::ImageWriteLow});
                bindings.push_back({{5, 6, 7, 8}, 0, 18, 4, ResourceKind::ImageWriteHigh});
            } else {
                bindings.push_back({{0x1000, 0, 16, 0}, 0, 4, 0,
                                    ResourceKind::Buffer, false, true});
            }
            const R::ReadOnlyBufferSet shared{bindings, memory, memory};
            const auto atomic = [&](bool returning) {
                const Word fn = EncodeBufferImageAtomic(AtomicFunction::Add);
                return image ? Instruction{Op::ImageAtomic2D, 2, 0, 0, fn | (returning ? 16u : 0u)} :
                    Instruction{Op::BufferAtomic32, 2, 0, 0, (fn << 13) | (returning ? 1u << 17 : 0u)};
            };
            const Instruction store = image ? Instruction{Op::ImageStore2D, 2, 0, 0, 1} :
                                               Instruction{Op::BufferWrite32, 2, 0, 0, 0};
            const Instruction load = image ? Instruction{Op::ImageLoad2D, 4, 0, 0, 1} :
                                              Instruction{Op::BufferRead32, 4, 0, 0, 0};
            const bool disjoint = mode == 2 || mode == 6;
            const bool reduction = mode == 4 || mode == 5;
            std::vector<Instruction> code{reduction ? atomic(mode == 5) : store};
            if (mode == 6 || mode == 7)
                code.push_back({Op::VImm, 2, 0, 0, 9});
            code.push_back(reduction ? atomic(mode == 5) :
                           mode == 2 || mode == 3 ? load : store);
            code.push_back({Op::Halt});
            std::vector<WorkgroupState> groups;
            for (Word i = 0; i < 2; ++i) {
                groups.emplace_back(invocations, 0);
                auto& wave = groups.back().Waves()[0];
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                for (Word k = 0; k < (image ? 8u : 4u); ++k)
                    wave.SetScalar(k, bindings[k / 4].descriptor[k % 4]);
                wave.SetVector(0, 32, disjoint && i ? (image ? 1u : 4u) : 0u);
                wave.SetVector(1, 32, 0);
                wave.SetVector(2, 32, 7 + ((mode == 1 || reduction) ? i : 0u));
            }
            const auto original = memory;
            const auto create = [&] {
                return Batch::Create(groups, {0, 1}, {}, Batch::MaxCheckpointBytes,
                                     shared, {}, Batch::SharedMemoryOrder::ProveIndependent);
            };
            auto cpu = create(), gpu = create();
            assert(cpu && gpu);
            const auto expected = cpu->ExecuteReference(groups, code, 32, 5);
            const auto actual = gpu->Execute(code, 32, 5, [&](const auto& dispatch, auto program_words,
                                                              auto packed) {
                // Proof mode must inspect each instruction independently
                // of the caller's preferred checkpoint quantum.
                assert(dispatch.budget == 1);
                Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
                Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                device.Execute(vm, dispatch);
                std::copy_n(state.mapped, packed.size(), packed.begin());
                ++checks;
                return true;
            });
            const bool admitted = mode == 0 || mode == 2 || mode == 4 || mode == 6;
            assert(bool(expected) == admitted && bool(actual) == admitted);
            assert(memory == original);
            if (admitted) {
                assert(expected->groups == actual->groups &&
                       expected->shared_resources == actual->shared_resources);
                const Word first = image ? 2u : 0u;
                const Word second = image ? 6u : 1u;
                assert(actual->shared_resources[first] == (mode == 4 ? 30u : mode == 6 ? 9u : 7u));
                if (disjoint)
                    assert(actual->shared_resources[second] == (mode == 6 ? 9u : 7u));
                if (mode == 2)
                    for (const auto& checkpoint : actual->groups)
                        assert(checkpoint[Gpu::HeaderWords + Gpu::Vgpr + 4 * Width + 32] == 7);
            }
        }
    }
    return checks;
}

static unsigned TestSynchronizedLogicalWaveOwnership(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    using Batch = R::DrawSynchronizedBatch;
    constexpr Word invocations = 128, count = 4;
    unsigned checks = 0;
    for (Word mode = 0; mode < 4; ++mode) {
        std::vector<Word> memory(count);
        const Gpu::RawBinding binding{{0x1000, 0, count * 4, 0}, 0, count, 0,
                                      ResourceKind::Buffer, false, true};
        const R::ReadOnlyBufferSet shared{std::span{&binding, 1}, memory, memory};
        const Word add = EncodeBufferImageAtomic(AtomicFunction::Add);
        const Instruction store{Op::BufferWrite32, 2, 0, 0, 0};
        const Instruction reduction{Op::BufferAtomic32, 2, 0, 0, add << 13};
        const Instruction code[] = {
            mode == 2 ? reduction : store,
            {Op::Barrier},
            mode == 2 ? reduction : mode == 0 || mode == 3 ?
                Instruction{Op::BufferRead32, 4, 0, 0, 0} : store,
            {Op::Halt},
        };
        std::vector<WorkgroupState> groups;
        for (Word i = 0; i < 2; ++i) {
            groups.emplace_back(invocations, 0);
            for (Word w = 0; w < 2; ++w) {
                auto& wave = groups.back().Waves()[w];
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                for (Word k = 0; k < 4; ++k)
                    wave.SetScalar(k, binding.descriptor[k]);
                // Mode 1 conflicts only between waves of one workgroup;
                // mode 3 shares equal stores, but then reads the shared word.
                const Word index = mode == 0 ? i * 2 + w : mode == 1 ? i : 0;
                wave.SetVector(0, 32, index * 4);
                wave.SetVector(2, 32, mode == 3 ? 7 : 7 + i * 2 + w);
            }
        }
        const auto make = [&] {
            return Batch::Create(groups, {0, 1}, {}, Batch::MaxCheckpointBytes,
                                 shared, {}, Batch::SharedMemoryOrder::ProveIndependent);
        };
        auto cpu = make(), gpu = make();
        assert(cpu && gpu);
        const auto expected = cpu->ExecuteReference(groups, code, 64, 8);
        const auto actual = gpu->Execute(code, 64, 8, [&](const auto& dispatch, auto program_words,
                                                          auto packed) {
            Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
            Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            device.Execute(vm, dispatch);
            std::copy_n(state.mapped, packed.size(), packed.begin());
            ++checks;
            return true;
        });
        const bool admitted = mode == 0 || mode == 2;
        assert(bool(expected) == admitted && bool(actual) == admitted);
        if (admitted) {
            assert(expected->groups == actual->groups &&
                   expected->shared_resources == actual->shared_resources);
            if (mode == 2)
                assert(actual->shared_resources[0] == 68);
            else
                for (Word k = 0; k < count; ++k)
                    assert(actual->shared_resources[k] == 7 + k);
        }
        assert(std::ranges::all_of(memory, [](Word v) { return v == 0; }));
    }
    return checks;
}

static unsigned TestSynchronizedDistinctPrograms(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    using Batch = R::DrawSynchronizedBatch;
    constexpr Word invocations = 64;
    unsigned checks = 0;
    const Instruction producer[] = {
        {Op::Gws, 0, 1, 0, GwsControl(GwsFunction::Init, 0)},
        {Op::GdsAccess32, 0, 0, 2, GdsWrite},
        {Op::Gws, 0, 0, 0, GwsControl(GwsFunction::Signal, 0, true)},
        {Op::Halt},
    };
    const Instruction consumer[] = {
        {Op::Gws, 0, 0, 0, GwsControl(GwsFunction::Acquire, 0)},
        {Op::GdsAccess32, 4, 0, 0, 0},
        {Op::Halt},
    };
    const std::array<std::span<const Instruction>, 2> codes{producer, consumer};
    std::vector<WorkgroupState> groups;
    for (Word i = 0; i < 2; ++i) {
        groups.emplace_back(invocations, 0);
        auto& wave = groups.back().Waves()[0];
        wave.exec = LaneBit(63);
        wave.m0_defined = true;
        wave.m0 = 16;
        wave.SetVector(0, 63, 0);
        wave.SetVector(1, 63, 0);
        wave.SetVector(2, 63, 123);
    }
    const std::array<Word, 4> original{1, 2, 3, 4};
    for (auto order : {Batch::SharedMemoryOrder::ReadOnly,
                       Batch::SharedMemoryOrder::ProveIndependent}) {
        for (Word quantum : {1u, 2u, 7u}) {
            const auto make = [&] {
                return Batch::Create(groups, {0, 1}, original, Batch::MaxCheckpointBytes,
                                     {}, {}, order);
            };
            auto cpu = make(), gpu = make();
            assert(cpu && gpu);
            const auto expected = cpu->ExecuteReferencePrograms(groups, codes, 64, quantum);
            const auto actual = gpu->ExecutePrograms(codes, 64, quantum, [&](const auto& dispatch,
                                                                             auto program_words,
                                                                             auto packed) {
                assert(dispatch.gds_group == 1 || dispatch.gds_group == 2);
                assert(dispatch.instructions == codes[dispatch.gds_group - 1].size());
                Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
                Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                device.Execute(vm, dispatch);
                std::copy_n(state.mapped, packed.size(), packed.begin());
                ++checks;
                return true;
            });
            assert(expected && actual && expected->groups == actual->groups &&
                   expected->gds == actual->gds);
            assert(actual->gds[0] == 123);
            assert(actual->groups[1][Gpu::HeaderWords + Gpu::Vgpr + 4 * Width + 63] == 123);
            auto malformed = make();
            assert(malformed);
            assert(!malformed->ExecuteReferencePrograms(groups, {}, 64, quantum));
        }
    }
    return checks;
}

static unsigned TestCertifiedGraphicsVmemFences(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    using Batch = R::DrawSynchronizedBatch;
    using Fence = Batch::MemoryFence;
    using Kind = Batch::FenceKind;
    unsigned checks = 0;
    const auto run = [&](const auto& dispatch, auto program_words, auto packed) {
        Buffer program(device, std::vector<Word>(program_words.begin(), program_words.end()));
        Buffer state(device, std::vector<Word>(packed.begin(), packed.end()));
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        device.Execute(vm, dispatch);
        std::copy_n(state.mapped, packed.size(), packed.begin());
        ++checks;
        return true;
    };
    for (bool image : {false, true}) {
        for (Word mode = 0; mode < 7; ++mode) {
            std::vector<Word> memory(image ? 18u : 4u);
            if (image)
                memory[0] = memory[1] = 2;
            std::vector<Gpu::RawBinding> bindings;
            if (image) {
                bindings.push_back({{1, (4u << 20) | (4u << 26), 3, 4},
                                    0, 18, 0, ResourceKind::ImageWriteLow});
                bindings.push_back({{5, 6, 7, 8}, 0, 18, 4, ResourceKind::ImageWriteHigh});
            } else {
                bindings.push_back({{0x1000, 0, 16, 0}, 0, 4, 0,
                                    ResourceKind::Buffer, false, true});
            }
            const R::ReadOnlyBufferSet shared{bindings, memory, memory};
            const Instruction store = image ? Instruction{Op::ImageStore2D, 2, 0, 0, 1} :
                                               Instruction{Op::BufferWrite32, 2, 0, 0, 0};
            const Instruction load = image ? Instruction{Op::ImageLoad2D, 4, 0, 0, 1} :
                                              Instruction{Op::BufferRead32, 4, 0, 0, 0};
            const Word add = EncodeBufferImageAtomic(AtomicFunction::Add);
            const Instruction returning = image ? Instruction{Op::ImageAtomic2D, 2, 0, 0, add | 16u} :
                                                  Instruction{Op::BufferAtomic32, 2, 0, 0, (add << 13) | (1u << 17)};
            std::vector<WorkgroupState> groups;
            for (Word i = 0; i < 2; ++i) {
                groups.emplace_back(64, 0);
                auto& wave = groups.back().Waves()[0];
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                wave.m0 = 0;
                for (Word k = 0; k < (image ? 8u : 4u); ++k)
                    wave.SetScalar(k, bindings[k / 4].descriptor[k % 4]);
                wave.SetVector(0, 32, 0);
                wave.SetVector(1, 32, 0);
                wave.SetVector(2, 32, i ? 5 : 71);
                wave.SetVector(3, 32, mode < 3 ? 1 : 0);
            }
            std::vector<Instruction> producer{
                {Op::Gws, 0, 3, 0, GwsControl(GwsFunction::Init, 0)}, store};
            std::vector<Instruction> consumer;
            std::vector<Fence> fences;
            if (mode < 3) {
                const Instruction rendezvous{Op::Gws, 0, 3, 0,
                    GwsControl(GwsFunction::Barrier, 0, true)};
                producer.push_back(rendezvous);
                consumer.push_back(rendezvous);
                consumer.push_back(load);
                if (mode != 1)
                    fences.push_back({0, 2, Kind::Dispatch});
                if (mode == 0)
                    fences.push_back({1, 0, Kind::Dispatch});
            } else {
                producer.push_back({Op::Gws, 0, 0, 0, GwsControl(GwsFunction::Signal, 0, true)});
                if (mode == 5) {
                    // A release must not transfer accesses issued later.
                    producer.push_back({Op::VImm, 2, 0, 0, 99});
                    producer.push_back(store);
                    consumer.resize(6, Instruction{Op::VImm, 6, 0, 0, 0});
                }
                const Word acquire_pc = static_cast<Word>(consumer.size());
                consumer.push_back({Op::Gws, 0, 0, 0, GwsControl(GwsFunction::Acquire, 0)});
                consumer.push_back(mode == 6 ? returning : load);
                if (mode != 4)
                    fences.push_back({0, 2, Kind::Release});
                fences.push_back({1, acquire_pc, Kind::Acquire});
            }
            producer.push_back({Op::Halt});
            consumer.push_back({Op::Halt});
            const std::array<std::span<const Instruction>, 2> codes{producer, consumer};
            const auto make = [&] {
                return Batch::Create(groups, {0, 1}, {}, Batch::MaxCheckpointBytes,
                                     shared, {}, Batch::SharedMemoryOrder::ProveIndependent);
            };
            auto cpu = make(), gpu = make();
            assert(cpu && gpu);
            const auto expected = cpu->ExecuteReferencePrograms(groups, codes, 64, 4, fences);
            const auto actual = gpu->ExecutePrograms(codes, 64, 4, run, fences);
            const bool admitted = mode == 0 || mode == 3 || mode == 6;
            assert(bool(expected) == admitted && bool(actual) == admitted);
            if (admitted) {
                assert(expected->groups == actual->groups &&
                       expected->shared_resources == actual->shared_resources);
                const Word result_reg = mode == 6 ? 2 : 4;
                assert(actual->groups[1][Gpu::HeaderWords + Gpu::Vgpr +
                                         result_reg * Width + 32] == 71);
                assert(actual->shared_resources[image ? 2u : 0u] == (mode == 6 ? 76u : 71u));
            }
            assert(memory[image ? 2u : 0u] == 0);
            auto invalid = make();
            const Fence wrong{0, 1, Kind::Dispatch};
            assert(invalid && !invalid->ExecutePrograms(codes, 64, 4, run, std::span{&wrong, 1}));
        }
    }
    // Two workgroups, two logical waves each. A certified S_BARRIER
    // orders only its own workgroup, not the identical peer residency.
    for (bool overlapping : {false, true}) {
        std::array<Word, 4> memory{};
        const Gpu::RawBinding binding{{0x1000, 0, 16, 0}, 0, 4, 0,
                                      ResourceKind::Buffer, false, true};
        const R::ReadOnlyBufferSet shared{std::span{&binding, 1}, memory, memory};
        const Instruction code[] = {
            {Op::BufferWrite32, 2, 0, 0, 0}, {Op::Barrier},
            {Op::BufferRead32, 4, 1, 0, 0}, {Op::Halt},
        };
        std::vector<WorkgroupState> groups;
        for (Word g = 0; g < 2; ++g) {
            groups.emplace_back(128, 0);
            for (Word w = 0; w < 2; ++w) {
                auto& wave = groups.back().Waves()[w];
                wave.exec = LaneBit(32);
                for (Word k = 0; k < 4; ++k)
                    wave.SetScalar(k, binding.descriptor[k]);
                const Word start = overlapping ? 0 : g * 2;
                wave.SetVector(0, 32, (start + w) * 4);
                wave.SetVector(1, 32, (start + 1 - w) * 4);
                wave.SetVector(2, 32, 10 + start + w);
            }
        }
        const Fence fences[] = {{0, 1, Kind::Workgroup}, {1, 1, Kind::Workgroup}};
        const auto make = [&] {
            return Batch::Create(groups, {0, 1}, {}, Batch::MaxCheckpointBytes,
                                 shared, {}, Batch::SharedMemoryOrder::ProveIndependent);
        };
        auto cpu = make(), gpu = make(), unordered = make();
        assert(cpu && gpu && unordered);
        const auto expected = cpu->ExecuteReference(groups, code, 32, 8, fences);
        const auto actual = gpu->Execute(code, 32, 8, run, fences);
        assert(bool(expected) == !overlapping && bool(actual) == !overlapping);
        assert(!unordered->ExecuteReference(groups, code, 32, 8));
        if (actual) {
            assert(expected->groups == actual->groups);
            for (Word g = 0; g < 2; ++g)
                for (Word w = 0; w < 2; ++w)
                    assert(actual->groups[g][Gpu::HeaderWords + w * Gpu::WaveWords +
                                             Gpu::Vgpr + 4 * Width + 32] == 10 + g * 2 + 1 - w);
        }
        assert(std::ranges::all_of(memory, [](Word v) { return v == 0; }));
    }
    return checks;
}

static unsigned TestGwsCheckpointReplay(Device& device, Vulkan::VirtualWaveReference& vm) {
    // A dispatch containing no backwards branches can still need global
    // progress. Compare resident and spilled scheduling with one shared
    // GWS table that is never copied into an individual group checkpoint.
    constexpr Word invocations = 64, groups = 3, waves = 1;
    constexpr Word gw = Gpu::GroupWords(invocations, 0);
    constexpr Word slices = 16;
    const Instruction code[] = {
        {Op::Gws, 0, 1, 0, GwsControl(GwsFunction::Init, 0)},
        {Op::Gws, 0, 1, 0, GwsControl(GwsFunction::Barrier, 0)},
        {Op::Gws, 0, 1, 0, GwsControl(GwsFunction::Barrier, 0)},
        {Op::Halt},
    };
    unsigned checks = 0;
    for (Word capacity : {1u, 2u, 3u}) {
        auto shared = MakeGwsStorage(groups, waves, 1);
        const auto plan = PlanComputeBatches({groups, 1, 1}, gw, 1,
            shared.size() * sizeof(Word),
            (Mask{capacity} * gw + Gpu::RawBufferHeader + shared.size()) * sizeof(Word));
        assert(plan && plan->capacity == capacity);
        auto schedule = ComputeReplaySchedule::Create(
            *plan, slices, false, ComputeReplaySchedule::MaxCheckpointBytes, true);
        assert(schedule && schedule->Interleaved() && schedule->Spilled() == (capacity < groups));
        if (capacity < groups)
            assert(!ComputeReplaySchedule::Create(*plan, slices, false, 0, true));
        std::array<WorkgroupState, groups> cpu{
            WorkgroupState(invocations, 0), WorkgroupState(invocations, 0),
            WorkgroupState(invocations, 0)};
        std::array<Status, groups> status{};
        std::array<std::vector<Word>, groups> initial;
        for (Word i = 0; i < groups; ++i) {
            auto& wave = cpu[i].Waves()[0];
            wave.exec = LaneBit(63);
            wave.m0 = 0;
            wave.m0_defined = true;
            wave.SetVector(1, 63, 2);
            wave.pc = i ? 1 : 0;
            initial[i] = Gpu::PackWorkgroup(invocations, cpu[i], Status::Advanced);
        }
        std::vector<Word> packed(capacity * gw);
        const Gpu::RawBinding binding{{}, 0, Word(shared.size()), 0, ResourceKind::GwsSnapshot};
        assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, shared));
        Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        for (Word round = 0; round < slices && !schedule->Done(); ++round) {
            for (Word first = 0; first < groups;) {
                const auto batch = schedule->GetBatch(first);
                if (schedule->BatchLive(batch)) {
                    auto resident = std::span{state.mapped, std::size_t{batch.count} * gw};
                    if (!round) {
                        for (Word i = 0; i < batch.count; ++i)
                            std::ranges::copy(initial[first + i], resident.begin() + i * gw);
                    } else if (schedule->Spilled()) {
                        assert(schedule->Restore(batch, resident));
                    }
                    for (Word i = 0; i < batch.count; ++i) {
                        const Word absolute = first + i;
                        if (!schedule->Live(absolute)) continue;
                        assert(schedule->Issue(absolute));
                        RawBufferView view{{}, shared, 0, ResourceKind::GwsSnapshot,
                                           false, absolute + 1};
                        status[absolute] = cpu[absolute].Run(code, 1, &view);
                        device.Execute(vm, {Gpu::AbiVersion, capacity, invocations, 0,
                                            Word(std::size(code)), 1, Word(shared.size()),
                                            i, 1, absolute + 1});
                        const auto expected = Gpu::PackWorkgroup(
                            invocations, cpu[absolute], status[absolute]);
                        assert(std::equal(expected.begin(), expected.end(), resident.begin() + i * gw));
                        assert(std::equal(shared.begin(), shared.end(),
                                          state.mapped + plan->resource_offset / sizeof(Word)));
                        assert(schedule->Observe(absolute, resident[i * gw]));
                        assert(!schedule->Failed(absolute) && !schedule->Exhausted(absolute));
                        ++checks;
                    }
                    if (schedule->Spilled()) assert(schedule->Save(batch, resident));
                }
                first += batch.count;
            }
        }
        assert(schedule->Done() && GwsQuiescent(shared));
        assert(shared[GwsResourceBase + 2] == 2);
        for (const auto s : status) assert(s == Status::Halted);
    }
    // A control backing must never overlap a guest-visible resource, in
    // either table order, even when the other resource has tracking planes.
    auto storage = MakeGwsStorage(1, 1, 1);
    const Word count = Word(storage.size());
    const Gpu::RawBinding gws{{}, 0, count, 0, ResourceKind::GwsSnapshot};
    for (const auto kind : {ResourceKind::Buffer, ResourceKind::GdsDispatchSnapshot}) {
        Gpu::RawBinding alias{{}, count - 1, 1, 0, kind};
        assert(!Gpu::RawBindingsFit(std::array{gws, alias}, count + 4));
        assert(!Gpu::RawBindingsFit(std::array{alias, gws}, count + 4));
        alias.first = count;
        assert(Gpu::RawBindingsFit(std::array{gws, alias}, count + 4));
        assert(Gpu::RawBindingsFit(std::array{alias, gws}, count + 4));
    }
    return checks;
}

static unsigned TestGlobalWaveSynchronization(Device& device, Vulkan::VirtualWaveReference& vm) {
    unsigned checks = 0;
    const auto make = [](GwsFunction fn, Word reg = 0, Word offset = 3) {
        return Instruction{Op::Gws, 0, reg, 0, GwsControl(fn, offset)};
    };
    // Three independent workgroups use one packed synchronization table.
    // Run explicitly chosen one-instruction slices to prove a blocked
    // wave cannot reissue its arrival or overtake an older semaphore waiter.
    for (Word mode = 0; mode < 5; ++mode) {
        constexpr Word groups = 3, invocations = 64, wave_count = 1;
        std::array<WorkgroupState, groups> cpu{
            WorkgroupState(invocations, 0), WorkgroupState(invocations, 0),
            WorkgroupState(invocations, 0)};
        std::array<Status, groups> statuses{};
        auto shared = MakeGwsStorage(groups, wave_count, 64);
        assert(!shared.empty());
        const Word resource = GwsResourceBase + 5 * GwsResourceWords;
        for (auto& group : cpu) {
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(31) | LaneBit(32);
            wave.m0 = 2u << 16;
            wave.m0_defined = true;
            // Only the first active logical lane supplies the value.
            wave.SetVector(1, 31, mode >= 3 ? 2u : 0u);
            wave.SetVector(2, 31, 2u);
            wave.SetVector(1, 32, 0xffffffffu);
            wave.SetVector(2, 32, 0xffffffffu);
        }
        std::vector<Instruction> code;
        if (mode < 3) {
            const auto release = mode == 0 ? make(GwsFunction::Signal) :
                mode == 1 ? make(GwsFunction::BulkSignal, 2) : make(GwsFunction::ReleaseAll);
            code = {make(GwsFunction::Init, 1), release,
                    mode == 0 ? release : Instruction{Op::Nop}, {Op::Halt},
                    make(GwsFunction::Acquire), {Op::Halt}};
            cpu[1].Waves()[0].pc = cpu[2].Waves()[0].pc = 4;
        } else {
            code = {make(GwsFunction::Init, 1), make(GwsFunction::Barrier, 2),
                    make(GwsFunction::Barrier, 2), {Op::Halt}};
            cpu[1].Waves()[0].pc = cpu[2].Waves()[0].pc = 1;
        }
        const Gpu::RawBinding binding{{}, 0, Word(shared.size()), 0, ResourceKind::GwsSnapshot};
        const auto pack = [&] {
            std::vector<Word> result;
            for (Word group = 0; group < groups; ++group) {
                auto state = Gpu::PackWorkgroup(invocations, cpu[group], statuses[group]);
                assert(!state.empty());
                result.insert(result.end(), state.begin(), state.end());
            }
            assert(Gpu::AppendRawBuffers(result, std::span{&binding, 1}, shared));
            return result;
        };
        auto initial = pack();
        Buffer program(device, Gpu::PackProgram(code)), state(device, initial);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        const auto step = [&](Word group, Word budget = 1) {
            RawBufferView view{{}, shared, 0, ResourceKind::GwsSnapshot, false, group + 1};
            statuses[group] = cpu[group].Run(code, budget, &view);
            device.Execute(vm, {Gpu::AbiVersion, groups, invocations, 0, Word(code.size()),
                                budget, Word(shared.size()), group, 1, group + 1});
            auto expected = pack();
            assert(std::equal(expected.begin(), expected.end(), state.mapped));
            assert(statuses[group] == Status::Halted || statuses[group] == Status::BudgetExhausted);
            ++checks;
        };
        const auto pc = [&](Word group) { return cpu[group].Waves()[0].pc; };
        step(0);
        assert(pc(0) == 1 && shared[resource] == Word(GwsResourceMode::Neutral));
        if (mode < 3) {
            step(1, 4); // repeated attempts enqueue exactly once
            step(2, 4);
            assert(pc(1) == 4 && pc(2) == 4 && shared[resource + 3] == 2);
            step(0);
            // Second waiter cannot consume a token reserved for first.
            step(2, 3);
            assert(pc(2) == 4 && shared[resource + 3] == 2);
            step(1);
            assert(pc(1) == 5 && shared[resource + 3] == 1);
            if (mode == 0) {
                step(2);
                assert(pc(2) == 4);
            }
            step(0);
            step(2);
            assert(pc(2) == 5 && shared[resource + 1] == 0);
        } else {
            step(0, 4);
            assert(pc(0) == 1 && shared[resource + 1] == 1 && shared[resource + 3] == 1);
            step(1, 4);
            assert(pc(1) == 1 && shared[resource + 1] == 0 && shared[resource + 3] == 2);
            step(2);
            assert(pc(2) == 2 && shared[resource + 2] == 1 && shared[resource + 1] == 2);
            // Start the second generation before old waiters resume.
            step(2, 4);
            assert(pc(2) == 2 && shared[resource + 1] == 1 && shared[resource + 3] == 3);
            step(mode == 3 ? 0u : 1u);
            step(mode == 3 ? 1u : 0u);
            assert(pc(0) == 2 && pc(1) == 2 && shared[resource + 3] == 1);
            step(0, 3);
            assert(pc(0) == 2 && shared[resource + 1] == 0);
            step(1);
            assert(pc(1) == 3 && shared[resource + 2] == 2);
            step(2);
            step(0);
            assert(pc(0) == 3 && pc(2) == 3);
        }
        for (Word group = 0; group < groups; ++group) {
            step(group);
            assert(statuses[group] == Status::Halted);
        }
        assert(GwsQuiescent(shared));
    }
    // Invalid inputs are never converted into a signal or a completed
    // wait. Explicitly test the allocation bounds and the first-lane
    // definedness check, including an inactive instruction.
    for (Word mode = 0; mode < 11; ++mode) {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(32);
        wave.m0_defined = true;
        wave.m0 = 2u << 16;
        wave.SetVector(1, 32, 7);
        auto shared = MakeGwsStorage(1, 1, 8);
        Instruction inst = make(GwsFunction::Init, 1);
        Status expected = Status::Halted;
        Word owner = 1;
        switch (mode) {
        case 0: break;
        case 1: wave.exec = 0; wave.m0_defined = false; break;
        case 2: wave.m0_defined = false; expected = Status::UndefinedInput; break;
        case 3: wave.vector_defined[1] = 0; expected = Status::UndefinedInput; break;
        case 4: wave.SetVector(1, 32, 65536); expected = Status::UndefinedInput; break;
        case 5: inst = make(GwsFunction::Acquire); expected = Status::UndefinedInput; break;
        case 6: inst = make(GwsFunction::Init, 1, 7); expected = Status::MemoryFault; break;
        case 7: inst.imm |= Mask{1} << 32; expected = Status::InvalidProgram; break;
        case 8: owner = 2; expected = Status::InvalidProgram; break;
        case 9: wave.export_lanes &= ~LaneBit(32); expected = Status::UndefinedInput; break;
        case 10: inst.b = 1; expected = Status::InvalidProgram; break;
        }
        const auto original = shared;
        const Instruction code[] = {inst, {Op::Halt}};
        RawBufferView view{{}, shared, 0, ResourceKind::GwsSnapshot, false, owner};
        const Gpu::RawBinding binding{{}, 0, Word(shared.size()), 0, ResourceKind::GwsSnapshot};
        auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
        assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, shared));
        Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        assert(group.Run(code, 8, &view) == expected);
        device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)), 8,
                            Word(shared.size()), 0, 1, owner});
        auto cpu = Gpu::PackWorkgroup(64, group, expected);
        assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, shared));
        assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
        if (mode != 0) assert(shared == original);
        else assert(shared[GwsResourceBase + 5 * GwsResourceWords + 1] == 7);
        ++checks;
    }
    return checks;
}

static unsigned TestDrawAtomicLaneArbitration(Device& device, Vulkan::VirtualWaveReference& vm) {
    using K = ResourceKind;
    constexpr Word n = 64, count = 16;
    constexpr Mask active = LaneBit(31) | LaneBit(32);
    unsigned checks = 0;
    for (Word resource = 0; resource < 3; ++resource) {
        for (bool alias : {false, true}) {
            for (bool returning : {false, true}) {
                for (auto fn : {AtomicFunction::Add, AtomicFunction::Swap}) for (bool equal : {false, true}) {
                    if (equal && (!alias || returning || fn != AtomicFunction::Swap))
                        continue;
                    const bool image = resource == 1, gds = resource == 2;
                    const Word words = image ? 18u : gds ? count * 4 : count;
                    std::vector<Word> initial(words + (gds ? 0u : DrawTraceWords));
                    std::vector<Gpu::RawBinding> bindings;
                    if (image) {
                        initial[0] = initial[1] = 2;
                        bindings.push_back({{1, (4u << 20) | (4u << 26), 3, 4},
                                            0, words, 0, K::ImageWriteLow});
                        bindings.push_back({{5, 6, 7, 8}, 0, words, 4, K::ImageWriteHigh});
                    } else if (gds) {
                        bindings.push_back({{}, 0, count, 0, K::GdsDrawSnapshot, false, true});
                    } else {
                        bindings.push_back({{0x1000, 0, count * 4, 0}, 0, count, 0,
                                            K::Buffer, false, true});
                    }
                    if (!gds)
                        bindings.push_back({{}, words, DrawTraceWords, 0, K::DrawBufferTrace,
                                            false, true});
                    const Word code_fn = EncodeBufferImageAtomic(fn);
                    const Instruction inst = image ?
                        Instruction{Op::ImageAtomic2D, 2, 0, 0, code_fn | (returning ? 16u : 0u)} :
                        gds ? Instruction{Op::GdsAccess32, returning ? 3u : 0u, 0, 2,
                            GdsWrite | GdsAtomic | (Word(fn) << GdsFunctionShift) |
                            (returning ? GdsReturn : 0u)} :
                        Instruction{Op::BufferAtomic32, 2, 0, 0,
                            (code_fn << 13) | (returning ? 1u << 17 : 0u)};
                    const Instruction code[] = {inst, {Op::Halt}};
                    WorkgroupState group(n, 0);
                    auto& wave = group.Waves()[0];
                    wave.exec = active;
                    wave.m0_defined = true;
                    wave.m0 = count * 4;
                    if (!gds) {
                        for (Word k = 0; k < (image ? 8u : 4u); ++k)
                            wave.SetScalar(k, bindings[k / 4].descriptor[k % 4]);
                    }
                    for (Word lane : {31u, 32u}) {
                        wave.SetVector(0, lane, alias || lane == 31 ? 0u : image ? 1u : 4u);
                        wave.SetVector(1, lane, 0);
                        wave.SetVector(2, lane, lane == 31 || equal ? 7u : 11u);
                    }
                    auto cpu = group;
                    auto data = initial;
                    std::vector<RawBufferView> views;
                    for (const auto& b : bindings)
                        views.push_back({b.descriptor, std::span{data}.subspan(
                            b.first, gds ? words : b.count), b.sgpr, b.kind, false, gds ? 1u : 0u});
                    const auto expected_status = alias && (returning || (fn == AtomicFunction::Swap && !equal))
                        ? Status::ConflictingWrites : Status::Halted;
                    assert(cpu.Run(code, 4, views) == expected_status);
                    if (expected_status == Status::ConflictingWrites) {
                        assert(data == initial && cpu.Waves()[0].pc == 0);
                        assert(cpu.Waves()[0].vgpr[2][31] == 7);
                        assert(cpu.Waves()[0].vgpr[2][32] == 11);
                    } else {
                        const Word first = image ? 2u : 0u, second = image ? 6u : 1u;
                        assert(data[first] == (alias && !equal ? 18u : 7u));
                        if (!alias) assert(data[second] == 11u);
                    }
                    auto packed = Gpu::PackWorkgroup(n, group, Status::Advanced);
                    assert(Gpu::AppendRawBuffers(packed, bindings, initial));
                    Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                    assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                    device.Execute(vm, {Gpu::AbiVersion, 1, n, 0, Word(std::size(code)),
                                        4, Word(initial.size()), 0, Word(bindings.size()),
                                        gds ? 1u : 0u});
                    auto expected = Gpu::PackWorkgroup(n, cpu, expected_status);
                    assert(Gpu::AppendRawBuffers(expected, bindings, data));
                    assert(std::equal(expected.begin(), expected.end(), state.mapped));
                    ++checks;
                }
            }
        }
    }
    return checks;
}

static unsigned TestGraphicsBufferOrderingTrace(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    constexpr Word count = 16, invocations = 64;
    constexpr Mask base = 0x100001000ull;
    const Word gw = Gpu::GroupWords(invocations, 0);
    unsigned checks = 0;
    for (Word mode = 0; mode < 14; ++mode) {
        std::array<std::vector<Word>, 2> cpu_storage, gpu_storage;
        R::DrawBufferCoherence cpu_domain, gpu_domain;
        for (Word stage = 0; stage < 2; ++stage) {
            cpu_storage[stage].resize(count + DrawTraceWords);
            gpu_storage[stage] = cpu_storage[stage];
            const Mask address = base + stage * 4;
            assert(cpu_domain.Register(address, std::span{cpu_storage[stage]}.first(count), true));
            assert(gpu_domain.Register(address, std::span{gpu_storage[stage]}.first(count), true));
        }
        cpu_domain.Seal();
        gpu_domain.Seal();
        const auto run = [&](Word stage, Op op, Word offset, Mask flags, bool admitted, Word value = 7) {
            const Mask address = base + stage * 4;
            const std::array<Word, 4> descriptor{Word(address), Word(address >> 32), count * 4, 0};
            const std::array<Gpu::RawBinding, 2> bindings{{
                {descriptor, 0, count, 0, ResourceKind::Buffer, false, true},
                {{}, count, DrawTraceWords, 0, ResourceKind::DrawBufferTrace, false, true},
            }};
            R::ReadOnlyBufferSet cv{bindings, cpu_storage[stage], cpu_storage[stage], {}, &cpu_domain};
            R::ReadOnlyBufferSet gv{bindings, gpu_storage[stage], gpu_storage[stage], {}, &gpu_domain};
            assert(cv.Valid() && gv.Valid() && !cv.ParallelReadOnly());
            WorkgroupState cpu(invocations, 0), gpu(invocations, 0);
            for (auto* group : {&cpu, &gpu}) {
                auto& wave = group->Waves()[0];
                wave.exec = LaneBit(32);
                for (Word k = 0; k < 4; ++k) wave.SetScalar(k, descriptor[k]);
                wave.SetVector(0, 32, offset);
                wave.SetVector(1, 32, value);
                wave.SetVector(2, 32, 0);
            }
            const Instruction code[] = {{op, 1, 0, 0, flags}, {Op::Halt}};
            auto actual_cpu = cpu_storage[stage];
            std::array<RawBufferView, 2> views{{
                {descriptor, std::span{actual_cpu}.first(count), 0, ResourceKind::Buffer},
                {{}, std::span{actual_cpu}.subspan(count), 0, ResourceKind::DrawBufferTrace},
            }};
            const auto status = cpu.Run(code, 8, views);
            assert(status == Status::Halted);
            assert(actual_cpu[count] == 1);
            assert(actual_cpu[count + 1] == Word(address + offset));
            assert(actual_cpu[count + 2] == Word((address + offset) >> 32));
            auto packed = Gpu::PackWorkgroup(invocations, gpu, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, bindings, gv.storage));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            device.Execute(vm, {Gpu::AbiVersion, 1, invocations, 0, Word(std::size(code)),
                                8, Word(gv.storage.size()), 0, Word(bindings.size()), 0});
            const auto expected = Gpu::PackWorkgroup(invocations, cpu, status);
            assert(std::equal(expected.begin(), expected.end(), state.mapped));
            const auto actual_gpu = std::span{state.mapped + gw + 2 * Gpu::RawBufferHeader,
                                               actual_cpu.size()};
            assert(std::ranges::equal(actual_cpu, actual_gpu));
            const auto before_cpu = cpu_storage, before_gpu = gpu_storage;
            assert(cv.AcceptOutput(actual_cpu) == admitted);
            assert(gv.AcceptOutput(actual_gpu) == admitted);
            assert(cpu_storage == gpu_storage);
            if (!admitted) {
                assert(cpu_storage == before_cpu && gpu_storage == before_gpu);
            }
            assert(cpu_storage[stage][count] == 0);
            ++checks;
        };
        const Mask add = Mask{EncodeBufferImageAtomic(AtomicFunction::Add)} << 13;
        const Mask sub = Mask{EncodeBufferImageAtomic(AtomicFunction::Sub)} << 13;
        const Mask min = Mask{EncodeBufferImageAtomic(AtomicFunction::MinU)} << 13;
        const bool atomic = mode >= 3 && mode < 7;
        constexpr Mask byte_store = BufferTransferSubword | BufferTransferStore;
        constexpr Mask byte_read = BufferTransferSubword;
        if (mode >= 10) {
            const Mask swap = Mask{EncodeBufferImageAtomic(AtomicFunction::Swap)} << 13;
            run(0, Op::BufferWrite32, 4, 0, true);
            const bool exchange = mode >= 12;
            const bool equal = mode == 10 || mode == 12;
            run(1, exchange ? Op::BufferAtomic32 : Op::BufferWrite32, 0,
                exchange ? swap : 0, equal, equal ? 7u : 8u);
            assert(cpu_storage[0][1] == 7);
            continue;
        }
        if (mode >= 7) {
            run(0, Op::BufferTransfer, 4, byte_store, true);
            run(1, Op::BufferTransfer, mode == 7 ? 1u : 0u,
                mode == 9 ? byte_read : byte_store, mode != 9);
            assert(cpu_storage[0][1] == (mode == 7 ? 0x707u : 7u));
            continue;
        }
        run(0, atomic ? Op::BufferAtomic32 : mode == 1 ? Op::BufferRead32 : Op::BufferWrite32,
            4, atomic ? add : 0, true);
        switch (mode) {
        case 0: run(1, Op::BufferWrite32, 4, 0, true); break;
        case 1: run(1, Op::BufferWrite32, 0, 0, false); break;
        case 2: run(1, Op::BufferRead32, 0, 0, false); break;
        case 3: run(1, Op::BufferAtomic32, 0, sub, true); break;
        case 4: run(1, Op::BufferAtomic32, 0, min, false); break;
        case 5: run(1, Op::BufferAtomic32, 0, add | (1u << 17), false); break;
        case 6: run(1, Op::BufferRead32, 0, 0, false); break;
        }
    }
    return checks;
}

static unsigned TestGraphicsGdsOwnership(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    constexpr Word count = 32;
    unsigned checks = 0;
    const auto atomic = [](AtomicFunction fn, bool wide = false) {
        return Instruction{wide ? Op::GdsAccess64 : Op::GdsAccess32, 0, 0, 1,
                           GdsWrite | GdsAtomic | (Word(fn) << GdsFunctionShift)};
    };
    for (bool wide : {false, true}) {
        for (auto fn : {AtomicFunction::Add, AtomicFunction::Sub, AtomicFunction::MinS,
                        AtomicFunction::MinU, AtomicFunction::MaxS, AtomicFunction::MaxU,
                        AtomicFunction::And, AtomicFunction::Or, AtomicFunction::Xor}) {
            R::DrawGdsReduction reduction;
            const Instruction stage[] = {atomic(fn, wide), {Op::Halt}};
            assert(reduction.Observe(stage));
            assert(reduction.Observe(stage));
            assert(!reduction.Observe(atomic(fn, !wide)));
            assert(!reduction.Observe(atomic(fn == AtomicFunction::Add || fn == AtomicFunction::Sub ?
                                              AtomicFunction::MinU : AtomicFunction::Add, wide)));
            auto returning = stage[0];
            returning.imm |= GdsReturn;
            assert(!reduction.Observe(returning));
            assert(!reduction.Observe(Instruction{Op::GdsAccess32, 2, 0, 0, 0}));
            assert(!reduction.Observe(Instruction{Op::GdsAccess32, 0, 0, 1, GdsWrite}));
            assert(reduction.Observe(stage)); // failed admission did not change signature
            if (fn == AtomicFunction::Add || fn == AtomicFunction::Sub)
                assert(reduction.Observe(atomic(fn == AtomicFunction::Add ? AtomicFunction::Sub : AtomicFunction::Add, wide)));
            ++checks;
        }
    }
    for (auto fn : {AtomicFunction::Swap, AtomicFunction::Inc, AtomicFunction::Dec,
                    AtomicFunction::RSub, AtomicFunction::MinF, AtomicFunction::MaxF,
                    AtomicFunction::CmpSwap}) {
        R::DrawGdsReduction reduction;
        assert(!reduction.Observe(atomic(fn)));
        ++checks;
    }
    // Each stage owns independent storage and the exact domain keeps
    // both data and metadata coherent. This also covers a geometry-like
    // scratch surface which must use a new group ID without publishing
    // directly into other stages before validation.
    for (bool wide : {false, true}) {
        const Word width = wide ? 2u : 1u;
        const auto op = wide ? Op::GdsAccess64 : Op::GdsAccess32;
        for (Word mode = 0; mode < 13; ++mode) {
            const auto kind = ResourceKind::GdsDrawSnapshot;
            const Gpu::RawBinding binding{{}, 0, count, 0, kind, false, true};
            std::array<std::vector<Word>, 3> cpu_storage, gpu_storage;
            R::DrawExactCoherence cpu_domain, gpu_domain;
            for (Word stage = 0; stage < 3; ++stage) {
                cpu_storage[stage].resize(count * 4, 0);
                std::fill_n(cpu_storage[stage].begin(), count, 10);
                gpu_storage[stage] = cpu_storage[stage];
                assert(cpu_domain.Register(R::DrawExactCoherence::Gds(),
                                           cpu_storage[stage], true, 0));
                assert(gpu_domain.Register(R::DrawExactCoherence::Gds(),
                                           gpu_storage[stage], true, 0));
            }
            cpu_domain.Seal();
            gpu_domain.Seal();
            const auto run = [&](Word stage, Word address, Instruction inst, Status expected,
                                 bool scratch, Word value = 7) {
                const Instruction code[] = {inst, {Op::Halt}};
                WorkgroupState cpu(64, 0), gpu(64, 0);
                for (auto* group : {&cpu, &gpu}) {
                    auto& wave = group->Waves()[0];
                    wave.exec = LaneBit(32);
                    wave.m0_defined = true;
                    wave.m0 = count * 4;
                    wave.SetVector(0, 32, address * 4);
                    for (Word k = 0; k < width; ++k)
                        wave.SetVector(1 + k, 32, value);
                }
                R::ReadOnlyBufferSet cpu_resources{std::span{&binding, 1}, cpu_storage[stage],
                    cpu_storage[stage], {}, nullptr, &cpu_domain};
                R::ReadOnlyBufferSet gpu_resources{std::span{&binding, 1}, gpu_storage[stage],
                    gpu_storage[stage], {}, nullptr, &gpu_domain};
                assert(cpu_resources.Valid() && gpu_resources.Valid());
                assert(!cpu_resources.ParallelReadOnly());
                assert(R::ReplayShaderAdmissible(code, false, {}, true,
                           R::LocalMemoryAccess::None, false, false, true));
                assert(R::ReadOnlyBuffersAdmissible(code, cpu_resources));
                auto cpu_scratch = cpu_storage[stage], gpu_scratch = gpu_storage[stage];
                std::vector<Gpu::RawBinding> scratch_bindings{binding};
                if (scratch) {
                    // A non-GDS read-only suffix must survive publication.
                    const Word first = Word(cpu_scratch.size());
                    scratch_bindings.push_back({{0, 4u << 16, 1, 0}, first, 1, 4,
                        ResourceKind::Buffer, false, false, true});
                    cpu_scratch.push_back(0x12345678u);
                    gpu_scratch.push_back(0x12345678u);
                }
                const auto cpu_view = scratch ?
                    cpu_resources.WithScratch(scratch_bindings, cpu_scratch) : cpu_resources;
                const auto gpu_view = scratch ?
                    gpu_resources.WithScratch(scratch_bindings, gpu_scratch) : gpu_resources;
                const auto id_cpu = cpu_view.AllocateGdsGroup();
                const auto id_gpu = gpu_view.AllocateGdsGroup();
                assert(id_cpu && id_gpu && *id_cpu == *id_gpu);
                auto private_cpu = std::vector<Word>(cpu_view.storage.begin(), cpu_view.storage.end());
                RawBufferView view{{}, std::span{private_cpu}.first(count * 4), 0, kind,
                                   false, *id_cpu};
                const auto original = cpu_storage;
                const auto status = cpu.Run(code, 8, &view);
                assert(status == expected);
                auto packed = Gpu::PackWorkgroup(64, gpu, Status::Advanced);
                assert(Gpu::AppendRawBuffers(packed, gpu_view.bindings, gpu_view.storage));
                Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)), 8,
                                    Word(gpu_view.storage.size()), 0,
                                    Word(gpu_view.bindings.size()), *id_gpu});
                const auto cpu_state = Gpu::PackWorkgroup(64, cpu, status);
                assert(std::equal(cpu_state.begin(), cpu_state.end(), state.mapped));
                const auto actual = std::span{state.mapped, packed.size()}.last(gpu_view.storage.size());
                assert(std::ranges::equal(private_cpu, actual));
                if (status == Status::Halted) {
                    assert(cpu_view.AcceptOutput(private_cpu));
                    assert(gpu_view.AcceptOutput(actual));
                    if (scratch) {
                        assert(cpu_resources.PublishScratch(cpu_scratch));
                        assert(gpu_resources.PublishScratch(gpu_scratch));
                        assert(cpu_scratch.back() == 0x12345678u &&
                               gpu_scratch.back() == 0x12345678u);
                    }
                } else {
                    assert(cpu_storage == original && gpu_storage == original);
                }
                assert(cpu_storage == gpu_storage);
                assert(cpu_storage[0] == cpu_storage[1] && cpu_storage[1] == cpu_storage[2]);
                ++checks;
            };
            const Instruction write{op, 0, 0, 1, GdsWrite};
            const Instruction read{op, 4, 0, 0, 0};
            const auto add = atomic(AtomicFunction::Add, wide);
            // Stage zero establishes a read or write owner.
            run(0, 0, mode == 2 || mode == 3 ? read : mode == 4 ? add : write,
                Status::Halted, false);
            const bool conflict = mode == 1 || mode == 3 || mode == 6 ||
                                  mode == 9 || mode == 11 || mode == 12;
            const Word address = conflict || mode == 2 || mode == 4 || mode >= 8 ? 0u : 4u;
            auto second = mode == 1 || mode == 2 ? read :
                mode == 4 || mode == 6 ? add : mode >= 10 ? atomic(AtomicFunction::Swap, wide) : write;
            if (mode == 12) {
                second.dst = 4;
                second.imm |= GdsReturn;
            }
            run(1, address, second, conflict ? Status::ConflictingWrites : Status::Halted, true,
                mode == 9 || mode == 11 ? 8u : 7u);
            // A failed wave cannot poison the domain; unrelated writes remain
            // legal in the reference model and all aliases see the update.
            run(2, 16, add, Status::Halted, false);
            for (Word k = 0; k < width; ++k) {
                assert(cpu_storage[0][16 + k] == 17);
                assert((cpu_storage[0][2 * count + 16 + k] & GdsOwnerMask) == 3);
            }
            assert(cpu_storage[0][0] == (mode == 2 || mode == 3 ? 10u :
                                         mode == 4 ? 24u : 7u));
            if (mode == 8 || mode == 10) {
                // Shared history stays shared: even another overwrite
                // must preserve the physical value, and reads remain unsafe.
                run(2, 0, write, Status::Halted, false);
                run(2, 0, write, Status::ConflictingWrites, false, 9);
                run(2, 0, read, Status::ConflictingWrites, false);
                assert(cpu_storage[0][0] == 7);
            }
        }
    }
    // The full four-plane allocation must be private, including when a
    // raw buffer is placed after the logical data but inside the ledger.
    const Gpu::RawBinding tracked{{}, 0, count, 0, ResourceKind::GdsDrawSnapshot, false, true};
    Gpu::RawBinding overlapping{{}, count, 1, 4, ResourceKind::Buffer};
    assert(!Gpu::RawBindingsFit(std::array{tracked, overlapping}, count * 4 + 1));
    overlapping.first = count * 4;
    assert(Gpu::RawBindingsFit(std::array{tracked, overlapping}, count * 4 + 1));
    return checks;
}

static unsigned TestGraphicsGdsWavePhase(Device& device, Vulkan::VirtualWaveReference& vm) {
    namespace R = Shader::Replay;
    constexpr Word count = 32, invocations = 128;
    unsigned checks = 0;
    for (bool wide : {false, true}) {
        const auto op = wide ? Op::GdsAccess64 : Op::GdsAccess32;
        const Word width = wide ? 2u : 1u;
        for (Word mode = 0; mode < 8; ++mode) {
            const bool write = mode < 2;
            const bool swap = mode == 2 || mode == 3;
            const bool returning = mode == 5 || mode == 6;
            const bool distinct = mode == 6 || mode == 7;
            const bool equal = mode == 0 || mode == 2;
            const auto fn = swap ? AtomicFunction::Swap : AtomicFunction::Add;
            const Instruction inst{op, returning ? 8u : 0u, 0, 1,
                GdsWrite | (write ? 0u : GdsAtomic | (Word(fn) << GdsFunctionShift)) |
                (returning ? GdsReturn : 0u)};
            const Instruction code[] = {inst, {Op::Halt}};
            WorkgroupState initial(invocations, 0);
            for (Word i = 0; i < 2; ++i) {
                auto& wave = initial.Waves()[i];
                wave.exec = LaneBit(32);
                wave.m0_defined = true;
                wave.m0 = count * 4;
                wave.SetVector(0, 32, distinct ? i * width * 4 : 0u);
                for (Word k = 0; k < width; ++k)
                    wave.SetVector(1 + k, 32, equal ? 7u : 7u + i);
            }
            std::vector<Word> snapshot(count * 4);
            std::fill_n(snapshot.begin(), count, 10u);
            auto cpu = initial;
            auto actual_cpu = snapshot;
            RawBufferView raw{{}, actual_cpu, 0, ResourceKind::GdsDrawSnapshot, false, 1};
            const bool admitted = equal || mode == 4 || distinct;
            const auto expected_status = admitted ? Status::Halted : Status::ConflictingWrites;
            assert(cpu.Run(code, 16, &raw) == expected_status);
            const Gpu::RawBinding binding{{}, 0, count, 0, ResourceKind::GdsDrawSnapshot,
                                          false, true};
            auto packed = Gpu::PackWorkgroup(invocations, initial, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, snapshot));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            device.Execute(vm, {Gpu::AbiVersion, 1, invocations, 0, Word(std::size(code)),
                                16, Word(snapshot.size()), 0, 1, 1});
            auto expected = Gpu::PackWorkgroup(invocations, cpu, expected_status);
            assert(Gpu::AppendRawBuffers(expected, std::span{&binding, 1}, actual_cpu));
            assert(std::equal(expected.begin(), expected.end(), state.mapped));
            // The complete workgroup is the publication boundary. A
            // later conflicting wave must not publish the first wave.
            auto canonical = snapshot;
            R::DrawExactCoherence domain;
            assert(domain.Register(R::DrawExactCoherence::Gds(), canonical, true, 0));
            domain.Seal();
            R::ReadOnlyBufferSet resources{std::span{&binding, 1}, canonical, canonical,
                                            {}, nullptr, &domain};
            auto run = initial;
            R::CpuDrawBackend backend;
            assert(bool(backend.Execute(run, code, 16, resources)) == admitted);
            if (!admitted) {
                assert(canonical == snapshot);
            } else {
                assert(canonical == actual_cpu);
                assert(canonical[0] == (equal ? 7u : distinct ? 17u : 25u));
                if (distinct) assert(canonical[width] == 18u);
            }
            ++checks;
        }
    }
    return checks;
}

static unsigned TestPackedSourceTwo(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr AtomicFunction functions[] = {
        AtomicFunction::Swap, AtomicFunction::Add, AtomicFunction::Sub, AtomicFunction::RSub,
        AtomicFunction::Inc, AtomicFunction::Dec, AtomicFunction::MinS, AtomicFunction::MaxS,
        AtomicFunction::MinU, AtomicFunction::MaxU, AtomicFunction::And, AtomicFunction::Or,
        AtomicFunction::Xor, AtomicFunction::MinF, AtomicFunction::MaxF,
    };
    const auto encode = [](Word address, int displacement) {
        return address | ((Word(displacement) & 0x7fffu) << 17);
    };
    unsigned checks = 0;
    for (bool gds : {false, true}) for (bool wide : {false, true}) {
        const Word width = wide ? 2u : 1u;
        constexpr Word count = 128, base = 4;
        for (auto fn : functions) {
            WorkgroupState group(64, gds ? 0 : count * sizeof(Word));
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
            wave.m0_defined = true;
            wave.m0 = (base * 4u << 16u) | ((count - base) * 4u);
            const Word lanes[] = {0, 31, 32, 63};
            const Word targets[] = {4, 24, 48, 80};
            const int displacements[] = {8, -8, 20, -4};
            std::vector<Word> storage(count, 0xdecafbadu);
            auto expected = storage;
            const bool floating = fn == AtomicFunction::MinF || fn == AtomicFunction::MaxF;
            for (Word k = 0; k < 4; ++k) {
                const Word a = targets[k], b = Word(int(a) + displacements[k]);
                wave.SetVector(0, lanes[k], encode(a * 4, displacements[k]));
                const Mask x = floating ? (wide ? 0x4000000000000000ull : 0x40000000u) :
                    (wide ? 0x8000000100000000ull + k : 0x80000000u + k);
                const Mask y = floating ? (wide ? 0xbff0000000000000ull : 0xbf800000u) :
                    (wide ? 0x100000000ull + k : 5u + k);
                const Mask out = wide ? AtomicValue64(fn, x, y, 0) :
                    AtomicValue(fn, Word(x), Word(y), 0);
                for (Word j = 0; j < width; ++j) {
                    const Word xword = Word(x >> (j * 32)), yword = Word(y >> (j * 32));
                    storage[base + a + j] = xword;
                    storage[base + b + j] = yword;
                    expected[base + a + j] = Word(out >> (j * 32));
                    expected[base + b + j] = yword;
                    if (!gds) {
                        assert(group.InitializeLds((a + j) * 4, xword));
                        assert(group.InitializeLds((b + j) * 4, yword));
                    }
                }
            }
            const Instruction inst = gds ?
                Instruction{wide ? Op::GdsAccess64 : Op::GdsAccess32, 0, 0, 0,
                            Mask{GdsWrite} | (Mask{GdsSource2Control(fn, true)} << 32)} :
                Instruction{Op::LdsSource2, 0, 0, 0, LdsSource2AddressOffset |
                            (wide ? LdsSource2Wide : 0u) | (Word(fn) << LdsSource2FunctionShift)};
            const Instruction code[] = {inst, {Op::Halt}};
            if (!gds) {
                constexpr Word budgets[] = {1, 1, 8};
                checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
                for (Word k = 0; k < 4; ++k) {
                    const Word a = targets[k], b = Word(int(a) + displacements[k]);
                    for (Word j = 0; j < width; ++j) {
                        assert(group.LdsValue(a + j) == expected[base + a + j]);
                        assert(group.LdsValue(b + j) == expected[base + b + j]);
                    }
                }
            } else {
                const auto kind = ResourceKind::GdsSnapshotWrite;
                RawBufferView view{{}, storage, 0, kind};
                const Gpu::RawBinding binding{{}, 0, count, 0, kind};
                auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
                assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, storage));
                Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                for (Word budget : {1u, 1u, 8u}) {
                    const auto status = group.Run(code, budget, &view);
                    device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)),
                                        budget, count, 0, 1});
                    auto cpu = Gpu::PackWorkgroup(64, group, status);
                    assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, storage));
                    assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
                    ++checks;
                    if (status == Status::Halted) break;
                    assert(status == Status::BudgetExhausted);
                }
                assert(storage == expected && wave.halted);
            }
        }
        // Both signed endpoints, misalignment, cross-lane memory
        // dependencies, and invalid ABI fields must reject transactionally.
        for (Word mode = 0; mode < 9; ++mode) {
            WorkgroupState group(64, gds ? 0 : count * sizeof(Word));
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(0) | LaneBit(63);
            wave.m0_defined = true;
            wave.m0 = count * 4;
            wave.SetVector(0, 0, encode(0, 8));
            wave.SetVector(0, 63, encode(64, -4));
            std::vector<Word> storage(count, 5);
            if (!gds)
                for (Word i = 0; i < count; ++i) assert(group.InitializeLds(i * 4, 5));
            Instruction inst = gds ?
                Instruction{wide ? Op::GdsAccess64 : Op::GdsAccess32, 0, 0, 0,
                            Mask{GdsWrite} | (Mask{GdsSource2Control(AtomicFunction::Add, true)} << 32)} :
                Instruction{Op::LdsSource2, 0, 0, 0, LdsSource2AddressOffset |
                            (wide ? LdsSource2Wide : 0u) |
                            (Word(AtomicFunction::Add) << LdsSource2FunctionShift)};
            Status expected = Status::Halted;
            switch (mode) {
            case 0: break;
            case 1: wave.SetVector(0, 63, encode(64, -16384)); expected = Status::MemoryFault; break;
            case 2: wave.SetVector(0, 63, encode(64, 16383)); expected = Status::MemoryFault; break;
            case 3: wave.SetVector(0, 63, encode(0x1ffffu, 0)); expected = Status::MemoryFault; break;
            case 4: wave.SetVector(0, 63, encode(65, 0)); expected = Status::MemoryFault; break;
            case 5: wave.SetVector(0, 63, encode(32, 4)); expected = Status::ConflictingWrites; break;
            case 6: wave.vector_defined[0] &= ~LaneBit(63); expected = Status::UndefinedInput; break;
            case 7: inst.imm |= 1u; expected = Status::InvalidProgram; break;
            case 8: wave.SetVector(0, 63, encode(64, 0)); break;
            }
            const Instruction code[] = {inst, {Op::Halt}};
            if (!gds) {
                constexpr Word budget[] = {8};
                checks += Compare(device, vm, 64, code, group, budget, expected);
                for (Word i = 0; i < count; ++i) {
                    const Word value = expected == Status::Halted &&
                        (i < width || (i >= 16 && i < 16 + width)) ? 10u : 5u;
                    assert(group.LdsValue(i) == value);
                }
            } else {
                const auto kind = ResourceKind::GdsSnapshotWrite;
                RawBufferView view{{}, storage, 0, kind};
                const Gpu::RawBinding binding{{}, 0, count, 0, kind};
                auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
                assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, storage));
                Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                assert(group.Run(code, 8, &view) == expected);
                device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)), 8, count, 0, 1});
                auto cpu = Gpu::PackWorkgroup(64, group, expected);
                assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, storage));
                assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
                for (Word i = 0; i < count; ++i) {
                    const Word value = expected == Status::Halted &&
                        (i < width || (i >= 16 && i < 16 + width)) ? 10u : 5u;
                    assert(storage[i] == value);
                }
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestGdsSourceTwo(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr AtomicFunction functions[] = {
        AtomicFunction::Swap, AtomicFunction::Add, AtomicFunction::Sub, AtomicFunction::RSub,
        AtomicFunction::Inc, AtomicFunction::Dec, AtomicFunction::MinS, AtomicFunction::MaxS,
        AtomicFunction::MinU, AtomicFunction::MaxU, AtomicFunction::And, AtomicFunction::Or,
        AtomicFunction::Xor, AtomicFunction::MinF, AtomicFunction::MaxF,
    };
    unsigned checks = 0;
    // Run every arithmetic family in both widths, including negative
    // displacements and operands spanning the logical Wave64 boundary.
    for (bool wide : {false, true}) {
        const Word width = wide ? 2u : 1u;
        const auto op = wide ? Op::GdsAccess64 : Op::GdsAccess32;
        for (auto fn : functions) {
            for (bool reverse : {false, true}) {
                constexpr Word count = 160, base = 8, separation = 64;
                const Word target = reverse ? separation : 0;
                const Word source = reverse ? 0 : separation;
                const Word offset = reverse ? 0x8000u - separation : separation;
                std::array<Mask, 4> initial{0, 0xffffffffu, 0x80000000u, 0x7fffffffu};
                std::array<Mask, 4> operands{1, 2, 0x7fffffffu, 0x80000000u};
                if (wide) {
                    initial = {0, ~Mask{0}, Mask{1} << 63, (Mask{1} << 63) - 1};
                    operands = {1, 2, (Mask{1} << 63) - 1, Mask{1} << 63};
                }
                if (fn == AtomicFunction::MinF || fn == AtomicFunction::MaxF) {
                    if (wide) {
                        initial = {0, 0x8000000000000000ull, 0xfff0000000000000ull,
                                   0x4000000000000000ull};
                        operands = {0x8000000000000000ull, 0, 0x7ff0000000000000ull,
                                    0xbff0000000000000ull};
                    } else {
                        initial = {0, 0x80000000u, 0xff800000u, 0x40000000u};
                        operands = {0x80000000u, 0, 0x7f800000u, 0xbf800000u};
                    }
                }
                WorkgroupState group(64, 0);
                auto& wave = group.Waves()[0];
                wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
                wave.m0_defined = true;
                wave.m0 = (base * 4u << 16u) | ((count - base) * 4u);
                std::vector<Word> data(count, 0xdecafbad);
                const Word lanes[] = {0, 31, 32, 63};
                for (Word i = 0; i < 4; ++i) {
                    wave.SetVector(0, lanes[i], (target + i * width) * 4);
                    for (Word k = 0; k < width; ++k) {
                        data[base + target + i * width + k] = Word(initial[i] >> (k * 32));
                        data[base + source + i * width + k] = Word(operands[i] >> (k * 32));
                    }
                }
                auto expected = data;
                for (Word i = 0; i < 4; ++i) {
                    const Mask value = wide ? AtomicValue64(fn, initial[i], operands[i], 0)
                        : AtomicValue(fn, Word(initial[i]), Word(operands[i]), 0);
                    for (Word k = 0; k < width; ++k)
                        expected[base + target + i * width + k] = Word(value >> (k * 32));
                }
                const Instruction code[] = {
                    {op, 0, 0, 0, Mask{offset | GdsWrite} |
                        (Mask{GdsSource2Control(fn)} << 32)},
                    {Op::Halt},
                };
                const auto kind = ResourceKind::GdsSnapshotWrite;
                RawBufferView view{{}, data, 0, kind};
                const Gpu::RawBinding binding{{}, 0, count, 0, kind};
                auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
                assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
                Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                for (Word budget : {1u, 1u, 4u}) {
                    const auto status = group.Run(code, budget, &view);
                    device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)),
                                        budget, Word(data.size()), 0, 1});
                    auto cpu = Gpu::PackWorkgroup(64, group, status);
                    assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
                    assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
                    ++checks;
                    if (status == Status::Halted) break;
                    assert(status == Status::BudgetExhausted);
                }
                assert(data == expected && wave.halted);
            }
        }
        // Multiple lanes may update one destination from an invariant
        // memory source; a source aliasing another lane's destination
        // must instead reject the whole logical instruction.
        for (Word failure = 0; failure < 10; ++failure) {
            constexpr Word count = 64, base = 4, separation = 8;
            WorkgroupState group(64, 0);
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
            wave.m0_defined = true;
            wave.m0 = (base * 4u << 16u) | ((count - base) * 4u);
            std::vector<Word> data(count, 0);
            data[base] = 17;
            data[base + separation] = 5;
            for (Word lane : {0u, 31u, 32u, 63u}) wave.SetVector(0, lane, 0);
            Instruction inst{op, 0, 0, 0, Mask{separation | GdsWrite} |
                (Mask{GdsSource2Control(AtomicFunction::Add)} << 32)};
            auto kind = ResourceKind::GdsSnapshotWrite;
            Status expected = Status::Halted;
            switch (failure) {
            case 0: break;
            case 1:
                wave.SetVector(0, 63, separation * 4);
                expected = Status::ConflictingWrites;
                break;
            case 2:
                wave.SetVector(0, 63, (count - base - width) * 4);
                expected = Status::MemoryFault;
                break;
            case 3:
                wave.SetVector(0, 63, 1);
                expected = Status::MemoryFault;
                break;
            case 4:
                wave.vector_defined[0] &= ~LaneBit(63);
                expected = Status::UndefinedInput;
                break;
            case 5:
                wave.m0_defined = false;
                expected = Status::UndefinedInput;
                break;
            case 6:
                inst.imm |= Mask{1} << 63;
                expected = Status::InvalidProgram;
                break;
            case 7:
                kind = ResourceKind::GdsAtomicSnapshot;
                expected = Status::InvalidProgram;
                break;
            case 8:
                inst.imm = Mask{0x7fffu | GdsWrite} |
                    (Mask{GdsSource2Control(AtomicFunction::Add)} << 32);
                expected = Status::MemoryFault;
                break;
            case 9:
                inst.b = 1;
                expected = Status::InvalidProgram;
                break;
            }
            const auto original = data;
            const Instruction code[] = {inst, {Op::Halt}};
            RawBufferView view{{}, data, 0, kind};
            const Gpu::RawBinding binding{{}, 0, count, 0, kind};
            auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            assert(group.Run(code, 8, &view) == expected);
            device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)), 8,
                                Word(data.size()), 0, 1});
            auto cpu = Gpu::PackWorkgroup(64, group, expected);
            assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
            assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
            if (failure == 0) {
                auto want = original;
                want[base] = 37;
                assert(data == want);
            } else {
                assert(data == original && wave.pc == 0);
            }
            ++checks;
        }
    }
    // Read ownership is tracked separately from destination ownership.
    // Arithmetic may share a destination with another atomic operation,
    // but a memory copy to the same address still needs synchronization.
    for (bool dispatch : {false, true}) {
        for (bool overlap : {false, true}) for (bool copy : {false, true}) {
            const bool conflict = overlap && copy;
            constexpr Word count = 32;
            const auto kind = dispatch ? ResourceKind::GdsDispatchSnapshot :
                                         ResourceKind::GdsSynchronizedSnapshot;
            const Word owner = dispatch ? 7u : 0u;
            WorkgroupState group(65, 0);
            for (auto& wave : group.Waves()) {
                wave.exec = LaneBit(0);
                wave.m0 = count * 4u;
                wave.m0_defined = true;
            }
            // Separate source offsets are encoded by separate guest PCs.
            // Both waves access word 8 as the source.
            group.Waves()[0].SetVector(0, 0, 0);
            group.Waves()[1].SetVector(0, 0, overlap ? 0u : 4u);
            group.Waves()[1].pc = 2;
            const auto make = [&](Word offset) {
                return Instruction{Op::GdsAccess32, 0, 0, 0, Mask{offset | GdsWrite} |
                    (Mask{GdsSource2Control(copy ? AtomicFunction::Swap : AtomicFunction::Add)} << 32)};
            };
            const Instruction code[] = {make(8), {Op::Halt},
                make(overlap ? 8u : 7u), {Op::Halt}};
            std::vector<Word> data(count * GdsStorageMultiplier(kind), 0);
            data[0] = 10;
            data[1] = 20;
            data[8] = 3;
            RawBufferView view{{}, data, 0, kind, false, owner};
            const Gpu::RawBinding binding{{}, 0, count, 0, kind};
            auto packed = Gpu::PackWorkgroup(65, group, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            const Status expected = conflict ? Status::ConflictingWrites : Status::Halted;
            assert(group.Run(code, 16, &view) == expected);
            device.Execute(vm, {Gpu::AbiVersion, 1, 65, 0, Word(std::size(code)), 16,
                                Word(data.size()), 0, 1, owner});
            auto cpu = Gpu::PackWorkgroup(65, group, expected);
            assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
            assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
            assert(data[0] == (copy ? 3u : overlap ? 16u : 13u));
            assert(data[1] == (overlap ? 20u : copy ? 3u : 23u));
            assert(data[8] == 3);
            ++checks;
        }
    }
    return checks;
}

static unsigned TestGdsSourceTwoSynchronization(Device& device,
                                                Vulkan::VirtualWaveReference& vm) {
    unsigned checks = 0;
    constexpr Word count = 32;
    // Host scheduling order is not a guest memory dependency. Only a
    // draining barrier lets a different wave read the produced value.
    for (bool wide : {false, true}) {
        const Word width = wide ? 2u : 1u;
        const auto op = wide ? Op::GdsAccess64 : Op::GdsAccess32;
        for (Word mode = 0; mode < 4; ++mode) {
            WorkgroupState group(65, 0);
            auto& producer = group.Waves()[0];
            auto& consumer = group.Waves()[1];
            for (auto& wave : group.Waves()) {
                wave.exec = LaneBit(0);
                wave.m0_defined = true;
                wave.m0 = count * 4;
                wave.scc_defined = true;
            }
            producer.scc = true;
            consumer.scc = false;
            producer.SetVector(0, 0, 32);
            consumer.SetVector(0, 0, 0);
            for (Word k = 0; k < width; ++k)
                producer.SetVector(4 + k, 0, k == 0 ? 23u : 0u);
            std::vector<Word> data(count * 2, 0);
            data[0] = 11;
            data[8] = 7;
            const Instruction write{op, 0, 0, 4, GdsWrite};
            const Instruction src2{op, 0, 0, 0, Mask{8u | GdsWrite} |
                (Mask{GdsSource2Control(AtomicFunction::Add)} << 32)};
            std::vector<Instruction> code;
            if (mode == 2) {
                code = {write, {Op::Halt}, src2, {Op::Halt}};
                consumer.pc = 2;
            } else {
                code = {
                    {Op::BranchSccZero, 0, 0, 0, 2},
                    write,
                    {Op::Barrier, 0, 0, 0, mode == 1 ? 0u : BarrierDrainsGds},
                    {Op::BranchScc, 0, 0, 0, 5},
                    src2,
                    {Op::Halt},
                };
                if (mode == 3) {
                    consumer.exec = 0;
                    consumer.vector_defined[0] = 0;
                }
            }
            const Status expected = mode == 1 ? Status::BarrierMismatch :
                                    mode == 2 ? Status::ConflictingWrites : Status::Halted;
            const auto kind = ResourceKind::GdsSynchronizedSnapshot;
            RawBufferView view{{}, data, 0, kind};
            const Gpu::RawBinding binding{{}, 0, count, 0, kind};
            auto packed = Gpu::PackWorkgroup(65, group, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            const auto status = group.Run(code, 32, &view);
            assert(status == expected);
            device.Execute(vm, {Gpu::AbiVersion, 1, 65, 0, Word(code.size()), 32,
                                Word(data.size()), 0, 1});
            auto cpu = Gpu::PackWorkgroup(65, group, status);
            assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
            assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
            assert(data[8] == 23);
            assert(data[0] == (mode == 0 ? 34u : 11u));
            if (mode == 0 || mode == 3) assert(group.BarrierGeneration() == 1);
            ++checks;
        }
    }
    // A late floating-point input failure cannot publish earlier lanes.
    for (bool wide : {false, true}) {
        for (Word failure = 0; failure < 3; ++failure) {
            const Word width = wide ? 2u : 1u;
            WorkgroupState group(64, 0);
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(0) | LaneBit(63);
            wave.m0 = count * 4u;
            wave.m0_defined = true;
            wave.SetVector(0, 0, 0);
            wave.SetVector(0, 63, 4u * width);
            std::vector<Word> data(count, 0);
            const Mask normal = wide ? 0x3ff0000000000000ull : 0x3f800000u;
            const Mask larger = wide ? 0x4000000000000000ull : 0x40000000u;
            const Mask invalid = failure == 0 ? larger : failure == 1 ?
                (wide ? 0x7ff8000000000000ull : 0x7fc00000u) : Mask{1};
            for (Word i = 0; i < 2; ++i)
                for (Word k = 0; k < width; ++k) {
                    data[i * width + k] = Word(normal >> (32 * k));
                    data[8 + i * width + k] =
                        Word((i == 1 ? invalid : larger) >> (32 * k));
                }
            const Instruction code[] = {
                {wide ? Op::GdsAccess64 : Op::GdsAccess32, 0, 0, 0, Mask{8u | GdsWrite} |
                    (Mask{GdsSource2Control(AtomicFunction::MaxF)} << 32)},
                {Op::Halt},
            };
            auto desired = data;
            if (!failure)
                for (Word i = 0; i < 2; ++i)
                    for (Word k = 0; k < width; ++k)
                        desired[i * width + k] = Word(larger >> (32 * k));
            const auto kind = ResourceKind::GdsSnapshotWrite;
            RawBufferView view{{}, data, 0, kind};
            const Gpu::RawBinding binding{{}, 0, count, 0, kind};
            auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
            assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
            Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
            assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
            const Status expected = failure ? Status::UndefinedInput : Status::Halted;
            assert(group.Run(code, 8, &view) == expected);
            device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)), 8,
                                Word(data.size()), 0, 1});
            auto cpu = Gpu::PackWorkgroup(64, group, expected);
            assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
            assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
            assert(data == desired);
            ++checks;
        }
    }
    return checks;
}

static unsigned TestPairedGdsTransactions(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word sentinel = 0xdeadbeefu;
    unsigned checks = 0;
    for (bool wide : {false, true}) {
        const Word width = wide ? 2u : 1u;
        const Word bytes = width * 4u;
        const auto op = wide ? Op::GdsAccess64 : Op::GdsAccess32;
        for (bool stride64 : {false, true}) {
            const Word scale = width * (stride64 ? 64u : 1u);
            const Word count = 8u * scale + 16u;
            const Word start = 4u * width;
            for (Word mode = 0; mode < 3; ++mode) {
                const bool store = mode != 0;
                const bool exchange = mode == 2;
                // The two address operands use independent scaled offsets.
                // Each lane accesses a non-overlapping register tuple,
                // including lanes on opposite sides of a physical Wave32.
                for (Word failure = 0; failure < 13; ++failure) {
                    if ((!store && (failure == 3 || failure == 5 || failure == 6 ||
                                     failure == 9 || failure == 10)) ||
                        (store && !exchange && (failure == 7 || failure == 8)) ||
                        (exchange && (failure == 3 || failure == 7)))
                        continue;
                    WorkgroupState group(64, 0);
                    auto& wave = group.Waves()[0];
                    wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
                    wave.m0 = (start * 4u << 16u) | ((count - start) * 4u);
                    wave.m0_defined = true;
                    const Word lanes[] = {0, 31, 32, 63};
                    const Word offsets = 1u | (3u << 8u);
                    auto kind = exchange ? ResourceKind::GdsAtomicSnapshot :
                                store ? ResourceKind::GdsSnapshotWrite : ResourceKind::GdsSnapshot;
                    Instruction inst{op, store && !exchange ? 0u : 8u, 0u, store ? 4u : 0u,
                                     Mask{offsets | (store ? GdsWrite : 0u) |
                                          (exchange ? GdsAtomic | GdsReturn : 0u)} |
                                         (Mask{GdsPairControl(stride64, store ? 6u : 0u)} << 32)};
                    std::vector<Word> data(count);
                    for (Word i = 0; i < count; ++i)
                        data[i] = 10000 + i;
                    for (Word i = 0; i < 4; ++i) {
                        const Word lane = lanes[i];
                        // Scale separation avoids aliasing the two transfers.
                        wave.SetVector(0, lane, i * scale * 4u);
                        for (Word k = 0; k < width; ++k) {
                            wave.SetVector(4 + k, lane, 2000 + i * 10 + k);
                            wave.SetVector(6 + k, lane, 3000 + i * 10 + k);
                        }
                        for (Word k = 0; k < width * 2; ++k)
                            wave.SetVector(8 + k, lane, sentinel);
                    }
                    // For lane pairs separated by two scales, the first
                    // address aliases the other lane's second address.
                    // Give those writes identical values in the legal case.
                    if (store && !exchange) {
                        for (Word i = 2; i < 4; ++i)
                            for (Word k = 0; k < width; ++k)
                                wave.SetVector(4 + k, lanes[i], 3000 + (i - 2) * 10 + k);
                    }
                    Status expected = Status::Halted;
                    switch (failure) {
                    case 0: break;
                    case 1:
                        // Only the second transfer of the last active lane
                        // lies outside M0. The first transfer must not commit.
                        wave.m0 = (start * 4u << 16u) | (6u * scale * 4u);
                        expected = Status::MemoryFault;
                        break;
                    case 2:
                        wave.SetVector(0, 63, 1u);
                        expected = Status::MemoryFault;
                        break;
                    case 3:
                        wave.SetVector(4, 32, sentinel);
                        expected = Status::ConflictingWrites;
                        break;
                    case 4:
                        wave.vector_defined[0] &= ~LaneBit(63);
                        expected = Status::UndefinedInput;
                        break;
                    case 5:
                        wave.vector_defined[6 + width - 1] &= ~LaneBit(63);
                        expected = Status::UndefinedInput;
                        break;
                    case 6:
                        kind = ResourceKind::GdsSnapshot;
                        expected = Status::InvalidProgram;
                        break;
                    case 7:
                        // Equal-offset reads have an unresolved second-destination contract.
                        inst.imm = (inst.imm & ~Mask{65535}) | 0x101u;
                        expected = Status::InvalidProgram;
                        break;
                    case 8:
                        inst.dst = 256u - 2u * width + 1u;
                        expected = Status::InvalidProgram;
                        break;
                    case 9:
                        inst.imm = (inst.imm & ~Mask{65535}) | 0x101u;
                        expected = Status::InvalidProgram;
                        break;
                    case 10:
                        inst.imm = (inst.imm & ~(Mask{255} << 48)) |
                                   (Mask{256u - width + 1u} << 48);
                        expected = Status::InvalidProgram;
                        break;
                    case 11:
                        wave.m0_defined = false;
                        expected = Status::UndefinedInput;
                        break;
                    case 12:
                        inst.imm |= Mask{1} << 63;
                        expected = Status::InvalidProgram;
                        break;
                    }
                    const auto original = data;
                    const auto original_defined = wave.vector_defined;
                    const auto before_pc = wave.pc;
                    std::vector<Word> expected_data = original;
                    std::array<std::array<Word, 4>, 4> results{};
                    if (expected == Status::Halted) {
                        for (Word i = 0; i < 4; ++i) {
                            const Word lane = lanes[i];
                            for (Word t = 0; t < 2; ++t) {
                                const Word index = start + wave.vgpr[0][lane] / 4u +
                                    Word((inst.imm >> (8u * t)) & 255u) * scale;
                                for (Word k = 0; k < width; ++k) {
                                    if (exchange)
                                        results[i][t * width + k] = expected_data[index + k];
                                    if (store)
                                        expected_data[index + k] = wave.vgpr[(t ? 6u : 4u) + k][lane];
                                    else
                                        results[i][t * width + k] = original[index + k];
                                }
                            }
                        }
                    }
                    const Instruction code[] = {inst, {Op::Halt}};
                    RawBufferView view{{}, data, 0, kind};
                    const Gpu::RawBinding binding{{}, 0, count, 0, kind};
                    auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
                    assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
                    Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                    assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                    const auto status = group.Run(code, 8, &view);
                    assert(status == expected);
                    device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)),
                                        8, Word(data.size()), 0, 1});
                    auto cpu = Gpu::PackWorkgroup(64, group, status);
                    assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
                    assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
                    assert(data == expected_data);
                    if (expected == Status::Halted && (!store || exchange)) {
                        for (Word i = 0; i < 4; ++i)
                            for (Word k = 0; k < width * 2; ++k)
                                assert(wave.vgpr[8 + k][lanes[i]] == results[i][k]);
                    } else if (expected != Status::Halted) {
                        assert(wave.pc == before_pc && wave.vector_defined == original_defined);
                        for (Word lane : lanes)
                            for (Word k = 0; k < width * 2; ++k)
                                assert(wave.vgpr[8 + k][lane] == sentinel);
                    }
                    ++checks;
                }
            }
        }
    }
    return checks;
}

static unsigned TestExtendedGdsTransfers(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word sentinel = 0xdeadbeefu;
    unsigned checks = 0;
    struct Mode { Word bytes; bool sign; Word extension; };
    const Mode modes[] = {
        {1, false, GdsNarrowControl(false, false)},
        {1, true, GdsNarrowControl(false, true)},
        {2, false, GdsNarrowControl(true, false)},
        {2, true, GdsNarrowControl(true, true)},
        {12, false, GdsWideControl(3)},
        {16, false, GdsWideControl(4)},
    };
    for (const auto& mode : modes) {
        const bool narrow = mode.bytes < 4;
        const Word width = narrow ? 1u : mode.bytes / 4u;
        const Word align = narrow ? mode.bytes : 16u;
        const Word count = 32, start = 4;
        for (bool store : {false, true}) {
            if (store && mode.sign) continue;
            for (Word fault = 0; fault < 8; ++fault) {
                if (!store && (fault == 3 || fault == 4 || fault == 5)) continue;
                WorkgroupState group(64, 0);
                auto& wave = group.Waves()[0];
                wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
                wave.m0 = (start * 4u << 16u) | ((count - start) * 4u);
                wave.m0_defined = true;
                const Word lanes[] = {0, 31, 32, 63};
                std::vector<Word> data(count, 0x807fa5f0u);
                auto kind = store ? ResourceKind::GdsSnapshotWrite : ResourceKind::GdsSnapshot;
                Instruction inst{Op::GdsAccess32, store ? 0u : 8u, 0, store ? 4u : 0u,
                    Mask{store ? GdsWrite : 0u} | (Mask{mode.extension} << 32)};
                for (Word i = 0; i < 4; ++i) {
                    wave.SetVector(0, lanes[i], i * align);
                    for (Word k = 0; k < width; ++k) {
                        wave.SetVector(4 + k, lanes[i], 0x12348080u + i * 17u + k);
                        wave.SetVector(8 + k, lanes[i], sentinel);
                    }
                }
                Status expected = Status::Halted;
                switch (fault) {
                case 0: break;
                case 1:
                    wave.SetVector(0, 63, (count - start) * 4u);
                    expected = Status::MemoryFault;
                    break;
                case 2:
                    wave.vector_defined[0] &= ~LaneBit(63);
                    expected = Status::UndefinedInput;
                    break;
                case 3:
                    wave.vector_defined[4 + width - 1] &= ~LaneBit(63);
                    expected = Status::UndefinedInput;
                    break;
                case 4:
                    wave.SetVector(0, 63, 0);
                    expected = Status::ConflictingWrites;
                    break;
                case 5:
                    kind = ResourceKind::GdsSnapshot;
                    expected = Status::InvalidProgram;
                    break;
                case 6:
                    inst.imm |= Mask{1} << 63;
                    expected = Status::InvalidProgram;
                    break;
                case 7:
                    wave.m0_defined = false;
                    expected = Status::UndefinedInput;
                    break;
                }
                auto expected_data = data;
                std::array<std::array<Word, 4>, 4> returned{};
                if (expected == Status::Halted) {
                    for (Word i = 0; i < 4; ++i) {
                        const Word absolute = start * 4u + wave.vgpr[0][lanes[i]];
                        const Word at = absolute / 4u;
                        if (narrow) {
                            const Word bits = mode.bytes * 8u, shift = (absolute & 3u) * 8u;
                            const Word mask = (1u << bits) - 1u;
                            if (store) {
                                expected_data[at] = (expected_data[at] & ~(mask << shift)) |
                                    ((wave.vgpr[4][lanes[i]] & mask) << shift);
                            } else {
                                Word value = (data[at] >> shift) & mask;
                                if (mode.sign && (value & (1u << (bits - 1u)))) value |= ~mask;
                                returned[i][0] = value;
                            }
                        } else for (Word k = 0; k < width; ++k) {
                            if (store) expected_data[at + k] = wave.vgpr[4 + k][lanes[i]];
                            else returned[i][k] = data[at + k];
                        }
                    }
                }
                const Instruction code[] = {inst, {Op::Halt}};
                RawBufferView view{{}, data, 0, kind};
                const Gpu::RawBinding binding{{}, 0, count, 0, kind};
                auto packed = Gpu::PackWorkgroup(64, group, Status::Advanced);
                assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
                Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
                assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
                const auto status = group.Run(code, 8, &view);
                assert(status == expected);
                device.Execute(vm, {Gpu::AbiVersion, 1, 64, 0, Word(std::size(code)),
                                    8, Word(data.size()), 0, 1});
                auto cpu = Gpu::PackWorkgroup(64, group, status);
                assert(Gpu::AppendRawBuffers(cpu, std::span{&binding, 1}, data));
                assert(std::equal(cpu.begin(), cpu.end(), state.mapped));
                assert(data == expected_data);
                for (Word i = 0; i < 4; ++i)
                    for (Word k = 0; k < width; ++k)
                        assert(wave.vgpr[8 + k][lanes[i]] ==
                               (!store && expected == Status::Halted ? returned[i][k] : sentinel));
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestGdsWaveCounters(Device& device,Vulkan::VirtualWaveReference& vm) {
    constexpr Word sentinel=0xdeadbeefu;
    const Word base=16,offset=8,counter_index=(base+offset)/4;
    const Word flags=offset|GdsWrite|GdsAtomic|GdsReturn|GdsWaveCounter;
    unsigned checks=0;
    for(auto fn:{AtomicFunction::Add,AtomicFunction::Sub}) {
        for(Word n:{1u,31u,32u,33u,63u,64u,65u,128u,257u}) {
            for(Mask mask:{Mask{0},LaneBit(0),LaneBit(31)|LaneBit(32),
                           Mask{0xaaaaaaaa55555555ull},~Mask{0}}) {
                for(Word initial:{0u,31u,64u,0xffffffffu}) {
                    WorkgroupState group(n,0);
                    std::vector<Word> data(16,sentinel);
                    data[counter_index]=initial;
                    Word expected=initial;
                    std::vector<Word> old;
                    for(auto& wave:group.Waves()) {
                        wave.exec&=mask;
                        wave.m0=(base<<16)|32u;
                        wave.m0_defined=true;
                        old.push_back(expected);
                        expected=AtomicValue(fn,expected,std::popcount(wave.exec),0);
                        for(Word lane=0;lane<Width;++lane)
                            if(wave.valid&LaneBit(lane))wave.SetVector(7,lane,sentinel);
                    }
                    const Instruction code[]={
                        {Op::GdsAccess32,7,0,0,flags|(Word(fn)<<GdsFunctionShift)},
                        {Op::Halt}};
                    RawBufferView view{{},data,0,ResourceKind::GdsAtomicSnapshot};
                    const Gpu::RawBinding binding{{},0,Word(data.size()),0,
                                                  ResourceKind::GdsAtomicSnapshot,false,true};
                    auto packed=Gpu::PackWorkgroup(n,group,Status::Advanced);
                    assert(Gpu::AppendRawBuffers(packed,std::span{&binding,1},data));
                    Buffer program(device,Gpu::PackProgram(code)),state(device,packed);
                    assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                    Status status=Status::Advanced;
                    for(Word budget:{1u,2u,4u,16u}) {
                        status=group.Run(code,budget,&view);
                        device.Execute(vm,{Gpu::AbiVersion,1,n,0,Word(std::size(code)),budget,
                                           Word(data.size()),0,1});
                        auto cpu=Gpu::PackWorkgroup(n,group,status);
                        assert(Gpu::AppendRawBuffers(cpu,std::span{&binding,1},data));
                        assert(std::equal(cpu.begin(),cpu.end(),state.mapped));
                        ++checks;
                        if(status!=Status::BudgetExhausted)break;
                    }
                    assert(status==Status::Halted&&data[counter_index]==expected);
                    for(Word w=0;w<group.Waves().size();++w) {
                        const auto& wave=group.Waves()[w];
                        for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane))
                            assert(wave.vgpr[7][lane]==((wave.exec&LaneBit(lane))?old[w]:sentinel));
                    }
                    for(Word i=0;i<data.size();++i)
                        if(i!=counter_index)assert(data[i]==sentinel);
                }
            }
        }
    }
    // Malformed encodings, missing M0, out-of-bounds access and the
    // not-yet-certified helper-lane profile may not allocate anything.
    for(Word failure=0;failure<10;++failure) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(31)|LaneBit(32);
        wave.m0=(base<<16)|32u;
        wave.m0_defined=failure!=0;
        if(failure==1)wave.m0=(base<<16)|4u;
        if(failure==2)wave.m0=((base+1)<<16)|32u;
        if(failure==3)wave.export_lanes&=~LaneBit(32);
        std::vector<Word> data(16,sentinel);
        data[counter_index]=23;
        const auto original=data;
        auto kind=failure==4?ResourceKind::GdsSnapshot:ResourceKind::GdsAtomicSnapshot;
        Instruction op{Op::GdsAccess32,7,0,0,flags|(Word(AtomicFunction::Add)<<GdsFunctionShift)};
        if(failure==5)op.op=Op::GdsAccess64;
        if(failure==6)op.a=1;
        if(failure==7)op.b=1;
        if(failure==8)op.imm&=~GdsReturn;
        if(failure==9)op.imm|=1u; // unaligned offset
        const Instruction code[]={op,{Op::Halt}};
        for(Word lane=0;lane<Width;++lane)wave.SetVector(7,lane,sentinel);
        RawBufferView view{{},data,0,kind};
        const Gpu::RawBinding binding{{},0,Word(data.size()),0,kind};
        auto packed=Gpu::PackWorkgroup(64,group,Status::Advanced);
        assert(Gpu::AppendRawBuffers(packed,std::span{&binding,1},data));
        Buffer program(device,Gpu::PackProgram(code)),state(device,packed);
        assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
        const auto expected=failure==0||failure==3?Status::UndefinedInput:
                            failure==1||failure==2||failure==9?Status::MemoryFault:
                            Status::InvalidProgram;
        assert(group.Run(code,8,&view)==expected);
        device.Execute(vm,{Gpu::AbiVersion,1,64,0,Word(std::size(code)),8,Word(data.size()),0,1});
        auto cpu=Gpu::PackWorkgroup(64,group,expected);
        assert(Gpu::AppendRawBuffers(cpu,std::span{&binding,1},data));
        assert(std::equal(cpu.begin(),cpu.end(),state.mapped));
        assert(data==original);
        for(Word lane=0;lane<Width;++lane)assert(wave.vgpr[7][lane]==sentinel);
        ++checks;
    }
    return checks;
}

static unsigned TestOrderedGdsCount(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word base = 16, size = 32, offset = 8, counter = (base + offset) / 4;
    constexpr Word add = GdsWrite | GdsAtomic | GdsReturn |
                         (Word(AtomicFunction::Add) << GdsFunctionShift);
    constexpr Word swap = GdsWrite | GdsAtomic | GdsReturn |
                          (Word(AtomicFunction::Swap) << GdsFunctionShift);
    const auto encoded = [](Word flags, bool release, bool done, bool is_swap = false) {
        return flags | (Mask{GdsOrderedCount |
                             GdsOrderedControl(release, done, 0, is_swap)} << 32);
    };
    unsigned checks = 0;
    const auto compare = [&](Word invocations, WorkgroupState& group,
                             std::span<const Instruction> code, std::span<Word> data,
                             Status expected_final = Status::Halted) {
        RawBufferView view{{}, data, 0, ResourceKind::GdsAtomicSnapshot};
        const Gpu::RawBinding binding{{}, 0, Word(data.size()), 0,
                                      ResourceKind::GdsAtomicSnapshot, false, true};
        auto packed = Gpu::PackWorkgroup(invocations, group, Status::Advanced);
        assert(Gpu::AppendRawBuffers(packed, std::span{&binding, 1}, data));
        Buffer program(device, Gpu::PackProgram(code)), state(device, packed);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        Status status = Status::Advanced;
        for (Word budget : {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
            status = group.Run(code, budget, std::span{&view, 1});
            device.Execute(vm, {Gpu::AbiVersion, 1, invocations, 0,
                                Word(code.size()), budget, Word(data.size()), 0, 1});
            auto expected = Gpu::PackWorkgroup(invocations, group, status);
            assert(Gpu::AppendRawBuffers(expected, std::span{&binding, 1}, data));
            assert(std::equal(expected.begin(), expected.end(), state.mapped));
            ++checks;
            if (status != Status::BudgetExhausted)
                break;
        }
        assert(status == expected_final);
    };

    const Instruction add_code[] = {
        {Op::GdsAccess32, 10, 1, 0, encoded(offset | add, true, false)},
        {Op::GdsAccess32, 11, 2, 0, encoded(offset | add, true, false)},
        {Op::GdsAccess32, 12, 3, 0, encoded(offset | add, true, true)},
        {Op::Halt},
    };
    WorkgroupState waves(128, 0);
    std::array<Word, 16> gds{};
    gds[counter] = 7;
    auto& first = waves.Waves()[0];
    auto& second = waves.Waves()[1];
    for (auto* wave : {&first, &second}) {
        wave->m0 = (base << 16) | size;
        wave->m0_defined = true;
    }
    first.exec = LaneBit(31) | LaneBit(32);
    second.exec = LaneBit(0) | LaneBit(31);
    for (Word reg = 1; reg <= 3; ++reg) {
        first.SetVector(reg, 31, reg == 1 ? 1u : reg == 2 ? 2u : 4u);
        first.SetVector(reg, 32, 0xdead0000u + reg);
        second.SetVector(reg, 0, reg == 1 ? 100u : reg == 2 ? 200u : 400u);
        second.SetVector(reg, 31, 0xbeef0000u + reg);
    }
    compare(128, waves, add_code, gds);
    assert(gds[counter] == 714u);
    constexpr std::array first_old{7u, 8u, 10u};
    constexpr std::array second_old{14u, 114u, 314u};
    for (Word operation = 0; operation < 3; ++operation) {
        for (Word lane : {31u, 32u})
            assert(first.vgpr[10 + operation][lane] == first_old[operation]);
        for (Word lane : {0u, 31u})
            assert(second.vgpr[10 + operation][lane] == second_old[operation]);
    }

    WorkgroupState swap_group(64, 0);
    std::array<Word, 16> swap_data{};
    swap_data[counter] = 0x12345678u;
    auto& swap_wave = swap_group.Waves()[0];
    swap_wave.m0 = (base << 16) | size;
    swap_wave.m0_defined = true;
    swap_wave.exec = LaneBit(5) | LaneBit(6);
    swap_wave.SetVector(1, 5, 0xabcdef01u);
    swap_wave.SetVector(1, 6, 0x11111111u);
    const Instruction swap_code[] = {
        {Op::GdsAccess32, 9, 1, 0, encoded(offset | swap, true, true, true)},
        {Op::Halt},
    };
    compare(64, swap_group, swap_code, swap_data);
    assert(swap_data[counter] == 0xabcdef01u);
    assert(swap_wave.vgpr[9][5] == 0x12345678u &&
           swap_wave.vgpr[9][6] == 0x12345678u);

    WorkgroupState empty(64, 0);
    std::array<Word, 16> empty_data{};
    empty_data[counter] = 55;
    auto& empty_wave = empty.Waves()[0];
    empty_wave.exec = 0;
    empty_wave.m0 = (base << 16) | size;
    empty_wave.m0_defined = true;
    const Instruction empty_code[] = {
        {Op::GdsAccess32, 9, 1, 0, encoded(offset | add, true, true)},
        {Op::Halt},
    };
    compare(64, empty, empty_code, empty_data);
    assert(empty_data[counter] == 55 && empty_wave.vector_defined[9] == 0);

    // Invalid controls, undefined selected-lane input and bad M0 bounds must
    // leave both the counter and every destination lane untouched.
    for (Word failure = 0; failure < 6; ++failure) {
        WorkgroupState invalid(64, 0);
        auto& wave = invalid.Waves()[0];
        wave.exec = LaneBit(5) | LaneBit(6);
        wave.m0 = (base << 16) | size;
        wave.m0_defined = failure != 0;
        if (failure == 5)
            wave.m0 = (base << 16) | 4u;
        if (failure != 1)
            wave.SetVector(1, 5, 0xabcdef01u);
        wave.SetVector(1, 6, 0x11111111u);
        for (Word lane = 0; lane < Width; ++lane)
            wave.SetVector(9, lane, 0xdeadbeefu);
        std::array<Word, 16> invalid_data{};
        invalid_data[counter] = 0x12345678u;
        const auto before = invalid_data;
        auto operation = encoded(offset | add, true, true);
        Status expected = Status::UndefinedInput;
        if (failure == 2) {
            operation = encoded((offset + 1u) | add, true, true);
            expected = Status::InvalidProgram;
        } else if (failure == 3) {
            operation = encoded(offset | add, false, true);
            expected = Status::InvalidProgram;
        } else if (failure == 4) {
            operation = encoded(offset | add, true, true, true);
            expected = Status::InvalidProgram;
        } else if (failure == 5) {
            expected = Status::MemoryFault;
        }
        const Instruction invalid_code[] = {
            {Op::GdsAccess32, 9, 1, 0, operation}, {Op::Halt},
        };
        compare(64, invalid, invalid_code, invalid_data, expected);
        assert(invalid_data == before);
        for (Word lane = 0; lane < Width; ++lane)
            assert(wave.vgpr[9][lane] == 0xdeadbeefu);
    }
    return checks;
}

static unsigned TestGuestPcOperations(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Mask base=0x00000030fffffff8ull;
    constexpr Word steps[]={1,2,4,16};
    constexpr Word executable=7;
    std::vector<Instruction> code{
        {Op::ScalarPcImmediate,0,0,0,base+4},
        {Op::ScalarIndirectPc,2,4,executable,base+8},
        {Op::ScalarIndirectPc,NoPcLink,6,executable,0},
        {Op::VImm,0,0,0,999},
        {Op::Halt},
        {Op::SMovePair,8,0,0,0},
        {Op::ScalarIndirectPc,NoPcLink,2,executable,0},
    };
    constexpr Word offsets[]={0,4,8,12,20,24,28};
    for(Word k=0;k<executable;++k)
        code.push_back({Op::GuestPcEntry,k,0,0,base+offsets[k]});
    unsigned checks=0;
    for(Word n:{1u,32u,33u,64u,65u,128u}) {
        for(bool empty_exec:{false,true}) {
            WorkgroupState group(n,0);
            for(auto& wave:group.Waves()) {
                if(empty_exec)wave.exec=0;
                wave.SetScalar(4,Word(base+24));
                wave.SetScalar(5,Word((base+24)>>32));
                wave.SetScalar(6,Word(base+20));
                wave.SetScalar(7,Word((base+20)>>32));
            }
            checks+=Compare(device,vm,n,code,group,steps,Status::Halted);
            for(const auto& wave:group.Waves()) {
                assert(wave.sgpr[0]==Word(base+4));
                assert(wave.sgpr[1]==Word((base+4)>>32));
                assert(wave.sgpr[2]==Word(base+8));
                assert(wave.sgpr[3]==Word((base+8)>>32));
                assert(wave.sgpr[8]==Word(base+4));
                assert(wave.sgpr[9]==Word((base+4)>>32));
            }
        }
    }
    for(Mask bad:{base+2,base+16,base+32,base-4}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.SetScalar(4,Word(bad));
        wave.SetScalar(5,Word(bad>>32));
        wave.SetScalar(2,0x12345678u);
        wave.SetScalar(3,0xabcdef01u);
        checks+=Compare(device,vm,64,code,group,steps,Status::MemoryFault);
        assert(wave.sgpr[2]==0x12345678u&&wave.sgpr[3]==0xabcdef01u);
    }
    for(Word variant=0;variant<7;++variant) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.SetScalar(4,Word(base+24));
        if(variant!=0)wave.SetScalar(5,Word((base+24)>>32));
        wave.SetScalar(2,0x12345678u);
        wave.SetScalar(3,0xabcdef01u);
        auto invalid=code;
        if(variant==1)invalid[1].a=5;
        if(variant==2)invalid[1].dst=3;
        if(variant==3)invalid[1].b=executable-1;
        if(variant==4)invalid[executable+5].dst=1;
        if(variant==5)invalid[executable+5].a=1;
        if(variant==6)invalid[executable+5].op=Op::Nop;
        checks+=Compare(device,vm,64,invalid,group,steps,
                       variant?Status::InvalidProgram:Status::UndefinedInput);
        assert(wave.sgpr[2]==0x12345678u&&wave.sgpr[3]==0xabcdef01u);
    }
    // A link destination may alias the target pair; evaluate the target
    // first, then commit both link words. A map entry is not executable.
    {
        const Instruction alias[]={
            {Op::ScalarIndirectPc,0,0,2,base+4},{Op::Halt},
            {Op::GuestPcEntry,0,0,0,base},{Op::GuestPcEntry,1,0,0,base+4}};
        WorkgroupState group(64,0);
        group.Waves()[0].SetScalar(0,Word(base+4));
        group.Waves()[0].SetScalar(1,Word((base+4)>>32));
        checks+=Compare(device,vm,64,alias,group,steps,Status::Halted);
        assert(group.Waves()[0].sgpr[0]==Word(base+4));
        auto malformed=alias[2];
        WorkgroupState invalid(64,0);
        checks+=Compare(device,vm,64,std::span{&malformed,1},invalid,steps,
                       Status::InvalidProgram);
    }
    return checks;
}

static unsigned TestFloatAtomicMemory(Device& device, Vulkan::VirtualWaveReference& vm) {
    const auto bits=[](float x){return std::bit_cast<Word>(x);};
    constexpr Word budgets[]={1,2,8};
    unsigned checks=0;
    for(auto fn:{AtomicFunction::MinF,AtomicFunction::MaxF}) {
        for(bool returns:{false,true}) {
            for(Word n:{1u,33u,64u,65u}) {
                for(Word failure=0;failure<3;++failure) {
                    WorkgroupState group(n,4);
                    const Word initial=failure==2?0x7fc00000u:bits(2.f);
                    assert(group.InitializeLds(0,initial));
                    // A faulting last active lane must not publish any earlier
                    // effects within its logical wave. For multi-wave cases,
                    // faults are placed in the first wave.
                    const Word last=std::min(n,64u)-1;
                    for(auto& wave:group.Waves()) {
                        for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                            wave.SetVector(0,lane,0);
                            wave.SetVector(1,lane,failure==1&&lane==last?0x7fc00000u:
                                                        bits(float(lane)-32.f));
                            wave.SetVector(2,lane,0xdeadbeefu);
                        }
                    }
                    const Instruction code[]={
                        {Op::LdsWideAccess,2,0,1,(2u<<17)|(Word(returns)<<19)|(Word(fn)<<20)},
                        {Op::Halt}};
                    checks+=Compare(device,vm,n,code,group,budgets,
                                    failure?Status::UndefinedInput:Status::Halted);
                    if(failure) {
                        assert(group.LdsValue(0)==initial);
                        assert(group.Waves()[0].vgpr[2][0]==0xdeadbeefu);
                    } else {
                        Word expected=initial;
                        for(const auto& wave:group.Waves())
                            for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane))
                                expected=AtomicValue(fn,expected,bits(float(lane)-32.f),0);
                        assert(group.LdsValue(0)==expected);
                    }
                }
            }
        }
    }
    // Resource-backed variants use the same validation before committing
    // the private snapshot. Compare the complete GPU state and raw backing.
    for(auto fn:{AtomicFunction::MinF,AtomicFunction::MaxF}) {
        for(Word kind=0;kind<3;++kind) {
            for(Word failure=0;failure<4;++failure) {
                const Word initial=failure==2?1u:bits(1.f);
                const Word second=failure==1?0x7fc00000u:
                                  failure==3?1u:bits(-3.f);
                WorkgroupState group(64,0);
                auto& wave=group.Waves()[0];
                wave.exec=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
                const std::array<Word,4> descriptor{0x1000,0,4,0};
                std::vector<Word> data=kind==1?
                    std::vector<Word>{1,1,initial,0,0,1}:std::vector<Word>{initial};
                std::vector<Gpu::RawBinding> bindings;
                std::vector<RawBufferView> views;
                if(kind==0) {
                    bindings.push_back({descriptor,0,1,0,ResourceKind::Buffer,false,true});
                    views.push_back({descriptor,data,0});
                    for(Word i=0;i<4;++i)wave.SetScalar(i,descriptor[i]);
                } else if(kind==1) {
                    bindings.push_back({{1,2,3,4},0,6,0,ResourceKind::ImageWriteLow});
                    bindings.push_back({{5,6,7,8},0,6,4,ResourceKind::ImageWriteHigh});
                    views.push_back({{1,2,3,4},data,0,ResourceKind::ImageWriteLow});
                    views.push_back({{5,6,7,8},data,4,ResourceKind::ImageWriteHigh});
                    for(Word i=0;i<8;++i)wave.SetScalar(i,i+1);
                } else {
                    bindings.push_back({{},0,1,0,ResourceKind::GdsAtomicSnapshot});
                    views.push_back({{},data,0,ResourceKind::GdsAtomicSnapshot});
                    wave.m0=4;
                    wave.m0_defined=true;
                }
                for(Word lane:{0u,31u,32u,63u}) {
                    wave.SetVector(0,lane,0);
                    wave.SetVector(1,lane,0);
                    wave.SetVector(2,lane,lane==63?second:bits(float(lane)+0.5f));
                    wave.SetVector(3,lane,0xdeadbeefu);
                }
                const Instruction inst=kind==0?
                    Instruction{Op::BufferAtomic32,2,0,0,BufferAddress::NoVector|
                                  (Word(fn)<<13)|(1u<<17)}:kind==1?
                    Instruction{Op::ImageAtomic2D,2,0,0,Word(fn)|16u}:
                    Instruction{Op::GdsAccess32,3,0,2,GdsWrite|GdsAtomic|GdsReturn|
                                  (Word(fn)<<GdsFunctionShift)};
                const Instruction code[]={inst,{Op::Halt}};
                auto initial_state=Gpu::PackWorkgroup(64,group,Status::Advanced);
                assert(Gpu::AppendRawBuffers(initial_state,bindings,data));
                Buffer program(device,Gpu::PackProgram(code)),state(device,initial_state);
                assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
                const auto status=failure?Status::UndefinedInput:Status::Halted;
                assert(group.Run(code,8,std::span{views})==status);
                auto expected=Gpu::PackWorkgroup(64,group,status);
                assert(Gpu::AppendRawBuffers(expected,bindings,data));
                device.Execute(vm,{Gpu::AbiVersion,1,64,0,std::size(code),8,
                                   Word(data.size()),0,Word(bindings.size())});
                assert(std::equal(expected.begin(),expected.end(),state.mapped));
                Word expected_value=initial;
                if(!failure)
                    for(Word lane:{0u,31u,32u,63u})
                        expected_value=AtomicValue(fn,expected_value,
                            lane==63?second:bits(float(lane)+0.5f),0);
                assert(data[kind==1?2:0]==expected_value);
                ++checks;
            }
        }
    }
    return checks;
}

static unsigned TestMixedFloatOperations(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word budgets[]={1,4,16};
    constexpr Word sentinel=0xbeefcafeu;
    constexpr Word kinds=(2u<<10)|(2u<<12)|(2u<<14);
    constexpr Word modes=(12u<<2)|(12u<<6);
    struct Operation {
        Word flags,a,b,c,expected;
    };
    const Operation tests[]={
        {0,0x40000000u,0x40400000u,0x3f800000u,0x40e00000u},
        {1,0x40000000u,0x40400000u,0x3f800000u,0xbeef4700u},
        {2,0x40000000u,0x40400000u,0x3f800000u,0x4700cafeu},
        {(3u<<16)|(2u<<19),0xabcd4000u,0x42000000u,0x3f800000u,0x40e00000u},
        {(7u<<16)|(7u<<19),0x40000000u,0x42000000u,0x3c000000u,0x40e00000u},
        {(1u<<22),0xc0000000u,0x40400000u,0x3f800000u,0x40e00000u},
        {(1u<<25),0x40000000u,0x40400000u,0x3f800000u,0xc0a00000u},
        {(1u<<28),0x40000000u,0x40400000u,0x3f800000u,0x3f800000u},
        {(1u<<28)|(1u<<25),0x40000000u,0x40400000u,0x3f800000u,0},
    };
    unsigned checks=0;
    for(const auto& t:tests)
        for(Word n:{1u,33u,64u,65u}) {
            WorkgroupState group(n,0);
            for(auto& wave:group.Waves()) {
                wave.exec &= LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
                for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                    wave.SetVector(0,lane,sentinel);
                    if(wave.exec&LaneBit(lane)) {
                        wave.SetVector(1,lane,t.a);
                        wave.SetVector(2,lane,t.b);
                        wave.SetVector(3,lane,t.c);
                    }
                }
            }
            const Instruction code[]={
                {Op::MixedFloatAlu,0,1,2,Mask{t.flags|modes|kinds}|(Mask{3}<<32)},
                {Op::Halt}};
            checks+=Compare(device,vm,n,code,group,budgets,Status::Halted);
            for(const auto& wave:group.Waves())
                for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane))
                    assert(wave.vgpr[0][lane]==((wave.exec&LaneBit(lane))?t.expected:sentinel));
        }
    for(Word mode=0;mode<4;++mode) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        for(Word lane=0;lane<Width;++lane) {
            if(mode!=3||lane!=63)wave.SetVector(0,lane,sentinel);
            wave.SetVector(1,lane,lane==63&&mode==0?0x7fc00000u:
                lane==63&&mode==1?0x7f7fffffu:0x40000000u);
            wave.SetVector(2,lane,0x40400000u);
            wave.SetVector(3,lane,0x3f800000u);
        }
        const Word flags=modes|kinds|1u|(mode==2?1u<<19:0u);
        const Instruction code[]={
            {Op::MixedFloatAlu,0,1,2,Mask{flags}|(Mask{3}<<32)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,
                        mode==2?Status::InvalidProgram:Status::UndefinedInput);
        for(Word lane=0;lane<63;++lane)assert(wave.vgpr[0][lane]==sentinel);
    }
    return checks;
}

static unsigned TestQuadSadOperations(Device& device, Vulkan::VirtualWaveReference& vm) {
    using F=QuadSadFunction;
    using K=OperandKind;
    constexpr Word budgets[]={1,4,16};
    constexpr Mask active=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
    constexpr Word sentinel=0x12345678u;
    unsigned checks=0;
    for(auto fn:{F::Packed,F::MaskedPacked,F::MaskedWide})
        for(bool ref_vector:{false,true})
            for(bool acc_vector:{false,true})
                for(bool missing:{false,true}) {
                    WorkgroupState group(64,0);
                    auto& w=group.Waves()[0];
                    w.exec=active;
                    const Word count=QuadSadWords(fn);
                    const Word dst=acc_vector?8u:0u;
                    constexpr std::array<Word,4> acc={0xfffeffffu,0x0003fffcu,
                                                    0xfffffffeu,0x80000000u};
                    constexpr Word lo=0x827f0301u,hi=0x11ff0004u;
                    constexpr Word query=0x00010200u;
                    w.SetScalar(4,lo);
                    w.SetScalar(5,hi);
                    for(Word k=0;k<count;++k)
                        if(!missing||acc_vector||k+1!=count) w.SetScalar(8+k,acc[k]);
                    for(Word lane=0;lane<64;++lane) {
                        for(Word k=0;k<count;++k) w.SetVector(dst+k,lane,sentinel);
                        if(!(active&LaneBit(lane))) continue;
                        w.SetVector(4,lane,lo);
                        w.SetVector(5,lane,hi);
                        w.SetVector(6,lane,query);
                        if(acc_vector)
                            for(Word k=0;k<count;++k)
                                if(!missing||lane!=63||k+1!=count)
                                    w.SetVector(8+k,lane,acc[k]);
                    }
                    // For overlapping destination/accumulator, explicitly invalidate
                    // the final source word rather than writing a sentinel value.
                    if(missing&&acc_vector) w.vector_defined[8+count-1]&=~LaneBit(63);
                    const auto original=w.vgpr;
                    const Word control=Word(fn)|(Word(ref_vector)<<2)|
                                       (Word(K::Vector)<<3)|(Word(acc_vector)<<5);
                    const Instruction code[]={
                        {Op::VectorQuadSad,dst,4,6,Mask{8}|(Mask{control}<<32)},
                        {Op::Halt}};
                    checks+=Compare(device,vm,64,code,group,budgets,
                                    missing?Status::UndefinedInput:Status::Halted);
                    constexpr int ref_bytes[]={1,3,127,130,4,0,255,17};
                    constexpr int query_bytes[]={0,2,1,0};
                    std::array<Word,4> expected{};
                    for(Word j=0;j<4;++j) {
                        Word sum=0;
                        for(Word k=0;k<4;++k)
                            if(fn==F::Packed||query_bytes[k])
                                sum+=Word(std::abs(ref_bytes[j+k]-query_bytes[k]));
                        if(fn==F::MaskedWide) expected[j]=acc[j]+sum;
                        else {
                            const Word shift=(j%2)*16;
                            const Word old=(acc[j/2]>>shift)&65535u;
                            expected[j/2]|=((old+sum)%65536u)<<shift;
                        }
                    }
                    for(Word k=0;k<count;++k)
                        for(Word lane=0;lane<64;++lane)
                            assert(w.vgpr[dst+k][lane]==(!missing&&(active&LaneBit(lane))?
                                    expected[k]:original[dst+k][lane]));
                }
    for(auto fn:{TernaryFunction::SadHigh8,TernaryFunction::MaskedSad8,TernaryFunction::Lerp8}) {
        WorkgroupState group(64,0);
        auto& w=group.Waves()[0];
        w.exec=active;
        constexpr Word a=0x00ff0207u,b=0x01000100u,c=0x01000101u;
        for(Word lane=0;lane<64;++lane) {
            w.SetVector(0,lane,sentinel);
            if(active&LaneBit(lane)) {
                w.SetVector(1,lane,a);
                w.SetVector(2,lane,b);
                w.SetVector(3,lane,c);
            }
        }
        const Word expected=fn==TernaryFunction::SadHigh8?c+(264u<<16):
                            fn==TernaryFunction::MaskedSad8?c+2u:0x017f0204u;
        const Instruction code[]={{Op::VectorTernary,0,1,2,
            TernaryControl(fn,K::Vector,K::Vector,K::Vector,3)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        for(Word lane=0;lane<64;++lane)
            assert(w.vgpr[0][lane]==((active&LaneBit(lane))?expected:sentinel));
    }
    for(bool wide:{false,true}) {
        WorkgroupState group(64,0);
        auto& w=group.Waves()[0];
        w.SetScalar(0,0x10001001u);
        w.SetScalar(1,0x00000010u);
        const Instruction code[]={
            wide?Instruction{Op::PairAlu,4,0,0,Word(PairFunction::QuadMask)}:
                 Instruction{Op::ScalarAlu,4,0,0,AluControl(AluFunction::QuadMask,K::Scalar,K::Immediate)},
            {Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        assert(w.sgpr[4]==(wide?0x289u:0x89u));
        if(wide) assert(w.sgpr[5]==0);
        assert(w.scc_defined&&w.scc);
    }
    return checks;
}

static unsigned TestHalfUnaryOperations(Device& device, Vulkan::VirtualWaveReference& vm) {
    using F=Half16Function;
    using K=OperandKind;
    constexpr Word budgets[]={1,4,8};
    constexpr Mask active=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
    constexpr Word sentinel=0xdeadbeefu;
    struct Case { F fn; Word input,mode,result; };
    const Case cases[]={
        {F::Reciprocal,0x3c00,0,0x3c00},
        {F::Reciprocal,0x4000,0,0x3800},
        {F::Reciprocal,0x4200,0,0x3555},
        {F::Reciprocal,0x4200,1,0x3556},
        {F::Reciprocal,0xc200,2,0xb556},
        {F::Reciprocal,0xc200,1,0xb555},
        {F::Reciprocal,0x0000,0,0x7c00},
        {F::Reciprocal,0x8000,0,0xfc00},
        {F::Reciprocal,0x7c00,0,0x0000},
        {F::Reciprocal,0xfc00,0,0x8000},
        {F::Reciprocal,0x0001,12,0x7c00},
        {F::Reciprocal,0x0001,15,0x7bff},
        {F::Reciprocal,0x8001,13,0xfbff},
        {F::Reciprocal,0x7bff,12,0x0100},
        {F::Reciprocal,0x7bff,4,0},
        {F::Sqrt,0x3c00,0,0x3c00},
        {F::Sqrt,0x4400,0,0x4000},
        {F::Sqrt,0x4000,0,0x3da8},
        {F::Sqrt,0x4000,1,0x3da9},
        {F::Sqrt,0x4000,2,0x3da8},
        {F::Sqrt,0x0001,12,0x0c00},
        {F::Sqrt,0x0001,0,0},
        {F::Sqrt,0x8001,0,0x8000},
        {F::Sqrt,0x7c00,0,0x7c00},
        {F::Sqrt,0x8000,0,0x8000},
    };
    unsigned checks=0;
    for(const auto& test:cases)for(bool high:{false,true}) {
        WorkgroupState group(64,0);
        auto& w=group.Waves()[0];
        w.exec=active;
        for(Word lane=0;lane<64;++lane) {
            w.SetVector(0,lane,sentinel);
            if(active&LaneBit(lane))
                w.SetVector(1,lane,high?(test.input<<16)|0x7e00u:test.input|0x7e000000u);
        }
        const Word flags=Half16FunctionBits(test.fn)|(test.mode<<3)|
            (Word(K::Vector)<<7)|(high?((1u<<13)|Half16DestinationHigh):0);
        const Instruction code[]={{Op::Half16Alu,0,1,0,flags},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        const Word result=high?(test.result<<16)|(sentinel&65535u):
                               (sentinel&0xffff0000u)|test.result;
        for(Word lane=0;lane<64;++lane)
            assert(w.vgpr[0][lane]==((active&LaneBit(lane))?result:sentinel));
    }
    // Undefined source, negative square root, NaN, and noncanonical
    // unused operand encodings must leave the entire destination intact.
    for(Word scenario=0;scenario<8;++scenario) {
        WorkgroupState group(64,0);
        auto& w=group.Waves()[0];w.exec=active;
        for(Word lane=0;lane<64;++lane) {
            w.SetVector(0,lane,sentinel);
            if(active&LaneBit(lane))w.SetVector(1,lane,0x4400u);
        }
        Word flags=Half16FunctionBits(F::Sqrt)|(Word(K::Vector)<<7),b=0,third=0;
        Status status=Status::UndefinedInput;
        switch(scenario) {
        case 0:w.SetVector(1,63,0xbc00u);break;
        case 1:w.SetVector(1,63,0x7e01u);break;
        case 2:w.vector_defined[1]&=~LaneBit(63);break;
        case 3:w.vector_defined[0]&=~LaneBit(63);break;
        case 4:b=1;status=Status::InvalidProgram;break;
        case 5:flags|=1u<<14;status=Status::InvalidProgram;break;
        case 6:third=2;status=Status::InvalidProgram;break;
        case 7:flags|=1u<<21;status=Status::InvalidProgram;break;
        }
        const Instruction code[]={{Op::Half16Alu,0,1,b,Mask{flags}|(Mask{third}<<32)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,status);
        for(Word lane=0;lane<64;++lane)assert(w.vgpr[0][lane]==sentinel);
    }
    return checks;
}

static unsigned TestExplicitVectorMasks(Device& device, Vulkan::VirtualWaveReference& vm) {
    using F=AluFunction;
    using K=OperandKind;
    constexpr Mask active=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
    constexpr Mask initial_mask=LaneBit(31)|LaneBit(32);
    constexpr Word sentinel=0xdeadbeefu;
    constexpr Word budgets[]={1,4,16};
    unsigned checks=0;
    for(auto fn:{F::AddU,F::SubU,F::AddC,F::SubB,F::Select}) {
        for(Word input:{0u,1u,17u,103u}) {
            if(!VectorMaskReads(fn)&&input)continue;
            for(Word output:{0u,1u,17u,103u}) {
                if(!VectorMaskWrites(fn)&&output)continue;
                for(bool empty:{false,true})for(bool missing:{false,true}) {
                    WorkgroupState group(64,0);
                    auto& w=group.Waves()[0];
                    w.exec=empty?0:active;
                    w.vcc=initial_mask;w.vcc_defined=3;
                    for(Word token:{1u,17u,103u}) {
                        w.SetScalar(token-1,Word(initial_mask));
                        w.SetScalar(token,Word(initial_mask>>32));
                    }
                    if(missing&&VectorMaskReads(fn)) {
                        if(!input)w.vcc_defined=1;
                        else w.scalar_defined[input]=false;
                    }
                    for(Word lane=0;lane<64;++lane) {
                        w.SetVector(0,lane,sentinel);
                        if(!(active&LaneBit(lane)))continue;
                        w.SetVector(1,lane,lane<32?0xffffffffu:0);
                        w.SetVector(2,lane,lane&1u?1u:0);
                    }
                    const auto old_s=w.sgpr;
                    const auto old_defined=w.scalar_defined;
                    const auto old_vcc=w.vcc;
                    const auto old_vcc_defined=w.vcc_defined;
                    const auto status=missing&&VectorMaskReads(fn)&&!empty?
                                      Status::UndefinedInput:Status::Halted;
                    const Instruction code[]={{Op::VectorMaskAlu,0,1,2,
                        VectorMaskAluControl(fn,K::Vector,K::Vector,input,output)},{Op::Halt}};
                    checks+=Compare(device,vm,64,code,group,budgets,status);
                    Mask result_mask=0;
                    for(Word lane=0;lane<64;++lane) {
                        Word expected=sentinel;
                        if(status==Status::Halted&&!empty&&(active&LaneBit(lane))) {
                            const Word a=lane<32?0xffffffffu:0;
                            const Word b=lane&1u?1u:0;
                            const Word carry=(initial_mask&LaneBit(lane))?1u:0u;
                            if(fn==F::Select)expected=carry?b:a;
                            else if(fn==F::AddU||fn==F::AddC) {
                                const Mask sum=Mask{a}+b+(fn==F::AddC?carry:0u);
                                expected=Word(sum);
                                if(sum>>32)result_mask|=LaneBit(lane);
                            } else {
                                const Mask sub=Mask{b}+(fn==F::SubB?carry:0u);
                                expected=Word(Mask{a}-sub);
                                if(Mask{a}<sub)result_mask|=LaneBit(lane);
                            }
                        }
                        assert(w.vgpr[0][lane]==expected);
                    }
                    const bool publish=status==Status::Halted&&VectorMaskWrites(fn);
                    assert(w.vcc==(publish&&!output?result_mask:old_vcc));
                    assert(w.vcc_defined==(publish&&!output?3:old_vcc_defined));
                    for(Word token:{1u,17u,103u}) {
                        const bool changed=publish&&output==token;
                        assert(w.sgpr[token-1]==(changed?Word(result_mask):old_s[token-1]));
                        assert(w.sgpr[token]==(changed?Word(result_mask>>32):old_s[token]));
                        assert(w.scalar_defined[token-1]==(changed||old_defined[token-1]));
                        assert(w.scalar_defined[token]==(changed||old_defined[token]));
                    }
                }
            }
        }
    }
    // Arbitrary mask register numbers, output for SELECT, input for
    // flag-free add and reserved control bits are malformed.
    const Mask invalid_controls[]={
        VectorMaskAluControl(F::AddC,K::Vector,K::Vector,2,1),
        VectorMaskAluControl(F::AddC,K::Vector,K::Vector,1,105),
        VectorMaskAluControl(F::Select,K::Vector,K::Vector,1,1),
        VectorMaskAluControl(F::AddU,K::Vector,K::Vector,1,1),
        VectorMaskAluControl(F::And,K::Vector,K::Vector,0,0),
        VectorMaskAluControl(F::AddU,K::Vector,K::Vector,0,1)|(Mask{1}<<48),
    };
    for(Mask control:invalid_controls) {
        WorkgroupState group(64,0);
        group.Waves()[0].exec=0;
        const Instruction code[]={{Op::VectorMaskAlu,0,1,2,control},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::InvalidProgram);
    }
    return checks;
}

static unsigned TestWideMaskDestinations(Device& device, Vulkan::VirtualWaveReference& vm) {
    using K=OperandKind;
    constexpr Mask active=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
    constexpr Mask old_vcc=LaneBit(7)|LaneBit(55);
    constexpr Mask old_pair=0x123456789abcdef0ull;
    constexpr Word sentinel=0xdeadbeefu;
    constexpr Word budgets[]={1,4,8};
    unsigned checks=0;
    enum class Family { IntegerCompare, FloatCompare, MadU, MadS, Scale32, Scale64 };
    for(auto family:{Family::IntegerCompare,Family::FloatCompare,Family::MadU,
                     Family::MadS,Family::Scale32,Family::Scale64})
        for(Word token:{0u,1u,17u,103u})
            for(bool empty:{false,true})for(bool missing:{false,true}) {
                WorkgroupState group(64,0);
                auto& wave=group.Waves()[0];
                wave.exec=empty?0:active;
                wave.vcc=old_vcc;wave.vcc_defined=3;
                if(token) {
                    wave.SetScalar(token-1,Word(old_pair));
                    wave.SetScalar(token,Word(old_pair>>32));
                }
                const bool integer_cmp=family==Family::IntegerCompare;
                const bool float_cmp=family==Family::FloatCompare;
                const bool compare=integer_cmp||float_cmp;
                const bool mad=family==Family::MadU||family==Family::MadS;
                const bool scale32=family==Family::Scale32;
                const bool scale64=family==Family::Scale64;
                const bool signed_mad=family==Family::MadS;
                const bool wide=!scale32;
                std::array<Mask,64> expected{};
                Mask predicate=0;
                for(Word lane=0;lane<64;++lane) {
                    wave.SetVector(12,lane,sentinel);
                    wave.SetVector(13,lane,sentinel);
                    if(!(active&LaneBit(lane)))continue;
                    const bool selected=lane==31||lane==32;
                    Mask a=0,b=0,c=0;
                    if(integer_cmp) {
                        a=selected?0xffffffffffffffffull:0;
                        b=1;
                        if(selected)predicate|=LaneBit(lane);
                    } else if(float_cmp) {
                        a=selected?0xbff0000000000000ull:0x4000000000000000ull;
                        b=0x3ff0000000000000ull;
                        if(selected)predicate|=LaneBit(lane);
                    } else if(mad) {
                        a=signed_mad?0x7fffffffu:0xffffffffu;
                        b=2;
                        c=selected?(signed_mad?0x7fffffffffffffffull:0xffffffffffffffffull):0;
                        const Mask product=signed_mad?0xfffffffeull:0x1fffffffeull;
                        expected[lane]=product+c;
                        if(selected)predicate|=LaneBit(lane);
                    } else {
                        b=scale32?0x3f800000u:0x3ff0000000000000ull;
                        c=scale32?0x40000000u:0x4000000000000000ull;
                        a=selected?b:c;
                        expected[lane]=a;
                    }
                    wave.SetVector(0,lane,Word(a));
                    if(wide)wave.SetVector(1,lane,Word(a>>32));
                    wave.SetVector(2,lane,Word(b));
                    if(wide)wave.SetVector(3,lane,Word(b>>32));
                    wave.SetVector(4,lane,Word(c));
                    if(wide)wave.SetVector(5,lane,Word(c>>32));
                }
                if(missing)wave.vector_defined[mad?5:wide?1:0]&=~LaneBit(63);
                Instruction op{};
                if(integer_cmp)op={Op::Int64Compare,token,0,2,4u|32u|64u};
                else if(float_cmp)op={Op::Float64Compare,token,0,2,1u|32u|64u|(12u<<7)};
                else if(mad) {
                    const Word control=Word(K::Vector)|(Word(K::Vector)<<2)|16u|
                        (signed_mad?32u:0u)|(token<<8);
                    op={Op::Vector64Mad,12,0,2,Mask{4}|(Mask{control}<<32)};
                } else if(scale32) {
                    const Word control=Word(K::Vector)|(Word(K::Vector)<<2)|
                        (Word(K::Vector)<<4)|(12u<<6)|(token<<16);
                    op={Op::Float32Divide,12,0,2,Mask{4}|(Mask{control}<<32)};
                } else if(scale64) {
                    const Word control=7u|(12u<<3)|(token<<16);
                    op={Op::Float64Divide,12,0,2,Mask{4}|(Mask{control}<<32)};
                }
                const Instruction code[]={op,{Op::Halt}};
                const auto status=missing&&!empty?Status::UndefinedInput:Status::Halted;
                checks+=Compare(device,vm,64,code,group,budgets,status);
                const bool publish=status==Status::Halted;
                const Mask result=empty?0:predicate;
                assert(wave.vcc==(publish&&!token?result:old_vcc));
                if(token) {
                    const Mask pair=Mask{wave.sgpr[token-1]}|(Mask{wave.sgpr[token]}<<32);
                    assert(pair==(publish?result:old_pair));
                }
                for(Word lane=0;lane<64;++lane) {
                    const bool written=publish&&!empty&&!compare&&(active&LaneBit(lane));
                    assert(wave.vgpr[12][lane]==(written?Word(expected[lane]):sentinel));
                    assert(wave.vgpr[13][lane]==(written&&wide?Word(expected[lane]>>32):sentinel));
                }
            }
    return checks;
}

static unsigned TestSingleHalfOperations(Device& device, Vulkan::VirtualWaveReference& vm) {
    using Fn=Half16Function;
    using K=OperandKind;
    constexpr Word budgets[]={1,3,16};
    constexpr Word sentinel=0xdeadbeefu;
    struct Case {
        Fn fn;
        Word a,b,c;
        Word flags,result;
    };
    const Case cases[]={
        {Fn::Shl,0x000f,0x0001,0,0,0xdead8000u},
        {Fn::Shr,0x0001,0x8000,0,0,0xdead4000u},
        {Fn::Sar,0x000f,0x8000,0,0,0xdeadffffu},
        {Fn::Shl,0x00030000,0x00020000,0,(3u<<13)|Half16DestinationHigh,0x0010beefu},
        {Fn::Min3,0x3c00,0xc000,0x3800,0,0xdeadc000u},
        {Fn::Max3,0x3c00,0xc000,0x3800,0,0xdead3c00u},
        {Fn::Med3,0x3c00,0xc000,0x3800,0,0xdead3800u},
        {Fn::Min3,0x8000,0,0x3c00,0,0xdead8000u},
        {Fn::Max3,0x8000,0,0xbc00,0,0xdead0000u},
        {Fn::Med3,0x7c00,0xfc00,0x3c00,0,0xdead3c00u},
        {Fn::Min3,0x0001,0x0002,0x0003,0,0xdead0000u},
        {Fn::Min3,0x0001,0x0002,0x0003,(12u<<3),0xdead0001u},
        {Fn::Max3,0xbc00,0xc000,0xc400,(1u<<17)|Half16Clamp,0xdead3c00u},
        {Fn::Max3,0xbc00,0xc000,0xc400,Half16Clamp,0xdead0000u},
        {Fn::Max3,0x4000,0x4200,0x4400,Half16Clamp,0xdead3c00u},
        {Fn::Med3,0x3c000000,0xbc000000,0x38000000,(7u<<13)|Half16DestinationHigh,0x3800beefu},
        // The new functions preserve the unselected destination half.
        {Fn::Add,0x3c00,0x4000,0,0,0xdead4200u},
        {Fn::Sub,0x4000,0x3800,0,0,0xdead3e00u},
        {Fn::SubReverse,0x4000,0x3800,0,0,0xdeadbe00u},
        {Fn::Mul,0x4000,0x4200,0,0,0xdead4600u},
        {Fn::Min,0x8000,0,0,0,0xdead8000u},
        {Fn::Max,0x8000,0,0,0,0xdead0000u},
        {Fn::Add,0xbc000000,0x38000000,0,
                 (3u<<13)|(1u<<17)|Half16DestinationHigh,0x3e00beefu},
        {Fn::Sub,0x3c00,0x4000,0,(1u<<21)|Half16Clamp,0xdead3c00u},
        {Fn::Mul,0xbc00,0x3c00,0,Half16Clamp,0xdead0000u},
        {Fn::Ldexp,0x3c00,2,0,0,0xdead4400u},
        {Fn::Ldexp,0x3c00,0xfffe,0,0,0xdead3400u},
        {Fn::Ldexp,0x3c000000,0xfffe0000,0,(3u<<13)|Half16DestinationHigh,0x3400beefu},
        {Fn::Ldexp,0x0001,10,0,(12u<<3),0xdead0400u},
        {Fn::Ldexp,0x0001,10,0,0,0xdead0000u},
        {Fn::Ldexp,0x8001,10,0,0,0xdead8000u},
        {Fn::Ldexp,0x0400,0xffff,0,(12u<<3),0xdead0200u},
        {Fn::Ldexp,0x0400,0xffff,0,(4u<<3),0xdead0000u},
        {Fn::Ldexp,0x3c00,0x8000,0,(13u<<3),0xdead0001u},
        {Fn::Ldexp,0xbc00,0x8000,0,(14u<<3),0xdead8001u},
        {Fn::Ldexp,0x3c00,0x7fff,0,0,0xdead7c00u},
        {Fn::Ldexp,0xbc00,0x7fff,0,(1u<<3),0xdeadfbffu},
        {Fn::Ldexp,0x7c00,0x8000,0,0,0xdead7c00u},
        {Fn::Mad,0x4000,0x4200,0x3c00,0,0xdead4700u},
        {Fn::Mad,0x4000,0x4200,0x4600,(1u<<22),0xdead0000u},
        {Fn::AddU,0xffff,2,0,0,0xdead0001u},
        {Fn::AddU,0xffff,2,0,Half16Clamp,0xdeadffffu},
        {Fn::AddS,0x7fff,2,0,0,0xdead8001u},
        {Fn::AddS,0x7fff,2,0,Half16Clamp,0xdead7fffu},
        {Fn::SubS,0x8000,1,0,0,0xdead7fffu},
        {Fn::SubS,0x8000,1,0,Half16Clamp,0xdead8000u},
        {Fn::MadS,0xfffe,3,1,0,0xdeadfffbu},
        {Fn::MadS,0x8000,2,0,Half16Clamp,0xdead8000u},
        {Fn::MadS,0x7fff0000,0x00020000,0x00010000,
                  (7u<<13)|Half16DestinationHigh|Half16Clamp,0x7fffbeefu},
    };
    unsigned checks=0;
    for (const auto& test:cases) {
        for (Word n:{1u,33u,64u,65u}) {
            WorkgroupState group(n,0);
            for(auto& wave:group.Waves()) {
                wave.exec &= LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
                for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                    wave.SetVector(0,lane,sentinel);
                    if(wave.exec&LaneBit(lane)) {
                        wave.SetVector(1,lane,test.a);
                        wave.SetVector(2,lane,test.b);
                        wave.SetVector(3,lane,test.c);
                    }
                }
            }
            const bool ternary=Half16Ternary(test.fn);
            const Word flags=Half16FunctionBits(test.fn)|test.flags|(Word(K::Vector)<<7)|
                             (Word(K::Vector)<<9)|(ternary?Word(K::Vector)<<11:0);
            const Instruction code[]={
                {Op::Half16Alu,0,1,2,Mask{flags}|(Mask{ternary?3u:0u}<<32)},
                {Op::Halt}};
            checks+=Compare(device,vm,n,code,group,budgets,Status::Halted);
            for(const auto& wave:group.Waves())
                for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane))
                    assert(wave.vgpr[0][lane]==((wave.exec&LaneBit(lane))?test.result:sentinel));
        }
    }
    // Aliasing the destination with one source must read its old value.
    WorkgroupState alias(64,0);
    auto& aw=alias.Waves()[0];
    for(Word lane=0;lane<Width;++lane) {
        aw.SetVector(0,lane,0xabcd8000u);
        aw.SetVector(1,lane,15);
    }
    const Instruction alias_code[]={
        {Op::Half16Alu,0,1,0,Word(Fn::Sar)|(Word(K::Vector)<<7)|(Word(K::Vector)<<9)},
        {Op::Halt}};
    checks+=Compare(device,vm,64,alias_code,alias,budgets,Status::Halted);
    for(Word lane=0;lane<Width;++lane)assert(aw.vgpr[0][lane]==0xabcdffffu);
    // Late NaN detection must not modify earlier lanes.
    WorkgroupState failed(64,0);
    for(Word lane=0;lane<Width;++lane) {
        auto& wave=failed.Waves()[0];
        wave.SetVector(0,lane,sentinel);
        wave.SetVector(1,lane,lane==63?0x7e00u:0x3c00u);
        wave.SetVector(2,lane,0x3800u);
        wave.SetVector(3,lane,0xbc00u);
    }
    const Instruction fault[]={
        {Op::Half16Alu,0,1,2,Mask{Word(Fn::Med3)|(Word(K::Vector)<<7)|
            (Word(K::Vector)<<9)|(Word(K::Vector)<<11)}|(Mask{3}<<32)}, {Op::Halt}};
    checks+=Compare(device,vm,64,fault,failed,budgets,Status::UndefinedInput);
    for(Word lane=0;lane<Width;++lane)assert(failed.Waves()[0].vgpr[0][lane]==sentinel);
    // Validate scalar and literal operand kinds, invalid third-source
    // flags, and late-lane rejection before any destination is changed.
    for (Word scenario=0;scenario<10;++scenario) {
        WorkgroupState group(65,0);
        for (auto& wave:group.Waves()) {
            wave.exec &= LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
            wave.SetScalar(5,0x40000000u);
            for (Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane)) {
                wave.SetVector(0,lane,sentinel);
                if(wave.exec&LaneBit(lane)) {
                    wave.SetVector(1,lane,0x3c00u);
                    wave.SetVector(2,lane,0x3800u);
                    wave.SetVector(3,lane,0xbc00u);
                    if(lane==63 && scenario==5)wave.SetVector(1,lane,0x7e00u);
                    if(lane==63 && scenario==6)wave.SetVector(1,lane,0x7c00u);
                    if(lane==63 && scenario==6)wave.SetVector(2,lane,0xfc00u);
                    if(lane==63 && scenario==7)wave.vector_defined[2]&=~LaneBit(lane);
                }
            }
        }
        Word fn=Half16FunctionBits(Fn::Add), a=1,b=2,third=0;
        Word flags=(Word(K::Vector)<<7)|(Word(K::Vector)<<9);
        Status status=Status::Halted;
        Word expected=0xdead3e00u;
        if(scenario==0) {
            a=5;
            flags=(Word(K::Scalar)<<7)|(Word(K::Vector)<<9)|(1u<<13);
            expected=0xdead4100u;
        } else if(scenario==1) {
            a=0x40000000u;
            flags=(Word(K::Immediate)<<7)|(Word(K::Vector)<<9)|(1u<<13)|Half16DestinationHigh;
            expected=0x4100beefu;
        } else if(scenario==2) {
            fn=Half16FunctionBits(Fn::Ldexp);
            b=0xffffu; flags=Word(K::Vector)<<7;
            expected=0xdead3800u;
        } else if(scenario==3) {
            fn=Half16FunctionBits(Fn::AddS);
            a=0x7fffu;b=1;flags=Half16Clamp;
            expected=0xdead7fffu;
        } else if(scenario==4) {
            fn=Half16FunctionBits(Fn::MadS);
            a=0xffffu;b=2;third=3;flags=0;
            expected=0xdead0001u;
        } else if(scenario>=5&&scenario<=7) {
            status=Status::UndefinedInput;
        } else if(scenario==8) {
            third=3;status=Status::InvalidProgram;
        } else {
            fn=Half16FunctionBits(Fn::Ldexp);
            flags|=1u<<18;status=Status::InvalidProgram;
        }
        const Instruction code[]={
            {Op::Half16Alu,0,a,b,Mask{fn|flags}|(Mask{third}<<32)},{Op::Halt}};
        checks+=Compare(device,vm,65,code,group,budgets,status);
        for(const auto& wave:group.Waves())
            for(Word lane=0;lane<Width;++lane)if(wave.valid&LaneBit(lane))
                assert(wave.vgpr[0][lane]==(status==Status::Halted&&(wave.exec&LaneBit(lane))?
                    expected:sentinel));
    }
    return checks;
}

static unsigned TestPackedIntegerAndDivision(Device& device, Vulkan::VirtualWaveReference& vm) {
    using P = PackedInteger16;
    using K = OperandKind;
    constexpr Word budgets[] = {1,3,16};
    constexpr Mask active = LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
    constexpr Word sentinel=0xbad0bad0u;
    struct PackedCase {
        P fn;
        Word a,b,c,result;
        bool clamp;
    };
    constexpr PackedCase cases[] = {
        {P::MadS,0xfffe0002u,0x00030004u,0x00010001u,0xfffb0009u,false},
        {P::MulU,0xffff0004u,0x00020003u,0,0xfffe000cu,false},
        {P::AddS,0x7fff8000u,0x0001ffffu,0,0x80007fffu,false},
        {P::AddS,0x7fff8000u,0x0001ffffu,0,0x7fff8000u,true},
        {P::SubS,0x80007fffu,0x0001ffffu,0,0x80007fffu,true},
        {P::Shl,0x0010000fu,0x12340001u,0,0x12348000u,false},
        {P::Shr,0x000f0001u,0x8000ffffu,0,0x00017fffu,false},
        {P::Sar,0x000f0001u,0x8000fffeu,0,0xffffffffu,false},
        {P::MaxS,0xffff8000u,0x00017fffu,0,0x00017fffu,false},
        {P::MinS,0xffff8000u,0x00017fffu,0,0xffff8000u,false},
        {P::MadU,0xffff0002u,0x00020003u,0x00010004u,0xffff000au,true},
        {P::AddU,0xffff0002u,0x00010003u,0,0xffff0005u,true},
        {P::SubU,0x00010000u,0x00000001u,0,0x0001ffffu,false},
        {P::MaxU,0xffff0002u,0x00010003u,0,0xffff0003u,false},
        {P::MinU,0xffff0002u,0x00010003u,0,0x00010002u,false},
    };
    unsigned checks=0;
    for(const auto& test:cases) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=active;
        const bool ternary=PackedIntegerTernary(test.fn);
        const Word flags=Word(test.fn)|(Word(K::Vector)<<4)|(Word(K::Vector)<<6)|
            (ternary?(Word(K::Vector)<<8)|(7u<<13):(3u<<13))|
            (Word(test.clamp)<<16);
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,(active&LaneBit(lane))?test.a:sentinel);
            if(active&LaneBit(lane)) {
                wave.SetVector(1,lane,test.b);
                if(ternary) wave.SetVector(2,lane,test.c);
            }
        }
        const Instruction code[]={
            {Op::PackedInteger16Alu,0,0,1,Mask{flags}|(Mask{ternary?2u:0u}<<32)},
            {Op::Halt}
        };
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        for(Word lane=0;lane<64;++lane)
            assert(wave.vgpr[0][lane]==((active&LaneBit(lane))?test.result:sentinel));
    }
    // Cross-half selection and scalar broadcast use independent source selectors.
    for(bool invalid:{false,true}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=active;
        wave.SetScalar(3,0x00050007u);
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,sentinel);
            if(active&LaneBit(lane))
                wave.SetVector(1,lane,invalid&&lane==63?0x00010001u:0x00100020u);
        }
        const Word flags=Word(P::SubU)|(Word(K::Vector)<<4)|(Word(K::Scalar)<<6)|
                         (1u<<10)|(1u<<14)|(1u<<16);
        const Instruction code[]={{Op::PackedInteger16Alu,0,1,3,flags},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,
                        invalid?Status::UndefinedInput:Status::Halted);
        for(Word lane=0;lane<64;++lane)
            assert(wave.vgpr[0][lane]==(!invalid&&(active&LaneBit(lane))?0x001b0009u:sentinel));
    }
    // Upper product words must ignore the top eight source bits and preserve
    // signed extension of bit 23, including negative products.
    for(bool sign:{false,true}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=active;
        const Word a=0xafffffffu,b=0xbbffffffu;
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,sentinel);
            if(active&LaneBit(lane)) {
                wave.SetVector(1,lane,a);
                wave.SetVector(2,lane,b);
            }
        }
        const auto fn=sign?AluFunction::MulHigh24S:AluFunction::MulHigh24U;
        const Instruction code[]={
            {Op::VectorAlu,0,1,2,AluControl(fn,K::Vector,K::Vector)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        for(Word lane=0;lane<64;++lane)
            assert(wave.vgpr[0][lane]==((active&LaneBit(lane))?(sign?0u:65535u):sentinel));
    }
    for(auto fn:{TernaryFunction::Sad8,TernaryFunction::Sad16}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=active;
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,sentinel);
            if(active&LaneBit(lane)) {
                wave.SetVector(1,lane,0x00ff807fu);
                wave.SetVector(2,lane,0xff000180u);
            }
        }
        const Word expected=fn==TernaryFunction::Sad8?638u:97536u;
        const Instruction code[]={
            {Op::VectorTernary,0,1,2,TernaryControl(fn,K::Vector,K::Vector,K::Immediate,0)},
            {Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        for(Word lane=0;lane<64;++lane)
            assert(wave.vgpr[0][lane]==((active&LaneBit(lane))?expected:sentinel));
    }
    using D=Float32::DivisionFunction;
    struct DivisionCase {
        D fn;
        Word a,b,c,result;
    };
    constexpr DivisionCase divs[]={
        {D::Scale,0x3f800000u,0x3f800000u,0x40000000u,0x3f800000u},
        {D::Fmas,0x3f800000u,0x40000000u,0x3f800000u,0x40400000u},
        {D::Fixup,0x3f000000u,0xc0000000u,0x3f800000u,0xbf000000u},
        {D::Fixup,0,0x80000000u,0x3f800000u,0xff800000u},
    };
    for(const auto& test:divs) {
        for(bool invalid:{false,true}) {
            WorkgroupState group(64,0);
            auto& wave=group.Waves()[0];
            wave.exec=active;
            wave.vcc=0;
            wave.vcc_defined=3;
            for(Word lane=0;lane<64;++lane) {
                wave.SetVector(0,lane,sentinel);
                if(active&LaneBit(lane)) {
                    wave.SetVector(1,lane,invalid&&lane==63?0x7fc00000u:test.a);
                    wave.SetVector(2,lane,test.b);
                    wave.SetVector(3,lane,test.c);
                }
            }
            const Word flags=42u|(12u<<6)|(Word(test.fn)<<10);
            const Instruction code[]={
                {Op::Float32Divide,0,1,2,Mask{3}|(Mask{flags}<<32)},{Op::Halt}};
            checks+=Compare(device,vm,64,code,group,budgets,
                            invalid?Status::UndefinedInput:Status::Halted);
            for(Word lane=0;lane<64;++lane)
                assert(wave.vgpr[0][lane]==(!invalid&&(active&LaneBit(lane))?test.result:sentinel));
        }
    }
    using F=Float32::Function;
    for(auto fn:{F::Reciprocal,F::Sqrt,F::ReciprocalSqrt}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=active;
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,sentinel);
            if(active&LaneBit(lane))wave.SetVector(1,lane,0x40800000u);
        }
        const Word result=fn==F::Reciprocal?0x3e800000u:fn==F::Sqrt?0x40000000u:0x3f000000u;
        const Instruction code[]={
            {Op::FloatAlu,0,1,0,Word(fn)|(Word(K::Vector)<<8)|(12u<<12)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        for(Word lane=0;lane<64;++lane)
            assert(wave.vgpr[0][lane]==((active&LaneBit(lane))?result:sentinel));
    }
    return checks;
}

static void TestIntegerMerger(Device& device,Vulkan::VirtualFragmentMerger& gpu) {
    namespace F=Shader::Fragment;
    using C=F::ColorFormat;
    F::MergerState state;
    constexpr C formats[]={C::Uint8,C::Sint8,C::Uint16,C::Sint16,C::Uint32,C::Sint32};
    for(Word t=0;t<6;++t) {
        state.targets[t].format=formats[t];
        state.targets[t].write_mask=13;
    }
    std::vector<F::SampleState> initial(129);
    std::vector<F::OrderedSampleEvent> events;
    for(Word i=0;i<initial.size();++i) {
        F::ShaderResult result;
        result.integer_targets=63;
        for(Word t=0;t<6;++t) {
            result.written[t]=15;
            initial[i].colors[t]={0,1,2,3};
            const Word mask=F::ColorComponentMask(formats[t],0);
            const Word value=t%2?0xffffffffu:mask;
            result.integer_colors[t]={value,0,1,2};
        }
        result.integer_colors[4][2]=0x7fc00001u;
        result.integer_colors[5][2]=0x80000000u;
        events.push_back({i,i,{0.5f,i%5!=0,true},result});
    }
    auto expected=initial,actual=initial;
    const auto ref=F::MergeLateBatch(state,expected,events);
    const auto got=MergeGpu(device,gpu,state,actual,events);
    assert(ref.status==F::MergeStatus::Success&&got.status==ref.status&&got.passed==ref.passed);
    for(Word i=0;i<actual.size();++i)assert(actual[i].colors==expected[i].colors);
    events.back().shader.integer_colors[3][3]=32768;
    events.back().input.covered=true;
    actual=initial;
    const auto failed=MergeGpu(device,gpu,state,actual,events);
    assert(failed.status==F::MergeStatus::InvalidExport);
    for(Word i=0;i<actual.size();++i)assert(actual[i].colors==initial[i].colors);
}

// Every workgroup has private scalar/vector/LDS state but shares a single
// immutable image snapshot table. Verify both complete and faulted batches.
static void TestParallelReadOnlyResources(Device& device, Vulkan::VirtualWaveReference& vm) {
    constexpr Word groups = 6, invocations = 65;
    const Instruction code[] = {
        {Op::ImageLoad2D, 4, 0, 0, 1}, {Op::Halt}};
    const Word storage[] = {2, 1, 10, 0, 0, 1, 20, 0, 0, 1,
                            2, 1, 30, 0, 0, 1, 40, 0, 0, 1};
    std::vector<Gpu::RawBinding> bindings{
        {{1,2,3,4},0,10,0,ResourceKind::ImageLow},
        {{5,6,7,8},0,10,4,ResourceKind::ImageHigh},
        {{9,10,11,12},10,10,0,ResourceKind::ImageLow},
        {{13,14,15,16},10,10,4,ResourceKind::ImageHigh}};
    const Word stride = Gpu::GroupWords(invocations, 0);
    for (bool fault : {false, true}) {
        std::vector<Word> initial;
        for (Word g = 0; g < groups; ++g) {
            WorkgroupState group(invocations, 0);
            for (Word w = 0; w < group.Waves().size(); ++w) {
                auto& wave = group.Waves()[w];
                for (Word k = 0; k < 8; ++k)
                    wave.SetScalar(k, k + 1 + 8 * (g % 2));
                if (fault && g == 3 && w == 1)
                    wave.SetScalar(7, 99);
                for (Word lane = 0; lane < Width; ++lane) {
                    if (!(wave.valid & LaneBit(lane)))
                        continue;
                    wave.SetVector(0, lane, (lane + g) % 2);
                    wave.SetVector(1, lane, 0);
                }
            }
            auto packed = Gpu::PackWorkgroup(invocations, group, Status::Advanced);
            assert(packed.size() == stride);
            initial.insert(initial.end(), packed.begin(), packed.end());
        }
        assert(Gpu::AppendRawBuffers(initial, bindings, storage));
        Buffer program(device, Gpu::PackProgram(code)), state(device, initial);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        device.Execute(vm, {Gpu::AbiVersion, groups, invocations, 0, std::size(code),
                            16, std::size(storage), Gpu::ParallelReadOnlyGroups,
                            static_cast<Word>(bindings.size()), 0, Word(fault)});
        const std::span<const Word> output{state.mapped, initial.size()};
        assert(std::equal(initial.begin() + groups * stride, initial.end(),
                          output.begin() + groups * stride));
        for (Word g = 0; g < groups; ++g) {
            auto group = output.subspan(g * stride, stride);
            if (fault && g == 3) {
                assert(group[0] == Word(Status::ResourceUnavailable));
                const auto wave = Gpu::ResourceFaultWave(group, invocations);
                assert(!wave.empty() && wave[Gpu::Sgpr + 7] == 99);
                continue;
            }
            assert(group[0] == Word(Status::Halted));
            for (Word lane = 0; lane < invocations; ++lane) {
                const Word offset = Gpu::HeaderWords + lane / Width * Gpu::WaveWords;
                const Word expected = 10 + (g % 2) * 20 + ((lane + g) % 2) * 10;
                assert(group[offset + Gpu::Vgpr + 4 * Width + lane % Width] == expected);
            }
        }
    }
}

int main(int argc, char** argv) {
    const bool dedicated_draw_kernel = argc == 13;
    const int attachment_argc = dedicated_draw_kernel ? 12 : argc;
    assert((attachment_argc >= 4 && attachment_argc <= 6) || attachment_argc == 8 ||
           attachment_argc == 10 || attachment_argc == 12);
    const auto spirv = ReadSpirv(argv[1]);
    const auto raster_spirv = ReadSpirv(argv[2]);
    const auto merger_spirv = ReadSpirv(argv[3]);
    Device device;
    if (attachment_argc >= 5)
        TestAttachmentSamples(device, ReadSpirv(argv[4]), false);
    if (attachment_argc == 6)
        TestAttachmentSamples(device, ReadSpirv(argv[5]), true);
    if (attachment_argc >= 8)
        TestAttachmentSamples(device, ReadSpirv(argv[5]), true, ReadSpirv(argv[6]), ReadSpirv(argv[7]));
    if (attachment_argc >= 10)
        TestStencilWriteback(device, ReadSpirv(argv[8]), ReadSpirv(argv[5]), ReadSpirv(argv[6]),
                             ReadSpirv(argv[9]), ReadSpirv(argv[7]));
    if (attachment_argc == 12) {
        TestAttachmentSamples(device, ReadSpirv(argv[10]), true, ReadSpirv(argv[6]),
                              ReadSpirv(argv[11]), true);
        TestStencilWriteback(device, ReadSpirv(argv[8]), ReadSpirv(argv[10]), ReadSpirv(argv[6]),
                             ReadSpirv(argv[9]), ReadSpirv(argv[11]), true);
    }
    Vulkan::VirtualWaveReference vm;
    Check(vm.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits, spirv));
    TestParallelReadOnlyResources(device, vm);
    Vulkan::VirtualFragmentRaster raster;
    Check(raster.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits, raster_spirv));
    TestRaster(device, raster);
    Vulkan::VirtualFragmentMerger gpu_merger;
    Check(gpu_merger.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits, merger_spirv));
    TestMerger(device, gpu_merger);
    TestEqaaMerger(device, gpu_merger);
    TestIntegerMerger(device, gpu_merger);
    TestImageWrites(device, vm);
    TestFormattedBufferStores(device, vm);
    TestBoundedImageAtomics(device, vm);
    unsigned checks = TestIndependentImageViews(device, vm);
    checks += TestGraphicsImageOrderingTrace(device, vm);
    checks += TestSampledImageFootprints(device, vm);
    checks += TestImmutableDrawReadPolicy(device, vm);
    checks += TestStorageImageDimensions(device, vm);
    checks += TestCoherentImageAliases(device, vm);
    checks += TestFormattedStorageImageWrites(device, vm);
    checks += TestRaw32ImageReinterpretation(device, vm);
    checks += TestConvertedImageReinterpretation(device, vm);
    checks += TestConditionalImageAliasAtomicity(device, vm);
    checks += TestPackedImageTransfers(device, vm);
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
    checks += TestExtendedAlu(device, vm);
    checks += TestPackedIntegerAndDivision(device, vm);
    checks += TestSingleHalfOperations(device, vm);
    checks += TestHalfUnaryOperations(device, vm);
    checks += TestExplicitVectorMasks(device, vm);
    checks += TestWideMaskDestinations(device, vm);
    checks += TestQuadSadOperations(device, vm);
    checks += TestExtendedSfuAndPacking(device, vm);
    checks += TestMixedFloatOperations(device, vm);
    checks += TestFloatAtomicMemory(device, vm);
    checks += TestGuestPcOperations(device, vm);
    checks += TestGdsWaveCounters(device, vm);
    checks += TestOrderedGdsCount(device, vm);
    checks += TestPairedGdsTransactions(device, vm);
    checks += TestExtendedGdsTransfers(device, vm);
    checks += TestGdsConditionalExchange128(device, vm);
    checks += TestLdsSourceTwo(device, vm);
    checks += TestLdsConditionalExchange128(device, vm);
    checks += TestGdsSourceTwo(device, vm);
    checks += TestPackedSourceTwo(device, vm);
    checks += TestGraphicsGdsOwnership(device, vm);
    checks += TestGraphicsGdsWavePhase(device, vm);
    checks += TestGraphicsBufferOrderingTrace(device, vm);
    checks += TestDrawAtomicLaneArbitration(device, vm);
    checks += TestGlobalWaveSynchronization(device, vm);
    checks += TestGwsCheckpointReplay(device, vm);
    checks += TestGraphicsSynchronizedBatch(device, vm);
    checks += TestOrderedGdsGraphicsParticipants(device, vm);
    checks += TestSynchronizedSharedVmem(device, vm);
    checks += TestSynchronizedIndependentVmem(device, vm);
    checks += TestSynchronizedLogicalWaveOwnership(device, vm);
    checks += TestSynchronizedDistinctPrograms(device, vm);
    checks += TestCertifiedGraphicsVmemFences(device, vm);
    checks += TestGwsGdsDispatchFences(device, vm);
    checks += TestGwsFenceRetirement(device, vm);
    checks += TestPartialGwsGroupFences(device, vm);
    checks += TestScopedGwsHandoffs(device, vm);
    checks += TestCertifiedGwsSemaphoreHandoffs(device, vm);
    checks += TestPhysicalGwsPartitions(device, vm);
    checks += TestGdsSourceTwoSynchronization(device, vm);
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
    // Real raw resource data: compare the complete state and staged writes.
    for (Word n : {32u, 64u, 65u, 128u}) {
        const Instruction memory[] = {
            {Op::BufferRead32, 1, 0, 0, 4096}, {Op::VImm, 2, 0, 0, 3},
            {Op::VAddCarry, 1, 1, 2}, {Op::VShiftLeft, 3, 0, 0, 2},
            {Op::BufferWrite32, 1, 0, 0, 4096}, {Op::Halt},
        };
        WorkgroupState group(n, 0);
        std::vector<Word> contents(n, 0xffffffffu);
        RawBufferView resource{{0, 4u << 16, n, 0}, contents};
        for (Word w = 0; w < group.Waves().size(); ++w) {
            auto& wave = group.Waves()[w];
            for (Word i = 0; i < 4; ++i) wave.SetScalar(i, resource.descriptor[i]);
            for (Word lane = 0; lane < 64 && w * 64 + lane < n; ++lane)
                wave.SetVector(0, lane, w * 64 + lane);
        }
        auto initial = Gpu::PackWorkgroup(n, group, Status::Advanced);
        assert(Gpu::AppendRawBuffer(initial, resource));
        Buffer program(device, Gpu::PackProgram(memory)), state(device, initial);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        const auto status = group.Run(memory, 64, &resource);
        assert(status == Status::Halted);
        device.Execute(vm, {Gpu::AbiVersion, 1, n, 0, std::size(memory), 64, n});
        auto expected = Gpu::PackWorkgroup(n, group, status);
        assert(Gpu::AppendRawBuffer(expected, resource));
        assert(std::equal(expected.begin(), expected.end(), state.mapped));
        assert(std::ranges::all_of(contents, [](Word v) { return v == 2; }));
        ++checks;
    }
    // Multiple independent group states share one real resource, ordered
    // across dispatches, with group IDs supplied by the guest prologue.
    {
        constexpr Word n = 64, groups = 3;
        const Instruction memory[] = {
            {Op::VMove, 3, 4, 1}, {Op::VAddCarry, 0, 0, 3},
            {Op::BufferRead32, 1, 0, 0, 4096}, {Op::VImm, 2, 0, 0, 1},
            {Op::VAddCarry, 1, 1, 2}, {Op::BufferWrite32, 1, 0, 0, 4096}, {Op::Halt},
        };
        std::vector<Word> data(groups * n + 2, 7);
        RawBufferView resource{{0, 4u << 16, static_cast<Word>(data.size()), 0}, data};
        std::vector<WorkgroupState> cpu;
        std::vector<Word> initial;
        for (Word g = 0; g < groups; ++g) {
            auto group = PrepareCompute({{n, 1, 1}, {g, 0, 0}, 1, 0, resource.descriptor});
            assert(group);
            assert(group->Waves()[0].sgpr[4] == g);
            const auto packed = Gpu::PackWorkgroup(n, *group, Status::Advanced);
            initial.insert(initial.end(), packed.begin(), packed.end());
            cpu.push_back(std::move(*group));
        }
        assert(Gpu::AppendRawBuffer(initial, resource));
        Buffer program(device, Gpu::PackProgram(memory)), state(device, initial);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        std::vector<Word> expected;
        for (Word g = 0; g < groups; ++g) {
            assert(cpu[g].Run(memory, 64, &resource) == Status::Halted);
            const auto packed = Gpu::PackWorkgroup(n, cpu[g], Status::Halted);
            expected.insert(expected.end(), packed.begin(), packed.end());
            device.Execute(vm, {Gpu::AbiVersion, groups, n, 0, std::size(memory), 64,
                                static_cast<Word>(data.size()), g});
        }
        assert(Gpu::AppendRawBuffer(expected, resource));
        assert(std::equal(expected.begin(), expected.end(), state.mapped));
        assert(data[0] == 8 && data[1] == 9 && data[2] == 10 && data[63] == 10 &&
               data[64] == 9 && data[65] == 8 && data[66] == 7);
        ++checks;
    }
    // Broad scalar/vector ALU and mask semantics, including carry and SCC.
    {
        using K = OperandKind;
        using A = AluFunction;
        const Instruction alu[] = {
            {Op::ScalarAlu, 0, 0xffffffffu, 1, AluControl(A::AddU,K::Immediate,K::Immediate)},
            {Op::ScalarAlu, 1, 0, 0, AluControl(A::AddC,K::Scalar,K::Immediate)},
            {Op::LaneId, 0},
            {Op::VectorCompare, 0, 0, 32, CompareControl(1,false,false,K::Vector,K::Immediate)},
            {Op::MaskAlu, 4, 128, 130, static_cast<Mask>(MaskFunction::SaveAnd)},
            {Op::VectorAlu, 1, 0, 3, AluControl(A::Shl,K::Vector,K::Immediate)},
            {Op::RestoreExec, 0, 4},
            {Op::MaskAlu, 128, 129, 130, static_cast<Mask>(MaskFunction::Wqm)},
            {Op::VectorCompare, 0, 0, 63, CompareControl(2,false,true,K::Vector,K::Immediate)},
            {Op::MaskAlu, 129, 129, 130, static_cast<Mask>(MaskFunction::Wqm)},
            {Op::VImm, 2, 0, 0, 7}, {Op::RestoreExec, 0, 4},
            {Op::ScalarCompare, 0, 1, 1, CompareControl(2,false,false,K::Scalar,K::Immediate)},
            {Op::Halt},
        };
        WorkgroupState group(64,0);
        checks += Compare(device, vm, 64, alu, group, budgets, Status::Halted);
        const auto& wave = group.Waves()[0];
        assert(wave.sgpr[0] == 0 && wave.sgpr[1] == 1 && wave.scc);
        assert(wave.vector_defined[1] == 0xffffffffu && wave.vgpr[1][31] == 248);
        assert(wave.vector_defined[2] == 0xf000000000000000ull);
        assert(wave.exec == ~Mask{0});
    }
    // Bit operations, inactive lanes and signed leading-bit edge cases.
    {
        using K = OperandKind;
        using A = AluFunction;
        const Instruction bits[] = {
            {Op::SetExec, 0, 0, 0, 0x8000000100000005ull},
            {Op::VectorAlu, 1, 0, 0, AluControl(A::ReverseBits, K::Vector, K::Immediate)},
            {Op::VectorAlu, 2, 0, 0, AluControl(A::Flbit, K::Vector, K::Immediate)},
            {Op::VectorAlu, 3, 0, 0, AluControl(A::SignedFlbit, K::Vector, K::Immediate)},
            {Op::VectorAlu, 4, 0, 0xffffffffu, AluControl(A::PopAdd, K::Vector, K::Immediate)},
            {Op::Halt},
        };
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.SetVector(0, 0, 0u);
        wave.SetVector(0, 2, 0x12345678u);
        wave.SetVector(0, 32, 0xffffffffu);
        wave.SetVector(0, 63, 0x80000001u);
        wave.SetVector(1, 1, 123u);
        checks += Compare(device, vm, 64, bits, group, budgets, Status::Halted);
        assert(wave.vgpr[1][0] == 0 && wave.vgpr[1][32] == 0xffffffffu &&
               wave.vgpr[1][63] == 0x80000001u && wave.vgpr[1][1] == 123u);
        assert(wave.vgpr[2][0] == 0xffffffffu && wave.vgpr[2][32] == 0 &&
               wave.vgpr[2][63] == 0);
        assert(wave.vgpr[3][0] == 0xffffffffu && wave.vgpr[3][32] == 0xffffffffu &&
               wave.vgpr[3][63] == 1);
        assert(wave.vgpr[4][0] == 0xffffffffu && wave.vgpr[4][32] == 31 &&
               wave.vgpr[4][63] == 1);
        assert(wave.vgpr[1][2] == 0x1e6a2c48u && wave.vgpr[2][2] == 3 &&
               wave.vgpr[3][2] == 3 && wave.vgpr[4][2] == 12);
        assert(wave.vector_defined[4] == 0x8000000100000005ull);
    }
    // High products, 24-bit truncation, masks and logical Wave64 lane counts.
    {
        using K = OperandKind;
        using A = AluFunction;
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0x8000000180000001ull},
            {Op::VectorAlu, 1, 0xffffffffu, 2, AluControl(A::MulHighU, K::Immediate, K::Immediate)},
            {Op::VectorAlu, 2, 0xffffffffu, 2, AluControl(A::MulHighS, K::Immediate, K::Immediate)},
            {Op::VectorAlu, 3, 0x12ffffffu, 2, AluControl(A::Mul24U, K::Immediate, K::Immediate)},
            {Op::VectorAlu, 4, 0x12ffffffu, 2, AluControl(A::Mul24S, K::Immediate, K::Immediate)},
            {Op::VectorAlu, 5, 63, 31, AluControl(A::BitMask, K::Immediate, K::Immediate)},
            {Op::VectorAlu, 6, 0xffffffffu, 3, AluControl(A::MaskCountLo, K::Immediate, K::Immediate)},
            {Op::VectorAlu, 7, 0xffffffffu, 6, AluControl(A::MaskCountHi, K::Immediate, K::Vector)},
            {Op::Halt},
        };
        WorkgroupState group(64, 0);
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        const auto& wave = group.Waves()[0];
        for (unsigned lane : {0u, 31u, 32u, 63u}) {
            assert(wave.vgpr[1][lane] == 1u && wave.vgpr[2][lane] == 0xffffffffu);
            assert(wave.vgpr[3][lane] == 0x1fffffeu && wave.vgpr[4][lane] == 0xfffffffeu);
            assert(wave.vgpr[5][lane] == 0x80000000u && wave.vgpr[7][lane] == lane + 3);
        }
        assert(wave.vector_defined[7] == 0x8000000180000001ull);
    }
    {
        using A = AluFunction;
        using K = OperandKind;
        using T = TernaryFunction;
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        for (Word lane : {0u, 31u, 32u, 63u})
            wave.SetVector(0, lane, 0x80000000u);
        wave.SetVector(0, 1, 123u);
        wave.vcc = 0x12345678u;
        wave.vcc_defined = 3;
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0},
            {Op::ScalarAlu, 0, 0x80000000u, (32u << 16) | 31u,
             AluControl(A::ExtractU, K::Immediate, K::Immediate)},
            {Op::ScalarAlu, 1, 0x80000000u, (32u << 16) | 31u,
             AluControl(A::ExtractS, K::Immediate, K::Immediate)},
            {Op::ScalarAlu, 2, 0xffffffffu, 31u,
             AluControl(A::ExtractS, K::Immediate, K::Immediate)},
            {Op::SetExec, 0, 0, 0, 0x8000000180000001ull},
            {Op::VectorTernary, 1, 0, 31,
             TernaryControl(T::ExtractU, K::Vector, K::Immediate, K::Immediate, 31)},
            {Op::VectorTernary, 2, 0, 31,
             TernaryControl(T::ExtractS, K::Vector, K::Immediate, K::Immediate, 31)},
            {Op::VectorTernary, 0, 0, 0,
             TernaryControl(T::SadU, K::Vector, K::Immediate, K::Immediate, 0xffffffffu)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        assert(wave.sgpr[0] == 1u && wave.sgpr[1] == 0xffffffffu && wave.sgpr[2] == 0u);
        assert(wave.scc_defined && !wave.scc && wave.vcc == 0x12345678u);
        for (Word lane : {0u, 31u, 32u, 63u}) {
            assert(wave.vgpr[1][lane] == 1u && wave.vgpr[2][lane] == 0xffffffffu);
            assert(wave.vgpr[0][lane] == 0x7fffffffu);
        }
        assert(wave.vgpr[0][1] == 123u && wave.vector_defined[1] == wave.exec);
    }
    for (const bool scc : {false, true}) {
        using A = AluFunction;
        using K = OperandKind;
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        wave.scc = scc;
        wave.scc_defined = true;
        wave.SetScalar(0, 0x12348080u);
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0},
            {Op::ScalarAlu, 1, 0, 0, AluControl(A::SignExtend8, K::Scalar, K::Immediate)},
            {Op::ScalarAlu, 0, 0, 0, AluControl(A::SignExtend16, K::Scalar, K::Immediate)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 1, code, group, short_budget, Status::Halted);
        assert(wave.sgpr[0] == 0xffff8080u && wave.sgpr[1] == 0xffffff80u);
        assert(wave.scc_defined && wave.scc == scc && wave.exec == 0);
    }
    {
        using K = OperandKind;
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        wave.scc = true;
        wave.scc_defined = true;
        wave.SetScalar(0, 0xffffffe2u);
        wave.SetScalar(1, 0xffffffdeu);
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0},
            {Op::ScalarAlu, 2, 0, 1, AluControl(AluFunction::BitMask, K::Scalar, K::Scalar)},
            {Op::PairAlu, 0, 0, 1, PairBitMaskControl(K::Scalar, K::Scalar)},
            {Op::PairAlu, 4, 64, 63, PairBitMaskControl(K::Immediate, K::Immediate)},
            {Op::PairAlu, 6, 7, 63, PairBitMaskControl(K::Immediate, K::Immediate)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 1, code, group, short_budget, Status::Halted);
        assert(wave.sgpr[0] == 0xc0000000u && wave.sgpr[1] == 0xffffffffu);
        assert(wave.sgpr[2] == 0xc0000000u);
        assert(wave.sgpr[4] == 0 && wave.sgpr[5] == 0);
        assert(wave.sgpr[6] == 0 && wave.sgpr[7] == 0x80000000u);
        assert(wave.scc_defined && wave.scc && wave.exec == 0);
    }
    for (const bool scc : {false, true}) {
        using A = AluFunction;
        using K = OperandKind;
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        wave.scc = scc;
        wave.scc_defined = true;
        wave.SetScalar(0, 0xffffffffu);
        wave.SetScalar(1, 63u);
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0},
            {Op::ScalarAlu, 0, 0, 1, AluControl(A::BitClear, K::Scalar, K::Scalar)},
            {Op::ScalarAlu, 2, 0, 1, AluControl(A::BitSet, K::Scalar, K::Scalar)},
            {Op::ScalarAlu, 3, 0x80000000u, 0, AluControl(A::AbsS, K::Immediate, K::Immediate)},
            {Op::ScalarAlu, 4, 1, 4, AluControl(A::AbsDiffS, K::Immediate, K::Immediate)},
            {Op::Halt}};
        checks += Compare(device, vm, 1, code, group, short_budget, Status::Halted);
        assert(wave.sgpr[0] == 0x7fffffffu && wave.sgpr[2] == 0xffffffffu);
        assert(wave.sgpr[3] == 0x80000000u && wave.sgpr[4] == 3u);
        assert(wave.scc_defined && wave.scc && wave.exec == 0);
    }
    // Cross the physical subgroup boundary and test masked destination preservation.
    for(Word ctrl : {0xe4u,0x101u,0x111u,0x127u,0x130u,0x134u,0x138u,
                     0x13cu,0x140u,0x141u,0x142u,0x143u})
        for(bool bound:{false,true}){
            WorkgroupState group(64,0);
            auto& wave=group.Waves()[0];
            wave.exec=~Mask{0}&~LaneBit(30);
            for(Word lane=0;lane<64;++lane)wave.SetVector(0,lane,100+lane);
            const Instruction code[]={{Op::DppAlu,0,0,0,
                Mask{ctrl|(Word(bound)<<9)|(15u<<10)|(5u<<14)}},{Op::Halt}};
            checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
            for(Word lane=0;lane<64;++lane){
                Word expected=100+lane;
                if((wave.exec&LaneBit(lane))&&(5u&(1u<<((lane%16)/4)))){
                    const Word src=DppSource(ctrl,lane);
                    if(src<64&&(wave.exec&LaneBit(src)))expected=100+src;
                    else if(bound)expected=0;
                }
                assert(wave.vgpr[0][lane]==expected);
            }
        }
    for(Word sel=0;sel<7;++sel)for(Word dst_sel=0;dst_sel<7;++dst_sel)
        for(Word unused=0;unused<3;++unused){
            WorkgroupState group(64,0);
            auto& wave=group.Waves()[0];
            wave.exec=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
            for(Word lane:{0u,31u,32u,63u}){
                wave.SetVector(0,lane,0xdeadbeefu);
                wave.SetVector(1,lane,0x80ff817fu);
            }
            const Mask control=(2u<<5)|(sel<<9)|(6u<<12)|(dst_sel<<15)|(1u<<18)|(unused<<20);
            const Instruction code[]={{Op::SdwaAlu,0,1,0,control},{Op::Halt}};
            checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
            for(Word lane:{0u,31u,32u,63u})
                assert(wave.vgpr[0][lane]==SdwaWrite(0xdeadbeefu,
                    SdwaRead(0x80ff817fu,sel,true),dst_sel,unused));
        }
    for(Word f=0;f<6;++f){
        WorkgroupState group(64,0);auto& wave=group.Waves()[0];
        wave.exec=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
        const Mask input=f<2u?0xffffffffu:f==2u?0x3fc00000u:0xbff8000000000000ull;
        for(Word lane:{0u,31u,32u,63u}){
            wave.SetVector(0,lane,Word(input));wave.SetVector(1,lane,Word(input>>32));
        }
        const Instruction code[]={{Op::Float64Convert,0,0,0,
            Mask{f|(2u<<3)|(12u<<5)|(12u<<9)}},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        const auto fn=static_cast<Float64::Conversion>(f);
        const Mask expected=Float64::Convert(fn,input,12,12);
        for(Word lane:{0u,31u,32u,63u}){
            assert(wave.vgpr[0][lane]==Word(expected));
            if(Float64::WideResult(fn))assert(wave.vgpr[1][lane]==Word(expected>>32));
        }
    }
    for(Word f=0;f<3;++f){
        WorkgroupState group(64,0);auto& wave=group.Waves()[0];
        wave.exec=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
        wave.vcc=LaneBit(32)|LaneBit(63);wave.vcc_defined=3;
        constexpr Mask one=0x3ff0000000000000ull,two=0x4000000000000000ull,
                       neg=0xbff0000000000000ull;
        for(Word lane:{0u,31u,32u,63u}){
            const Mask values[]={f==0u?two:one,two,f==2u?neg:one};
            for(Word i=0;i<3;++i){
                wave.SetVector(i*2,lane,Word(values[i]));
                wave.SetVector(i*2+1,lane,Word(values[i]>>32));
            }
        }
        const Instruction code[]={{Op::Float64Divide,0,0,2,
            Mask{4u}|(Mask{7u|(12u<<3)|(f<<7)}<<32)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        for(Word lane:{0u,31u,32u,63u}){
            const Mask actual=Mask{wave.vgpr[0][lane]}|(Mask{wave.vgpr[1][lane]}<<32);
            const Mask expected=f==0u?two:f==2u?neg:
                Float64::Fma(one,two,one,12,lane>=32?64:0);
            assert(actual==expected);
        }
        if(f==0u)assert(wave.vcc==0);
    }
    for(Word f=0;f<6;++f)for(Word mode:{0u,1u,2u,3u,4u,8u,12u,15u}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
        constexpr Mask lhs[]={0x3ff0000000000000ull,0xbff8000000000000ull,
                             0x0010000000000000ull,0x7fefffffffffffffull};
        constexpr Mask rhs[]={0x3ca0000000000000ull,0x4000000000000000ull,
                             0x3fe0000000000000ull,0x4000000000000000ull};
        const Word lanes[]={0,31,32,63};
        for(Word i=0;i<4;++i){
            wave.SetVector(0,lanes[i],static_cast<Word>(lhs[i]));
            wave.SetVector(1,lanes[i],static_cast<Word>(lhs[i]>>32));
            wave.SetVector(2,lanes[i],static_cast<Word>(rhs[i]));
            wave.SetVector(3,lanes[i],static_cast<Word>(rhs[i]>>32));
        }
        const bool binary=f<=1u;
        const Instruction code[]={{Op::Float64Alu,0,0,binary?2u:0u,
            Mask{f|8u|(binary?16u:0u)|(mode<<5)}},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        for(Word i=0;i<4;++i) {
            const Mask result=Mask{wave.vgpr[0][lanes[i]]}|(Mask{wave.vgpr[1][lanes[i]]}<<32);
            assert(result==Float64::Eval(static_cast<Float64::Function>(f),lhs[i],binary?rhs[i]:0,mode));
        }
    }
    for (Word predicate : {0u,1u,2u,4u,8u,15u,17u,18u,20u,24u,31u}) {
        for (Word mode : {0u,12u}) {
            WorkgroupState group(64,0);
            auto& wave=group.Waves()[0];
            wave.exec=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
            const Mask active=wave.exec;
            const Mask lhs[]={0x8000000000000000ull,0xfff0000000000000ull,
                              0x7ff8000000000001ull,1ull};
            const Mask rhs[]={0ull,0xbff0000000000000ull,0x3ff0000000000000ull,0ull};
            const Word lanes[]={0,31,32,63};
            for(Word i=0;i<4;++i) {
                wave.SetVector(0,lanes[i],static_cast<Word>(lhs[i]));
                wave.SetVector(1,lanes[i],static_cast<Word>(lhs[i]>>32));
                wave.SetVector(2,lanes[i],static_cast<Word>(rhs[i]));
                wave.SetVector(3,lanes[i],static_cast<Word>(rhs[i]>>32));
            }
            const Instruction code[]={{Op::Float64Compare,0,0,2,
                Mask{predicate|96u|(mode<<7)}},{Op::Halt}};
            checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
            Mask expected=0;
            if(predicate&2u)expected|=LaneBit(0);
            if(predicate&1u)expected|=LaneBit(31);
            if(predicate&8u)expected|=LaneBit(32);
            if(predicate&(mode&4u?4u:2u))expected|=LaneBit(63);
            assert(wave.vcc==expected && wave.exec==((predicate&16u)?expected:active));
        }
    }
    {
        using P=PairFunction;
        using K=OperandKind;
        WorkgroupState group(1,0);
        auto& wave=group.Waves()[0];
        wave.exec=0;
        wave.scc=wave.scc_defined=true;
        wave.SetScalar(0,0xffffffffu);
        wave.SetScalar(1,0xffffffffu);
        const Instruction code[]={
            {Op::PairAlu,0,0,63,static_cast<Mask>(P::BitClear)},
            {Op::PairAlu,0,0,96,static_cast<Mask>(P::BitSet)},
            {Op::PairAlu,2,0,0,static_cast<Mask>(P::SignedFlbit)},
            {Op::ScalarAlu,3,0xfffffffeu,0,AluControl(AluFunction::SignedFlbit,K::Immediate,K::Immediate)},
            {Op::Halt}};
        checks+=Compare(device,vm,1,code,group,short_budget,Status::Halted);
        assert(wave.sgpr[0]==0xffffffffu && wave.sgpr[1]==0x7fffffffu);
        assert(wave.sgpr[2]==1u && wave.sgpr[3]==31u && wave.scc && wave.exec==0);
    }
    for (const bool wide : {false, true}) {
        for (const bool expected : {false, true}) {
            using K = OperandKind;
            WorkgroupState group(1, 0);
            auto& wave = group.Waves()[0];
            wave.SetScalar(0, 0);
            wave.SetScalar(1, 0x80000000u);
            const Instruction code[] = {
                {Op::SetExec, 0, 0, 0, 0},
                {Op::ScalarBitCompare, 0, 0, 0xffffffffu,
                 BitCompareControl(expected, wide, wide ? K::Immediate : K::Scalar, K::Immediate)},
                {Op::Halt},
            };
            checks += Compare(device, vm, 1, code, group, short_budget, Status::Halted);
            assert(wave.scc_defined && wave.scc == (expected == wide) && wave.exec == 0);
        }
    }
    {
        using A = AluFunction;
        using K = OperandKind;
        using P = PairFunction;
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.SetScalar(10, 0xffffffffu);
        wave.SetScalar(11, 0x7fffffffu);
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0},
            {Op::ScalarAlu, 0, 0, 0, AluControl(A::PopZero, K::Immediate, K::Immediate)},
            {Op::ScalarAlu, 1, 0xffffffffu, 0, AluControl(A::Ff0, K::Immediate, K::Immediate)},
            {Op::ScalarAlu, 2, 0x80000006u, 0,
             AluControl(A::ReverseBits, K::Immediate, K::Immediate)},
            {Op::PairAlu, 3, 10, 0, static_cast<Mask>(P::PopZero)},
            {Op::PairAlu, 11, 10, 0, static_cast<Mask>(P::Ff0)},
            {Op::PairAlu, 4, 131, 0, static_cast<Mask>(P::PopZero)},
            {Op::PairAlu, 5, 131, 0, static_cast<Mask>(P::Ff0)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        assert(wave.sgpr[0] == 32u && wave.sgpr[1] == 0xffffffffu && wave.sgpr[2] == 0x60000001u);
        assert(wave.sgpr[3] == 1u && wave.sgpr[11] == 63u);
        assert(wave.sgpr[4] == 0u && wave.sgpr[5] == 0xffffffffu);
        assert(wave.scc_defined && !wave.scc && wave.exec == 0);
    }
    {
        using P = PairFunction;
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.SetScalar(10, 0x80000006u);
        wave.SetScalar(11, 0x40000001u);
        wave.scc_defined = true;
        wave.scc = false;
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 1ull << 63},
            {Op::PairAlu, 10, 10, 0, static_cast<Mask>(P::ReverseBits)},
            {Op::PairAlu, 128, 10, 0, static_cast<Mask>(P::ReverseBits)},
            {Op::PairAlu, 129, 129, 0, static_cast<Mask>(P::ReverseBits)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        assert(wave.sgpr[10] == 0x80000002u && wave.sgpr[11] == 0x60000001u);
        assert(wave.vcc_defined == 3 && wave.vcc == 0x4000000180000006ull);
        assert(wave.scc_defined && !wave.scc && wave.exec == 1);
    }
    {
        using P = PairFunction;
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.SetScalar(10, 0x80000000u);
        wave.SetScalar(11, 0x80000001u);
        wave.SetScalar(12, (37u << 16) | 30u);
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0},
            {Op::PairAlu, 0, 10, 12, static_cast<Mask>(P::ExtractU) | (1u << 8)},
            {Op::PairAlu, 2, 10, 12, static_cast<Mask>(P::ExtractS) | (1u << 8)},
            {Op::PairAlu, 4, 10, 64u << 16, static_cast<Mask>(P::ExtractU)},
            {Op::PairAlu, 6, 10, (127u << 16) | 63u, static_cast<Mask>(P::ExtractS)},
            {Op::PairAlu, 10, 10, 63u, static_cast<Mask>(P::ExtractS)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        assert(wave.sgpr[0] == 6u && wave.sgpr[1] == 2u);
        assert(wave.sgpr[2] == 6u && wave.sgpr[3] == 0xfffffffeu);
        assert(wave.sgpr[4] == 0x80000000u && wave.sgpr[5] == 0x80000001u);
        assert(wave.sgpr[6] == 0xffffffffu && wave.sgpr[7] == 0xffffffffu);
        assert(wave.sgpr[10] == 0 && wave.sgpr[11] == 0 && wave.scc_defined && !wave.scc);
    }
    // All three-source integer functions and aliasing of the third source.
    {
        using K = OperandKind;
        using T = TernaryFunction;
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.SetVector(0, 0, 0xffffffffu);
        wave.SetVector(0, 63, 0xffffffffu);
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0x8000000000000001ull},
            {Op::VectorTernary, 1, 0, 2, TernaryControl(T::Mad24U, K::Vector, K::Immediate, K::Immediate, 3)},
            {Op::VectorTernary, 2, 0, 2, TernaryControl(T::Mad24S, K::Vector, K::Immediate, K::Immediate, 3)},
            {Op::VectorTernary, 3, 0xff00ff00u, 0x12345678u, TernaryControl(T::BitInsert, K::Immediate, K::Immediate, K::Immediate, 0xabcdef01u)},
            {Op::VectorTernary, 4, 0x12345678u, 0xabcdef01u, TernaryControl(T::AlignBit, K::Immediate, K::Immediate, K::Immediate, 0)},
            {Op::VectorTernary, 5, 0x12345678u, 0xabcdef01u, TernaryControl(T::AlignByte, K::Immediate, K::Immediate, K::Immediate, 1)},
            {Op::VectorTernary, 6, 0, 3, TernaryControl(T::MinU, K::Vector, K::Immediate, K::Immediate, 2)},
            {Op::VectorTernary, 7, 0, 3, TernaryControl(T::MaxU, K::Vector, K::Immediate, K::Immediate, 2)},
            {Op::VectorTernary, 8, 0, 3, TernaryControl(T::MedU, K::Vector, K::Immediate, K::Immediate, 2)},
            {Op::VectorTernary, 9, 0, 3, TernaryControl(T::MinS, K::Vector, K::Immediate, K::Immediate, 2)},
            {Op::VectorTernary, 10, 0, 3, TernaryControl(T::MaxS, K::Vector, K::Immediate, K::Immediate, 2)},
            {Op::VectorTernary, 2, 0, 3, TernaryControl(T::MedS, K::Vector, K::Immediate, K::Vector, 2)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        for (Word lane : {0u, 63u}) {
            assert(wave.vgpr[1][lane] == 0x2000001u && wave.vgpr[2][lane] == 1);
            assert(wave.vgpr[3][lane] == 0x12cd5601u && wave.vgpr[4][lane] == 0xabcdef01u);
            assert(wave.vgpr[5][lane] == 0x78abcdefu && wave.vgpr[6][lane] == 2);
            assert(wave.vgpr[7][lane] == 0xffffffffu && wave.vgpr[8][lane] == 3);
            assert(wave.vgpr[9][lane] == 0xffffffffu && wave.vgpr[10][lane] == 3);
        }
        assert(wave.vector_defined[2] == 0x8000000000000001ull);
    }
    for (bool invalid : {false, true}) {
        using K = OperandKind;
        using T = TernaryFunction;
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        for (Word lane : {0u, 63u}) {
            wave.SetVector(0, lane, lane == 0 ? 0x40000000u : 0xc0000000u);
            wave.SetVector(1, lane, 0x3f800000u);
            wave.SetVector(2, lane, invalid && lane == 63 ? 0x7fc00000u : 0x3f000000u);
            wave.SetVector(3, lane, 0x12345678u);
        }
        const Instruction code[] = {
            {Op::SetExec, 0, 0, 0, 0x8000000000000001ull},
            {Op::VectorTernary, 3, 0, 1,
             TernaryControl(T::CubeFace, K::Vector, K::Vector, K::Vector, 2)},
            {Op::VectorTernary, 4, 0, 1,
             TernaryControl(T::CubeS, K::Vector, K::Vector, K::Vector, 2)},
            {Op::VectorTernary, 5, 0, 1,
             TernaryControl(T::CubeT, K::Vector, K::Vector, K::Vector, 2)},
            {Op::VectorTernary, 0, 0, 1,
             TernaryControl(T::CubeMajor, K::Vector, K::Vector, K::Vector, 2)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets,
                          invalid ? Status::UndefinedInput : Status::Halted);
        if (invalid) {
            assert(wave.vgpr[3][0] == 0x12345678u && wave.vgpr[3][63] == 0x12345678u);
            assert(wave.vector_defined[4] == 0);
        } else {
            assert(wave.vgpr[3][0] == 0 && wave.vgpr[3][63] == 0x3f800000u);
            assert(wave.vgpr[4][0] == 0xbf000000u && wave.vgpr[4][63] == 0x3f000000u);
            assert(wave.vgpr[5][0] == 0xbf800000u && wave.vgpr[5][63] == 0xbf800000u);
            assert(wave.vgpr[0][0] == 0x40800000u && wave.vgpr[0][63] == 0xc0800000u);
            assert(wave.vector_defined[3] == 0x8000000000000001ull);
        }
    }
    // Two descriptors overlap in guest memory. A write/atomic through one
    // must be visible to reads through the other descriptor.
    {
        constexpr Word n = 64;
        std::vector<Word> storage(128, 10);
        const std::array<Word,4> a{0,4u<<16,128,0};
        const std::array<Word,4> b{4,4u<<16,127,0};
        const Gpu::RawBinding bindings[] = {{a,0,128,0},{b,1,127,4}};
        RawBufferView views[] = {{a,storage,0},{b,std::span{storage}.subspan(1),4}};
        const std::array<Word,8> ud{a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3]};
        auto group=PrepareCompute({{n,1,1},{0,0,0},0,0,ud});
        assert(group);
        const Mask atomic_add = 4096u | (static_cast<Mask>(AtomicFunction::Add)<<13) | (1u<<17);
        const Instruction memory[] = {
            {Op::VImm,1,0,0,3}, {Op::BufferAtomic32,1,0,4,atomic_add},
            {Op::BufferRead32,2,0,0,4096}, {Op::Halt},
        };
        auto initial=Gpu::PackWorkgroup(n,*group,Status::Advanced);
        assert(Gpu::AppendRawBuffers(initial,bindings,storage));
        Buffer program(device,Gpu::PackProgram(memory)), state(device,initial);
        assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
        assert(group->Run(memory, 32, std::span{views})==Status::Halted);
        device.Execute(vm,{Gpu::AbiVersion,1,n,0,std::size(memory),32,128,0,2});
        auto expected=Gpu::PackWorkgroup(n,*group,Status::Halted);
        assert(Gpu::AppendRawBuffers(expected,bindings,storage));
        assert(std::equal(expected.begin(),expected.end(),state.mapped));
        assert(storage[0]==10 && storage[1]==13 && storage[64]==13 && storage[65]==10);
        assert(group->Waves()[0].vgpr[2][0]==10 && group->Waves()[0].vgpr[2][63]==13);
        ++checks;
    }
    // Integer atomic semantics, including bounded increment/decrement.
    for (Word fn=0;fn<=12;++fn) {
        WorkgroupState group(64,0);
        std::vector<Word> storage(1,3);
        RawBufferView view{{0,4u<<16,1,0},storage};
        auto& wave=group.Waves()[0];
        for (Word i=0;i<4;++i) wave.SetScalar(i,view.descriptor[i]);
        wave.exec=LaneBit(0)|LaneBit(63);
        for (Word lane:{0u,63u}) {
            wave.SetVector(0,lane,0); wave.SetVector(1,lane,5); wave.SetVector(2,lane,3);
        }
        const Instruction code[]={{Op::BufferAtomic32,1,0,0,4096u|(Mask{fn}<<13)|(1u<<17)},
                                  {Op::Halt}};
        auto initial=Gpu::PackWorkgroup(64,group,Status::Advanced);
        assert(Gpu::AppendRawBuffer(initial,view));
        Buffer program(device,Gpu::PackProgram(code)), state(device,initial);
        assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
        assert(group.Run(code,10,&view)==Status::Halted);
        device.Execute(vm,{Gpu::AbiVersion,1,64,0,std::size(code),10,1});
        auto expected=Gpu::PackWorkgroup(64,group,Status::Halted);
        assert(Gpu::AppendRawBuffer(expected,view));
        const auto mismatch = std::mismatch(expected.begin(), expected.end(), state.mapped);
        if (mismatch.first != expected.end()) {
            std::cerr << "Buffer atomic function " << fn << ", state word "
                      << (mismatch.first - expected.begin()) << ", expected " << *mismatch.first
                      << ", actual " << *mismatch.second << '\n';
            std::abort();
        }
        ++checks;
    }
    // Full-width scalar shifts at every boundary, and immediate lane operations.
    for (Word shift : {0u,1u,15u,31u,32u,33u,63u,64u,127u}) {
        const auto pair_control = [](PairFunction f) { return static_cast<Mask>(f); };
        const Instruction pairs[] = {
            {Op::SImm,0,0,0,0x89abcdefu}, {Op::SImm,1,0,0,0x81234567u},
            {Op::PairAlu,2,0,shift,pair_control(PairFunction::Shl)},
            {Op::PairAlu,4,0,shift,pair_control(PairFunction::Shr)},
            {Op::PairAlu,6,0,shift,pair_control(PairFunction::Sar)},
            {Op::PairAlu,8,0,0,pair_control(PairFunction::Pop)},
            {Op::PairAlu,9,0,0,pair_control(PairFunction::Ff1)},
            {Op::PairAlu,10,0,0,pair_control(PairFunction::Flbit)},
            {Op::SetExec,0,0,0,0}, {Op::WriteLane,0,0xdeadbeefu,63,3},
            {Op::ReadLane,11,0,63,1}, {Op::Halt},
        };
        WorkgroupState group(64,0);
        checks += Compare(device,vm,64,pairs,group,budgets,Status::Halted);
        const auto& wave=group.Waves()[0];
        const Mask input=0x8123456789abcdefull;
        const auto pair=[&](Word r){return Mask{wave.sgpr[r]}|(Mask{wave.sgpr[r+1]}<<32);};
        assert(pair(2)==(input<<(shift&63)) && pair(4)==(input>>(shift&63)));
        assert(pair(6)==std::bit_cast<Mask>(std::bit_cast<std::int64_t>(input)>>(shift&63)));
        assert(wave.sgpr[8]==static_cast<Word>(std::popcount(input)));
        assert(wave.sgpr[9]==0 && wave.sgpr[10]==0 && wave.sgpr[11]==0xdeadbeefu);
    }
    // Batch reuse beyond the old 32-group ceiling. Each group resumes
    // through several slices; all groups share a private resource snapshot.
    {
        constexpr Word n = 1, groups = 37, capacity = 3;
        constexpr Word gw = Gpu::GroupWords(n, 0);
        std::vector<Word> storage(groups, 10);
        const std::array<Word, 4> desc{0, 4u << 16, groups, 0};
        RawBufferView resource{desc, storage};
        const auto plan = PlanComputeBatches({groups, 1, 1}, gw, 1, groups * 4,
                                             (capacity * gw + Gpu::RawBufferHeader + groups) * 4);
        assert(plan && plan->capacity == capacity && plan->groups == groups);
        assert(!PlanComputeBatches({0, 1, 1}, gw, 1, 4, plan->state_bytes));
        assert(!PlanComputeBatches({0xffffffffu, 2, 1}, gw, 1, 4, plan->state_bytes));
        const Instruction memory[] = {
            {Op::VMove, 0, 4, 1}, {Op::BufferRead32, 1, 0, 0, 4096},
            {Op::VImm, 2, 0, 0, 3}, {Op::VAdd, 1, 1, 2},
            {Op::BufferWrite32, 1, 0, 0, 4096}, {Op::Halt},
        };
        std::vector<Word> initial(capacity * gw);
        assert(Gpu::AppendRawBuffer(initial, resource));
        Buffer program(device, Gpu::PackProgram(memory)), state(device, initial);
        assert(vm.BindBuffers(program.Descriptor(), state.Descriptor()));
        for (Word first = 0; first < groups; first += plan->Count(first)) {
            for (Word i = 0; i < plan->Count(first); ++i) {
                auto group = PrepareCompute({{n, 1, 1}, {first + i, 0, 0}, 1, 0, desc});
                assert(group);
                const auto packed = Gpu::PackWorkgroup(n, *group, Status::Advanced);
                std::copy(packed.begin(), packed.end(), state.mapped + i * gw);
                assert(group->Run(memory, 32, &resource) == Status::Halted);
                const auto expected = Gpu::PackWorkgroup(n, *group, Status::Halted);
                for (Word slice = 0; slice < 3; ++slice)
                    device.Execute(vm, {Gpu::AbiVersion, capacity, n, 0, std::size(memory),
                                        2, groups, i, 1});
                assert(std::equal(expected.begin(), expected.end(), state.mapped + i * gw));
                ++checks;
            }
        }
        assert(std::equal(storage.begin(), storage.end(),
                          state.mapped + plan->resource_offset / 4));
        assert(std::ranges::all_of(storage, [](Word value) { return value == 13; }));
    }
    for (Word mode = 0; mode < 16; ++mode) {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        const Word values[] = {0u, 0x80000000u, 1u, 0x007fffffu, 0x00800000u,
            0x3f800000u, 0x33800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu, 0x40000000u,
            0x3fc00000u, 0x40200000u, 0xbfc00000u, 0xbf000000u, 0x80000001u};
        for (Word lane = 0; lane < 64; ++lane) {
            wave.SetVector(0, lane, values[lane % std::size(values)]);
            wave.SetVector(1, lane, values[(lane * 3 + 5) % std::size(values)]);
        }
        std::vector<Instruction> code;
        for (Word f=0;f<=2;++f) {
            code.push_back({Op::FloatAlu, f+2, 0, 1,
                            Mask{f}|(2u<<8)|(2u<<10)|(Mask{mode}<<12)});
        }
        for (auto f : {Float32::Function::Trunc, Float32::Function::Ceil, Float32::Function::Floor,
                       Float32::Function::RoundEven}) {
            const Word function = static_cast<Word>(f);
            code.push_back({Op::FloatAlu, function + 2, 0, 0,
                            Mask{function} | (2u << 8) | (Mask{mode} << 12)});
        }
        code.push_back({Op::Halt});
        checks += Compare(device,vm,64,code,group,budgets,Status::Halted);
        assert(wave.vgpr[8][11] == 0x40000000u && wave.vgpr[8][12] == 0x40000000u);
        assert(wave.vgpr[8][13] == 0xc0000000u && wave.vgpr[8][14] == 0x80000000u);
    }
    // Conversion inputs are raw bits, not necessarily finite floats.
    for (Word mode = 0; mode < 16; ++mode) {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(32) | LaneBit(63);
        wave.SetVector(0, 0, 0xffffffffu);
        wave.SetVector(0, 31, 0x80000000u);
        wave.SetVector(0, 32, 0x7f800000u);
        wave.SetVector(0, 63, 0x4f000000u);
        wave.SetVector(1, 1, 123u);
        wave.vcc = 0x12345678u;
        wave.vcc_defined = 3;
        std::vector<Instruction> code;
        for (Word f = 7; f <= 14; ++f) {
            code.push_back({Op::FloatAlu, f - 6, 0, 0,
                            Mask{f} | (2u << 8) | (Mask{mode} << 12)});
        }
        code.push_back({Op::Halt});
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        assert(wave.vgpr[1][0] == 0xbf800000u && wave.vgpr[1][31] == 0xcf000000u);
        assert(wave.vgpr[3][0] == 0u && wave.vgpr[3][32] == 0x7fffffffu);
        assert(wave.vgpr[3][63] == 0x7fffffffu && wave.vgpr[4][63] == 0x80000000u);
        assert(wave.vgpr[4][32] == 0xffffffffu && wave.vgpr[8][31] == 0x43000000u);
        assert(wave.vgpr[1][1] == 123u && wave.vcc == 0x12345678u);
    }
    for (Word mode = 0; mode < 16; ++mode) {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.exec = ~LaneBit(1);
        const Word inputs[] = {0x3f801000u, 0xbf801000u, 0x33000000u, 0x80000000u,
                               0x00000001u, 0x807fffffu, 0x477fe000u, 0xff7fffffu,
                               0x7f800000u, 0xffa00000u, 0x7f800001u, 0x3f800000u};
        for (Word lane = 0; lane < Width; ++lane) {
            if (lane == 1)
                continue;
            wave.SetVector(0, lane, inputs[lane % std::size(inputs)]);
            wave.SetVector(1, lane, inputs[(lane + 11) % std::size(inputs)]);
            wave.SetVector(3, lane, 0xabcd0000u | ((lane * 33713u) & 0xffffu));
        }
        wave.SetVector(3, 32, 0xabcd8001u);
        wave.SetVector(3, 33, 0xabcd7c01u);
        wave.SetVector(2, 1, 0xdeadbeefu);
        const Instruction code[] = {
            {Op::FloatAlu, 2, 0, 0,
             static_cast<Mask>(Float32::Function::F32ToF16) | (2u << 8) | (Mask{mode} << 12)},
            {Op::FloatAlu, 3, 3, 0, static_cast<Mask>(Float32::Function::F16ToF32) | (2u << 8)},
            {Op::FloatAlu, 0, 0, 1,
             static_cast<Mask>(Float32::Function::PackF16Rtz) | (2u << 8) | (2u << 10) |
                 (Mask{mode} << 12)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        assert(wave.vgpr[2][0] == ((mode & 3u) == 1 ? 0x3c01u : 0x3c00u));
        assert(wave.vgpr[2][1] == 0xdeadbeefu && wave.vgpr[2][10] == 0x7e00u);
        assert(wave.vgpr[3][32] == 0xb3800000u && wave.vgpr[3][33] == 0x7fc02000u);
        assert(wave.vgpr[0][0] == 0x3c003c00u && wave.vgpr[0][3] == 0x00008000u);
    }
    {
        WorkgroupState group(64, 0);
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(31) | LaneBit(32) | LaneBit(63);
        wave.SetVector(0, 31, 0x10000u);
        wave.SetVector(1, 31, 1u);
        wave.SetVector(0, 32, 0xffff7fffu);
        wave.SetVector(1, 32, 0x8000u);
        wave.SetVector(0, 63, 0x7fffu);
        wave.SetVector(1, 63, 0xffffffffu);
        wave.SetVector(2, 0, 0xdeadbeefu);
        wave.vcc = 0x12345678u;
        wave.vcc_defined = 3;
        const Instruction code[] = {
            {Op::VectorAlu, 2, 0, 1,
             AluControl(AluFunction::PackU16, OperandKind::Vector, OperandKind::Vector)},
            {Op::VectorAlu, 0, 0, 1,
             AluControl(AluFunction::PackS16, OperandKind::Vector, OperandKind::Vector)},
            {Op::Halt},
        };
        checks += Compare(device, vm, 64, code, group, budgets, Status::Halted);
        assert(wave.vgpr[2][31] == 0x0001ffffu && wave.vgpr[0][31] == 0x00017fffu);
        assert(wave.vgpr[2][32] == 0x8000ffffu && wave.vgpr[0][32] == 0x7fff8000u);
        assert(wave.vgpr[2][63] == 0xffff7fffu && wave.vgpr[0][63] == 0xffff7fffu);
        assert(wave.vgpr[2][0] == 0xdeadbeefu && wave.vcc == 0x12345678u);
    }
    // Reject nonfinite inputs before mutating any destination lane.
    {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,0x3f800000u);
            wave.SetVector(1,lane,lane==63?0x7fc00000u:0x3f800000u);
        }
        const Instruction code[]={{Op::FloatAlu,2,0,1,0xca00u},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::UndefinedInput);
        assert(wave.vector_defined[2]==0);
    }
    // Parallel memory operations elect a unique writer for identical
    // aliased stores, reject conflicting values before mutating LDS, and
    // retain the earliest fault in logical lane order.
    for (Word kind = 0; kind < 3; ++kind) {
        WorkgroupState group(64, 8);
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(0) | LaneBit(31) | LaneBit(63);
        for (Word lane : {0u,31u,63u}) {
            wave.SetVector(0,lane,kind==2&&lane==63?8:0);
            wave.SetVector(1,lane,kind==1?lane:17);
        }
        const Instruction code[] = {{Op::LdsWrite32,0,0,1,0},
                                    {Op::LdsRead32,2,0,0,0},{Op::Halt}};
        const auto status=kind==0?Status::Halted:kind==1?Status::ConflictingWrites:Status::MemoryFault;
        checks+=Compare(device,vm,64,code,group,short_budget,status);
        assert(group.LdsDefined(0)==(kind==0));
        if(kind==0)assert(wave.vgpr[2][63]==17);
    }
    // Wide LDS transactions exercise every integer atomic function and both
    // return/no-return variants without native GPU int64 atomic features.
    for (Word width : {1u,2u}) {
        for (Word fn = 0; fn <= static_cast<Word>(AtomicFunction::RSub); ++fn) {
            for (Word rtn : {0u,1u}) {
                WorkgroupState group(64,8);
                assert(group.InitializeLds(0,0xffffffffu));
                assert(group.InitializeLds(4,0x80000000u));
                auto& wave=group.Waves()[0];
                wave.exec=LaneBit(0)|LaneBit(63);
                for(Word lane:{0u,63u}) {
                    wave.SetVector(0,lane,0);
                    wave.SetVector(1,lane,2);wave.SetVector(2,lane,0);
                    wave.SetVector(3,lane,0xffffffffu);wave.SetVector(4,lane,0x80000000u);
                }
                const Word flags=((width-1)<<16)|(2u<<17)|(rtn<<19)|(fn<<20)|
                    (fn==static_cast<Word>(AtomicFunction::CmpSwap)?3u<<24:0u);
                const Instruction code[]={{Op::LdsWideAccess,5,0,1,flags},{Op::Halt}};
                checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
                if(rtn)assert(wave.vgpr[5][0]==0xffffffffu);
                if(width==2&&rtn)assert(wave.vgpr[6][0]==0x80000000u);
                if(fn==static_cast<Word>(AtomicFunction::Add)) {
                    assert(group.LdsValue(0)==3u);
                    if(width==2)assert(group.LdsValue(1)==0x80000001u);
                }
                if (fn == static_cast<Word>(AtomicFunction::RSub)) {
                    assert(group.LdsValue(0) == 0xffffffffu);
                    if (width == 2)
                        assert(group.LdsValue(1) == 0x80000000u);
                    if (rtn)
                        assert(wave.vgpr[5][63] == 3u);
                    if (rtn && width == 2)
                        assert(wave.vgpr[6][63] == 0x7fffffffu);
                }
            }
        }
    }
    {
        WorkgroupState group(64,8);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(63);
        wave.SetVector(0,63,0);wave.SetVector(1,63,0x12345678u);
        wave.SetVector(2,63,0xabcdef01u);
        const Instruction code[]={{Op::LdsWideAccess,0,0,1,(1u<<16)|(1u<<17)},
            {Op::LdsWideAccess,3,0,0,1u<<16},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        assert(wave.vgpr[3][63]==0x12345678u&&wave.vgpr[4][63]==0xabcdef01u);
    }
    // Byte-defined LDS, signed loads, and dual/stride64 transfers.
    {
        WorkgroupState group(64, 1024);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(0)|LaneBit(63);
        for(Word lane:{0u,63u}) {
            wave.SetVector(0,lane,lane==0?0:1);
            wave.SetVector(1,lane,lane==0?0x80:0xff);
        }
        const Instruction code[]={{Op::LdsTransfer,0,0,1,1u<<18},
            {Op::LdsTransfer,2,0,0,1u<<19},{Op::SetExec,0,0,0,1},
            {Op::LdsTransfer,3,0,0,1u<<16},{Op::LdsRead32,4,0},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::UndefinedInput);
        assert(group.LdsDefinedBytes(0)==3 && group.LdsValue(0)==0xff80);
        assert(wave.vgpr[2][0]==0xffffff80u&&wave.vgpr[2][63]==0xffffffffu);
        assert(wave.vgpr[3][0]==0xff80u&&wave.vector_defined[4]==0);
    }
    for(Word wide:{0u,1u})for(Word stride:{0u,1u}) {
        WorkgroupState group(64,2048);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(63);
        wave.SetVector(0,63,0);wave.SetVector(1,63,11);wave.SetVector(2,63,12);
        wave.SetVector(3,63,21);wave.SetVector(4,63,22);
        const Word flags=1u<<8|((2u+wide)<<16)|(1u<<20)|(stride<<21);
        const Instruction code[]={{Op::LdsTransfer,0,0,1,flags|(1u<<18)|(3u<<24)},
            {Op::LdsTransfer,0,0,0,flags},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        assert(wave.vgpr[0][63]==11&&wave.vgpr[1+wide][63]==21);
        if(wide)assert(wave.vgpr[1][63]==12&&wave.vgpr[3][63]==22);
    }
    // Swizzle never crosses a 32-lane half (or a quad in quad mode).
    for(Word control:{0x8000u|0x1bu,31u|(31u<<10),0u|(5u<<5)}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        for(Word lane=0;lane<64;++lane)wave.SetVector(0,lane,lane);
        const Instruction code[]={{Op::Swizzle,0,0,0,control},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        for(Word lane=0;lane<64;++lane) {
            const Word expected=(control&0x8000u)?(lane^3u):
                control==(31u|(31u<<10))?(lane^31u):((lane&32u)|5u);
            assert(wave.vgpr[0][lane]==expected);
        }
    }
    // Scalar descriptor loads (EXEC=0) and contiguous vector loads/stores.
    {
        constexpr Word n=64,gw=Gpu::GroupWords(n,0);
        const std::array<Word,4> desc{0,0,32,0};
        std::vector<Word> storage(32);
        for(Word i=0;i<storage.size();++i)storage[i]=100+i;
        RawBufferView resource{desc,storage};
        WorkgroupState group(n,0);
        auto& wave=group.Waves()[0];
        for(Word i=0;i<4;++i)wave.SetScalar(i,desc[i]);
        wave.SetScalar(4,8);
        wave.SetVector(0,0,0);wave.SetVector(0,63,16);
        wave.exec=0;
        const Instruction code[]={{Op::ScalarBufferRead,8,4,0,4u|32u},
            {Op::SetExec,0,0,0,LaneBit(0)|LaneBit(63)},
            {Op::BufferTransfer,0,0,0,3u<<13},{Op::VImm,4,0,0,32},
            {Op::BufferTransfer,0,4,0,(3u<<13)|32768u},{Op::Halt}};
        // Both lanes load different data then target the same address; the
        // conflicting store is rejected without touching the resource.
        const auto initial=Gpu::PackWorkgroup(n,group,Status::Advanced);
        auto state_words=initial;assert(state_words.size()==gw);
        assert(Gpu::AppendRawBuffer(state_words,resource));
        Buffer program(device,Gpu::PackProgram(code)), state(device,state_words);
        assert(vm.BindBuffers(program.Descriptor(),state.Descriptor()));
        const auto status=group.Run(code,32,&resource);
        assert(status==Status::ConflictingWrites);
        device.Execute(vm,{Gpu::AbiVersion,1,n,0,std::size(code),32,32,0,1});
        const auto expected=Gpu::PackWorkgroup(n,group,status);
        assert(std::equal(expected.begin(),expected.end(),state.mapped));
        assert(std::equal(storage.begin(),storage.end(),state.mapped+gw+Gpu::RawBufferHeader));
        assert(wave.sgpr[8]==102&&wave.sgpr[11]==105);
        assert(wave.vgpr[0][63]==104&&wave.vgpr[3][63]==107);
        ++checks;
    }
    // Special registers and full 16-way FP predicate truth table, including
    // NaN, infinity, signed zero, and denormal input flush.
    {
        WorkgroupState group(64, 0);
        auto& wave=group.Waves()[0];
        const Instruction code[]={{Op::SpecialMove,132,0x1234,0},
            {Op::SpecialMove,0,4,3},{Op::SpecialMove,256,4,3},
            {Op::SetExec,0,0,0,0},{Op::SpecialMove,1,7,3},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        assert(wave.m0_defined&&wave.m0==0x1234&&wave.sgpr[0]==0x1234);
        assert(wave.vgpr[0][63]==0x1234&&wave.sgpr[1]==1);
    }
    for(Word mode:{0u,12u})for(Word f=0;f<32;++f) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        const Word lhs[]={0u,0x80000000u,0x3f800000u,0x7fc00001u,0xff800000u,1u};
        const Word rhs[]={0x80000000u,0u,0x40000000u,0u,0x7f800000u,0u};
        const Word relation[]={2u,2u,1u,8u,1u,mode==0?2u:4u};
        Mask expected=0;
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,lhs[lane%6]);wave.SetVector(1,lane,rhs[lane%6]);
            if(f&relation[lane%6])expected|=LaneBit(lane);
        }
        const Instruction code[]={{Op::FloatCompare,0,0,1,Mask{f}|0xa00u|(Mask{mode}<<12)},
                                  {Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        assert(wave.vcc==expected&&wave.exec==((f&16u)?expected:ValidMask(64)));
    }
    // Fused finite arithmetic and primitive-local interpolation instructions.
    for(Word mode:{0u,1u,2u,3u,12u,13u,14u,15u}) {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        const Word values[]={0u,1u,0x3f800000u,0xbf800000u,0x7f7fffffu,
                             0x3f800001u,0x3f7fffffu,0x00800000u,0x40000000u};
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,values[lane%9]);wave.SetVector(1,lane,values[(lane+1)%9]);
            wave.SetVector(2,lane,values[(lane+4)%9]);
        }
        const Instruction code[]={{Op::FloatFma,0,0,1,Mask{2}|(Mask{42u|(mode<<6)}<<32)},
                                  {Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
    }
    {
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.interp_context_defined=true;wave.interp_m0=7;
        wave.interp_defined[0]=true;
        wave.interp_values[0]={0x3f800000u,0x40000000u,0x40800000u};
        for(Word lane=0;lane<64;++lane) {
            wave.SetVector(0,lane,0x3e800000u);wave.SetVector(1,lane,0x3f000000u);
        }
        const Instruction code[]={{Op::SpecialMove,132,7,0},
            {Op::Interpolate,2,0,0,12u<<9},{Op::Interpolate,2,1,0,(12u<<9)|(1u<<7)},
            {Op::Interpolate,3,2,0,(12u<<9)|(2u<<7)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,budgets,Status::Halted);
        assert(wave.vgpr[2][63]==0x40300000u&&wave.vgpr[3][63]==0x3f800000u);
    }
    // Wide integer predicates, alias-safe shifts, carry and signed overflow.
    for(bool sign:{false,true})for(Word pred=0;pred<8;++pred){
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(31)|LaneBit(32)|LaneBit(63);
        const Mask lhs[]={0xffffffffffffffffull,0x8000000000000000ull,0x100000000ull};
        const Mask rhs[]={0,0x7fffffffffffffffull,0x100000000ull};
        const unsigned lanes[]={31,32,63};
        Mask expected=0;
        for(unsigned j=0;j<3;++j){
            const auto lane=lanes[j];
            wave.SetVector(0,lane,Word(lhs[j]));wave.SetVector(1,lane,Word(lhs[j]>>32));
            wave.SetVector(2,lane,Word(rhs[j]));wave.SetVector(3,lane,Word(rhs[j]>>32));
            const Mask x=lhs[j]^(sign?Mask{1}<<63:0),y=rhs[j]^(sign?Mask{1}<<63:0);
            if(pred&(x<y?1u:x==y?2u:4u))expected|=LaneBit(lane);
        }
        const Instruction code[]={{Op::Int64Compare,0,0,2,Mask{pred}|(sign?8u:0u)|112u},
                                  {Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        assert(wave.vcc==expected&&wave.exec==expected);
    }
    for(Word fn=0;fn<3;++fn)for(Word count:{0u,1u,31u,32u,33u,63u,64u,127u}){
        WorkgroupState group(64,0);auto& wave=group.Waves()[0];
        wave.exec=LaneBit(31)|LaneBit(32)|LaneBit(63);
        constexpr Mask x=0x8000000100000001ull;
        for(unsigned lane:{31u,32u,63u}){
            wave.SetVector(0,lane,Word(x));wave.SetVector(1,lane,Word(x>>32));
        }
        const Instruction code[]={{Op::Vector64Shift,0,0,count,Mask{fn|4u}},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        const Word n=count&63u;
        const Mask expected=fn==0?x<<n:fn==1?x>>n:
            std::bit_cast<Mask>(std::bit_cast<std::int64_t>(x)>>n);
        for(unsigned lane:{31u,32u,63u})
            assert((Mask{wave.vgpr[0][lane]}|(Mask{wave.vgpr[1][lane]}<<32))==expected);
    }
    for(bool sign:{false,true}){
        WorkgroupState group(64,0);auto& wave=group.Waves()[0];
        wave.exec=LaneBit(31)|LaneBit(32);
        for(unsigned lane:{31u,32u}){
            wave.SetVector(0,lane,2);wave.SetVector(1,lane,3);
            wave.SetVector(2,lane,0xffffffffu);
            wave.SetVector(3,lane,sign?0x7fffffffu:0xffffffffu);
        }
        const Word control=2u|(2u<<2)|16u|(sign?32u:0u);
        const Instruction code[]={{Op::Vector64Mad,2,0,1,Mask{2}|(Mask{control}<<32)},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        assert(wave.vcc==wave.exec&&wave.vgpr[2][32]==5u);
        assert(wave.vgpr[3][32]==(sign?0x80000000u:0u));
    }
    // Relative moves across the logical half-wave boundary, including
    // scalar execution under empty EXEC and rejection without writes.
    for(Word flags:{2u,4u,10u,12u,3u,5u,7u}){
        WorkgroupState group(64,0);auto& wave=group.Waves()[0];
        wave.m0=2;wave.m0_defined=true;
        wave.exec=(flags&1u)?LaneBit(31)|LaneBit(32)|LaneBit(63):0;
        const Word src=2u+((flags&2u)?2u:0u),dst=8u+((flags&4u)?2u:0u);
        if(flags&1u){
            for(unsigned lane:{31u,32u,63u})wave.SetVector(src,lane,100+lane);
        }else{
            wave.SetScalar(src,0x12345678u);
            if(flags&8u)wave.SetScalar(src+1,0xfedcba98u);
        }
        const Instruction code[]={{Op::RelativeMove,8,2,0,flags},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        if(flags&1u)assert(wave.vector_defined[dst]==wave.exec&&wave.vgpr[dst][32]==132);
        else{
            assert(wave.sgpr[dst]==0x12345678u);
            if(flags&8u)assert(wave.sgpr[dst+1]==0xfedcba98u);
        }
    }
    for(Word offset:{1u,104u,0xffffffffu}){
        WorkgroupState group(64,0);auto& wave=group.Waves()[0];
        wave.m0=offset;wave.m0_defined=true;
        const Instruction code[]={{Op::RelativeMove,0,2,0,10u},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::UndefinedInput);
        assert(!wave.scalar_defined[0]);
    }
    // Classify the original bits, including signaling NaN and subnormals.
    for(bool wide:{false,true})for(bool update:{false,true}){
        WorkgroupState group(64,0);auto& wave=group.Waves()[0];
        constexpr Mask fp64[]={0x7ff0000000000001ull,0x7ff8000000000000ull,
            0xfff0000000000000ull,0xbff0000000000000ull,0x8000000000000001ull,
            0x8000000000000000ull,0,1,0x3ff0000000000000ull,0x7ff0000000000000ull};
        constexpr Word fp32[]={0x7f800001u,0x7fc00000u,0xff800000u,0xbf800000u,
            0x80000001u,0x80000000u,0,1,0x3f800000u,0x7f800000u};
        Mask expected=0;
        for(Word lane=0;lane<64;++lane){
            const Word cls=lane%10;
            wave.SetVector(0,lane,wide?Word(fp64[cls]):fp32[cls]);
            if(wide)wave.SetVector(1,lane,Word(fp64[cls]>>32));
            wave.SetVector(2,lane,1u<<((lane&1u)?cls:(cls+1)%10));
            if(lane&1u)expected|=LaneBit(lane);
        }
        const Word control=Word(wide)|(Word(update)<<1)|(wide?4u:8u)|(2u<<4);
        const Instruction code[]={{Op::FloatClass,0,0,2,control},{Op::Halt}};
        checks+=Compare(device,vm,64,code,group,short_budget,Status::Halted);
        assert(wave.vcc==expected&&wave.exec==(update?expected:ValidMask(64)));
    }
    const Instruction loop[] = {{Op::Branch, 0, 0, 0, 0}};
    WorkgroupState bounded(64, 0);
    checks += Compare(device, vm, 64, loop, bounded, short_budget, Status::BudgetExhausted);
    Vulkan::VirtualWaveReference draw_vm;
    if (dedicated_draw_kernel) {
        Check(draw_vm.Initialize(device.device, vkGetDeviceProcAddr, device.props.limits,
                                 ReadSpirv(argv[12])));
    }
    checks += ReplayDraw(device, vm, dedicated_draw_kernel ? draw_vm : vm, raster, gpu_merger);
    std::cout << "CPU/GPU full-state comparisons: " << checks << '\n';
}
