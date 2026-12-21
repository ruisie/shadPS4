// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <bit>
#include <charconv>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <map>
#include <ranges>
#include <string_view>
#include "common/debug.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "core/memory/kernel.h"
#include "shader_recompiler/fragment_eqaa.h"
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/graphics_output_layout.h"
#include "shader_recompiler/resource.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/virtual_compute_inputs.h"
#include "shader_recompiler/virtual_cube_texture.h"
#include "shader_recompiler/virtual_gcn_compiler.h"
#include "shader_recompiler/virtual_graphics_draw.h"
#include "shader_recompiler/virtual_resource_prologue.h"
#include "shader_recompiler/virtual_streamout.h"
#include "shader_recompiler/virtual_texture_decode.h"
#include "shader_recompiler/virtual_texture_srgb.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/host_shaders/fs_tri_vert.h"
#include "video_core/host_shaders/fs_tri_layer_vert.h"
#include "video_core/host_shaders/virtual_color16_samples_comp.h"
#include "video_core/host_shaders/virtual_color32_samples_comp.h"
#include "video_core/host_shaders/virtual_color_packed_samples_comp.h"
#include "video_core/host_shaders/virtual_color_raw8_samples_comp.h"
#include "video_core/host_shaders/virtual_color_raw16_samples_comp.h"
#include "video_core/host_shaders/virtual_color_samples_comp.h"
#include "video_core/host_shaders/virtual_depth16_samples_comp.h"
#include "video_core/host_shaders/virtual_depth16_write_frag.h"
#include "video_core/host_shaders/virtual_depth_samples_comp.h"
#include "video_core/host_shaders/virtual_depth_write_frag.h"
#include "video_core/host_shaders/virtual_fragment_merger_comp.h"
#include "video_core/host_shaders/virtual_stencil_samples_comp.h"
#include "video_core/host_shaders/virtual_stencil_write_frag.h"
#include "video_core/host_shaders/virtual_wave_cooperative_comp.h"
#include "video_core/host_shaders/virtual_wave_reference_comp.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"
#include "video_core/renderer_vulkan/vk_virtual_attachment_samples.h"
#include "video_core/renderer_vulkan/vk_virtual_depth_writeback.h"
#include "video_core/renderer_vulkan/vk_virtual_fragment_merger.h"
#include "video_core/renderer_vulkan/vk_virtual_wave_reference.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/image_view.h"
#include "video_core/texture_cache/texture_cache.h"

#include <vulkan/vulkan_format_traits.hpp>

namespace Vulkan {

// Virtual graphics replay is bounded by DrawLimits and the staging/storage
// limits below. Keep shader decoding at the executor's scale rather than
// imposing a renderer-only 4096-instruction cap on valid game shaders.
static constexpr std::size_t MaxVirtualShaderCodeWords = 65536;
static constexpr u32 MaxVirtualGraphicsInputCount = 65536;
static constexpr u32 MaxVirtualGraphicsInstances = 256;

struct VirtualComputeCache {
    u64 hash{};
    VAddr guest_base{};
    u32 fp32_mode{}, fp64_mode{};
    Shader::Virtual::RelativeRegisterLimits relative_limits;
    std::vector<u32> guest_words;
    Shader::Virtual::CompileResult program;
    std::vector<u32> packed;
};

static bool OrderedGdsStageMatches(const Shader::Virtual::CompileResult& program, u32 stage) {
    using namespace Shader::Virtual;
    return std::ranges::all_of(program.code, [stage](const auto& inst) {
        return !IsOrderedGdsInstruction(inst) || GdsOrderedStageMatches(inst, stage);
    });
}

static bool HasOrdinaryGdsAccess(const Shader::Virtual::CompileResult& program) {
    using namespace Shader::Virtual;
    return std::ranges::any_of(program.code, [](const auto& inst) {
        if (inst.op != Op::GdsAccess32 && inst.op != Op::GdsAccess64)
            return false;
        return inst.op != Op::GdsAccess32 ||
               !(static_cast<u32>(inst.imm >> 32) & GdsOrderedCount);
    });
}

static bool HasSuspendingGws(const Shader::Virtual::CompileResult& program) {
    using namespace Shader::Virtual;
    return std::ranges::any_of(program.code, [](const auto& inst) {
        return inst.op == Op::Gws && GwsMaySuspend(DecodeGwsFunction(inst.imm));
    });
}

static Shader::PushData MakeUserData(const AmdGpu::Regs& regs) {
    // Draws that export ViewportIndex are routed through virtual graphics before
    // native push data is built.  Native clip-space conversion therefore only
    // needs the fixed viewport-zero transform represented by PushData.
    Shader::PushData push_data{};
    push_data.xoffset = regs.viewport_control.xoffset_enable ? regs.viewports[0].xoffset : 0.f;
    push_data.xscale = regs.viewport_control.xscale_enable ? regs.viewports[0].xscale : 1.f;
    push_data.yoffset = regs.viewport_control.yoffset_enable ? regs.viewports[0].yoffset : 0.f;
    push_data.yscale = regs.viewport_control.yscale_enable ? regs.viewports[0].yscale : 1.f;
    return push_data;
}

Rasterizer::Rasterizer(const Instance& instance_, Scheduler& scheduler_, Runtime& runtime_,
                       AmdGpu::Liverpool* liverpool_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, page_manager{this},
      buffer_cache{instance, scheduler, runtime, liverpool_, texture_cache, page_manager},
      texture_cache{instance, scheduler, runtime, liverpool_, buffer_cache, page_manager},
      liverpool{liverpool_}, memory{Core::Memory::Instance()},
      pipeline_cache{instance, scheduler, liverpool, buffer_cache.GetSparsePageShift()},
      host_markers_enabled{EmulatorSettings.IsVkHostMarkersEnabled()},
      guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()},
      submit_draw_interval{EmulatorSettings.GetSubmitDrawInterval()} {
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->BindRasterizer(this);
    }
    memory->SetRasterizer(this);

    scheduler.SetSubmitCallback([this](Vulkan::SubmitInfo& info) {
        runtime.FlushBarriers();
        buffer_cache.SubmitPendingArenaBinds(info);
    });
}

Rasterizer::~Rasterizer() = default;

bool Rasterizer::FilterDraw() {
    const auto& regs = liverpool->regs;
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::EliminateFastClear) {
        // Clears the render target if FCE is launched before any draws
        EliminateFastClear();
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::FmaskDecompress) {
        ScopedMarkerInsert("FmaskDecompress");
        const auto& color = regs.color_buffers[0];
        const auto& destination = regs.color_buffers[1];
        // A decompression draw with a compatible MRT1 is the same observable
        // operation as a color resolve: expand the multisample source into the
        // single-sample destination.  Do not guess for the other forms.  In
        // particular, Vulkan resolve requires compatible formats and sample
        // counts, while silently treating an arbitrary MRT1 as a destination
        // would discard the guest's FMask state.
        const auto color_range_end = [](const AmdGpu::ColorBuffer& buffer) {
            const u64 size = u64{buffer.GetColorSliceSize()} * buffer.NumSlices();
            const u64 begin = buffer.Address();
            if (!begin || !size || begin > std::numeric_limits<u64>::max() - size)
                return std::optional<u64>{};
            return std::optional<u64>{begin + size};
        };
        const auto color_end = color_range_end(color);
        const auto destination_end = color_range_end(destination);
        const auto overlaps = [](u64 a, u64 a_end, u64 b, u64 b_end) {
            return a < b_end && b < a_end;
        };
        const bool disjoint_color_ranges = color_end && destination_end &&
            !overlaps(color.Address(), *color_end, destination.Address(), *destination_end);
        const bool disjoint_fmask_range = color.FmaskAddress() && color.FmaskSizeBytes() &&
            color.FmaskAddress() <= std::numeric_limits<u64>::max() - color.FmaskSizeBytes() &&
            color_end && destination_end &&
            !overlaps(color.FmaskAddress(), color.FmaskAddress() + color.FmaskSizeBytes(),
                      color.Address(), *color_end) &&
            !overlaps(color.FmaskAddress(), color.FmaskAddress() + color.FmaskSizeBytes(),
                      destination.Address(), *destination_end);
        const bool can_promote = disjoint_color_ranges && disjoint_fmask_range &&
            color && destination && color.Address() != destination.Address() &&
            color.FmaskAddress() && color.FmaskSizeBytes() && color.NumSamples() > 1 &&
            color.attrib.num_samples_log2 == color.attrib.num_fragments_log2 &&
            !color.CmaskAddress() && !color.info.compression && !color.info.fast_clear &&
            !color.info.dcc_enable && !destination.CmaskAddress() &&
            !destination.info.compression && !destination.info.fast_clear &&
            !destination.info.dcc_enable && !destination.FmaskAddress() &&
            destination.NumSamples() == 1 && color.GetDataFmt() == destination.GetDataFmt() &&
            color.GetNumberFmt() == destination.GetNumberFmt() &&
            color.BaseSlice() == destination.BaseSlice() &&
            color.NumSlices() == destination.NumSlices() && color.Pitch() == destination.Pitch();
        if (can_promote) {
            LOG_TRACE(Render_Vulkan, "Promoting compatible FMask decompression to resolve");
            Resolve();
            EliminateFastClear();
        } else {
            LOG_WARNING(Render_Vulkan,
                        "FMask decompression is not implemented for this render-target layout");
        }
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Resolve) {
        LOG_TRACE(Render_Vulkan, "Resolve pass");
        Resolve();
        return false;
    }
    if (regs.primitive_type == AmdGpu::PrimitiveType::None) {
        LOG_TRACE(Render_Vulkan, "Primitive type 'None' skipped");
        ScopedMarkerInsert("PrimitiveTypeNone");
        return false;
    }

    const bool cb_disabled =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    const auto depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const auto stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    if (cb_disabled && (depth_copy || stencil_copy)) {
        // Games may disable color buffer and enable force depth/stencil dirty and valid to
        // do a copy from one depth-stencil surface to another, without a pixel shader.
        // We need to detect this case and perform the copy, otherwise it will have no effect.
        LOG_TRACE(Render_Vulkan, "Performing depth-stencil override copy");
        DepthStencilCopy(depth_copy, stencil_copy);
        return false;
    }

    return true;
}

void Rasterizer::PrepareRenderState(const GraphicsPipeline* pipeline) {
    // Prefetch render targets to handle overlaps with bound textures (e.g. mipgen)
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = liverpool->regs;
    if (regs.color_control.degamma_enable) {
        LOG_WARNING(Render_Vulkan, "Color buffers require gamma correction");
    }

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    for (s32 cb = 0; cb < std::bit_width(key.mrt_mask); ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask =
            regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb);
        if (skip_cb_binding || !col_buf || !target_mask || (key.mrt_mask & (1 << cb)) == 0) {
            image_id = {};
            continue;
        }
        const auto& hint = liverpool->last_cb_extent[cb];
        std::construct_at(&desc, col_buf, hint);
        image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    }

    if ((regs.depth_control.depth_enable && regs.depth_buffer.DepthValid()) ||
        (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid())) {
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& hint = liverpool->last_db_extent;
        auto& [image_id, desc] = db_desc;
        std::construct_at(&desc, regs.depth_buffer, regs.depth_view, regs.depth_control,
                          htile_address, hint);
        image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    } else {
        db_desc.image_id = {};
    }
}

static std::pair<u32, u32> GetDrawOffsets(const AmdGpu::Regs& regs, const Shader::Info& info,
                                          const Shader::Gcn::FetchShaderData& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (!fetch_shader.Empty()) {
        if (vertex_offset == 0 && fetch_shader.vertex_offset_sgpr != -1) {
            vertex_offset = info.user_data[fetch_shader.vertex_offset_sgpr];
        }
        if (fetch_shader.instance_offset_sgpr != -1) {
            instance_offset = info.user_data[fetch_shader.instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}

void Rasterizer::EliminateFastClear() {
    auto& col_buf = liverpool->regs.color_buffers[0];
    if (!col_buf || !col_buf.info.fast_clear) {
        return;
    }
    VideoCore::TextureCache::ImageDesc desc(col_buf, liverpool->last_cb_extent[0]);
    const auto image_id = texture_cache.FindImage(desc);
    const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
    if (!texture_cache.IsMetaCleared(col_buf.CmaskAddress(), col_buf.view.slice_start)) {
        return;
    }
    for (u32 slice = col_buf.view.slice_start; slice <= col_buf.view.slice_max; ++slice) {
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);
    }
    auto& image = texture_cache.GetImage(image_id);
    const auto clear_value = LiverpoolToVK::ColorBufferClearValue(col_buf);

    ScopeMarkerBegin(fmt::format("EliminateFastClear:MRT={:#x}:M={:#x}", col_buf.Address(),
                                 col_buf.CmaskAddress()));
    runtime.ClearImage(&image, desc.view_info.range, clear_value);
    ScopeMarkerEnd();
}

static u32 GetRasterStream(const AmdGpu::Regs& regs) {
    const auto& config = regs.vgt_strmout_config;
    if (!config.use_rast_stream_mask)
        return config.rast_stream;
    const u32 mask = config.rast_stream_mask;
    return mask && std::has_single_bit(mask) ? std::countr_zero(mask) : 4u;
}

static bool UsesPointSprites(const AmdGpu::Regs& regs) {
    const u32 interp_control = regs.reg_array[0xA1B5]; // SPI_INTERP_CONTROL_0
    if (!(interp_control & 2u))
        return false;
    const auto stage = regs.stage_enable.raw;
    const bool geometry = stage == AmdGpu::ShaderStageEnable::EsGs ||
                          stage == AmdGpu::ShaderStageEnable::LsHsEsGs;
    const bool tessellation = stage == AmdGpu::ShaderStageEnable::LsHs;
    const u32 raster_stream = GetRasterStream(regs);
    const bool points = geometry
                            ? raster_stream < 4 &&
                                  regs.vgt_gs_out_prim_type.GetPrimitiveType(raster_stream) ==
                                      AmdGpu::GsOutputPrimitiveType::PointList
                        : tessellation ? regs.tess_config.topology ==
                                             AmdGpu::TessellationTopology::Point
                                       : regs.primitive_type == AmdGpu::PrimitiveType::PointList;
    return points && std::ranges::any_of(
                         std::span{regs.ps_inputs}.first(
                             std::min<std::size_t>(regs.num_interp, regs.ps_inputs.size())),
                         [](const auto& input) { return input.point_sprite; });
}

static bool NativePrimitiveRestartSupported(AmdGpu::PrimitiveType type,
                                             bool list_restart_supported,
                                             bool patch_restart_supported) {
    const auto topology = LiverpoolToVK::PrimitiveType(type);
    const bool list_topology = topology == vk::PrimitiveTopology::ePointList ||
                               topology == vk::PrimitiveTopology::eLineList ||
                               topology == vk::PrimitiveTopology::eTriangleList ||
                               topology == vk::PrimitiveTopology::eLineListWithAdjacency ||
                               topology == vk::PrimitiveTopology::eTriangleListWithAdjacency;
    const bool patch_topology = type == AmdGpu::PrimitiveType::PatchPrimitive ||
                                type == AmdGpu::PrimitiveType::QuadList ||
                                type == AmdGpu::PrimitiveType::RectList;
    return (list_restart_supported || !list_topology) &&
           (patch_restart_supported || !patch_topology);
}

static u32 GuestPrimitiveRestartIndex(const AmdGpu::Regs& regs) {
    return regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16
               ? regs.primitive_restart_index & 0xffffu
               : regs.primitive_restart_index;
}

static u32 FixedPrimitiveRestartIndex(const AmdGpu::Regs& regs) {
    return regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16
               ? 0xffffu
               : 0xffffffffu;
}

void Rasterizer::Draw(bool is_indexed, u32 index_offset) {
    RENDERER_TRACE;

    FlushPeriodically();
    scheduler.PopPendingOperations();

    if (!FilterDraw()) {
        return;
    }

    const auto& regs = liverpool->regs;
    if (is_indexed && !ValidateNativeIndexBuffer(index_offset, regs.num_indices)) {
        // A null or truncated native index buffer changes invalid guest reads
        // into arbitrary zero/short draws. The virtual assembler is the only
        // path that can apply the guest index and restart rules here.
        TryVirtualGraphics(is_indexed, index_offset, nullptr, true);
        return;
    }
    const bool nonstandard_restart =
        is_indexed && (regs.enable_primitive_restart & 1) &&
        GuestPrimitiveRestartIndex(regs) != FixedPrimitiveRestartIndex(regs);
    if (nonstandard_restart) {
        // Vulkan's fixed-index primitive-restart path cannot represent an
        // arbitrary guest restart value. The virtual assembler already
        // removes the marker before building strips, fans, and adjacency
        // primitives, so do not let the native path reinterpret it as a
        // vertex index (or hit the native assertion below).
        TryVirtualGraphics(is_indexed, index_offset, nullptr, true);
        return;
    }
    if (is_indexed && (regs.enable_primitive_restart & 1) &&
        !NativePrimitiveRestartSupported(regs.primitive_type,
                                         instance.IsListRestartSupported(),
                                         instance.IsPatchListRestartSupported())) {
        // Standard fixed restart values still need the Vulkan list/patch
        // feature. The virtual assembler handles both marker classes.
        TryVirtualGraphics(is_indexed, index_offset, nullptr, true);
        return;
    }
    const bool point_sprites = UsesPointSprites(regs);
    if (regs.vs_output_control.use_vtx_viewport_idx &&
        TryVirtualGraphics(is_indexed, index_offset, nullptr, true)) {
        return;
    }
    if (point_sprites && TryVirtualGraphics(is_indexed, index_offset))
        return;
    const auto [pipeline, requires_virtual_execution] = pipeline_cache.GetGraphicsPipeline();
    if (!pipeline) {
        if (requires_virtual_execution)
            TryVirtualGraphics(is_indexed, index_offset, nullptr, true);
        return;
    }

    PrepareRenderState(pipeline);
    if (!BindResources(pipeline)) {
        // Resource binding can reject a native descriptor after the pipeline
        // itself compiled successfully.  Do not turn that rejection into a
        // silently dropped draw: the virtual replay owns the guest resource
        // contract and can either execute it or report an explicit failure.
        TryVirtualGraphics(is_indexed, index_offset, nullptr, true);
        return;
    }
    if (!BindVertexBuffers(pipeline)) {
        TryVirtualGraphics(is_indexed, index_offset, nullptr, true);
        return;
    }
    const auto state = BeginRendering(pipeline);

    if (is_indexed) {
        BindIndexBuffer(index_offset);
    }

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    pipeline->BindResources(set_writes, push_data);
    UpdateDynamicState(pipeline, is_indexed);
    scheduler.BeginRendering(state);

    const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto& fetch_shader = pipeline->GetFetchShader();
    const auto [vertex_offset, instance_offset] = GetDrawOffsets(regs, vs_info, fetch_shader);

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline->Handle());

    if (is_indexed) {
        cmdbuf.drawIndexed(regs.num_indices, regs.num_instances.NumInstances(), 0,
                           s32(vertex_offset), instance_offset);
    } else {
        cmdbuf.draw(regs.num_indices, regs.num_instances.NumInstances(), vertex_offset,
                    instance_offset);
    }
    DebugState.IncDrawCall();

    ResetBindings(false);
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride,
                              u32 max_count, VAddr count_address, u16 vertex_sgpr_offset,
                              u16 instance_sgpr_offset) {
    RENDERER_TRACE;

    FlushPeriodically();
    scheduler.PopPendingOperations();

    if (!FilterDraw()) {
        return;
    }

    const DrawIndirectParams params = {
        .vertex_sgpr_offset = vertex_sgpr_offset,
        .instance_sgpr_offset = instance_sgpr_offset,
        .is_indirect = true,
    };
    const auto try_virtual = [&](bool force_virtual) {
        if (!max_count || !arg_address ||
            offset > std::numeric_limits<VAddr>::max() - arg_address)
            return false;
        const VirtualIndirectDraw indirect{arg_address + offset, count_address, stride,
                                           max_count, vertex_sgpr_offset, instance_sgpr_offset};
        return TryVirtualGraphics(is_indexed, 0, &indirect, force_virtual);
    };
    const auto indirect_bytes =
        Shader::Replay::IndirectArgumentBytes(max_count, stride, is_indexed);
    if (!indirect_bytes || *indirect_bytes > std::numeric_limits<u32>::max() || !max_count ||
        !arg_address || offset > std::numeric_limits<VAddr>::max() - arg_address) {
        try_virtual(true);
        return;
    }
    const VAddr indirect_address = arg_address + offset;
    if (MappedSize(indirect_address, *indirect_bytes) < *indirect_bytes ||
        (count_address && MappedSize(count_address, sizeof(u32)) < sizeof(u32))) {
        try_virtual(true);
        return;
    }
    const auto& regs = liverpool->regs;
    if (is_indexed && !ValidateNativeIndexBuffer(0, regs.max_index_size)) {
        try_virtual(true);
        return;
    }
    const bool nonstandard_restart =
        is_indexed && (regs.enable_primitive_restart & 1) &&
        GuestPrimitiveRestartIndex(regs) != FixedPrimitiveRestartIndex(regs);
    if (nonstandard_restart) {
        // Indirect draws use the same guest index stream and the same
        // virtual restart handling as direct draws. Keep the native Vulkan
        // path out of this case because its fixed restart value is not the
        // guest register value.
        try_virtual(true);
        return;
    }
    if (is_indexed && (regs.enable_primitive_restart & 1) &&
        !NativePrimitiveRestartSupported(regs.primitive_type,
                                         instance.IsListRestartSupported(),
                                         instance.IsPatchListRestartSupported())) {
        try_virtual(true);
        return;
    }
    const bool point_sprites = UsesPointSprites(liverpool->regs);
    if (liverpool->regs.vs_output_control.use_vtx_viewport_idx && try_virtual(true)) {
        return;
    }
    if (point_sprites && try_virtual(false))
        return;
    const auto [pipeline, requires_virtual_execution] = pipeline_cache.GetGraphicsPipeline(params);
    if (!pipeline) {
        if (requires_virtual_execution)
            try_virtual(true);
        return;
    }

    PrepareRenderState(pipeline);
    if (!BindResources(pipeline)) {
        // Keep indirect draws on the same fallback path as direct draws when
        // native resource binding cannot represent the guest descriptors.
        try_virtual(true);
        return;
    }
    if (!BindVertexBuffers(pipeline)) {
        try_virtual(true);
        return;
    }
    const auto state = BeginRendering(pipeline);

    if (is_indexed) {
        BindIndexBuffer(0, true);
    }

    const u32 size = static_cast<u32>(*indirect_bytes);
    const auto [buffer, base] = buffer_cache.ObtainBuffer(indirect_address, size);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, size);
    bound_buffers.emplace_back(buffer, base, size, vk::AccessFlagBits2::eIndirectCommandRead);

    const VideoCore::Buffer* count_buffer;
    u64 count_offset;
    if (count_address != 0) {
        std::tie(count_buffer, count_offset) = buffer_cache.ObtainBuffer(count_address, 4);
        needs_barrier |= runtime.IsBufferAccessed(count_buffer, count_offset, 4);
        bound_buffers.emplace_back(count_buffer, count_offset, 4,
                                   vk::AccessFlagBits2::eIndirectCommandRead);
    }

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    pipeline->BindResources(set_writes, push_data);
    UpdateDynamicState(pipeline, is_indexed);
    scheduler.BeginRendering(state);

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline->Handle());

    if (is_indexed) {
        if (count_address != 0) {
            cmdbuf.drawIndexedIndirectCount(buffer->Handle(), base, count_buffer->Handle(),
                                            count_offset, max_count, stride);
        } else {
            cmdbuf.drawIndexedIndirect(buffer->Handle(), base, max_count, stride);
        }
        DebugState.IncDrawCall();
    } else {
        if (count_address != 0) {
            cmdbuf.drawIndirectCount(buffer->Handle(), base, count_buffer->Handle(), count_offset,
                                     max_count, stride);
        } else {
            cmdbuf.drawIndirect(buffer->Handle(), base, max_count, stride);
        }
        DebugState.IncDrawCall();
    }

    ResetBindings(false);
}

namespace {

enum class VirtualGraphicsMode { Auto, Disabled, Enabled };

VirtualGraphicsMode ParseVirtualGraphicsMode(const char* value) {
    if (!value || std::string_view(value) == "auto")
        return VirtualGraphicsMode::Auto;
    if (std::string_view(value) == "1")
        return VirtualGraphicsMode::Enabled;
    return VirtualGraphicsMode::Disabled;
}

// Called only after native pipeline selection explicitly requests virtual
// execution. On a non-Wave64 GPU, replay a rejected draw rather than dropping
// it unconditionally. The native fast path never reaches this policy.
// The replay profile remains experimental until verified against PS4 hardware.
bool VirtualGraphicsEnabled(u32 subgroup_size) {
    static const auto mode = [] {
#ifdef _MSC_VER
        char* value = nullptr;
        size_t length = 0;
        const auto error = _dupenv_s(&value, &length, "SHADPS4_EXPERIMENTAL_VIRTUAL_GRAPHICS");
        const auto result = error ? VirtualGraphicsMode::Disabled : ParseVirtualGraphicsMode(value);
        std::free(value);
        return result;
#else
        return ParseVirtualGraphicsMode(std::getenv("SHADPS4_EXPERIMENTAL_VIRTUAL_GRAPHICS"));
#endif
    }();
    if (mode == VirtualGraphicsMode::Disabled)
        return false;
    if (mode == VirtualGraphicsMode::Enabled)
        return true;
    return subgroup_size != 0 && subgroup_size != Shader::Virtual::Width;
}

// An explicit experiment can use a captured physical base/count
// without assuming a particular Liverpool VMID or privileged register
// mapping. The default remains the original dispatch-private partition.
std::optional<Shader::Virtual::GwsPartition> ExperimentalGwsPartition() {
    using Partition = Shader::Virtual::GwsPartition;
    static const auto partition = []() -> std::optional<Partition> {
        const auto parse = [](std::string_view text) -> std::optional<Partition> {
            const auto separator = text.find(':');
            if (separator == std::string_view::npos || separator == 0 ||
                separator + 1 == text.size())
                return std::nullopt;
            Partition result;
            const auto* middle = text.data() + separator;
            const auto* end = text.data() + text.size();
            const auto base = std::from_chars(text.data(), middle, result.base);
            const auto count = std::from_chars(middle + 1, end, result.count);
            if (base.ec != std::errc{} || base.ptr != middle ||
                count.ec != std::errc{} || count.ptr != end || !result.Valid())
                return std::nullopt;
            return result;
        };
#ifdef _WIN32
        char* value = nullptr;
        size_t length = 0;
        const auto error = _dupenv_s(&value, &length,
                                    "SHADPS4_EXPERIMENTAL_VIRTUAL_GWS_PARTITION");
        const auto result = error ? std::optional<Partition>{} :
                            value ? parse(value) : std::optional<Partition>{Partition{}};
        std::free(value);
        return result;
#else
        const char* value = std::getenv("SHADPS4_EXPERIMENTAL_VIRTUAL_GWS_PARTITION");
        return value ? parse(value) : std::optional<Partition>{Partition{}};
#endif
    }();
    return partition;
}

std::optional<Shader::Virtual::GwsPartition> QueueGwsPartition(Rasterizer& rasterizer,
                                                               u32 queue_id,
                                                               bool guest_gws_used) {
    using Partition = Shader::Virtual::GwsPartition;
    if (!guest_gws_used)
        return ExperimentalGwsPartition();
    u32 base{}, count{};
    bool register_state_seen{};
    if (!rasterizer.ResolveVirtualGwsAllocation(queue_id, base, count, register_state_seen))
        return std::nullopt;
    return register_state_seen ? std::optional<Partition>{Partition{base, count}}
                              : ExperimentalGwsPartition();
}

u64 GwsResourceMask(Shader::Virtual::GwsPartition partition) {
    if (!partition.Valid())
        return 0;
    const u64 bits = partition.count == Shader::Virtual::GwsMaxResources
                         ? ~u64{}
                         : (u64{1} << partition.count) - 1;
    return bits << partition.base;
}

std::optional<std::array<u32, 2>> QueueGdsAllocation(Rasterizer& rasterizer, u32 queue_id,
                                                     u32 gds_words) {
    u32 base_words{}, size_words{};
    bool register_state_seen{};
    if (!rasterizer.ResolveVirtualGdsAllocation(queue_id, base_words, size_words,
                                                register_state_seen))
        return std::nullopt;
    if (!register_state_seen)
        return std::array<u32, 2>{0, 0};
    if (size_words > gds_words || base_words > gds_words - size_words)
        return std::nullopt;
    // GFX7 VMID base/size fields are recorded in dwords. Carry byte offsets
    // in the existing raw GDS binding descriptor for both executors.
    return std::array<u32, 2>{base_words * sizeof(u32), size_words * sizeof(u32)};
}

struct GraphicsStaging {
    StagingBufferPool& pool;
    StagingBufferRef ref;
    ~GraphicsStaging() {
        if (ref.buffer)
            pool.FreeDeferred(ref);
    }
};

// FMASK is a tiled metadata surface, not a color image.  Virtual image
// instructions still need a deterministic scalar representation, so decode
// each guest coverage entry into the two packed sample-map words returned by
// the GCN FMASK image read.  The virtual image ABI still reserves four words
// per texel, so the unused words are zero.  Keeping the low and high halves
// separate is important for 16-coverage formats: dropping the upper eight
// nibbles makes a 16x MSAA map look valid while silently selecting the wrong
// fragment for every sample in the upper half.
struct VirtualFmaskImage {
    using Layout = Shader::Virtual::ImageSnapshotLayout;

    Layout layout;
    VideoCore::ImageInfo tiling;
    Shader::Fragment::EqaaMapEncoding encoding;
    AmdGpu::CompMapping selection;
    u32 base_layer{};

    static std::optional<VirtualFmaskImage> Describe(const AmdGpu::Image& sharp) {
        if (!sharp.Valid() || !sharp.Address() || sharp.base_level || sharp.min_lod ||
            sharp.pow2pad || sharp.interlaced || sharp.compression_en ||
            sharp.color_transform || sharp.alt_tile_mode ||
            sharp.GetNumberFmt() != AmdGpu::NumberFormat::Uint ||
            sharp.GetTileMode() != AmdGpu::TileMode::Thin2DThin)
            return std::nullopt;
        const auto type = sharp.GetType();
        const bool msaa = type == AmdGpu::ImageType::Color2DMsaa ||
                          type == AmdGpu::ImageType::Color2DMsaaArray;
        const bool array = type == AmdGpu::ImageType::Color2DArray ||
                           type == AmdGpu::ImageType::Color2DMsaaArray;
        if ((!array && type != AmdGpu::ImageType::Color2D &&
             type != AmdGpu::ImageType::Color2DMsaa) ||
            (!msaa && sharp.last_level) || (msaa && sharp.last_level > 4))
            return std::nullopt;
        const u32 layers = sharp.NumLayers();
        if (sharp.base_array > sharp.last_array || sharp.last_array >= layers ||
            (!array && (layers != 1 || sharp.base_array || sharp.last_array)))
            return std::nullopt;
        const auto format = AmdGpu::FmaskFormat::FromDataFormat(sharp.GetDataFmt());
        // All PS4 FMASK encodings use a power-of-two coverage count from 2
        // through 16.  The packed snapshot reserves two dwords, so lower
        // coverage formats simply leave the unused nibbles at zero.
        if (!format || format->coverage < 2 ||
            (msaa && sharp.last_level != std::countr_zero(format->coverage)))
            return std::nullopt;
        const Shader::Fragment::EqaaMapEncoding encoding{format->coverage, format->fragments,
                                                         format->EntryBits()};
        const auto layout = Layout::Create(sharp.width + 1, sharp.height + 1,
                                           sharp.last_array - sharp.base_array + 1,
                                           array ? Layout::Kind::Array2D : Layout::Kind::Image2D,
                                           1);
        if (!layout || sharp.Pitch() < layout->width)
            return std::nullopt;
        VideoCore::ImageInfo info{};
        info.tile_mode = sharp.GetTileMode();
        info.array_mode = AmdGpu::ArrayMode::Array2DTiledThin1;
        const u32 bpp = encoding.Bytes() * 8;
        const auto macro = AmdGpu::CalculateMacrotileMode(info.tile_mode, bpp, 1);
        const u32 alignment = VideoCore::hw_pipe_interleave * AmdGpu::GetNumBanks(macro) *
                              AmdGpu::GetPipeCount(AmdGpu::GetPipeConfig(info.tile_mode));
        if (!alignment || sharp.Address() % alignment)
            return std::nullopt;
        const auto [pitch, height, slice_bytes] = VideoCore::ImageSizeMacroTiled(
            sharp.Pitch(), layout->height, bpp, 1, info.tile_mode, false);
        constexpr u64 limit = 32 * 1024 * 1024;
        const u64 bytes = u64{slice_bytes} * layers;
        if (pitch != sharp.Pitch() || !bytes || bytes > limit)
            return std::nullopt;
        info.props.is_tiled = true;
        info.type = sharp.GetType();
        info.resources = {1, static_cast<u16>(layers)};
        info.size = {layout->width, layout->height, 1};
        info.num_bits = bpp;
        info.num_samples = 1;
        info.pitch = pitch;
        info.guest_address = sharp.Address();
        info.guest_size = static_cast<u32>(bytes);
        info.mips_layout[0] = {info.guest_size, pitch, height, 0};
        return VirtualFmaskImage{*layout, info, encoding, sharp.DstSelect(),
                                 static_cast<u32>(sharp.base_array)};
    }

    bool Accepts(const Shader::Virtual::Instruction& inst) const {
        namespace V = Shader::Virtual;
        if (inst.op != V::Op::ImageLoad2D)
            return false;
        const V::Mask dmask = inst.imm & 15u;
        const bool array = (inst.imm & V::ImageArrayView) != 0;
        const bool dimensions = (inst.imm & V::ImageQueryDimensions) != 0;
        const bool lod = (inst.imm & V::ImageQueryLod) != 0;
        const bool sampled = (inst.imm & 16u) != 0;
        const V::Mask raw_flags = 15u | V::ImageArrayView;
        const V::Mask dimension_flags = raw_flags | V::ImageQueryDimensions;
        const V::Mask lod_flags = raw_flags | 16u | 65536u | V::ImageQueryLod;
        if (!dmask || array != layout.IsArray() || (dimensions && lod) ||
            (dimensions ? ((inst.imm & ~dimension_flags) != 0)
                        : lod ? ((inst.imm & ~lod_flags) != 0) || !sampled ||
                                     !(inst.imm & 65536u) || (dmask & ~3u)
                              : ((inst.imm & ~raw_flags) != 0) || sampled))
            return false;
        for (u32 c = 0; c < 4; ++c)
            if ((inst.imm & (1u << c)) && selection.Get(c) != AmdGpu::CompSwizzle::Red)
                return false;
        return true;
    }

    bool Pack(std::span<const u8> raw, std::span<u32> out) const {
        namespace F = Shader::Fragment;
        if (out.size() != layout.words || raw.size() != tiling.guest_size ||
            encoding.coverage > 16 || encoding.bits > 4)
            return false;
        const auto& mip = tiling.mips_layout[0];
        const u32 entry_bytes = encoding.Bytes();
        for (u32 layer = 0; layer < layout.slices; ++layer) {
            for (u32 y = 0; y < layout.height; ++y) {
                for (u32 x = 0; x < layout.width; ++x) {
                    const auto address =
                        ((u64{base_layer + layer} * mip.height + y) * mip.pitch + x) * entry_bytes;
                    if (address > raw.size() || entry_bytes > raw.size() - address)
                        return false;
                    u64 packed{};
                    for (u32 byte = 0; byte < entry_bytes; ++byte)
                        packed |= u64{raw[address + byte]} << (byte * 8);
                    const auto map = F::DecodeEqaaMap(packed, encoding.coverage, encoding.slots,
                                                      encoding.bits);
                    if (!map)
                        return false;
                    u32 low{}, high{};
                    for (u32 sample = 0; sample < encoding.coverage; ++sample) {
                        const u32 value = (*map)[sample];
                        if (value >= 16)
                            return false;
                        if (sample < 8)
                            low |= value << (sample * 4);
                        else
                            high |= value << ((sample - 8) * 4);
                    }
                    const auto base = *layout.Texel(0, x, y, layer);
                    out[base] = low;
                    out[base + 1] = high;
                    out[base + 2] = 0;
                    out[base + 3] = 0;
                }
            }
        }
        const auto header = layout.Header();
        std::ranges::copy(std::span{header}.first(layout.HeaderWords()), out.begin());
        return true;
    }

    bool PackKnownClear(std::span<u32> out) const {
        if (out.size() != layout.words || !layout.words)
            return false;
        std::ranges::fill(out, 0u);
        const auto header = layout.Header();
        std::ranges::copy(std::span{header}.first(layout.HeaderWords()), out.begin());
        return true;
    }
};

// Image snapshots expose view-relative coordinates to the virtual Wave64
// executors. Keep the physical subresource range separate from that layout so
// downloads and uploads never touch mip levels or layers outside the view.
struct VirtualImageSubresourceView {
    u32 base_mip;
    u32 mip_count;
    u32 base_layer;
    u32 layer_count;
    u32 width;
    u32 height;
    u32 depth = 1;

    static std::optional<VirtualImageSubresourceView> Describe(const AmdGpu::Image& sharp) {
        const auto type = sharp.GetType();
        const bool one_d = type == AmdGpu::ImageType::Color1D ||
                           type == AmdGpu::ImageType::Color1DArray;
        const bool array = type == AmdGpu::ImageType::Color2DArray ||
                           type == AmdGpu::ImageType::Color1DArray;
        const bool cube = type == AmdGpu::ImageType::Cube;
        if ((!one_d && type != AmdGpu::ImageType::Color2D && !array && !cube) ||
            (one_d && sharp.height != 0))
            return std::nullopt;
        const u32 backing_levels = sharp.NumLevels();
        const u32 backing_layers = sharp.NumLayers();
        const u32 base_mip = sharp.base_level;
        const u32 base_layer = sharp.base_array;
        const u32 last_layer = sharp.last_array;
        // Do not use NumViewLevels/NumViewLayers alone: they clamp invalid
        // descriptors to one subresource, which would alias the backing.
        if (!backing_levels || backing_levels != sharp.last_level + 1 ||
            base_mip >= backing_levels || base_layer > last_layer ||
            last_layer >= backing_layers ||
            (!array && !cube && (base_layer || last_layer || backing_layers != 1)))
            return std::nullopt;
        const u32 layers = last_layer - base_layer + 1;
        if (cube && (base_layer % 6 || layers % 6))
            return std::nullopt;
        // Resource min_lod is not rebased by the virtual sampling ABI.
        if (sharp.min_lod && (base_mip || base_layer || layers != backing_layers))
            return std::nullopt;
        return VirtualImageSubresourceView{
            base_mip, backing_levels - base_mip, base_layer, layers,
            std::max(1u, static_cast<u32>(sharp.width + 1) >> base_mip),
            std::max(1u, static_cast<u32>(sharp.height + 1) >> base_mip)};
    }
};

// Canonical read-only texture transfer shared by graphics replay and the
// ordinary compute fallback. The backing allocation and the visible view
// are different objects: copy only visible subresources, but validate the
// complete backing before any download. No writeback uses this conversion.
struct VirtualSampledImage {
    using Desc = VideoCore::TextureCache::ImageDesc;
    using Layout = Shader::Virtual::ImageSnapshotLayout;
    using Info = decltype(std::declval<Desc>().info);

    struct Format {
        std::optional<Shader::Virtual::Texture::BlockFormat> compressed;
        std::optional<Shader::Virtual::Texture::LinearFormat> linear;
        bool srgb{};

        static std::optional<Format> Describe(vk::Format format) {
            namespace Tex = Shader::Virtual::Texture;
            std::optional<Tex::BlockFormat> compressed;
            std::optional<Tex::LinearFormat> linear;
            bool srgb = false;
            switch (format) {
            case vk::Format::eR8Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 8, 1);
                break;
            case vk::Format::eR8Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 8, 1);
                break;
            case vk::Format::eR8G8Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 8, 2);
                break;
            case vk::Format::eR8G8Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 8, 2);
                break;
            case vk::Format::eR8G8B8A8Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 8, 4);
                break;
            case vk::Format::eR8G8B8A8Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 8, 4);
                break;
            case vk::Format::eR16Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 16, 1);
                break;
            case vk::Format::eR16Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 16, 1);
                break;
            case vk::Format::eR16G16Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 16, 2);
                break;
            case vk::Format::eR16G16Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 16, 2);
                break;
            case vk::Format::eR16G16B16A16Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 16, 4);
                break;
            case vk::Format::eR16G16B16A16Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 16, 4);
                break;
            case vk::Format::eR32Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 32, 1);
                break;
            case vk::Format::eR32Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 32, 1);
                break;
            case vk::Format::eR32G32Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 32, 2);
                break;
            case vk::Format::eR32G32Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 32, 2);
                break;
            case vk::Format::eR32G32B32Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 32, 3);
                break;
            case vk::Format::eR32G32B32Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 32, 3);
                break;
            case vk::Format::eR32G32B32A32Uint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Uint, 32, 4);
                break;
            case vk::Format::eR32G32B32A32Sint:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Sint, 32, 4);
                break;
            case vk::Format::eA2B10G10R10UintPack32:
                linear = Tex::A2B10G10R10Uint;
                break;
            case vk::Format::eA2B10G10R10SintPack32:
                linear = Tex::A2B10G10R10Sint;
                break;
            case vk::Format::eR8Unorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 8, 1);
                break;
            case vk::Format::eR8Snorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Snorm, 8, 1);
                break;
            case vk::Format::eR8G8Unorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 8, 2);
                break;
            case vk::Format::eR8G8Snorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Snorm, 8, 2);
                break;
            case vk::Format::eR8G8B8A8Unorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 8, 4);
                break;
            case vk::Format::eR8G8B8A8Snorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Snorm, 8, 4);
                break;
            case vk::Format::eD16Unorm:
            case vk::Format::eR16Unorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 16, 1);
                break;
            case vk::Format::eR16Snorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Snorm, 16, 1);
                break;
            case vk::Format::eR16Sfloat:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Float16, 16, 1);
                break;
            case vk::Format::eR16G16Unorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 16, 2);
                break;
            case vk::Format::eR16G16Snorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Snorm, 16, 2);
                break;
            case vk::Format::eR16G16Sfloat:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Float16, 16, 2);
                break;
            case vk::Format::eR16G16B16A16Unorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 16, 4);
                break;
            case vk::Format::eR16G16B16A16Snorm:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Snorm, 16, 4);
                break;
            case vk::Format::eR16G16B16A16Sfloat:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Float16, 16, 4);
                break;
            case vk::Format::eD32Sfloat:
            case vk::Format::eR32Sfloat:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Float32, 32, 1);
                break;
            case vk::Format::eR32G32Sfloat:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Float32, 32, 2);
                break;
            case vk::Format::eR32G32B32Sfloat:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Float32, 32, 3);
                break;
            case vk::Format::eR32G32B32A32Sfloat:
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Float32, 32, 4);
                break;
            case vk::Format::eR8Srgb:
                srgb = true;
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 8, 1);
                break;
            case vk::Format::eR8G8Srgb:
                srgb = true;
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 8, 2);
                break;
            case vk::Format::eR8G8B8A8Srgb:
                srgb = true;
                linear = Tex::PlainFormat(Tex::ComponentEncoding::Unorm, 8, 4);
                break;
            case vk::Format::eR5G6B5UnormPack16:
                linear = Tex::R5G6B5Unorm;
                break;
            case vk::Format::eA1R5G5B5UnormPack16:
                linear = Tex::A1R5G5B5Unorm;
                break;
            case vk::Format::eR5G5B5A1UnormPack16:
                linear = Tex::R5G5B5A1Unorm;
                break;
            case vk::Format::eB4G4R4A4UnormPack16:
                linear = Tex::B4G4R4A4Unorm;
                break;
            case vk::Format::eA2B10G10R10UnormPack32:
                linear = Tex::A2B10G10R10Unorm;
                break;
            case vk::Format::eA2B10G10R10SnormPack32:
                linear = Tex::A2B10G10R10Snorm;
                break;
            case vk::Format::eB10G11R11UfloatPack32:
                linear = Tex::B10G11R11Float;
                break;
            case vk::Format::eE5B9G9R9UfloatPack32:
                linear = Tex::E5B9G9R9Float;
                break;
            case vk::Format::eBc1RgbSrgbBlock:
                srgb = true;
                [[fallthrough]];
            case vk::Format::eBc1RgbUnormBlock:
                compressed = Tex::BlockFormat::BC1Rgb;
                break;
            case vk::Format::eBc1RgbaSrgbBlock:
                srgb = true;
                [[fallthrough]];
            case vk::Format::eBc1RgbaUnormBlock:
                compressed = Tex::BlockFormat::BC1Rgba;
                break;
            case vk::Format::eBc2SrgbBlock:
                srgb = true;
                [[fallthrough]];
            case vk::Format::eBc2UnormBlock:
                compressed = Tex::BlockFormat::BC2;
                break;
            case vk::Format::eBc3SrgbBlock:
                srgb = true;
                [[fallthrough]];
            case vk::Format::eBc3UnormBlock:
                compressed = Tex::BlockFormat::BC3;
                break;
            case vk::Format::eBc4UnormBlock:
                compressed = Tex::BlockFormat::BC4U;
                break;
            case vk::Format::eBc4SnormBlock:
                compressed = Tex::BlockFormat::BC4S;
                break;
            case vk::Format::eBc5UnormBlock:
                compressed = Tex::BlockFormat::BC5U;
                break;
            case vk::Format::eBc5SnormBlock:
                compressed = Tex::BlockFormat::BC5S;
                break;
            case vk::Format::eBc6HUfloatBlock:
                compressed = Tex::BlockFormat::BC6U;
                break;
            case vk::Format::eBc6HSfloatBlock:
                compressed = Tex::BlockFormat::BC6S;
                break;
            case vk::Format::eBc7SrgbBlock:
                srgb = true;
                [[fallthrough]];
            case vk::Format::eBc7UnormBlock:
                compressed = Tex::BlockFormat::BC7;
                break;
            default:
                return std::nullopt;
            }
            if (bool(compressed) == bool(linear) || (linear && !linear->Valid()))
                return std::nullopt;
            return Format{compressed, linear, srgb};
        }

        bool Integer() const {
            return linear && linear->Integer();
        }

        bool ReinterpretPackedInteger(AmdGpu::DataFormat data_format,
                                      AmdGpu::NumberFormat number_format) {
            namespace Tex = Shader::Virtual::Texture;
            if (!AmdGpu::IsInteger(number_format))
                return true;
            if (!linear || compressed || srgb || linear->bytes != 2)
                return false;

            // Vulkan exposes the guest's 16-bit packed integer textures with
            // normalized VkFormats. Keep their physical field positions, but
            // decode each field as an integer before applying the guest
            // descriptor swizzle. The packed VkFormat mapping is deliberately
            // checked against the guest data format to avoid reinterpreting an
            // unrelated two-byte image.
            constexpr std::array<unsigned, 3> rgb565_bits{5, 6, 5};
            constexpr std::array<unsigned, 3> rgb565_offsets{11, 5, 0};
            constexpr std::array<unsigned, 4> rgba5551_bits{5, 5, 5, 1};
            constexpr std::array<unsigned, 4> argb1555_offsets{10, 5, 0, 15};
            constexpr std::array<unsigned, 4> rgba5551_offsets{11, 6, 1, 0};
            constexpr std::array<unsigned, 4> rgba4444_bits{4, 4, 4, 4};
            constexpr std::array<unsigned, 4> bgra4444_offsets{4, 8, 12, 0};

            unsigned components = 0;
            const unsigned* bits = nullptr;
            const unsigned* offsets = nullptr;
            switch (data_format) {
            case AmdGpu::DataFormat::Format5_6_5:
                components = 3;
                bits = rgb565_bits.data();
                offsets = rgb565_offsets.data();
                break;
            case AmdGpu::DataFormat::Format1_5_5_5:
                components = 4;
                bits = rgba5551_bits.data();
                offsets = argb1555_offsets.data();
                break;
            case AmdGpu::DataFormat::Format5_5_5_1:
                components = 4;
                bits = rgba5551_bits.data();
                offsets = rgba5551_offsets.data();
                break;
            case AmdGpu::DataFormat::Format4_4_4_4:
                components = 4;
                bits = rgba4444_bits.data();
                offsets = bgra4444_offsets.data();
                break;
            default:
                return true;
            }
            if (linear->Components() != components)
                return false;
            const auto encoding = number_format == AmdGpu::NumberFormat::Sint
                                      ? Tex::ComponentEncoding::Sint
                                      : Tex::ComponentEncoding::Uint;
            for (unsigned channel = 0; channel < components; ++channel) {
                auto& field = linear->fields[channel];
                if (field.encoding != Tex::ComponentEncoding::Unorm ||
                    field.width != bits[channel] || field.offset != offsets[channel])
                    return false;
                field.encoding = encoding;
            }
            return true;
        }

        u64 LayerBytes(u32 width, u32 height) const {
            namespace Tex = Shader::Virtual::Texture;
            if (compressed)
                return u64{(width + 3) / 4} * ((height + 3) / 4) * Tex::BlockBytes(*compressed);
            return u64{width} * height * linear->bytes;
        }

        bool Decode(u32 width, u32 height, std::span<const u8> source,
                    std::span<u32> destination, u16 mapping) const {
            namespace Tex = Shader::Virtual::Texture;
            const bool decoded = compressed
                                     ? Tex::DecodeImage(*compressed, width, height, source, destination)
                                     : Tex::DecodeLinearImage(*linear, width, height, source,
                                                              destination);
            return decoded && (!srgb || Tex::LinearizeSrgbImage(destination)) &&
                   Tex::SwizzleRgba32f(destination, mapping, Integer());
        }
    };

    Desc desc;
    Info expected;
    Layout layout;
    Format format;
    u32 base_mip;
    u32 base_layer;
    u16 swizzle;
    bool fixed_border;
    bool depth;

    static std::optional<VirtualSampledImage> Describe(const std::array<u32, 8>& descriptor,
                                                       bool depth = false) {
        namespace V = Shader::Virtual;
        const auto sharp = std::bit_cast<AmdGpu::Image>(descriptor);
        const auto type = sharp.GetType();
        const bool one_d = type == AmdGpu::ImageType::Color1D ||
                           type == AmdGpu::ImageType::Color1DArray;
        const bool array = type == AmdGpu::ImageType::Color2DArray ||
                           type == AmdGpu::ImageType::Color1DArray;
        const bool volume = type == AmdGpu::ImageType::Color3D;
        const bool cube = type == AmdGpu::ImageType::Cube;
        const bool layered = array || cube;
        const bool image_flat = type == AmdGpu::ImageType::Color2D || array || one_d;
        auto view = image_flat || cube ? VirtualImageSubresourceView::Describe(sharp)
                                       : std::nullopt;
        const u32 backing_slices = layered ? sharp.NumLayers() : volume ? sharp.depth + 1 : 1;
        if (!sharp.Valid() || !sharp.Address() || (!image_flat && !volume && !cube) ||
            ((image_flat || cube) && !view) || backing_slices > 16384 ||
            (!image_flat && !cube && !volume && (sharp.base_level || sharp.base_array)) ||
            (volume && (sharp.base_array || sharp.last_array || sharp.NumLayers() != 1)) ||
            sharp.NumLevels() != sharp.last_level + 1 || sharp.compression_en ||
            sharp.interlaced || sharp.color_transform ||
            sharp.GetNumberConversion() != AmdGpu::NumberConversion::None)
            return std::nullopt;
        if (volume) {
            const u32 base_mip = sharp.base_level;
            const u32 levels = sharp.NumLevels();
            if (base_mip >= levels || (sharp.min_lod && base_mip))
                return std::nullopt;
            view = VirtualImageSubresourceView{
                base_mip, levels - base_mip, 0, 1,
                std::max(1u, u32(sharp.width + 1) >> base_mip),
                std::max(1u, u32(sharp.height + 1) >> base_mip),
                std::max(1u, u32(sharp.depth + 1) >> base_mip)};
        }
        const u32 slices = view ? (volume ? view->depth : view->layer_count) : backing_slices;
        if (!slices || (cube && (sharp.pow2pad ||
                                 !V::CubeTexture::ValidLayout(sharp.width + 1,
                                                              sharp.height + 1, slices) ||
                                 sharp.NumViewLayers(true) != slices)))
            return std::nullopt;
        // Promote only formats understood by the native depth view mapping.
        // Guard before constructing ImageDesc, whose promotion asserts otherwise.
        if (depth && ((!image_flat && !volume && !cube) ||
            !((sharp.GetDataFmt() == AmdGpu::DataFormat::Format32 &&
               (sharp.GetNumberFmt() == AmdGpu::NumberFormat::Float ||
                sharp.GetNumberFmt() == AmdGpu::NumberFormat::Uint)) ||
              (sharp.GetDataFmt() == AmdGpu::DataFormat::Format16 &&
               sharp.GetNumberFmt() == AmdGpu::NumberFormat::Unorm))))
            return std::nullopt;
        const auto swizzle = sharp.LoadSwizzle();
        if (!V::Texture::CanSwizzleRgba32f(swizzle.raw) ||
            (depth && swizzle.Get(0) != AmdGpu::CompSwizzle::Red))
            return std::nullopt;

        Desc desc(sharp, Shader::ImageResource{.is_depth = depth, .is_array = layered});
        const auto expected = desc.info;
        auto format = Format::Describe(expected.pixel_format);
        if (!format || !format->ReinterpretPackedInteger(sharp.GetDataFmt(), sharp.GetNumberFmt()) ||
            (one_d && format->compressed) ||
            (!depth && format->Integer() != AmdGpu::IsInteger(sharp.GetNumberFmt())) ||
            bool(format->compressed) != bool(expected.props.is_block) ||
            !expected.guest_size || bool(expected.props.is_depth) != depth ||
            expected.size.width != sharp.width + 1 || expected.size.height != sharp.height + 1 ||
            expected.size.depth != (volume ? backing_slices : 1u) ||
            expected.resources.layers != (layered ? backing_slices : 1u) ||
            expected.resources.levels != sharp.NumLevels() || expected.num_samples != 1)
            return std::nullopt;
        const auto kind = one_d ? (array ? Layout::Kind::Array1D : Layout::Kind::Image1D)
                          : cube ? Layout::Kind::Cube : array ? Layout::Kind::Array2D
                          : volume ? Layout::Kind::Volume : Layout::Kind::Image2D;
        const auto layout = Layout::Create(view ? view->width : u32(sharp.width + 1),
                                           view ? view->height : u32(sharp.height + 1),
                                           volume ? view->depth : slices, kind,
                                           view ? view->mip_count : sharp.NumLevels());
        if (!layout)
            return std::nullopt;
        using S = AmdGpu::CompSwizzle;
        const auto selects_rgb = [&](u32 channel) {
            const auto select = swizzle.Get(channel);
            return select >= S::Red && select <= S::Blue;
        };
        const bool fixed_border = !cube &&
            (depth || (format->linear && format->linear->Components() == 4 &&
                       swizzle.Get(3) == S::Alpha && selects_rgb(0) && selects_rgb(1) &&
                       selects_rgb(2)));
        return VirtualSampledImage{desc, expected, *layout, *format,
                                   view ? view->base_mip : 0, view ? view->base_layer : 0,
                                   swizzle.raw, fixed_border, depth};
    }

    bool Accepts(const Shader::Virtual::Instruction& inst) const {
        namespace V = Shader::Virtual;
        if (inst.op == V::Op::ImageStore2D || inst.op == V::Op::ImageAtomic2D)
            return false;
        if (inst.op != V::Op::ImageLoad2D)
            return true;
        if (inst.imm & V::ImagePacked)
            return false; // Typed sampled snapshots cannot retain every physical bit.
        const bool cube = layout.kind == Layout::Kind::Cube;
        const bool volume = layout.kind == Layout::Kind::Volume;
        const bool array = layout.IsArray();
        const bool query = inst.imm & 131072u;
        const bool gather = inst.imm & V::ImageGather;
        const bool comparison = inst.imm & V::ImageDepthCompare;
        if (!query && bool(inst.imm & V::ImageDepthCompare) != depth)
            return false;
        return (cube || bool(inst.imm & V::ImageArrayView) == array) &&
               (!(volume || layout.Is1D()) || !gather) &&
               (!cube || !(inst.imm & 32u));
    }

    bool Matches(const VideoCore::Image& image) const {
        return image.backing && image.info.guest_address == expected.guest_address &&
               image.info.guest_size == expected.guest_size && image.info.size == expected.size &&
               image.info.type == expected.type &&
               image.info.resources.layers == expected.resources.layers &&
               image.info.resources.levels == expected.resources.levels &&
               image.info.num_samples == 1 && image.backing->num_samples == 1 &&
               image.backing->image.image_ci.format == expected.pixel_format &&
               image.info.pixel_format == expected.pixel_format &&
               bool(image.info.props.is_depth) == depth &&
               (!depth || !image.info.props.has_stencil);
    }

    // Align the beginning of each mip independently. BC texels need their
    // block alignment and 8/16-bit formats need Vulkan's four-byte offset.
    u64 TransferBytes() const {
        u64 bytes = 0;
        for (u32 mip = 0; mip < layout.levels; ++mip) {
            bytes = (bytes + 15) & ~u64{15};
            bytes += format.LayerBytes(layout.Width(mip), layout.Height(mip)) *
                     layout.Slices(mip);
        }
        return bytes;
    }

    std::vector<vk::BufferImageCopy> Copies(u64 offset) const {
        std::vector<vk::BufferImageCopy> copies;
        copies.reserve(layout.levels);
        const bool volume = layout.kind == Layout::Kind::Volume;
        const bool layered = layout.IsArray() || layout.kind == Layout::Kind::Cube;
        u64 relative = 0;
        for (u32 mip = 0; mip < layout.levels; ++mip) {
            relative = (relative + 15) & ~u64{15};
            copies.push_back({.bufferOffset = offset + relative,
                              .imageSubresource = {depth ? vk::ImageAspectFlagBits::eDepth
                                                         : vk::ImageAspectFlagBits::eColor,
                                                   base_mip + mip, base_layer,
                                                   layered ? layout.slices : 1u},
                              .imageExtent = {layout.Width(mip), layout.Height(mip),
                                              volume ? layout.Slices(mip) : 1u}});
            relative += format.LayerBytes(layout.Width(mip), layout.Height(mip)) *
                        layout.Slices(mip);
        }
        return copies;
    }

    std::array<u32, 4> Header() const {
        auto header = layout.Header();
        if (fixed_border)
            header[0] |= Shader::Virtual::ImageSnapshotFixedBorder;
        if (depth)
            header[0] |= Shader::Virtual::ImageSnapshotDepth;
        if (format.Integer())
            header[0] |= Shader::Virtual::ImageSnapshotInteger;
        return header;
    }

    bool MatchesHeader(std::span<const u32> snapshot) const {
        const auto header = Header();
        return snapshot.size() == layout.words &&
               std::ranges::equal(snapshot.first(layout.HeaderWords()),
                                  std::span{header}.first(layout.HeaderWords()));
    }

    bool Pack(std::span<u32> snapshot, const u8* texels) const {
        if (snapshot.size() != layout.words || !texels)
            return false;
        const auto header = Header();
        std::ranges::copy(std::span{header}.first(layout.HeaderWords()), snapshot.begin());
        const auto copies = Copies(0);
        for (u32 mip = 0; mip < layout.levels; ++mip) {
            const auto& copy = copies[mip];
            const auto width = layout.Width(mip), height = layout.Height(mip);
            const auto layer_bytes = format.LayerBytes(width, height);
            const u64 words = u64{width} * height * 4;
            for (u32 layer = 0; layer < layout.Slices(mip); ++layer) {
                const auto* src = texels + copy.bufferOffset + layer * layer_bytes;
                const auto dest = snapshot.subspan(layout.offsets[mip] + layer * words, words);
                if (!format.Decode(width, height, {src, static_cast<size_t>(layer_bytes)},
                                   dest, swizzle))
                    return false;
            }
        }
        return true;
    }
};

struct VirtualStorageImage {
    using Desc = VideoCore::TextureCache::ImageDesc;
    using Layout = Shader::Virtual::ImageSnapshotLayout;
    using ImageId = decltype(std::declval<VideoCore::TextureCache&>().FindImage(
        std::declval<Desc&>()));

    Desc desc;
    std::array<u32, 8> descriptor;
    Layout layout;
    VirtualImageSubresourceView view;
    u32 texel_bytes;
    bool written;
    ImageId id{};
    u32 first{};
    std::optional<VirtualSampledImage> sampled;
    std::optional<Shader::Virtual::Texture::LinearFormat> integer_format;
    std::optional<Shader::Virtual::StorageImageFormat> converted_format;
    u32 components{};

    static u32 RawComponents(vk::Format format) {
        switch (format) {
        case vk::Format::eR32Sfloat:
        case vk::Format::eR32Uint:
        case vk::Format::eR32Sint:
            return 1;
        case vk::Format::eR32G32Sfloat:
        case vk::Format::eR32G32Uint:
        case vk::Format::eR32G32Sint:
            return 2;
        case vk::Format::eR32G32B32Sfloat:
        case vk::Format::eR32G32B32Uint:
        case vk::Format::eR32G32B32Sint:
            return 3;
        case vk::Format::eR32G32B32A32Sfloat:
        case vk::Format::eR32G32B32A32Uint:
        case vk::Format::eR32G32B32A32Sint:
            return 4;
        default:
            return 0;
        }
    }

    static std::optional<VirtualStorageImage> Describe(const std::array<u32, 8>& descriptor,
                                                        bool written, bool atomic) {
        const auto sharp = std::bit_cast<AmdGpu::Image>(descriptor);
        const auto type = sharp.GetType();
        const bool one_d = type == AmdGpu::ImageType::Color1D ||
                           type == AmdGpu::ImageType::Color1DArray;
        const bool array = type == AmdGpu::ImageType::Color2DArray ||
                           type == AmdGpu::ImageType::Color1DArray;
        const bool volume = type == AmdGpu::ImageType::Color3D;
        if ((!one_d && !volume && type != AmdGpu::ImageType::Color2D && !array) ||
            !sharp.Valid() || !sharp.Address() ||
            sharp.compression_en || sharp.interlaced || sharp.color_transform ||
            sharp.GetNumberConversion() != AmdGpu::NumberConversion::None)
            return std::nullopt;
        auto view = VirtualImageSubresourceView::Describe(sharp);
        if (volume) {
            if (sharp.base_level || sharp.base_array || sharp.last_array ||
                sharp.NumLayers() != 1 || sharp.NumLevels() != sharp.last_level + 1)
                return std::nullopt;
            view = VirtualImageSubresourceView{0, sharp.NumLevels(), 0, 1,
                                       u32(sharp.width + 1), u32(sharp.height + 1)};
        }
        if (!view)
            return std::nullopt;
        const auto kind = one_d ? (array ? Layout::Kind::Array1D : Layout::Kind::Image1D)
                          : volume ? Layout::Kind::Volume
                                   : array ? Layout::Kind::Array2D : Layout::Kind::Image2D;
        const u32 slices = volume ? u32(sharp.depth + 1) : view->layer_count;
        auto layout = Layout::Create(view->width, view->height, slices, kind, view->mip_count);
        if (!layout)
            return std::nullopt;
        const bool guest_integer = AmdGpu::IsInteger(sharp.GetNumberFmt());
        const auto raw_data_format = AmdGpu::DataFormat(sharp.data_format);
        // Format10_10_10_2 is remapped to Vulkan's A2B10G10R10 view format,
        // whose logical field order differs from the guest's raw packed word.
        // Virtual image execution uses the R32_UINT snapshot and decodes the
        // original field layout itself, so only this exact remap may bypass
        // the normal host-view field equivalence check.
        const bool raw_10_10_10_2 =
            raw_data_format == AmdGpu::DataFormat::Format10_10_10_2 &&
            sharp.GetDataFmt() == AmdGpu::DataFormat::Format2_10_10_10;
        // Format11_11_10 shares the physical dword and Vulkan view of
        // Format10_11_11, but its guest channel 0/2 widths are reversed.
        // Decode the raw word with the guest codec instead of trusting the
        // host view's remapped channel interpretation.
        const bool raw_11_11_10 =
            raw_data_format == AmdGpu::DataFormat::Format11_11_10 &&
            sharp.GetDataFmt() == AmdGpu::DataFormat::Format10_11_11 &&
            sharp.GetNumberFmt() == AmdGpu::NumberFormat::Float;
        // The replay kernel modifies a raw snapshot, not a native storage
        // image atomic. Preserve the float view instead of requesting an
        // integer-atomic compatibility reinterpretation from the cache.
        Desc desc(sharp, Shader::ImageResource{.is_atomic = atomic && guest_integer,
                                              .is_array = array, .is_written = written});
        const auto& info = desc.info;
        auto canonical = VirtualSampledImage::Format::Describe(info.pixel_format);
        if (canonical &&
            !canonical->ReinterpretPackedInteger(sharp.GetDataFmt(), sharp.GetNumberFmt()) &&
            !raw_10_10_10_2 && !raw_11_11_10)
            return std::nullopt;
        const auto integer = canonical && canonical->Integer() ? canonical->linear : std::nullopt;
        if (guest_integer != integer.has_value() ||
            (integer && sharp.GetDataFmt() != raw_data_format && !raw_10_10_10_2 &&
             !raw_11_11_10))
            return std::nullopt;
        const auto converted = Shader::Virtual::StorageImageFormat::Decode(descriptor[1]);
        const auto linear = canonical && !canonical->srgb ? canonical->linear : std::nullopt;
        const bool host_10_10_10_2 =
            info.pixel_format == vk::Format::eA2B10G10R10UnormPack32 ||
            info.pixel_format == vk::Format::eA2B10G10R10SnormPack32 ||
            info.pixel_format == vk::Format::eA2B10G10R10UintPack32 ||
            info.pixel_format == vk::Format::eA2B10G10R10SintPack32;
        const bool host_10_11_11 = info.pixel_format == vk::Format::eB10G11R11UfloatPack32;
        // Restrict to plain identity-layout formats. A Vulkan-compatible
        // reinterpretation, remapped packed format or missing channel cannot
        // be used as a writable canonical normalized image.
        if (converted) {
            if (raw_10_10_10_2) {
                if (!host_10_10_10_2 || !linear || linear->bytes != 4 ||
                    linear->Components() != 4 ||
                    converted->format.packed_format != 8 || converted->format.Bytes() != 4)
                    return std::nullopt;
            } else if (raw_11_11_10) {
                if (!host_10_11_11 || !linear || linear->bytes != 4 ||
                    linear->Components() != 3 || converted->format.packed_format != 7 ||
                    converted->format.Bytes() != 4)
                    return std::nullopt;
            } else {
                if (!linear || linear->bytes != converted->format.Bytes() ||
                    linear->Components() != converted->format.components ||
                    sharp.GetDataFmt() != raw_data_format)
                    return std::nullopt;
                for (u32 c = 0; c < linear->Components(); ++c) {
                    const auto& field = linear->fields[c];
                    using Encoding = Shader::Virtual::Texture::ComponentEncoding;
                    if (field.width != converted->format.FieldBits(c) ||
                        field.offset != converted->format.FieldShift(c) ||
                        field.encoding != (converted->format.number == 0u ? Encoding::Unorm :
                            converted->format.number == 1u ? Encoding::Snorm :
                            converted->format.number == 4u ? Encoding::Uint :
                            converted->format.number == 5u ? Encoding::Sint :
                            converted->format.packed_format == 20u ? Encoding::SharedExponent :
                            converted->format.packed_format ? Encoding::UnsignedFloat : Encoding::Float16))
                        return std::nullopt;
                }
            }
        }
        const u32 components = converted ? converted->format.components :
                               integer ? integer->Components() : RawComponents(info.pixel_format);
        const bool integer_scalar = info.pixel_format == vk::Format::eR32Uint ||
                                    info.pixel_format == vk::Format::eR32Sint;
        const bool float_scalar = info.pixel_format == vk::Format::eR32Sfloat;
        if (!components || (atomic && !integer_scalar && !float_scalar) ||
            info.props.is_depth || info.props.is_block || !info.guest_size ||
            info.size.width != sharp.width + 1 || info.size.height != sharp.height + 1 ||
            info.size.depth != (volume ? slices : 1u) ||
            bool(info.props.is_volume) != volume || info.num_samples != 1 ||
            info.resources.layers != sharp.NumLayers() ||
            info.resources.levels != sharp.NumLevels() ||
            info.meta_info.cmask_addr || info.meta_info.fmask_addr || info.meta_info.htile_addr)
            return std::nullopt;
        const auto selection = sharp.DstSelect();
        for (u32 channel = 0; channel < components; ++channel)
            if (selection.Get(channel) != AmdGpu::Channel(channel))
                return std::nullopt;
        VirtualStorageImage result{desc, descriptor, *layout, *view,
                                   converted ? converted->format.Bytes() :
                                   integer ? integer->bytes : components * u32{sizeof(u32)},
                                   written};
        result.integer_format = integer;
        result.converted_format = converted;
        result.components = components;
        return result;
    }

    static std::optional<VirtualStorageImage> DescribeReadOnly(
        const std::array<u32, 8>& descriptor, bool depth) {
        auto sampled = VirtualSampledImage::Describe(descriptor, depth);
        if (!sampled)
            return std::nullopt;
        VirtualStorageImage result{sampled->desc, descriptor, sampled->layout, {}, 0, false};
        result.sampled = std::move(sampled);
        return result;
    }

    // Compare flat color views of the exact same allocation. Ignore
    // just the three view-range fields; all other descriptor bits (including
    // tiling, swizzle, format and the full mip count) must still agree.
    static std::array<u32, 8> BackingDescriptor(std::array<u32, 8> words) {
        // RESOURCE_WORD3.BASE_LEVEL[15:12] and RESOURCE_WORD5 array bounds
        // [25:0]. Preserve reserved bits instead of round-tripping through
        // a C++ bitfield object with unspecified padding representation.
        words[3] &= ~(0xfu << 12);
        words[5] &= ~0x03ffffffu;
        return words;
    }

    static std::array<u32, 8> RawBackingDescriptor(std::array<u32, 8> words) {
        return Shader::Virtual::FlatImageSnapshot::CoherentBackingDescriptor(words);
    }

    static u32 ReinterpretableCacheBytes(vk::Format format) {
        // Only formats whose *raw transfer bytes* are described by the
        // canonical codec may participate. Vulkan's general compatibility
        // classes also contain formats (sRGB and compressed) outside the
        // raw codec. SNORM and narrow floats require exact round-trip
        // validation before every capture and publication.
        switch (format) {
        case vk::Format::eR8Unorm:
        case vk::Format::eR8Snorm:
        case vk::Format::eR8Uint:
        case vk::Format::eR8Sint:
            return 1;
        case vk::Format::eR8G8Unorm:
        case vk::Format::eR8G8Snorm:
        case vk::Format::eR8G8Uint:
        case vk::Format::eR8G8Sint:
        case vk::Format::eR16Unorm:
        case vk::Format::eR16Snorm:
        case vk::Format::eR16Sfloat:
        case vk::Format::eR16Uint:
        case vk::Format::eR16Sint:
            return 2;
        case vk::Format::eR8G8B8A8Unorm:
        case vk::Format::eR8G8B8A8Snorm:
        case vk::Format::eR8G8B8A8Uint:
        case vk::Format::eR8G8B8A8Sint:
        case vk::Format::eR16G16Unorm:
        case vk::Format::eR16G16Snorm:
        case vk::Format::eR16G16Sfloat:
        case vk::Format::eR16G16Uint:
        case vk::Format::eR16G16Sint:
        case vk::Format::eA2B10G10R10UnormPack32:
        case vk::Format::eA2B10G10R10SnormPack32:
        case vk::Format::eB10G11R11UfloatPack32:
        case vk::Format::eA2B10G10R10UintPack32:
        case vk::Format::eA2B10G10R10SintPack32:
        case vk::Format::eR32Sfloat:
        case vk::Format::eR32Uint:
        case vk::Format::eR32Sint:
            return 4;
        case vk::Format::eR16G16B16A16Unorm:
        case vk::Format::eR16G16B16A16Snorm:
        case vk::Format::eR16G16B16A16Sfloat:
        case vk::Format::eR16G16B16A16Uint:
        case vk::Format::eR16G16B16A16Sint:
        case vk::Format::eR32G32Sfloat:
        case vk::Format::eR32G32Uint:
        case vk::Format::eR32G32Sint:
            return 8;
        case vk::Format::eR32G32B32Sfloat:
        case vk::Format::eR32G32B32Uint:
        case vk::Format::eR32G32B32Sint:
            return 12;
        case vk::Format::eR32G32B32A32Sfloat:
        case vk::Format::eR32G32B32A32Uint:
        case vk::Format::eR32G32B32A32Sint:
            return 16;
        default:
            return 0;
        }
    }

    static vk::Format CoherentCacheFormat(vk::Format format) {
        switch (ReinterpretableCacheBytes(format)) {
        case 1: return vk::Format::eR8Uint;
        case 2: return vk::Format::eR16Uint;
        case 4: return vk::Format::eR32Uint;
        case 8: return vk::Format::eR32G32Uint;
        case 12: return vk::Format::eR32G32B32Uint;
        case 16: return vk::Format::eR32G32B32A32Uint;
        default: return format;
        }
    }

    static bool SameCoherentFormat(vk::Format a, vk::Format b) {
        const u32 bytes = ReinterpretableCacheBytes(a);
        return bytes && bytes == ReinterpretableCacheBytes(b) &&
               VideoCore::IsVulkanFormatCompatible(a, b) &&
               VideoCore::IsVulkanFormatCompatible(b, a);
    }

    bool CanReinterpret() const {
        const auto bytes = Shader::Virtual::FlatImageSnapshot::CoherentBytes(descriptor);
        return !sampled && bytes && bytes == ReinterpretableCacheBytes(desc.info.pixel_format) &&
               bytes == texel_bytes;
    }

    bool ExactCacheFormat() const {
        return !CanReinterpret();
    }

    static bool SamePhysicalLayout(const VideoCore::ImageInfo& a,
                                   const VideoCore::ImageInfo& b,
                                   bool allow_reinterpretation = false) {
        if (a.guest_address != b.guest_address || a.guest_size != b.guest_size ||
            (a.pixel_format != b.pixel_format &&
             (!allow_reinterpretation || !SameCoherentFormat(a.pixel_format, b.pixel_format))) ||
            a.type != b.type || a.size != b.size ||
            a.resources.levels != b.resources.levels ||
            a.resources.layers != b.resources.layers || a.num_bits != b.num_bits ||
            a.num_samples != b.num_samples || a.pitch != b.pitch ||
            a.tile_mode != b.tile_mode || a.array_mode != b.array_mode ||
            a.bank_swizzle != b.bank_swizzle || a.alt_tile != b.alt_tile ||
            a.micro_tiled_mips != b.micro_tiled_mips ||
            a.props.is_volume != b.props.is_volume || a.props.is_block != b.props.is_block ||
            a.props.is_tiled != b.props.is_tiled || a.props.is_pow2 != b.props.is_pow2 ||
            a.props.is_depth != b.props.is_depth || a.props.has_stencil != b.props.has_stencil ||
            a.resources.levels > a.mips_layout.size() || b.resources.levels > b.mips_layout.size())
            return false;
        for (u32 mip = 0; mip < a.resources.levels; ++mip) {
            const auto& x = a.mips_layout[mip];
            const auto& y = b.mips_layout[mip];
            if (x.size != y.size || x.pitch != y.pitch || x.height != y.height ||
                x.offset != y.offset)
                return false;
        }
        return true;
    }

    bool CanShareRawBacking(const VirtualStorageImage& other) const {
        return !sampled && !other.sampled &&
               VirtualImageSubresourceView::Describe(
                   std::bit_cast<AmdGpu::Image>(descriptor)) &&
               VirtualImageSubresourceView::Describe(
                   std::bit_cast<AmdGpu::Image>(other.descriptor)) &&
               RawBackingDescriptor(descriptor) == RawBackingDescriptor(other.descriptor) &&
               SamePhysicalLayout(desc.info, other.desc.info,
                                  CanReinterpret() && other.CanReinterpret());
    }

    bool CanSnapshotTogether(const VirtualStorageImage& other) const {
        return CanSnapshotSeparately(other) || CanShareRawBacking(other);
    }

    bool CanSnapshotSeparately(const VirtualStorageImage& other) const {
        if ((sampled && sampled->depth) || (other.sampled && other.sampled->depth) ||
            BackingDescriptor(descriptor) != BackingDescriptor(other.descriptor))
            return false;
        const auto lhs_view = VirtualImageSubresourceView::Describe(
            std::bit_cast<AmdGpu::Image>(descriptor));
        const auto rhs_view = VirtualImageSubresourceView::Describe(
            std::bit_cast<AmdGpu::Image>(other.descriptor));
        if (!lhs_view || !rhs_view)
            return false;
        const auto& a = desc.info;
        const auto& b = other.desc.info;
        if (!SamePhysicalLayout(a, b))
            return false;
        using Range = Shader::Virtual::ImageSubresourceRange;
        const Range lhs{lhs_view->base_mip, lhs_view->mip_count, lhs_view->base_layer,
                        lhs_view->layer_count};
        const Range rhs{rhs_view->base_mip, rhs_view->mip_count, rhs_view->base_layer,
                        rhs_view->layer_count};
        return lhs.CanSnapshotSeparately(rhs, a.resources.levels, a.resources.layers,
                                         written, other.written);
    }

    bool Accepts(const Shader::Virtual::Instruction& inst) const {
        namespace V = Shader::Virtual;
        if (sampled)
            return sampled->Accepts(inst);
        if (inst.op != V::Op::ImageLoad2D && inst.op != V::Op::ImageStore2D &&
            inst.op != V::Op::ImageAtomic2D)
            return true;
        // Coherence is a storage-image qualifier.  It is not meaningful for
        // sampler queries, packed transfers, or sampled reads, and the
        // high-bit system-coherent form must not be confused with the
        // low-bit atomic old-value return flag.  Keep malformed IR out of
        // snapshot admission instead of deferring the failure to the wave
        // executor after resources have been captured.
        const V::Mask coherence = V::ImageGloballyCoherent | V::ImageSystemCoherent;
        const bool query = (inst.imm & (V::ImageQueryDimensions | V::ImageQueryLod)) != 0;
        if ((inst.imm & coherence) &&
            ((inst.imm & (16u | V::ImagePacked)) || query ||
             (inst.op == V::Op::ImageAtomic2D && (inst.imm & V::ImageGloballyCoherent))))
            return false;
        if (bool(inst.imm & V::ImageArrayView) != layout.IsArray() ||
            (inst.op == V::Op::ImageLoad2D && (inst.imm & V::ImageDepthCompare)))
            return false;
        if (inst.imm & V::ImagePacked) {
            const auto transfer = V::PackedImageTransfer::Describe(descriptor[1], descriptor[3]);
            return inst.op != V::Op::ImageAtomic2D && transfer &&
                   transfer->Accepts(static_cast<u32>(inst.imm & 15u),
                                     inst.op == V::Op::ImageStore2D);
        }
        const u32 mask = (1u << components) - 1;
        if (inst.op == V::Op::ImageStore2D) {
            // GCN Format5_9_9_9 exposes image reads only. Keep its codec for
            // snapshots and writable alias projections, but reject a store
            // issued through this read-only view.
            if (converted_format && converted_format->format.packed_format == 20u)
                return false;
            const u32 write_mask = inst.imm & 15u;
            if (!write_mask || (write_mask & ~mask))
                return false;
            // Canonical storage codecs preserve untouched fields in the same
            // texel and validate the complete source image before writeback.
            // Permit sparse dmask writes to those codecs; formats without
            // that round-trip guarantee still require a full texel replacement.
            const auto coherent = V::CoherentImageCodec::Decode(descriptor[1]);
            return (converted_format && converted_format->format.typed &&
                    converted_format->format.packed_format != 20u) ||
                   (coherent && coherent->raw32) || write_mask == mask;
        }
        if (inst.op == V::Op::ImageLoad2D) {
            const bool sampled = inst.imm & 16u;
            const bool query = inst.imm & 131072u;
            if (query)
                return true;
            if (!sampled)
                return (inst.imm & 15u & ~mask) == 0;
            // A sampled access to the actual components of a mutable
            // floating/normalized image uses the same canonical values.
            // Do not expose the raw ABI's absent-channel padding as a
            // sampler-selected constant or silently remap a channel.
            if (integer_format || (inst.imm & 15u & ~mask) != 0)
                return false;
            const bool raw_float = desc.info.pixel_format == vk::Format::eR32Sfloat ||
                                   desc.info.pixel_format == vk::Format::eR32G32Sfloat ||
                                   desc.info.pixel_format == vk::Format::eR32G32B32A32Sfloat;
            if (!converted_format && !raw_float)
                return false;
            const auto sampling = VirtualSampledImage::Describe(descriptor);
            if (!sampling || !sampling->Accepts(inst))
                return false;
            if (inst.imm & V::ImageQueryLod)
                return true;
            for (u32 c = 0; c < components; ++c) {
                if ((inst.imm & (1u << c)) &&
                    ((sampling->swizzle >> (4u * c)) & 15u) != 4u + c)
                    return false;
            }
            return true;
        }
        const auto fn = V::DecodeBufferImageAtomic(static_cast<u32>(inst.imm & 15u));
        if (V::FloatAtomic(fn) || fn == V::AtomicFunction::CmpSwapF)
            return desc.info.pixel_format == vk::Format::eR32Sfloat;
        if (fn == V::AtomicFunction::MinS || fn == V::AtomicFunction::MaxS)
            return desc.info.pixel_format == vk::Format::eR32Sint;
        if (fn == V::AtomicFunction::MinU || fn == V::AtomicFunction::MaxU ||
            fn == V::AtomicFunction::Inc || fn == V::AtomicFunction::Dec)
            return desc.info.pixel_format == vk::Format::eR32Uint;
        return desc.info.pixel_format == vk::Format::eR32Sint ||
               desc.info.pixel_format == vk::Format::eR32Uint;
    }

    bool Matches(const VideoCore::Image& image) const {
        if (sampled)
            return sampled->Matches(image);
        const auto& expected = desc.info;
        const bool reinterpretation = CanReinterpret();
        const auto backing_format_matches = [&](vk::Format format) {
            return format == expected.pixel_format ||
                   (reinterpretation && SameCoherentFormat(format, expected.pixel_format));
        };
        return image.backing && SamePhysicalLayout(expected, image.info, reinterpretation) &&
               image.info.num_samples == 1 && image.backing->num_samples == 1 &&
               backing_format_matches(image.backing->image.image_ci.format) &&
               !image.info.meta_info.cmask_addr && !image.info.meta_info.fmask_addr &&
               !image.info.meta_info.htile_addr;
    }

    u64 TransferBytes() const {
        if (sampled)
            return sampled->TransferBytes();
        u64 bytes = 0;
        for (u32 mip = 0; mip < layout.levels; ++mip) {
            bytes = (bytes + 3) & ~u64{3};
            bytes += layout.Texels(mip) * texel_bytes;
        }
        return bytes;
    }

    std::vector<vk::BufferImageCopy> Copies(u64 offset) const {
        if (sampled)
            return sampled->Copies(offset);
        std::vector<vk::BufferImageCopy> copies;
        copies.reserve(layout.levels);
        u64 relative = 0;
        const bool volume = layout.kind == Layout::Kind::Volume;
        for (u32 level = 0; level < layout.levels; ++level) {
            relative = (relative + 3) & ~u64{3};
            copies.push_back({.bufferOffset = offset + relative,
                              .imageSubresource = {vk::ImageAspectFlagBits::eColor,
                                                   view.base_mip + level, view.base_layer,
                                                   volume ? 1u : layout.slices},
                              .imageExtent = {layout.Width(level), layout.Height(level),
                                              volume ? layout.Slices(level) : 1u}});
            relative += layout.Texels(level) * texel_bytes;
        }
        return copies;
    }

    bool Pack(std::span<u32> snapshot, const u8* texels) const {
        if (sampled)
            return sampled->Pack(snapshot, texels);
        if (snapshot.size() != layout.words || !texels)
            return false;
        const auto header = layout.Header();
        std::ranges::copy(std::span{header}.first(layout.HeaderWords()), snapshot.begin());
        if (converted_format) {
            const auto copies = Copies(0);
            for (u32 mip = 0; mip < layout.levels; ++mip) {
                const auto count = layout.Texels(mip);
                const std::span<const u8> source{texels + copies[mip].bufferOffset,
                                                static_cast<size_t>(count * texel_bytes)};
                auto destination = snapshot.subspan(layout.offsets[mip], count * 4);
                if (!converted_format->DecodeTexels(source, destination))
                    return false;
            }
            return true;
        }
        if (integer_format) {
            const auto copies = Copies(0);
            for (u32 mip = 0; mip < layout.levels; ++mip) {
                const u64 layer_texels = u64{layout.Width(mip)} * layout.Height(mip);
                const u64 layer_bytes = layer_texels * texel_bytes;
                for (u32 layer = 0; layer < layout.Slices(mip); ++layer) {
                    const auto* source = texels + copies[mip].bufferOffset + layer * layer_bytes;
                    auto destination = snapshot.subspan(layout.offsets[mip] + layer * layer_texels * 4,
                                                        layer_texels * 4);
                    if (!Shader::Virtual::Texture::DecodeLinearImage(
                            *integer_format, layout.Width(mip), layout.Height(mip),
                            {source, static_cast<size_t>(layer_bytes)}, destination))
                        return false;
                }
            }
            return true;
        }
        auto data = snapshot.subspan(layout.HeaderWords());
        if (texel_bytes == 16) {
            std::memcpy(data.data(), texels, data.size_bytes());
        } else {
            for (std::size_t pixel = 0; pixel < data.size() / 4; ++pixel) {
                std::array<u32, 4> texel{0, 0, 0, 1};
                std::memcpy(texel.data(), texels + pixel * texel_bytes, texel_bytes);
                std::ranges::copy(texel, data.begin() + pixel * 4);
            }
        }
        return true;
    }

    bool MatchesHeader(std::span<const u32> snapshot) const {
        if (sampled)
            return sampled->MatchesHeader(snapshot);
        const auto header = layout.Header();
        return snapshot.size() == layout.words &&
               std::ranges::equal(snapshot.first(layout.HeaderWords()),
                                  std::span{header}.first(layout.HeaderWords()));
    }

    bool Unpack(std::span<const u32> snapshot, u8* texels) const {
        if (sampled || !texels || !MatchesHeader(snapshot))
            return false;
        if (converted_format) {
            const auto copies = Copies(0);
            for (u32 mip = 0; mip < layout.levels; ++mip) {
                const auto count = layout.Texels(mip);
                const auto source = snapshot.subspan(layout.offsets[mip], count * 4);
                const std::span<u8> destination{texels + copies[mip].bufferOffset,
                                               static_cast<size_t>(count * texel_bytes)};
                if (!converted_format->EncodeTexels(source, destination))
                    return false;
            }
            return true;
        }
        if (integer_format) {
            const auto copies = Copies(0);
            // All encoded texels are written into private staging storage.
            // The caller commits no guest writes until every image passes.
            for (u32 mip = 0; mip < layout.levels; ++mip) {
                const u64 layer_texels = u64{layout.Width(mip)} * layout.Height(mip);
                const u64 layer_bytes = layer_texels * texel_bytes;
                for (u32 layer = 0; layer < layout.Slices(mip); ++layer) {
                    const auto source = snapshot.subspan(layout.offsets[mip] + layer * layer_texels * 4,
                                                         layer_texels * 4);
                    auto* destination = texels + copies[mip].bufferOffset + layer * layer_bytes;
                    if (!Shader::Virtual::Texture::EncodeLinearIntegerImage(
                            *integer_format, layout.Width(mip), layout.Height(mip), source,
                            {destination, static_cast<size_t>(layer_bytes)}))
                        return false;
                }
            }
            return true;
        }
        const auto data = snapshot.subspan(layout.HeaderWords());
        if (texel_bytes == 16) {
            std::memcpy(texels, data.data(), data.size_bytes());
        } else {
            for (std::size_t pixel = 0; pixel < data.size() / 4; ++pixel)
                std::memcpy(texels + pixel * texel_bytes, data.data() + pixel * 4, texel_bytes);
        }
        return true;
    }
};

// A bounded synchronous backend. Private wave and merger buffers never
// alias guest memory. Finish before changing descriptor sets or freeing
// temporary pipelines, including rejection paths.
struct VirtualGraphicsBackend {
    Scheduler& scheduler;
    Runtime& runtime;
    VirtualWaveReference& wave;
    VirtualFragmentMerger& merger;
    u64 max_bytes;
    u64& wave_budget;
    std::function<void(u32, std::span<const Shader::Virtual::Instruction>, std::span<const u32>)>
        capture_fault;
    std::span<const Shader::Fragment::EqaaMap> depth_anchor_maps{};
    u32 logical_coverage{};

    template <typename Kernel, typename Dispatch>
    bool Run(Kernel& kernel, const Dispatch& dispatch, std::span<const u32> input,
             std::span<u32> output) {
        if (input.empty() || output.empty() || input.size_bytes() > max_bytes ||
            output.size_bytes() > max_bytes) {
            return false;
        }
        auto& pool = runtime.GetStagingPool();
        GraphicsStaging src{
            pool, pool.Request(input.size_bytes(), VideoCore::MemoryType::HostUncached, 4, true)};
        GraphicsStaging dst{
            pool, pool.Request(output.size_bytes(), VideoCore::MemoryType::HostCached, 4, true)};
        if (!src.ref.mapped || !dst.ref.mapped) {
            return false;
        }
        std::memcpy(src.ref.mapped, input.data(), input.size_bytes());
        std::memcpy(dst.ref.mapped, output.data(), output.size_bytes());
        src.ref.Flush();
        dst.ref.Flush();
        if (!kernel.BindBuffers(
                {static_cast<VkBuffer>(src.ref.buffer->Handle()), src.ref.offset, src.ref.size},
                {static_cast<VkBuffer>(dst.ref.buffer->Handle()), dst.ref.offset, dst.ref.size})) {
            return false;
        }
        runtime.FlushBarriers();
        scheduler.EndRendering();
        const auto cmd = scheduler.CommandBuffer();
        const vk::MemoryBarrier2 input_barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eHost,
            .srcAccessMask = vk::AccessFlagBits2::eHostWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &input_barrier});
        if (!kernel.Record(static_cast<VkCommandBuffer>(cmd), dispatch)) {
            scheduler.Finish();
            return false;
        }
        runtime.AccessBuffer(src.ref.buffer, src.ref.offset, src.ref.size,
                             vk::PipelineStageFlagBits2::eComputeShader,
                             vk::AccessFlagBits2::eShaderRead);
        runtime.AccessBuffer(dst.ref.buffer, dst.ref.offset, dst.ref.size,
                             vk::PipelineStageFlagBits2::eComputeShader,
                             vk::AccessFlagBits2::eShaderWrite);
        const vk::MemoryBarrier2 output_barrier{.srcStageMask =
                                                    vk::PipelineStageFlagBits2::eComputeShader,
                                                .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                                                .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                                .dstAccessMask = vk::AccessFlagBits2::eHostRead};
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &output_barrier});
        scheduler.Finish();
        dst.ref.Invalidate();
        std::memcpy(output.data(), dst.ref.mapped, output.size_bytes());
        return true;
    }

    std::optional<std::vector<u32>> Execute(Shader::Virtual::WorkgroupState& group,
                                            std::span<const Shader::Virtual::Instruction> code,
                                            u32 budget,
                                            Shader::Replay::ReadOnlyBufferSet resources = {},
                                            std::span<u32> factors = {}) {
        namespace V = Shader::Virtual;
        namespace G = V::Gpu;
        if (!wave_budget)
            return std::nullopt;
        --wave_budget;
        const u32 invocations = group.InvocationCount();
        auto state = G::PackWorkgroup(invocations, group, V::Status::Advanced);
        const auto program = G::PackProgram(code);
        const auto group_words = state.size();
        if (!resources.Valid() ||
            (!resources.bindings.empty() &&
             !G::AppendRawBuffers(state, resources.bindings, resources.storage))) {
            return std::nullopt;
        }
        const auto gds_group = resources.AllocateGdsGroup();
        if (!gds_group)
            return std::nullopt;
        G::Dispatch dispatch{G::AbiVersion,
                                   1,
                                   invocations,
                                   static_cast<u32>(group.LdsWords()),
                                   static_cast<u32>(code.size()),
                                   budget,
                                   static_cast<u32>(resources.storage.size()),
                                   0,
                                   static_cast<u32>(resources.bindings.size()),
                                   *gds_group,
                                   resources.capture_context.has_value()};
        auto schedule = Shader::Replay::DrawWaveSchedule::Create(1, budget);
        if (!schedule || state.empty() || program.empty())
            return std::nullopt;
        // Keep the same GDS group ID and private packed backing for the
        // entire invocation. Budget exhaustion is a resumable checkpoint,
        // not a reason to publish a partial output or restart a wave.
        const auto status = schedule->Run([&](auto slice) {
            dispatch.budget = slice.budget;
            if (!Run(wave, dispatch, program, state) ||
                state[0] > static_cast<u32>(V::Status::ResourceUnavailable))
                return V::Status::InvalidProgram;
            return static_cast<V::Status>(state[0]);
        });
        if (status != V::Status::Halted) {
            if (resources.capture_context && status == V::Status::ResourceUnavailable) {
                const auto fault =
                    G::ResourceFaultWave(std::span{state}.first(group_words), invocations);
                capture_fault(*resources.capture_context, code, fault);
            }
            return std::nullopt;
        }
        if (!resources.AcceptOutput(std::span{state}.last(resources.storage.size()), factors)) {
            return std::nullopt;
        }
        state.resize(group_words);
        return state;
    }

    // Explicit synchronized stages can supply a certified participant set.
    // Do not infer this set from raster order or from the ordinary draw's
    // private GDS ledger. GWS requires a single shared dispatch backing.
    std::optional<Shader::Replay::DrawSynchronizedBatch::Output> ExecuteSynchronizedBatch(
        std::span<const Shader::Virtual::WorkgroupState> groups,
        std::span<const Shader::Virtual::Instruction> code, u32 budget,
        Shader::Virtual::GwsPartition partition, std::span<const u32> gds,
        Shader::Replay::ReadOnlyBufferSet immutable = {},
        u32 quantum = 256,
        std::span<const Shader::Replay::ReadOnlyBufferSet> stage_scratch = {},
        Shader::Replay::DrawSynchronizedBatch::SharedMemoryOrder memory_order =
            Shader::Replay::DrawSynchronizedBatch::SharedMemoryOrder::ReadOnly,
        std::span<const Shader::Replay::DrawSynchronizedBatch::MemoryFence> fences = {},
        std::span<const u32> gws_initial = {}, bool ordered_participants = false,
        std::array<u32, 4> gds_descriptor = {}) {
        return ExecuteSynchronizedPrograms(groups, std::span{&code, 1}, budget, partition,
                                           gds, immutable, quantum, stage_scratch, memory_order,
                                           fences, gws_initial, ordered_participants,
                                           gds_descriptor);
    }

    std::optional<Shader::Replay::DrawSynchronizedBatch::Output> ExecuteSynchronizedPrograms(
        std::span<const Shader::Virtual::WorkgroupState> groups,
        std::span<const std::span<const Shader::Virtual::Instruction>> programs, u32 budget,
        Shader::Virtual::GwsPartition partition, std::span<const u32> gds,
        Shader::Replay::ReadOnlyBufferSet immutable = {}, u32 quantum = 256,
        std::span<const Shader::Replay::ReadOnlyBufferSet> stage_scratch = {},
        Shader::Replay::DrawSynchronizedBatch::SharedMemoryOrder memory_order =
            Shader::Replay::DrawSynchronizedBatch::SharedMemoryOrder::ReadOnly,
        std::span<const Shader::Replay::DrawSynchronizedBatch::MemoryFence> fences = {},
        std::span<const u32> gws_initial = {}, bool ordered_participants = false,
        std::array<u32, 4> gds_descriptor = {}) {
        auto batch = Shader::Replay::DrawSynchronizedBatch::Create(
            groups, partition, gds, max_bytes, immutable, stage_scratch, memory_order,
            gws_initial, ordered_participants, gds_descriptor);
        if (!batch)
            return std::nullopt;
        return batch->ExecutePrograms(programs, budget, quantum,
                                      [&](const auto& dispatch, auto program, auto state) {
            if (!wave_budget)
                return false;
            --wave_budget;
            return Run(wave, dispatch, program, state);
        }, fences);
    }

    std::optional<std::vector<std::vector<u32>>> ExecuteReadOnlyBatch(
        std::span<Shader::Virtual::WorkgroupState> groups,
        std::span<const Shader::Virtual::Instruction> code, u32 budget,
        Shader::Replay::ReadOnlyBufferSet resources) {
        namespace V = Shader::Virtual;
        namespace G = V::Gpu;
        if (groups.empty() || groups.size() > wave_budget || !resources.ParallelReadOnly())
            return std::nullopt;
        const u32 invocations = groups.front().InvocationCount();
        const u32 lds_words = static_cast<u32>(groups.front().LdsWords());
        const u32 group_words = G::GroupWords(invocations, lds_words);
        if (!group_words || !std::ranges::all_of(groups, [&](const auto& group) {
                return group.InvocationCount() == invocations && group.LdsWords() == lds_words;
            }))
            return std::nullopt;
        const auto program = G::PackProgram(code);
        if (program.empty())
            return std::nullopt;
        const u32 capacity = G::ReadOnlyBatchCapacity(
            group_words, static_cast<u32>(resources.bindings.size()),
            static_cast<u32>(resources.storage.size()), max_bytes, static_cast<u32>(groups.size()));
        if (!capacity)
            return std::nullopt;
        std::vector<std::vector<u32>> result;
        result.reserve(groups.size());
        while (!groups.empty()) {
            const u32 count = std::min<u32>(capacity, static_cast<u32>(groups.size()));
            std::vector<u32> state;
            state.reserve(u64{count} * group_words +
                          resources.bindings.size() * G::RawBufferHeader + resources.storage.size());
            for (auto& group : groups.first(count)) {
                auto packed = G::PackWorkgroup(invocations, group, V::Status::Advanced);
                if (packed.size() != group_words)
                    return std::nullopt;
                state.insert(state.end(), packed.begin(), packed.end());
            }
            const auto group_data = state.size();
            if (!resources.bindings.empty() &&
                !G::AppendRawBuffers(state, resources.bindings, resources.storage))
                return std::nullopt;
            G::Dispatch dispatch{G::AbiVersion, count, invocations, lds_words,
                                 static_cast<u32>(code.size()), 0,
                                 static_cast<u32>(resources.storage.size()),
                                 G::ParallelReadOnlyGroups,
                                 static_cast<u32>(resources.bindings.size()), 0,
                                 resources.capture_context.has_value()};
            wave_budget -= count;
            bool complete = false;
            for (u32 remaining = budget; remaining && !complete; remaining -= dispatch.budget) {
                dispatch.budget = std::min(remaining, Shader::Replay::DrawWaveSchedule::DefaultSlice);
                if (!Run(wave, dispatch, program, state) ||
                    !resources.AcceptOutput(std::span{state}.last(resources.storage.size())))
                    return std::nullopt;
                complete = true;
                bool failed = false;
                for (u32 index = 0; index < count; ++index) {
                    const auto packed = std::span{state}.subspan(u64{index} * group_words, group_words);
                    if (packed[0] == static_cast<u32>(V::Status::Halted))
                        continue;
                    complete = false;
                    if (packed[0] == static_cast<u32>(V::Status::BudgetExhausted))
                        continue;
                    failed = true;
                    if (resources.capture_context &&
                        packed[0] == static_cast<u32>(V::Status::ResourceUnavailable))
                        capture_fault(*resources.capture_context, code,
                                      G::ResourceFaultWave(packed, invocations));
                }
                if (failed)
                    return std::nullopt;
            }
            if (!complete)
                return std::nullopt;
            if (group_data != u64{count} * group_words)
                return std::nullopt;
            for (u32 index = 0; index < count; ++index) {
                const auto packed = std::span{state}.subspan(u64{index} * group_words, group_words);
                result.emplace_back(packed.begin(), packed.end());
            }
            groups = groups.subspan(count);
        }
        return result;
    }

    bool ExecutePrivateStageBatch(
        std::span<const Shader::Replay::DrawPrivateStageGroup> groups,
        std::span<const Shader::Virtual::Instruction> code, u32 budget) {
        namespace R = Shader::Replay;
        if (groups.size() > wave_budget)
            return false;
        wave_budget -= groups.size();
        return R::ExecutePackedPrivateStageBatch(
            groups, code, budget, max_bytes, R::DrawSynchronizedBatch::MaxCheckpointBytes,
            [&](const auto& dispatch, auto program, auto state) {
                return Run(wave, dispatch, program, state);
            }, capture_fault);
    }

    Shader::Fragment::BatchResult Merge(
        const Shader::Fragment::MergerState& state,
        std::span<Shader::Fragment::SampleState> samples,
        std::span<const Shader::Fragment::OrderedSampleEvent> events) {
        return Merge(state, samples, events, {});
    }

    Shader::Fragment::BatchResult Merge(
        const Shader::Fragment::MergerState& state,
        std::span<Shader::Fragment::SampleState> samples,
        std::span<const Shader::Fragment::OrderedSampleEvent> events,
        std::span<Shader::Fragment::Raw> target_updates) {
        namespace F = Shader::Fragment;
        namespace G = F::GpuMerge;
        if (!depth_anchor_maps.empty()) {
            if (!logical_coverage || samples.size() % logical_coverage ||
                depth_anchor_maps.size() != samples.size() / logical_coverage ||
                (!target_updates.empty() && target_updates.size() != samples.size()))
                return {F::MergeStatus::InvalidState};
            F::BatchResult result;
            u64 last_ordinal = 0;
            bool first = true;
            for (const auto& event : events) {
                if (event.sample >= samples.size() ||
                    (!first && event.ordinal <= last_ordinal))
                    return {F::MergeStatus::InvalidOrder};
                first = false;
                last_ordinal = event.ordinal;
                auto& sample = samples[event.sample];
                const auto merged = F::MergeLateSample(state, event.input, event.shader, sample);
                if (merged.status != F::MergeStatus::Success)
                    return {merged.status};
                result.passed += merged.query_pass;
                if (!target_updates.empty())
                    target_updates[event.sample] |= merged.targets_written;
                if (!F::PropagateEqaaDepthAnchor(samples, depth_anchor_maps, logical_coverage,
                                                 event.sample))
                    return {F::MergeStatus::InvalidState};
            }
            return result;
        }
        const auto input = G::Pack(state, samples, events, max_bytes / sizeof(u32));
        if (input.status != F::MergeStatus::Success) {
            return {input.status};
        }
        std::vector<u32> output(samples.size() * G::OutputWords);
        if (!Run(merger, input.dispatch, input.words, output)) {
            return {F::MergeStatus::InvalidState};
        }
        return G::Commit(state, input.dispatch, output, samples, target_updates);
    }
};
} // namespace

bool Rasterizer::ReadVirtualShaderMemory(VAddr address, std::span<u32> words,
                                         const VideoCore::ImageInfo* tiled) {
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    const auto size = words.size_bytes();
    if (!address || !size || address % sizeof(u32) || size > std::numeric_limits<u32>::max() ||
        !IsMapped(address, size) ||
        (tiled ? !texture_cache.CanReadFmaskBytes(address, size)
               : texture_cache.IsMeta(address).has_value()))
        return false;
    bool image_alias = false;
    texture_cache.ForEachImageInRegion(address, size, [&](auto, auto&) {
        image_alias = true;
        return true;
    });
    if (image_alias)
        return false;
    auto& pool = runtime.GetStagingPool();
    GraphicsStaging staging{pool, pool.Request(size, VideoCore::MemoryType::HostCached, 4, true)};
    if (!staging.ref.mapped)
        return false;
    auto [source, source_offset] = buffer_cache.ObtainBuffer(
        address, static_cast<u32>(size), VideoCore::ObtainBufferFlags::IgnoreStreamBuffer);
    if (tiled) {
        const auto limits = instance.GetPhysicalDevice().getProperties().limits;
        if (tiled->guest_address != address || tiled->guest_size != size ||
            !tiled->num_bits || size > limits.maxStorageBufferRange ||
            size / (tiled->num_bits / 8) / 64 > limits.maxComputeWorkGroupCount[0] ||
            source_offset % instance.StorageMinAlignment())
            return false;
        if (runtime.IsBufferAccessed(source, source_offset, size))
            runtime.FlushBarriers();
        const auto [linear, offset] =
            texture_cache.GetTileManager().DetileImage(source, source_offset, *tiled);
        runtime.AccessBuffer(source, source_offset, size,
                             vk::PipelineStageFlagBits2::eComputeShader,
                             vk::AccessFlagBits2::eShaderRead);
        source = linear;
        source_offset = offset;
    }
    const vk::BufferCopy copy{.srcOffset = source_offset, .dstOffset = staging.ref.offset,
                              .size = size};
    runtime.CopyBuffer(source, staging.ref.buffer, std::span{&copy, 1});
    const vk::MemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                                     .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                     .dstAccessMask = vk::AccessFlagBits2::eHostRead};
    scheduler.CommandBuffer().pipelineBarrier2(
        {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    scheduler.Finish();
    staging.ref.Invalidate();
    std::memcpy(words.data(), staging.ref.mapped, size);
    return true;
}

static bool UsesSampling(std::span<const Shader::Virtual::Instruction> code) {
    return std::ranges::any_of(code, [](const auto& inst) {
        return inst.op == Shader::Virtual::Op::ImageLoad2D && (inst.imm & 16u);
    });
}

u64 Rasterizer::SamplerBorderTableBytes() {
    const VAddr address = liverpool->regs.ta_bc_base.Address();
    return address ? Common::AlignDown(
                         MappedSize(address, Shader::Virtual::MaxSamplerBorderWords * sizeof(u32)),
                         4 * sizeof(u32))
                   : 0;
}

struct VirtualFetchCode {
    std::vector<Shader::Gcn::GcnInst> instructions;
    std::optional<u32> base_vertex_sgpr;
};

template <typename ReadWords>
static std::optional<VirtualFetchCode> ReadVirtualFetchCode(VAddr address, u32 return_sgpr,
                                                           u32 user_registers,
                                                           ReadWords&& read_words) {
    using namespace Shader::Gcn;
    constexpr u32 max_words = 512;
    if (!address || address % sizeof(u32) ||
        address > std::numeric_limits<VAddr>::max() - max_words * sizeof(u32))
        return std::nullopt;
    std::array<u32, 64> block{};
    u32 block_begin = 0, block_end = 0;
    const auto read = [&](u32 offset, u32& word) {
        if (offset >= max_words)
            return false;
        if (offset < block_begin || offset >= block_end) {
            const auto start = address + offset * sizeof(u32);
            const u32 count = std::min<u32>(block.size(), max_words - offset);
            block_begin = offset;
            if (read_words(start, std::span{block}.first(count))) {
                block_end = offset + count;
            } else {
                block_end = offset;
                return read_words(start, std::span{&word, 1});
            }
        }
        word = block[offset - block_begin];
        return true;
    };

    VirtualFetchCode code;
    GcnDecodeContext decoder;
    for (u32 offset = 0; offset < max_words;) {
        alignas(u64) std::array<u32, 2> words{};
        if (!read(offset, words[0]))
            return std::nullopt;
        const u32 token = words[0];
        u32 count = 1;
        bool returns = false;
        // Validate encodings before using the general decoder, including the source
        // fields that can make it consume an additional literal or modifier word.
        switch (GetInstructionEncoding(token)) {
        case InstEncoding::SOP1:
            if (OpcodeSOP1((token >> 8) & 0xff) != OpcodeSOP1::S_SETPC_B64 ||
                (token & 0xff) != return_sgpr)
                return std::nullopt;
            returns = true;
            break;
        case InstEncoding::SOPP: {
            const auto op = OpcodeSOPP((token >> 16) & 0x7f);
            if (op != OpcodeSOPP::S_WAITCNT && op != OpcodeSOPP::S_NOP)
                return std::nullopt;
            break;
        }
        case InstEncoding::SMRD:
            if (OpcodeSMRD((token >> 22) & 0x1f) != OpcodeSMRD::S_LOAD_DWORDX4 ||
                !(token & (1u << 8)))
                return std::nullopt;
            break;
        case InstEncoding::VOP1:
            if (OpcodeVOP1((token >> 9) & 0xff) != OpcodeVOP1::V_MOV_B32 || (token & 0x1ff) != 242)
                return std::nullopt;
            break;
        case InstEncoding::VOP2: {
            const u32 sgpr = token & 0x1ff;
            const u32 vdst = (token >> 17) & 0xff;
            if (OpcodeVOP2((token >> 25) & 0x3f) != OpcodeVOP2::V_ADD_I32 ||
                sgpr >= user_registers || ((token >> 9) & 0xff) != vdst || (vdst != 0 && vdst != 3))
                return std::nullopt;
            if (!vdst) {
                if (code.base_vertex_sgpr)
                    return std::nullopt;
                code.base_vertex_sgpr = sgpr;
            }
            break;
        }
        case InstEncoding::MUBUF: {
            const auto op = OpcodeMUBUF((token >> 18) & 0x7f);
            if (op > OpcodeMUBUF::BUFFER_LOAD_FORMAT_XYZW &&
                (op < OpcodeMUBUF::BUFFER_LOAD_DWORD || op > OpcodeMUBUF::BUFFER_LOAD_DWORDX3))
                return std::nullopt;
            count = 2;
            break;
        }
        case InstEncoding::MTBUF:
            if (OpcodeMTBUF((token >> 16) & 7) > OpcodeMTBUF::TBUFFER_LOAD_FORMAT_XYZW)
                return std::nullopt;
            count = 2;
            break;
        default:
            return std::nullopt;
        }
        if (count == 2 && !read(offset + 1, words[1]))
            return std::nullopt;
        GcnCodeSlice slice(words.data(), words.data() + count);
        auto inst = decoder.decodeInstruction(slice);
        if (inst.length != count * sizeof(u32))
            return std::nullopt;
        if (returns) {
            inst.opcode = Opcode::S_ENDPGM;
            code.instructions.push_back(inst);
            return code;
        }
        code.instructions.push_back(inst);
        offset += count;
    }
    return std::nullopt;
}

template <typename ReadWords>
static std::optional<Shader::Virtual::ResourcePrologue> CaptureVertexDescriptors(
    const Shader::Virtual::CompileResult& program, const Shader::Replay::VertexStage& vertex,
    std::span<const Shader::Replay::VertexInvocation> invocations,
    const Shader::Virtual::ResourcePrologue& uniform, ReadWords&& read_words) {
    namespace V = Shader::Virtual;
    namespace R = Shader::Replay;
    std::map<V::Mask, u32> captured;
    for (const auto& memory : uniform.memory) {
        if (!V::CaptureScalarWords(captured, memory.address, memory.words))
            return std::nullopt;
    }
    const auto read_once = [&](VAddr address, std::span<u32> words) {
        return V::ReadCapturedScalarWords(captured, address, words) ||
               (read_words(address, words) && V::CaptureScalarWords(captured, address, words));
    };
    V::ResourcePrologue result{};
    while (!invocations.empty()) {
        const auto lanes = R::NextVertexWave(invocations);
        const auto group = R::PrepareVertexWave(lanes, vertex);
        if (!group)
            return std::nullopt;
        auto bindings = V::DiscoverResourcePrologue(program.code, vertex.user_data, read_once, true,
                                                    &group->Waves()[0]);
        if (!bindings || !bindings->CompleteBuffers(program.buffer_mask, program.write_buffer_mask) ||
            !bindings->CompleteImages(program.image_mask) || !result.CaptureBindings(*bindings, true))
            return std::nullopt;
        invocations = invocations.subspan(lanes.size());
    }
    result.sgpr = uniform.sgpr;
    result.defined = uniform.defined;
    if (!result.SetMemory(V::PackScalarSnapshots(captured)))
        return std::nullopt;
    if (!result.CompleteBuffers(program.buffer_mask, program.write_buffer_mask) ||
        !result.CompleteImages(program.image_mask))
        return std::nullopt;
    return result;
}

struct Rasterizer::VirtualGraphicsResources {
    std::map<u32, Shader::Virtual::ResourcePrologue> stages;
    bool use_static_capture = true;
    bool changed{};
    u64 wave_budget = 262144;

    static u32 Context(Shader::HwStage stage, std::optional<u32> record = {}) {
        return static_cast<u32>(stage) + (record ? (*record + 1) * 8 : 0);
    }
};

bool Rasterizer::TryVirtualGraphics(bool is_indexed, u32 index_offset,
                                    const VirtualIndirectDraw* indirect, bool force_virtual) {
    if ((!force_virtual && !VirtualGraphicsEnabled(instance.SubgroupSize())) ||
        EmulatorSettings.IsPatchShaders() ||
        EmulatorSettings.IsShaderCollect())
        return false;
    static const bool reported = [this] {
        LOG_WARNING(Render_Vulkan,
                    "Native graphics rejected a draw; using experimental virtual Wave64 replay "
                    "on subgroup size {}. PS4 wave placement is not yet certified.",
                    instance.SubgroupSize());
        return true;
    }();
    (void)reported;
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    VirtualGraphicsResources capture;
    for (u32 retry = 0; retry <= Shader::Virtual::Gpu::MaxRawBuffers * 2 && capture.wave_budget;
         ++retry) {
        capture.changed = false;
        if (ExecuteVirtualGraphics(is_indexed, index_offset, indirect, capture))
            return true;
        if (capture.changed)
            continue;
        // Static seeds may describe unreachable resources, even after some
        // private waves have completed. Retry once with execution-derived
        // bindings only, retaining the common work budget and observed faults.
        if (!capture.use_static_capture)
            return false;
        capture.use_static_capture = false;
    }
    return false;
}

bool Rasterizer::ExecuteVirtualGraphics(bool is_indexed, u32 index_offset,
                                       const VirtualIndirectDraw* indirect,
                                       VirtualGraphicsResources& capture) {
    std::lock_guard gws_lock{virtual_gws_mutex};
    namespace V = Shader::Virtual;
    namespace R = Shader::Replay;
    namespace F = Shader::Fragment;
    const auto& regs = liverpool->regs;
    const u32 indirect_words = is_indexed ? 5 : 4;
    if (indirect && !R::IndirectArgumentBytes(1, indirect->stride, is_indexed)) {
        return false;
    }
    const auto& pc = regs.polygon_control;
    const auto& cc = regs.clipper_control;
    const auto& out = regs.vs_output_control;
    // These are separate stage ABIs even when this register block supplies
    // the same packed enable bits to both stages.
    const auto pre_raster_output_layout = Shader::GraphicsOutputLayout::Create(
        out.vs_out_misc_enable, out.vs_out_ccdist0_enable, out.vs_out_ccdist1_enable);
    const auto final_output_layout = Shader::GraphicsOutputLayout::Create(
        out.vs_out_misc_enable, out.vs_out_ccdist0_enable, out.vs_out_ccdist1_enable);
    const u32 user_clip_mask = cc.user_clip_plane_enable;
    const auto& db = regs.depth_control;
    const auto& ds = regs.depth_shader_control;
    const bool early_z_mode =
        (db.depth_enable || db.stencil_enable || db.depth_bounds_enable) &&
        AmdGpu::SupportsEarlyDepthTestCandidate(ds.z_order);
    const auto& vp = regs.viewport_control;
    if ((out.clip_distance_enable & out.cull_distance_enable) ||
        out.vs_out_misc_side_bus_ena)
        return false;
    const u32 sample_log2 = regs.aa_config.msaa_num_samples;
    if (sample_log2 > 3)
        return false;
    const u32 sample_count = 1u << sample_log2;
    const u32 depth_anchor_count = 1u << regs.depth_eqaa.max_anchor_samples;
    const u32 full_sample_mask = (1u << sample_count) - 1;
    const bool multisampled = sample_count != 1;
    if (regs.depth_eqaa.ps_iter_samples > sample_log2)
        return false;
    const u32 sample_iterations = regs.depth_eqaa.ps_iter_samples
                                      ? 1u << regs.depth_eqaa.ps_iter_samples
                                      : 1u;
    const bool sample_rate = multisampled && sample_iterations > 1;
    const bool alpha_coverage = regs.alpha_to_mask.enable && !ds.alpha_to_mask_disable;
    const bool color_disabled =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    if (alpha_coverage && (!multisampled ||
                           regs.depth_eqaa.alpha_to_mask_num_samples != sample_log2))
        return false;
    auto sample_masks = F::AllQuadSamples;
    if (std::ranges::any_of(regs.aa_mask.pixel, [full_sample_mask](u16 mask) {
            return (mask & full_sample_mask) != full_sample_mask;
        })) {
        if (!multisampled)
            return false;
        const auto masks = F::DecodeQuadSampleMasks(regs.aa_mask.pixel, sample_count);
        if (!masks)
            return false;
        sample_masks = *masks;
    }
    if (multisampled &&
        ((db.depth_write_enable && depth_anchor_count > 1 &&
          !instance.IsSampleRateShadingSupported()) ||
         regs.depth_eqaa.max_anchor_samples > sample_log2 ||
         regs.aa_config.msaa_exposed_samples != sample_log2 ||
         regs.depth_eqaa.overrasterization_amount ||
         regs.depth_eqaa.enable_postz_overrasterization)) {
        return false;
    }
    std::array<F::Point, 64> samples{};
    if (multisampled) {
        const auto locations = F::DecodeQuadSamplePositions(regs.aa_sample_locations, sample_count);
        if (!locations)
            return false;
        samples = *locations;
    } else {
        samples[0] = {F::Subpixel / 2, F::Subpixel / 2};
    }
    const bool tess_geometry = regs.stage_enable.raw == AmdGpu::ShaderStageEnable::LsHsEsGs;
    const bool tessellated =
        tess_geometry || regs.stage_enable.raw == AmdGpu::ShaderStageEnable::LsHs;
    const bool geometry = tess_geometry || regs.stage_enable.raw == AmdGpu::ShaderStageEnable::EsGs;
    const bool use_raster_stream_mask = regs.vgt_strmout_config.use_rast_stream_mask;
    const u32 raster_stream_mask = regs.vgt_strmout_config.rast_stream_mask;
    const bool raster_stream_mask_unsupported = geometry && use_raster_stream_mask &&
        (!raster_stream_mask || !std::has_single_bit(raster_stream_mask));
    const u32 raster_stream = geometry ? GetRasterStream(regs)
                                       : regs.vgt_strmout_config.rast_stream;
    const bool streamout_enabled =
        regs.vgt_strmout_config.streamout_0_en || regs.vgt_strmout_config.streamout_1_en ||
        regs.vgt_strmout_config.streamout_2_en || regs.vgt_strmout_config.streamout_3_en ||
        regs.vgt_strmout_buffer_config.raw;
    if (geometry && (raster_stream > 3 || raster_stream_mask_unsupported))
        return false;
    const bool tess_point_input = tessellated &&
                                  regs.tess_config.topology == AmdGpu::TessellationTopology::Point;
    const bool tess_line_input = tessellated &&
                                 regs.tess_config.topology == AmdGpu::TessellationTopology::Line;
    const bool tess_point_output = tess_point_input && !geometry;
    const bool tess_line_output = tess_line_input && !geometry;
    const bool tess_triangle_output = tessellated && !geometry &&
        (regs.tess_config.topology == AmdGpu::TessellationTopology::TriangleCw ||
         regs.tess_config.topology == AmdGpu::TessellationTopology::TriangleCcw);
    const bool point_draw = regs.primitive_type == AmdGpu::PrimitiveType::PointList;
    // RAST_STREAM is only a GS selector. Without GS the register can still
    // contain an unrelated/stale value (including 4..7), so do not pass it to
    // the four-entry per-stream GS type decoder.
    const auto gs_output_type = regs.vgt_gs_out_prim_type.GetPrimitiveType(
        geometry ? raster_stream : 0);
    const bool geometry_point_output =
        geometry && gs_output_type == AmdGpu::GsOutputPrimitiveType::PointList;
    const bool geometry_line_output =
        geometry && gs_output_type == AmdGpu::GsOutputPrimitiveType::LineStrip;
    const bool geometry_triangle_output =
        geometry && gs_output_type == AmdGpu::GsOutputPrimitiveType::TriangleStrip;
    const bool triangle_input = regs.primitive_type == AmdGpu::PrimitiveType::TriangleList ||
                                regs.primitive_type == AmdGpu::PrimitiveType::TriangleStrip ||
                                regs.primitive_type == AmdGpu::PrimitiveType::TriangleFan;
    const bool line_input = regs.primitive_type == AmdGpu::PrimitiveType::LineList ||
                            regs.primitive_type == AmdGpu::PrimitiveType::LineStrip;
    const bool vertex_kill_topology = point_draw || line_input || triangle_input;
    const bool geometry_kill_topology =
        geometry_point_output || geometry_line_output || geometry_triangle_output;
    const bool polygon_triangle_topology =
        geometry ? geometry_triangle_output : tessellated ? tess_triangle_output : triangle_input;
    const bool polygon_mode_enabled = pc.enable_polygon_mode != 0;
    const bool polygon_line_front =
        polygon_triangle_topology && polygon_mode_enabled &&
        pc.polygon_mode_front == AmdGpu::PolygonMode::Line;
    const bool polygon_line_back =
        polygon_triangle_topology && polygon_mode_enabled &&
        pc.polygon_mode_back == AmdGpu::PolygonMode::Line;
    const bool polygon_point_front =
        polygon_triangle_topology && polygon_mode_enabled &&
        pc.polygon_mode_front == AmdGpu::PolygonMode::Point;
    const bool polygon_point_back =
        polygon_triangle_topology && polygon_mode_enabled &&
        pc.polygon_mode_back == AmdGpu::PolygonMode::Point;
    const auto supported_polygon_mode = [](AmdGpu::PolygonMode mode) {
        return mode == AmdGpu::PolygonMode::Point || mode == AmdGpu::PolygonMode::Line ||
               mode == AmdGpu::PolygonMode::Fill;
    };
    const bool polygon_mode_candidate =
        !polygon_mode_enabled ||
        (pc.enable_polygon_mode == 3 && supported_polygon_mode(pc.polygon_mode_front) &&
         supported_polygon_mode(pc.polygon_mode_back));
    const bool edge_flag_lines = polygon_triangle_topology &&
                                 (polygon_line_front || polygon_line_back);
    // Kill is read from the final position-exporting stage. Direct TES is
    // limited to triangle-domain output; when GS follows tessellation, apply
    // the same bounded point/line/triangle stream rules used by ordinary GS.
    const bool vertex_kill_flag = out.use_vtx_kill_flag &&
        (geometry ? geometry_kill_topology
                  : tess_triangle_output || (!tessellated && vertex_kill_topology));
    // MISC13 is produced by the final position-exporting stage.  The replay
    // path already carries this value through TES/GS; only the primitive kind
    // determines whether point size is meaningful.
    const bool polygon_point_mode = polygon_point_front || polygon_point_back;
    const bool polygon_mode_replay = edge_flag_lines || polygon_point_mode;
    const bool point_size_enabled =
        out.use_vtx_point_size &&
        (point_draw || geometry_point_output || tess_point_output || polygon_point_mode);
    const bool viewport_indexed = out.use_vtx_viewport_idx;
    // C/C distance exports occupy POS2/POS3 in the virtual export ring. The
    // register bits are part of the ABI as well as the per-component masks;
    // accepting only one side would make replay read undefined distances or
    // treat a real distance export as an ordinary parameter.
    const u32 distance_mask = out.clip_distance_enable | out.cull_distance_enable;
    const bool ccdist0_used = (distance_mask & 0x0fu) != 0;
    const bool ccdist1_used = (distance_mask & 0xf0u) != 0;
    const bool gs_cut_enabled = geometry && out.use_vtx_gs_cut_flag;
    const bool edge_flag_fill_ignored = out.use_vtx_edge_flag && !geometry &&
                                        !polygon_line_front && !polygon_line_back;
    const bool unsupported_misc =
        (out.use_vtx_edge_flag && out.use_vtx_gs_cut_flag) ||
        (!out.vs_out_misc_enable &&
         (out.use_vtx_edge_flag || out.use_vtx_kill_flag || out.use_vtx_gs_cut_flag)) ||
        (out.vs_out_misc_enable &&
         ((!point_size_enabled && !viewport_indexed && !out.use_vtx_render_target_idx &&
           !gs_cut_enabled && !edge_flag_fill_ignored && !edge_flag_lines &&
           !vertex_kill_flag) ||
          (out.use_vtx_edge_flag && !edge_flag_fill_ignored && !edge_flag_lines) ||
          (out.use_vtx_kill_flag && !vertex_kill_flag) ||
          (out.use_vtx_kill_flag && out.use_vtx_render_target_idx) ||
          (out.use_vtx_gs_cut_flag && !gs_cut_enabled)));
    const bool indirect_base_registers =
        indirect && (indirect->vertex_sgpr_offset || indirect->instance_sgpr_offset);
    const bool indirect_batch = indirect && !tessellated && (!geometry || indirect_base_registers);
    const bool indirect_local_data = tessellated && indirect_base_registers;
    // Replay uses bounded attachments and late ordered merging.
    if ((!tessellated && !geometry && regs.stage_enable.raw != AmdGpu::ShaderStageEnable::Vs) ||
        raster_stream_mask_unsupported ||
        (!indirect && (!regs.num_indices || regs.num_indices > MaxVirtualGraphicsInputCount ||
                       regs.num_instances.NumInstances() > MaxVirtualGraphicsInstances)) ||
        (!color_disabled && regs.color_control.mode != AmdGpu::ColorControl::OperationMode::Normal) ||
        regs.color_control.degamma_enable ||
        ((ds.stencil_test_val_export_enable || ds.stencil_op_val_export_enable) && !db.stencil_enable) ||
        ds.coverage_to_mask_enable || (db.depth_write_enable && !db.depth_enable) ||
        (ds.z_export_enable && !db.depth_enable) ||
        bool(regs.mode_control.msaa_enable) != multisampled ||
        cc.clip_disable || (user_clip_mask & ~0x3fu) ||
        cc.dx_rasterization_kill || cc.zclip_near_disable || cc.zclip_far_disable ||
        cc.dx_linear_attr_clip_enable ||
        !polygon_mode_candidate ||
        // Polygon bias has a separate bounded Float32 slope-only admission
        // after the fragment ABI is known; unsupported bias profiles still
        // reject there instead of routing into this candidate.
        pc.persp_corr_dis || pc.multi_prim_ib_ena ||
        unsupported_misc ||
        bool(out.vs_out_ccdist0_enable) != ccdist0_used ||
        bool(out.vs_out_ccdist1_enable) != ccdist1_used ||
        (out.use_vtx_point_size && !point_size_enabled) ||
        (out.use_vtx_edge_flag && !edge_flag_fill_ignored && !edge_flag_lines) ||
        (out.use_vtx_kill_flag && !vertex_kill_flag) ||
        (out.use_vtx_gs_cut_flag && !gs_cut_enabled) ||
        vp.xy_transformed ||
        vp.z_transformed ||
        vp.w_transformed || regs.viewports[0].xscale == 0) {
        return false;
    }
    using ImageDesc = VideoCore::TextureCache::ImageDesc;
    struct Plane {
        ImageDesc desc;
        VideoCore::ImageInfo expected;
        decltype(texture_cache.FindImage(std::declval<ImageDesc&>())) id{};
        u32 target{};
        u32 bytes_per_pixel{};
        vk::ImageAspectFlags aspect{};
        bool write{};
        u64 offset{};
        vk::Format sample_view_format = vk::Format::eUndefined;
        F::ColorAttachmentLayout color_layout{};
        u32 base_layer{};
        u32 layers{1};
        u32 sample_count{1};
        std::vector<F::EqaaMap> color_maps;
        std::vector<F::RawColor> color_storage;
        std::vector<u32> fmask_words;
        VideoCore::ImageInfo fmask_info{};
        VAddr fmask_address{};
        u32 fmask_entry_bytes{};
        u32 fmask_entry_bits{};
    };
    std::vector<Plane> planes;
    F::MergerState merge;
    u32 packed_fp16_targets = 0, packed_unorm16_targets = 0, packed_snorm16_targets = 0;
    u32 integer_targets = 0, packed_uint16_targets = 0, packed_sint16_targets = 0;
    std::array<u32, F::TargetCount> export_masks{15, 15, 15, 15, 15, 15, 15, 15};
    std::array<u32, F::TargetCount> export_maps{
        0x7654, 0x7654, 0x7654, 0x7654, 0x7654, 0x7654, 0x7654, 0x7654};
    const auto& cb0_blend = regs.blend_control[0];
    const auto dual_factor = [](auto factor) {
        return F::IsDualSourceFactor(static_cast<u32>(factor));
    };
    const bool dual_source = !color_disabled && cb0_blend.enable &&
        !regs.color_buffers[0].info.blend_bypass &&
        (dual_factor(cb0_blend.color_src_factor) || dual_factor(cb0_blend.color_dst_factor) ||
         (cb0_blend.separate_alpha_blend &&
          (dual_factor(cb0_blend.alpha_src_factor) || dual_factor(cb0_blend.alpha_dst_factor))));
    if (dual_source) {
        if (!(regs.color_target_mask.GetMask(0) & regs.color_shader_mask.GetMask(0)))
            return false;
        // A second bound color target would conflict with the MRT1 source export.
        for (u32 t = 1; t < F::TargetCount; ++t)
            if (regs.color_target_mask.GetMask(t))
                return false;
    }
    const auto decode = [](auto src, auto dst, auto op, bool dual) {
        return F::DecodeGuestBlendEquation(static_cast<u32>(src), static_cast<u32>(dst),
                                            static_cast<u32>(op), dual);
    };
    u32 attachment_base_layer = 0;
    u32 attachment_layers = 0;
    const auto set_attachment_layers = [&](u32 base, u32 end) {
        if (end <= base)
            return false;
        const u32 count = end - base;
        if (!attachment_layers) {
            attachment_base_layer = base;
            attachment_layers = count;
            return true;
        }
        return attachment_base_layer == base && attachment_layers == count;
    };
    for (u32 t = 0; !color_disabled && t < F::TargetCount; ++t) {
        const u32 mask = regs.color_target_mask.GetMask(t) & regs.color_shader_mask.GetMask(t);
        if (!mask)
            continue;
        const auto& cb = regs.color_buffers[t];
        if (multisampled) {
            const auto layout = F::DecodeEqaaLayout(
                sample_log2, regs.depth_eqaa.max_anchor_samples, cb.attrib.num_fragments_log2,
                regs.aa_config.msaa_exposed_samples, regs.depth_eqaa.ps_iter_samples,
                ds.mask_export_enable ? regs.depth_eqaa.mask_export_num_samples : 0u,
                alpha_coverage ? regs.depth_eqaa.alpha_to_mask_num_samples : 0u);
            if (!layout || cb.attrib.num_samples_log2 != sample_log2 ||
                layout->exposed != layout->coverage)
                return false;
        }
        if (!cb || cb.NumSamples() > sample_count ||
            (multisampled && cb.NumSamples() < sample_count &&
             (!cb.FmaskAddress() || cb.info.compression)) ||
            (multisampled && cb.FmaskAddress() && cb.info.compression) ||
            (multisampled && cb.attrib.num_samples_log2 != sample_log2) ||
            !set_attachment_layers(cb.BaseSlice(), cb.NumSlices()) || cb.info.fast_clear ||
            cb.info.dcc_enable || cb.CmaskAddress() || cb.info.compression ||
            cb.attrib.force_dst_alpha_1 ||
            cb.GetNumberConversion() != AmdGpu::NumberConversion::None ||
            cb.info.endian != AmdGpu::ColorBuffer::EndianSwap::None ||
            cb.info.round_mode != AmdGpu::ColorBuffer::RoundMode::ByHalf) {
            return false;
        }
        const auto format = regs.color_export_format.GetFormat(t);
        const auto mapping = cb.Swizzle();
        if ((dual_source || (alpha_coverage && t == 0)) &&
            mapping != AmdGpu::IdentityMapping)
            return false;
        export_maps[t] = mapping.raw;
        const u32 export_bits = (1u << t) | (dual_source && t == 0 ? 2u : 0u);
        switch (format) {
        case AmdGpu::ShaderExportFormat::ABGR_FP16:
            packed_fp16_targets |= export_bits;
            break;
        case AmdGpu::ShaderExportFormat::ABGR_UNORM16:
            packed_unorm16_targets |= export_bits;
            break;
        case AmdGpu::ShaderExportFormat::ABGR_SNORM16:
            packed_snorm16_targets |= export_bits;
            break;
        case AmdGpu::ShaderExportFormat::ABGR_UINT16:
            packed_uint16_targets |= export_bits;
            break;
        case AmdGpu::ShaderExportFormat::ABGR_SINT16:
            packed_sint16_targets |= export_bits;
            break;
        case AmdGpu::ShaderExportFormat::R_32:
            if (dual_source || (alpha_coverage && t == 0))
                return false;
            export_masks[t] = 1;
            break;
        case AmdGpu::ShaderExportFormat::GR_32:
            if (dual_source || (alpha_coverage && t == 0))
                return false;
            export_masks[t] = 3;
            break;
        case AmdGpu::ShaderExportFormat::AR_32:
            if (dual_source)
                return false;
            export_masks[t] = 9;
            break;
        case AmdGpu::ShaderExportFormat::ABGR_32:
            break;
        default:
            return false;
        }
        ImageDesc desc(cb, liverpool->last_cb_extent[t]);
        auto& target = merge.targets[t];
        u32 channels = 4;
        switch (desc.info.pixel_format) {
        case vk::Format::eR8Uint:
            target.format = F::ColorFormat::Uint8;
            channels = 1;
            break;
        case vk::Format::eR8G8Uint:
            target.format = F::ColorFormat::Uint8;
            channels = 2;
            break;
        case vk::Format::eR8G8B8Uint:
            target.format = F::ColorFormat::Uint8;
            channels = 3;
            break;
        case vk::Format::eR8G8B8A8Uint:
            target.format = F::ColorFormat::Uint8;
            channels = 4;
            break;
        case vk::Format::eR8Sint:
            target.format = F::ColorFormat::Sint8;
            channels = 1;
            break;
        case vk::Format::eR8G8Sint:
            target.format = F::ColorFormat::Sint8;
            channels = 2;
            break;
        case vk::Format::eR8G8B8Sint:
            target.format = F::ColorFormat::Sint8;
            channels = 3;
            break;
        case vk::Format::eR8G8B8A8Sint:
            target.format = F::ColorFormat::Sint8;
            channels = 4;
            break;
        case vk::Format::eR16Uint:
            target.format = F::ColorFormat::Uint16;
            channels = 1;
            break;
        case vk::Format::eR16G16Uint:
            target.format = F::ColorFormat::Uint16;
            channels = 2;
            break;
        case vk::Format::eR16G16B16Uint:
            target.format = F::ColorFormat::Uint16;
            channels = 3;
            break;
        case vk::Format::eR16G16B16A16Uint:
            target.format = F::ColorFormat::Uint16;
            channels = 4;
            break;
        case vk::Format::eR16Sint:
            target.format = F::ColorFormat::Sint16;
            channels = 1;
            break;
        case vk::Format::eR16G16Sint:
            target.format = F::ColorFormat::Sint16;
            channels = 2;
            break;
        case vk::Format::eR16G16B16Sint:
            target.format = F::ColorFormat::Sint16;
            channels = 3;
            break;
        case vk::Format::eR16G16B16A16Sint:
            target.format = F::ColorFormat::Sint16;
            channels = 4;
            break;
        case vk::Format::eR32Uint:
            target.format = F::ColorFormat::Uint32;
            channels = 1;
            break;
        case vk::Format::eR32G32Uint:
            target.format = F::ColorFormat::Uint32;
            channels = 2;
            break;
        case vk::Format::eR32G32B32Uint:
            target.format = F::ColorFormat::Uint32;
            channels = 3;
            break;
        case vk::Format::eR32G32B32A32Uint:
            target.format = F::ColorFormat::Uint32;
            channels = 4;
            break;
        case vk::Format::eR32Sint:
            target.format = F::ColorFormat::Sint32;
            channels = 1;
            break;
        case vk::Format::eR32G32Sint:
            target.format = F::ColorFormat::Sint32;
            channels = 2;
            break;
        case vk::Format::eR32G32B32Sint:
            target.format = F::ColorFormat::Sint32;
            channels = 3;
            break;
        case vk::Format::eR32G32B32A32Sint:
            target.format = F::ColorFormat::Sint32;
            channels = 4;
            break;
        case vk::Format::eR8Unorm:
            target.format = F::ColorFormat::Unorm8;
            channels = 1;
            break;
        case vk::Format::eR8G8Unorm:
            target.format = F::ColorFormat::Unorm8;
            channels = 2;
            break;
        case vk::Format::eR8G8B8Unorm:
            target.format = F::ColorFormat::Unorm8;
            channels = 3;
            break;
        case vk::Format::eR8Snorm:
            target.format = F::ColorFormat::Snorm8;
            channels = 1;
            break;
        case vk::Format::eR8G8Snorm:
            target.format = F::ColorFormat::Snorm8;
            channels = 2;
            break;
        case vk::Format::eR8G8B8Snorm:
            target.format = F::ColorFormat::Snorm8;
            channels = 3;
            break;
        case vk::Format::eR16Unorm:
            target.format = F::ColorFormat::Unorm16;
            channels = 1;
            break;
        case vk::Format::eR16G16Unorm:
            target.format = F::ColorFormat::Unorm16;
            channels = 2;
            break;
        case vk::Format::eR16G16B16Unorm:
            target.format = F::ColorFormat::Unorm16;
            channels = 3;
            break;
        case vk::Format::eR16Snorm:
            target.format = F::ColorFormat::Snorm16;
            channels = 1;
            break;
        case vk::Format::eR16G16Snorm:
            target.format = F::ColorFormat::Snorm16;
            channels = 2;
            break;
        case vk::Format::eR16G16B16Snorm:
            target.format = F::ColorFormat::Snorm16;
            channels = 3;
            break;
        case vk::Format::eR16Sfloat:
            target.format = F::ColorFormat::Float16;
            channels = 1;
            break;
        case vk::Format::eR16G16Sfloat:
            target.format = F::ColorFormat::Float16;
            channels = 2;
            break;
        case vk::Format::eR16G16B16Sfloat:
            target.format = F::ColorFormat::Float16;
            channels = 3;
            break;
        case vk::Format::eR32Sfloat:
            target.format = F::ColorFormat::Float32;
            channels = 1;
            break;
        case vk::Format::eR32G32Sfloat:
            target.format = F::ColorFormat::Float32;
            channels = 2;
            break;
        case vk::Format::eR32G32B32Sfloat:
            target.format = F::ColorFormat::Float32;
            channels = 3;
            break;
        case vk::Format::eR8G8B8Srgb:
            target.format = F::ColorFormat::Srgb8;
            channels = 3;
            break;
        case vk::Format::eR8G8B8A8Unorm:
            target.format = F::ColorFormat::Unorm8;
            break;
        case vk::Format::eR8G8B8A8Srgb:
            target.format = F::ColorFormat::Srgb8;
            break;
        case vk::Format::eR8G8B8A8Snorm:
            target.format = F::ColorFormat::Snorm8;
            break;
        case vk::Format::eR16G16B16A16Unorm:
            target.format = F::ColorFormat::Unorm16;
            break;
        case vk::Format::eR16G16B16A16Snorm:
            target.format = F::ColorFormat::Snorm16;
            break;
        case vk::Format::eR16G16B16A16Sfloat:
            target.format = F::ColorFormat::Float16;
            break;
        case vk::Format::eA2B10G10R10UnormPack32:
            target.format = F::ColorFormat::Unorm1010102;
            break;
        case vk::Format::eA2B10G10R10SnormPack32:
            target.format = F::ColorFormat::Snorm1010102;
            break;
        case vk::Format::eA2B10G10R10UintPack32:
            target.format = F::ColorFormat::Uint1010102;
            break;
        case vk::Format::eA2B10G10R10SintPack32:
            target.format = F::ColorFormat::Sint1010102;
            break;
        case vk::Format::eE5B9G9R9UfloatPack32:
            if (AmdGpu::DataFormat(cb.info.format) != AmdGpu::DataFormat::Format5_9_9_9 ||
                cb.GetFixedNumberFormat() != AmdGpu::NumberFormat::Float)
                return false;
            target.format = F::ColorFormat::E5B9G9R9;
            channels = 3;
            break;
        case vk::Format::eB10G11R11UfloatPack32:
            if (AmdGpu::DataFormat(cb.info.format) != AmdGpu::DataFormat::Format10_11_11)
                return false;
            target.format = F::ColorFormat::Ufloat111110;
            channels = 3;
            break;
        case vk::Format::eR5G6B5UnormPack16:
            if (cb.GetDataFmt() != AmdGpu::DataFormat::Format5_6_5)
                return false;
            switch (cb.GetNumberFmt()) {
            case AmdGpu::NumberFormat::Unorm:
                target.format = F::ColorFormat::Unorm565;
                break;
            case AmdGpu::NumberFormat::Uint:
                target.format = F::ColorFormat::Uint565;
                break;
            case AmdGpu::NumberFormat::Sint:
                target.format = F::ColorFormat::Sint565;
                break;
            default:
                return false;
            }
            channels = 3;
            break;
        case vk::Format::eA1R5G5B5UnormPack16:
            if (cb.GetDataFmt() != AmdGpu::DataFormat::Format1_5_5_5)
                return false;
            switch (cb.GetNumberFmt()) {
            case AmdGpu::NumberFormat::Unorm:
                target.format = F::ColorFormat::Unorm5551;
                break;
            case AmdGpu::NumberFormat::Uint:
                // Vulkan has no packed 1:5:5:5 UINT attachment. The physical
                // image remains the same 16-bit word; the virtual merger
                // treats its fields as integer exports and never blends them.
                target.format = F::ColorFormat::Uint5551;
                break;
            case AmdGpu::NumberFormat::Sint:
                target.format = F::ColorFormat::Sint5551;
                break;
            default:
                return false;
            }
            break;
        case vk::Format::eR5G5B5A1UnormPack16:
            if (AmdGpu::DataFormat(cb.info.format) != AmdGpu::DataFormat::Format5_5_5_1)
                return false;
            switch (cb.GetNumberFmt()) {
            case AmdGpu::NumberFormat::Unorm:
                target.format = F::ColorFormat::Unorm5551AlphaLow;
                break;
            case AmdGpu::NumberFormat::Uint:
                target.format = F::ColorFormat::Uint5551AlphaLow;
                break;
            case AmdGpu::NumberFormat::Sint:
                target.format = F::ColorFormat::Sint5551AlphaLow;
                break;
            default:
                return false;
            }
            break;
        case vk::Format::eB4G4R4A4UnormPack16:
            if (AmdGpu::DataFormat(cb.info.format) != AmdGpu::DataFormat::Format4_4_4_4)
                return false;
            switch (cb.GetNumberFmt()) {
            case AmdGpu::NumberFormat::Unorm:
                target.format = F::ColorFormat::Unorm4444;
                break;
            case AmdGpu::NumberFormat::Uint:
                target.format = F::ColorFormat::Uint4444;
                break;
            case AmdGpu::NumberFormat::Sint:
                target.format = F::ColorFormat::Sint4444;
                break;
            default:
                return false;
            }
            break;
        case vk::Format::eR32G32B32A32Sfloat:
            target.format = F::ColorFormat::Float32;
            break;
        default:
            return false;
        }
        const bool integer_color = F::IntegerColor(target.format);
        const u32 bit = 1u << t;
        const bool packed_unsigned = (packed_uint16_targets & bit) != 0;
        const bool packed_signed = (packed_sint16_targets & bit) != 0;
        if (integer_color) {
            if (dual_source || (alpha_coverage && t == 0) ||
                ((packed_fp16_targets | packed_unorm16_targets | packed_snorm16_targets) & bit) ||
                (packed_unsigned && F::SignedColor(target.format)) ||
                (packed_signed && !F::SignedColor(target.format)))
                return false;
            integer_targets |= bit;
        } else if (packed_unsigned || packed_signed) {
            return false;
        }
        const auto color_layout = F::ColorAttachmentLayout::Describe(target.format, channels);
        const u32 guest_components = AmdGpu::NumComponents(AmdGpu::DataFormat(cb.info.format));
        if (!color_layout ||
            (guest_components != channels &&
             !(target.format == F::ColorFormat::E5B9G9R9 && guest_components == 4)))
            return false;
        target.write_mask = mapping.ApplyMask(mask & export_masks[t]) & color_layout->PresentMask();
        if (!target.write_mask) {
            target.format = F::ColorFormat::None;
            continue;
        }
        if (target.format == F::ColorFormat::E5B9G9R9 && target.write_mask != 7u)
            return false;
        const u32 texel_bytes = color_layout->bytes_per_pixel;
        // Use a dword per narrow multisample texel to avoid sharing SSBO
        // words across invocations. Single-sample copies stay tightly packed.
        const bool color_multisampled = cb.NumSamples() > 1;
        const u32 bytes_per_pixel = color_multisampled ? std::max(4u, texel_bytes) : texel_bytes;
        auto sample_view_format = desc.info.pixel_format;
        if (color_multisampled) {
            // Three-component packed dwords may use a raw R32_UINT view, but
            // unpacked RGB must not be widened across adjacent texels.
            const auto raw_dword = vk::Format::eR32Uint;
            const bool packed_rgb_dword = channels == 3 && texel_bytes == sizeof(u32) &&
                VideoCore::IsVulkanFormatCompatible(desc.info.pixel_format, raw_dword) &&
                VideoCore::IsVulkanFormatCompatible(raw_dword, desc.info.pixel_format);
            if ((channels == 3 && !packed_rgb_dword) ||
                !instance.IsMultisampleStorageImageSupported())
                return false;
            if ((texel_bytes < 4 || texel_bytes == 8) &&
                !instance.IsStorageImageExtendedFormatsSupported())
                return false;
            if (desc.info.pixel_format != vk::Format::eR8G8B8A8Unorm) {
                switch (texel_bytes) {
                case 1: sample_view_format = vk::Format::eR8Uint; break;
                case 2: sample_view_format = vk::Format::eR16Uint; break;
                case 4: sample_view_format = vk::Format::eR32Uint; break;
                case 8: sample_view_format = vk::Format::eR16G16B16A16Uint; break;
                case 16: sample_view_format = vk::Format::eR32G32B32A32Uint; break;
                default: return false;
                }
            }
            if (!instance.IsFormatSupported(sample_view_format,
                                            vk::FormatFeatureFlagBits2::eStorageImage))
                return false;
            if (!VideoCore::IsVulkanFormatCompatible(desc.info.pixel_format, sample_view_format) ||
                !VideoCore::IsVulkanFormatCompatible(sample_view_format, desc.info.pixel_format))
                return false;
        }
        const auto& blend = regs.blend_control[t];
        const u32 rop3 = static_cast<u32>(regs.color_control.rop3);
        const bool blend_enabled = blend.enable && !cb.info.blend_bypass;
        if (target.format == F::ColorFormat::E5B9G9R9 &&
            (blend_enabled || rop3 != 0xccu))
            return false;
        if (F::PackedUnorm16Color(target.format) &&
            cb.GetNumberFmt() != AmdGpu::NumberFormat::Unorm)
            return false;
        if ((blend_enabled && (integer_color || export_masks[t] != 15u)) ||
            !F::SupportsGuestColorLogic(rop3, target.format, blend_enabled, blend.disable_rop3))
            return false;
        target.logic = regs.color_control.rop3 != AmdGpu::ColorControl::LogicOp::Copy;
        target.rop3 = static_cast<u8>(rop3);
        if (blend_enabled) {
            const auto rgb =
                decode(blend.color_src_factor, blend.color_dst_factor, blend.color_func,
                       dual_source && t == 0);
            const auto alpha =
                blend.separate_alpha_blend
                    ? decode(blend.alpha_src_factor, blend.alpha_dst_factor, blend.alpha_func,
                             dual_source && t == 0)
                    : rgb;
            if (!rgb || !alpha || (blend.NeedsSelfScale() && blend.separate_alpha_blend))
                return false;
            target.blend = true;
            target.separate_alpha = blend.separate_alpha_blend;
            target.scaled_minmax = blend.NeedsSelfScale();
            target.rgb = *rgb;
            target.alpha = *alpha;
            merge.blend_constant = regs.blend_constants;
        }
        planes.push_back(
            {desc, desc.info, {}, t, bytes_per_pixel, vk::ImageAspectFlagBits::eColor, true, 0,
             sample_view_format, *color_layout});
        planes.back().sample_count = cb.NumSamples();
        planes.back().base_layer = attachment_base_layer;
        planes.back().layers = attachment_layers;
    }
    if (db.depth_enable || db.stencil_enable || db.depth_bounds_enable) {
        const auto& depth = regs.depth_buffer;
        const auto& render = regs.depth_render_control;
        const auto& view = regs.depth_view;
        const auto& override = regs.depth_render_override;
        if (!depth.DepthValid() || (db.stencil_enable && !depth.StencilValid()) ||
            (depth.stencil_info.format != AmdGpu::DepthBuffer::StencilFormat::Invalid &&
             !depth.StencilValid()) ||
            depth.NumSamples() != depth_anchor_count || depth.NumSamples() > sample_count ||
            depth.z_info.tile_surface_enable ||
            !set_attachment_layers(view.slice_start, view.NumSlices()) || render.depth_clear_enable ||
            render.stencil_clear_enable || render.depth_copy || render.stencil_copy ||
            render.resummarize_enable || render.decompress_enable ||
            override.force_shader_z_order || override.force_color_kill || override.force_z_read ||
            override.force_z_dirty || override.force_z_valid ||
            // LateZ/ReZ use the ordinary post-shader merger. EarlyZLateZ and
            // EarlyZReZ are admitted later only for a fragment shader without
            // depth/stencil exports, kill, or external side effects; the
            // merger still commits depth/stencil once in primitive order.
            (!AmdGpu::SupportsPostShaderDepthTestCandidate(ds.z_order) && !early_z_mode) ||
            ds.depth_before_shader ||
            ds.conservative_z_export != AmdGpu::ConservativeDepth::Any ||
            (early_z_mode &&
             (ds.z_export_enable || ds.stencil_test_val_export_enable ||
              ds.stencil_op_val_export_enable || ds.kill_enable || ds.exec_on_hier_fail ||
              ds.exec_on_noop)) ||
            (db.depth_write_enable && (view.z_read_only || !depth.DepthWriteValid() ||
                                       depth.DepthWriteAddress() != depth.DepthAddress()))) {
            return false;
        }
        ImageDesc desc(depth, view, db, 0, liverpool->last_db_extent);
        if (depth.NumSamples() > 1 &&
            !instance.IsFormatSupported(desc.info.pixel_format,
                                        vk::FormatFeatureFlagBits2::eSampledImage))
            return false;
        u32 bytes_per_pixel;
        switch (desc.info.pixel_format) {
        case vk::Format::eD16Unorm:
        case vk::Format::eD16UnormS8Uint:
            merge.depth_format = F::DepthFormat::Unorm16;
            bytes_per_pixel = depth.NumSamples() > 1 ? 4u : 2u;
            break;
        case vk::Format::eD32Sfloat:
        case vk::Format::eD32SfloatS8Uint:
            merge.depth_format = F::DepthFormat::Float32;
            bytes_per_pixel = 4;
            break;
        case vk::Format::eD24UnormS8Uint:
            merge.depth_format = F::DepthFormat::Unorm24;
            bytes_per_pixel = 4;
            break;
        default:
            return false;
        }
        merge.depth_test = db.depth_enable;
        merge.depth_write = db.depth_write_enable;
        merge.depth_compare = static_cast<F::Compare>(db.depth_func);
        merge.depth_bounds = db.depth_bounds_enable;
        merge.depth_bounds_stored = db.depth_bounds_enable;
        if (merge.depth_bounds) {
            merge.min_depth = regs.depth_bounds_min;
            merge.max_depth = regs.depth_bounds_max;
            if (merge.min_depth < 0.f || merge.max_depth > 1.f)
                return false;
        }
        merge.color_on_depth_fail = db.enable_color_writes_on_depth_fail;
        merge.disable_color_on_pass = db.disable_color_writes_on_depth_pass;
        planes.push_back({desc,
                          desc.info,
                          {},
                          F::TargetCount,
                          bytes_per_pixel,
                          vk::ImageAspectFlagBits::eDepth,
                          merge.depth_write});
        planes.back().sample_count = depth.NumSamples();
        planes.back().base_layer = attachment_base_layer;
        planes.back().layers = attachment_layers;
        if (db.stencil_enable) {
            const auto& sc = regs.stencil_control;
            const auto make_face = [](auto compare, auto fail, auto zfail, auto pass,
                                      const AmdGpu::StencilRefMask& ref) {
                return F::StencilFace{static_cast<F::Compare>(compare),
                                      static_cast<F::StencilOp>(fail),
                                      static_cast<F::StencilOp>(zfail),
                                      static_cast<F::StencilOp>(pass),
                                      ref.stencil_test_val,
                                      ref.stencil_op_val,
                                      ref.stencil_mask,
                                      ref.stencil_write_mask};
            };
            merge.stencil_test = true;
            merge.backface_stencil = db.backface_enable;
            merge.front =
                make_face(db.stencil_ref_func, sc.stencil_fail_front, sc.stencil_zfail_front,
                          sc.stencil_zpass_front, regs.stencil_ref_front);
            merge.back = make_face(db.stencil_bf_func, sc.stencil_fail_back, sc.stencil_zfail_back,
                                   sc.stencil_zpass_back, regs.stencil_ref_back);
            const auto modifies = [](const F::StencilFace& face) {
                return face.write_mask &&
                       (face.fail != F::StencilOp::Keep || face.depth_fail != F::StencilOp::Keep ||
                        face.pass != F::StencilOp::Keep);
            };
            const bool write =
                modifies(merge.front) || (merge.backface_stencil && modifies(merge.back));
            if (depth.NumSamples() > 1 && write && !instance.IsSampleRateShadingSupported())
                return false;
            if (write && (view.stencil_read_only || !depth.StencilWriteValid() ||
                          depth.StencilWriteAddress() != depth.StencilAddress()))
                return false;
            planes.push_back({desc,
                              desc.info,
                              {},
                              F::TargetCount + 1,
                              depth.NumSamples() > 1 ? 4u : 1u,
                              vk::ImageAspectFlagBits::eStencil,
                              write});
            planes.back().sample_count = depth.NumSamples();
            planes.back().base_layer = attachment_base_layer;
            planes.back().layers = attachment_layers;
        }
    } else if (db.enable_color_writes_on_depth_fail || db.disable_color_writes_on_depth_pass) {
        return false;
    }
    const bool attachmentless = planes.empty();
    const u32 layer_count = attachment_layers ? attachment_layers : 1;
    if (!F::ValidState(merge) || (attachmentless && (multisampled || alpha_coverage)))
        return false;
    R::TriangleDrawInput draw;
    if (tessellated &&
        (regs.primitive_type != AmdGpu::PrimitiveType::PatchPrimitive ||
         !regs.ls_hs_config.num_patches || regs.ls_hs_config.num_patches > 128 ||
         u32{regs.ls_hs_config.num_patches} * regs.ls_hs_config.hs_input_control_points >
             V::WorkgroupState::MaxInvocations ||
         u32{regs.ls_hs_config.num_patches} * regs.ls_hs_config.hs_output_control_points >
             V::WorkgroupState::MaxInvocations ||
         !regs.ls_hs_config.hs_input_control_points ||
         regs.ls_hs_config.hs_input_control_points > 32 ||
         !regs.ls_hs_config.hs_output_control_points ||
         regs.ls_hs_config.hs_output_control_points > 16 || regs.hs_program.settings.oc_lds_en ||
         regs.ls_program.settings.oc_lds_en ||
         (geometry ? regs.es_program.settings.oc_lds_en : regs.vs_program.settings.oc_lds_en) ||
         (regs.tess_config.type != AmdGpu::TessellationType::Isoline &&
          regs.tess_config.type != AmdGpu::TessellationType::Triangle &&
          regs.tess_config.type != AmdGpu::TessellationType::Quad) ||
         (regs.tess_config.type == AmdGpu::TessellationType::Isoline
              ? (!tess_point_input && !tess_line_input)
              : (regs.tess_config.topology != AmdGpu::TessellationTopology::Point &&
                 regs.tess_config.topology != AmdGpu::TessellationTopology::TriangleCw &&
                 regs.tess_config.topology != AmdGpu::TessellationTopology::TriangleCcw))))
        return false;
    const bool line_draw = regs.primitive_type == AmdGpu::PrimitiveType::LineList ||
                           regs.primitive_type == AmdGpu::PrimitiveType::LineStrip ||
                           regs.primitive_type == AmdGpu::PrimitiveType::LineLoop;
    const bool adjacency_draw = regs.primitive_type == AmdGpu::PrimitiveType::AdjLineList ||
                                regs.primitive_type == AmdGpu::PrimitiveType::AdjLineStrip ||
                                regs.primitive_type == AmdGpu::PrimitiveType::AdjTriangleList ||
                                regs.primitive_type == AmdGpu::PrimitiveType::AdjTriangleStrip;
    const bool rectangle_draw = regs.primitive_type == AmdGpu::PrimitiveType::RectList;
    const bool quad_draw = regs.primitive_type == AmdGpu::PrimitiveType::QuadList ||
                           regs.primitive_type == AmdGpu::PrimitiveType::QuadStrip;
    const bool polygon_draw = regs.primitive_type == AmdGpu::PrimitiveType::Polygon;
    const u32 line_control = regs.reg_array[0xA2F7]; // PA_SC_LINE_CNTL
    const u32 interp_control = regs.reg_array[0xA1B5]; // SPI_INTERP_CONTROL_0
    const bool point_raster =
        point_draw || geometry_point_output || tess_point_output || polygon_point_mode;
    const bool line_raster = line_draw || geometry_line_output || tess_line_output || edge_flag_lines;
    const u32 line_stipple = regs.reg_array[0xA283]; // PA_SC_LINE_STIPPLE
    const u32 line_stipple_control = regs.reg_array[0xA209]; // PA_SU_LINE_STIPPLE_CNTL
    const auto replay_line_stipple = regs.mode_control.line_stripple_enable
                                         ? F::DecodeLineStipple(line_stipple,
                                                                line_stipple_control)
                                         : std::optional{F::LineStipple{}};
    const auto point_size_range = R::PointSizeRange::Decode(regs.reg_array[0xA280]);
    const auto point_sprite = point_raster ? R::PointSpriteControl::Decode(interp_control)
                                           : std::nullopt;
    if ((point_draw || line_draw) && (tessellated || geometry))
        return false;
    if (rectangle_draw && (tessellated || geometry))
        return false;
    if (adjacency_draw && (!geometry || tessellated))
        return false;
    if (quad_draw && (tessellated || geometry))
        return false;
    if (polygon_draw && (tessellated || geometry))
        return false;
    if (point_raster && (!point_size_range || ((interp_control & 2u) && !point_sprite)))
        return false;
    // The private rasterizer uses a bounded software width profile. Wider
    // lines remain rejected instead of being clamped to a different width.
    if (line_raster && (!replay_line_stipple ||
                        !regs.line_control.width_fixed_point ||
                        regs.line_control.width_fixed_point > 512u ||
                        (line_control & ~0x1400u)))
        return false;
    if (polygon_mode_replay && out.use_vtx_gs_cut_flag)
        return false;
    switch (regs.primitive_type) {
    case AmdGpu::PrimitiveType::PointList:
        draw.topology = R::Topology::PointList;
        break;
    case AmdGpu::PrimitiveType::LineList:
        draw.topology = R::Topology::LineList;
        break;
    case AmdGpu::PrimitiveType::LineStrip:
        draw.topology = R::Topology::LineStrip;
        break;
    case AmdGpu::PrimitiveType::LineLoop:
        draw.topology = R::Topology::LineLoop;
        break;
    case AmdGpu::PrimitiveType::PatchPrimitive:
        if (!tessellated)
            return false;
        break;
    case AmdGpu::PrimitiveType::TriangleList:
        draw.topology = R::Topology::TriangleList;
        break;
    case AmdGpu::PrimitiveType::TriangleStrip:
        draw.topology = R::Topology::TriangleStrip;
        break;
    case AmdGpu::PrimitiveType::TriangleFan:
        draw.topology = R::Topology::TriangleFan;
        break;
    case AmdGpu::PrimitiveType::Polygon:
        draw.topology = R::Topology::TriangleFan;
        break;
    case AmdGpu::PrimitiveType::RectList:
        // RectList has three clip-space corners per primitive.  Keep the
        // triangle topology for vertex assembly and switch coverage to the
        // integer rectangle adapter below.
        draw.topology = R::Topology::TriangleList;
        break;
    case AmdGpu::PrimitiveType::AdjLineList:
        draw.topology = R::Topology::AdjacentLineList;
        break;
    case AmdGpu::PrimitiveType::AdjLineStrip:
        draw.topology = R::Topology::AdjacentLineStrip;
        break;
    case AmdGpu::PrimitiveType::AdjTriangleList:
        draw.topology = R::Topology::AdjacentTriangleList;
        break;
    case AmdGpu::PrimitiveType::AdjTriangleStrip:
        draw.topology = R::Topology::AdjacentTriangleStrip;
        break;
    case AmdGpu::PrimitiveType::QuadList:
        draw.topology = R::Topology::QuadList;
        break;
    case AmdGpu::PrimitiveType::QuadStrip:
        draw.topology = R::Topology::QuadStrip;
        break;
    default:
        return false;
    }
    draw.strict = false; // Only reachable through explicit diagnostic opt-in.
    draw.vertex_count = regs.num_indices;
    draw.base_vertex = is_indexed ? static_cast<s64>(static_cast<s32>(regs.index_offset))
                                  : static_cast<s64>(regs.index_offset);
    draw.instance_count = regs.num_instances.NumInstances();
    draw.last_provoking = pc.provoking_vtx_last == AmdGpu::ProvokingVtxLast::Last;
    if (is_indexed && (regs.enable_primitive_restart & 1)) {
        draw.restart = GuestPrimitiveRestartIndex(regs);
    }
    const auto compile =
        [this, packed_targets = packed_fp16_targets | packed_unorm16_targets | packed_snorm16_targets |
                                packed_uint16_targets | packed_sint16_targets]
        (const AmdGpu::ShaderProgram& pgm, bool fragment,
         std::optional<V::TessFactorTarget> factor = {},
         std::optional<V::GeometryRingLayout> ring = {}, bool allow_fetch = false)
        -> V::CompileResult {
        if (!pgm.Address<u32*>() || pgm.settings.scratch_en ||
            pgm.settings.num_user_regs > pgm.user_data.size()) {
            return {};
        }
        const auto params = AmdGpu::GetParams(pgm);
        if (params.code.empty() || params.code.size() > MaxVirtualShaderCodeWords) {
            return {};
        }
        Shader::Gcn::GcnCodeSlice slice(params.code.data(),
                                        params.code.data() + params.code.size());
        Shader::Gcn::GcnDecodeContext decoder;
        std::vector<Shader::Gcn::GcnInst> decoded;
        while (!slice.atEnd()) {
            decoded.push_back(decoder.decodeInstruction(slice));
        }
        if (factor) {
            // The special offset is virtualized only for the private factor
            // store, never as a general-purpose scalar input.
            for (const auto& inst : decoded) {
                const bool store = inst.opcode == Shader::Gcn::Opcode::BUFFER_STORE_DWORD ||
                                   inst.opcode == Shader::Gcn::Opcode::BUFFER_STORE_DWORDX2 ||
                                   inst.opcode == Shader::Gcn::Opcode::BUFFER_STORE_DWORDX3 ||
                                   inst.opcode == Shader::Gcn::Opcode::BUFFER_STORE_DWORDX4;
                for (u32 i = 0; i < inst.src.size(); ++i) {
                    const auto& operand = inst.src[i];
                    if (operand.field == Shader::Gcn::OperandField::ScalarGPR &&
                        operand.code == factor->offset_sgpr &&
                        !(store && i == 3 && inst.src[2].code * 4 == factor->descriptor_sgpr))
                        return {V::CompileStatus::UnsupportedOperand, 0, {}};
                }
            }
        }
        const auto limits = V::RelativeRegisterLimits::FromProgram(pgm.settings.num_sgprs,
                                                                  pgm.settings.num_vgprs);
        const u32 fp32 = static_cast<u32>(pgm.settings.fp_round_mode32) |
                         (static_cast<u32>(pgm.settings.fp_denorm_mode32) << 2);
        const u32 fp64 = static_cast<u32>(pgm.settings.fp_round_mode64) |
                         (static_cast<u32>(pgm.settings.fp_denorm_mode64) << 2);
        const auto lower = [&](const V::FetchShaderReplay* fetch) {
            auto compiled = V::CompileVirtualProgram(decoded, fp32, fragment,
                                                     fragment ? packed_targets : 0, factor, {},
                                                     ring, {}, fp64, limits, fetch, pgm.Address<VAddr>());
            return compiled;
        };
        using namespace Shader::Gcn;
        const auto call = std::ranges::find(decoded, Opcode::S_SWAPPC_B64, &GcnInst::opcode);
        if (call == decoded.end() || !allow_fetch)
            return lower(nullptr);
        const auto& source = call->src[0];
        const auto& link = call->dst[0];
        const u32 user_count = pgm.settings.num_user_regs;
        if (source.field != OperandField::ScalarGPR || (source.code & 1u) ||
            source.code + 1 >= user_count || link.field != OperandField::ScalarGPR ||
            (link.code & 1u) || link.code >= V::OrdinaryScalarRegisters - 1)
            return lower(nullptr);
        const VAddr address = u64{pgm.user_data[source.code]} |
                              (u64{pgm.user_data[source.code + 1]} << 32);
        auto fetch_code = ReadVirtualFetchCode(address, link.code, user_count,
                                              [this](VAddr addr, std::span<u32> words) {
                                                  return ReadVirtualShaderMemory(addr, words);
                                              });
        if (!fetch_code)
            return lower(nullptr);
        const auto body = V::CompileVirtualProgram(fetch_code->instructions, fp32, false, 0,
                                                   {}, {}, {}, {}, fp64, limits, nullptr, address);
        const V::FetchShaderReplay fetch{address, pgm.Address<VAddr>(), link.code, body,
                                         fetch_code->base_vertex_sgpr};
        return lower(&fetch);
    };
    R::FragmentExportLayout exports{bool(ds.z_export_enable), bool(ds.mask_export_enable),
                                          regs.depth_eqaa.mask_export_num_samples,
                                          packed_fp16_targets, dual_source, packed_unorm16_targets,
                                          packed_snorm16_targets, bool(ds.kill_enable)};
    exports.stencil_test_ref = ds.stencil_test_val_export_enable;
    exports.stencil_op_ref = ds.stencil_op_val_export_enable;
    exports.integer_targets = integer_targets;
    exports.packed_uint16_targets = packed_uint16_targets;
    exports.packed_sint16_targets = packed_sint16_targets;
    exports.component_masks = export_masks;
    exports.component_maps = export_maps;
    u32 mrtz_components = 0;
    switch (regs.z_export_format) {
    case AmdGpu::ShaderExportFormat::R_32: mrtz_components = 1; break;
    case AmdGpu::ShaderExportFormat::GR_32: mrtz_components = 3; break;
    case AmdGpu::ShaderExportFormat::ABGR_32: mrtz_components = 15; break;
    default: break;
    }
    if (!exports.ValidComponents() ||
        (exports.sample_mask && exports.mask_log2_samples != sample_log2) ||
        (exports.Components() & ~mrtz_components))
        return false;
    std::vector<V::GeometryCopyAttribute> copy_attributes;
    std::optional<V::GeometryRingLayout> es_ring, gs_ring;
    u32 gs_input_mask = 0, gs_input_special_targets = 0, gs_input_special_components = 0,
        gs_output_mask = 0, gs_output_special_targets = 0, gs_output_special_components = 0;
    bool geometry_input_point_size = false;
    bool geometry_input_viewport_index = false;
    bool geometry_input_render_target_index = false;
    bool geometry_input_edge_flag = false;
    u32 geometry_output_corners = 3;
    constexpr u32 gs_input_slot = 120, gs_output_slot = 124;
    if (geometry) {
        const u32 input_components = regs.vgt_esgs_ring_itemsize;
        // The copy/raster stream has its own ring stride and primitive type.
        // The virtual export ring contains the same declared outputs for each
        // emitted stream, while the selected stream controls the copy-shader
        // byte offsets and primitive assembly below.
        const u32 output_components = regs.vgt_gs_vert_itemsize[raster_stream];
        const u32 max_vertices = regs.vgt_gs_max_vert_out;
        if (regs.vgt_gs_mode.onchip || regs.vgt_gs_mode.es_passthru ||
            regs.vgt_gs_instance_cnt.IsEnabled() ||
            input_components < 4 || input_components > 132 || input_components % 4 ||
            !output_components || output_components > 132 || !max_vertices || max_vertices > 256 ||
            !regs.vs_program.Address<u32*>())
            return false;
        switch (gs_output_type) {
        case AmdGpu::GsOutputPrimitiveType::PointList:
            geometry_output_corners = 1;
            break;
        case AmdGpu::GsOutputPrimitiveType::LineStrip:
            geometry_output_corners = 2;
            break;
        case AmdGpu::GsOutputPrimitiveType::TriangleStrip:
            geometry_output_corners = 3;
            break;
        default:
            return false;
        }
        const auto copy = AmdGpu::GetParams(regs.vs_program);
        if (copy.code.empty() || copy.code.size() > MaxVirtualShaderCodeWords)
            return false;
        Shader::Gcn::GcnCodeSlice slice(copy.code.data(), copy.code.data() + copy.code.size());
        Shader::Gcn::GcnDecodeContext decoder;
        std::vector<Shader::Gcn::GcnInst> decoded;
        while (!slice.atEnd())
            decoded.push_back(decoder.decodeInstruction(slice));
        auto mapping = V::ParseVirtualGeometryCopy(decoded);
        if (!mapping)
            return false;
        copy_attributes = std::move(*mapping);
        std::array<u32, 64> written{};
        for (const auto& attr : copy_attributes) {
            if (attr.target >= written.size() || attr.component >= 4 ||
                attr.byte_offset % (max_vertices * 64) ||
                attr.byte_offset / (max_vertices * 64) >= output_components)
                return false;
            written[attr.target] |= 1u << attr.component;
        }
        if (written[12] != 15)
            return false;
        for (u32 t = 32; t < 64; ++t) {
            if (written[t] && written[t] != 15)
                return false;
            if (written[t])
                gs_output_mask |= 1u << (t - 32);
        }
        // The ESGS ring is ordered as POSITION, MISC, CCDIST0, CCDIST1,
        // then ordinary parameter exports.  Keep that order in the private
        // replay ring instead of exposing the special vectors as fabricated
        // generic parameters.  The copy shader and the virtual GeometryRead
        // selector both address this canonical vector order.
        const u32 misc_components =
            (point_size_enabled ? 1u : 0u) |
            (out.use_vtx_edge_flag ? 2u : 0u) |
            (out.use_vtx_render_target_idx ? 4u : 0u) |
            (viewport_indexed ? 8u : 0u);
        const u32 special_components = (out.vs_out_misc_enable ? misc_components : 0u);
        if (out.vs_out_misc_enable)
            gs_input_special_targets |= V::GeometrySpecialMisc;
        if (out.vs_out_ccdist0_enable)
            gs_input_special_targets |= V::GeometrySpecialClipCull0;
        if (out.vs_out_ccdist1_enable)
            gs_input_special_targets |= V::GeometrySpecialClipCull1;
        gs_input_special_components = special_components |
                                      ((distance_mask & 0x0fu) << 4) |
                                      (((distance_mask >> 4) & 0x0fu) << 8);
        const u32 special_vectors = std::popcount(gs_input_special_targets);
        const u32 total_vectors = input_components / 4;
        if (total_vectors < 1 + special_vectors)
            return false;
        const u32 count = total_vectors - 1 - special_vectors;
        if (count > 32)
            return false;
        gs_input_mask = count == 32 ? ~u32{0} : (1u << count) - 1;
        geometry_input_point_size =
            (gs_input_special_targets & V::GeometrySpecialMisc) && (special_components & 1u);
        geometry_input_render_target_index =
            (gs_input_special_targets & V::GeometrySpecialMisc) && (special_components & 4u);
        geometry_input_viewport_index =
            (gs_input_special_targets & V::GeometrySpecialMisc) && (special_components & 8u);
        geometry_input_edge_flag =
            (gs_input_special_targets & V::GeometrySpecialMisc) && (special_components & 2u);
        if (out.vs_out_misc_enable &&
            (point_size_enabled || out.use_vtx_edge_flag || viewport_indexed ||
             out.use_vtx_render_target_idx || out.use_vtx_kill_flag ||
             out.use_vtx_gs_cut_flag))
            gs_output_special_targets |= V::GeometrySpecialMisc;
        if (gs_output_special_targets & V::GeometrySpecialMisc) {
            gs_output_special_components |= point_size_enabled ? 1u : 0u;
            gs_output_special_components |= out.use_vtx_edge_flag ? 2u : 0u;
            gs_output_special_components |= out.use_vtx_gs_cut_flag ? 2u : 0u;
            gs_output_special_components |=
                (out.use_vtx_render_target_idx || out.use_vtx_kill_flag) ? 4u : 0u;
            gs_output_special_components |= viewport_indexed ? 8u : 0u;
        }
        if (ccdist0_used)
            gs_output_special_targets |= V::GeometrySpecialClipCull0;
        if (ccdist1_used)
            gs_output_special_targets |= V::GeometrySpecialClipCull1;
        gs_output_special_components |= (distance_mask & 0x0fu) << 4;
        gs_output_special_components |= ((distance_mask >> 4) & 0x0fu) << 8;
        const auto validate_special = [&](Shader::GraphicsOutputVector vector, u32 bit,
                                          u32 required) {
            const bool expected = (gs_output_special_targets & bit) != 0;
            const auto target = final_output_layout.RawTarget(vector);
            const bool present = target && written[*target] != 0;
            return expected == present &&
                   (!expected || (written[*target] & required) == required);
        };
        if (!validate_special(Shader::GraphicsOutputVector::Misc, V::GeometrySpecialMisc,
                              gs_output_special_components & 0xfu) ||
            !validate_special(Shader::GraphicsOutputVector::ClipCull0,
                              V::GeometrySpecialClipCull0,
                              (gs_output_special_components >> 4) & 0xfu) ||
            !validate_special(Shader::GraphicsOutputVector::ClipCull1,
                              V::GeometrySpecialClipCull1,
                              (gs_output_special_components >> 8) & 0xfu))
            return false;
        for (const auto vector : {Shader::GraphicsOutputVector::Misc,
                                  Shader::GraphicsOutputVector::ClipCull0,
                                  Shader::GraphicsOutputVector::ClipCull1}) {
            const auto target = final_output_layout.RawTarget(vector);
            const u32 bit = vector == Shader::GraphicsOutputVector::Misc
                                ? V::GeometrySpecialMisc
                            : vector == Shader::GraphicsOutputVector::ClipCull0
                                ? V::GeometrySpecialClipCull0
                                : V::GeometrySpecialClipCull1;
            if (!target) {
                if (written[Shader::GraphicsOutputLayout::FirstSpecialTarget +
                            static_cast<u32>(vector)])
                    return false;
                continue;
            }
            const u32 shift = 4 * static_cast<u32>(vector);
            if (gs_output_special_targets & bit) {
                gs_output_special_components &= ~(0xfu << shift);
                gs_output_special_components |= written[*target] << shift;
            } else if (written[*target]) {
                return false;
            }
        }
        es_ring = V::GeometryRingLayout{true, input_components, 0, 0, 0, 0, {}};
        gs_ring =
            V::GeometryRingLayout{false,        input_components,  gs_input_slot,  gs_output_slot,
                                  max_vertices, output_components, copy_attributes};
    }
    const auto& vertex_program = geometry ? regs.es_program : regs.vs_program;
    const auto vs = compile(vertex_program, false, {}, es_ring, !tessellated);
    auto fs = compile(regs.ps_program, true);
    const auto writes_resources = [](const V::CompileResult& program) {
        return program.writes_buffer || program.write_image_mask || program.writes_gds;
    };
    if (early_z_mode && (!fs || writes_resources(fs) || fs.uses_gws ||
                         fs.uses_ordered_gds))
        return false;
    // Resource writes are kept in stage-local snapshots. Indirect records
    // with distinct snapshots may write disjoint ranges; shared writable
    // ranges are rejected by the access ledger rather than replayed stale.
    if (attachmentless && exports.Components())
        return false;
    u32 interpolated = 0, vertex_interpolated = 0, sprite_interpolated = 0;
    for (auto& inst : fs.code) {
        if (inst.op != V::Op::Interpolate)
            continue;
        const u32 component = inst.imm & 127u;
        const u32 attribute = component / 4;
        if (attribute >= regs.num_interp)
            return false;
        const auto& input = regs.ps_inputs[attribute];
        const u32 bit = 1u << attribute;
        if (point_sprite && input.point_sprite &&
            point_sprite->sources[component % 4] != R::PointSpriteSource::Attribute) {
            if (input.flat_shade)
                return false;
            interpolated |= bit;
            sprite_interpolated |= bit;
            continue;
        }
        if (!input.use_default) {
            interpolated |= bit;
            vertex_interpolated |= bit;
            continue;
        }
        if (input.flat_shade)
            return false;
        const u32 operation = (inst.imm >> 7) & 3u;
        if (operation == 0) {
            inst = {V::Op::Nop};
            continue;
        }
        const float value = operation == 2 && inst.a != 2
                                ? 0.f
                                : Shader::HwFragmentRuntimeInfo::PsInput::DecodeDefault(
                                      input.default_value, component % 4);
        inst = {V::Op::VImm, inst.dst, 0, 0, std::bit_cast<u32>(value)};
    }
    if (exports.valid_mask_required && std::ranges::none_of(fs.code, [](const auto& inst) {
            return inst.op == V::Op::Export && (inst.b & V::ExportValidMaskBit);
        }))
        return false;
    const bool fragment_lds = std::ranges::any_of(fs.code, V::IsLanePrivateLdsAccess);
    const u32 fragment_lds_units = regs.ps_program.settings.ps_extra_lds_size;
    if (fragment_lds && (!fragment_lds_units || fragment_lds_units > 127 || regs.num_interp))
        return false;
    const u32 fragment_lds_bytes = fragment_lds ? fragment_lds_units * 128 * sizeof(u32) : 0;
    V::CompileResult gs;
    if (geometry) {
        gs = compile(regs.gs_program, false, {}, gs_ring);
        if (!gs || !gs.geometry_read_sgpr || !gs.geometry_write_sgpr || !vs.geometry_write_sgpr ||
            !R::ReplayShaderAdmissible(gs.code, false, {}, true, R::LocalMemoryAccess::None, false,
                                       true, true, gs.uses_gws) ||
            ((gs.buffer_mask | gs.image_mask | (gs.image_mask << 1)) & 0xc0000000u))
            return false;
    }
    V::CompileResult ls, hs;
    std::optional<R::FactorSurface> factor_surface;
    if (tessellated) {
        const auto& pgm = regs.hs_program;
        const u32 user_count = pgm.settings.num_user_regs;
        if (!user_count || user_count > pgm.user_data.size() || user_count >= V::ScalarRegisters ||
            !regs.vgt_tf_memory_base.MemoryBase())
            return false;
        // Only explicitly identified direct-user-data factor descriptors.
        for (u32 sgpr = 0; sgpr + 4 <= user_count; sgpr += 4) {
            std::array<u32, 4> descriptor{};
            std::copy_n(pgm.user_data.begin() + sgpr, 4, descriptor.begin());
            const auto sharp = std::bit_cast<AmdGpu::Buffer>(descriptor);
            if (!sharp.Valid() || sharp.base_address != regs.vgt_tf_memory_base.MemoryBase())
                continue;
            if (factor_surface || sharp.stride || sharp.swizzle_enable || sharp.cache_swizzle ||
                sharp.add_tid_enable)
                return false;
            const u32 factor_count = regs.tess_config.type == AmdGpu::TessellationType::Isoline
                                         ? 2u
                                     : regs.tess_config.type == AmdGpu::TessellationType::Quad
                                         ? 6u
                                         : 4u;
            factor_surface = R::FactorSurface{descriptor, sgpr, 0, factor_count};
        }
        if (!factor_surface)
            return false;
        ls = compile(regs.ls_program, false, {}, {}, true);
        hs = compile(regs.hs_program, false, V::TessFactorTarget{factor_surface->sgpr, user_count});
        if (!ls || !hs || !hs.tess_factor_sgpr ||
            !R::ReplayShaderAdmissible(ls.code, false, {}, true, R::LocalMemoryAccess::ReadWrite,
                                       false, false, true, ls.uses_gws) ||
            !R::ReplayShaderAdmissible(hs.code, false, {}, true, R::LocalMemoryAccess::ReadWrite,
                                       true, false, true, hs.uses_gws))
            return false;
    }
    const bool nonfragment_writes = writes_resources(vs) || writes_resources(gs) ||
                                    writes_resources(ls) || writes_resources(hs);
    const bool has_resource_writes = nonfragment_writes || writes_resources(fs);
    const bool track_buffer_order = vs.writes_buffer || fs.writes_buffer || gs.writes_buffer ||
                                    ls.writes_buffer || hs.writes_buffer;
    const bool track_image_order = vs.write_image_mask || fs.write_image_mask || gs.write_image_mask ||
                                   ls.write_image_mask || hs.write_image_mask;
    if (!vs || !fs || (attachmentless && !has_resource_writes) ||
        !OrderedGdsStageMatches(vs, 2) || !OrderedGdsStageMatches(fs, 1) ||
        !OrderedGdsStageMatches(gs, 3) || !OrderedGdsStageMatches(ls, 2) ||
        !OrderedGdsStageMatches(hs, 2) ||
        !R::ReplayShaderAdmissible(vs.code, false, {}, true,
                                   tessellated ? R::LocalMemoryAccess::Read
                                               : R::LocalMemoryAccess::None,
                                   false, false, true, vs.uses_gws) ||
        !R::ReplayShaderAdmissible(fs.code, true, exports, true,
                                   fragment_lds ? R::LocalMemoryAccess::LanePrivate
                                                : R::LocalMemoryAccess::None,
                                   false, false, true, fs.uses_gws)) {
        return false;
    }
    const std::array<const V::CompileResult*, 5> gds_stages{&vs, &fs, &gs, &ls, &hs};
    // Distinct shader stages execute in pipeline order, so their GWS ledger
    // and GDS payload can advance in separate private stage contracts. One
    // stage may combine GWS with GDS when its complete participant set is
    // known. Ordered GDS may share that schedule only if GWS cannot suspend;
    // otherwise advancing participants serially could strand a waiter.
    const bool same_stage_gws_gds = std::ranges::any_of(gds_stages, [](const auto* p) {
        return p->uses_gws && p->uses_gds;
    });
    const auto ordered_gds_stages = std::ranges::count_if(gds_stages, [](const auto* p) {
        return p->uses_ordered_gds;
    });
    const auto active_gds_stages = std::ranges::count_if(gds_stages, [](const auto* p) {
        return p->uses_gds;
    });
    const bool suspending_ordered_gws = std::ranges::any_of(
        gds_stages, [](const auto* program) {
            return program->uses_gws && program->uses_ordered_gds &&
                   HasSuspendingGws(*program);
        });
    if (same_stage_gws_gds &&
        (active_gds_stages != 1 || ordered_gds_stages > 1 || suspending_ordered_gws))
        return false;
    // Ordered GDS participants carry one VMID-mapped payload through the
    // deterministic stage schedule. A single stage may interleave ordinary
    // GDS operations with ordered count; multiple GDS stages must all use the
    // ordered schedule so an ordinary-only stage cannot bypass that ordering.
    const bool mixed_ordered_gds_stage = std::ranges::any_of(
        gds_stages, [](const auto* program) {
            return program->uses_ordered_gds && HasOrdinaryGdsAccess(*program);
        });
    if ((ordered_gds_stages &&
         (ordered_gds_stages != active_gds_stages ||
          (mixed_ordered_gds_stage && active_gds_stages != 1))))
        return false;
    // Each enabled stage must use its own complete participant set. Fragment
    // waves are collected before their synchronized execution begins.
    const bool tes_gws = tessellated && vs.uses_gws;
    const bool tes_ordered_gds = tessellated && vs.uses_ordered_gds;
    const bool vertex_gws = !tessellated && vs.uses_gws;
    const bool vertex_ordered_gds = !tessellated && vs.uses_ordered_gds;
    const bool vertex_synchronized = vertex_gws || vertex_ordered_gds;
    const bool local_gws = tessellated && ls.uses_gws;
    const bool local_ordered_gds = tessellated && ls.uses_ordered_gds;
    const bool hull_gws = tessellated && hs.uses_gws;
    const bool hull_ordered_gds = tessellated && hs.uses_ordered_gds;
    const bool geometry_gws = geometry && gs.uses_gws;
    const bool geometry_ordered_gds = geometry && gs.uses_ordered_gds;
    const bool geometry_synchronized = geometry_gws || geometry_ordered_gds;
    const bool fragment_gws = fs.uses_gws;
    const bool fragment_ordered_gds = fs.uses_ordered_gds;
    const bool fragment_synchronized = fragment_gws || fragment_ordered_gds;
    if (std::ranges::any_of(gds_stages, [&](const auto* p) {
            return p->uses_gws && p != &vs && p != &gs && p != &fs && p != &ls && p != &hs;
        }) || (vertex_synchronized && (tessellated || indirect_batch)) ||
        ((local_gws || hull_gws || local_ordered_gds || hull_ordered_gds) &&
         (indirect_batch || indirect_local_data)) ||
        (geometry_synchronized && (indirect || indirect_batch)) ||
        (fragment_synchronized && indirect_batch)) {
        return false;
    }
    std::vector<u32> graphics_gws_candidate;
    u64 graphics_gws_touched{};
    auto& graphics_gws_queue = virtual_gws_queues[AmdGpu::Liverpool::GfxQueueId];
    if (tes_gws || vertex_gws || local_gws || hull_gws || geometry_gws || fragment_gws) {
        graphics_gws_candidate.assign(virtual_gws_persistent_state.begin(),
                                      virtual_gws_persistent_state.end());
    }
    struct GdsReplayStorage {
        std::vector<V::Gpu::RawBinding> bindings;
        std::vector<u32> storage;
    };
    std::vector<GdsReplayStorage> gds_replays;
    std::vector<u32> ordered_gds_words;
    std::array<u32, 4> ordered_gds_descriptor{};
    std::vector<u32> synchronized_gds_words;
    std::array<u32, 4> synchronized_gds_descriptor{};
    const auto prepare_ordered_gds = [&](R::ReadOnlyBufferSet& resources) {
        gds_replays.emplace_back();
        auto& replay_storage = gds_replays.back();
        std::vector<u32> stage_gds;
        std::array<u32, 4> stage_gds_descriptor{};
        R::ReadOnlyBufferSet replay;
        if (!resources.ForOrderedGdsReplay(replay_storage.bindings, replay_storage.storage,
                                           stage_gds, stage_gds_descriptor, replay) ||
            stage_gds.empty() ||
            (!ordered_gds_words.empty() &&
             (stage_gds.size() != ordered_gds_words.size() ||
              !std::ranges::equal(stage_gds, ordered_gds_words) ||
              stage_gds_descriptor != ordered_gds_descriptor))) {
            gds_replays.pop_back();
            return false;
        }
        if (ordered_gds_words.empty()) {
            ordered_gds_words = std::move(stage_gds);
            ordered_gds_descriptor = stage_gds_descriptor;
        }
        resources = replay;
        return true;
    };
    const auto prepare_synchronized_gds = [&](R::ReadOnlyBufferSet& resources) {
        if (!synchronized_gds_words.empty())
            return false;
        gds_replays.emplace_back();
        auto& replay_storage = gds_replays.back();
        R::ReadOnlyBufferSet replay;
        std::array<u32, 4> stage_gds_descriptor{};
        if (!resources.ForSynchronizedGdsReplay(replay_storage.bindings,
                                                replay_storage.storage,
                                                synchronized_gds_words, stage_gds_descriptor,
                                                replay) || synchronized_gds_words.empty()) {
            synchronized_gds_words.clear();
            gds_replays.pop_back();
            return false;
        }
        synchronized_gds_descriptor = stage_gds_descriptor;
        resources = replay;
        return true;
    };
    const auto bind_persistent_gws = [&](R::SynchronizedStageContract& contract) {
        contract.gws_initial = std::span<const u32>{graphics_gws_candidate};
        contract.gws_final = std::span<u32>{graphics_gws_candidate};
        graphics_gws_touched |= GwsResourceMask(contract.partition);
    };
    const bool gds_writes = std::ranges::any_of(gds_stages, [](const auto* p) {
        return p->writes_gds;
    });
    bool gds_tracked_draw = false;
    if (gds_writes) {
        gds_tracked_draw = std::ranges::any_of(gds_stages, [](const auto* stage) {
            return stage->uses_ordered_gds;
        });
        R::DrawGdsReduction reduction;
        for (const auto* stage : gds_stages) {
            if (!stage->uses_gds)
                continue;
            // Non-atomic operations and read/write mixtures must carry
            // ownership across every independently replayed wave.
            gds_tracked_draw |= std::ranges::any_of(stage->code, [](const auto& inst) {
                return V::IsGdsAccess(inst.op) && !(inst.imm & V::GdsAtomic);
            });
            if (!reduction.Observe(stage->code))
                gds_tracked_draw = true;
        }
    }
    // Uniform non-returning reductions can safely share any location.
    // Otherwise the draw-wide ledger proves commutation per address or
    // rejects conflicting accesses, even within a single shader stage.
    if (std::ranges::any_of(fs.code, [&](const auto& i) {
            if (i.op != V::Op::Export)
                return false;
        if (attachmentless)
            return i.dst != 9 || i.a || !(i.b & V::ExportDoneBit);
            if (i.dst == 8)
                return (i.a & ~exports.Components()) != 0;
            return i.dst >= F::TargetCount && i.dst != 9;
        })) {
        return false;
    }

    std::vector<u32> parameters;
    std::vector<R::VintrpAttribute> attributes;
    std::optional<u32> m0;
    if (interpolated) {
        for (const auto& i : fs.code) {
            if (i.op != V::Op::SpecialMove || i.dst != 132)
                continue;
            if (i.b != 0 || (m0 && *m0 != i.a))
                return false;
            m0 = i.a;
        }
        // Only a constant explicitly written by guest code can identify the
        // candidate primitive-local M0 context. No fabricated register value.
        if (!m0) {
            return false;
        }
        for (u32 mask = interpolated; mask; mask &= mask - 1) {
            const u32 i = std::countr_zero(mask);
            const auto& input = regs.ps_inputs[i];
            const u32 target = 32 + input.input_offset;
            const auto sprite = (sprite_interpolated & (1u << i)) ? point_sprite : std::nullopt;
            attributes.push_back({i, target, bool(input.flat_shade), sprite});
            if ((vertex_interpolated & (1u << i)) &&
                std::ranges::find(parameters, target) == parameters.end()) {
                parameters.push_back(target);
            }
        }
    }
    const auto& addr = regs.ps_input_addr;
    const auto& ena = regs.ps_input_ena;
    auto layout = ena;
    layout.pos_x_float_ena = addr.pos_x_float_ena;
    layout.pos_y_float_ena = addr.pos_y_float_ena;
    layout.pos_z_float_ena = addr.pos_z_float_ena;
    layout.pos_w_float_ena = addr.pos_w_float_ena;
    layout.front_face_ena = addr.front_face_ena;
    layout.sample_coverage_ena = addr.sample_coverage_ena;
    if (layout != addr)
        return false;
    const auto& baryc = regs.barycentric_control;
    const bool pos_x = addr.pos_x_float_ena && ena.pos_x_float_ena;
    const bool pos_y = addr.pos_y_float_ena && ena.pos_y_float_ena;
    const bool pos_z = addr.pos_z_float_ena && ena.pos_z_float_ena;
    const bool pos_w = addr.pos_w_float_ena && ena.pos_w_float_ena;
    const bool coverage = addr.sample_coverage_ena && ena.sample_coverage_ena;
    const bool position_input = pos_x || pos_y || pos_z || pos_w;
    // Packed ancillary exposes SampleIndex and Layer together. The replay
    // supplies both fields from its explicit sample-group/layer identity;
    // pixel-rate multisample execution cannot provide a unique sample ID.
    const bool ancillary = addr.ancillary_ena && ena.ancillary_ena;
    if (addr.persp_pull_model_ena || addr.line_stipple_tex_ena ||
        (ancillary && multisampled && !sample_rate) ||
        addr.pos_fixed_pt_ena ||
        (multisampled && !sample_rate && (addr.persp_sample_ena || addr.linear_sample_ena)) ||
        (position_input && (baryc.pos_float_location == 3 ||
                            (multisampled && !sample_rate && baryc.pos_float_location == 2) ||
                            (baryc.pos_float_ulc && (pos_z || pos_w))))) {
        return false;
    }
    std::optional<F::CentroidPriority> centroid_priority;
    const bool needs_centroid = (addr.persp_center_ena && baryc.persp_center_cntl) ||
                                (addr.persp_centroid_ena && !baryc.persp_centroid_cntl) ||
                                (addr.linear_center_ena && baryc.linear_center_cntl) ||
                                (addr.linear_centroid_ena && !baryc.linear_centroid_cntl) ||
                                (position_input && baryc.pos_float_location == 1);
    if (multisampled && needs_centroid) {
        // PA_SC_CENTROID_PRIORITY_0/1, CIK register DWORD indices.
        const u64 packed = u64{regs.reg_array[0xA2F5]} | (u64{regs.reg_array[0xA2F6]} << 32);
        centroid_priority = F::DecodeCentroidPriority(packed, sample_count);
        if (!centroid_priority)
            return false;
    }
    std::vector<R::BarycentricInput> barycentrics;
    std::vector<R::BuiltinInput> builtins;
    u32 vgpr = 0;
    const auto pair = [&](bool enabled, F::Interpolation mode, R::SampleLocation location) {
        if (enabled) {
            barycentrics.push_back({vgpr, vgpr + 1, mode, location, 0});
            vgpr += 2;
        }
    };
    pair(addr.persp_sample_ena, F::Interpolation::Perspective, R::SampleLocation::Sample);
    pair(addr.persp_center_ena, F::Interpolation::Perspective,
         baryc.persp_center_cntl ? R::SampleLocation::Centroid : R::SampleLocation::Center);
    pair(addr.persp_centroid_ena, F::Interpolation::Perspective,
         baryc.persp_centroid_cntl ? R::SampleLocation::Center : R::SampleLocation::Centroid);
    pair(addr.linear_sample_ena, F::Interpolation::Linear, R::SampleLocation::Sample);
    pair(addr.linear_center_ena, F::Interpolation::Linear,
         baryc.linear_center_cntl ? R::SampleLocation::Centroid : R::SampleLocation::Center);
    pair(addr.linear_centroid_ena, F::Interpolation::Linear,
         baryc.linear_centroid_cntl ? R::SampleLocation::Center : R::SampleLocation::Centroid);
    const auto builtin = [&](bool addressed, bool enabled, R::FragmentBuiltin kind,
                             R::SampleLocation location = R::SampleLocation::Center,
                             bool upper_left = false) {
        if (addressed) {
            builtins.push_back({vgpr++, enabled ? kind : R::FragmentBuiltin::Zero, location,
                                upper_left});
        }
    };
    const auto position_location = static_cast<R::SampleLocation>(baryc.pos_float_location);
    builtin(addr.pos_x_float_ena, pos_x, R::FragmentBuiltin::PositionX, position_location,
            bool(baryc.pos_float_ulc));
    builtin(addr.pos_y_float_ena, pos_y, R::FragmentBuiltin::PositionY, position_location,
            bool(baryc.pos_float_ulc));
    builtin(addr.pos_z_float_ena, pos_z, R::FragmentBuiltin::PositionZ, position_location);
    builtin(addr.pos_w_float_ena, pos_w, R::FragmentBuiltin::PositionW, position_location);
    builtin(addr.front_face_ena, ena.front_face_ena,
            regs.barycentric_control.front_face_all_bits ? R::FragmentBuiltin::FrontFaceInteger
                                                        : R::FragmentBuiltin::FrontFaceFloat);
    builtin(addr.ancillary_ena, ancillary, R::FragmentBuiltin::Ancillary);
    builtin(addr.sample_coverage_ena, coverage, R::FragmentBuiltin::Coverage);
    std::vector<u32> es_parameters;
    if (geometry) {
        for (u32 t : parameters)
            if (t < 32 || t >= 64 || !(gs_output_mask & (1u << (t - 32))))
                return false;
        for (u32 t = 0; t < 32; ++t)
            if (gs_input_mask & (1u << t))
                es_parameters.push_back(t + 32);
    }
    std::optional<R::PointSpriteInputs> sprite_inputs;
    if (sprite_interpolated) {
        const u32 count = regs.ps_program.NumVgprs();
        if (count > V::VectorRegisters - 2)
            return false;
        sprite_inputs = R::PointSpriteInputs{count, count + 1, point_sprite->top_is_one};
        if (!R::RedirectPointSpriteInterpolants(fs.code, sprite_interpolated, *point_sprite,
                                                barycentrics, *sprite_inputs))
            return false;
    }
    std::optional<R::SynchronizedStageContract> tes_contract;
    std::optional<R::SynchronizedStageContract> local_contract, hull_contract;
    std::vector<u32> local_patch_wave_lanes, hull_patch_wave_lanes;
    std::optional<R::SynchronizedPatchStages> synchronized_patch_stages;
    if (tes_gws || tes_ordered_gds) {
        const auto partition = QueueGwsPartition(*this, AmdGpu::Liverpool::GfxQueueId, tes_gws);
        if (!partition)
            return false;
        tes_contract.emplace(*partition, std::span<const u32>{}, std::span<u32>{},
                             std::span<const R::DrawSynchronizedBatch::MemoryFence>{},
                             256, nullptr, true);
        tes_contract->ordered_gds = tes_ordered_gds;
        tes_contract->gws_may_suspend = HasSuspendingGws(vs);
        if (tes_gws)
            bind_persistent_gws(*tes_contract);
        synchronized_patch_stages.emplace(
            R::SynchronizedPatchStages{nullptr, nullptr, &*tes_contract});
    }
    std::optional<R::SynchronizedStageContract> fragment_contract;
    R::FragmentStage fragment{
        fs.code,
        std::span{regs.ps_program.user_data}.first(regs.ps_program.settings.num_user_regs),
        attributes,
        barycentrics,
        builtins,
        m0.value_or(0),
        exports,
        {},
        fragment_lds_bytes,
        sprite_inputs,
        nullptr};
    R::PolygonDepthBias replay_depth_bias{};
    if (pc.NeedsBias()) {
        // Float32 slope bias has a direct bounded software profile. Constant
        // units depend on the guest depth representation, and shader depth
        // exports/builtins observe ordering details not modeled here.
        if (pc.enable_polygon_offset_para || !db.depth_enable ||
            merge.depth_format != F::DepthFormat::Float32 || exports.depth ||
            point_raster || line_raster || edge_flag_lines || rectangle_draw ||
            regs.poly_offset.front_offset != 0.0f || regs.poly_offset.back_offset != 0.0f ||
            !std::isfinite(regs.poly_offset.depth_bias) || regs.poly_offset.depth_bias < 0.0f ||
            !std::isfinite(regs.poly_offset.front_scale) ||
            !std::isfinite(regs.poly_offset.back_scale) ||
            std::ranges::any_of(builtins, [](const auto& input) {
                return input.kind == R::FragmentBuiltin::PositionZ;
            }))
            return false;
        replay_depth_bias = {
            bool(pc.enable_polygon_offset_front), bool(pc.enable_polygon_offset_back),
            regs.poly_offset.front_scale / 16.0, regs.poly_offset.back_scale / 16.0,
            0.0, 0.0, regs.poly_offset.depth_bias};
    }
    if (fragment_synchronized) {
        const auto partition = QueueGwsPartition(*this, AmdGpu::Liverpool::GfxQueueId,
                                                 fragment_gws);
        if (!partition)
            return false;
        fragment_contract.emplace(*partition, std::span<const u32>{}, std::span<u32>{},
                                  std::span<const R::DrawSynchronizedBatch::MemoryFence>{},
                                  256, nullptr, true);
        fragment_contract->ordered_gds = fragment_ordered_gds;
        fragment_contract->gws_may_suspend = HasSuspendingGws(fs);
        if (fragment_gws)
            bind_persistent_gws(*fragment_contract);
        fragment.synchronized = &*fragment_contract;
    }

    auto& pool = runtime.GetStagingPool();
    const auto host_read = [&](vk::PipelineStageFlags2 stage = vk::PipelineStageFlagBits2::eCopy,
                               vk::AccessFlags2 access = vk::AccessFlagBits2::eTransferWrite) {
        const vk::MemoryBarrier2 barrier{.srcStageMask = stage,
                                         .srcAccessMask = access,
                                         .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                         .dstAccessMask = vk::AccessFlagBits2::eHostRead};
        scheduler.CommandBuffer().pipelineBarrier2(
            {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
        scheduler.Finish();
    };
    // Use the virtual replay's own bounded capacities. The former tiny
    // renderer-only limits rejected large indexed and instanced draws before
    // the workgroup, attachment and storage-buffer guards could apply their
    // resource-based limits.
    const R::DrawLimits bounds{};
    const auto overlaps = [](VAddr a, u64 as, VAddr b, u64 bs) {
        return a <= b ? b - a < as : a - b < bs;
    };
    const auto plane_address = [](const Plane& p) {
        return p.target == F::TargetCount + 1 ? p.expected.stencil_addr : p.expected.guest_address;
    };
    const auto plane_size = [](const Plane& p) {
        return p.target == F::TargetCount + 1 ? p.expected.stencil_size : p.expected.guest_size;
    };
    // Include the stencil plane in alias checks even if stencil tests are disabled.
    const auto plane_overlaps = [&](VAddr address, u64 size, const Plane& p) {
        return overlaps(address, size, p.expected.guest_address, p.expected.guest_size) ||
               (p.expected.stencil_addr && p.expected.stencil_size &&
                overlaps(address, size, p.expected.stencil_addr, p.expected.stencil_size)) ||
               (p.fmask_address && p.fmask_info.guest_size &&
                overlaps(address, size, p.fmask_address, p.fmask_info.guest_size));
    };
    const auto indirect_buffer_is_readable = [&](VAddr address, u64 size) {
        if (!IsMapped(address, size) || texture_cache.IsMeta(address) ||
            std::ranges::any_of(
                planes, [&](const auto& plane) { return plane_overlaps(address, size, plane); })) {
            return false;
        }
        bool image_alias = false;
        texture_cache.ForEachImageInRegion(address, size, [&](auto, auto&) {
            image_alias = true;
            return true;
        });
        return !image_alias;
    };

    R::DrawResourceAccesses guest_accesses;
    // Reserved contexts cannot collide with the stage/record contexts.
    constexpr u32 index_capture_context = std::numeric_limits<u32>::max();
    constexpr u32 indirect_capture_context = index_capture_context - 1;
    const auto capture_control_read = [&](u32 context, VAddr address, u64 bytes) {
        return !has_resource_writes || guest_accesses.Register(context, address, bytes, false);
    };
    const auto read_indices = [&](R::TriangleDrawInput& input, u32 first_index,
                                  std::vector<u32>& indices) {
        if (!is_indexed)
            return true;
        const bool index16 = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16;
        const u32 index_size = index16 ? 2 : 4;
        const VAddr base = regs.index_base_address.Address<VAddr>();
        const u64 offset = u64{first_index} * index_size;
        const u64 bytes = u64{input.vertex_count} * index_size;
        if ((!index16 && regs.index_buffer_type.index_type != AmdGpu::IndexType::Index32) ||
            regs.index_buffer_type.swap_mode != AmdGpu::IndexSwapMode::None ||
            input.vertex_count > regs.max_index_size || !base ||
            offset > std::numeric_limits<VAddr>::max() - base) {
            return false;
        }
        const VAddr address = base + offset;
        if (address % index_size || address > std::numeric_limits<VAddr>::max() - 3 ||
            bytes > std::numeric_limits<VAddr>::max() - address - 3)
            return false;
        const VAddr aligned = address & ~VAddr{3};
        const u32 prefix = static_cast<u32>(address - aligned);
        const u64 copy_bytes = (prefix + bytes + 3) & ~u64{3};
        if (indirect ? !indirect_buffer_is_readable(aligned, copy_bytes)
                     : !IsMapped(aligned, copy_bytes))
            return false;
        if (!capture_control_read(index_capture_context, aligned, copy_bytes))
            return false;
        GraphicsStaging read{pool,
                             pool.Request(copy_bytes, VideoCore::MemoryType::HostCached, 4, true)};
        if (!read.ref.mapped)
            return false;
        const auto [source, source_offset] =
            buffer_cache.ObtainBuffer(aligned, static_cast<u32>(copy_bytes),
                                      VideoCore::ObtainBufferFlags::IgnoreStreamBuffer);
        const vk::BufferCopy copy{
            .srcOffset = source_offset, .dstOffset = read.ref.offset, .size = copy_bytes};
        scheduler.EndRendering();
        runtime.CopyBuffer(source, read.ref.buffer, std::span{&copy, 1});
        host_read();
        read.ref.Invalidate();
        indices.resize(input.vertex_count);
        if (index16) {
            for (u32 i = 0; i < input.vertex_count; ++i) {
                u16 index;
                std::memcpy(&index, read.ref.mapped + prefix + i * 2, sizeof(index));
                indices[i] = index;
            }
            if (input.restart)
                *input.restart &= 0xffffu;
        } else {
            std::memcpy(indices.data(), read.ref.mapped + prefix, bytes);
        }
        input.indices = indices;
        return true;
    };

    R::DrawBufferCoherence buffer_coherence;
    R::DrawExactCoherence exact_coherence;
    struct Snapshot {
        std::vector<Shader::Virtual::Gpu::RawBinding> bindings;
        std::vector<u32> storage;
        std::optional<u32> context;
        Snapshot* shared{};
        const R::DrawBufferCoherence* coherence{};
        const R::DrawExactCoherence* exact_coherence{};
        std::vector<u32> exact_image_offsets;
        const V::CompileResult* record_program{};
        std::optional<V::ResourcePrologue> record_prologue;

        R::ReadOnlyBufferSet View(bool writes_resources = false) {
            auto& owner = shared ? *shared : *this;
            const bool tracks_gds = std::ranges::any_of(owner.bindings, [](const auto& binding) {
                return binding.kind == V::ResourceKind::GdsDrawSnapshot ||
                       binding.kind == V::ResourceKind::DrawBufferTrace;
            });
            return {owner.bindings, owner.storage,
                    (writes_resources || tracks_gds) ? std::span<u32>{owner.storage} : std::span<u32>{},
                    context, coherence, exact_coherence};
        }
    };
    // The subdraw vector is fully populated before snapshots are acquired.
    // Canonical owners remain address-stable until the final writeback.
    std::vector<Snapshot*> record_snapshots;
    struct StorageBuffer {
        VAddr address;
        u64 bytes;
        u32 first;
        bool written;
        const Snapshot* owner{};
    };
    std::vector<StorageBuffer> written_buffers;
    struct WrittenImage {
        VirtualStorageImage image;
        const Snapshot* owner;
    };
    std::vector<WrittenImage> written_images;
    const auto overlaps_storage_buffer = [&](VAddr address, u64 size) {
        return std::ranges::any_of(written_buffers, [&](const auto& buffer) {
            return overlaps(address, size, buffer.address, buffer.bytes);
        });
    };
    struct IndirectSubdraw {
        u32 record;
        R::TriangleDrawPlan plan;
        AmdGpu::UserData user_data;
        Snapshot buffers;
    };
    std::optional<R::SynchronizedStageContract> vertex_contract;
    std::vector<u32> vertex_wave_lanes;
    std::optional<R::SynchronizedStageContract> geometry_contract;
    std::vector<u32> geometry_wave_lanes;
    const auto vertex_user =
        std::span{vertex_program.user_data}.first(vertex_program.settings.num_user_regs);
    R::VertexStage vertex{vs.code,
                          vertex_user,
                          geometry ? std::span<const u32>{es_parameters}
                                   : std::span<const u32>{parameters},
                          vertex_program.settings.vgpr_comp_cnt,
                          regs.vgt_instance_step_rate_0,
                          regs.vgt_instance_step_rate_1,
                          {},
                          nullptr,
                          !tessellated &&
                              (geometry ? geometry_input_point_size : point_size_enabled),
                          !tessellated &&
                              (geometry ? geometry_input_viewport_index : viewport_indexed),
                          !tessellated &&
                              (geometry ? geometry_input_render_target_index
                                        : out.use_vtx_render_target_idx),
                          regs.vs_output_control.clip_distance_enable,
                          regs.vs_output_control.cull_distance_enable,
                          !tessellated && out.use_vtx_edge_flag &&
                              (geometry ? geometry_input_edge_flag : edge_flag_lines),
                          vertex_kill_flag && !geometry && !tessellated};
    vertex.output_layout = geometry ? pre_raster_output_layout : final_output_layout;
    std::vector<IndirectSubdraw> subdraws;
    R::TriangleDrawPlan plan;
    R::PatchDrawPlan patch_plan;
    const auto build_plan = [&](const R::TriangleDrawInput& input) {
        if (tessellated) {
            patch_plan = R::BuildPatchDraw(input, regs.ls_hs_config.hs_input_control_points, bounds);
            return patch_plan.status == R::DrawStatus::Success && patch_plan.patches.size() <= 128;
        }
        plan = R::BuildTriangleDraw(input, bounds);
        return plan.status == R::DrawStatus::Success;
    };
    const auto& base_program = tessellated ? regs.ls_program : vertex_program;
    const auto fetch_base = tessellated ? ls.fetch_base_vertex_sgpr : vs.fetch_base_vertex_sgpr;
    if (indirect) {
        const auto base_stage = tessellated ? Shader::HwStage::Local
                                : geometry  ? Shader::HwStage::Export
                                            : Shader::HwStage::Vertex;
        const auto base_vertex_reg =
            Shader::IndirectUserDataRegister(indirect->vertex_sgpr_offset, base_stage);
        const auto base_instance_reg =
            Shader::IndirectUserDataRegister(indirect->instance_sgpr_offset, base_stage);
        const u32 base_user_words = base_program.settings.num_user_regs;
        if ((indirect->vertex_sgpr_offset &&
             (!base_vertex_reg || *base_vertex_reg >= base_user_words)) ||
            (indirect->instance_sgpr_offset &&
             (!base_instance_reg || *base_instance_reg >= base_user_words))) {
            return false;
        }
        const auto read_words = [&](VAddr address, std::span<u32> words) {
            const auto bytes = static_cast<u32>(words.size_bytes());
            if (address % sizeof(u32) || bytes > std::numeric_limits<VAddr>::max() - address ||
                !indirect_buffer_is_readable(address, bytes) ||
                !capture_control_read(indirect_capture_context, address, bytes))
                return false;
            GraphicsStaging read{pool,
                                 pool.Request(bytes, VideoCore::MemoryType::HostCached, 4, true)};
            if (!read.ref.mapped)
                return false;
            const auto [buffer, offset] = buffer_cache.ObtainBuffer(
                address, bytes, VideoCore::ObtainBufferFlags::IgnoreStreamBuffer);
            const vk::BufferCopy copy{
                .srcOffset = offset, .dstOffset = read.ref.offset, .size = bytes};
            scheduler.EndRendering();
            runtime.CopyBuffer(buffer, read.ref.buffer, std::span{&copy, 1});
            host_read();
            read.ref.Invalidate();
            std::memcpy(words.data(), read.ref.mapped, bytes);
            return true;
        };
        u32 count = indirect->max_count;
        if (indirect->count_address) {
            u32 actual_count;
            if (!read_words(indirect->count_address, std::span{&actual_count, 1}))
                return false;
            count = std::min(count, actual_count);
        }
        if (count > bounds.vertices)
            return false;
        const auto command_bytes = R::IndirectArgumentBytes(count, indirect->stride, is_indexed);
        constexpr u32 max_argument_bytes = 4 * 1024 * 1024;
        if (!command_bytes || *command_bytes > max_argument_bytes)
            return false;
        std::vector<u32> commands(*command_bytes / sizeof(u32));
        if (count && !read_words(indirect->address, commands))
            return false;

        auto available = bounds;
        u64 raw_vertices_remaining = u64{bounds.primitives} * 3 + bounds.vertices;
        bool has_draw = false;
        const u32 stride_words = indirect->stride / sizeof(u32);
        for (u32 i = 0; i < count; ++i) {
            const auto words = std::span{commands}.subspan(i * stride_words, indirect_words);
            const auto args = R::DecodeIndirectDraw(words, is_indexed);
            if (!args)
                return false;
            if (!args->vertex_count || !args->instance_count)
                continue;
            if (args->vertex_count > bounds.vertices || args->instance_count > 16 ||
                (is_indexed && !R::IndirectIndexRangeFits(*args, regs.max_index_size)))
                return false;
            const u64 raw_vertices = u64{args->vertex_count} * args->instance_count;
            if (raw_vertices > raw_vertices_remaining)
                return false;
            raw_vertices_remaining -= raw_vertices;

            auto input = draw;
            input.draw = i;
            // The first stage receives relative VGPR IDs. Any base values supplied to
            // the shader, including a linked fetch shader, go in the selected SGPRs.
            R::SetRelativeIndirectDrawIds(input, *args);
            std::vector<u32> indices;
            if (!read_indices(input, args->first_index, indices))
                return false;
            has_draw = true;
            auto user_data = base_program.user_data;
            if (base_vertex_reg)
                user_data[*base_vertex_reg] = args->base_vertex;
            if (base_instance_reg)
                user_data[*base_instance_reg] = args->base_instance;
            if (tessellated) {
                auto subplan =
                    R::BuildPatchDraw(input, regs.ls_hs_config.hs_input_control_points, available);
                if (subplan.status != R::DrawStatus::Success ||
                    subplan.patches.size() > 128 - patch_plan.patches.size())
                    return false;
                available.vertices -= raw_vertices;
                available.primitives -= subplan.patches.size();
                patch_plan.patches.insert(patch_plan.patches.end(),
                                          std::make_move_iterator(subplan.patches.begin()),
                                          std::make_move_iterator(subplan.patches.end()));
                if (indirect_local_data)
                    subdraws.push_back({i, {}, user_data, {}});
                continue;
            }
            auto subplan = R::BuildTriangleDraw(input, available);
            if (subplan.status != R::DrawStatus::Success)
                return false;
            available.vertices -= subplan.vertices.size();
            available.primitives -= subplan.primitives.size();
            if (!indirect_batch) {
                R::AppendTriangleDrawPlan(plan, subplan);
                continue;
            }
            subdraws.push_back({i, std::move(subplan), user_data, {}});
        }
        if (!has_draw) {
            DebugState.IncDrawCall();
            return true;
        }
    } else {
        if (draw.base_vertex && fetch_base && base_program.user_data[*fetch_base])
            return false;
        auto input = draw;
        std::vector<u32> indices;
        if (!read_indices(input, index_offset, indices) || !build_plan(input))
            return false;
    }
    if (tessellated && patch_plan.patches.empty()) {
        // Primitive restart can leave a patch draw with no complete patches.
        // No shader stage or attachment work is observable in that case.
        DebugState.IncDrawCall();
        return true;
    }
    constexpr u32 coordinate_limit = F::CoordLimit / F::Subpixel;
    const u32 image_width = attachmentless
                                ? std::min(coordinate_limit, instance.GetMaxFramebufferWidth())
                                : planes.front().expected.size.width;
    const u32 image_height = attachmentless
                                 ? std::min(coordinate_limit, instance.GetMaxFramebufferHeight())
                                 : planes.front().expected.size.height;
    if (!image_width || !image_height || image_width > coordinate_limit ||
        image_height > coordinate_limit)
        return false;
    auto sc = regs.GetCombinedScissor();
    if (regs.mode_control.vport_scissor_enable) {
        const auto& vsc = regs.viewport_scissors[0];
        sc.top_left_x = std::max(sc.top_left_x, s16(vsc.top_left_x));
        sc.top_left_y = std::max(sc.top_left_y, s16(vsc.top_left_y));
        sc.bottom_right_x = std::min(sc.bottom_right_x, s16(vsc.bottom_right_x));
        sc.bottom_right_y = std::min(sc.bottom_right_y, s16(vsc.bottom_right_y));
    }
    const s32 left = std::max<s32>(0, sc.top_left_x);
    const s32 top = std::max<s32>(0, sc.top_left_y);
    const s32 right = std::min<s32>(image_width, sc.bottom_right_x);
    const s32 bottom = std::min<s32>(image_height, sc.bottom_right_y);
    if (left >= right || top >= bottom) {
        DebugState.IncDrawCall();
        return true;
    }
    const u32 origin_x = left, origin_y = top;
    const u32 width = right - left, height = bottom - top;
    const u64 pixels = u64{width} * height;
    if (!pixels || pixels > bounds.samples / (sample_count * layer_count))
        return false;
    const u64 sample_slots = pixels * layer_count * sample_count;
    const auto plane_sample_slots = [&](const Plane& plane) {
        return pixels * layer_count * plane.sample_count;
    };
    const auto describe_fmask = [&](const AmdGpu::ColorBuffer& cb,
                                    AmdGpu::FmaskFormat format)
        -> std::optional<VideoCore::ImageInfo> {
        const auto tile_mode = static_cast<AmdGpu::TileMode>(cb.attrib.fmask_tile_mode_index);
        if ((tile_mode != AmdGpu::TileMode::Thin1DThin &&
             tile_mode != AmdGpu::TileMode::Thin2DThin) ||
            cb.NumSlices() > 0xffffu)
            return std::nullopt;
        const u32 bpp = format.TexelBytes() * 8;
        u16 pitch{}, height{};
        std::size_t slice_bytes{};
        AmdGpu::ArrayMode array_mode{};
        u32 alignment{};
        if (tile_mode == AmdGpu::TileMode::Thin2DThin) {
            std::tie(pitch, height, slice_bytes) = VideoCore::ImageSizeMacroTiled(
                cb.Pitch(), cb.Height(), bpp, 1, tile_mode, false);
            array_mode = AmdGpu::ArrayMode::Array2DTiledThin1;
            const auto macro = AmdGpu::CalculateMacrotileMode(tile_mode, bpp, 1);
            alignment = VideoCore::hw_pipe_interleave * AmdGpu::GetNumBanks(macro) *
                        AmdGpu::GetPipeCount(AmdGpu::GetPipeConfig(tile_mode));
        } else {
            std::tie(pitch, height, slice_bytes) =
                VideoCore::ImageSizeMicroTiled(cb.Pitch(), cb.Height(), 1, bpp, 1);
            array_mode = AmdGpu::ArrayMode::Array1DTiledThin1;
            alignment = 256;
        }
        const u64 size = cb.FmaskSizeBytes();
        if (pitch != cb.Pitch() || !height || !slice_bytes ||
            size != u64{slice_bytes} * cb.NumSlices() || size > 32 * 1024 * 1024 ||
            size > std::numeric_limits<u32>::max() || (size & 3u))
            return std::nullopt;
        if (!alignment || cb.FmaskAddress() % alignment)
            return std::nullopt;
        VideoCore::ImageInfo info{};
        info.props.is_tiled = true;
        info.tile_mode = tile_mode;
        info.array_mode = array_mode;
        info.type = AmdGpu::ImageType::Color2D;
        info.resources = {1, static_cast<u16>(cb.NumSlices())};
        info.size = {cb.Pitch(), cb.Height(), 1};
        info.num_bits = bpp;
        info.num_samples = 1;
        info.pitch = pitch;
        info.guest_address = cb.FmaskAddress();
        info.guest_size = static_cast<u32>(size);
        info.mips_layout[0] = VideoCore::MipInfo(info.guest_size, pitch, height, 0);
        return info;
    };
    for (auto& plane : planes) {
        if (plane.aspect != vk::ImageAspectFlagBits::eColor)
            continue;
        const auto& cb = regs.color_buffers[plane.target];
        if (plane.sample_count == sample_count && !cb.FmaskAddress())
            continue;
        const AmdGpu::FmaskFormat format{sample_count, plane.sample_count};
        const auto info = describe_fmask(cb, format);
        if (!info || !texture_cache.CanReadFmaskBytes(info->guest_address, info->guest_size) ||
            !IsMapped(info->guest_address, info->guest_size) ||
            std::ranges::any_of(planes, [&](const Plane& other) {
                return (&other != &plane &&
                        (plane_overlaps(info->guest_address, info->guest_size, other) ||
                         (other.fmask_address &&
                          overlaps(info->guest_address, info->guest_size, other.fmask_address,
                                   other.fmask_info.guest_size))));
            }))
            return false;
        plane.fmask_words.resize(info->guest_size / sizeof(u32));
        if (!ReadVirtualShaderMemory(info->guest_address, plane.fmask_words, &*info))
            return false;
        plane.fmask_info = *info;
        plane.fmask_address = info->guest_address;
        plane.fmask_entry_bytes = format.TexelBytes();
        plane.fmask_entry_bits = format.EntryBits();
        const u64 logical_pixels = pixels * layer_count;
        if (logical_pixels > 4 * 1024 * 1024 ||
            logical_pixels * plane.sample_count * sizeof(F::RawColor) > 64 * 1024 * 1024)
            return false;
        plane.color_maps.resize(logical_pixels);
        plane.color_storage.resize(logical_pixels * plane.sample_count);
        const auto* raw = reinterpret_cast<const u8*>(plane.fmask_words.data());
        const auto& mip = plane.fmask_info.mips_layout[0];
        for (u64 pixel = 0; pixel < logical_pixels; ++pixel) {
            const u32 layer = static_cast<u32>(pixel / pixels);
            const u32 local_pixel = static_cast<u32>(pixel % pixels);
            const u32 x = origin_x + local_pixel % width;
            const u32 y = origin_y + local_pixel / width;
            const u64 slice = u64{cb.BaseSlice()} + layer;
            if (slice >= cb.NumSlices() || x >= mip.pitch || y >= mip.height)
                return false;
            const u64 offset = ((slice * mip.height + y) * mip.pitch + x) *
                               plane.fmask_entry_bytes;
            if (offset > info->guest_size ||
                plane.fmask_entry_bytes > info->guest_size - offset)
                return false;
            u64 packed{};
            for (u32 byte = 0; byte < plane.fmask_entry_bytes; ++byte)
                packed |= u64{raw[offset + byte]} << (byte * 8);
            const auto map = F::DecodeEqaaMap(packed, sample_count, plane.sample_count,
                                               plane.fmask_entry_bits);
            if (!map)
                return false;
            plane.color_maps[pixel] = *map;
        }
    }
    std::vector<F::EqaaMap> depth_anchor_maps;
    const bool needs_depth_anchor_map = multisampled && depth_anchor_count < sample_count &&
        std::ranges::any_of(planes, [](const Plane& plane) {
            return plane.aspect == vk::ImageAspectFlagBits::eDepth ||
                   plane.aspect == vk::ImageAspectFlagBits::eStencil;
        });
    if (needs_depth_anchor_map) {
        auto mappings = F::CandidateDepthAnchorMaps(
            std::span{samples}.first(sample_count * 4), sample_count, depth_anchor_count,
            origin_x, origin_y, width, height, layer_count);
        if (!mappings)
            return false;
        depth_anchor_maps = std::move(*mappings);
    }
    const auto limits =
        static_cast<VkPhysicalDeviceLimits>(instance.GetPhysicalDevice().getProperties().limits);
    if (std::ranges::any_of(planes, [&](const Plane& plane) {
            return plane.aspect == vk::ImageAspectFlagBits::eColor && plane.sample_count > 1 &&
                   !(limits.storageImageSampleCounts & plane.sample_count);
        }))
        return false;
    const u64 alignment =
        multisampled ? std::max<u64>(16, limits.minStorageBufferOffsetAlignment) : 16;
    u64 attachment_bytes = 0;
    for (u32 i = 0; i < planes.size(); ++i) {
        auto& plane = planes[i];
        const auto& info = plane.expected;
        if (plane.sample_count > 1 &&
            ((plane.aspect == vk::ImageAspectFlagBits::eDepth &&
              !(limits.sampledImageDepthSampleCounts & plane.sample_count)) ||
             (plane.aspect == vk::ImageAspectFlagBits::eStencil &&
              !(limits.sampledImageStencilSampleCounts & plane.sample_count))))
            return false;
        if (!plane_address(plane) || !plane_size(plane) ||
            !IsMapped(plane_address(plane), plane_size(plane)) || info.size.width != image_width ||
            info.size.height != image_height || info.size.depth != 1 ||
            plane.base_layer > info.resources.layers ||
            plane.layers > info.resources.layers - plane.base_layer ||
            info.resources.levels != 1 || info.num_samples != plane.sample_count ||
            info.meta_info.cmask_addr || info.meta_info.fmask_addr || info.meta_info.htile_addr)
            return false;
        if (info.props.has_stencil &&
            (!info.stencil_addr || !info.stencil_size ||
             !IsMapped(info.stencil_addr, info.stencil_size) ||
             overlaps(info.guest_address, info.guest_size, info.stencil_addr, info.stencil_size)))
            return false;
        for (u32 j = 0; j < i; ++j) {
            const auto& other = planes[j];
            const bool same_depth_stencil =
                plane.target == F::TargetCount + 1 && other.target == F::TargetCount;
            if (!same_depth_stencil &&
                (plane_overlaps(plane_address(plane), plane_size(plane), other) ||
                 (info.props.has_stencil &&
                  plane_overlaps(info.stencil_addr, info.stencil_size, other))))
                return false;
        }
        plane.offset = (attachment_bytes + alignment - 1) & ~(alignment - 1);
        const u64 slots = plane_sample_slots(plane);
        if (slots > std::numeric_limits<u64>::max() / plane.bytes_per_pixel ||
            plane.offset > std::numeric_limits<u64>::max() - slots * plane.bytes_per_pixel)
            return false;
        attachment_bytes = plane.offset + slots * plane.bytes_per_pixel;
    }
    if (attachment_bytes > 64 * 1024 * 1024)
        return false;
    // Capture buffer contents through the cache, after all prior GPU writes.
    // Read-only aliases within a stage are harmless. Reject image/metadata
    // aliases and attachment feedback instead of reading a stale linear copy.
    Snapshot vertex_buffers, fragment_buffers, local_buffers, hull_buffers, geometry_buffers;
    const VAddr border_address = liverpool->regs.ta_bc_base.Address();
    std::optional<std::vector<u32>> sampler_border_table;
    const u64 max_snapshot_bytes = std::min<u64>(
        u64{V::Gpu::MaxGraphicsSnapshotWords} * sizeof(u32), limits.maxStorageBufferRange / 2);
    std::vector<u32> gds_snapshot;
    std::array<u32, 2> gds_virtual_range{};
    bool gds_virtual_range_resolved{};
    Snapshot* gds_owner = nullptr;
    // Exact snapshot identity includes the representation, whereas backing
    // identity excludes only the flat view fields. The cache must agree
    // that all admitted views refer to the same physical Vulkan image.
    std::map<std::pair<std::array<u32, 8>, bool>, u64> exact_image_ids;
    using ImageBackingKey = std::pair<std::array<u32, 8>, vk::Format>;
    using ImageBackingEntry = std::pair<u64, VirtualStorageImage::ImageId>;
    std::map<ImageBackingKey, ImageBackingEntry> flat_image_backings;
    std::map<std::array<u32, 8>, R::DrawResourceAccesses::ImageView> coherent_image_views;
    const auto read_memory = [&](VAddr address, std::span<u32> words) {
        return !overlaps_storage_buffer(address, words.size_bytes()) &&
               std::ranges::none_of(planes, [&](const auto& plane) {
                   return plane_overlaps(address, words.size_bytes(), plane);
               }) &&
               ReadVirtualShaderMemory(address, words);
    };
    const auto snapshot = [&](u32 context, const V::CompileResult& program,
                              std::span<const u32> user_data, Snapshot& result, u64 max_bytes,
                              const R::VertexStage* vertex_stage = nullptr,
                              std::span<const R::VertexInvocation> invocations = {},
                              bool indirect_record = false) {
        result.coherence = &buffer_coherence;
        result.exact_coherence = &exact_coherence;
        const auto register_access = [&](VAddr address, u64 bytes, bool writes,
                                         R::DrawAccessKind kind = R::DrawAccessKind::Isolated,
                                         u64 identity = 0) {
            return !has_resource_writes ||
                   guest_accesses.Register(context, address, bytes, writes, kind, identity);
        };
        const auto register_image_view = [&](const std::array<u32, 8>& descriptor,
                                             const VideoCore::ImageInfo& info,
                                             VirtualStorageImage::ImageId id,
                                             bool writes, bool sampled) {
            if (!has_resource_writes)
                return true;
            const auto view = VirtualImageSubresourceView::Describe(
                std::bit_cast<AmdGpu::Image>(descriptor));
            if (!view || info.props.is_depth) {
                // Full-volume raw storage can share only an exact snapshot.
                // Sampled conversions and depth remain isolated.
                if (!sampled && !info.props.is_depth &&
                    info.type == AmdGpu::ImageType::Color3D) {
                    const auto [exact, inserted] = exact_image_ids.try_emplace(
                        std::pair{descriptor, false},
                        static_cast<u64>(exact_image_ids.size()) + 1);
                    return register_access(info.guest_address, info.guest_size, writes,
                                           R::DrawAccessKind::ExactImage, exact->second);
                }
                return !writes && register_access(info.guest_address, info.guest_size, false);
            }
            const auto bytes = V::FlatImageSnapshot::CoherentBytes(descriptor);
            const bool reinterpretation = bytes &&
                bytes == VirtualStorageImage::ReinterpretableCacheBytes(info.pixel_format);
            const auto key = ImageBackingKey{
                reinterpretation ? VirtualStorageImage::RawBackingDescriptor(descriptor)
                                 : VirtualStorageImage::BackingDescriptor(descriptor),
                reinterpretation ? VirtualStorageImage::CoherentCacheFormat(info.pixel_format)
                                 : info.pixel_format};
            const auto [backing, added] = flat_image_backings.try_emplace(
                key, ImageBackingEntry{static_cast<u64>(flat_image_backings.size()) + 1, id});
            if (backing->second.second != id ||
                !VirtualStorageImage::SamePhysicalLayout(info, texture_cache.GetImage(id).info,
                                                         reinterpretation && !sampled))
                return false;
            const auto [exact, inserted] = exact_image_ids.try_emplace(
                std::pair{descriptor, sampled}, static_cast<u64>(exact_image_ids.size()) + 1);
            const R::DrawResourceAccesses::ImageView range{
                backing->second.first, info.resources.levels, info.resources.layers,
                {view->base_mip, view->mip_count, view->base_layer, view->layer_count},
                !sampled};
            if (!guest_accesses.Register(context, info.guest_address, info.guest_size, writes,
                                         R::DrawAccessKind::ExactImage, exact->second, range))
                return false;
            if (!sampled) {
                const auto [entry, added] = coherent_image_views.try_emplace(descriptor, range);
                if (entry->second != range)
                    return false;
            }
            return true;
        };
        std::optional<V::ResourcePrologue> prologue;
        if (capture.use_static_capture)
            prologue = V::DiscoverResourcePrologue(program.code, user_data, read_memory, true);
        if (prologue && !prologue->reached_end && vertex_stage && !invocations.empty() &&
            (program.buffer_mask || program.image_mask) &&
            std::ranges::any_of(program.code, [](const auto& inst) {
                return inst.op == V::Op::ScalarMemoryRead || inst.op == V::Op::ScalarBufferRead ||
                       inst.op == V::Op::ReadFirstLane || inst.op == V::Op::ReadLane;
            })) {
            auto wave_bindings = CaptureVertexDescriptors(program, *vertex_stage, invocations,
                                                           *prologue, read_memory);
            if (wave_bindings)
                prologue = std::move(wave_bindings);
        }
        if (prologue) {
            // Seed only the registers and descriptors that could be resolved without the shader.
            (void)prologue->CompleteBuffers(program.buffer_mask, program.write_buffer_mask);
            (void)prologue->CompleteImages(program.image_mask);
        } else {
            prologue.emplace();
        }
        result.context = context;
        const auto existing = capture.stages.find(context);
        if (existing != capture.stages.end()) {
            if (!prologue->Merge(existing->second, true))
                return false;
        }
        if (prologue->memory.size() + prologue->buffers.size() + prologue->images.size() * 2 +
                    program.uses_gds > V::Gpu::MaxRawBuffers)
            return false;
        const bool share_record = indirect_record && writes_resources(program);
        if (share_record) {
            // Record-local resource discovery remains independent. Only
            // identical backing/permissions within the same compiled stage
            // may share mutable bytes. Cross-stage aliases are still rejected.
            const auto peer = std::ranges::find_if(record_snapshots,[&](const Snapshot* candidate) {
                return candidate->record_program == &program && candidate->record_prologue &&
                       candidate->record_prologue->SameResourceSnapshot(*prologue);
            });
            if (peer != record_snapshots.end()) {
                result.shared = *peer;
                return true;
            }
        }
        if (program.uses_gds) {
            // GDS has a single guest address space. Independently packed
            // stages share its private words through the exact domain;
            // only one owner needs to upload the final contents.
            if (program.writes_gds && !gds_owner)
                gds_owner = &result;
            if (gds_snapshot.empty()) {
                const auto* gds = buffer_cache.GetGdsBuffer();
                if (!gds)
                    return false;
                const u64 bytes = gds->SizeBytes();
                if (!bytes || bytes % sizeof(u32) || bytes / sizeof(u32) > V::MaxGdsWords)
                    return false;
                GraphicsStaging read{pool,
                                     pool.Request(bytes, VideoCore::MemoryType::HostCached, 4, true)};
                if (!read.ref.mapped)
                    return false;
                const vk::BufferCopy copy{.srcOffset = 0, .dstOffset = read.ref.offset, .size = bytes};
                scheduler.EndRendering();
                runtime.CopyBuffer(gds, read.ref.buffer, std::span{&copy, 1});
                host_read();
                read.ref.Invalidate();
                gds_snapshot.resize(bytes / sizeof(u32));
                std::memcpy(gds_snapshot.data(), read.ref.mapped, bytes);
                const auto allocation = QueueGdsAllocation(
                    *this, AmdGpu::Liverpool::GfxQueueId, static_cast<u32>(gds_snapshot.size()));
                if (!allocation)
                    return false;
                gds_virtual_range = *allocation;
                gds_virtual_range_resolved = true;
            }
            if (!gds_virtual_range_resolved)
                return false;
            const auto kind = gds_tracked_draw ? V::ResourceKind::GdsDrawSnapshot :
                              program.writes_gds ? V::ResourceKind::GdsAtomicSnapshot :
                                                   V::ResourceKind::GdsSnapshot;
            const auto multiplier = V::GdsStorageMultiplier(kind);
            if (gds_snapshot.size() * multiplier > max_bytes / sizeof(u32) - result.storage.size())
                return false;
            const u32 first = static_cast<u32>(result.storage.size());
            const u32 count = static_cast<u32>(gds_snapshot.size());
            result.bindings.push_back({{gds_virtual_range[0], gds_virtual_range[1], 0, 0},
                                       first, count, 0, kind, false,
                                       program.writes_gds || gds_tracked_draw});
            result.storage.insert(result.storage.end(), gds_snapshot.begin(), gds_snapshot.end());
            result.storage.resize(first + count * multiplier, 0);
        }
        for (const auto& memory : prologue->memory) {
            if (memory.words.size() > max_bytes / sizeof(u32) - result.storage.size() ||
                overlaps_storage_buffer(memory.address, std::span{memory.words}.size_bytes()) ||
                !register_access(memory.address, std::span{memory.words}.size_bytes(), false))
                return false;
            result.bindings.push_back(memory.Binding(static_cast<u32>(result.storage.size())));
            result.storage.insert(result.storage.end(), memory.words.begin(), memory.words.end());
        }
        if (border_address && UsesSampling(program.code)) {
            if (!sampler_border_table) {
                const auto bytes = SamplerBorderTableBytes();
                sampler_border_table.emplace(bytes / sizeof(u32));
                if (bytes && !ReadVirtualShaderMemory(border_address, *sampler_border_table))
                    sampler_border_table->clear();
            }
            if (!sampler_border_table->empty()) {
                const auto bytes = std::span{*sampler_border_table}.size_bytes();
                if (sampler_border_table->size() > max_bytes / sizeof(u32) - result.storage.size() ||
                    overlaps_storage_buffer(border_address, bytes) ||
                    std::ranges::any_of(planes, [&](const auto& plane) {
                        return plane_overlaps(border_address, bytes, plane);
                    }) ||
                    !register_access(border_address, bytes, false))
                    return false;
                result.bindings.push_back({{}, static_cast<u32>(result.storage.size()),
                                           static_cast<u32>(sampler_border_table->size()), 0,
                                           V::ResourceKind::SamplerBorderTable});
                result.storage.insert(result.storage.end(), sampler_border_table->begin(),
                                      sampler_border_table->end());
            }
        }
        struct BufferView {
            std::array<u32, 4> descriptor;
            u32 sgpr;
            VAddr address;
            u64 bytes;
            bool written;
        };
        std::vector<BufferView> views;
        std::vector<StorageBuffer> aligned_ranges;
        for (const auto& binding : prologue->buffers) {
            const auto& [sgpr, descriptor, written] = binding;
            const bool writes = written;
            const auto sharp = std::bit_cast<AmdGpu::Buffer>(descriptor);
            const VAddr address = sharp.base_address;
            const u64 bytes = u64{sharp.num_records} * (sharp.stride ? sharp.stride : 1);
            const VAddr copy_address = Common::AlignDown(address, sizeof(u32));
            const u64 prefix = address - copy_address;
            const u64 copy_bytes = Common::AlignUp(bytes + prefix, sizeof(u32));
            if (!sharp.Valid() || !address || sharp.swizzle_enable || sharp.cache_swizzle ||
                sharp.add_tid_enable || !bytes || texture_cache.IsMeta(address) ||
                !register_access(copy_address, copy_bytes, writes,
                    !prefix && bytes % sizeof(u32) == 0 ? R::DrawAccessKind::LinearBuffer
                                                       : R::DrawAccessKind::Isolated)) {
                return false;
            }
            if ((writes && (prefix || bytes % sizeof(u32))) ||
                ((prefix || bytes % sizeof(u32) || sharp.stride % sizeof(u32)) &&
                 std::ranges::any_of(program.code, [sgpr](const auto& inst) {
                     return inst.b == sgpr && V::UsesRawBuffer(inst.op) &&
                            !V::AllowsPackedBufferStride(inst);
                 })))
                return false;
            views.push_back({descriptor, sgpr, address, bytes, writes});
            if (!prefix && bytes % sizeof(u32) == 0)
                aligned_ranges.push_back({address, bytes, 0, writes});
        }

        // All word-aligned aliases share one private backing. Commit each
        // connected writable guest range only once, after the entire draw.
        std::ranges::sort(aligned_ranges, {}, &StorageBuffer::address);
        std::vector<StorageBuffer> captured_buffers;
        for (const auto& range : aligned_ranges) {
            if (!captured_buffers.empty() &&
                overlaps(range.address, range.bytes, captured_buffers.back().address,
                         captured_buffers.back().bytes)) {
                auto& prior = captured_buffers.back();
                prior.bytes = std::max(prior.address + prior.bytes, range.address + range.bytes) -
                              prior.address;
                prior.written |= range.written;
            } else {
                captured_buffers.push_back(range);
            }
        }
        const auto capture_buffer = [&](StorageBuffer& buffer) {
            const auto address = buffer.address;
            const auto bytes = buffer.bytes;
            const bool written = buffer.written;
            const VAddr copy_address = Common::AlignDown(address, sizeof(u32));
            const u64 prefix = address - copy_address;
            const u64 copy_bytes = Common::AlignUp(bytes + prefix, sizeof(u32));
            if (written && std::ranges::any_of(prologue->memory, [&](const auto& memory) {
                    return overlaps(address, bytes, memory.address,
                                    std::span{memory.words}.size_bytes());
                }))
                return false;
            if (copy_bytes > max_bytes - result.storage.size() * sizeof(u32))
                return false;
            for (const auto& plane : planes) {
                if (plane_overlaps(copy_address, copy_bytes, plane))
                    return false;
            }
            scheduler.EndRendering();
            buffer.first = static_cast<u32>(result.storage.size());
            buffer.owner = &result;
            result.storage.resize(buffer.first + copy_bytes / sizeof(u32));
            auto copy = std::span{result.storage}.subspan(buffer.first);
            if (!ReadVirtualShaderMemory(copy_address, copy))
                return false;
            auto* data = reinterpret_cast<u8*>(copy.data());
            if (prefix)
                std::memmove(data, data + prefix, bytes);
            const u64 padded_bytes = Common::AlignUp(bytes, sizeof(u32));
            std::memset(data + bytes, 0, padded_bytes - bytes);
            for (const auto& memory : prologue->memory) {
                const VAddr begin = std::max<VAddr>(address, memory.address);
                const VAddr end =
                    std::min<VAddr>(address + bytes,
                                    memory.address + std::span{memory.words}.size_bytes());
                if (begin < end &&
                    std::memcmp(data + (begin - address),
                                reinterpret_cast<const u8*>(memory.words.data()) +
                                    (begin - memory.address),
                                end - begin) != 0)
                    return false;
            }
            result.storage.resize(buffer.first + padded_bytes / sizeof(u32));
            return true;
        };
        for (auto& buffer : captured_buffers) {
            if (!capture_buffer(buffer))
                return false;
        }
        for (const auto& view : views) {
            const bool aligned = view.address % sizeof(u32) == 0 &&
                                 view.bytes % sizeof(u32) == 0;
            const auto count =
                static_cast<u32>(Common::AlignUp(view.bytes, sizeof(u32)) / sizeof(u32));
            if (aligned) {
                const auto backing = std::ranges::find_if(captured_buffers, [&](const auto& b) {
                    return b.address <= view.address &&
                           view.address + view.bytes <= b.address + b.bytes;
                });
                if (backing == captured_buffers.end())
                    return false;
                const u32 first = backing->first + (view.address - backing->address) / sizeof(u32);
                // A physical backing may contain a writable alias, but only
                // the descriptor observed writing can authorize stores.
                result.bindings.push_back({view.descriptor, first, count, view.sgpr,
                                           V::ResourceKind::Buffer, !backing->written,
                                           view.written, !view.written});
                continue;
            }
            // A byte-shifted or tail-padded view cannot participate in a
            // writable union; keep it private and reject writable overlap.
            const VAddr copy_address = Common::AlignDown(view.address, sizeof(u32));
            const u64 copy_bytes =
                Common::AlignUp(view.bytes + view.address - copy_address, sizeof(u32));
            if (std::ranges::any_of(captured_buffers, [&](const auto& b) {
                    return b.written && overlaps(copy_address, copy_bytes, b.address, b.bytes);
                }))
                return false;
            auto backing = std::ranges::find_if(captured_buffers, [&](const auto& b) {
                return b.address == view.address && b.bytes == view.bytes;
            });
            if (backing == captured_buffers.end()) {
                captured_buffers.push_back({view.address, view.bytes, 0, false});
                backing = std::prev(captured_buffers.end());
                if (!capture_buffer(*backing))
                    return false;
            }
            result.bindings.push_back({view.descriptor, backing->first, count, view.sgpr,
                                       V::ResourceKind::Buffer, false, false, true});
        }
        std::ranges::copy_if(captured_buffers, std::back_inserter(written_buffers),
                             &StorageBuffer::written);
        std::map<std::pair<std::array<u32, 8>, bool>, std::pair<u32, u32>> captured_images;
        const auto bind_image = [&](const V::ResourcePrologue::ImageBinding& binding, u32 first,
                                    u32 count, bool writable = false) {
            std::array<u32, 4> low{}, high{};
            std::copy_n(binding.descriptor.begin(), 4, low.begin());
            std::copy_n(binding.descriptor.begin() + 4, 4, high.begin());
            result.bindings.push_back({low, first, count, binding.sgpr,
                                       writable ? V::ResourceKind::ImageWriteLow
                                                : V::ResourceKind::ImageLow});
            result.bindings.push_back({high, first, count, binding.sgpr + 4,
                                       writable ? V::ResourceKind::ImageWriteHigh
                                                : V::ResourceKind::ImageHigh});
        };
        const auto find_stage_image = [&](const auto& descriptor) {
            return std::ranges::find_if(written_images, [&](const auto& entry) {
                return entry.owner == &result && entry.image.descriptor == descriptor;
            });
        };
        if (program.write_image_mask) {
            for (const auto& binding : prologue->images) {
                if (!binding.written || find_stage_image(binding.descriptor) != written_images.end())
                    continue;
                if (AmdGpu::IsFmask(std::bit_cast<AmdGpu::Image>(binding.descriptor).GetDataFmt()))
                    return false;
                u32 slots = 0;
                for (const auto& alias : prologue->images) {
                    if (alias.descriptor == binding.descriptor)
                        slots |= 1u << (alias.sgpr / 4);
                }
                const bool atomic = std::ranges::any_of(prologue->images, [&](const auto& alias) {
                    return alias.descriptor == binding.descriptor && alias.atomic;
                });
                auto entry = VirtualStorageImage::Describe(binding.descriptor, true, atomic);
                if (!entry || entry->layout.words >
                                  max_bytes / sizeof(u32) - result.storage.size())
                    return false;
                const auto& info = entry->desc.info;
                if (!IsMapped(info.guest_address, info.guest_size) ||
                    overlaps_storage_buffer(info.guest_address, info.guest_size) ||
                    std::ranges::any_of(planes, [&](const auto& plane) {
                        return plane_overlaps(info.guest_address, info.guest_size, plane);
                    }))
                    return false;
                for (const auto& memory : prologue->memory) {
                    if (overlaps(info.guest_address, info.guest_size, memory.address,
                                 std::span{memory.words}.size_bytes()))
                        return false;
                }
                for (const auto& buffer : prologue->buffers) {
                    const auto range = std::bit_cast<AmdGpu::Buffer>(buffer.descriptor);
                    const u64 bytes = u64{range.num_records} * (range.stride ? range.stride : 1);
                    if (overlaps(info.guest_address, info.guest_size, range.base_address, bytes))
                        return false;
                }
                if (std::ranges::any_of(program.code, [&](const auto& inst) {
                        return inst.b < V::ScalarRegisters && (slots & (1u << (inst.b / 4))) &&
                               !entry->Accepts(inst);
                    }))
                    return false;
                entry->id = texture_cache.FindImage(entry->desc, entry->ExactCacheFormat());
                if (!entry->id)
                    return false;
                texture_cache.UpdateImage(entry->id);
                auto& image = texture_cache.GetImage(entry->id);
                if (!entry->Matches(image) ||
                    !register_image_view(entry->descriptor, info, entry->id, true, false))
                    return false;
                GraphicsStaging read{
                    pool, pool.Request(entry->TransferBytes(), VideoCore::MemoryType::HostCached,
                                       16, true)};
                if (!read.ref.mapped)
                    return false;
                const auto copies = entry->Copies(read.ref.offset);
                runtime.DownloadImage(&image, read.ref.buffer, copies);
                host_read();
                read.ref.Invalidate();
                entry->first = static_cast<u32>(result.storage.size());
                result.storage.resize(entry->first + entry->layout.words);
                if (!entry->Pack(std::span{result.storage}.subspan(entry->first), read.ref.mapped))
                    return false;
                result.exact_image_offsets.push_back(entry->first);
                written_images.push_back({std::move(*entry), &result});
            }
        }
        for (const auto& binding : prologue->images) {
            if (const auto entry = find_stage_image(binding.descriptor);
                entry != written_images.end()) {
                bind_image(binding, entry->image.first, entry->image.layout.words, binding.written);
                continue;
            }
            const auto sharp = std::bit_cast<AmdGpu::Image>(binding.descriptor);
            if (AmdGpu::IsFmask(sharp.GetDataFmt())) {
                const auto fmask = VirtualFmaskImage::Describe(sharp);
                if (binding.written || !fmask ||
                    std::ranges::any_of(program.code, [&](const auto& inst) {
                        return inst.b == binding.sgpr && !fmask->Accepts(inst);
                    }))
                    return false;
                const auto key = std::pair{binding.descriptor, false};
                if (const auto found = captured_images.find(key);
                    found != captured_images.end()) {
                    bind_image(binding, found->second.first, found->second.second);
                    continue;
                }
                const auto& info = fmask->tiling;
                const u32 count = fmask->layout.words;
                if (result.storage.size() > max_bytes / sizeof(u32) ||
                    count > max_bytes / sizeof(u32) - result.storage.size() ||
                    overlaps_storage_buffer(info.guest_address, info.guest_size) ||
                    std::ranges::any_of(planes, [&](const auto& plane) {
                        return plane_overlaps(info.guest_address, info.guest_size, plane);
                    }) ||
                    !register_access(info.guest_address, info.guest_size, false))
                    return false;
                std::vector<u32> raw(info.guest_size / sizeof(u32));
                if (!ReadVirtualShaderMemory(info.guest_address, raw, &info))
                    return false;
                const u32 first = static_cast<u32>(result.storage.size());
                result.storage.resize(first + count);
                const std::span<const u8> texels{reinterpret_cast<const u8*>(raw.data()),
                                                 info.guest_size};
                if (!fmask->Pack(texels, std::span{result.storage}.subspan(first, count)))
                    return false;
                captured_images.emplace(key, std::pair{first, count});
                bind_image(binding, first, count);
                continue;
            }
            const bool depth = std::ranges::any_of(program.code, [&](const auto& inst) {
                return inst.op == V::Op::ImageLoad2D && inst.b == binding.sgpr &&
                       (inst.imm & V::ImageDepthCompare);
            });
            // Raw loads of the same complete storage descriptor use the
            // writable image's canonical format, including absent channels.
            // Filtered/depth/format-converted views retain isolated snapshots.
            if (!depth) {
                auto raw = VirtualStorageImage::Describe(binding.descriptor, true, false);
                if (raw && std::ranges::all_of(program.code, [&](const auto& inst) {
                        return inst.b != binding.sgpr || raw->Accepts(inst);
                    })) {
                    const auto key = std::pair{binding.descriptor, false};
                    const auto found = captured_images.find(key);
                    if (found != captured_images.end()) {
                        bind_image(binding, found->second.first, found->second.second);
                        continue;
                    }
                    const auto& info = raw->desc.info;
                    if (result.storage.size() > max_bytes / sizeof(u32) ||
                        raw->layout.words > max_bytes / sizeof(u32) - result.storage.size() ||
                        !IsMapped(info.guest_address, info.guest_size) ||
                        overlaps_storage_buffer(info.guest_address, info.guest_size) ||
                        std::ranges::any_of(planes, [&](const auto& plane) {
                            return plane_overlaps(info.guest_address, info.guest_size, plane);
                        }))
                        return false;
                    const auto id = texture_cache.FindImage(raw->desc, raw->ExactCacheFormat());
                    if (!id)
                        return false;
                    texture_cache.UpdateImage(id);
                    auto& image = texture_cache.GetImage(id);
                    if (!raw->Matches(image) ||
                        !register_image_view(binding.descriptor, info, id, false, false))
                        return false;
                    GraphicsStaging read{pool, pool.Request(raw->TransferBytes(),
                        VideoCore::MemoryType::HostCached, 16, true)};
                    if (!read.ref.mapped)
                        return false;
                    const auto copies = raw->Copies(read.ref.offset);
                    runtime.DownloadImage(&image, read.ref.buffer, copies);
                    host_read();
                    read.ref.Invalidate();
                    const u32 first = static_cast<u32>(result.storage.size());
                    result.storage.resize(first + raw->layout.words);
                    if (!raw->Pack(std::span{result.storage}.subspan(first), read.ref.mapped))
                        return false;
                    result.exact_image_offsets.push_back(first);
                    captured_images.emplace(key, std::pair{first, raw->layout.words});
                    bind_image(binding, first, raw->layout.words);
                    continue;
                }
            }
            auto sampled = VirtualSampledImage::Describe(binding.descriptor, depth);
            if (!sampled)
                return false;
            for (const auto& inst : program.code) {
                if (inst.op == V::Op::ImageLoad2D && inst.b == binding.sgpr && !sampled->Accepts(inst))
                    return false;
            }
            const auto key = std::pair{binding.descriptor, depth};
            if (const auto found = captured_images.find(key);
                found != captured_images.end()) {
                const auto [first, count] = found->second;
                bind_image(binding, first, count);
                continue;
            }
            const auto& expected = sampled->expected;
            if (overlaps_storage_buffer(expected.guest_address, expected.guest_size))
                return false;
            const u32 count = sampled->layout.words;
            if (result.storage.size() > max_bytes / sizeof(u32) ||
                count > max_bytes / sizeof(u32) - result.storage.size() ||
                !IsMapped(expected.guest_address, expected.guest_size))
                return false;
            for (const auto& plane : planes) {
                if (plane_overlaps(expected.guest_address, expected.guest_size, plane))
                    return false;
            }
            const auto id = texture_cache.FindImage(sampled->desc, true);
            if (!id)
                return false;
            texture_cache.UpdateImage(id);
            auto& image = texture_cache.GetImage(id);
            if (!sampled->Matches(image) ||
                !register_image_view(binding.descriptor, expected, id, false, true))
                return false;
            GraphicsStaging read{
                pool, pool.Request(sampled->TransferBytes(), VideoCore::MemoryType::HostCached,
                                   16, true)};
            if (!read.ref.mapped)
                return false;
            const auto copies = sampled->Copies(read.ref.offset);
            runtime.DownloadImage(&image, read.ref.buffer, copies);
            host_read();
            read.ref.Invalidate();
            const u32 first = static_cast<u32>(result.storage.size());
            result.storage.resize(first + count);
            if (!sampled->Pack(std::span{result.storage}.subspan(first), read.ref.mapped))
                return false;
            captured_images.emplace(key, std::pair{first, count});
            bind_image(binding, first, count);
        }
        if (std::ranges::any_of(result.bindings, [&](const auto& b) {
                return (track_buffer_order && b.kind == V::ResourceKind::Buffer) ||
                       (track_image_order && (b.kind == V::ResourceKind::ImageLow ||
                                              b.kind == V::ResourceKind::ImageWriteLow));
            })) {
            const u64 limit = max_bytes / sizeof(u32);
            if (result.storage.size() > limit || V::DrawTraceWords > limit - result.storage.size())
                return false;
            const u32 first = static_cast<u32>(result.storage.size());
            result.storage.resize(first + V::DrawTraceWords);
            result.bindings.push_back({{}, first, V::DrawTraceWords, 0,
                V::ResourceKind::DrawBufferTrace, false, true});
        }
        if (result.bindings.size() > V::Gpu::MaxRawBuffers)
            return false;
        if (share_record) {
            result.record_program = &program;
            result.record_prologue = std::move(prologue);
            record_snapshots.push_back(&result);
        }
        return true;
    };
    using Shader::HwStage;
    const auto vertex_stage = geometry ? HwStage::Export : HwStage::Vertex;
    if (!snapshot(capture.Context(HwStage::Fragment), fs, fragment.user_data, fragment_buffers,
                  max_snapshot_bytes))
        return false;
    std::vector<R::TriangleDrawSubmission> submissions;
    if (indirect_batch) {
        u64 remaining = max_snapshot_bytes;
        submissions.reserve(subdraws.size());
        for (auto& draw : subdraws) {
            auto stage = vertex;
            stage.user_data = std::span{draw.user_data}.first(vertex_user.size());
            if (!snapshot(capture.Context(vertex_stage, draw.record), vs, stage.user_data,
                          draw.buffers, remaining, &stage,
                          draw.plan.vertices, true))
                return false;
            remaining -= draw.buffers.storage.size() * sizeof(u32);
            stage.resources = draw.buffers.View(writes_resources(vs));
            submissions.push_back({draw.plan, stage});
        }
    } else {
        if (!snapshot(capture.Context(vertex_stage), vs, vertex.user_data,
                      vertex_buffers, max_snapshot_bytes,
                      tessellated ? nullptr : &vertex, plan.vertices))
            return false;
        vertex.resources = vertex_buffers.View(writes_resources(vs));
        if (tes_ordered_gds) {
            if (!prepare_ordered_gds(vertex.resources))
                return false;
            tes_contract->gds = std::span<u32>{ordered_gds_words};
            tes_contract->gds_descriptor = ordered_gds_descriptor;
        } else if (tes_gws && vs.uses_gds) {
            if (!prepare_synchronized_gds(vertex.resources))
                return false;
            tes_contract->gds = std::span<u32>{synchronized_gds_words};
            tes_contract->gds_descriptor = synchronized_gds_descriptor;
        } else if (tes_gws) {
            vertex.resources = vertex.resources.ForSynchronizedReplay();
        }
        if (vertex_synchronized) {
            // Mutable VMEM and synchronized GDS are published only after the
            // complete participant list has been replayed.
            if (plan.vertices.empty())
                return false;
            auto remaining = std::span<const R::VertexInvocation>{plan.vertices};
            while (!remaining.empty()) {
                const auto wave = R::NextVertexWave(remaining);
                if (wave.empty())
                    return false;
                vertex_wave_lanes.push_back(static_cast<u32>(wave.size()));
                remaining = remaining.subspan(wave.size());
            }
            const auto partition = QueueGwsPartition(*this, AmdGpu::Liverpool::GfxQueueId,
                                                      vertex_gws)
                                       .value_or(V::GwsPartition{});
            if (vertex_wave_lanes.empty() || vertex_wave_lanes.size() > V::GwsMaxGroups ||
                !partition.Valid())
                return false;
            vertex_contract.emplace(
                partition, std::span<const V::Word>{vertex_wave_lanes}, std::span<V::Word>{},
                std::span<const R::DrawSynchronizedBatch::MemoryFence>{}, 256, nullptr);
            vertex_contract->ordered_gds = vertex_ordered_gds;
            vertex_contract->gws_may_suspend = HasSuspendingGws(vs);
            if (vertex_ordered_gds) {
                if (!prepare_ordered_gds(vertex.resources))
                    return false;
                vertex_contract->gds = std::span<u32>{ordered_gds_words};
                vertex_contract->gds_descriptor = ordered_gds_descriptor;
            } else if (vertex_gws && vs.uses_gds) {
                if (!prepare_synchronized_gds(vertex.resources))
                    return false;
                vertex_contract->gds = std::span<u32>{synchronized_gds_words};
                vertex_contract->gds_descriptor = synchronized_gds_descriptor;
            }
            if (vertex_gws)
                bind_persistent_gws(*vertex_contract);
            vertex.resources = vertex.resources.ForSynchronizedReplay();
            vertex.synchronized = &*vertex_contract;
        }
    }
    fragment.resources = fragment_buffers.View(writes_resources(fs));
    if (fragment_ordered_gds) {
        if (!prepare_ordered_gds(fragment.resources))
            return false;
        fragment_contract->gds = std::span<u32>{ordered_gds_words};
        fragment_contract->gds_descriptor = ordered_gds_descriptor;
    } else if (fragment_gws && fs.uses_gds) {
        if (!prepare_synchronized_gds(fragment.resources))
            return false;
        fragment_contract->gds = std::span<u32>{synchronized_gds_words};
        fragment_contract->gds_descriptor = synchronized_gds_descriptor;
    }
    if (fragment.synchronized)
        fragment.resources = fragment.resources.ForSynchronizedReplay();
    R::GeometryStage geometry_stage{};
    if (geometry) {
        const auto user =
            std::span{regs.gs_program.user_data}.first(regs.gs_program.settings.num_user_regs);
        if (!snapshot(capture.Context(HwStage::Geometry), gs, user, geometry_buffers,
                      max_snapshot_bytes))
            return false;
        const u32 input_corners = tessellated
                                      ? (tess_point_input ? 1u : tess_line_input ? 2u : 3u)
                                      : adjacency_draw ? R::PrimitiveCorners(draw.topology) : 3u;
        geometry_stage = {gs.code,
                          user,
                          gs_input_mask,
                          input_corners,
                          gs_output_mask,
                          gs_input_special_targets,
                          gs_output_special_targets,
                          gs_input_special_components,
                          gs_output_special_components,
                          gs_input_slot,
                          gs_output_slot,
                          regs.vgt_gs_max_vert_out,
                          geometry_output_corners,
                          geometry_buffers.View(writes_resources(gs)),
                          draw.last_provoking,
                          nullptr,
                          regs.vs_output_control.clip_distance_enable,
                          regs.vs_output_control.cull_distance_enable,
                          point_size_enabled,
                          viewport_indexed,
                          out.use_vtx_render_target_idx,
                          out.use_vtx_gs_cut_flag,
                          edge_flag_lines && out.use_vtx_edge_flag,
                          geometry_input_edge_flag,
                          vertex_kill_flag && geometry};
        geometry_stage.output_layout = Shader::GraphicsOutputLayout::Create(
            (gs_output_special_targets & V::GeometrySpecialMisc) != 0,
            (gs_output_special_targets & V::GeometrySpecialClipCull0) != 0,
            (gs_output_special_targets & V::GeometrySpecialClipCull1) != 0);
        geometry_stage.raster_stream = raster_stream;
        geometry_stage.output_stream_mask = 0;
        for (const auto& inst : gs.code) {
            if (inst.op == V::Op::GeometryEmit) {
                const u32 stream = static_cast<u32>(
                    (inst.imm & V::GeometryEmitStreamMask) >> V::GeometryEmitStreamShift);
                geometry_stage.output_stream_mask |= 1u << stream;
            }
        }
        if (!geometry_stage.output_stream_mask)
            geometry_stage.output_stream_mask = 1;
        if (geometry_synchronized) {
            // Geometry uses the same primitive grouping for GWS scheduling
            // and the draw-wide VMEM ownership trace.
            if (!tessellated && plan.primitives.empty())
                return false;
            if (!tessellated) {
                const Word stride = 1 + 4 * (1 + std::popcount(gs_output_mask) +
                                             std::popcount(gs_output_special_targets));
                for (std::size_t first = 0; first < plan.primitives.size();) {
                    Word lanes = 1;
                    while (lanes < V::Width && first + lanes < plan.primitives.size() &&
                           plan.primitives[first + lanes].patch == plan.primitives[first].patch) {
                        ++lanes;
                    }
                    while (lanes > 1 &&
                           u64{lanes} * std::popcount(geometry_stage.output_stream_mask) *
                               gs.max_vertices * stride > 500000u) {
                        --lanes;
                    }
                    geometry_wave_lanes.push_back(lanes);
                    first += lanes;
                }
            }
            const auto partition = QueueGwsPartition(*this, AmdGpu::Liverpool::GfxQueueId,
                                                      geometry_gws);
            if (!partition || geometry_wave_lanes.size() > V::GwsMaxGroups ||
                (!tessellated && geometry_wave_lanes.empty()))
                return false;
            geometry_contract.emplace(*partition, std::span<const V::Word>{geometry_wave_lanes},
                                      std::span<V::Word>{},
                                      std::span<const R::DrawSynchronizedBatch::MemoryFence>{},
                                      256, nullptr, tessellated);
            geometry_contract->ordered_gds = geometry_ordered_gds;
            geometry_contract->gws_may_suspend = HasSuspendingGws(gs);
            if (geometry_ordered_gds) {
                if (!prepare_ordered_gds(geometry_stage.resources))
                    return false;
                geometry_contract->gds = std::span<u32>{ordered_gds_words};
                geometry_contract->gds_descriptor = ordered_gds_descriptor;
            } else if (geometry_gws && gs.uses_gds) {
                if (!prepare_synchronized_gds(geometry_stage.resources))
                    return false;
                geometry_contract->gds = std::span<u32>{synchronized_gds_words};
                geometry_contract->gds_descriptor = synchronized_gds_descriptor;
            }
            if (geometry_gws)
                bind_persistent_gws(*geometry_contract);
            geometry_stage.resources = geometry_stage.resources.ForSynchronizedReplay();
            geometry_stage.synchronized = &*geometry_contract;
        }
    }
    std::vector<std::vector<R::PatchRegister>> local_inputs, hull_inputs;
    std::vector<R::PatchWork> patch_work;
    if (tessellated) {
        const auto ls_user =
            std::span{regs.ls_program.user_data}.first(regs.ls_program.settings.num_user_regs);
        const auto hs_user =
            std::span{regs.hs_program.user_data}.first(regs.hs_program.settings.num_user_regs);
        if (!snapshot(capture.Context(HwStage::Hull), hs, hs_user, hull_buffers,
                      max_snapshot_bytes))
            return false;
        if (indirect_local_data) {
            u64 remaining = max_snapshot_bytes;
            for (auto& subdraw : subdraws) {
                const auto user = std::span{subdraw.user_data}.first(ls_user.size());
                if (!snapshot(capture.Context(HwStage::Local, subdraw.record), ls, user,
                              subdraw.buffers, remaining, nullptr, {}, true))
                    return false;
                remaining -= subdraw.buffers.storage.size() * sizeof(u32);
            }
        } else if (!snapshot(capture.Context(HwStage::Local), ls, ls_user, local_buffers,
                             max_snapshot_bytes)) {
            return false;
        }
        local_inputs.reserve(patch_plan.patches.size());
        hull_inputs.reserve(patch_plan.patches.size());
        patch_work.reserve(patch_plan.patches.size());
        for (const auto& patch : patch_plan.patches) {
            const u32 relative = patch.identity.patch % regs.ls_hs_config.num_patches;
            auto local_user = ls_user;
            auto* resources = &local_buffers;
            if (indirect_local_data) {
                const auto subdraw = std::ranges::find(subdraws, patch.identity.draw,
                                                       &IndirectSubdraw::record);
                if (subdraw == subdraws.end())
                    return false;
                local_user = std::span{subdraw->user_data}.first(ls_user.size());
                resources = &subdraw->buffers;
            }
            auto local = R::BuildLocalInputs(patch, local_user, regs.ls_program.settings.vgpr_comp_cnt,
                                             relative);
            auto hull = R::BuildHullInputs(patch, hs_user,
                                           regs.ls_hs_config.hs_output_control_points, 0, relative);
            if (!local || !hull)
                return false;
            local_inputs.push_back(std::move(*local));
            hull_inputs.push_back(std::move(*hull));
            R::PatchWork work;
            work.mode.patch = patch.identity;
            work.mode.domain = static_cast<Shader::Tessellation::Domain>(regs.tess_config.type);
            work.mode.partition =
                static_cast<Shader::Tessellation::Partition>(regs.tess_config.partitioning);
            work.mode.topology =
                static_cast<Shader::Tessellation::Topology>(regs.tess_config.topology);
            work.mode.clamp = Shader::Tessellation::FactorClamp{regs.hs_clamp.hs_min_tess,
                                                                regs.hs_clamp.hs_max_tess};
            work.local = {ls.code,
                          static_cast<u32>(patch.vertices.size()),
                          local_inputs.back(),
                          resources->View(writes_resources(ls))};
            work.hull = {hs.code,
                         regs.ls_hs_config.hs_output_control_points,
                         hull_inputs.back(),
                         hull_buffers.View(writes_resources(hs))};
            // Private candidate residency, never certified as exact PS4 LDS allocation.
            work.lds_words = V::WorkgroupState::MaxLdsBytes / sizeof(u32);
            const bool quad = work.mode.domain == Shader::Tessellation::Domain::Quad;
            const bool isoline = work.mode.domain == Shader::Tessellation::Domain::Isoline;
            work.outer_address = {0, 4, isoline ? ~u32{0} : 8u,
                                  quad ? 12u : ~u32{0}};
            work.inner_address = {isoline ? ~u32{0} : quad ? 16u : 12u,
                                  quad ? 20u : ~u32{0}};
            work.factor_surface = factor_surface;
            work.relative_patch = relative;
            work.tes_user_data = vertex.user_data;
            patch_work.push_back(std::move(work));
        }
        if (local_gws || hull_gws || local_ordered_gds || hull_ordered_gds) {
            const auto partition = QueueGwsPartition(*this, AmdGpu::Liverpool::GfxQueueId,
                                                      local_gws || hull_gws);
            if (!partition || patch_work.empty() || patch_work.size() > V::GwsMaxGroups)
                return false;
            if (local_ordered_gds) {
                auto replay = patch_work.front().local.resources;
                if (!prepare_ordered_gds(replay))
                    return false;
                for (auto& patch : patch_work)
                    patch.local.resources = replay;
            }
            if (hull_ordered_gds) {
                auto replay = patch_work.front().hull.resources;
                if (!prepare_ordered_gds(replay))
                    return false;
                for (auto& patch : patch_work)
                    patch.hull.resources = replay;
            } else if (local_gws && ls.uses_gds) {
                auto replay = patch_work.front().local.resources;
                if (!prepare_synchronized_gds(replay))
                    return false;
                for (auto& patch : patch_work)
                    patch.local.resources = replay;
            } else if (hull_gws && hs.uses_gds) {
                auto replay = patch_work.front().hull.resources;
                if (!prepare_synchronized_gds(replay))
                    return false;
                for (auto& patch : patch_work)
                    patch.hull.resources = replay;
            }
            local_patch_wave_lanes.reserve(patch_work.size());
            hull_patch_wave_lanes.reserve(patch_work.size());
            for (auto& patch : patch_work) {
                if (!patch.local.invocations || patch.local.invocations > V::Width ||
                    !patch.hull.invocations || patch.hull.invocations > V::Width)
                    return false;
                local_patch_wave_lanes.push_back(patch.local.invocations);
                hull_patch_wave_lanes.push_back(patch.hull.invocations);
                patch.local.resources = patch.local.resources.ForSynchronizedReplay();
                patch.hull.resources = patch.hull.resources.ForSynchronizedReplay();
            }
            local_contract.emplace(*partition,
                                   std::span<const V::Word>{local_patch_wave_lanes},
                                   std::span<V::Word>{},
                                   std::span<const R::DrawSynchronizedBatch::MemoryFence>{},
                                   256, nullptr);
            hull_contract.emplace(*partition,
                                  std::span<const V::Word>{hull_patch_wave_lanes},
                                  std::span<V::Word>{},
                                  std::span<const R::DrawSynchronizedBatch::MemoryFence>{},
                                  256, nullptr);
            local_contract->ordered_gds = local_ordered_gds;
            hull_contract->ordered_gds = hull_ordered_gds;
            local_contract->gws_may_suspend = HasSuspendingGws(ls);
            hull_contract->gws_may_suspend = HasSuspendingGws(hs);
            if (local_ordered_gds)
                local_contract->gds = std::span<u32>{ordered_gds_words};
            if (hull_ordered_gds)
                hull_contract->gds = std::span<u32>{ordered_gds_words};
            if (local_ordered_gds)
                local_contract->gds_descriptor = ordered_gds_descriptor;
            if (hull_ordered_gds)
                hull_contract->gds_descriptor = ordered_gds_descriptor;
            if (local_gws && ls.uses_gds) {
                local_contract->gds = std::span<u32>{synchronized_gds_words};
                local_contract->gds_descriptor = synchronized_gds_descriptor;
            }
            if (hull_gws && hs.uses_gds) {
                hull_contract->gds = std::span<u32>{synchronized_gds_words};
                hull_contract->gds_descriptor = synchronized_gds_descriptor;
            }
            if (local_gws)
                bind_persistent_gws(*local_contract);
            if (hull_gws)
                bind_persistent_gws(*hull_contract);
            if (!synchronized_patch_stages)
                synchronized_patch_stages.emplace();
            synchronized_patch_stages->local = &*local_contract;
            synchronized_patch_stages->hull = &*hull_contract;
        }
    }

    // Bind all stable stage-local raw storage before executing a shader.
    // The initial overlap must agree byte-for-byte, and unaligned views
    // never join the mutable coherence domain.
    std::vector<Snapshot*> snapshots{&vertex_buffers, &fragment_buffers, &local_buffers,
                                     &hull_buffers, &geometry_buffers};
    for (auto& subdraw : subdraws)
        snapshots.push_back(&subdraw.buffers);
    for (auto* snapshot : snapshots) {
        if (snapshot->shared)
            continue;
        for (const auto& binding : snapshot->bindings) {
            if (binding.kind != V::ResourceKind::Buffer)
                continue;
            const auto sharp = std::bit_cast<AmdGpu::Buffer>(binding.descriptor);
            const u64 bytes = u64{sharp.num_records} * (sharp.stride ? sharp.stride : 1);
            if (sharp.base_address % sizeof(u32) || bytes % sizeof(u32))
                continue;
            if (binding.first > snapshot->storage.size() ||
                binding.count > snapshot->storage.size() - binding.first ||
                u64{binding.count} * sizeof(u32) != bytes ||
                !buffer_coherence.Register(sharp.base_address,
                    std::span{snapshot->storage}.subspan(binding.first, binding.count),
                    binding.draw_write))
                return false;
        }
    }
    // Scalar memory captures must not bypass the raw buffer coherence
    // rules. A scalar-readable alias of a mutable interval is not a
    // stable source of dynamically discovered descriptors.
    for (auto* snapshot : snapshots) {
        if (snapshot->shared)
            continue;
        for (auto& binding : snapshot->bindings) {
            if (binding.kind == V::ResourceKind::Buffer && binding.scalar_readable &&
                buffer_coherence.HasWritableAlias(R::ReadOnlyBufferSet::BufferBase(binding),
                                                  binding.count))
                binding.scalar_readable = false;
        }
    }
    buffer_coherence.Seal();
    // Mark only the raw view pairs that can receive instruction-level
    // writes in this stage. Views used solely by another stage are kept
    // coherent by the host domain at invocation boundaries.
    for (auto* snapshot : snapshots) {
        if (snapshot->shared)
            continue;
        struct Alias {
            std::size_t binding;
            std::array<u32, 8> descriptor;
            R::DrawResourceAccesses::ImageView view;
            bool writable;
        };
        std::vector<Alias> aliases;
        for (std::size_t i = 0; i + 1 < snapshot->bindings.size(); ++i) {
            const auto& binding = snapshot->bindings[i];
            if ((binding.kind != V::ResourceKind::ImageLow &&
                 binding.kind != V::ResourceKind::ImageWriteLow) ||
                std::ranges::find(snapshot->exact_image_offsets, binding.first) ==
                    snapshot->exact_image_offsets.end())
                continue;
            const auto key = R::DrawExactCoherence::Image(binding, snapshot->bindings[i + 1]);
            const auto found = coherent_image_views.find(key.descriptor);
            if (found != coherent_image_views.end())
                aliases.push_back({i, key.descriptor, found->second,
                    binding.kind == V::ResourceKind::ImageWriteLow});
        }
        const auto mark_alias = [&](std::size_t index) {
            snapshot->bindings[index].image_alias = true;
            snapshot->bindings[index + 1].image_alias = true;
        };
        for (std::size_t i = 0; i < aliases.size(); ++i) {
            const auto& a = aliases[i];
            for (std::size_t j = 0; j < i; ++j) {
                const auto& b = aliases[j];
                if (!(a.writable || b.writable) || a.descriptor == b.descriptor ||
                    a.view.backing != b.view.backing ||
                    !a.view.range.Overlaps(b.view.range))
                    continue;
                mark_alias(a.binding);
                mark_alias(b.binding);
            }
        }
        // Every SGPR pair for an identical snapshot has the same alias flag,
        // even when one pair is read-only and another may write.
        for (const auto& a : aliases) {
            if (!snapshot->bindings[a.binding].image_alias)
                continue;
            for (const auto& b : aliases)
                if (a.descriptor == b.descriptor)
                    mark_alias(b.binding);
        }
    }
    // Register exact-layout resources after all vector allocations finish.
    // Read-only aliases never gain permission to issue a storage instruction.
    for (auto* snapshot : snapshots) {
        if (snapshot->shared)
            continue;
        for (std::size_t i = 0; i < snapshot->bindings.size(); ++i) {
            const auto& binding = snapshot->bindings[i];
            const auto kind = binding.kind;
            const bool gds = V::IsGdsSnapshot(kind);
            const bool image = kind == V::ResourceKind::ImageLow ||
                               kind == V::ResourceKind::ImageWriteLow;
            if (!gds && (!image ||
                std::ranges::find(snapshot->exact_image_offsets, binding.first) ==
                    snapshot->exact_image_offsets.end()))
                continue;
            const auto storage_words = R::ReadOnlyBufferSet::StorageWords(binding);
            if (binding.first > snapshot->storage.size() ||
                storage_words > snapshot->storage.size() - binding.first)
                return false;
            auto words = std::span{snapshot->storage}.subspan(binding.first, storage_words);
            if (gds) {
                if (!exact_coherence.Register(R::DrawExactCoherence::Gds(), words,
                        binding.draw_write, 0))
                    return false;
                continue;
            }
            if (i + 1 >= snapshot->bindings.size() || words.empty())
                return false;
            const auto& high = snapshot->bindings[i + 1];
            const u32 header = (words.front() & V::ImageSnapshotLayout::Extended) ? 4 : 2;
            const auto key = R::DrawExactCoherence::Image(binding, high);
            const auto view = coherent_image_views.find(key.descriptor);
            const auto mapping = view == coherent_image_views.end()
                ? std::optional<R::DrawResourceAccesses::ImageView>{}
                : std::optional{view->second};
            if (!exact_coherence.Register(key, words, kind == V::ResourceKind::ImageWriteLow,
                                          header, mapping))
                return false;
        }
    }
    exact_coherence.Seal();

    // Exclude immutable reads only after every draw/indirect-record
    // mapping has been registered. The policy is immutable across waves,
    // and is copied into synthetic geometry/tessellation scratch storage.
    for (auto* snapshot : snapshots) {
        if (snapshot->shared)
            continue;
        const auto trace = std::ranges::find_if(snapshot->bindings, [](const auto& b) {
            return b.kind == V::ResourceKind::DrawBufferTrace;
        });
        if (trace == snapshot->bindings.end())
            continue;
        auto policy = std::span{snapshot->storage}.subspan(trace->first, trace->count);
        for (u32 i = 0; i < snapshot->bindings.size(); ++i) {
            const auto& binding = snapshot->bindings[i];
            bool immutable = false;
            if (binding.kind == V::ResourceKind::Buffer && !binding.draw_write) {
                // Byte-shifted reads were isolated at capture; otherwise
                // consult the complete physical writable interval union.
                const auto address = R::ReadOnlyBufferSet::BufferBase(binding);
                immutable = address % sizeof(u32) != 0 ||
                    !buffer_coherence.HasWritableAlias(address, binding.count);
            } else if (binding.kind == V::ResourceKind::ImageLow) {
                const bool exact = std::ranges::find(snapshot->exact_image_offsets, binding.first) !=
                                   snapshot->exact_image_offsets.end();
                // Converted images are admitted only when isolated from
                // all writable raw image aliases by guest_accesses.
                immutable = !exact || !exact_coherence.HasWritableImageAlias(
                    R::DrawExactCoherence::Image(binding, snapshot->bindings[i + 1]),
                    std::span{snapshot->storage}.subspan(binding.first, binding.count));
            }
            if (immutable && !V::SetDrawTraceSkipRead(policy, i))
                return false;
        }
    }

    // Resolve every cache entry before taking references, since the slot
    // storage may grow when an additional attachment is created.
    for (auto& plane : planes) {
        if (plane.expected.props.has_stencil || multisampled) {
            // RefreshImage currently uploads only the depth aspect. A combined
            // surface is admitted only if both aspects already reside in a
            // valid GPU cache image; never invent initial stencil contents.
            plane.id = texture_cache.FindImageFromRange(plane.expected.guest_address,
                                                        plane.expected.guest_size, true);
            if (!plane.id)
                return false;
        } else {
            plane.id = texture_cache.FindImage(plane.desc, true);
            if (!plane.id)
                return false;
            texture_cache.UpdateImage(plane.id);
        }
    }
    const auto writes_ms_depth = [](const Plane& plane) {
        return plane.sample_count > 1 && plane.write &&
               plane.aspect == vk::ImageAspectFlagBits::eDepth;
    };
    const auto writes_ms_stencil = [](const Plane& plane) {
        return plane.sample_count > 1 && plane.write &&
               plane.aspect == vk::ImageAspectFlagBits::eStencil;
    };
    for (const auto& plane : planes) {
        const auto& image = texture_cache.GetImage(plane.id);
        const auto& expected = plane.expected;
        const bool raw_color_samples = plane.aspect == vk::ImageAspectFlagBits::eColor &&
                                       plane.sample_view_format != expected.pixel_format &&
                                       plane.sample_count > 1;
        const auto sample_image_usage = plane.aspect != vk::ImageAspectFlagBits::eColor
                                            ? vk::ImageUsageFlagBits::eSampled
                                            : vk::ImageUsageFlagBits::eStorage;
        if (image.info.guest_address != expected.guest_address ||
            image.info.guest_size != expected.guest_size || image.info.size != expected.size ||
            image.info.type != AmdGpu::ImageType::Color2D ||
            plane.base_layer > image.info.resources.layers ||
            plane.layers > image.info.resources.layers - plane.base_layer ||
            image.info.resources.levels != 1 || image.info.num_samples != plane.sample_count ||
            !image.backing || image.backing->num_samples != plane.sample_count ||
            image.backing->image.image_ci.format != expected.pixel_format ||
            image.info.pixel_format != expected.pixel_format || image.info.meta_info.cmask_addr ||
            image.info.meta_info.fmask_addr || image.info.meta_info.htile_addr ||
            image.info.props.has_stencil != expected.props.has_stencil ||
            image.info.stencil_addr != expected.stencil_addr ||
            image.info.stencil_size != expected.stencil_size ||
            ((expected.props.has_stencil || multisampled) && !image.HasGpuValidData()) ||
            (plane.sample_count > 1 &&
             !(image.backing->image.image_ci.usage & sample_image_usage)) ||
            (raw_color_samples && !(image.backing->image.image_ci.flags &
                                    vk::ImageCreateFlagBits::eMutableFormat)) ||
            ((writes_ms_depth(plane) || writes_ms_stencil(plane)) &&
              !(image.backing->image.image_ci.usage &
                                         vk::ImageUsageFlagBits::eDepthStencilAttachment)))
            return false;
    }
    // VTX_WINDOW_OFFSET_ENABLE applies the signed window offset after the
    // viewport transform.  The replay operates in pixel/subpixel space, so
    // carry the same offset into its viewport instead of rejecting the draw.
    const double window_x = pc.enable_window_offset ? regs.window_offset.window_x_offset : 0.0;
    const double window_y = pc.enable_window_offset ? regs.window_offset.window_y_offset : 0.0;
    std::array<R::Viewport, AmdGpu::NUM_VIEWPORTS> replay_viewports{};
    for (std::size_t i = 0; i < replay_viewports.size(); ++i) {
        const auto& v = regs.viewports[i];
        replay_viewports[i] = R::Viewport{
            vp.xscale_enable ? v.xscale : 1.f,
            vp.yscale_enable ? v.yscale : 1.f,
            vp.zscale_enable ? v.zscale : 1.f,
            (vp.xoffset_enable ? v.xoffset : 0.f) + window_x,
            (vp.yoffset_enable ? v.yoffset : 0.f) + window_y,
            vp.zoffset_enable ? v.zoffset : 0.f};
    }
    const auto& viewport = replay_viewports[0];
    std::array<std::array<double, 4>, AmdGpu::NUM_CLIP_PLANES> user_clip_planes{};
    for (u32 i = 0; i < AmdGpu::NUM_CLIP_PLANES; ++i) {
        const auto& plane = regs.clip_user_data[i];
        user_clip_planes[i] = {
            static_cast<double>(std::bit_cast<float>(plane.data_x)),
            static_cast<double>(std::bit_cast<float>(plane.data_y)),
            static_cast<double>(std::bit_cast<float>(plane.data_z)),
            static_cast<double>(std::bit_cast<float>(plane.data_w)),
        };
    }
    const R::ClipOptions clip{
        cc.clip_space == AmdGpu::ClipSpace::MinusWToW ? R::ClipDepth::NegativeOneToOne
                                                      : R::ClipDepth::ZeroToOne,
        static_cast<R::CullMode>(pc.CullingMode()), pc.front_face == AmdGpu::FrontFace::Clockwise,
        user_clip_mask, std::span{user_clip_planes}};
    R::DrawRasterState raster{
        viewport,
        clip,
        {sc.top_left_x, sc.top_left_y, sc.bottom_right_x, sc.bottom_right_y},
        std::span{samples}.first(sample_count),
        full_sample_mask,
        width,
        height,
        multisampled ? std::span<const F::Point>{samples}.first(4 * sample_count)
                     : std::span<const F::Point>{},
        sample_masks,
        centroid_priority,
        bool(regs.aa_config.aa_mask_centroid_dtmn),
        sample_rate,
        {alpha_coverage, {regs.alpha_to_mask.Offset(0), regs.alpha_to_mask.Offset(1),
                          regs.alpha_to_mask.Offset(2), regs.alpha_to_mask.Offset(3)}, nullptr,
         bool(regs.depth_eqaa.alpha_to_mask_eqaa_disable), true},
        point_raster || line_raster,
        bool(line_control & 0x400u),
        origin_x,
        origin_y,
        attachmentless,
        rectangle_draw,
        replay_viewports,
        viewport_indexed,
        layer_count,
        point_size_range.value_or(R::PointSizeRange{}),
        edge_flag_lines,
        sample_iterations,
        vertex_kill_flag,
        regs.line_control.Width(),
        replay_depth_bias,
        polygon_line_front,
        polygon_line_back,
        polygon_point_front,
        polygon_point_back,
        !bool(ds.exec_on_hier_fail) && !bool(ds.exec_on_noop),
        replay_line_stipple.value_or(F::LineStipple{})};
    raster.streamout_enabled = streamout_enabled;

    const auto dev = static_cast<VkDevice>(instance.GetDevice());
    const auto get = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
    VirtualWaveReference wave;
    VirtualFragmentMerger merger;
    if (wave.Initialize(dev, get, limits, VIRTUAL_WAVE_REFERENCE_COMP) != VK_SUCCESS ||
        (!attachmentless &&
         merger.Initialize(dev, get, limits, VIRTUAL_FRAGMENT_MERGER_COMP) != VK_SUCCESS)) {
        return false;
    }
    VirtualGraphicsBackend backend{
        scheduler, runtime, wave, merger,
        std::min<u64>(64 * 1024 * 1024, limits.maxStorageBufferRange), capture.wave_budget,
        [&](u32 context, std::span<const V::Instruction> code, std::span<const u32> fault) {
            capture.changed |= V::CaptureResourceFault(capture.stages[context], code, fault,
                                                       read_memory);
        }};
    backend.depth_anchor_maps = depth_anchor_maps;
    backend.logical_coverage = depth_anchor_maps.empty() ? 0u : sample_count;

    // Snapshot every attachment into disjoint, aligned planes. Commit only
    // after all shaders and the ordered merger have successfully completed.
    GraphicsStaging attachment{
        pool, attachmentless
                  ? StagingBufferRef{}
                  : pool.Request(attachment_bytes, VideoCore::MemoryType::HostCached, alignment,
                                 true)};
    if (!attachmentless && !attachment.ref.mapped)
        return false;
    const auto copy_for = [&](const Plane& plane) {
        return vk::BufferImageCopy{.bufferOffset = attachment.ref.offset + plane.offset,
                                   .imageSubresource = {plane.aspect, 0, plane.base_layer,
                                                        plane.layers},
                                   .imageOffset = {left, top, 0},
                                   .imageExtent = {width, height, 1}};
    };
    struct SampleTransfer {
        vk::UniqueImageView view;
        std::unique_ptr<VirtualAttachmentSamples> kernel;
    };
    std::vector<SampleTransfer> transfers;
    vk::UniqueImageView depth_target, stencil_target;
    VirtualDepthWriteback depth_writeback, stencil_writeback;
    if (std::ranges::any_of(planes, [](const Plane& plane) { return plane.sample_count > 1; })) {
        if ((pixels * layer_count + 63) / 64 > limits.maxComputeWorkGroupCount[0])
            return false;
        transfers.resize(planes.size());
        for (std::size_t i = 0; i < planes.size(); ++i) {
            const auto& plane = planes[i];
            if (plane.sample_count == 1)
                continue;
            const bool depth = plane.aspect == vk::ImageAspectFlagBits::eDepth;
            const bool stencil = plane.aspect == vk::ImageAspectFlagBits::eStencil;
            const bool depth16 = depth && merge.depth_format == F::DepthFormat::Unorm16;
            const bool depth24 = depth && merge.depth_format == F::DepthFormat::Unorm24;
            const auto sample_view_format = depth || stencil ? plane.expected.pixel_format
                                                             : plane.sample_view_format;
            const vk::ImageViewUsageCreateInfo usage{.usage =
                                                         (depth || stencil) ? vk::ImageUsageFlagBits::eSampled
                                                               : vk::ImageUsageFlagBits::eStorage};
            const vk::ImageViewCreateInfo view_info{.pNext = &usage,
                                                    .image =
                                                        texture_cache.GetImage(plane.id).GetImage(),
                                                    .viewType = vk::ImageViewType::e2DArray,
                                                    .format = sample_view_format,
                                                    .subresourceRange = {plane.aspect, 0, 1,
                                                                         plane.base_layer,
                                                                         plane.layers}};
            auto [status, view] = instance.GetDevice().createImageViewUnique(view_info);
            if (status != vk::Result::eSuccess)
                return false;
            auto kernel = std::make_unique<VirtualAttachmentSamples>();
            std::span<const u32> module{VIRTUAL_COLOR_SAMPLES_COMP};
            if (stencil) {
                module = VIRTUAL_STENCIL_SAMPLES_COMP;
            } else if (depth) {
                module = depth16 ? std::span<const u32>{VIRTUAL_DEPTH16_SAMPLES_COMP}
                         : depth24 ? std::span<const u32>{VIRTUAL_DEPTH24_SAMPLES_COMP}
                                   : std::span<const u32>{VIRTUAL_DEPTH_SAMPLES_COMP};
            } else {
                switch (sample_view_format) {
                case vk::Format::eR16G16B16A16Uint:
                    module = VIRTUAL_COLOR16_SAMPLES_COMP;
                    break;
                case vk::Format::eR32G32B32A32Uint:
                    module = VIRTUAL_COLOR32_SAMPLES_COMP;
                    break;
                case vk::Format::eR8Uint:
                    module = VIRTUAL_COLOR_RAW8_SAMPLES_COMP;
                    break;
                case vk::Format::eR16Uint:
                    module = VIRTUAL_COLOR_RAW16_SAMPLES_COMP;
                    break;
                case vk::Format::eR32Uint:
                    module = VIRTUAL_COLOR_PACKED_SAMPLES_COMP;
                    break;
                default:
                    break;
                }
            }
            if (kernel->Initialize(dev, get, limits, module, depth || stencil,
                                   plane.bytes_per_pixel) != VK_SUCCESS ||
                !kernel->BindImage(static_cast<VkImageView>(*view),
                                   {static_cast<VkBuffer>(attachment.ref.buffer->Handle()),
                                    attachment.ref.offset + plane.offset,
                                    plane_sample_slots(plane) * plane.bytes_per_pixel}))
                return false;
            transfers[i] = {std::move(view), std::move(kernel)};
            if (writes_ms_depth(plane) || writes_ms_stencil(plane)) {
                auto& writeback = stencil ? stencil_writeback : depth_writeback;
                const auto write_module = stencil ? std::span<const u32>{VIRTUAL_STENCIL_WRITE_FRAG}
                                          : depth16 ? std::span<const u32>{VIRTUAL_DEPTH16_WRITE_FRAG}
                                          : depth24 ? std::span<const u32>{VIRTUAL_DEPTH24_WRITE_FRAG}
                                                    : std::span<const u32>{VIRTUAL_DEPTH_WRITE_FRAG};
                const vk::ImageViewUsageCreateInfo depth_usage{
                    .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment};
                auto depth_view_info = view_info;
                depth_view_info.pNext = &depth_usage;
                auto [created, target] =
                    instance.GetDevice().createImageViewUnique(depth_view_info);
                if (created != vk::Result::eSuccess ||
                    writeback.Initialize(
                        dev, get, limits,
                        layer_count == 1 ? std::span<const u32>{FS_TRI_VERT}
                                         : std::span<const u32>{FS_TRI_LAYER_VERT},
                        write_module, {width, height},
                        static_cast<VkSampleCountFlagBits>(plane.sample_count),
                        static_cast<VkFormat>(plane.expected.pixel_format), stencil,
                        {left, top}, layer_count) != VK_SUCCESS ||
                    !writeback.BindBuffer(
                        {static_cast<VkBuffer>(attachment.ref.buffer->Handle()),
                         attachment.ref.offset + plane.offset,
                         plane_sample_slots(plane) * plane.bytes_per_pixel}))
                    return false;
                (stencil ? stencil_target : depth_target) = std::move(target);
            }
        }
    }
    const auto transfer_samples = [&](std::size_t index, bool upload) {
        const auto& plane = planes[index];
        auto& image = texture_cache.GetImage(plane.id);
        const u64 offset = attachment.ref.offset + plane.offset;
        const u64 bytes = plane_sample_slots(plane) * plane.bytes_per_pixel;
        constexpr auto compute = vk::PipelineStageFlagBits2::eComputeShader;
        const auto read = vk::AccessFlagBits2::eShaderRead;
        const auto write = vk::AccessFlagBits2::eShaderWrite;
        bool barriers =
            runtime.Transit(&image, vk::ImageLayout::eGeneral, compute, upload ? write : read);
        barriers |= runtime.IsBufferAccessed(attachment.ref.buffer, offset, bytes, !upload);
        if (barriers)
            runtime.FlushBarriers();
        ASSERT(
            transfers[index].kernel->Record(static_cast<VkCommandBuffer>(scheduler.CommandBuffer()),
                                            {width, height, layer_count, plane.sample_count,
                                             u32{upload}, origin_x, origin_y}));
        runtime.AccessBuffer(attachment.ref.buffer, offset, bytes, compute, upload ? read : write);
    };
    scheduler.EndRendering();
    for (std::size_t i = 0; i < planes.size(); ++i) {
        const auto& plane = planes[i];
        if (plane.sample_count > 1) {
            transfer_samples(i, false);
        } else {
            auto& image = texture_cache.GetImage(plane.id);
            const auto copy = copy_for(plane);
            runtime.DownloadImage(&image, attachment.ref.buffer, std::span{&copy, 1});
        }
    }
    if (!attachmentless) {
        if (std::ranges::any_of(planes, [](const Plane& plane) {
                return plane.sample_count > 1;
            }))
            host_read(vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite);
        else
            host_read();
        attachment.ref.Invalidate();
    }
    std::vector<F::SampleState> framebuffer(attachmentless ? 0 : sample_slots);
    for (const auto& plane : planes) {
        const auto* data = attachment.ref.mapped + plane.offset;
        const u64 slots = plane_sample_slots(plane);
        for (u64 i = 0; i < slots; ++i) {
            const auto* src = data + i * plane.bytes_per_pixel;
            const u64 pixel = i / plane.sample_count;
            const u32 physical_sample = i % plane.sample_count;
            if (!plane.color_maps.empty()) {
                const auto color = plane.color_layout.Decode(
                    {src, plane.color_layout.bytes_per_pixel});
                if (!color)
                    return false;
                plane.color_storage[pixel * plane.sample_count + physical_sample] = *color;
                const auto& map = plane.color_maps[pixel];
                for (u32 coverage_sample = 0; coverage_sample < sample_count; ++coverage_sample) {
                    if (map[coverage_sample] == physical_sample)
                        framebuffer[pixel * sample_count + coverage_sample]
                            .colors[plane.target] = *color;
                }
                continue;
            }
            const auto load = [&](F::SampleState& sample) {
                if (plane.target == F::TargetCount + 1) {
                    if (plane.sample_count > 1) {
                        u32 value;
                        std::memcpy(&value, src, sizeof(value));
                        if (value > 0xffu)
                            return false;
                        sample.stencil = static_cast<u8>(value);
                    } else {
                        sample.stencil = src[0];
                    }
                } else if (plane.target == F::TargetCount) {
                    if (plane.bytes_per_pixel == 2) {
                        u16 value;
                        std::memcpy(&value, src, sizeof(value));
                        sample.depth = value;
                    } else {
                        std::memcpy(&sample.depth, src, sizeof(u32));
                    }
                } else {
                    const auto color = plane.color_layout.Decode(
                        {src, plane.color_layout.bytes_per_pixel});
                    if (!color)
                        return false;
                    sample.colors[plane.target] = *color;
                }
                return true;
            };
            if ((plane.aspect == vk::ImageAspectFlagBits::eDepth ||
                 plane.aspect == vk::ImageAspectFlagBits::eStencil) &&
                plane.sample_count < sample_count) {
                const auto& mapping = depth_anchor_maps[pixel];
                for (u32 coverage_sample = 0; coverage_sample < sample_count; ++coverage_sample) {
                    if (mapping[coverage_sample] != physical_sample)
                        continue;
                    auto& sample = framebuffer[pixel * sample_count + coverage_sample];
                    if (!load(sample))
                        return false;
                }
            } else {
                auto& sample = framebuffer[pixel * sample_count + physical_sample];
                if (!load(sample))
                    return false;
            }
        }
    }
    const auto result =
        indirect_batch ? R::ExecuteTriangleDrawBatch(submissions, fragment, raster, merge, framebuffer,
                                               backend, bounds, geometry ? &geometry_stage : nullptr)
        : tessellated
            ? R::ExecutePatchTriangleDraw(patch_work, vs.code, vertex.parameters, vertex.resources,
                                          fragment, raster, merge, framebuffer, backend, false,
                                          bounds, geometry ? &geometry_stage : nullptr,
                                          regs.ls_hs_config.num_patches,
                                          synchronized_patch_stages
                                              ? &*synchronized_patch_stages
                                              : nullptr,
                                          regs.vs_output_control.clip_distance_enable,
                                          regs.vs_output_control.cull_distance_enable,
                                          point_size_enabled, viewport_indexed,
                                          out.use_vtx_render_target_idx,
                                          final_output_layout,
                                          out.use_vtx_edge_flag &&
                                              (geometry ? geometry_input_edge_flag
                                                        : edge_flag_lines),
                                          vertex_kill_flag && tessellated && !geometry)
        : geometry ? R::ExecuteVertexGeometryDraw(plan, vertex, geometry_stage, fragment, raster,
                                                  merge, framebuffer, backend, bounds)
                   : R::ExecuteTriangleDraw(plan, vertex, fragment, raster, merge, framebuffer,
                                            backend, bounds);
    if (result.status != R::DrawStatus::Success) {
        LOG_DEBUG(Render_Vulkan, "Experimental graphics rejected draw: {}", int(result.status));
        return false;
    }
    for (auto& plane : planes) {
        if (plane.color_maps.empty())
            continue;
        F::EqaaColorPlane color_plane{plane.sample_count, std::move(plane.color_maps),
                                      std::move(plane.color_storage)};
        const auto& cb = regs.color_buffers[plane.target];
        const auto& mip = plane.fmask_info.mips_layout[0];
        auto* raw = reinterpret_cast<u8*>(plane.fmask_words.data());
        for (u64 pixel = 0; pixel < color_plane.maps.size(); ++pixel) {
            if (!F::CompactEqaaColorPlane(color_plane, color_plane.maps[pixel], framebuffer,
                                          pixel * sample_count, sample_count, plane.target, {}))
                return false;
            const u32 layer = static_cast<u32>(pixel / pixels);
            const u32 local_pixel = static_cast<u32>(pixel % pixels);
            const u32 x = origin_x + local_pixel % width;
            const u32 y = origin_y + local_pixel / width;
            const u64 offset =
                ((u64{cb.BaseSlice() + layer} * mip.height + y) * mip.pitch + x) *
                plane.fmask_entry_bytes;
            const auto packed = F::EncodeEqaaMap(color_plane.maps[pixel], sample_count,
                                                 plane.sample_count,
                                                 plane.fmask_entry_bits);
            if (!packed || offset > plane.fmask_info.guest_size ||
                plane.fmask_entry_bytes > plane.fmask_info.guest_size - offset)
                return false;
            for (u32 byte = 0; byte < plane.fmask_entry_bytes; ++byte)
                raw[offset + byte] = static_cast<u8>(*packed >> (byte * 8));
        }
        plane.color_maps = std::move(color_plane.maps);
        plane.color_storage = std::move(color_plane.storage);
    }
    const auto writeback = buffer_coherence.PlanWriteback();
    if (!writeback)
        return false;
    std::optional<R::StreamOutCounterPlan> streamout_counter_plan;
    if (streamout_enabled) {
        if (regs.vgt_strmout_buffer_config.raw & 0xffff0000u)
            return false;
        R::StreamOutState streamout_state{};
        std::vector<R::StreamOutPayload> emitted_records;
        emitted_records.reserve(result.streamout_records.size());
        for (const auto& record : result.streamout_records)
            emitted_records.push_back({record.stream, record.components});
        for (u32 stream = 0; stream < 4; ++stream) {
            if (regs.vgt_strmout_config.StreamEnabled(stream))
                streamout_state.enabled_stream_mask |= 1u << stream;
            streamout_state.stream_buffer_masks[stream] =
                regs.vgt_strmout_buffer_config.BufferMaskForStream(stream);
        }
        for (u32 buffer = 0; buffer < 4; ++buffer) {
            const auto registers = regs.GetStreamOutBuffer(buffer);
            streamout_state.buffers[buffer] = {
                registers.BaseAddress(), registers.CapacityBytes(),
                registers.VertexStrideBytes(), liverpool->vgt_strmout_buffer_filled_size[buffer]};
        }
        std::vector<R::StreamOutWritebackRange> writable_ranges;
        writable_ranges.reserve(writeback->size());
        for (const auto& slice : *writeback)
            writable_ranges.push_back({slice.address, slice.words.size_bytes()});
        streamout_counter_plan = R::PlanStreamOutCounters(streamout_state, emitted_records,
                                                          writable_ranges);
        if (!streamout_counter_plan)
            return false;
    }
    struct StreamOutDestination {
        const VideoCore::Buffer* buffer{};
        u64 offset{};
    };
    std::vector<StreamOutDestination> streamout_destinations;
    if (streamout_counter_plan) {
        streamout_destinations.reserve(streamout_counter_plan->writes.size());
        for (const auto& write : streamout_counter_plan->writes) {
            const u64 bytes = write.SizeBytes();
            if (!bytes || bytes > std::numeric_limits<u32>::max() ||
                !IsMapped(write.address, bytes))
                return false;
            const auto [destination, destination_offset] = buffer_cache.ObtainBuffer(
                write.address, static_cast<u32>(bytes), VideoCore::ObtainBufferFlags::IsWritten);
            if (!destination || destination_offset > destination->SizeBytes() ||
                bytes > destination->SizeBytes() - destination_offset)
                return false;
            streamout_destinations.push_back({destination, destination_offset});
        }
    }
    u64 buffer_upload_bytes = 0;
    for (const auto& buffer : *writeback) {
        const u64 bytes = buffer.words.size_bytes();
        if (!IsMapped(buffer.address, bytes) || bytes > std::numeric_limits<u32>::max() ||
            bytes > std::numeric_limits<u64>::max() - buffer_upload_bytes)
            return false;
        buffer_upload_bytes += bytes;
    }
    const V::Gpu::RawBinding* gds_binding = nullptr;
    const auto* gds = gds_owner ? buffer_cache.GetGdsBuffer() : nullptr;
    if (gds_owner && !gds)
        return false;
    if (!ordered_gds_words.empty()) {
        if (!gds_owner || ordered_gds_words.size() != gds_snapshot.size())
            return false;
        const auto ordered_binding = std::ranges::find_if(gds_owner->bindings, [](const auto& binding) {
            return binding.draw_write && binding.kind == V::ResourceKind::GdsDrawSnapshot;
        });
        if (ordered_binding == gds_owner->bindings.end() ||
            ordered_binding->count != ordered_gds_words.size() ||
            ordered_binding->first > gds_owner->storage.size() ||
            ordered_binding->count > gds_owner->storage.size() - ordered_binding->first)
            return false;
        std::ranges::copy(ordered_gds_words,
                          gds_owner->storage.begin() + ordered_binding->first);
    }
    if (!synchronized_gds_words.empty()) {
        if (!gds_owner || synchronized_gds_words.size() != gds_snapshot.size())
            return false;
        const auto synchronized_binding = std::ranges::find_if(
            gds_owner->bindings, [](const auto& binding) {
                return binding.draw_write && V::IsGdsSnapshot(binding.kind);
            });
        if (synchronized_binding == gds_owner->bindings.end() ||
            synchronized_binding->count != synchronized_gds_words.size() ||
            synchronized_binding->first > gds_owner->storage.size() ||
            synchronized_binding->count >
                gds_owner->storage.size() - synchronized_binding->first)
            return false;
        std::ranges::copy(synchronized_gds_words,
                          gds_owner->storage.begin() + synchronized_binding->first);
    }
    const u64 gds_offset = buffer_upload_bytes;
    if (gds) {
        const auto found = std::ranges::find_if(gds_owner->bindings, [](const auto& binding) {
            return binding.draw_write && V::IsGdsSnapshot(binding.kind);
        });
        if (found == gds_owner->bindings.end() ||
            u64{found->count} * sizeof(u32) != gds->SizeBytes() ||
            found->first > gds_owner->storage.size() ||
            found->count > gds_owner->storage.size() - found->first ||
            gds->SizeBytes() > std::numeric_limits<u64>::max() - buffer_upload_bytes)
            return false;
        gds_binding = &*found;
        buffer_upload_bytes += gds->SizeBytes();
    }
    const u64 streamout_upload_offset = buffer_upload_bytes;
    if (streamout_counter_plan) {
        for (const auto& write : streamout_counter_plan->writes) {
            const u64 bytes = write.SizeBytes();
            if (bytes > std::numeric_limits<u64>::max() - buffer_upload_bytes)
                return false;
            buffer_upload_bytes += bytes;
        }
    }
    GraphicsStaging buffer_upload{
        pool, buffer_upload_bytes
                  ? pool.Request(buffer_upload_bytes, VideoCore::MemoryType::HostUncached, 4, true)
                  : StagingBufferRef{}};
    if (buffer_upload_bytes) {
        if (!buffer_upload.ref.mapped)
            return false;
        u64 offset = 0;
        for (const auto& buffer : *writeback) {
            std::memcpy(buffer_upload.ref.mapped + offset, buffer.words.data(),
                        buffer.words.size_bytes());
            offset += buffer.words.size_bytes();
        }
        if (gds)
            std::memcpy(buffer_upload.ref.mapped + gds_offset,
                        gds_owner->storage.data() + gds_binding->first, gds->SizeBytes());
        if (streamout_counter_plan) {
            u64 offset = streamout_upload_offset;
            for (const auto& write : streamout_counter_plan->writes) {
                std::memcpy(buffer_upload.ref.mapped + offset, write.words.data(),
                            write.SizeBytes());
                offset += write.SizeBytes();
            }
        }
        buffer_upload.ref.Flush();
    }
    std::vector<std::unique_ptr<GraphicsStaging>> storage_uploads;
    storage_uploads.reserve(written_images.size());
    for (const auto& written : written_images) {
        const auto& entry = written.image;
        if (!written.owner || !entry.Matches(texture_cache.GetImage(entry.id)) ||
            entry.first > written.owner->storage.size() ||
            entry.layout.words > written.owner->storage.size() - entry.first)
            return false;
        const auto data = std::span{written.owner->storage}.subspan(entry.first, entry.layout.words);
        storage_uploads.emplace_back(new GraphicsStaging{
            pool, pool.Request(entry.TransferBytes(), VideoCore::MemoryType::HostUncached, 16, true)});
        const auto& upload = storage_uploads.back()->ref;
        if (!upload.mapped || !entry.Unpack(data, upload.mapped))
            return false;
        upload.Flush();
    }
    std::vector<std::unique_ptr<GraphicsStaging>> fmask_uploads;
    struct FmaskDestination {
        std::size_t plane_index{};
        const VideoCore::Buffer* buffer{};
        u64 offset{};
    };
    std::vector<FmaskDestination> fmask_destinations;
    for (std::size_t i = 0; i < planes.size(); ++i) {
        const auto& plane = planes[i];
        if (plane.color_maps.empty())
            continue;
        const u64 bytes = u64{plane.fmask_words.size()} * sizeof(u32);
        if (!bytes || bytes != plane.fmask_info.guest_size ||
            bytes > limits.maxStorageBufferRange)
            return false;
        fmask_uploads.emplace_back(new GraphicsStaging{
            pool, pool.Request(bytes, VideoCore::MemoryType::HostUncached, 4, true)});
        auto& upload = fmask_uploads.back()->ref;
        if (!upload.mapped)
            return false;
        std::memcpy(upload.mapped, plane.fmask_words.data(), bytes);
        upload.Flush();
        const auto [destination, offset] = buffer_cache.ObtainBuffer(
            plane.fmask_address, static_cast<u32>(bytes), VideoCore::ObtainBufferFlags::IsWritten);
        if (!destination || offset > destination->SizeBytes() ||
            bytes > destination->SizeBytes() - offset ||
            offset % instance.StorageMinAlignment() ||
            bytes % (u64{plane.fmask_info.num_bits / 8} * 64) ||
            bytes / (u64{plane.fmask_info.num_bits / 8} * 64) >
                limits.maxComputeWorkGroupCount[0])
            return false;
        fmask_destinations.push_back({i, destination, offset});
    }
    bool changed_ms_depth = false;
    u32 changed_ms_stencil = 0;
    for (const auto& plane : planes) {
        if (!plane.write)
            continue;
        auto* data = attachment.ref.mapped + plane.offset;
        const u64 slots = plane_sample_slots(plane);
        if (!plane.color_maps.empty()) {
            for (u64 i = 0; i < slots; ++i) {
                auto* dst = data + i * plane.bytes_per_pixel;
                const u64 pixel = i / plane.sample_count;
                const u32 physical_sample = i % plane.sample_count;
                const auto& color = plane.color_storage[pixel * plane.sample_count + physical_sample];
                if (!plane.color_layout.Encode(
                        color, {dst, plane.color_layout.bytes_per_pixel}))
                    return false;
            }
            continue;
        }
        for (u64 i = 0; i < slots; ++i) {
            auto* dst = data + i * plane.bytes_per_pixel;
            const u64 pixel = i / plane.sample_count;
            const u32 physical_sample = i % plane.sample_count;
            const F::SampleState* sample_ptr = nullptr;
            if ((plane.aspect == vk::ImageAspectFlagBits::eDepth ||
                 plane.aspect == vk::ImageAspectFlagBits::eStencil) &&
                plane.sample_count < sample_count) {
                for (u32 coverage_sample = 0; coverage_sample < sample_count; ++coverage_sample) {
                    if (depth_anchor_maps[pixel][coverage_sample] != physical_sample)
                        continue;
                    const auto& candidate = framebuffer[pixel * sample_count + coverage_sample];
                    if (sample_ptr &&
                        (plane.aspect == vk::ImageAspectFlagBits::eDepth
                             ? sample_ptr->depth != candidate.depth
                             : sample_ptr->stencil != candidate.stencil))
                        return false;
                    sample_ptr = &candidate;
                }
                if (!sample_ptr)
                    continue; // Preserve a physical anchor unused by this candidate map.
            } else {
                sample_ptr = &framebuffer[pixel * sample_count + physical_sample];
            }
            const auto& sample = *sample_ptr;
            if (writes_ms_depth(plane)) {
                u32 previous;
                std::memcpy(&previous, dst, sizeof(previous));
                const auto depth = VirtualDepthWriteback::EncodeSample(
                    previous, sample.depth, merge.depth_format == F::DepthFormat::Unorm16,
                    merge.depth_format == F::DepthFormat::Unorm24);
                if (!depth)
                    return false;
                changed_ms_depth |= *depth != VirtualDepthWriteback::PreserveSample;
                std::memcpy(dst, &*depth, sizeof(*depth));
            } else if (writes_ms_stencil(plane)) {
                u32 previous;
                std::memcpy(&previous, dst, sizeof(previous));
                const u32 bits = previous ^ sample.stencil;
                changed_ms_stencil |= bits;
                std::memcpy(dst, &bits, sizeof(bits));
            } else if (plane.target == F::TargetCount + 1) {
                dst[0] = sample.stencil;
            } else if (plane.target == F::TargetCount) {
                if (plane.bytes_per_pixel == 2) {
                    const u16 value = static_cast<u16>(sample.depth);
                    std::memcpy(dst, &value, sizeof(value));
                } else {
                    std::memcpy(dst, &sample.depth, sizeof(u32));
                }
            } else if (!plane.color_layout.Encode(sample.colors[plane.target],
                                                  {dst, plane.color_layout.bytes_per_pixel})) {
                return false;
            }
        }
    }
    // All resources and depth values have been validated before recording guest writes.
    if (!attachmentless)
        attachment.ref.Flush();
    const bool has_sample_transfers = std::ranges::any_of(planes, [](const Plane& plane) {
        return plane.sample_count > 1;
    });
    vk::PipelineStageFlags2 upload_stage = has_sample_transfers
                                               ? vk::PipelineStageFlagBits2::eComputeShader
                                               : vk::PipelineStageFlagBits2::eCopy;
    vk::AccessFlags2 upload_access = has_sample_transfers ? vk::AccessFlagBits2::eShaderRead
                                                          : vk::AccessFlagBits2::eTransferRead;
    if (has_sample_transfers && std::ranges::any_of(planes, [](const Plane& plane) {
            return plane.sample_count == 1;
        })) {
        upload_stage |= vk::PipelineStageFlagBits2::eCopy;
        upload_access |= vk::AccessFlagBits2::eTransferRead;
    }
    if (buffer_upload_bytes || !storage_uploads.empty() || !fmask_uploads.empty()) {
        upload_stage |= vk::PipelineStageFlagBits2::eCopy;
        upload_access |= vk::AccessFlagBits2::eTransferRead;
    }
    if (changed_ms_depth || changed_ms_stencil)
        upload_stage |= vk::PipelineStageFlagBits2::eFragmentShader;
    const vk::MemoryBarrier2 upload{.srcStageMask = vk::PipelineStageFlagBits2::eHost,
                                    .srcAccessMask = vk::AccessFlagBits2::eHostWrite,
                                    .dstStageMask = upload_stage,
                                    .dstAccessMask = upload_access};
    scheduler.CommandBuffer().pipelineBarrier2(
        {.memoryBarrierCount = 1, .pMemoryBarriers = &upload});
    for (std::size_t i = 0; i < planes.size(); ++i) {
        const auto& plane = planes[i];
        if (!plane.write)
            continue;
        if (writes_ms_depth(plane) || writes_ms_stencil(plane)) {
            const bool stencil = writes_ms_stencil(plane);
            if (stencil ? !changed_ms_stencil : !changed_ms_depth)
                continue;
            auto& image = texture_cache.GetImage(plane.id);
            const u64 offset = attachment.ref.offset + plane.offset;
            const u64 bytes = plane_sample_slots(plane) * plane.bytes_per_pixel;
            const auto depth_stages = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                      vk::PipelineStageFlagBits2::eLateFragmentTests;
            const auto depth_access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                      vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
            bool barriers = runtime.Transit(&image, vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                            depth_stages, depth_access);
            barriers |= runtime.IsBufferAccessed(attachment.ref.buffer, offset, bytes);
            if (barriers)
                runtime.FlushBarriers();
            const auto& writeback = stencil ? stencil_writeback : depth_writeback;
            const auto& target = stencil ? stencil_target : depth_target;
            ASSERT(writeback.Record(static_cast<VkCommandBuffer>(scheduler.CommandBuffer()),
                                    static_cast<VkImageView>(*target), changed_ms_stencil));
            runtime.AccessBuffer(attachment.ref.buffer, offset, bytes,
                                 vk::PipelineStageFlagBits2::eFragmentShader,
                                 vk::AccessFlagBits2::eShaderRead);
            scheduler.GetDynamicState().Invalidate();
            image.usage.depth_target = 1;
            image.InvalidateSubrects();
            continue;
        }
        if (plane.target >= F::TargetCount)
            (void)texture_cache.FindDepthTarget(plane.id, plane.desc);
        else
            (void)texture_cache.FindRenderTarget(plane.id, plane.desc);
        auto& image = texture_cache.GetImage(plane.id);
        if (plane.sample_count > 1) {
            transfer_samples(i, true);
        } else {
            const auto copy = copy_for(plane);
            runtime.UploadImage(&image, attachment.ref.buffer, std::span{&copy, 1});
        }
        image.InvalidateSubrects();
    }
    for (std::size_t upload_index = 0; upload_index < fmask_destinations.size(); ++upload_index) {
        const auto& destination = fmask_destinations[upload_index];
        const auto& plane = planes[destination.plane_index];
        const u64 bytes = plane.fmask_info.guest_size;
        const auto& source = fmask_uploads[upload_index]->ref;
        if (!source.buffer || !texture_cache.GetTileManager().TileBuffer(
                                  plane.fmask_info, source.buffer, source.offset,
                                  destination.buffer, destination.offset))
            return false;
        texture_cache.InvalidateMemoryFromGPU(plane.fmask_address, bytes);
        texture_cache.RecordFmaskFill(plane.fmask_address, static_cast<u32>(bytes));
    }
    u64 buffer_offset = 0;
    for (const auto& buffer : *writeback) {
        const u64 bytes = buffer.words.size_bytes();
        const auto [dst, dst_offset] = buffer_cache.ObtainBuffer(
            buffer.address, static_cast<u32>(bytes), VideoCore::ObtainBufferFlags::IsWritten);
        const vk::BufferCopy copy{.srcOffset = buffer_upload.ref.offset + buffer_offset,
                                  .dstOffset = dst_offset, .size = bytes};
        runtime.CopyBuffer(buffer_upload.ref.buffer, dst, std::span{&copy, 1});
        texture_cache.InvalidateMemoryFromGPU(buffer.address, bytes);
        buffer_offset += bytes;
    }
    if (gds) {
        const vk::BufferCopy copy{.srcOffset = buffer_upload.ref.offset + gds_offset,
                                  .dstOffset = 0, .size = gds->SizeBytes()};
        runtime.CopyBuffer(buffer_upload.ref.buffer, gds, std::span{&copy, 1});
        const vk::MemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                                         .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                         .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                         .dstAccessMask = vk::AccessFlagBits2::eHostRead};
        scheduler.CommandBuffer().pipelineBarrier2({.memoryBarrierCount = 1,
                                                   .pMemoryBarriers = &barrier});
    }
    if (streamout_counter_plan) {
        u64 offset = streamout_upload_offset;
        for (std::size_t index = 0; index < streamout_counter_plan->writes.size(); ++index) {
            const auto& write = streamout_counter_plan->writes[index];
            const u64 bytes = write.SizeBytes();
            const auto& destination = streamout_destinations[index];
            const vk::BufferCopy copy{.srcOffset = buffer_upload.ref.offset + offset,
                                      .dstOffset = destination.offset, .size = bytes};
            runtime.CopyBuffer(buffer_upload.ref.buffer, destination.buffer, std::span{&copy, 1});
            texture_cache.InvalidateMemoryFromGPU(write.address, bytes);
            offset += bytes;
        }
    }
    for (std::size_t i = 0; i < written_images.size(); ++i) {
        const auto& entry = written_images[i].image;
        (void)texture_cache.FindTexture(entry.id, entry.desc);
        auto& image = texture_cache.GetImage(entry.id);
        const auto& staged = storage_uploads[i]->ref;
        const auto copies = entry.Copies(staged.offset);
        runtime.UploadImage(&image, staged.buffer, copies);
        image.InvalidateSubrects();
    }
    scheduler.Finish();
    if (streamout_counter_plan) {
        std::ranges::copy(streamout_counter_plan->filled_sizes,
                          std::begin(liverpool->vgt_strmout_buffer_filled_size));
    }
    if (!graphics_gws_candidate.empty()) {
        std::ranges::copy(graphics_gws_candidate, virtual_gws_persistent_state.begin());
        graphics_gws_queue.gws_resources_touched |= graphics_gws_touched;
    }
    DebugState.IncDrawCall();
    LOG_DEBUG(Render_Vulkan, "Experimental graphics draw: {} VS waves, {} PS waves, {} samples",
              result.vertex_waves, result.fragment_waves, result.passed);
    return true;
}

bool Rasterizer::TryVirtualCompute(VAddr indirect_address, bool native_rejected, u32 queue_id,
                                  bool* execution_required) {
    namespace V = Shader::Virtual;
    namespace G = Shader::Virtual::Gpu;
    if (execution_required)
        *execution_required = false;
    const auto& cs = liverpool->GetCsRegs();
    // Keep the native fast path, patched shader behavior, and collection mode.
    // The admitted resource contract is bounded: ordinary workgroups and
    // a bounded raw buffer table, no other observable side effects.
    const bool native_wave64 =
        instance.SubgroupSize() == V::Width ||
        bool(instance.RequiredWave64Stages() & vk::ShaderStageFlagBits::eCompute);
    const bool native_buffer_atomic64 = instance.IsBufferInt64AtomicsSupported();
    if ((!native_rejected && native_wave64 && native_buffer_atomic64) ||
        EmulatorSettings.IsPatchShaders() || EmulatorSettings.IsShaderCollect() ||
        !cs.Address<u32*>() || (!indirect_address && (!cs.dim_x || !cs.dim_y || !cs.dim_z)) ||
        cs.start_x || cs.start_y || cs.start_z || cs.dispatch_initiator != 1 ||
        cs.settings.scratch_en || cs.settings.num_user_regs > cs.user_data.size() ||
        (cs.num_thread_x.partial && cs.num_thread_x.partial != cs.num_thread_x.full) ||
        (cs.num_thread_y.partial && cs.num_thread_y.partial != cs.num_thread_y.full) ||
        (cs.num_thread_z.partial && cs.num_thread_z.partial != cs.num_thread_z.full)) {
        return false;
    }
    std::array<u32, 3> dimensions{cs.dim_x, cs.dim_y, cs.dim_z};
    const auto params = AmdGpu::GetParams(cs);
    if (params.code.empty() || params.code.size() > MaxVirtualShaderCodeWords) {
        return false;
    }
    const u32 fp32_mode = static_cast<u32>(cs.settings.fp_round_mode32) |
                          (static_cast<u32>(cs.settings.fp_denorm_mode32) << 2);
    const u32 fp64_mode = static_cast<u32>(cs.settings.fp_round_mode64) |
                          (static_cast<u32>(cs.settings.fp_denorm_mode64) << 2);
    const auto relative_limits =
        V::RelativeRegisterLimits::FromProgram(cs.settings.num_sgprs, cs.settings.num_vgprs);
    const VAddr guest_base = cs.Address<VAddr>();
    if (!virtual_compute_code || virtual_compute_code->hash != params.hash ||
        virtual_compute_code->guest_base != guest_base ||
        virtual_compute_code->fp32_mode != fp32_mode || virtual_compute_code->fp64_mode != fp64_mode ||
        virtual_compute_code->relative_limits != relative_limits ||
        !std::ranges::equal(virtual_compute_code->guest_words, params.code)) {
        Shader::Gcn::GcnCodeSlice slice(params.code.data(),
                                        params.code.data() + params.code.size());
        Shader::Gcn::GcnDecodeContext decoder;
        std::vector<Shader::Gcn::GcnInst> decoded;
        while (!slice.atEnd()) {
            decoded.push_back(decoder.decodeInstruction(slice));
        }
        auto cache = std::make_unique<VirtualComputeCache>();
        cache->hash = params.hash;
        cache->guest_base = guest_base;
        cache->fp32_mode = fp32_mode;
        cache->fp64_mode = fp64_mode;
        cache->relative_limits = relative_limits;
        cache->guest_words.assign(params.code.begin(), params.code.end());
        cache->program = V::CompileVirtualProgram(decoded, fp32_mode, false, 0, {}, {}, {}, {},
                                                  fp64_mode, relative_limits, nullptr, guest_base);
        if (cache->program) {
            cache->packed = G::PackProgram(cache->program.code);
        }
        virtual_compute_code = std::move(cache);
    }
    const auto& compiled = virtual_compute_code->program;
    if (!compiled ||
        !OrderedGdsStageMatches(compiled, 0) ||
        (!compiled.writes_buffer && !compiled.write_image_mask && !compiled.writes_gds &&
         !compiled.uses_gws) ||
        (!compiled.buffer_mask && !compiled.image_mask && !compiled.uses_gds && !compiled.uses_gws) ||
        (compiled.buffer_mask && !compiled.raw_buffer_sgpr)) {
        return false;
    }
    const bool needs_buffer_atomic64 = std::ranges::any_of(
        compiled.code, [](const auto& inst) { return inst.op == V::Op::BufferAtomic64; });
    const bool needs_virtual_math = std::ranges::any_of(compiled.code, [](const auto& inst) {
        if (inst.op == V::Op::FloatAlu) {
            using Fn = V::Float32::Function;
            const auto fn = static_cast<Fn>(inst.imm & 255u);
            // The virtual kernel evaluates plain sqrt with its integer
            // restoring-root routine. Reciprocal, reciprocal-sqrt, and the
            // extended SFU forms use an explicitly bounded candidate profile.
            // They must not be substituted with host SFU instructions.
            return V::Float32::Approximation(fn) || V::Float32::ExtendedApproximation(fn) ||
                   fn == V::Float32::Function::FrexpExponent ||
                   fn == V::Float32::Function::FrexpMantissa;
        }
        if (inst.op == V::Op::Float32Divide)
            return true;
        if (inst.op == V::Op::Float64Divide)
            return true;
        if (inst.op == V::Op::FloatFma) {
            const auto fn = static_cast<V::Float32::Ternary>((inst.imm >> 42) & 7u);
            return fn == V::Float32::Ternary::PackByteAccumulate;
        }
        if (inst.op == V::Op::Half16Alu) {
            const auto fn = V::DecodeHalf16Function(static_cast<V::Word>(inst.imm));
            // Half reciprocal uses the software divide candidate and is kept
            // on the same virtual-only candidate path. Half sqrt is an
            // integer restoring-root routine.
            return fn == V::Half16Function::Reciprocal || fn == V::Half16Function::Sqrt;
        }
        if (inst.op != V::Op::Float64Alu) {
            return false;
        }
        using Fn = V::Float64::Function;
        const auto fn = V::Float64::DecodeFunction(inst.imm);
        // FP64 sqrt is evaluated by the integer-only reference routine in the
        // virtual kernel. RCP/RSQ (including their clamp forms) stay on the
        // virtual-only candidate path until their guest approximation table
        // and exceptional-value behavior are captured.
        switch (fn) {
        case Fn::FrexpExponent:
        case Fn::FrexpMantissa:
        case Fn::Reciprocal:
        case Fn::ReciprocalSqrt:
        case Fn::ReciprocalClamp:
        case Fn::ReciprocalSqrtClamp:
        case Fn::Sqrt:
            return true;
        default:
            return false;
        }
    });
    // Do not route ordinary shaders through the slow reference interpreter.
    const bool needs_software_fp64 =
        !instance.IsShaderFloat64Supported() && !EmulatorSettings.IsFastShaderMath();
    const bool needs_virtual_execution =
        needs_virtual_math || std::ranges::any_of(compiled.code, [&](const auto& inst) {
        if (inst.op == V::Op::MaskAlu && inst.imm == static_cast<u32>(V::MaskFunction::Wqm)) {
            return inst.dst == 129 || inst.a == 128 || inst.a == 129;
        }
        if (inst.op == V::Op::ScalarAlu &&
            (inst.imm & 255u) == static_cast<u32>(V::AluFunction::WholeQuadMask)) {
            const auto kind = static_cast<V::OperandKind>((inst.imm >> 8) & 3u);
            return inst.dst == 130 || inst.dst == 131 ||
                   (kind == V::OperandKind::MaskWord && inst.a < 4);
        }
        if (inst.op == V::Op::VectorAlu) {
            const auto fn = static_cast<V::AluFunction>(inst.imm & 255u);
            return fn == V::AluFunction::MaskCountLo || fn == V::AluFunction::MaskCountHi;
        }
        if (needs_software_fp64 &&
            (inst.op == V::Op::Float64Alu || inst.op == V::Op::Float64Fma ||
             inst.op == V::Op::Float64Compare || inst.op == V::Op::Float64Convert ||
             inst.op == V::Op::Float64Divide)) {
            return true;
        }
        return V::IsDppCompare(inst) || inst.op == V::Op::ReadLane || inst.op == V::Op::ReadFirstLane ||
               inst.op == V::Op::WriteLane || inst.op == V::Op::Swizzle ||
               inst.op == V::Op::DppAlu || inst.op == V::Op::SdwaAlu ||
               inst.op == V::Op::LdsAtomicAdd32 || inst.op == V::Op::LdsRead32 ||
               inst.op == V::Op::LdsWrite32 || inst.op == V::Op::LdsWideAccess ||
               inst.op == V::Op::LdsTransfer || inst.op == V::Op::LdsSource2 || V::IsGdsAccess(inst.op) ||
               inst.op == V::Op::BufferAtomic32 ||
               inst.op == V::Op::BufferAtomic64 ||
               inst.op == V::Op::ImageAtomic2D || inst.op == V::Op::ImageStore2D;
        });
    const bool prefer_virtual =
        needs_virtual_execution &&
        (needs_virtual_math || !native_wave64 ||
         (needs_buffer_atomic64 && !native_buffer_atomic64));
    // A failed native module is the fallback trigger on subgroup-32 hosts;
    // it must not turn the already-proven virtual requirement into a second
    // rejection.  GWS remains admitted through its explicit synchronization
    // path even when the ordinary wave preference is false.
    if ((!compiled.uses_gws && !prefer_virtual && !native_rejected) ||
        std::ranges::any_of(compiled.code,
                            [](const auto& inst) { return inst.op == V::Op::Export; })) {
        return false;
    }
    if (execution_required)
        *execution_required = compiled.uses_gws || prefer_virtual || native_rejected;
    if (indirect_address) {
        // Fetch GPU-visible arguments only after static admission. Never
        // infer the dimensions from stale CPU memory or modify guest registers.
        Common::RecursiveSharedLock lock{mapped_ranges_mutex};
        if (!IsMapped(indirect_address, sizeof(dimensions))) {
            return false;
        }
        auto& pool = runtime.GetStagingPool();
        const auto args =
            pool.Request(sizeof(dimensions), VideoCore::MemoryType::HostCached, 4, true);
        struct ReleaseArgs {
            StagingBufferPool& pool;
            StagingBufferRef ref;
            ~ReleaseArgs() {
                pool.FreeDeferred(ref);
            }
        } release_args{pool, args};
        if (!args.mapped) {
            return false;
        }
        const auto [source, source_offset] = buffer_cache.ObtainBuffer(
            indirect_address, sizeof(dimensions), VideoCore::ObtainBufferFlags::IgnoreStreamBuffer);
        const vk::BufferCopy copy{
            .srcOffset = source_offset, .dstOffset = args.offset, .size = sizeof(dimensions)};
        runtime.CopyBuffer(source, args.buffer, std::span{&copy, 1});
        const vk::MemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                                         .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                         .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                         .dstAccessMask = vk::AccessFlagBits2::eHostRead};
        const vk::DependencyInfo dependency{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
        scheduler.CommandBuffer().pipelineBarrier2(dependency);
        scheduler.Finish();
        args.Invalidate();
        std::memcpy(dimensions.data(), args.mapped, sizeof(dimensions));
        if (!dimensions[0] || !dimensions[1] || !dimensions[2]) {
            // A zero-dimensional indirect dispatch has no invocations.
            DebugState.IncDispatch();
            return true;
        }
    }
    const auto user_data = std::span{cs.user_data}.first(cs.settings.num_user_regs);
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    auto prologue = V::DiscoverComputeResources(
        compiled.code, user_data, cs.settings.tgid_enable, dimensions, compiled.buffer_mask,
        compiled.write_buffer_mask, compiled.image_mask,
        [&](VAddr address, std::span<u32> words) { return ReadVirtualShaderMemory(address, words); });
    bool seeded = prologue && (!prologue->memory.empty() || !prologue->buffers.empty() ||
                               !prologue->images.empty());
    auto capture = std::move(prologue).value_or(V::ResourcePrologue{});
    u64 dispatch_budget = 16384;
    for (u32 retry = 0; retry <= G::MaxRawBuffers * 2 && dispatch_budget; ++retry) {
        bool discovered = false;
        if (ExecuteVirtualCompute(dimensions, capture, discovered, dispatch_budget, queue_id))
            return true;
        if (discovered)
            continue;
        if (!seeded)
            return false;
        capture = {};
        seeded = false;
    }
    return false;
}

bool Rasterizer::ExecuteVirtualCompute(std::array<u32, 3> dimensions,
                                      Shader::Virtual::ResourcePrologue& capture,
                                      bool& capture_changed, u64& dispatch_budget,
                                      u32 queue_id) {
    std::lock_guard gws_lock{virtual_gws_mutex};
    namespace V = Shader::Virtual;
    namespace G = Shader::Virtual::Gpu;
    const auto& cs = liverpool->GetCsRegs();
    const auto& compiled = virtual_compute_code->program;
    if (!capture.HasCapacity(u32{compiled.uses_gds} + u32{compiled.uses_gws}))
        return false;
    const auto user_data = std::span{cs.user_data}.first(cs.settings.num_user_regs);
    const auto limits = instance.GetPhysicalDevice().getProperties().limits;
    struct Resource {
        G::RawBinding binding;
        VAddr address;
        u64 size;
        bool padded{};
        bool written{};
    };
    std::vector<VirtualStorageImage> images;
    struct Range {
        VAddr address;
        VAddr end;
        u64 offset;
        bool written;
    };
    struct ShiftedBuffer {
        std::size_t resource;
        VAddr copy_address;
        u64 copy_bytes;
        u64 logical_bytes;
    };
    struct FmaskSnapshot {
        VirtualFmaskImage image;
        u32 first;
    };
    std::vector<Resource> resources;
    std::vector<Range> ranges;
    std::vector<ShiftedBuffer> shifted_buffers;
    std::map<std::array<u32, 8>, FmaskSnapshot> fmask_images;
    const u64 max_buffer_bytes = std::min<u64>(64 * 1024 * 1024, limits.maxStorageBufferRange / 2);
    for (const auto& [sgpr, descriptor, written] : capture.buffers) {
        const auto sharp = std::bit_cast<AmdGpu::Buffer>(descriptor);
        if (!sharp.Valid() || !sharp.base_address ||
            sharp.swizzle_enable || sharp.cache_swizzle || sharp.add_tid_enable ||
            !sharp.num_records || texture_cache.IsMeta(sharp.base_address)) {
            return false;
        }
        const u64 logical_bytes = u64{sharp.num_records} * (sharp.stride ? sharp.stride : 1);
        const u64 bytes = Common::AlignUp(logical_bytes, sizeof(u32));
        const VAddr address = sharp.base_address;
        const VAddr copy_address = Common::AlignDown(address, sizeof(u32));
        const u64 prefix = address - copy_address;
        const u64 copy_bytes = Common::AlignUp(logical_bytes + prefix, sizeof(u32));
        if (copy_bytes > max_buffer_bytes || (written && (prefix || logical_bytes != bytes)) ||
            !IsMapped(copy_address, copy_bytes)) {
            return false;
        }
        if ((prefix || logical_bytes != bytes || sharp.stride % 4) &&
            std::ranges::any_of(compiled.code, [sgpr](const auto& inst) {
                return inst.b == sgpr && V::UsesRawBuffer(inst.op) &&
                       !V::AllowsPackedBufferStride(inst);
            }))
            return false;
        resources.push_back({{descriptor, 0, static_cast<u32>(bytes / 4), sgpr}, address, bytes,
                             logical_bytes != bytes, written});
        if (prefix) {
            // A read-only descriptor can have a byte-aligned guest base. Give it
            // a word-aligned private view without shifting its guest offsets.
            shifted_buffers.push_back({resources.size() - 1, copy_address, copy_bytes, logical_bytes});
        } else {
            ranges.push_back({address, address + bytes, 0, written});
        }
    }
    const auto scalar_bindings_first = resources.size();
    for (const auto& memory : capture.memory) {
        const u64 size = std::span{memory.words}.size_bytes();
        resources.push_back({memory.Binding(0), memory.address, size});
        ranges.push_back({memory.address, memory.address + size, 0, false});
    }
    // Preserve aliases by packing each union of overlapping guest ranges once.
    std::ranges::sort(ranges, {}, &Range::address);
    std::vector<Range> merged;
    for (const auto& range : ranges) {
        if (!merged.empty() && range.address < merged.back().end) {
            merged.back().end = std::max(merged.back().end, range.end);
            merged.back().written |= range.written;
        } else {
            merged.push_back(range);
        }
    }
    u64 bytes = 0;
    for (auto& range : merged) {
        range.offset = bytes;
        bytes += range.end - range.address;
    }
    if (bytes > max_buffer_bytes)
        return false;
    for (auto& resource : resources) {
        if (resource.address % sizeof(u32))
            continue;
        const auto range = std::ranges::find_if(merged, [&](const Range& entry) {
            return entry.address <= resource.address &&
                   resource.address + resource.size <= entry.end;
        });
        const bool scalar_memory = resource.binding.kind == V::ResourceKind::ScalarMemory;
        if (range == merged.end() || ((scalar_memory || resource.padded) && range->written))
            return false;
        resource.binding.first =
            static_cast<u32>((range->offset + resource.address - range->address) / 4);
        resource.binding.scalar_readable = !scalar_memory && !resource.padded && !range->written;
        resource.binding.read_only = !scalar_memory && !resource.written;
    }
    const auto overlap = [](VAddr a, u64 as, VAddr b, u64 bs) {
        return a <= b ? b - a < as : a - b < bs;
    };
    for (const auto& shifted : shifted_buffers) {
        auto& resource = resources[shifted.resource];
        if (resource.size > max_buffer_bytes - bytes ||
            std::ranges::any_of(merged, [&](const auto& range) {
                return range.written &&
                       overlap(shifted.copy_address, shifted.copy_bytes, range.address,
                               range.end - range.address);
            }))
            return false;
        resource.binding.first = static_cast<u32>(bytes / sizeof(u32));
        resource.binding.read_only = true;
        bytes += resource.size;
    }
    for (const auto& binding : capture.images) {
        const auto& words = binding.descriptor;
        const auto sgpr = binding.sgpr;
        u32 aliased_slots = 0;
        for (const auto& alias : capture.images) {
            if (alias.descriptor == words)
                aliased_slots |= 1u << (alias.sgpr / 4);
        }
        const bool written = binding.written;
        const bool image_written = std::ranges::any_of(capture.images, [&](const auto& alias) {
            return alias.descriptor == words && alias.written;
        });
        const bool atomic = std::ranges::any_of(capture.images, [&](const auto& alias) {
            return alias.descriptor == words && alias.atomic;
        });
        const auto sharp = std::bit_cast<AmdGpu::Image>(words);
        if (AmdGpu::IsFmask(sharp.GetDataFmt())) {
            auto fmask = VirtualFmaskImage::Describe(sharp);
            if (image_written || !fmask ||
                std::ranges::any_of(compiled.code, [&](const auto& inst) {
                    return inst.b == sgpr && !fmask->Accepts(inst);
                }))
                return false;
            const u32 count = fmask->layout.words;
            if (const auto found = fmask_images.find(words); found != fmask_images.end()) {
                const u32 first = found->second.first;
                std::array<u32, 4> low{}, high{};
                std::copy_n(words.begin(), 4, low.begin());
                std::copy_n(words.begin() + 4, 4, high.begin());
                resources.push_back({{low, first, count, sgpr, V::ResourceKind::ImageLow}, 0, 0});
                resources.push_back(
                    {{high, first, count, sgpr + 4, V::ResourceKind::ImageHigh}, 0, 0});
                continue;
            }
            const auto& info = fmask->tiling;
            const u64 image_bytes = u64{count} * sizeof(u32);
            if (image_bytes > max_buffer_bytes - bytes ||
                std::ranges::any_of(merged, [&](const auto& range) {
                    return range.written &&
                           overlap(info.guest_address, info.guest_size, range.address,
                                   range.end - range.address);
                }))
                return false;
            const u32 first = static_cast<u32>(bytes / sizeof(u32));
            fmask_images.emplace(words, FmaskSnapshot{std::move(*fmask), first});
            std::array<u32, 4> low{}, high{};
            std::copy_n(words.begin(), 4, low.begin());
            std::copy_n(words.begin() + 4, 4, high.begin());
            resources.push_back({{low, first, count, sgpr, V::ResourceKind::ImageLow}, 0, 0});
            resources.push_back(
                {{high, first, count, sgpr + 4, V::ResourceKind::ImageHigh}, 0, 0});
            bytes += image_bytes;
            continue;
        }
        // Read-only floating/normalized textures use canonical RGBA32F
        // snapshots, including BC formats, arrays, cube maps and volumes.
        // Integer loads and all writable images retain the raw storage ABI.
        const bool depth = std::ranges::any_of(compiled.code, [aliased_slots](const auto& inst) {
            return inst.op == V::Op::ImageLoad2D && (inst.imm & V::ImageDepthCompare) &&
                   (aliased_slots & (1u << (inst.b / 4)));
        });
        // Mutable aliases must use one raw canonical representation. Do
        // not change sampled semantics for disjoint or immutable views.
        const auto view = VirtualImageSubresourceView::Describe(
            std::bit_cast<AmdGpu::Image>(words));
        const auto overlaps_view = [&](const auto& alias) {
            if (!view || alias.descriptor == words || !(image_written || alias.written) ||
                VirtualStorageImage::RawBackingDescriptor(alias.descriptor) !=
                    VirtualStorageImage::RawBackingDescriptor(words))
                return false;
            const auto peer = VirtualImageSubresourceView::Describe(
                std::bit_cast<AmdGpu::Image>(alias.descriptor));
            if (!peer)
                return false;
            const V::ImageSubresourceRange a{view->base_mip, view->mip_count,
                                             view->base_layer, view->layer_count};
            const V::ImageSubresourceRange b{peer->base_mip, peer->mip_count,
                                             peer->base_layer, peer->layer_count};
            const bool reinterpretation = V::FlatImageSnapshot::CoherentBytes(words) &&
                ((alias.descriptor[1] ^ words[1]) & (1023u << 20u));
            return a.Overlaps(b) || reinterpretation;
        };
        const bool coherent = std::ranges::any_of(capture.images, overlaps_view);
        if (coherent && depth)
            return false; // Depth comparisons require a distinct representation.
        const bool packed = std::ranges::any_of(compiled.code, [aliased_slots](const auto& inst) {
            return inst.op == V::Op::ImageLoad2D && (inst.imm & V::ImagePacked) &&
                   inst.b < V::ScalarRegisters && (aliased_slots & (1u << (inst.b / 4)));
        });
        auto entry = !image_written && !atomic && !coherent && !packed
                         ? VirtualStorageImage::DescribeReadOnly(words, depth)
                         : std::nullopt;
        if (!entry && !depth)
            entry = VirtualStorageImage::Describe(words, image_written, atomic);
        if (!entry)
            return false;
        const auto& info = entry->desc.info;
        if (!IsMapped(info.guest_address, info.guest_size))
            return false;
        for (const auto& range : merged)
            if (overlap(info.guest_address, info.guest_size, range.address,
                        range.end - range.address))
                return false;
        for (const auto& shifted : shifted_buffers)
            if (overlap(info.guest_address, info.guest_size, shifted.copy_address,
                        shifted.copy_bytes))
                return false;
        const auto existing = std::ranges::find(images, words, &VirtualStorageImage::descriptor);
        for (auto previous = images.begin(); previous != images.end(); ++previous)
            if (previous != existing &&
                overlap(info.guest_address, info.guest_size, previous->desc.info.guest_address,
                        previous->desc.info.guest_size) &&
                !entry->CanSnapshotTogether(*previous))
                return false;
        if (std::ranges::any_of(compiled.code, [&](const auto& inst) {
                return inst.b == sgpr &&
                       (inst.op == V::Op::ImageLoad2D || written) && !entry->Accepts(inst);
            }))
            return false;
        const u32 count = entry->layout.words;
        u32 first;
        if (existing != images.end()) {
            first = existing->first;
        } else {
            const u64 image_bytes = u64{count} * sizeof(u32);
            if (image_bytes > max_buffer_bytes - bytes)
                return false;
            first = static_cast<u32>(bytes / sizeof(u32));
            entry->first = first;
            images.push_back(std::move(*entry));
            bytes += image_bytes;
        }
        std::array<u32, 4> low{}, high{};
        std::copy_n(words.begin(), 4, low.begin());
        std::copy_n(words.begin() + 4, 4, high.begin());
        resources.push_back({{low, first, count, sgpr,
                              written ? V::ResourceKind::ImageWriteLow : V::ResourceKind::ImageLow},
                             0,
                             0});
        resources.back().binding.image_alias = coherent;
        resources.push_back(
            {{high, first, count, sgpr + 4,
              written ? V::ResourceKind::ImageWriteHigh : V::ResourceKind::ImageHigh},
             0,
             0});
        resources.back().binding.image_alias = coherent;
    }
    const std::array<u32, 3> local{cs.num_thread_x.full, cs.num_thread_y.full,
                                   cs.num_thread_z.full};
    const auto layout = Shader::LogicalWaveLayout::Make(local[0], local[1], local[2]);
    if (!layout || layout->invocations > V::WorkgroupState::MaxInvocations ||
        cs.SharedMemSize() % 4) {
        return false;
    }
    const u32 invocations = layout->invocations;
    const auto* gds = compiled.uses_gds ? buffer_cache.GetGdsBuffer() : nullptr;
    if (compiled.uses_gds && !gds)
        return false;
    const u64 gds_offset = bytes;
    const bool atomic_gds = compiled.writes_gds &&
                            std::ranges::all_of(compiled.code, [](const auto& inst) {
                                return !V::IsGdsAccess(inst.op) || (inst.imm & V::GdsAtomic);
                            });
    const bool tracked_gds = compiled.writes_gds && !atomic_gds;
    // A GWS fence needs the dispatch ledger even for one workgroup.
    const bool dispatch_gds = tracked_gds &&
        (compiled.uses_gws || dimensions != std::array<u32, 3>{1, 1, 1});
    const bool synchronized_gds = tracked_gds && (dispatch_gds || invocations > V::Width);
    const auto gds_kind = atomic_gds          ? V::ResourceKind::GdsAtomicSnapshot
                          : dispatch_gds     ? V::ResourceKind::GdsDispatchSnapshot
                          : synchronized_gds ? V::ResourceKind::GdsSynchronizedSnapshot
                          : tracked_gds      ? V::ResourceKind::GdsSnapshotWrite
                                             : V::ResourceKind::GdsSnapshot;
    if (gds) {
        const u64 gds_bytes = gds->SizeBytes();
        if (!gds_bytes || gds_bytes % sizeof(u32) || gds_bytes / sizeof(u32) > V::MaxGdsWords ||
            gds_bytes * V::GdsStorageMultiplier(gds_kind) > max_buffer_bytes - bytes)
            return false;
        const auto gds_allocation = QueueGdsAllocation(
            *this, queue_id, static_cast<u32>(gds_bytes / sizeof(u32)));
        if (!gds_allocation)
            return false;
        resources.push_back(
            {{{(*gds_allocation)[0], (*gds_allocation)[1], 0, 0},
              static_cast<u32>(gds_offset / sizeof(u32)),
              static_cast<u32>(gds_bytes / sizeof(u32)),
              0, gds_kind},
             0,
             0});
        bytes += gds_bytes * V::GdsStorageMultiplier(gds_kind);
    }
    const u64 gws_offset = bytes;
    std::vector<u32> gws_initial;
    std::vector<u32> committed_gws;
    std::vector<u32> committed_gws_ledger;
    VirtualGwsQueueState* gws_queue_state = nullptr;
    u64 gws_touched_mask{};
    if (compiled.uses_gws) {
        if (queue_id >= virtual_gws_queues.size())
            return false;
        gws_queue_state = &virtual_gws_queues[queue_id];
        u32 groups = 1;
        for (u32 dimension : dimensions) {
            if (!dimension || dimension > V::GwsMaxGroups / groups)
                return false;
            groups *= dimension;
        }
        const auto partition = QueueGwsPartition(*this, queue_id, compiled.uses_gws);
        if (!partition)
            return false;
        gws_touched_mask = GwsResourceMask(*partition);
        const u32 waves = G::WaveCount(invocations);
        gws_initial = V::MakeGwsStorage(groups, waves, *partition);
        if (gws_initial.empty() ||
            !V::ImportGwsPersistentState(virtual_gws_persistent_state, gws_initial))
            return false;
        const u64 gws_bytes = u64{gws_initial.size()} * sizeof(u32);
        if (gws_initial.empty() || bytes > max_buffer_bytes || gws_bytes > max_buffer_bytes - bytes)
            return false;
        resources.push_back({{{}, static_cast<u32>(gws_offset / sizeof(u32)),
                              static_cast<u32>(gws_initial.size()), 0, V::ResourceKind::GwsSnapshot},
                             0, 0});
        bytes += gws_bytes;
    }
    std::vector<u32> sampler_border_table;
    const u64 border_offset = bytes;
    if (UsesSampling(compiled.code)) {
        const VAddr address = liverpool->regs.ta_bc_base.Address();
        const u64 size = SamplerBorderTableBytes();
        if (size && bytes <= max_buffer_bytes && size <= max_buffer_bytes - bytes &&
            resources.size() < G::MaxRawBuffers &&
            std::ranges::none_of(merged, [&](const auto& range) {
                return range.written && overlap(address, size, range.address,
                                                range.end - range.address);
            }) &&
            std::ranges::none_of(images, [&](const auto& image) {
                return overlap(address, size, image.desc.info.guest_address,
                               image.desc.info.guest_size);
            })) {
            sampler_border_table.resize(size / sizeof(u32));
            if (ReadVirtualShaderMemory(address, sampler_border_table)) {
                resources.push_back({{{}, static_cast<u32>(border_offset / sizeof(u32)),
                                      static_cast<u32>(sampler_border_table.size()), 0,
                                      V::ResourceKind::SamplerBorderTable}, 0, 0});
                bytes += size;
            } else {
                sampler_border_table.clear();
            }
        }
    }
    if (bytes > max_buffer_bytes)
        return false;
    const u32 lds_words = cs.SharedMemSize() / 4;
    const u32 group_words = G::GroupWords(invocations, lds_words);
    const auto& code_words = virtual_compute_code->packed;
    if (!group_words || code_words.empty()) {
        return false;
    }
    // The memory ceiling now bounds a batch rather than the guest dispatch.
    const auto batches =
        V::PlanComputeBatches(dimensions, group_words, static_cast<u32>(resources.size()), bytes,
                              std::min<u64>(64 * 1024 * 1024, limits.maxStorageBufferRange));
    if (!batches || code_words.size() * sizeof(u32) > limits.maxStorageBufferRange) {
        return false;
    }
    const u32 group_count = batches->groups;
    if (compiled.uses_ordered_gds && !OrderedGdsStageMatches(compiled, 0)) {
        LOG_DEBUG(Render_Vulkan,
                  "Virtual compute shader {:#x}: ordered GDS stage does not match compute",
                  virtual_compute_code->hash);
        return false;
    }
    const u32 batch_capacity = batches->capacity;
    const u64 resource_offset = batches->resource_offset;
    const u64 state_bytes = batches->state_bytes;
    const u64 total_group_words = u64{group_words} * batch_capacity;

    // A loop may need multiple bounded GPU dispatches. The same private
    // state is resumed without repeating any guest memory operation.
    constexpr u32 slice_steps = 2048;
    constexpr u32 max_loop_slices = 32;
    bool has_backedge = false;
    for (u32 pc = 0; pc < compiled.code.size(); ++pc) {
        const auto& inst = compiled.code[pc];
        if (V::HasBranchTarget(inst.op))
            has_backedge |= inst.imm <= pc;
        has_backedge |= V::HasDynamicBranch(inst.op);
        if (synchronized_gds && inst.op == V::Op::Barrier && inst.imm != V::BarrierDrainsGds)
            return false;
    }
    const u32 acyclic_steps = static_cast<u32>(compiled.code.size()) * G::WaveCount(invocations);
    const u32 slices = (has_backedge || compiled.uses_gws) ? max_loop_slices
                                    : std::max(1u, (acyclic_steps + slice_steps - 1) / slice_steps);
    // Explicit latency policy, not a guest architectural limitation.
    if (u64{group_count} * slices > dispatch_budget) {
        return false;
    }
    const bool blocking_gws = HasSuspendingGws(compiled);
    // Ordered GDS needs complete workgroups in creation order. Immediate GWS
    // updates do not suspend and can use that same schedule. Acquire/barrier
    // can wait for peer workgroups, so the mixed case remains interleaved and
    // is rejected below rather than deadlocking a serialized dispatch.
    const bool ordered_serial = compiled.uses_ordered_gds &&
                                (!compiled.uses_gws || !blocking_gws);
    auto replay_schedule = V::ComputeReplaySchedule::Create(
        *batches, slices, has_backedge, V::ComputeReplaySchedule::MaxCheckpointBytes,
        compiled.uses_gws, ordered_serial);
    if (!replay_schedule)
        return false;
    // Ordered GDS forces creation-order workgroups even when the shader has
    // backedges. Suspending GWS requires peer progress and therefore stays on
    // the interleaved path, which is rejected for ordered multi-group GDS.
    if (compiled.uses_ordered_gds && group_count > 1 && replay_schedule->Interleaved()) {
        LOG_DEBUG(Render_Vulkan,
                  "Virtual compute shader {:#x}: ordered GDS cannot use interleaved workgroups",
                  virtual_compute_code->hash);
        return false;
    }
    const auto fill_batch = [&](u8* mapped, u32 first) {
        for (u32 index = 0; index < batches->Count(first); ++index) {
            const u32 absolute = first + index;
            const u32 xy = absolute / dimensions[0];
            const std::array<u32, 3> group_id{absolute % dimensions[0], xy % dimensions[1],
                                              xy / dimensions[1]};
            auto group =
                V::PrepareCompute({local, group_id, cs.settings.tgid_enable, cs.SharedMemSize(),
                                  user_data, V::LdsMode::GuestWorkgroup});
            if (!group) {
                return false;
            }
            const auto packed = G::PackWorkgroup(invocations, *group, V::Status::Advanced);
            if (packed.size() != group_words) {
                return false;
            }
            std::memcpy(mapped + u64{index} * group_words * sizeof(u32), packed.data(),
                        u64{group_words} * sizeof(u32));
        }
        return true;
    };
    if (!virtual_compute) {
        auto kernel = std::make_unique<VirtualWaveReference>();
        auto result = kernel->Initialize(static_cast<VkDevice>(instance.GetDevice()),
                                         VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr,
                                         static_cast<VkPhysicalDeviceLimits>(limits),
                                         VIRTUAL_WAVE_COOPERATIVE_COMP, true);
        if (result != VK_SUCCESS) {
            kernel = std::make_unique<VirtualWaveReference>();
            result = kernel->Initialize(static_cast<VkDevice>(instance.GetDevice()),
                                        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr,
                                        static_cast<VkPhysicalDeviceLimits>(limits),
                                        VIRTUAL_WAVE_REFERENCE_COMP);
        }
        if (result != VK_SUCCESS) {
            LOG_WARNING(Render_Vulkan, "Virtual compute pipeline creation failed: {}", int(result));
            return false;
        }
        virtual_compute = std::move(kernel);
    }
    auto& pool = runtime.GetStagingPool();
    GraphicsStaging program_storage{
        pool,
        pool.Request(code_words.size() * sizeof(u32), VideoCore::MemoryType::HostUncached, 4, true)};
    GraphicsStaging state_storage{
        pool, pool.Request(state_bytes, VideoCore::MemoryType::HostCached, 4, true)};
    const auto& program = program_storage.ref;
    const auto& state = state_storage.ref;
    if (!program.mapped || !state.mapped) {
        return false;
    }
    std::memcpy(program.mapped, code_words.data(), program.size);
    if (!fill_batch(state.mapped, 0)) {
        return false;
    }
    if (compiled.uses_gws)
        std::memcpy(state.mapped + resource_offset + gws_offset, gws_initial.data(),
                    gws_initial.size() * sizeof(u32));
    if (!sampler_border_table.empty()) {
        std::memcpy(state.mapped + resource_offset + border_offset,
                    sampler_border_table.data(), std::span{sampler_border_table}.size_bytes());
    }
    if (synchronized_gds) {
        auto* access_state = state.mapped + resource_offset + gds_offset + gds->SizeBytes();
        std::memset(access_state, 0, gds->SizeBytes() * (V::GdsStorageMultiplier(gds_kind) - 1));
    }
    for (u32 index = 0; index < resources.size(); ++index) {
        const auto binding = resources[index].binding.Pack();
        std::memcpy(state.mapped + (total_group_words + index * G::RawBufferHeader) * sizeof(u32),
                    binding.data(), sizeof(binding));
    }
    for (auto& entry : images) {
        if (!IsMapped(entry.desc.info.guest_address, entry.desc.info.guest_size))
            return false;
        entry.id = texture_cache.FindImage(entry.desc, entry.ExactCacheFormat());
        if (!entry.id)
            return false;
        texture_cache.UpdateImage(entry.id);
    }
    for (const auto& [_, snapshot] : fmask_images) {
        const auto& info = snapshot.image.tiling;
        if (std::ranges::any_of(images, [&](const VirtualStorageImage& image) {
                return overlap(info.guest_address, info.guest_size, image.desc.info.guest_address,
                               image.desc.info.guest_size);
            }))
            return false;
        std::vector<u32> raw(info.guest_size / sizeof(u32));
        auto* dest = reinterpret_cast<u32*>(state.mapped + resource_offset) + snapshot.first;
        bool known_clear = true;
        for (u32 layer = 0; layer < snapshot.image.layout.slices; ++layer) {
            known_clear &= texture_cache.IsMetaCleared(
                info.guest_address, snapshot.image.base_layer + layer);
        }
        if (known_clear) {
            if (!snapshot.image.PackKnownClear({dest, snapshot.image.layout.words}))
                return false;
            continue;
        }
        if (!ReadVirtualShaderMemory(info.guest_address, raw, &info))
            return false;
        const std::span<const u8> texels{reinterpret_cast<const u8*>(raw.data()),
                                         info.guest_size};
        if (!snapshot.image.Pack(texels, {dest, snapshot.image.layout.words}))
            return false;
    }
    // Aliased view admission assumes one physical Vulkan backing. Check
    // that the cache agrees before downloading any of the private snapshots.
    for (std::size_t i = 0; i < images.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const auto& a = images[i];
            const auto& b = images[j];
            const auto& ai = a.desc.info;
            const auto& bi = b.desc.info;
            if (overlap(ai.guest_address, ai.guest_size, bi.guest_address, bi.guest_size) &&
                (a.id != b.id || !a.CanSnapshotTogether(b) ||
                 !VirtualStorageImage::SamePhysicalLayout(ai, texture_cache.GetImage(a.id).info,
                                                          a.CanReinterpret())))
                return false;
        }
    }
    for (const auto& entry : images) {
        auto& image = texture_cache.GetImage(entry.id);
        if (!entry.Matches(image))
            return false;
        GraphicsStaging read{
            pool, pool.Request(entry.TransferBytes(), VideoCore::MemoryType::HostCached, 16, true)};
        if (!read.ref.mapped)
            return false;
        const auto copies = entry.Copies(read.ref.offset);
        runtime.DownloadImage(&image, read.ref.buffer, copies);
        const vk::MemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                                         .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                         .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                         .dstAccessMask = vk::AccessFlagBits2::eHostRead};
        scheduler.CommandBuffer().pipelineBarrier2(
            {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
        scheduler.Finish();
        read.ref.Invalidate();
        auto* dest = reinterpret_cast<u32*>(state.mapped + resource_offset) + entry.first;
        if (!entry.Pack({dest, entry.layout.words}, read.ref.mapped))
            return false;
    }
    // Validate the full shared initial contents, not only the texels a
    // particular instruction happens to touch. The dispatch must never
    // reconcile two different cache snapshots of the same physical image.
    const auto image_alias = [&](const VirtualStorageImage& image) {
        return std::ranges::any_of(resources, [&](const auto& resource) {
            return resource.binding.image_alias && resource.binding.first == image.first;
        });
    };
    const auto image_words = [&](const VirtualStorageImage& image) {
        const auto* data = reinterpret_cast<const u32*>(state.mapped + resource_offset);
        return std::span<const u32>{data + image.first, image.layout.words};
    };
    const auto validate_image_aliases = [&] {
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto& a = images[i];
            if (!image_alias(a))
                continue;
            const auto aw = image_words(a);
            const auto av = V::FlatImageSnapshot::FromDescriptor(a.descriptor, aw);
            if (!av)
                return false;
            for (std::size_t j = 0; j < i; ++j) {
                const auto& b = images[j];
                if (!image_alias(b) || !a.CanShareRawBacking(b))
                    continue;
                const auto bw = image_words(b);
                const auto bv = V::FlatImageSnapshot::FromDescriptor(b.descriptor, bw);
                const auto transfer = V::CoherentImageTransfer::Describe(a.descriptor[1], b.descriptor[1]);
                if (!bv || !transfer || !av->VisitOverlap(*bv, [&](auto lhs, auto rhs) {
                        return transfer->Equal(aw.subspan(lhs.first, lhs.count),
                                               bw.subspan(rhs.first, rhs.count));
                    }))
                    return false;
            }
        }
        return true;
    };
    if (!validate_image_aliases())
        return false;
    for (const auto& shifted : shifted_buffers) {
        const auto& resource = resources[shifted.resource];
        std::vector<u32> copy(shifted.copy_bytes / sizeof(u32));
        scheduler.EndRendering();
        if (!ReadVirtualShaderMemory(shifted.copy_address, copy))
            return false;
        auto* dest = state.mapped + resource_offset + u64{resource.binding.first} * sizeof(u32);
        const u64 prefix = resource.address - shifted.copy_address;
        std::memcpy(dest, reinterpret_cast<const u8*>(copy.data()) + prefix, shifted.logical_bytes);
        std::memset(dest + shifted.logical_bytes, 0, resource.size - shifted.logical_bytes);
    }
    program.Flush();
    state.Flush();
    if (!virtual_compute->BindBuffers(
            {static_cast<VkBuffer>(program.buffer->Handle()), program.offset, program.size},
            {static_cast<VkBuffer>(state.buffer->Handle()), state.offset, state.size})) {
        return false;
    }
    // Snapshot the current GPU-visible buffer into private storage. No guest
    // buffer is marked written or modified until the VM has halted successfully.
    for (const auto& range : merged) {
        if (!IsMapped(range.address, range.end - range.address))
            return false;
    }
    for (const auto& range : merged) {
        const auto size = range.end - range.address;
        const auto [src, src_offset] =
            buffer_cache.ObtainBuffer(range.address, static_cast<u32>(size),
                                      VideoCore::ObtainBufferFlags::IgnoreStreamBuffer);
        const vk::BufferCopy upload{.srcOffset = src_offset,
                                    .dstOffset = state.offset + resource_offset + range.offset,
                                    .size = size};
        runtime.CopyBuffer(src, state.buffer, std::span{&upload, 1});
    }
    if (gds) {
        const vk::BufferCopy read_gds{.srcOffset = 0,
                                     .dstOffset = state.offset + resource_offset + gds_offset,
                                     .size = gds->SizeBytes()};
        runtime.CopyBuffer(gds, state.buffer, std::span{&read_gds, 1});
    }
    runtime.FlushBarriers();
    scheduler.EndRendering();
    const vk::MemoryBarrier2 input{
        .srcStageMask = vk::PipelineStageFlagBits2::eHost | vk::PipelineStageFlagBits2::eCopy |
                        vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eHostWrite | vk::AccessFlagBits2::eTransferWrite |
                         vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
    const vk::DependencyInfo input_dep{.memoryBarrierCount = 1, .pMemoryBarriers = &input};
    const vk::MemoryBarrier2 between{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                                                      vk::AccessFlagBits2::eShaderWrite};
    const vk::DependencyInfo between_dep{.memoryBarrierCount = 1, .pMemoryBarriers = &between};
    const vk::MemoryBarrier2 output{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                    .dstAccessMask = vk::AccessFlagBits2::eHostRead};
    const vk::DependencyInfo output_dep{.memoryBarrierCount = 1, .pMemoryBarriers = &output};
    G::Dispatch dispatch{G::AbiVersion,
                         batch_capacity,
                         invocations,
                         lds_words,
                         static_cast<u32>(compiled.code.size()),
                         slice_steps,
                         static_cast<u32>(bytes / 4),
                         0,
                         static_cast<u32>(resources.size()),
                         0,
                         1};
    const auto batch_words = [&](V::ComputeReplaySchedule::Batch batch) {
        return std::span{reinterpret_cast<u32*>(state.mapped),
                         std::size_t{batch.count} * group_words};
    };
    const auto run_batch = [&](V::ComputeReplaySchedule::Batch batch, u32 round) {
        if (!replay_schedule->BatchLive(batch))
            return true;
        // For a resident dispatch, the GPU state remains in place across
        // rounds. For a spilled dispatch, reload only group state; the
        // shared backing and dispatch-wide GDS access ledger stay intact.
        const bool first_round = round == 0;
        if (first_round && batch.first != 0) {
            if (!fill_batch(state.mapped, batch.first))
                return false;
            state.buffer->Flush(state.offset, batch_words(batch).size_bytes());
        } else if (!first_round && replay_schedule->Spilled()) {
            if (!replay_schedule->Restore(batch, batch_words(batch)))
                return false;
            state.buffer->Flush(state.offset, batch_words(batch).size_bytes());
        }
        const auto cmdbuf = scheduler.CommandBuffer();
        cmdbuf.pipelineBarrier2(input_dep);
        std::vector<u32> issued;
        issued.reserve(batch.count);
        bool recorded = false;
        for (u32 index = 0; index < batch.count; ++index) {
            const u32 absolute = batch.first + index;
            if (!replay_schedule->Live(absolute))
                continue;
            // DS_ORDERED_COUNT relies on the guest creation order. Resource
            // backed Virtual Wave records one workgroup per dispatch, so the
            // barrier below makes the order explicit before the next group.
            dispatch.serial_group = index;
            dispatch.gds_group = (dispatch_gds || compiled.uses_gws) ? absolute + 1 : 0;
            // Acyclic programs can execute their complete bounded slice
            // sequence at once. Polling programs yield to other groups.
            const u32 count = replay_schedule->Interleaved() ? 1u : slices;
            for (u32 slice = 0; slice < count; ++slice) {
                if (!dispatch_budget || !replay_schedule->Issue(absolute)) {
                    scheduler.Finish();
                    return false;
                }
                if (recorded)
                    cmdbuf.pipelineBarrier2(between_dep);
                if (!virtual_compute->Record(static_cast<VkCommandBuffer>(cmdbuf), dispatch)) {
                    scheduler.Finish();
                    return false;
                }
                recorded = true;
                --dispatch_budget;
            }
            issued.push_back(index);
        }
        if (!recorded)
            return true;
        runtime.AccessBuffer(state.buffer, state.offset, state.size,
                             vk::PipelineStageFlagBits2::eComputeShader,
                             vk::AccessFlagBits2::eShaderWrite);
        cmdbuf.pipelineBarrier2(output_dep);
        scheduler.Finish();
        state.Invalidate();
        bool failed = false;
        const auto words = batch_words(batch);
        for (u32 index : issued) {
            const u32 absolute = batch.first + index;
            const auto group = words.subspan(std::size_t{index} * group_words, group_words);
            if (!replay_schedule->Observe(absolute, group[0]))
                return false;
            if (!replay_schedule->Failed(absolute) && !replay_schedule->Exhausted(absolute))
                continue;
            failed = true;
            if (group[0] == static_cast<u32>(V::Status::ResourceUnavailable)) {
                const auto fault = G::ResourceFaultWave(group, invocations);
                capture_changed |= V::CaptureResourceFault(
                    capture, compiled.code, fault, [this](VAddr address, std::span<u32> words) {
                        return ReadVirtualShaderMemory(address, words);
                    });
            } else {
                LOG_DEBUG(Render_Vulkan, "Virtual compute shader {:#x}: group {} status {}",
                          virtual_compute_code->hash, absolute, group[0]);
            }
        }
        if (failed)
            return false;
        if (replay_schedule->Spilled() && !replay_schedule->Save(batch, words))
            return false;
        return true;
    };
    const u32 rounds = replay_schedule->Interleaved() ? slices : 1u;
    for (u32 round = 0; round < rounds && !replay_schedule->Done(); ++round) {
        for (u32 first = 0; first < group_count;) {
            const auto batch = replay_schedule->GetBatch(first);
            if (!batch.count || !run_batch(batch, round))
                return false;
            first += batch.count;
        }
    }
    if (!replay_schedule->Done() || !validate_image_aliases())
        return false;
    if (compiled.uses_gws) {
        const auto* sync = reinterpret_cast<const u32*>(state.mapped + resource_offset + gws_offset);
        if (!V::GwsQuiescent({sync, gws_initial.size()}))
            return false;
        committed_gws.assign(sync, sync + gws_initial.size());
        committed_gws_ledger.assign(virtual_gws_persistent_state.begin(),
                                    virtual_gws_persistent_state.end());
        if (!V::ExportGwsPersistentState(committed_gws, committed_gws_ledger))
            return false;
    }
    for (std::size_t i = 0; i < capture.memory.size(); ++i) {
        const auto& memory = capture.memory[i];
        const auto& binding = resources[scalar_bindings_first + i].binding;
        if (std::memcmp(state.mapped + resource_offset + u64{binding.first} * sizeof(u32),
                        memory.words.data(), std::span{memory.words}.size_bytes()) != 0)
            return false;
    }
    // Validate and allocate every image writeback before committing any
    // raw buffer or image. A failed VM never modifies guest storage.
    std::vector<std::unique_ptr<GraphicsStaging>> image_uploads(images.size());
    for (u32 i = 0; i < images.size(); ++i) {
        const auto& entry = images[i];
        if (!entry.Matches(texture_cache.GetImage(entry.id)))
            return false;
        const auto* src = reinterpret_cast<const u32*>(state.mapped + resource_offset) + entry.first;
        const std::span snapshot{src, entry.layout.words};
        if (!entry.MatchesHeader(snapshot))
            return false;
        if (!entry.written)
            continue;
        image_uploads[i].reset(new GraphicsStaging{
            pool, pool.Request(entry.TransferBytes(), VideoCore::MemoryType::HostUncached, 16, true)});
        const auto& upload = image_uploads[i]->ref;
        if (!upload.mapped || !entry.Unpack(snapshot, upload.mapped))
            return false;
        upload.Flush();
    }
    for (const auto& range : merged) {
        if (!range.written)
            continue;
        const auto size = range.end - range.address;
        const auto [dst, dst_offset] = buffer_cache.ObtainBuffer(
            range.address, static_cast<u32>(size), VideoCore::ObtainBufferFlags::IsWritten);
        const vk::BufferCopy download{.srcOffset = state.offset + resource_offset + range.offset,
                                      .dstOffset = dst_offset,
                                      .size = size};
        runtime.CopyBuffer(state.buffer, dst, std::span{&download, 1});
        texture_cache.InvalidateMemoryFromGPU(range.address, size);
    }
    if (compiled.writes_gds) {
        const vk::BufferCopy write_gds{.srcOffset = state.offset + resource_offset + gds_offset,
                                      .dstOffset = 0,
                                      .size = gds->SizeBytes()};
        runtime.CopyBuffer(state.buffer, gds, std::span{&write_gds, 1});
        // EVENT_WRITE_EOS can read the mapped GDS backing after waiting for this submission.
        const vk::MemoryBarrier2 host_gds{.srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                                         .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                         .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                                         .dstAccessMask = vk::AccessFlagBits2::eHostRead};
        scheduler.CommandBuffer().pipelineBarrier2(
            {.memoryBarrierCount = 1, .pMemoryBarriers = &host_gds});
    }
    for (u32 i = 0; i < images.size(); ++i) {
        if (!image_uploads[i])
            continue;
        auto& entry = images[i];
        (void)texture_cache.FindTexture(entry.id, entry.desc);
        auto& image = texture_cache.GetImage(entry.id);
        const auto& upload = image_uploads[i]->ref;
        const auto copies = entry.Copies(upload.offset);
        runtime.UploadImage(&image, upload.buffer, copies);
        image.InvalidateSubrects();
    }
    if (compiled.uses_gws) {
        std::ranges::copy(committed_gws_ledger, virtual_gws_persistent_state.begin());
        gws_queue_state->gws_resources_touched |= gws_touched_mask;
    }
    DebugState.IncDispatch();
    LOG_DEBUG(Render_Vulkan, "Virtual Wave64 compute executed shader {:#x}", virtual_compute_code->hash);
    return true;
}

void Rasterizer::DispatchDirect(u32 queue_id) {
    RENDERER_TRACE;

    FlushPeriodically();
    scheduler.PopPendingOperations();

    bool virtual_execution_required{};
    if (TryVirtualCompute(0, false, queue_id, &virtual_execution_required)) {
        return;
    }
    if (virtual_execution_required) {
        LOG_ERROR(Render_Vulkan,
                  "Required virtual Wave64 compute execution was rejected; native dispatch skipped");
        return;
    }
    const auto& cs_program = liverpool->GetCsRegs();
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (!pipeline) {
        TryVirtualCompute(0, true, queue_id);
        return;
    }

    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    if (ExecuteShaderHLE(cs, liverpool->regs, cs_program, *this)) {
        return;
    }

    if (!BindResources(pipeline)) {
        // A compiled native shader is not sufficient when its descriptors
        // cannot be bound.  Retry through the virtual Wave64 executor before
        // abandoning the dispatch.
        TryVirtualCompute(0, true, queue_id);
        return;
    }

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    pipeline->BindResources(set_writes, push_data);

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->Handle());
    cmdbuf.dispatch(cs_program.dim_x, cs_program.dim_y, cs_program.dim_z);
    DebugState.IncDispatch();

    ResetBindings(true);
}

void Rasterizer::DispatchIndirect(VAddr address, u32 offset, u32 size, u32 queue_id) {
    RENDERER_TRACE;

    FlushPeriodically();
    scheduler.PopPendingOperations();

    const bool valid_address = address != 0 &&
                               address <= std::numeric_limits<VAddr>::max() - offset &&
                               (address + offset) != 0;
    if (size != 3 * sizeof(u32) || !valid_address) {
        return;
    }
    const VAddr indirect_address = address + offset;
    if (MappedSize(indirect_address, size) < size) {
        TryVirtualCompute(indirect_address, true, queue_id);
        return;
    }
    bool virtual_execution_required{};
    if (TryVirtualCompute(indirect_address, false, queue_id, &virtual_execution_required)) {
        return;
    }
    if (virtual_execution_required) {
        LOG_ERROR(Render_Vulkan,
                  "Required virtual Wave64 indirect compute execution was rejected; native dispatch skipped");
        return;
    }
    const auto& cs_program = liverpool->GetCsRegs();
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (!pipeline) {
        TryVirtualCompute(indirect_address, true, queue_id);
        return;
    }

    if (!BindResources(pipeline)) {
        // The indirect argument contract is already validated above, so let
        // the virtual executor handle a native descriptor rejection.
        TryVirtualCompute(indirect_address, true, queue_id);
        return;
    }

    const auto [buffer, base] = buffer_cache.ObtainBuffer(indirect_address, size);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, size);
    bound_buffers.emplace_back(buffer, base, size, vk::AccessFlagBits2::eIndirectCommandRead);

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    pipeline->BindResources(set_writes, push_data);

    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->Handle());
    cmdbuf.dispatchIndirect(buffer->Handle(), base);
    DebugState.IncDispatch();

    ResetBindings(true);
}

void Rasterizer::ResetVirtualGwsQueue(u32 queue_id) {
    std::lock_guard gws_lock{virtual_gws_mutex};
    if (queue_id >= virtual_gws_queues.size())
        return;
    u64 releasable = virtual_gws_queues[queue_id].gws_resources_touched;
    for (u32 other = 0; other < virtual_gws_queues.size(); ++other) {
        if (other != queue_id)
            releasable &= ~virtual_gws_queues[other].gws_resources_touched;
    }
    for (u32 resource = 0; resource < Shader::Virtual::GwsMaxResources; ++resource) {
        if (!(releasable & (u64{1} << resource)))
            continue;
        virtual_gws_persistent_state[resource * 2] = 0;
        virtual_gws_persistent_state[resource * 2 + 1] = 0;
    }
    virtual_gws_queues[queue_id] = {};
}

bool Rasterizer::ResolveVirtualGdsAllocation(u32 queue_id, u32& base_words, u32& size_words,
                                             bool& register_state_seen) const {
    std::lock_guard gws_lock{virtual_gws_mutex};
    base_words = 0;
    size_words = 0;
    register_state_seen = false;
    if (queue_id >= virtual_gws_queues.size())
        return false;
    const auto& state = virtual_gws_queues[queue_id];
    constexpr u64 gds_registers = (u64{1} << 32) - 1;
    register_state_seen = (state.gds_switch_registers_seen & gds_registers) != 0;
    if (!register_state_seen)
        return true;
    if (state.active_vmid >= 16)
        return false;
    const u32 base_index = 2 * state.active_vmid;
    const u32 size_index = base_index + 1;
    const u64 base_bit = u64{1} << base_index;
    const u64 size_bit = u64{1} << size_index;
    const bool base_seen = (state.gds_switch_registers_seen & base_bit) != 0;
    const bool size_seen = (state.gds_switch_registers_seen & size_bit) != 0;
    if (!base_seen || !size_seen)
        return false;
    base_words = state.gds_switch_registers[base_index];
    size_words = state.gds_switch_registers[size_index];
    if (!size_words)
        return false;
    return true;
}

bool Rasterizer::RecordVirtualGdsSwitchRegister(u32 queue_id, u32 register_address, u32 value) {
    std::lock_guard gws_lock{virtual_gws_mutex};
    if (queue_id >= virtual_gws_queues.size() || register_address < 0x3300u ||
        register_address > 0x333fu)
        return false;
    const u32 offset = register_address - 0x3300u;
    const u32 allowed_bits = offset < 32 ? ((offset & 1u) ? 0x0001ffffu : 0x0000ffffu)
                             : offset < 48 ? 0x007f003fu
                                           : 0x0000ffffu;
    if (value & ~allowed_bits)
        return false;
    auto& state = virtual_gws_queues[queue_id];
    state.gds_switch_registers[offset] = value;
    state.gds_switch_registers_seen |= u64{1} << offset;
    if (offset < 32) {
        state.active_vmid = offset / 2;
    } else if (offset < 48) {
        state.active_vmid = offset - 32;
    } else {
        state.active_vmid = offset - 48;
    }
    return true;
}

bool Rasterizer::ResolveVirtualGwsAllocation(u32 queue_id, u32& base, u32& count,
                                             bool& register_state_seen) const {
    std::lock_guard gws_lock{virtual_gws_mutex};
    base = 0;
    count = 0;
    register_state_seen = false;
    if (queue_id >= virtual_gws_queues.size())
        return false;
    const auto& state = virtual_gws_queues[queue_id];
    constexpr u64 gws_registers = ((u64{1} << 16) - 1) << 32;
    register_state_seen = (state.gds_switch_registers_seen & gws_registers) != 0;
    if (!register_state_seen)
        return true;
    if (state.active_vmid >= 16)
        return false;
    const u32 register_index = 32 + state.active_vmid;
    if (!(state.gds_switch_registers_seen & (u64{1} << register_index)))
        return false;
    const u32 raw = state.gds_switch_registers[register_index];
    if (raw & ~0x007f003fu)
        return false;
    base = raw & 0x3fu;
    count = (raw >> 16) & 0x7fu;
    const Shader::Virtual::GwsPartition partition{base, count};
    return count && count <= 64 - base && partition.Valid();
}

void Rasterizer::FlushPeriodically() {
    if (submit_draw_interval == 0) {
        return;
    }
    if (const u64 tick = scheduler.CurrentTick(); tick != last_submit_tick) {
        last_submit_tick = tick;
        draws_since_submit = 0;
    }
    if (++draws_since_submit >= submit_draw_interval) {
        scheduler.Flush();
    }
}

u64 Rasterizer::Flush() {
    const u64 current_tick = scheduler.CurrentTick();
    SubmitInfo info{};
    scheduler.Flush(info);
    return current_tick;
}

void Rasterizer::Finish() {
    scheduler.Finish();
}

void Rasterizer::OnSubmit() {
    buffer_cache.TickFrame();
    texture_cache.ProcessDownloadImages();
    texture_cache.RunGarbageCollector();
    runtime.TickFrame();
}

void Rasterizer::OnFence() {
    texture_cache.ProcessDownloadImages();
}

bool Rasterizer::BindResources(const Pipeline* pipeline) {
    const auto reject_native = [&] {
        // Resource discovery can have populated bindings for earlier stages
        // before a later stage is rejected. Clear those observations before
        // the caller enters virtual replay; otherwise the next draw can see
        // stale image state or pending buffer accesses from this failed bind.
        ResetBindings(pipeline->IsCompute());
        return false;
    };
    if (IsComputeImageCopy(pipeline) || IsComputeMetaClear(pipeline) ||
        IsComputeImageClear(pipeline)) {
        return reject_native();
    }

    set_write_index = 0;
    set_writes.clear();
    buffer_infos.clear();
    image_infos.clear();
    stage_image_writes.clear();

    bool uses_dma = false;
    u32 num_images = 0;

    // Bind resource buffers and textures.
    Shader::Backend::Bindings binding{};
    push_data = MakeUserData(liverpool->regs);
    for (const auto* stage : pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        for (const auto& desc : stage->buffers) {
            if (desc.IsSpecial()) {
                continue;
            }
            const auto sharp = desc.GetSharp(*stage);
            const u64 required_size = sharp.GetSize();
            const u64 mapped_size = sharp.base_address != 0
                                        ? MappedSize(sharp.base_address, required_size)
                                        : 0;
            if (sharp.base_address == 0 || required_size == 0 || mapped_size < required_size) {
                LOG_ERROR(Render_Vulkan,
                          "Rejecting native buffer descriptor address={:#x}, size={}, mapped={}",
                          sharp.base_address, required_size, mapped_size);
                return reject_native();
            }
        }
        set_writes.resize(set_writes.size() + stage->buffers.size() + stage->images.size() +
                          stage->samplers.size());
        BindBuffers(*stage, binding, push_data);
        if (!PrepareTextures(*stage, binding, num_images)) {
            return reject_native();
        }
        uses_dma |= stage->uses_dma;
    }
    BindTextures(num_images);

    if (uses_dma) {
        buffer_cache.SynchronizeDmaBuffers();
    }

    return true;
}

bool Rasterizer::BindVertexBuffers(const GraphicsPipeline* pipeline) {
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    const auto& regs = liverpool->regs;
    VertexInputs<vk::VertexInputAttributeDescription2EXT> attributes;
    VertexInputs<vk::VertexInputBindingDescription2EXT> bindings;
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT> divisors;
    VertexInputs<AmdGpu::Buffer> guest_buffers;
    pipeline->GetVertexInputs(attributes, bindings, divisors, guest_buffers,
                              regs.vgt_instance_step_rate_0, regs.vgt_instance_step_rate_1);

    for (const auto& buffer : guest_buffers) {
        const u64 required_size = buffer.GetSize();
        const u64 mapped_size = buffer.base_address != 0
                                    ? MappedSize(buffer.base_address, required_size)
                                    : 0;
        if (!buffer.Valid() || buffer.base_address == 0 || required_size == 0 ||
            mapped_size < required_size) {
            LOG_ERROR(Render_Vulkan,
                      "Rejecting native vertex descriptor address={:#x}, size={}, mapped={}",
                      buffer.base_address, required_size, mapped_size);
            return false;
        }
    }

    if (instance.IsVertexInputDynamicState()) {
        // Update current vertex inputs.
        const auto cmdbuf = scheduler.CommandBuffer();
        cmdbuf.setVertexInputEXT(bindings, attributes);
    }

    if (bindings.empty()) {
        // If there are no bindings, there is nothing further to do.
        return true;
    }

    struct BufferRange {
        VAddr base_address;
        VAddr end_address;
        const VideoCore::Buffer* buffer;
        u64 offset;

        [[nodiscard]] size_t GetSize() const {
            return end_address - base_address;
        }
    };

    // Build list of ranges covering the requested buffers
    VertexInputs<BufferRange> ranges{};
    for (const auto& buffer : guest_buffers) {
        const u64 mapped_size =
            buffer.base_address != 0 ? MappedSize(buffer.base_address, buffer.GetSize()) : 0;
        if (mapped_size != 0) {
            ranges.emplace_back(buffer.base_address, buffer.base_address + mapped_size);
        }
    }

    // Merge connecting ranges together
    VertexInputs<BufferRange> ranges_merged{};
    if (!ranges.empty()) {
        std::ranges::sort(ranges, [](const BufferRange& lhv, const BufferRange& rhv) {
            return lhv.base_address < rhv.base_address;
        });
        ranges_merged.emplace_back(ranges[0]);
        for (auto range : ranges) {
            auto& prev_range = ranges_merged.back();
            if (prev_range.end_address < range.base_address) {
                ranges_merged.emplace_back(range);
            } else {
                prev_range.end_address = std::max(prev_range.end_address, range.end_address);
            }
        }
    }

    // Map buffers for merged ranges
    for (auto& range : ranges_merged) {
        const u64 size = range.GetSize();
        std::tie(range.buffer, range.offset) = buffer_cache.ObtainBuffer(range.base_address, size);
        needs_barrier |= runtime.IsBufferAccessed(range.buffer, range.offset, size);
        bound_buffers.emplace_back(range.buffer, range.offset, size,
                                   vk::AccessFlagBits2::eVertexAttributeRead);
    }

    // Bind vertex buffers
    VertexInputs<vk::Buffer> host_buffers;
    VertexInputs<vk::DeviceSize> host_offsets;
    VertexInputs<vk::DeviceSize> host_sizes;
    VertexInputs<vk::DeviceSize> host_strides;
    for (const auto& buffer : guest_buffers) {
        const auto host_buffer_info =
            std::ranges::find_if(ranges_merged, [&](const BufferRange& range) {
                return buffer.base_address >= range.base_address &&
                       buffer.base_address < range.end_address;
            });
        const u64 mapped_size =
            buffer.base_address != 0 ? MappedSize(buffer.base_address, buffer.GetSize()) : 0;
        if (mapped_size != 0 && host_buffer_info != ranges_merged.cend()) {
            host_buffers.emplace_back(host_buffer_info->buffer->Handle());
            host_offsets.push_back(host_buffer_info->offset + buffer.base_address -
                                   host_buffer_info->base_address);
        } else {
            host_buffers.emplace_back(VK_NULL_HANDLE);
            host_offsets.push_back(0);
        }
        host_sizes.push_back(mapped_size);
        host_strides.push_back(buffer.GetStride());
    }

    const auto cmdbuf = scheduler.CommandBuffer();
    const auto num_buffers = guest_buffers.size();
    if (instance.IsVertexInputDynamicState()) {
        cmdbuf.bindVertexBuffers(0, num_buffers, host_buffers.data(), host_offsets.data());
    } else {
        cmdbuf.bindVertexBuffers2(0, num_buffers, host_buffers.data(), host_offsets.data(),
                                  host_sizes.data(), host_strides.data());
    }
    return true;
}

bool Rasterizer::ValidateNativeIndexBuffer(u32 index_offset, u32 num_indices) {
    const auto& regs = liverpool->regs;
    const auto type = regs.index_buffer_type.index_type;
    if (type != AmdGpu::IndexType::Index16 && type != AmdGpu::IndexType::Index32) {
        return false;
    }
    if (regs.index_buffer_type.swap_mode != AmdGpu::IndexSwapMode::None ||
        num_indices > regs.max_index_size) {
        return false;
    }

    const u64 index_size = type == AmdGpu::IndexType::Index16 ? sizeof(u16) : sizeof(u32);
    const VAddr base_address = regs.index_base_address.Address<VAddr>();
    if (!num_indices) {
        return true;
    }
    if (!base_address || base_address % index_size) {
        return false;
    }
    const u64 index_offset_bytes = u64{index_offset} * index_size;
    const u64 index_bytes = u64{num_indices} * index_size;
    if (index_offset_bytes > std::numeric_limits<VAddr>::max() - base_address) {
        return false;
    }
    const VAddr index_address = base_address + index_offset_bytes;
    if (index_bytes > std::numeric_limits<VAddr>::max() - index_address) {
        return false;
    }
    return MappedSize(index_address, index_bytes) >= index_bytes;
}

void Rasterizer::BindIndexBuffer(u32 index_offset, bool is_indirect) {
    const auto& regs = liverpool->regs;

    // Figure out index type and size.
    const bool is_index16 = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16;
    const vk::IndexType index_type = is_index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    const u32 index_size = is_index16 ? sizeof(u16) : sizeof(u32);
    const VAddr base_address = regs.index_base_address.Address<VAddr>();
    const VAddr index_address = base_address + u64(index_offset) * index_size;

    // Bind index buffer.
    const u32 num_indices =
        is_indirect ? regs.max_index_size : std::min(regs.num_indices, regs.max_index_size);
    const u64 requested_size = u64(num_indices) * index_size;
    const u64 mapped_size = base_address != 0 ? MappedSize(index_address, requested_size) : 0;
    u32 index_buffer_size = static_cast<u32>(Common::AlignDown(mapped_size, index_size));
    vk::Buffer index_buffer{};
    u64 buffer_offset{};
    if (index_buffer_size != 0) {
        const auto [buffer, offset] = buffer_cache.ObtainBuffer(index_address, index_buffer_size);
        needs_barrier |= runtime.IsBufferAccessed(buffer, offset, index_buffer_size);
        bound_buffers.emplace_back(buffer, offset, index_buffer_size,
                                   vk::AccessFlagBits2::eIndexRead);
        index_buffer = buffer->Handle();
        buffer_offset = offset;
    } else if (!instance.IsMaintenance6Supported()) {
        const auto* null_buffer = buffer_cache.GetNullIndexBuffer();
        index_buffer_size = static_cast<u32>(null_buffer->SizeBytes());
        needs_barrier |= runtime.IsBufferAccessed(null_buffer, 0, index_buffer_size);
        bound_buffers.emplace_back(null_buffer, 0, index_buffer_size,
                                   vk::AccessFlagBits2::eIndexRead);
        index_buffer = null_buffer->Handle();
    }

    const auto cmdbuf = scheduler.CommandBuffer();
    if (instance.IsMaintenance5Supported()) {
        cmdbuf.bindIndexBuffer2KHR(index_buffer, buffer_offset, index_buffer_size, index_type);
    } else {
        cmdbuf.bindIndexBuffer(index_buffer, buffer_offset, index_type);
    }
}

void Rasterizer::ResetBindings(bool is_compute) {
    for (auto& image_id : bound_images) {
        auto& image = texture_cache.GetImage(image_id);
        if (image.binding.is_target || image.binding.is_storage) {
            image.InvalidateSubrects();
        }
        // A native render target write changes the guest FMASK metadata.  Do
        // this after the draw has been recorded, rather than when the target
        // is merely bound, so copied/cleared FMASK bytes remain readable until
        // a real GPU writer supersedes them.
        if (image.binding.is_target && image.info.meta_info.fmask_addr) {
            texture_cache.InvalidateFmaskBytes(image.info.meta_info.fmask_addr,
                                               image.info.meta_info.fmask_bytes);
        }
        image.binding = {};
    }
    for (const auto [buffer, offset, size, src_access] : bound_buffers) {
        const auto dst_stage = is_compute ? vk::PipelineStageFlagBits2::eComputeShader
                                          : vk::PipelineStageFlagBits2::eAllGraphics;
        runtime.AccessBuffer(buffer, offset, size, dst_stage, src_access);
    }
    bound_images.clear();
    bound_buffers.clear();
    needs_barrier = false;
}

bool Rasterizer::IsComputeMetaClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Most of the time when a metadata is updated with a shader it gets cleared. It means
    // we can skip the whole dispatch and update the tracked state instead. Also, it is not
    // intended to be consumed and in such rare cases (e.g. HTile introspection, CRAA) we
    // will need its full emulation anyways.
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);

    // Assume if a shader reads metadata, it is a copy shader.
    for (const auto& desc : info.buffers) {
        const VAddr address = desc.GetSharp(info).base_address;
        if (!desc.IsSpecial() && !desc.is_written && texture_cache.IsMeta(address)) {
            return false;
        }
    }

    // Metadata surfaces are tiled and thus need address calculation to be written properly.
    // If a shader wants to encode HTILE, for example, from a depth image it will have to compute
    // proper tile address from dispatch invocation id. This address calculation contains an xor
    // operation so use it as a heuristic for metadata writes that are probably not clears.
    if (!info.has_bitwise_xor) {
        // Assume if a shader writes metadata without address calculation, it is a clear shader.
        for (const auto& desc : info.buffers) {
            const VAddr address = desc.GetSharp(info).base_address;
            if (!desc.IsSpecial() && desc.is_written && texture_cache.ClearMeta(address)) {
                if (texture_cache.IsMeta(address) == VideoCore::TextureCache::MetaType::FMask)
                    texture_cache.InvalidateFmaskBytes(address, 0);
                // Assume all slices were updates
                LOG_TRACE(Render_Vulkan, "Metadata update skipped");
                return true;
            }
        }
    }
    return false;
}

bool Rasterizer::IsComputeImageCopy(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() < 2 || info.buffers.size() > 3 ||
        !info.images.empty()) {
        return false;
    }

    // Those 2 buffers must both be formatted. One must be source and another destination.
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (!desc0.is_formatted || !desc1.is_formatted || desc0.is_written == desc1.is_written) {
        return false;
    }
    if (info.buffers.size() == 3 && info.buffers[2].buffer_type != Shader::BufferType::Flatbuf) {
        return false;
    }

    // Buffers must have the same size and each thread of the dispatch must copy 1 dword of data
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    if (buf0.GetSize() != buf1.GetSize() || cs_pgm.dim_x != (buf0.GetSize() / 256)) {
        return false;
    }

    // Find images the buffer alias
    const auto image0_id = texture_cache.FindImageFromRange(buf0.base_address, buf0.GetSize());
    if (!image0_id) {
        return false;
    }
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image copy must be valid
    VideoCore::Image& image0 = texture_cache.GetImage(image0_id);
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image0.info.guest_size != image1.info.guest_size ||
        image0.info.pitch != image1.info.pitch || image0.info.guest_size != buf0.GetSize() ||
        image0.info.num_bits != image1.info.num_bits) {
        return false;
    }

    // Perform image copy
    VideoCore::Image& src_image = desc0.is_written ? image1 : image0;
    VideoCore::Image& dst_image = desc0.is_written ? image0 : image1;
    return runtime.CopyColorAndDepth(&src_image, &dst_image);
}

bool Rasterizer::IsComputeImageClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() < 2 || info.buffers.size() > 3 ||
        !info.images.empty()) {
        return false;
    }

    // From those 2 buffers, first must hold the clear vector and second the image being cleared
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (desc0.is_formatted || !desc1.is_formatted || desc0.is_written || !desc1.is_written) {
        return false;
    }
    if (info.buffers.size() == 3 && info.buffers[2].buffer_type != Shader::BufferType::Flatbuf) {
        return false;
    }

    // First buffer must have size of vec4 and second the size of a single layer
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    const u32 buf1_bpp = AmdGpu::NumBitsPerBlock(buf1.GetDataFmt());
    if (buf0.GetSize() != 16 || (cs_pgm.dim_x * 128ULL * (buf1_bpp / 8)) != buf1.GetSize()) {
        return false;
    }

    // Find image the buffer alias
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image clear must be valid and number of component must match
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image1.info.guest_size != buf1.GetSize() || image1.info.num_bits != buf1_bpp ||
        image1.info.props.is_depth ||
        AmdGpu::NumComponents(buf1.GetDataFmt()) != vk::componentCount(image1.info.pixel_format)) {
        return false;
    }

    // Perform image clear
    std::array<u32, 4> clear_words{};
    if (!ReadVirtualShaderMemory(buf0.base_address, clear_words)) {
        LOG_ERROR(Render_Vulkan, "Rejecting image clear with unreadable clear values at {:#x}",
                  buf0.base_address);
        return false;
    }
    const auto* values = reinterpret_cast<const float*>(clear_words.data());
    const vk::ClearValue clear = {
        .color = {.float32 = std::array<float, 4>{values[0], values[1], values[2], values[3]}},
    };
    const VideoCore::SubresourceRange range = {
        .base =
            {
                .level = 0,
                .layer = 0,
            },
        .extent = image1.info.resources,
    };
    runtime.ClearImage(&image1, range, clear);
    return true;
}

void Rasterizer::BindBuffers(const Shader::Info& stage, Shader::Backend::Bindings& binding,
                             Shader::PushData& push_data) {
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    const u64 alignment = instance.StorageMinAlignment();
    for (const auto& desc : stage.buffers) {
        const auto src_access =
            vk::AccessFlagBits2::eShaderRead |
            (desc.is_written ? vk::AccessFlagBits2::eShaderWrite : vk::AccessFlagBits2::eNone);
        if (desc.IsSpecial()) {
            if (desc.buffer_type == Shader::BufferType::GdsBuffer) {
                const auto* gds_buf = buffer_cache.GetGdsBuffer();
                buffer_infos.emplace_back(gds_buf->Handle(), 0, gds_buf->SizeBytes());
                needs_barrier |=
                    runtime.IsBufferAccessed(gds_buf, 0, gds_buf->SizeBytes(), desc.is_written);
                bound_buffers.emplace_back(gds_buf, 0, gds_buf->SizeBytes(), src_access);
            } else if (desc.buffer_type == Shader::BufferType::Flatbuf) {
                auto& vk_buffer = buffer_cache.GetStreamBuffer();
                const u32 ubo_size = stage.flattened_ud_buf.size() * sizeof(u32);
                const u64 offset =
                    vk_buffer.Copy(stage.flattened_ud_buf.data(), ubo_size, alignment);
                buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
            } else if (desc.buffer_type == Shader::BufferType::ClipPlanes) {
                // Permutations compiled without enabled planes never read the buffer, so the
                // declared binding is satisfied with a null descriptor instead of a copy.
                if (liverpool->regs.clipper_control.user_clip_plane_enable == 0) {
                    buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
                } else {
                    auto& vk_buffer = buffer_cache.GetStreamBuffer();
                    std::array<float, AmdGpu::NUM_CLIP_PLANES * 4> planes{};
                    for (u32 i = 0; i < AmdGpu::NUM_CLIP_PLANES; ++i) {
                        const auto& plane = liverpool->regs.clip_user_data[i];
                        planes[i * 4 + 0] = std::bit_cast<float>(plane.data_x);
                        planes[i * 4 + 1] = std::bit_cast<float>(plane.data_y);
                        planes[i * 4 + 2] = std::bit_cast<float>(plane.data_z);
                        planes[i * 4 + 3] = std::bit_cast<float>(plane.data_w);
                    }
                    const u32 ubo_size = static_cast<u32>(sizeof(planes));
                    const u64 offset = vk_buffer.Copy(planes.data(), ubo_size, alignment);
                    buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
                }
            } else if (desc.buffer_type == Shader::BufferType::BdaPagetable) {
                const auto* bda_buffer = buffer_cache.GetBdaPageTableBuffer();
                buffer_infos.emplace_back(bda_buffer->Handle(), 0, bda_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::FaultBuffer) {
                const auto* fault_buffer = buffer_cache.GetFaultBuffer();
                buffer_infos.emplace_back(fault_buffer->Handle(), 0, fault_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::SharedMemory) {
                auto& lds_buffer = buffer_cache.GetStreamBuffer();
                const auto& cs_program = liverpool->GetCsRegs();
                const auto lds_size = cs_program.SharedMemSize() * cs_program.NumWorkgroups();
                const auto [data, offset] = lds_buffer.Map(lds_size, alignment);
                std::memset(data, 0, lds_size);
                lds_buffer.Commit();
                buffer_infos.emplace_back(lds_buffer.Handle(), offset, lds_size);
            } else {
                UNREACHABLE_MSG("Unexpected buffer type {}", u32(desc.buffer_type));
            }
        } else {
            const auto vsharp = desc.GetSharp(stage);
            const u64 size =
                vsharp.base_address != 0 ? MappedSize(vsharp.base_address, vsharp.GetSize()) : 0;
            if (size == 0) {
                buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
            } else {
                if (size != vsharp.GetSize()) {
                    LOG_DEBUG(Render, "Clamped size from {} to {} for stage {:#x}",
                              vsharp.GetSize(), size, stage.pgm_hash);
                }
                VideoCore::ObtainBufferFlags flags = {};
                if (desc.is_written) {
                    flags |= VideoCore::ObtainBufferFlags::IsWritten;
                }
                if (desc.is_formatted) {
                    flags |= VideoCore::ObtainBufferFlags::IsTexelBuffer;
                }
                const auto [buffer, offset] =
                    buffer_cache.ObtainBuffer(vsharp.base_address, size, flags);
                const u64 offset_aligned = Common::AlignDown(offset, alignment);
                const u64 adjust = offset - offset_aligned;
                if (adjust % 4 != 0) {
                    LOG_WARNING(Render_Vulkan, "Buffer binding in shader {:#x} isn't dword aligned",
                                stage.pgm_hash);
                }
                push_data.AddOffset(binding.buffer, adjust);
                buffer_infos.emplace_back(buffer->Handle(), offset_aligned, size + adjust);
                bound_buffers.emplace_back(buffer, offset, size, src_access);
                if (desc.is_written) {
                    // Raw storage-buffer writes can also make an aliased cached image stale.
                    texture_cache.InvalidateMemoryFromGPU(vsharp.base_address, size);
                }
                needs_barrier |= runtime.IsBufferAccessed(buffer, offset, size, desc.is_written);
            }
        }

        auto& set_write = set_writes[set_write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eStorageBuffer;
        set_write.pBufferInfo = &buffer_infos.back();
        ++binding.buffer;
    }
}

bool Rasterizer::PrepareTextures(const Shader::Info& stage, Shader::Backend::Bindings& binding,
                                 u32& num_images) {
    // A null/default image or sampler descriptor is not a guest-defined
    // result.  Binding it would make an invalid resource look like a native
    // zero-load/no-op store, so reject the native pipeline before publishing
    // any descriptor writes and let the virtual path decide whether it can
    // execute the shader.
    for (const auto& image_desc : stage.images) {
        const auto sharp = image_desc.GetSharp(stage);
        const auto data_fmt = sharp.GetDataFmt();
        const auto num_fmt = sharp.GetNumberFmt();
        if (sharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid ||
            !memory->IsValidGpuMapping(sharp.Address(), 0) || !magic_enum::enum_contains(data_fmt) ||
            !magic_enum::enum_contains(num_fmt)) {
            LOG_ERROR(Render_Vulkan,
                      "Rejecting native image descriptor address={:#x}, data_format={}, "
                      "num_format={}",
                      sharp.Address(), static_cast<u32>(data_fmt), static_cast<u32>(num_fmt));
            return false;
        }
    }
    for (const auto& sampler : stage.samplers) {
        const auto sharp = sampler.GetSharp(stage);
        if (!sharp.Valid() ||
            (sharp.border_color_type.Value() == AmdGpu::BorderColor::Custom &&
             liverpool->regs.ta_bc_base.Address() == 0)) {
            LOG_ERROR(Render_Vulkan, "Rejecting native sampler descriptor");
            return false;
        }
    }

    auto& stage_writes = stage_image_writes.emplace_back(StageImageWrites{
        .first_image_binding = num_images,
        .first_set_write = set_write_index,
        .num_set_writes = static_cast<u32>(stage.images.size()),
    });
    set_write_index += stage_writes.num_set_writes;

    // To emulate storing to explicit mip levels, build a descriptor array with each mip level.
    const auto write_image_descriptor = [&](u32 image_idx, u32 array_size, bool is_storage) {
        auto& set_write = set_writes[stage_writes.first_set_write + image_idx];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = array_size;
        set_write.descriptorType =
            is_storage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
        binding.unified += array_size;
    };

    for (u32 image_idx = 0; image_idx < stage.images.size(); ++image_idx) {
        const auto& image_desc = stage.images[image_idx];
        const auto tsharp = image_desc.GetSharp(stage);
        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        const Shader::MipStorageFallbackMode mip_fallback_mode = image_desc.mip_fallback_mode;
        const u32 num_bindings = image_desc.NumBindings(stage);

        for (auto i = 0; i < num_bindings; i++) {
            auto& [image_id, desc] = image_bindings[num_images++];
            std::construct_at(&desc, tsharp, image_desc);

            if (mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex) {
                ASSERT(num_bindings == 1);
                desc.view_info.range.base.level += image_desc.constant_mip_index;
                desc.view_info.range.extent.levels = 1;
            } else if (mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex) {
                desc.view_info.range.base.level += i;
                desc.view_info.range.extent.levels = 1;
            }

            image_id = texture_cache.FindImage(desc);
            auto* image = &texture_cache.GetImage(image_id);
            if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                // If this image has an associated depth image, it's a stencil attachment.
                // Redirect the access to the actual depth-stencil buffer.
                image_id = depth_image_id;
                image = &texture_cache.GetImage(image_id);
            }
            if (desc.IsSubrectTexture(image->info)) {
                continue;
            }
            if (image->binding.is_bound) {
                // The image is already bound. In case if it is about to be used as storage we
                // need to force general layout on it.
                image->binding.force_general |= image_desc.is_written;
            }
            image->binding.is_bound = 1u;
        }

        write_image_descriptor(image_idx, num_bindings, image_desc.is_written);
    }

    for (const auto& sampler : stage.samplers) {
        auto ssharp = sampler.GetSharp(stage);
        if (!ssharp.Valid() || (ssharp.border_color_type.Value() == AmdGpu::BorderColor::Custom &&
                                liverpool->regs.ta_bc_base.Address() == 0)) {
            LOG_WARNING(Render_Vulkan,
                        "Rejecting invalid S# max_aniso={}, filter_mode={}, mip_filter={}, "
                        "border_color_type={}, border_color_base={:#x}",
                        static_cast<u32>(ssharp.max_aniso.Value()),
                        static_cast<u32>(ssharp.filter_mode.Value()),
                        static_cast<u32>(ssharp.mip_filter.Value()),
                        static_cast<u32>(ssharp.border_color_type.Value()),
                        liverpool->regs.ta_bc_base.Address());
            ssharp = AmdGpu::Sampler{};
        }
        const auto vk_sampler =
            texture_cache.GetSampler(ssharp, liverpool->regs.ta_bc_base, sampler.is_depth);
        image_infos.emplace_back(vk_sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        auto& set_write = set_writes[set_write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eSampler;
        set_write.pImageInfo = &image_infos.back();
    }

    return true;
}

void Rasterizer::BindTextures(u32 num_images) {
    const u32 first_image_info = image_infos.size();

    for (u32 i = 0; i < num_images; ++i) {
        auto& [image_id, desc] = image_bindings[i];
        if (!image_id) {
            continue;
        }
        auto& image = texture_cache.GetImage(image_id);
        if (!image.IsRegistered()) {
            image.binding = {};
            image_id = texture_cache.FindImage(desc);
        }
    }

    for (u32 i = 0; i < num_images; ++i) {
        auto& [image_id, desc] = image_bindings[i];
        if (!image_id) {
            continue;
        }
        auto& image = texture_cache.GetImage(image_id);
        if (desc.IsSubrectTexture(image.info)) {
            texture_cache.UpdateImage(image_id);
            runtime.RefreshSubrect(image, desc.info);
        }
    }

    for (u32 i = 0; i < num_images; ++i) {
        auto& [image_id, desc] = image_bindings[i];
        bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        if (!image_id) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        } else {
            bound_images.emplace_back(image_id);

            auto& image = texture_cache.GetImage(image_id);
            DEBUG_ASSERT(image.IsRegistered());

            if (desc.IsSubrectTexture(image.info)) {
                auto& backing = image.FindBacking({desc.info.size.width, desc.info.size.height, 1},
                                                  desc.info.num_samples);
                ASSERT(backing.subrect_valid);
                auto& view = image.FindView(desc.view_info, backing);
                needs_barrier |= runtime.Transit(
                    &image, &backing, vk::ImageLayout::eShaderReadOnlyOptimal,
                    vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderRead);
                image_infos.emplace_back(VK_NULL_HANDLE, *view.image_view,
                                         vk::ImageLayout::eShaderReadOnlyOptimal);
                continue;
            }
            auto& image_view = texture_cache.FindTexture(image_id, desc);
            image.binding.is_storage |= is_storage;
            const auto binding = image.binding;

            // The image is either bound as storage in a separate descriptor or bound as render
            // target in feedback loop. Depth images are excluded because they can't be bound as
            // storage and feedback loop doesn't make sense for them
            if ((binding.force_general || binding.is_target) && !image.info.props.is_depth) {
                if (instance.IsAttachmentFeedbackLoopLayoutSupported() && image.binding.is_target) {
                    needs_barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT,
                        vk::PipelineStageFlagBits2::eAllGraphics, vk::AccessFlagBits2::eShaderRead);
                } else {
                    needs_barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                        desc.view_info.range);
                }
            } else {
                if (is_storage) {
                    needs_barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                        desc.view_info.range);
                } else {
                    const auto new_layout = image.info.props.is_depth
                                                ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                                : vk::ImageLayout::eShaderReadOnlyOptimal;
                    needs_barrier |= runtime.Transit(
                        &image, new_layout, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead, desc.view_info.range);
                }
            }
            image.usage.storage |= is_storage;
            image.usage.texture |= !is_storage;

            image_infos.emplace_back(VK_NULL_HANDLE, *image_view.image_view,
                                     image.backing->state.layout);
        }
    }

    for (const auto& stage_writes : stage_image_writes) {
        u32 image_binding_idx = stage_writes.first_image_binding;
        for (u32 i = 0; i < stage_writes.num_set_writes; ++i) {
            auto& set_write = set_writes[stage_writes.first_set_write + i];
            set_write.pImageInfo = &image_infos[first_image_info + image_binding_idx];
            image_binding_idx += set_write.descriptorCount;
        }
    }
}

RenderState Rasterizer::BeginRendering(const GraphicsPipeline* pipeline) {
    attachment_feedback_loop = false;
    const auto& regs = liverpool->regs;
    const auto& key = pipeline->GetGraphicsKey();
    RenderState state;
    state.width = instance.GetMaxFramebufferWidth();
    state.height = instance.GetMaxFramebufferHeight();
    state.num_layers = std::numeric_limits<u16>::max();
    state.num_color_attachments = std::bit_width(key.mrt_mask);
    bool has_attachment = false;
    for (auto cb = 0u; cb < state.num_color_attachments; ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        if (!image_id) {
            state.color_attachments[cb] = {};
            continue;
        }
        has_attachment = true;
        auto* image = &texture_cache.GetImage(image_id);
        if (!image->IsRegistered()) {
            image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
            image = &texture_cache.GetImage(image_id);
        }
        texture_cache.UpdateImage(image_id);
        runtime.SetBackingSamples(image, key.color_samples[cb]);
        const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
        const auto slice = image_view.info.range.base.layer;
        const auto mip = image_view.info.range.base.level;

        const auto& col_buf = regs.color_buffers[cb];
        const bool is_clear = texture_cache.IsMetaCleared(col_buf.CmaskAddress(), slice);
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);

        if (image->binding.is_bound) {
            ASSERT_MSG(!image->binding.force_general,
                       "Having image both as storage and render target is unsupported");
            runtime.FlushBarriers();
            needs_barrier |=
                runtime.Transit(image,
                                instance.IsAttachmentFeedbackLoopLayoutSupported()
                                    ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
                                    : vk::ImageLayout::eGeneral,
                                vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                vk::AccessFlagBits2::eColorAttachmentWrite |
                                    vk::AccessFlagBits2::eColorAttachmentRead);
            attachment_feedback_loop = true;
        } else {
            needs_barrier |= runtime.Transit(image, vk::ImageLayout::eColorAttachmentOptimal,
                                             vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                             vk::AccessFlagBits2::eColorAttachmentWrite |
                                                 vk::AccessFlagBits2::eColorAttachmentRead,
                                             desc.view_info.range);
        }

        state.width = std::min<u32>(state.width, std::max(image->info.size.width >> mip, 1u));
        state.height = std::min<u32>(state.height, std::max(image->info.size.height >> mip, 1u));
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);

        const auto clear_value =
            is_clear ? LiverpoolToVK::ColorBufferClearValue(col_buf) : vk::ClearValue{};
        auto& attachment = state.color_attachments[cb];
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image->backing->state.layout;
        attachment.clear_value = clear_value.color.uint32;
        attachment.is_clear = is_clear;

        image->usage.render_target = 1u;
    }
    for (u32 cb = state.num_color_attachments; cb < state.color_attachments.size(); ++cb) {
        state.color_attachments[cb] = {};
    }

    if (auto image_id = db_desc.image_id; image_id) {
        has_attachment = true;
        auto& desc = db_desc.desc;
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& image_view = texture_cache.FindDepthTarget(image_id, desc);
        auto& image = texture_cache.GetImage(image_id);

        const auto slice = image_view.info.range.base.layer;
        const bool is_depth_clear =
            (regs.depth_render_control.depth_clear_enable && regs.depth_control.depth_enable &&
             regs.depth_control.depth_write_enable) ||
            texture_cache.IsMetaCleared(htile_address, slice);
        const bool is_stencil_clear = regs.depth_render_control.stencil_clear_enable;
        texture_cache.TouchMeta(htile_address, slice, false);
        ASSERT(desc.view_info.range.extent.levels == 1 && image.IsRegistered());

        const bool has_stencil = image.info.props.has_stencil;
        // Stencil writes can be enabled while depth writes are off.
        const bool stencil_write =
            has_stencil && regs.depth_control.stencil_enable && !desc.view_info.is_storage;
        const auto new_layout = desc.view_info.is_storage
                                    ? has_stencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                                  : vk::ImageLayout::eDepthAttachmentOptimal
                                : stencil_write
                                    ? vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal
                                : has_stencil ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                              : vk::ImageLayout::eDepthReadOnlyOptimal;
        needs_barrier |= runtime.Transit(&image, new_layout,
                                         vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                             vk::PipelineStageFlagBits2::eLateFragmentTests,
                                         vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                                             vk::AccessFlagBits2::eDepthStencilAttachmentRead,
                                         desc.view_info.range);

        state.width = std::min<u32>(state.width, image.info.size.width);
        state.height = std::min<u32>(state.height, image.info.size.height);
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);

        auto& attachment = state.depth_stencil_attachment;
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image.backing->state.layout;
        attachment.clear_value = {};
        attachment.is_clear = 0;

        if (regs.depth_buffer.DepthValid()) {
            attachment.clear_value[0] = is_depth_clear ? std::bit_cast<u32>(regs.depth_clear) : 0u;
            attachment.has_depth = true;
            attachment.depth_clear = is_depth_clear;
        }
        if (regs.depth_buffer.StencilValid()) {
            attachment.clear_value[1] = is_stencil_clear ? regs.stencil_clear : 0u;
            attachment.has_stencil = true;
            attachment.stencil_clear = is_stencil_clear;
        }

        image.usage.depth_target = true;
    } else {
        state.depth_stencil_attachment = {};
    }

    // Without attachments the area stays at the max framebuffer size. Draws cannot pass the
    // scissors, so bound it by them.
    if (!has_attachment) {
        state.num_layers = 1;
        const AmdGpu::Scissor scissor = regs.GetCombinedScissor();
        if (scissor.bottom_right_x > 0 && scissor.bottom_right_y > 0) {
            state.width = std::min<u32>(state.width, scissor.bottom_right_x);
            state.height = std::min<u32>(state.height, scissor.bottom_right_y);
        }
    }

    return state;
}

void Rasterizer::Resolve() {
    const auto& regs = liverpool->regs;
    if (!regs.color_buffers[0] || !regs.color_buffers[1]) {
        LOG_WARNING(Render_Vulkan,
                    "Ignoring resolve without both MRT0 source and MRT1 destination");
        return;
    }
    const auto& source = regs.color_buffers[0];
    const auto& destination = regs.color_buffers[1];
    if (source.NumSamples() <= 1 || destination.NumSamples() != 1 ||
        source.Address() == destination.Address() ||
        source.GetDataFmt() != destination.GetDataFmt() ||
        source.GetNumberFmt() != destination.GetNumberFmt()) {
        LOG_WARNING(Render_Vulkan, "Ignoring resolve with incompatible color-buffer formats");
        return;
    }
    const auto& mrt0_hint = liverpool->last_cb_extent[0];
    const auto& mrt1_hint = liverpool->last_cb_extent[1];
    VideoCore::TextureCache::ImageDesc mrt0_desc{regs.color_buffers[0], mrt0_hint};
    VideoCore::TextureCache::ImageDesc mrt1_desc{regs.color_buffers[1], mrt1_hint};
    auto& mrt0_image = texture_cache.GetImage(texture_cache.FindImage(mrt0_desc, true));
    auto& mrt1_image = texture_cache.GetImage(texture_cache.FindImage(mrt1_desc, true));
    if (mrt0_image.info.pixel_format != mrt1_image.info.pixel_format ||
        mrt0_image.info.size.width != mrt1_image.info.size.width ||
        mrt0_image.info.size.height != mrt1_image.info.size.height) {
        LOG_WARNING(Render_Vulkan, "Ignoring resolve with incompatible image views");
        return;
    }

    ScopeMarkerBegin(fmt::format("Resolve:MRT0={:#x}:MRT1={:#x}",
                                 regs.color_buffers[0].Address(), regs.color_buffers[1].Address()));
    runtime.ResolveImage(&mrt0_image, &mrt1_image, mrt0_desc.view_info.range,
                         mrt1_desc.view_info.range);
    ScopeMarkerEnd();
}

void Rasterizer::DepthStencilCopy(bool is_depth, bool is_stencil) {
    auto& regs = liverpool->regs;

    auto read_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), liverpool->last_db_extent, false);
    auto write_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), liverpool->last_db_extent, true);

    auto& read_image = texture_cache.GetImage(texture_cache.FindImage(read_desc));
    const auto write_id = texture_cache.FindImage(write_desc);
    auto& write_image = texture_cache.GetImage(write_id);
    // The copy destination is never bound as a target, so its stencil plane is linked here.
    texture_cache.AssociateStencil(write_id, write_desc.info);

    VideoCore::SubresourceRange sub_range;
    sub_range.base.layer = liverpool->regs.depth_view.slice_start;
    sub_range.extent.layers = liverpool->regs.depth_view.NumSlices() - sub_range.base.layer;

    ScopeMarkerBegin(fmt::format(
        "DepthStencilCopy:DR={:#x}:SR={:#x}:DW={:#x}:SW={:#x}", regs.depth_buffer.DepthAddress(),
        regs.depth_buffer.StencilAddress(), regs.depth_buffer.DepthWriteAddress(),
        regs.depth_buffer.StencilWriteAddress()));

    runtime.CopyDepthStencil(&read_image, &write_image, sub_range);

    ScopeMarkerEnd();
}

void Rasterizer::FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds) {
    const auto* gds_buffer = buffer_cache.GetGdsBuffer();
    const bool valid_range = is_gds
                                 ? u64{address} <= gds_buffer->SizeBytes() &&
                                       u64{num_bytes} <= gds_buffer->SizeBytes() - address
                                 : IsMapped(address, num_bytes) &&
                                       Core::Memory::Instance() &&
                                       Core::Memory::Instance()->IsValidMapping(address, num_bytes);
    if ((!is_gds && !address) || !num_bytes || address % 4 != 0 || num_bytes % 4 != 0 ||
        !valid_range) {
        LOG_ERROR(Render_Vulkan, "Rejecting invalid {} buffer fill at {:#x} ({} bytes)",
                  is_gds ? "GDS" : "guest", address, num_bytes);
        return;
    }
    if (!is_gds) {
        texture_cache.ClearMeta(address);
        if (!buffer_cache.IsRegionGpuModified(address, num_bytes)) {
            u32* buffer = std::bit_cast<u32*>(address);
            std::fill(buffer, buffer + (num_bytes / sizeof(u32)), value);
            texture_cache.RecordFmaskFill(address, num_bytes);
            return;
        }
    }
    const auto [buffer, offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (is_gds) {
            return {buffer_cache.GetGdsBuffer(), address};
        }
        return buffer_cache.ObtainBuffer(address, num_bytes,
                                         VideoCore::ObtainBufferFlags::IsWritten);
    }();
    runtime.FillBuffer(buffer, offset, num_bytes, value);
    if (!is_gds)
        texture_cache.RecordFmaskFill(address, num_bytes);
}

void Rasterizer::CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    const auto* gds_buffer = buffer_cache.GetGdsBuffer();
    const auto valid_range = [&](VAddr address, bool gds) {
        if (gds) {
            return u64{address} <= gds_buffer->SizeBytes() &&
                   u64{num_bytes} <= gds_buffer->SizeBytes() - address;
        }
        return address && IsMapped(address, num_bytes) && Core::Memory::Instance() &&
               Core::Memory::Instance()->IsValidMapping(address, num_bytes);
    };
    if (!num_bytes || !valid_range(dst, dst_gds) || !valid_range(src, src_gds)) {
        LOG_ERROR(Render_Vulkan,
                  "Rejecting invalid buffer copy: {}:{:#x} <- {}:{:#x} ({} bytes)",
                  dst_gds ? "GDS" : "guest", dst, src_gds ? "GDS" : "guest", src, num_bytes);
        return;
    }
    if (!dst_gds && !buffer_cache.IsRegionGpuModified(dst, num_bytes)) {
        if (!src_gds && !buffer_cache.IsRegionGpuModified(src, num_bytes) &&
            !texture_cache.FindImageFromRange(src, num_bytes)) {
            // Both buffers were not transferred to GPU yet. Can safely copy in host memory.
            std::memcpy(std::bit_cast<void*>(dst), std::bit_cast<void*>(src), num_bytes);
            // The host copy also makes a destination FMASK range directly
            // readable by the virtual replay path.
            texture_cache.RecordFmaskFill(dst, num_bytes);
            return;
        }
    }
    texture_cache.InvalidateMemoryFromGPU(dst, num_bytes);
    const auto* gds_buffer = buffer_cache.GetGdsBuffer();
    const auto [src_buffer, src_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (src_gds) {
            return {gds_buffer, src};
        }
        return buffer_cache.ObtainBuffer(src, num_bytes,
                                         VideoCore::ObtainBufferFlags::IsTexelBuffer);
    }();
    const auto [dst_buffer, dst_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (dst_gds) {
            return {gds_buffer, dst};
        }
        return buffer_cache.ObtainBuffer(dst, num_bytes,
                                         VideoCore::ObtainBufferFlags::IsWritten |
                                             VideoCore::ObtainBufferFlags::IsTexelBuffer);
    }();
    const vk::BufferCopy copy = {
        .srcOffset = src_offset,
        .dstOffset = dst_offset,
        .size = num_bytes,
    };
    runtime.CopyBuffer(src_buffer, dst_buffer, std::span{&copy, 1});
    // A buffer-to-buffer copy writes the destination with complete raw dwords.
    // Keep that range eligible for a later virtual FMASK read; render/image
    // writes still invalidate the range through InvalidateMemoryFromGPU.
    if (!dst_gds)
        texture_cache.RecordFmaskFill(dst, num_bytes);
}

u32 Rasterizer::ReadDataFromGds(u32 gds_offset) {
    const auto* gds_buf = buffer_cache.GetGdsBuffer();
    u32 value{};
    if (u64{gds_offset} + sizeof(value) > gds_buf->mapped_data.size_bytes())
        return value;
    gds_buf->Invalidate(gds_offset, sizeof(value));
    std::memcpy(&value, gds_buf->mapped_data.data() + gds_offset, sizeof(u32));
    return value;
}

bool Rasterizer::InvalidateMemory(VAddr addr, u64 size, bool assume_locks) {
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    buffer_cache.InvalidateMemory(addr, size, assume_locks);
    texture_cache.InvalidateMemory(addr, size);
    return true;
}

bool Rasterizer::ReadMemory(VAddr addr, u64 size, bool assume_locks) {
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    buffer_cache.ReadMemory(addr, size, false, false, assume_locks);
    return true;
}

bool Rasterizer::IsMapped(VAddr addr, u64 size) {
    if (size == 0) {
        // There is no memory, so not mapped.
        return false;
    }
    if (static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size) {
        // Memory range wrapped the address space, cannot be mapped.
        return false;
    }
    const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);

    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    return boost::icl::contains(mapped_ranges, range);
}

u64 Rasterizer::MappedSize(VAddr addr, u64 size) {
    if (!size || static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size)
        return 0;
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    const auto it = mapped_ranges.find(addr);
    if (it == mapped_ranges.end()) {
        return 0;
    }
    return std::min<u64>(size, it->upper() - addr);
}

void Rasterizer::MapMemory(VAddr addr, u64 size) {
    if (!size || static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size)
        return;
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges += decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
}

void Rasterizer::RegisterMemory(VAddr addr, u64 size) {
    page_manager.OnGpuMap(addr, size);
}

void Rasterizer::UnmapMemory(VAddr addr, u64 size) {
    if (!size || static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size)
        return;
    buffer_cache.InvalidateMemory(addr, size);
    liverpool->SendCommand<true>([this, addr, size] { texture_cache.UnmapMemory(addr, size); });
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges -= decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
}

void Rasterizer::UpdateDynamicState(const GraphicsPipeline* pipeline, const bool is_indexed) const {
    UpdateViewportScissorState();
    UpdateDepthStencilState();
    UpdatePrimitiveState(is_indexed);
    UpdateRasterizationState();
    UpdateColorBlendingState(pipeline);

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.Commit(instance, scheduler.CommandBuffer());
}

void Rasterizer::UpdateViewportScissorState() const {
    const auto& regs = liverpool->regs;

    const AmdGpu::Scissor scsr = regs.GetCombinedScissor();

    boost::container::static_vector<vk::Viewport, AmdGpu::NUM_VIEWPORTS> viewports;
    boost::container::static_vector<vk::Rect2D, AmdGpu::NUM_VIEWPORTS> scissors;

    const bool window_offset_enable = regs.polygon_control.enable_window_offset;
    const float window_x_offset = window_offset_enable ? regs.window_offset.window_x_offset : 0.f;
    const float window_y_offset = window_offset_enable ? regs.window_offset.window_y_offset : 0.f;

    const auto& vp_ctl = regs.viewport_control;
    for (u32 i = 0; i < AmdGpu::NUM_VIEWPORTS; i++) {
        const auto& vp = regs.viewports[i];
        const auto& vp_d = regs.viewport_depths[i];
        if (vp.xscale == 0) {
            continue;
        }

        const auto zoffset = vp_ctl.zoffset_enable ? vp.zoffset : 0.f;
        const auto zscale = vp_ctl.zscale_enable ? vp.zscale : 1.f;

        vk::Viewport viewport{};

        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_pipeline_graphics.c#L688-689
        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_cmd_buffer.c#L3103-3109
        // When the clip space is ranged [-1...1], the zoffset is centered.
        // By reversing the above viewport calculations, we get the following:
        if (regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW) {
            viewport.minDepth = zoffset - zscale;
            viewport.maxDepth = zoffset + zscale;
        } else {
            viewport.minDepth = zoffset;
            viewport.maxDepth = zoffset + zscale;
        }

        if (!instance.IsDepthRangeUnrestrictedSupported()) {
            // Unrestricted depth range not supported by device. Restrict to valid range.
            viewport.minDepth = std::max(viewport.minDepth, 0.f);
            viewport.maxDepth = std::min(viewport.maxDepth, 1.f);
        }

        if (regs.IsClipDisabled()) {
            // In case if clipping is disabled we patch the shader to convert vertex position
            // from screen space coordinates to NDC by defining a render space as full hardware
            // window range [0..16383, 0..16383] and setting the viewport to its size.
            viewport.x = 0.f;
            viewport.y = 0.f;
            viewport.width = float(std::min<u32>(instance.GetMaxViewportWidth(), 16_KB));
            viewport.height = float(std::min<u32>(instance.GetMaxViewportHeight(), 16_KB));
        } else {
            const auto xoffset = vp_ctl.xoffset_enable ? vp.xoffset : 0.f;
            const auto xscale = vp_ctl.xscale_enable ? vp.xscale : 1.f;
            const auto yoffset = vp_ctl.yoffset_enable ? vp.yoffset : 0.f;
            const auto yscale = vp_ctl.yscale_enable ? vp.yscale : 1.f;

            viewport.x = xoffset - xscale + window_x_offset;
            viewport.y = yoffset - yscale + window_y_offset;
            viewport.width = xscale * 2.0f;
            viewport.height = yscale * 2.0f;
        }

        viewports.push_back(viewport);

        auto vp_scsr = scsr;
        if (regs.mode_control.vport_scissor_enable) {
            vp_scsr.top_left_x =
                std::max(vp_scsr.top_left_x, s16(regs.viewport_scissors[i].top_left_x));
            vp_scsr.top_left_y =
                std::max(vp_scsr.top_left_y, s16(regs.viewport_scissors[i].top_left_y));
            vp_scsr.bottom_right_x =
                std::min(vp_scsr.bottom_right_x, s16(regs.viewport_scissors[i].bottom_right_x));
            vp_scsr.bottom_right_y =
                std::min(vp_scsr.bottom_right_y, s16(regs.viewport_scissors[i].bottom_right_y));
        }
        scissors.push_back({
            .offset = {vp_scsr.top_left_x, vp_scsr.top_left_y},
            .extent = {vp_scsr.GetWidth(), vp_scsr.GetHeight()},
        });
    }

    if (viewports.empty()) {
        // Vulkan requires providing at least one viewport.
        constexpr vk::Viewport empty_viewport = {
            .x = -1.0f,
            .y = -1.0f,
            .width = 1.0f,
            .height = 1.0f,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        constexpr vk::Rect2D empty_scissor = {
            .offset = {0, 0},
            .extent = {1, 1},
        };
        viewports.push_back(empty_viewport);
        scissors.push_back(empty_scissor);
    }

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetViewports(viewports);
    dynamic_state.SetScissors(scissors);
}

void Rasterizer::UpdateDepthStencilState() const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto depth_test_enabled =
        regs.depth_control.depth_enable && regs.depth_buffer.DepthValid();
    dynamic_state.SetDepthTestEnabled(depth_test_enabled);
    if (depth_test_enabled) {
        dynamic_state.SetDepthWriteEnabled(regs.depth_control.depth_write_enable &&
                                           !regs.depth_render_control.depth_clear_enable);
        dynamic_state.SetDepthCompareOp(LiverpoolToVK::CompareOp(regs.depth_control.depth_func));
    }

    const auto depth_bounds_test_enabled = regs.depth_control.depth_bounds_enable;
    dynamic_state.SetDepthBoundsTestEnabled(depth_bounds_test_enabled);
    if (depth_bounds_test_enabled) {
        dynamic_state.SetDepthBounds(regs.depth_bounds_min, regs.depth_bounds_max);
    }

    const auto depth_bias_enabled = regs.polygon_control.NeedsBias();
    dynamic_state.SetDepthBiasEnabled(depth_bias_enabled);
    if (depth_bias_enabled) {
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        dynamic_state.SetDepthBias(
            front ? regs.poly_offset.front_offset : regs.poly_offset.back_offset,
            regs.poly_offset.depth_bias,
            (front ? regs.poly_offset.front_scale : regs.poly_offset.back_scale) / 16.f);
    }

    const auto stencil_test_enabled =
        regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
    dynamic_state.SetStencilTestEnabled(stencil_test_enabled);
    if (stencil_test_enabled) {
        const StencilOps front_ops{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_front),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_front),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_front),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_ref_func),
        };
        const StencilOps back_ops = regs.depth_control.backface_enable ? StencilOps{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_back),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_back),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_back),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_bf_func),
        } : front_ops;
        dynamic_state.SetStencilOps(front_ops, back_ops);

        const bool stencil_clear = regs.depth_render_control.stencil_clear_enable;
        const auto front = regs.stencil_ref_front;
        const auto back =
            regs.depth_control.backface_enable ? regs.stencil_ref_back : regs.stencil_ref_front;
        // GCN REPLACE_OP writes DB_STENCILREFMASK.STENCILOPVAL, so a face whose stencil ops
        // include ReplaceOp takes its Vulkan reference from op_val.
        const auto& sc = regs.stencil_control;
        const auto uses_op_val = [](AmdGpu::StencilFunc fail, AmdGpu::StencilFunc zpass,
                                    AmdGpu::StencilFunc zfail) {
            return fail == AmdGpu::StencilFunc::ReplaceOp ||
                   zpass == AmdGpu::StencilFunc::ReplaceOp ||
                   zfail == AmdGpu::StencilFunc::ReplaceOp;
        };
        const bool front_op =
            uses_op_val(sc.stencil_fail_front, sc.stencil_zpass_front, sc.stencil_zfail_front);
        const bool back_op =
            regs.depth_control.backface_enable
                ? uses_op_val(sc.stencil_fail_back, sc.stencil_zpass_back, sc.stencil_zfail_back)
                : front_op;
        const auto ref_conflict = [](AmdGpu::CompareFunc func, const AmdGpu::StencilRefMask& ref) {
            return func != AmdGpu::CompareFunc::Always && func != AmdGpu::CompareFunc::Never &&
                   ref.stencil_test_val != ref.stencil_op_val;
        };
        if ((front_op && ref_conflict(regs.depth_control.stencil_ref_func, front)) ||
            (back_op && regs.depth_control.backface_enable &&
             ref_conflict(regs.depth_control.stencil_bf_func, back))) {
            LOG_WARNING(Render_Vulkan, "Stencil test requires test_val while ReplaceOp requires "
                                       "op_val; the stencil test will use op_val");
        }
        dynamic_state.SetStencilReferences(front_op ? front.stencil_op_val : front.stencil_test_val,
                                           back_op ? back.stencil_op_val : back.stencil_test_val);
        dynamic_state.SetStencilWriteMasks(!stencil_clear ? front.stencil_write_mask : 0U,
                                           !stencil_clear ? back.stencil_write_mask : 0U);
        dynamic_state.SetStencilCompareMasks(front.stencil_mask, back.stencil_mask);
    }
}

void Rasterizer::UpdatePrimitiveState(const bool is_indexed) const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto prim_restart =
        (regs.enable_primitive_restart & 1) != 0 &&
        NativePrimitiveRestartSupported(regs.primitive_type,
                                        instance.IsListRestartSupported(),
                                        instance.IsPatchListRestartSupported());
    ASSERT_MSG(!is_indexed || !prim_restart ||
                   GuestPrimitiveRestartIndex(regs) == FixedPrimitiveRestartIndex(regs),
               "Primitive restart index other than -1 is not supported yet");

    const auto cull_mode = LiverpoolToVK::IsPrimitiveCulled(regs.primitive_type)
                               ? LiverpoolToVK::CullMode(regs.polygon_control.CullingMode())
                               : vk::CullModeFlagBits::eNone;
    const auto front_face = LiverpoolToVK::FrontFace(regs.polygon_control.front_face);

    dynamic_state.SetPrimitiveRestartEnabled(prim_restart);
    dynamic_state.SetRasterizerDiscardEnabled(regs.clipper_control.dx_rasterization_kill);
    dynamic_state.SetCullMode(cull_mode);
    dynamic_state.SetFrontFace(front_face);
}

void Rasterizer::UpdateRasterizationState() const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetLineWidth(regs.line_control.Width());
}

void Rasterizer::UpdateColorBlendingState(const GraphicsPipeline* pipeline) const {
    const auto& regs = liverpool->regs;
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetBlendConstants(regs.blend_constants);
    dynamic_state.SetColorWriteMasks(pipeline->GetGraphicsKey().write_masks);
    dynamic_state.SetAttachmentFeedbackLoopEnabled(attachment_feedback_loop);
}

void Rasterizer::ScopeMarkerBegin(const std::string_view& str, bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopeMarkerEnd(bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.endDebugUtilsLabelEXT();
}

void Rasterizer::ScopedMarkerInsert(const std::string_view& str, bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                         bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
        .color = std::array<f32, 4>(
            {(f32)((color >> 16) & 0xff) / 255.0f, (f32)((color >> 8) & 0xff) / 255.0f,
             (f32)(color & 0xff) / 255.0f, (f32)((color >> 24) & 0xff) / 255.0f})});
}

std::thread::id Rasterizer::GetGpuCommandProcessorThread() {
    return liverpool->GetGpuCommandProcessorThread();
}

#ifdef __linux__
u32 Rasterizer::GetGpuCommandProcessorThreadId() {
    return liverpool->GetGpuCommandProcessorThreadId();
}
#endif

} // namespace Vulkan
