// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <ranges>

#include <magic_enum/magic_enum.hpp>

#include "common/hash.h"
#include "common/io_file.h"
#include "common/path_util.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/graphics_output_layout.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/amdgpu/pixel_format.h"
#include "video_core/cache_storage.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_serialization.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"

namespace Vulkan {

using Shader::HwStage;
using Shader::Output;
using Shader::SwStage;

constexpr static auto SpirvVersion1_6 = 0x00010600U;

constexpr static std::array DescriptorHeapSizes = {
    vk::DescriptorPoolSize{vk::DescriptorType::eUniformBuffer, 512},
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, 8192},
    vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, 8192},
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageImage, 1024},
    vk::DescriptorPoolSize{vk::DescriptorType::eSampler, 1024},
};

static u32 MapOutputs(std::span<Shader::OutputMap, 3> outputs, const AmdGpu::VsOutputControl& ctl) {
    std::ranges::for_each(outputs, [](auto& output) { output.fill(Output::None); });
    const auto layout = Shader::GraphicsOutputLayout::Create(
        ctl.vs_out_misc_enable, ctl.vs_out_ccdist0_enable, ctl.vs_out_ccdist1_enable);

    if (const auto target = layout.RawTarget(Shader::GraphicsOutputVector::Misc)) {
        auto& misc_vec = outputs[*target - Shader::GraphicsOutputLayout::FirstSpecialTarget];
        misc_vec[0] = ctl.use_vtx_point_size ? Output::PointSize : Output::None;
        misc_vec[1] = ctl.use_vtx_edge_flag
                          ? Output::EdgeFlag
                          : (ctl.use_vtx_gs_cut_flag ? Output::GsCutFlag : Output::None);
        misc_vec[2] =
            ctl.use_vtx_kill_flag
                ? Output::KillFlag
                : (ctl.use_vtx_render_target_idx ? Output::RenderTargetIndex : Output::None);
        misc_vec[3] = ctl.use_vtx_viewport_idx ? Output::ViewportIndex : Output::None;
    }

    if (const auto target = layout.RawTarget(Shader::GraphicsOutputVector::ClipCull0)) {
        auto& ccdist0 = outputs[*target - Shader::GraphicsOutputLayout::FirstSpecialTarget];
        ccdist0[0] = ctl.IsClipDistEnabled(0)
                         ? Output::ClipDist0
                         : (ctl.IsCullDistEnabled(0) ? Output::CullDist0 : Output::None);
        ccdist0[1] = ctl.IsClipDistEnabled(1)
                         ? Output::ClipDist1
                         : (ctl.IsCullDistEnabled(1) ? Output::CullDist1 : Output::None);
        ccdist0[2] = ctl.IsClipDistEnabled(2)
                         ? Output::ClipDist2
                         : (ctl.IsCullDistEnabled(2) ? Output::CullDist2 : Output::None);
        ccdist0[3] = ctl.IsClipDistEnabled(3)
                         ? Output::ClipDist3
                         : (ctl.IsCullDistEnabled(3) ? Output::CullDist3 : Output::None);
    }

    if (const auto target = layout.RawTarget(Shader::GraphicsOutputVector::ClipCull1)) {
        auto& ccdist1 = outputs[*target - Shader::GraphicsOutputLayout::FirstSpecialTarget];
        ccdist1[0] = ctl.IsClipDistEnabled(4)
                         ? Output::ClipDist4
                         : (ctl.IsCullDistEnabled(4) ? Output::CullDist4 : Output::None);
        ccdist1[1] = ctl.IsClipDistEnabled(5)
                         ? Output::ClipDist5
                         : (ctl.IsCullDistEnabled(5) ? Output::CullDist5 : Output::None);
        ccdist1[2] = ctl.IsClipDistEnabled(6)
                         ? Output::ClipDist6
                         : (ctl.IsCullDistEnabled(6) ? Output::CullDist6 : Output::None);
        ccdist1[3] = ctl.IsClipDistEnabled(7)
                         ? Output::ClipDist7
                         : (ctl.IsCullDistEnabled(7) ? Output::CullDist7 : Output::None);
    }

    return layout.OutputMapExtent();
}

const Shader::RuntimeInfo& PipelineCache::BuildRuntimeInfo(HwStage stage, SwStage l_stage) {
    auto& info = runtime_infos[u32(l_stage)];
    const auto& regs = liverpool->regs;
    const auto BuildCommon = [&](const auto& program) {
        info.props.fp_denorm_mode32 = program.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = program.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = program.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = program.settings.fp_round_mode64;
        info.props.num_allocated_vgprs = program.NumVgprs();
        info.props.num_user_data = program.settings.num_user_regs;
        info.props.num_input_vgprs = program.settings.vgpr_comp_cnt;
        info.props.dx10_clamp = program.settings.dx10_clamp;
    };
    info.Initialize(stage, l_stage);
    switch (stage) {
    case HwStage::Local: {
        BuildCommon(regs.ls_program);
        Shader::TessellationDataConstantBuffer tess_constants{};
        const auto* hull_info = infos[u32(SwStage::TessellationControl)];
        if (!hull_info || !hull_info->ReadTessConstantBuffer(tess_constants)) {
            // The LS ABI depends on the HS tessellation constant buffer.  A
            // missing or unmapped V# must not turn into a zero stride and a
            // native pipeline with a different patch layout.
            info.user_data_read_failed = true;
            info.translation_failed = true;
            info.requires_virtual_execution = true;
            break;
        }
        info.hw.ls.ls_stride = tess_constants.ls_stride;
        break;
    }
    case HwStage::Hull:
        BuildCommon(regs.hs_program);
        break;
    case HwStage::Export:
        BuildCommon(regs.es_program);
        info.hw.es.vertex_data_size = regs.vgt_esgs_ring_itemsize;
        break;
    case HwStage::Geometry: {
        BuildCommon(regs.gs_program);
        info.hw.gs.num_outputs = MapOutputs(info.hw.gs.outputs, regs.vs_output_control);
        info.hw.gs.output_vertices = regs.vgt_gs_max_vert_out;
        info.hw.gs.num_invocations =
            regs.vgt_gs_instance_cnt.IsEnabled() ? regs.vgt_gs_instance_cnt.count : 1;
        if (regs.stage_enable.raw == AmdGpu::ShaderStageEnable::LsHsEsGs) {
            info.hw.gs.in_primitive = [&]() {
                switch (regs.tess_config.topology) {
                case AmdGpu::TessellationTopology::Point:
                    return AmdGpu::PrimitiveType::PointList;
                case AmdGpu::TessellationTopology::Line:
                    return AmdGpu::PrimitiveType::LineList;
                case AmdGpu::TessellationTopology::TriangleCw:
                case AmdGpu::TessellationTopology::TriangleCcw:
                    return AmdGpu::PrimitiveType::TriangleList;
                default:
                    UNREACHABLE();
                }
            }();
        } else {
            info.hw.gs.in_primitive = regs.primitive_type;
        }
        for (u32 stream_id = 0; stream_id < Shader::GsMaxOutputStreams; ++stream_id) {
            info.hw.gs.out_primitive[stream_id] =
                regs.vgt_gs_out_prim_type.GetPrimitiveType(stream_id);
        }
        info.hw.gs.in_vertex_data_size = regs.vgt_esgs_ring_itemsize;
        info.hw.gs.out_vertex_data_size = regs.vgt_gs_vert_itemsize[0];
        info.hw.gs.mode = regs.vgt_gs_mode.mode;
        const auto params_vc = AmdGpu::GetParams(regs.vs_program);
        info.hw.gs.vs_copy = params_vc.code;
        info.hw.gs.vs_copy_hash = params_vc.hash;
        DumpShader(info.hw.gs.vs_copy, info.hw.gs.vs_copy_hash, Shader::HwStage::Vertex, 0,
                   "copy.bin");
        break;
    }
    case HwStage::Vertex: {
        BuildCommon(regs.vs_program);
        info.hw.vs.user_clip_plane_mask = regs.clipper_control.user_clip_plane_enable;
        info.hw.vs.num_outputs = MapOutputs(info.hw.vs.outputs, regs.vs_output_control);
        info.hw.vs.emulate_depth_negative_one_to_one =
            !instance.IsDepthClipControlSupported() &&
            regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW;
        info.hw.vs.clip_disable = regs.IsClipDisabled();
        break;
    }
    case HwStage::Fragment: {
        BuildCommon(regs.ps_program);
        info.hw.fs.en_flags = regs.ps_input_ena;
        info.hw.fs.addr_flags = regs.ps_input_addr;
        info.hw.fs.num_inputs = regs.num_interp;
        info.hw.fs.front_face_all_bits = regs.barycentric_control.front_face_all_bits;
        info.hw.fs.depth_before_shader = regs.depth_shader_control.depth_before_shader;
        info.hw.fs.num_samples =
            regs.ps_input_addr.sample_coverage_ena && regs.ps_input_ena.sample_coverage_ena
                ? regs.aa_config.NumSamples()
                : 1;
        info.hw.fs.z_export_format = regs.z_export_format;
        u8 stencil_ref_export_enable = regs.depth_shader_control.stencil_op_val_export_enable |
                                       regs.depth_shader_control.stencil_test_val_export_enable;
        info.hw.fs.mrtz_mask = regs.depth_shader_control.z_export_enable |
                               (stencil_ref_export_enable << 1) |
                               (regs.depth_shader_control.mask_export_enable << 2) |
                               (regs.depth_shader_control.coverage_to_mask_enable << 3);
        const u32 sample_bits = (1u << (1u << regs.aa_config.msaa_num_samples)) - 1u;
        std::array<u16, 4> aa_mask;
        for (u32 pixel = 0; pixel < 4; ++pixel) {
            aa_mask[pixel] = regs.aa_mask.pixel[pixel] & sample_bits;
        }
        info.hw.fs.aa_mask_per_pixel =
            !std::ranges::all_of(aa_mask, [&](u16 mask) { return mask == aa_mask[0]; });
        if (info.hw.fs.aa_mask_per_pixel) {
            info.hw.fs.aa_mask = aa_mask;
        }
        const auto mrt0_export_format = regs.color_export_format.GetFormat(0);
        const bool mrt0_alpha = mrt0_export_format >= AmdGpu::ShaderExportFormat::AR_32 &&
                                mrt0_export_format <= AmdGpu::ShaderExportFormat::ABGR_32;
        info.hw.fs.alpha_to_mask_enable =
            regs.alpha_to_mask.enable && !regs.depth_shader_control.alpha_to_mask_disable &&
            mrt0_alpha &&
            (regs.color_shader_mask.GetMask(0) & AmdGpu::ColorBufferMask::ComponentA) != 0;
        info.hw.fs.coverage_to_mask_enable = regs.depth_shader_control.coverage_to_mask_enable;
        if (info.hw.fs.alpha_to_mask_enable || info.hw.fs.coverage_to_mask_enable ||
            regs.depth_shader_control.mask_export_enable) {
            info.hw.fs.msaa_num_samples = regs.aa_config.msaa_num_samples;
        }
        if (regs.depth_shader_control.mask_export_enable) {
            info.hw.fs.mask_export_num_samples = regs.depth_eqaa.mask_export_num_samples;
        }
        if (info.hw.fs.alpha_to_mask_enable || info.hw.fs.coverage_to_mask_enable) {
            info.hw.fs.alpha_to_mask_num_samples =
                std::min<u32>(regs.depth_eqaa.alpha_to_mask_num_samples, 4);
            info.hw.fs.alpha_to_mask_eqaa_disable = regs.depth_eqaa.alpha_to_mask_eqaa_disable;
            u32 offsets = 0;
            for (u32 pixel = 0; pixel < 4; ++pixel) {
                offsets |= regs.alpha_to_mask.Offset(pixel) << (3 * pixel);
            }
            info.hw.fs.alpha_to_mask_offsets = offsets;
            info.hw.fs.mrt0_export_format = mrt0_export_format;
        }
        const auto& cb0_blend = regs.blend_control[0];
        if (cb0_blend.enable) {
            info.hw.fs.dual_source_blending =
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_dst_factor) ||
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_src_factor);
            if (cb0_blend.separate_alpha_blend) {
                info.hw.fs.dual_source_blending |=
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_dst_factor) ||
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_src_factor);
            }
        } else {
            info.hw.fs.dual_source_blending = false;
        }
        const auto& ps_inputs = regs.ps_inputs;
        for (u32 i = 0; i < regs.num_interp; i++) {
            info.hw.fs.inputs[i] = {
                .param_index = u16(ps_inputs[i].input_offset),
                .is_default = u16(ps_inputs[i].use_default),
                .is_flat = u16(ps_inputs[i].flat_shade),
                .default_value = u16(ps_inputs[i].default_value),
            };
        }
        for (u32 i = 0; i < Shader::MaxColorBuffers; i++) {
            const auto& col_buf = regs.color_buffers[i];
            const auto data_format = col_buf.GetDataFmt();
            const auto num_format = col_buf.GetNumberFmt();
            // Metal seems to have an issue where 8-bit unorm/snorm/sRGB outputs to render target
            // need a bias applied to round correctly; detect and set the flag for that here.
            const auto needs_unorm_fixup = profile.needs_unorm_fixup &&
                                           (num_format == AmdGpu::NumberFormat::Unorm ||
                                            num_format == AmdGpu::NumberFormat::Snorm ||
                                            num_format == AmdGpu::NumberFormat::Srgb) &&
                                           (data_format == AmdGpu::DataFormat::Format8 ||
                                            data_format == AmdGpu::DataFormat::Format8_8 ||
                                            data_format == AmdGpu::DataFormat::Format8_8_8_8);
            info.hw.fs.color_buffers[i] = Shader::PsColorBuffer{
                .swizzle = col_buf.Swizzle().raw,
                .num_class = u16(AmdGpu::GetNumberClass(num_format)),
                .num_conversion = u16(col_buf.GetNumberConversion()),
                .export_format = u16(regs.color_export_format.GetFormat(i)),
                .blend_self_scale =
                    !col_buf.info.blend_bypass && regs.blend_control[i].NeedsSelfScale(),
                .needs_unorm_fixup = needs_unorm_fixup,
            };
        }
        // Lowered user clip planes ride the same emulation path as guest-exported distances, so
        // the fragment side arms whenever the hardware vertex stage lowers them, keeping its input
        // locations in sync with the shifted vertex outputs.
        const bool lowers_user_clip_planes =
            regs.clipper_control.user_clip_plane_enable &&
            !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Geometry));
        info.hw.fs.clip_distance_emulation =
            ((regs.vs_output_control.clip_distance_enable &&
              !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Local))) ||
             lowers_user_clip_planes) &&
            profile.needs_clip_distance_emulation;
        break;
    }
    case HwStage::Compute: {
        const auto& cs_pgm = liverpool->GetCsRegs();
        info.props.num_user_data = cs_pgm.settings.num_user_regs;
        info.props.num_allocated_vgprs = cs_pgm.settings.num_vgprs * 4;
        info.props.fp_denorm_mode32 = cs_pgm.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = cs_pgm.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = cs_pgm.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = cs_pgm.settings.fp_round_mode64;
        info.props.dx10_clamp = cs_pgm.settings.dx10_clamp;
        info.hw.cs.workgroup_size = {cs_pgm.num_thread_x.full, cs_pgm.num_thread_y.full,
                                     cs_pgm.num_thread_z.full};
        info.hw.cs.tgid_enable = {cs_pgm.IsTgidEnabled(0), cs_pgm.IsTgidEnabled(1),
                                  cs_pgm.IsTgidEnabled(2)};
        info.hw.cs.shared_memory_size = cs_pgm.SharedMemSize();
        break;
    }
    default:
        break;
    }
    switch (l_stage) {
    case SwStage::Vertex:
        info.sw.vs.step_rate_0 = regs.vgt_instance_step_rate_0;
        info.sw.vs.step_rate_1 = regs.vgt_instance_step_rate_1;
        info.sw.vs.vertex_sgpr_offset = draw_indirect_params.vertex_sgpr_offset;
        info.sw.vs.instance_sgpr_offset = draw_indirect_params.instance_sgpr_offset;
        info.sw.vs.is_indirect = draw_indirect_params.is_indirect;
        info.sw.vs.tess_emulated_primitive =
            regs.primitive_type == AmdGpu::PrimitiveType::RectList ||
            regs.primitive_type == AmdGpu::PrimitiveType::QuadList;
        break;
    case SwStage::TessellationControl: {
        info.sw.tcs.num_input_control_points = regs.ls_hs_config.hs_input_control_points;
        info.sw.tcs.num_threads = regs.ls_hs_config.hs_output_control_points;
        info.sw.tcs.tess_type = regs.tess_config.type;
        info.sw.tcs.offchip_lds_enable = regs.hs_program.settings.oc_lds_en;
        break;
    }
    case SwStage::TessellationEval: {
        info.sw.tes.tess_type = regs.tess_config.type;
        info.sw.tes.tess_topology = regs.tess_config.topology;
        info.sw.tes.tess_partitioning = regs.tess_config.partitioning;
        break;
    }
    default:
        break;
    }
    return info;
}

PipelineCache::PipelineCache(const Instance& instance_, Scheduler& scheduler_,
                             AmdGpu::Liverpool* liverpool_, u32 sparse_page_shift)
    : instance{instance_}, scheduler{scheduler_}, liverpool{liverpool_},
      desc_heap{instance, scheduler.GetWorkSemaphore(), DescriptorHeapSizes} {
    const auto& vk12_props = instance.GetVk12Properties();
    profile = Shader::Profile{
        .max_viewport_width = instance.GetMaxViewportWidth(),
        .max_viewport_height = instance.GetMaxViewportHeight(),
        .max_shared_memory_size = instance.MaxComputeSharedMemorySize(),
        .supported_spirv = SpirvVersion1_6,
        .subgroup_size = instance.SubgroupSize(),
        .required_wave64_stages =
            static_cast<u32>(static_cast<VkShaderStageFlags>(instance.RequiredWave64Stages())),
        .sparse_page_shift = sparse_page_shift,
        .support_int8 = instance.IsShaderInt8Supported(),
        .support_int16 = instance.IsShaderInt16Supported(),
        .support_int64 = instance.IsShaderInt64Supported(),
        .support_float16 = instance.IsShaderFloat16Supported(),
        .support_float64 = instance.IsShaderFloat64Supported(),
        .supports_denorm_behavior_independence =
            vk12_props.denormBehaviorIndependence != vk::ShaderFloatControlsIndependence::eNone,
        .supports_rounding_mode_independence =
            vk12_props.roundingModeIndependence != vk::ShaderFloatControlsIndependence::eNone,
        .support_fp16_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat16),
        .support_fp16_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat16),
        .support_fp16_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat16),
        .support_fp32_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat32),
        .support_fp32_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat32),
        .support_fp32_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat32),
        .support_fp64_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat64),
        .support_fp64_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat64),
        .support_fp64_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat64),
        .support_fp16_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat16),
        .support_fp32_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat32),
        .support_fp64_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat64),
        .supports_image_load_store_lod = instance_.IsImageLoadStoreLodSupported(),
        .supports_shader_resource_min_lod = instance_.IsShaderResourceMinLodSupported(),
        .supports_native_cube_calc = instance_.IsAmdGcnShaderSupported(),
        .supports_trinary_minmax = instance_.IsAmdShaderTrinaryMinMaxSupported(),
        .supports_buffer_fp32_atomic_min_max =
            instance_.IsShaderAtomicFloatBuffer32MinMaxSupported(),
        .supports_image_fp32_atomic_min_max = instance_.IsShaderAtomicFloatImage32MinMaxSupported(),
        .supports_shared_fp32_atomic_min_max =
            instance_.IsShaderAtomicFloatShared32MinMaxSupported(),
        .supports_buffer_int64_atomics = instance_.IsBufferInt64AtomicsSupported(),
        .supports_shared_int64_atomics = instance_.IsSharedInt64AtomicsSupported(),
        .supports_workgroup_explicit_memory_layout =
            instance_.IsWorkgroupMemoryExplicitLayoutSupported(),
        .supports_amd_shader_explicit_vertex_parameter =
            instance_.IsAmdShaderExplicitVertexParameterSupported(),
        .supports_fragment_shader_barycentric = instance_.IsFragmentShaderBarycentricSupported(),
        .supports_shader_subgroup_clock = instance_.IsShaderSubgroupClockSupported(),
        .needs_manual_interpolation = instance.IsFragmentShaderBarycentricSupported() &&
                                      instance.GetDriverID() == vk::DriverId::eNvidiaProprietary,
        .needs_lds_barriers = instance.GetDriverID() == vk::DriverId::eNvidiaProprietary ||
                              instance.GetDriverID() == vk::DriverId::eMesaKosmickrisp,
        .needs_buffer_offsets = instance.StorageMinAlignment() > 4,
        .needs_unorm_fixup = instance.GetDriverID() == vk::DriverId::eMesaKosmickrisp,
        .needs_clip_distance_emulation = instance.GetDriverID() == vk::DriverId::eNvidiaProprietary,
        .supports_shader_stencil_export = instance_.IsShaderStencilExportSupported(),
        .fast_shader_math = EmulatorSettings.IsFastShaderMath(),
        .support_bda = instance_.IsBufferDeviceAddressSupported(),
    };
    WarmUp();

    auto [cache_result, cache] = instance.GetDevice().createPipelineCacheUnique({});
    ASSERT_MSG(cache_result == vk::Result::eSuccess, "Failed to create pipeline cache: {}",
               vk::to_string(cache_result));
    pipeline_cache = std::move(cache);
}

PipelineCache::~PipelineCache() = default;

GraphicsPipelineResult PipelineCache::GetGraphicsPipeline(const DrawIndirectParams params) {
    draw_indirect_params = params;
    bool requires_virtual_execution = false;
    if (!RefreshGraphicsKey(requires_virtual_execution)) {
        return {.requires_virtual_execution = requires_virtual_execution};
    }
    const auto [it, is_new] = graphics_pipelines.try_emplace(graphics_key);
    if (is_new) {
        const auto pipeline_hash = std::hash<GraphicsPipelineKey>{}(graphics_key);
        LOG_INFO(Render_Vulkan, "Compiling graphics pipeline {:#x}", pipeline_hash);

        GraphicsPipeline::SerializationSupport sdata{};
        it.value() = std::make_unique<GraphicsPipeline>(
            instance, scheduler, desc_heap, profile, graphics_key, *pipeline_cache, infos,
            runtime_infos, fetch_shader, modules, sdata, false);

        RegisterPipelineData(graphics_key, pipeline_hash, sdata);
        ++num_new_pipelines;

        if (EmulatorSettings.IsShaderCollect()) {
            for (auto stage = 0; stage < MaxShaderStages; ++stage) {
                if (infos[stage]) {
                    auto& m = modules[stage];
                    module_related_pipelines[m].emplace_back(graphics_key);
                }
            }
        }
    }
    return {.pipeline = it->second.get()};
}

const ComputePipeline* PipelineCache::GetComputePipeline() {
    if (!RefreshComputeKey()) {
        return nullptr;
    }
    const auto [it, is_new] = compute_pipelines.try_emplace(compute_key);
    if (is_new) {
        const auto pipeline_hash = std::hash<ComputePipelineKey>{}(compute_key);
        LOG_INFO(Render_Vulkan, "Compiling compute pipeline {:#x}", pipeline_hash);

        ComputePipeline::SerializationSupport sdata{};
        it.value() = std::make_unique<ComputePipeline>(instance, scheduler, desc_heap, profile,
                                                       *pipeline_cache, compute_key, *infos[0],
                                                       modules[0], sdata, false);
        RegisterPipelineData(compute_key, sdata);
        ++num_new_pipelines;

        if (EmulatorSettings.IsShaderCollect()) {
            auto& m = modules[0];
            module_related_pipelines[m].emplace_back(compute_key);
        }
    }
    return it->second.get();
}

bool PipelineCache::RefreshGraphicsKey(bool& requires_virtual_execution) {
    std::memset(&graphics_key, 0, sizeof(GraphicsPipelineKey));
    const auto& regs = liverpool->regs;
    const auto& output_control = regs.vs_output_control;
    const bool misc_outputs_requested = output_control.use_vtx_point_size ||
                                        output_control.use_vtx_edge_flag ||
                                        output_control.use_vtx_render_target_idx ||
                                        output_control.use_vtx_viewport_idx ||
                                        output_control.use_vtx_kill_flag ||
                                        output_control.use_vtx_gs_cut_flag;
    const u32 distance_mask = output_control.clip_distance_enable |
                              output_control.cull_distance_enable;
    // MISC.{y,z} each carry one guest export. MapOutputs cannot preserve two
    // meanings in the same component; its priority would otherwise silently
    // discard either GS-cut/edge or render-target/kill state.
    if ((!output_control.vs_out_misc_enable && misc_outputs_requested) ||
        (output_control.use_vtx_edge_flag && output_control.use_vtx_gs_cut_flag) ||
        (output_control.use_vtx_kill_flag && output_control.use_vtx_render_target_idx) ||
        output_control.vs_out_misc_side_bus_ena ||
        (output_control.clip_distance_enable & output_control.cull_distance_enable) ||
        (bool(output_control.vs_out_ccdist0_enable) != bool(distance_mask & 0x0fu)) ||
        (bool(output_control.vs_out_ccdist1_enable) != bool(distance_mask & 0xf0u))) {
        requires_virtual_execution = true;
        return false;
    }
    if (!magic_enum::enum_contains(regs.primitive_type)) {
        requires_virtual_execution = true;
        return false;
    }
    // These guest topologies have no faithful Vulkan primitive equivalent.
    // Route them through the virtual primitive assembler, which expands the
    // guest topology before running the Wave64 stage replay.  Keeping this
    // gate at pipeline-key construction prevents a native fallback from
    // silently interpreting the same vertex stream with different winding or
    // adjacency semantics.
    switch (regs.primitive_type) {
    case AmdGpu::PrimitiveType::LineLoop:
    case AmdGpu::PrimitiveType::RectList:
    case AmdGpu::PrimitiveType::QuadList:
    case AmdGpu::PrimitiveType::QuadStrip:
    case AmdGpu::PrimitiveType::Polygon:
    case AmdGpu::PrimitiveType::AdjLineList:
    case AmdGpu::PrimitiveType::AdjLineStrip:
    case AmdGpu::PrimitiveType::AdjTriangleList:
    case AmdGpu::PrimitiveType::AdjTriangleStrip:
        requires_virtual_execution = true;
        return false;
    default:
        break;
    }
    if (regs.stage_enable.hs_en &&
        regs.tess_config.partitioning == AmdGpu::TessellationPartitioning::Pow2) {
        // Vulkan has no Pow2 tessellation execution mode. The native backend
        // would otherwise silently substitute integer spacing; use the
        // virtual tessellation path that retains this guest partitioning.
        requires_virtual_execution = true;
        return false;
    }
    if (regs.stage_enable.hs_en &&
        (!magic_enum::enum_contains(regs.tess_config.type) ||
         !magic_enum::enum_contains(regs.tess_config.partitioning) ||
         !magic_enum::enum_contains(regs.tess_config.topology))) {
        requires_virtual_execution = true;
        return false;
    }
    if (regs.color_control.rop3 == AmdGpu::ColorControl::LogicOp::BrushXor) {
        // Vulkan's logic-op XOR has no brush input and is not equivalent to
        // the guest ROP3 operation.  Do not let liverpool_to_vk silently
        // substitute it for BrushXor.
        requires_virtual_execution = true;
        return false;
    }
    // These guest packed integer formats share Vulkan's normalized 16-bit
    // physical attachment formats. A native color export would normalize the
    // fragment values and make integer range checks impossible, so force the
    // draw through the raw-word virtual merger. That path has codecs for each
    // admitted number format and rejects unsupported blends before writes.
    for (u32 target = 0; target < AmdGpu::NUM_COLOR_BUFFERS; ++target) {
        const auto& color = regs.color_buffers[target];
        if (!color || !(regs.color_target_mask.GetMask(target) &
                        regs.color_shader_mask.GetMask(target)))
            continue;
        const auto data_format = color.GetDataFmt();
        const auto number_format = color.GetNumberFmt();
        const bool packed_integer =
            data_format == AmdGpu::DataFormat::Format5_6_5 ||
            data_format == AmdGpu::DataFormat::Format1_5_5_5 ||
            data_format == AmdGpu::DataFormat::Format5_5_5_1 ||
            data_format == AmdGpu::DataFormat::Format4_4_4_4;
        if (packed_integer && (number_format == AmdGpu::NumberFormat::Uint ||
                              number_format == AmdGpu::NumberFormat::Sint)) {
            requires_virtual_execution = true;
            return false;
        }
    }
    if (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid()) {
        const auto unsupported_stencil_op = [](const AmdGpu::StencilFunc op) {
            switch (op) {
            case AmdGpu::StencilFunc::Ones:
            case AmdGpu::StencilFunc::And:
            case AmdGpu::StencilFunc::Or:
            case AmdGpu::StencilFunc::Xor:
            case AmdGpu::StencilFunc::Nand:
            case AmdGpu::StencilFunc::Nor:
            case AmdGpu::StencilFunc::Xnor:
                return true;
            default:
                return false;
            }
        };
        const auto uses_op_value = [](const AmdGpu::StencilFunc fail,
                                      const AmdGpu::StencilFunc zpass,
                                      const AmdGpu::StencilFunc zfail) {
            return fail == AmdGpu::StencilFunc::ReplaceOp ||
                   zpass == AmdGpu::StencilFunc::ReplaceOp ||
                   zfail == AmdGpu::StencilFunc::ReplaceOp;
        };
        const auto conflicting_replace = [](const AmdGpu::CompareFunc compare,
                                            const AmdGpu::StencilRefMask& ref) {
            return compare != AmdGpu::CompareFunc::Never &&
                   compare != AmdGpu::CompareFunc::Always &&
                   ref.stencil_test_val != ref.stencil_op_val;
        };
        const auto& sc = regs.stencil_control;
        const bool front_unsupported =
            unsupported_stencil_op(sc.stencil_fail_front) ||
            unsupported_stencil_op(sc.stencil_zfail_front) ||
            unsupported_stencil_op(sc.stencil_zpass_front) ||
            (uses_op_value(sc.stencil_fail_front, sc.stencil_zpass_front,
                           sc.stencil_zfail_front) &&
             conflicting_replace(regs.depth_control.stencil_ref_func,
                                 regs.stencil_ref_front));
        const bool back_unsupported =
            regs.depth_control.backface_enable &&
            (unsupported_stencil_op(sc.stencil_fail_back) ||
             unsupported_stencil_op(sc.stencil_zfail_back) ||
             unsupported_stencil_op(sc.stencil_zpass_back) ||
             (uses_op_value(sc.stencil_fail_back, sc.stencil_zpass_back,
                            sc.stencil_zfail_back) &&
              conflicting_replace(regs.depth_control.stencil_bf_func,
                                  regs.stencil_ref_back));
        if (front_unsupported || back_unsupported) {
            // Native Vulkan state cannot represent these guest operations or
            // two distinct test/replace references.  The virtual merger has
            // the guest bitwise operations and applies the references per
            // operation.
            requires_virtual_execution = true;
            return false;
        }
    }
    const auto nontrivial_blend_factor = [](const AmdGpu::BlendControl::BlendFactor factor) {
        return factor != AmdGpu::BlendControl::BlendFactor::Zero &&
               factor != AmdGpu::BlendControl::BlendFactor::One;
    };
    const auto unsupported_min_max_blend = [&](const AmdGpu::BlendControl& blend) {
        if (!blend.enable)
            return false;
        const bool color_min_max =
            blend.color_func == AmdGpu::BlendControl::BlendFunc::Min ||
            blend.color_func == AmdGpu::BlendControl::BlendFunc::Max;
        const bool alpha_min_max =
            blend.alpha_func == AmdGpu::BlendControl::BlendFunc::Min ||
            blend.alpha_func == AmdGpu::BlendControl::BlendFunc::Max;
        // The native shader has a dedicated, already-reviewed lowering for
        // the RGB SrcColor/DstColor self-scale case.  Other non-trivial
        // factors are left to Vulkan's min/max operation and are not
        // equivalent to the guest's factor-scaled result.
        const bool color_unsupported =
            color_min_max && !blend.NeedsSelfScale() &&
            (nontrivial_blend_factor(blend.color_src_factor) ||
             nontrivial_blend_factor(blend.color_dst_factor));
        const bool alpha_unsupported =
            blend.separate_alpha_blend && alpha_min_max &&
            (nontrivial_blend_factor(blend.alpha_src_factor) ||
             nontrivial_blend_factor(blend.alpha_dst_factor));
        return color_unsupported || alpha_unsupported;
    };
    for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        const auto& color_buffer = regs.color_buffers[cb];
        if (color_buffer &&
            (regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb)) &&
            !color_buffer.info.blend_bypass &&
            unsupported_min_max_blend(regs.blend_control[cb])) {
            // The virtual merger evaluates the factors before MIN/MAX.  Do
            // not compile a native pipeline that silently drops that scale.
            requires_virtual_execution = true;
            return false;
        }
    }
    // Fixed-function user clip planes are evaluated after the final position
    // export. Native Vulkan lowering cannot safely combine them with a shader
    // that also owns guest ClipDistance exports, so route the complete draw to
    // the virtual rasterizer, which evaluates both plane sets together.
    if (regs.clipper_control.user_clip_plane_enable) {
        requires_virtual_execution = true;
        return false;
    }
    auto& key = graphics_key;

    const bool db_enabled = regs.depth_buffer.DepthValid() || regs.depth_buffer.StencilValid();

    key.z_format = regs.depth_buffer.DepthValid() ? regs.depth_buffer.z_info.format
                                                  : AmdGpu::DepthBuffer::ZFormat::Invalid;
    key.stencil_format = regs.depth_buffer.StencilValid()
                             ? regs.depth_buffer.stencil_info.format
                             : AmdGpu::DepthBuffer::StencilFormat::Invalid;
    key.depth_clamp_enable = !regs.depth_render_override.disable_viewport_clamp;
    key.depth_clip_enable = regs.clipper_control.ZclipEnable();
    key.clip_space = regs.clipper_control.clip_space;
    key.provoking_vtx_last = regs.polygon_control.provoking_vtx_last;
    key.prim_type = regs.primitive_type;
    key.polygon_mode = regs.polygon_control.PolyMode();
    key.patch_control_points =
        regs.stage_enable.hs_en ? regs.ls_hs_config.hs_input_control_points : 0;
    key.logic_op = regs.color_control.rop3;
    key.depth_samples = db_enabled ? regs.depth_buffer.NumSamples() : 1;
    key.num_samples = key.depth_samples;
    key.sample_mask = 0;
    for (const u16 pixel_mask : regs.aa_mask.pixel) {
        key.sample_mask |= pixel_mask;
    }
    key.cb_shader_mask = regs.color_shader_mask;

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;

    // First pass to fill render target information needed by shader recompiler
    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !skip_cb_binding; ++cb) {
        const auto& col_buf = regs.color_buffers[cb];
        if (!col_buf ||
            !(regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb))) {
            // No attachment bound or writing to it is disabled.
            continue;
        }

        // Fill color target information
        key.color_buffers[cb] = ColorBuffer{
            .data_format = u16(col_buf.GetDataFmt()),
            .num_format = u16(col_buf.GetNumberFmt()),
            .blend_self_scale =
                !col_buf.info.blend_bypass && regs.blend_control[cb].NeedsSelfScale(),
        };
    }

    // Compile and bind shader stages
    if (!RefreshGraphicsStages(requires_virtual_execution)) {
        return false;
    }

    // Second pass to mask out render targets not written by shader and fill remaining info
    u8 color_samples = 0;
    bool all_color_samples_same = true;
    for (s32 cb = 0; cb < key.num_color_attachments && !skip_cb_binding; ++cb) {
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask =
            regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb);
        if (!col_buf || !target_mask) {
            continue;
        }
        if ((key.mrt_mask & (1u << cb)) == 0) {
            std::memset(&key.color_buffers[cb], 0, sizeof(Shader::PsColorBuffer));
            continue;
        }

        // Fill color blending information
        if (regs.blend_control[cb].enable && !col_buf.info.blend_bypass) {
            key.blend_controls[cb] = regs.blend_control[cb];
        }

        // Apply swizzle to target mask
        key.write_masks[cb] = vk::ColorComponentFlags{col_buf.Swizzle().ApplyMask(target_mask)};

        // Fill color samples
        const u8 prev_color_samples = std::exchange(color_samples, col_buf.NumSamples());
        all_color_samples_same &= color_samples == prev_color_samples || prev_color_samples == 0;
        key.color_samples[cb] = color_samples;
        key.num_samples = std::max(key.num_samples, color_samples);
    }

    const auto sample_count_bit = [](u32 samples) -> vk::SampleCountFlags {
        switch (samples) {
        case 1:
            return vk::SampleCountFlagBits::e1;
        case 2:
            return vk::SampleCountFlagBits::e2;
        case 4:
            return vk::SampleCountFlagBits::e4;
        case 8:
            return vk::SampleCountFlagBits::e8;
        case 16:
            return vk::SampleCountFlagBits::e16;
        default:
            return {};
        }
    };
    const auto supports_samples = [&](u32 samples, vk::SampleCountFlags supported) {
        const auto bit = sample_count_bit(samples);
        return bit && (supported & bit);
    };
    if (db_enabled && !supports_samples(key.depth_samples, instance.GetDepthSampleCounts())) {
        requires_virtual_execution = true;
        return false;
    }
    for (const u8 samples : key.color_samples) {
        if (samples && !supports_samples(samples, instance.GetColorSampleCounts())) {
            requires_virtual_execution = true;
            return false;
        }
    }

    // Native Vulkan cannot represent these mixed guest attachment counts. Do
    // not replace them with the depth count: that changes sample addressing
    // and the fragment shader's sample mask semantics.
    if (color_samples != 0) {
        const bool depth_mismatch = db_enabled && color_samples != key.depth_samples;
        if (!all_color_samples_same && !instance.IsMixedAnySamplesSupported() ||
            all_color_samples_same && depth_mismatch && !instance.IsMixedDepthSamplesSupported()) {
            requires_virtual_execution = true;
            return false;
        }
    }

    if (db_enabled) {
        const auto depth_format = LiverpoolToVK::DepthFormat(key.z_format, key.stencil_format);
        const auto supported_depth =
            instance.GetSupportedFormat(depth_format,
                                        vk::FormatFeatureFlagBits2::eDepthStencilAttachment);
        if (!instance.IsFormatSupported(supported_depth,
                                        vk::FormatFeatureFlagBits2::eDepthStencilAttachment)) {
            requires_virtual_execution = true;
            return false;
        }
    }
    for (u32 cb = 0; cb < key.num_color_attachments; ++cb) {
        const auto& color_buffer = regs.color_buffers[cb];
        if (!color_buffer || !(key.mrt_mask & (1u << cb))) {
            continue;
        }
        const auto format =
            LiverpoolToVK::SurfaceFormat(color_buffer.GetDataFmt(), color_buffer.GetNumberFmt());
        const auto supported_color =
            instance.GetSupportedFormat(format, vk::FormatFeatureFlagBits2::eColorAttachment);
        if (!instance.IsFormatSupported(supported_color,
                                        vk::FormatFeatureFlagBits2::eColorAttachment)) {
            requires_virtual_execution = true;
            return false;
        }
    }

    return true;
}

bool PipelineCache::RefreshGraphicsStages(bool& requires_virtual_execution) {
    const auto& regs = liverpool->regs;
    auto& key = graphics_key;
    fetch_shader = nullptr;

    Shader::Backend::Bindings binding{};
    bool compilation_failed = false;
    const auto bind_stage = [&](HwStage stage_in, SwStage stage_out) -> bool {
        const auto stage_in_idx = static_cast<u32>(stage_in);
        const auto stage_out_idx = static_cast<u32>(stage_out);
        if (!regs.stage_enable.IsStageEnabled(stage_in_idx)) {
            key.stage_hashes[stage_out_idx] = 0;
            infos[stage_out_idx] = nullptr;
            return false;
        }

        const auto* pgm = regs.ProgramForStage(stage_in_idx);
        if (!pgm || !pgm->Address<u32*>()) {
            key.stage_hashes[stage_out_idx] = 0;
            infos[stage_out_idx] = nullptr;
            return false;
        }

        const auto params = AmdGpu::GetParams(*pgm);
        const auto result = GetProgram(stage_in, stage_out, params, binding);
        infos[stage_out_idx] = result.info;
        modules[stage_out_idx] = result.module;
        key.stage_hashes[stage_out_idx] = result.permutation_hash;
        requires_virtual_execution |= result.requires_virtual_execution;
        compilation_failed |= !result.module;
        return bool(result.module);
    };

    infos.fill(nullptr);
    modules.fill(nullptr);

    bind_stage(HwStage::Fragment, SwStage::Fragment);
    if (compilation_failed) {
        return false;
    }

    const auto* fs_info = infos[static_cast<u32>(SwStage::Fragment)];
    key.mrt_mask = fs_info ? fs_info->mrt_mask : 0u;
    key.num_color_attachments = std::bit_width(key.mrt_mask);

    const bool geometry_stage =
        regs.stage_enable.raw == AmdGpu::ShaderStageEnable::EsGs ||
        regs.stage_enable.raw == AmdGpu::ShaderStageEnable::LsHsEsGs;
    const bool geometry_streams_need_virtual = geometry_stage &&
        (regs.vgt_strmout_config.rast_stream != 0 ||
         regs.vgt_strmout_config.use_rast_stream_mask ||
         regs.vgt_strmout_config.streamout_0_en ||
         regs.vgt_strmout_config.streamout_1_en ||
         regs.vgt_strmout_config.streamout_2_en ||
         regs.vgt_strmout_config.streamout_3_en ||
         regs.vgt_strmout_buffer_config.raw);

    switch (regs.stage_enable.raw) {
    case AmdGpu::ShaderStageEnable::VgtStages::EsGs:
        if (!instance.IsGeometryStageSupported()) {
            requires_virtual_execution = true;
            return false;
        }
        if (regs.vgt_gs_mode.onchip || geometry_streams_need_virtual) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            // The native Vulkan geometry path cannot preserve the guest
            // on-chip ring or stream-output side effects.  Do not report a
            // plain compilation miss: the caller must select the virtual
            // geometry replay path for this draw.
            requires_virtual_execution = true;
            return false;
        }
        if (!bind_stage(HwStage::Export, SwStage::Vertex)) {
            return false;
        }
        if (!bind_stage(HwStage::Geometry, SwStage::Geometry)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHs:
        if (!instance.IsTessellationSupported()) {
            requires_virtual_execution = true;
            return false;
        }
        if (!bind_stage(HwStage::Hull, SwStage::TessellationControl)) {
            return false;
        }
        if (!bind_stage(HwStage::Vertex, SwStage::TessellationEval)) {
            return false;
        }
        if (!bind_stage(HwStage::Local, SwStage::Vertex)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHsEsGs:
        if (!instance.IsTessellationSupported() || !instance.IsGeometryStageSupported()) {
            requires_virtual_execution = true;
            return false;
        }
        if (regs.vgt_gs_mode.onchip || geometry_streams_need_virtual) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            requires_virtual_execution = true;
            return false;
        }
        if (!bind_stage(HwStage::Hull, SwStage::TessellationControl)) {
            return false;
        }
        if (!bind_stage(HwStage::Export, SwStage::TessellationEval)) {
            return false;
        }
        if (!bind_stage(HwStage::Local, SwStage::Vertex)) {
            return false;
        }
        if (!bind_stage(HwStage::Geometry, SwStage::Geometry)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::Vs:
        bind_stage(HwStage::Vertex, SwStage::Vertex);
        if (compilation_failed) {
            return false;
        }
        break;
    default:
        LOG_WARNING(Render_Vulkan, "unimplemented shader stage {}", (u32)regs.stage_enable.raw);
        // Do not let an unknown stage configuration look like a normal
        // pipeline cache miss.  The caller must give the virtual graphics
        // path an opportunity to interpret the guest state or reject it
        // explicitly.
        requires_virtual_execution = true;
        return false;
    }

    const auto* vs_info = infos[static_cast<u32>(SwStage::Vertex)];
    if (vs_info && fetch_shader && !instance.IsVertexInputDynamicState()) {
        // Without vertex input dynamic state, the pipeline needs to specialize on format.
        // Stride will still be handled outside the pipeline using dynamic state.
        u32 vertex_binding = 0;
        for (const auto& attrib : fetch_shader->attributes) {
            const auto& buffer = attrib.GetSharp(*vs_info);
            ASSERT_MSG(vertex_binding < MaxVertexBufferCount,
                       "Vertex attribute binding count exceeded limit: {} >= {}", vertex_binding,
                       MaxVertexBufferCount);
            key.vertex_buffer_formats[vertex_binding++] =
                Vulkan::LiverpoolToVK::SurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
        }
    }

    return true;
}

bool PipelineCache::RefreshComputeKey() {
    Shader::Backend::Bindings binding{};
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto cs_params = AmdGpu::GetParams(cs_pgm);
    const auto result = GetProgram(HwStage::Compute, SwStage::Compute, cs_params, binding);
    infos[0] = result.info;
    modules[0] = result.module;
    compute_key.value = result.permutation_hash;
    return bool(result.module);
}

// Keep compiler width and pipeline required-size flags in agreement for every stage.
static Shader::Profile EffectiveStageProfile(const Shader::Profile& base, SwStage stage) {
    auto effective = base;
    vk::ShaderStageFlagBits bit{};
    switch (stage) {
    case SwStage::Fragment:
        bit = vk::ShaderStageFlagBits::eFragment;
        break;
    case SwStage::TessellationControl:
        bit = vk::ShaderStageFlagBits::eTessellationControl;
        break;
    case SwStage::TessellationEval:
        bit = vk::ShaderStageFlagBits::eTessellationEvaluation;
        break;
    case SwStage::Vertex:
        bit = vk::ShaderStageFlagBits::eVertex;
        break;
    case SwStage::Geometry:
        bit = vk::ShaderStageFlagBits::eGeometry;
        break;
    case SwStage::Compute:
        bit = vk::ShaderStageFlagBits::eCompute;
        break;
    default:
        return effective;
    }
    if (base.required_wave64_stages & static_cast<u32>(bit)) {
        effective.subgroup_size = 64;
    }
    return effective;
}

vk::ShaderModule PipelineCache::CompileModule(Shader::Info& info, Shader::RuntimeInfo& runtime_info,
                                              const std::span<const u32>& code, size_t perm_idx,
                                              Shader::Backend::Bindings& binding) {
    LOG_INFO(Render_Vulkan, "Compiling {} shader {:#x} {}", info.hw_stage, info.pgm_hash,
             perm_idx != 0 ? "(permutation)" : "");
    DumpShader(code, info.pgm_hash, info.hw_stage, perm_idx, "bin");

    const auto stage_profile = EffectiveStageProfile(profile, info.sw_stage);
    const auto ir_program =
        Shader::TranslateProgram(code, pools, info, runtime_info, stage_profile);
    if (info.user_data_read_failed) {
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        LOG_ERROR(Render_Vulkan, "Cannot read guest shader descriptor data for {} shader {:#x}",
                  info.hw_stage, info.pgm_hash);
    }
    if (info.requires_virtual_execution) {
        // Translation can reject a native-only semantic while still producing a partial IR for
        // diagnostics. Never turn that partial program into a usable Vulkan module: the caller
        // must select the Wave64 virtual executor, which is the only path that owns the rejected
        // guest semantics.
        info.translation_failed = true;
        LOG_INFO(Render_Vulkan,
                 "Using virtual execution for {} shader {:#x} after native admission rejection",
                 info.hw_stage, info.pgm_hash);
    }
    if (info.translation_failed) {
        LOG_ERROR(Render_Vulkan, "Cannot compile {} shader {:#x}", info.hw_stage, info.pgm_hash);
        return {};
    }
    auto spv = Shader::Backend::SPIRV::EmitSPIRV(stage_profile, runtime_info, ir_program, binding);
    DumpShader(spv, info.pgm_hash, info.hw_stage, perm_idx, "spv");

    vk::ShaderModule module;

    auto patch = GetShaderPatch(info.pgm_hash, info.hw_stage, perm_idx, "spv");
    const bool is_patched = patch && EmulatorSettings.IsPatchShaders();
    if (is_patched) {
        LOG_INFO(Loader, "Loaded patch for {} shader {:#x}", info.hw_stage, info.pgm_hash);
        module = CompileSPV(*patch, instance.GetDevice());
    } else {
        module = CompileSPV(spv, instance.GetDevice());
    }
    if (!module) {
        // A module failure is an admission failure, not an ordinary pipeline
        // miss.  Keep the program out of the native cache and let the caller
        // retry the draw/dispatch through the Wave64 virtual executor.
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        LOG_ERROR(Render_Vulkan,
                  "Cannot create Vulkan module for {} shader {:#x}; using virtual execution",
                  info.hw_stage, info.pgm_hash);
        return {};
    }

    RegisterShaderBinary(std::move(spv), info.pgm_hash, perm_idx);

    const auto name = GetShaderName(info.hw_stage, info.pgm_hash, perm_idx);
    Vulkan::SetObjectName(instance.GetDevice(), module, name);
    if (EmulatorSettings.IsShaderCollect()) {
        DebugState.CollectShader(name, info.sw_stage, module, spv, code,
                                 patch ? *patch : std::span<const u32>{}, is_patched);
    }
    return module;
}

PipelineCache::ProgramResult PipelineCache::GetProgram(HwStage hw_stage, SwStage sw_stage,
                                                        const Shader::ShaderParams& params,
                                                        Shader::Backend::Bindings& binding) {
    auto runtime_info = BuildRuntimeInfo(hw_stage, sw_stage);
    const auto stage_profile = EffectiveStageProfile(profile, sw_stage);
    auto [it_pgm, new_program] = program_cache.try_emplace(params.hash);
    if (new_program) {
        it_pgm.value() = std::make_unique<Program>(hw_stage, sw_stage, params);
        auto& program = it_pgm.value();
        auto start = binding;
        const auto module = CompileModule(program->info, runtime_info, params.code, 0, binding);
        if (!module) {
            const bool requires_virtual_execution = program->info.requires_virtual_execution;
            program_cache.erase(it_pgm);
            return {.requires_virtual_execution = requires_virtual_execution};
        }
        auto spec = Shader::StageSpecialization(program->info, runtime_info, stage_profile, start);
        if (program->info.user_data_read_failed) {
            program->info.translation_failed = true;
            program->info.requires_virtual_execution = true;
            program_cache.erase(it_pgm);
            return {.requires_virtual_execution = true};
        }
        const auto perm_hash = HashCombine(params.hash, 0);

        RegisterShaderMeta(program->info, spec.fetch_shader_data, spec, perm_hash, 0);
        program->AddPermut(module, std::move(spec));
        if (auto& fetch = program->modules[0].spec.fetch_shader_data; !fetch.Empty()) {
            fetch_shader = &fetch;
        }
        return {&program->info, module, perm_hash};
    }

    auto& program = it_pgm.value();
    auto& info = program->info;
    info.pgm_base = params.Base(); // Needs to be actualized for inline cbuffer address fixup
    info.user_data = params.user_data;
    info.RefreshFlatBuf();
    auto spec = Shader::StageSpecialization(info, runtime_info, stage_profile, binding);
    if (info.user_data_read_failed) {
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        program_cache.erase(it_pgm);
        return {.requires_virtual_execution = true};
    }

    size_t perm_idx = program->modules.size();
    u64 perm_hash = HashCombine(params.hash, perm_idx);

    vk::ShaderModule module{};

    const auto it = std::ranges::find(program->modules, spec, &Program::Module::spec);
    if (it == program->modules.end()) {
        auto new_info = Shader::Info(hw_stage, sw_stage, params);
        module = CompileModule(new_info, runtime_info, params.code, perm_idx, binding);
        if (!module) {
            return {.requires_virtual_execution = new_info.requires_virtual_execution};
        }

        RegisterShaderMeta(info, spec.fetch_shader_data, spec, perm_hash, perm_idx);
        program->AddPermut(module, std::move(spec));
    } else {
        info.AddBindings(binding);
        module = it->module;
        perm_idx = std::distance(program->modules.begin(), it);
        perm_hash = HashCombine(params.hash, perm_idx);
    }
    if (auto& fetch = program->modules[perm_idx].spec.fetch_shader_data; !fetch.Empty()) {
        fetch_shader = &fetch;
    }
    return {&program->info, module, perm_hash};
}

std::optional<vk::ShaderModule> PipelineCache::ReplaceShader(vk::ShaderModule module,
                                                             std::span<const u32> spv_code) {
    std::optional<vk::ShaderModule> new_module{};
    for (const auto& [_, program] : program_cache) {
        for (auto& m : program->modules) {
            if (m.module == module) {
                const auto& d = instance.GetDevice();
                d.destroyShaderModule(m.module);
                m.module = CompileSPV(spv_code, d);
                new_module = m.module;
            }
        }
    }
    if (module_related_pipelines.contains(module)) {
        auto& pipeline_keys = module_related_pipelines[module];
        for (auto& key : pipeline_keys) {
            if (std::holds_alternative<GraphicsPipelineKey>(key)) {
                auto& graphics_key = std::get<GraphicsPipelineKey>(key);
                graphics_pipelines.erase(graphics_key);
            } else if (std::holds_alternative<ComputePipelineKey>(key)) {
                auto& compute_key = std::get<ComputePipelineKey>(key);
                compute_pipelines.erase(compute_key);
            }
        }
    }
    return new_module;
}

std::string PipelineCache::GetShaderName(Shader::HwStage stage, u64 hash,
                                         std::optional<size_t> perm) {
    if (perm) {
        return fmt::format("{}_{:#018x}_{}", stage, hash, *perm);
    }
    return fmt::format("{}_{:#018x}", stage, hash);
}

void PipelineCache::DumpShader(std::span<const u32> code, u64 hash, Shader::HwStage stage,
                               size_t perm_idx, std::string_view ext) {
    if (!EmulatorSettings.IsDumpShaders()) {
        return;
    }

    using namespace Common::FS;
    const auto dump_dir = GetUserPath(PathType::ShaderDir) / "dumps";
    if (!std::filesystem::exists(dump_dir)) {
        std::filesystem::create_directories(dump_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto file = IOFile{dump_dir / filename, FileAccessMode::Create};
    file.WriteSpan(code);
}

std::optional<std::vector<u32>> PipelineCache::GetShaderPatch(u64 hash, Shader::HwStage stage,
                                                              size_t perm_idx,
                                                              std::string_view ext) {

    using namespace Common::FS;
    const auto patch_dir = GetUserPath(PathType::ShaderDir) / "patch";
    if (!std::filesystem::exists(patch_dir)) {
        std::filesystem::create_directories(patch_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto filepath = patch_dir / filename;
    if (!std::filesystem::exists(filepath)) {
        return {};
    }
    const auto file = IOFile{patch_dir / filename, FileAccessMode::Read};
    std::vector<u32> code(file.GetSize() / sizeof(u32));
    file.Read(code);
    return code;
}
} // namespace Vulkan
