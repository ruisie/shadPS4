// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include "shader_recompiler/graphics_output_layout.h"
#include "shader_recompiler/fragment_merger.h"
#include "shader_recompiler/fragment_quad.h"
#include "shader_recompiler/tessellation_replay.h"
#include "shader_recompiler/virtual_wave_gpu_abi.h"

namespace Shader::Replay {

using Virtual::Word;
using Virtual::WorkgroupState;
namespace Gpu = Virtual::Gpu;

// Stage input values whose guest identity is not inferable from geometry
// are explicit inputs. In particular relative_patch is not silently zeroed.
struct OffchipBinding {
    std::array<Word, 4> descriptor{};
    Word sgpr{}, scalar_base{};
    bool operator==(const OffchipBinding&) const = default;
};
struct OffchipContext {
    OffchipBinding binding;
    std::span<const Word> words;
};

struct TesContext {
    Tessellation::PatchIdentity patch;
    Word relative_patch{};
    std::span<const Word> user_data;
    std::span<const Gpu::LdsWord> lds{};
    std::optional<OffchipContext> offchip{};
};

inline std::optional<WorkgroupState> PrepareTesWave(const Tessellation::ReplayPlan& plan,
                                                    Word wave_index, const TesContext& context,
                                                    bool strict) {
    if (!plan || wave_index >= plan.waves.size() ||
        (strict && !plan.profile.StrictlyAdmissible()) ||
        context.user_data.size() > Virtual::ScalarRegisters ||
        context.lds.size() > Virtual::WorkgroupState::MaxLdsBytes / sizeof(Word)) {
        return std::nullopt;
    }
    const auto& wave = plan.waves[wave_index];
    if (wave.patch != context.patch || wave.count == 0 || wave.count > Virtual::Width ||
        wave.valid != Virtual::ValidMask(wave.count) || (wave.initial_exec & ~wave.valid) ||
        wave.first_output > plan.invocations.size() ||
        wave.count > plan.invocations.size() - wave.first_output) {
        return std::nullopt;
    }
    WorkgroupState result(wave.count, static_cast<Word>(context.lds.size() * sizeof(Word)));
    for (Word i = 0; i < context.lds.size(); ++i) {
        if (!result.InitializeLds(i * sizeof(Word), context.lds[i].value,
                                  context.lds[i].defined_bytes))
            return std::nullopt;
    }
    auto& state = result.Waves()[0];
    state.exec = wave.initial_exec;
    for (Word reg = 0; reg < context.user_data.size(); ++reg) {
        state.SetScalar(reg, context.user_data[reg]);
    }
    for (Word lane = 0; lane < wave.count; ++lane) {
        const auto& invocation = plan.invocations[wave.first_output + lane];
        if (invocation.patch != context.patch || invocation.wave != wave_index ||
            invocation.lane != lane) {
            return std::nullopt;
        }
        // Matches the existing GCN TES prologue's register assignment, but
        // the caller must supply the actual relative patch identifier.
        state.SetVector(0, lane, invocation.coordinate_bits[0]);
        state.SetVector(1, lane, invocation.coordinate_bits[1]);
        state.SetVector(2, lane, context.relative_patch);
        state.SetVector(3, lane, invocation.patch.patch);
    }
    return result;
}

struct RawTarget {
    Word target{};
    Word written{};
    std::array<Word, 4> values{};
};

struct VertexOutput {
    Tessellation::PatchIdentity patch;
    std::array<Word, 4> position{};
    std::vector<RawTarget> parameters;
    std::array<Word, 8> clip_distances{};
    std::array<Word, 8> cull_distances{};
    Word clip_distance_mask{};
    Word cull_distance_mask{};
    Word point_size{};
    bool has_point_size{};
    Word viewport_index{};
    bool has_viewport_index{};
    // MISC.z is the guest layer selector for the final graphics stage.  Keep
    // it separate from the register-control name used by the decoder so the
    // rasterizer cannot accidentally treat it as an MRT export.
    Word layer{};
    bool has_layer{};
    // Kept as an input-ABI compatibility alias while callers migrate to the
    // stage-independent layer field above.  Producers must write both fields
    // together and the rasterizer rejects disagreement.
    Word render_target_index{};
    bool has_render_target_index{};
    bool edge_flag{};
    bool has_edge_flag{};
    bool vertex_killed{};
    bool has_vertex_kill_flag{};
};

inline std::optional<RawTarget> ReadTarget(std::span<const Word> state, Word invocations,
                                           Word invocation, Word target, Word lds_words = 0) {
    if (target >= Virtual::ExportTargets || invocation >= invocations ||
        state.size() != Gpu::GroupWords(invocations, lds_words) || state.empty() ||
        state[0] != static_cast<Word>(Virtual::Status::Halted)) {
        return std::nullopt;
    }
    const auto wave = state.subspan(
        Gpu::HeaderWords + (invocation / Virtual::Width) * Gpu::WaveWords, Gpu::WaveWords);
    if (!wave[Gpu::Halted] || !(wave[Gpu::ExportDone] & Virtual::ExportDoneBit)) {
        return std::nullopt;
    }
    RawTarget result;
    result.target = target;
    for (Word c = 0; c < 4; ++c) {
        if (auto value = Gpu::ReadExport(state, invocations, lds_words, invocation, target, c)) {
            result.written |= 1u << c;
            result.values[c] = *value;
        }
    }
    return result;
}

inline std::optional<RawTarget> ReadMisc(
    std::span<const Word> state, Word invocations, Word invocation,
    GraphicsOutputLayout layout = GraphicsOutputLayout::AllEnabled(), Word lds_words = 0) {
    const auto target = layout.RawTarget(GraphicsOutputVector::Misc);
    if (!target)
        return std::nullopt;
    return ReadTarget(state, invocations, invocation, *target, lds_words);
}

inline std::optional<Word> ReadViewportIndex(
    std::span<const Word> state, Word invocations, Word invocation, Word lds_words = 0,
    GraphicsOutputLayout layout = GraphicsOutputLayout::AllEnabled()) {
    const auto misc = ReadMisc(state, invocations, invocation, layout, lds_words);
    if (!misc || !(misc->written & 8u))
        return std::nullopt;
    return misc->values[3];
}

inline std::optional<Word> ReadRenderTargetIndex(std::span<const Word> state, Word invocations,
                                                 Word invocation, Word lds_words = 0,
                                                 GraphicsOutputLayout layout =
                                                     GraphicsOutputLayout::AllEnabled()) {
    const auto misc = ReadMisc(state, invocations, invocation, layout, lds_words);
    if (!misc || !(misc->written & 4u))
        return std::nullopt;
    return misc->values[2];
}

inline std::optional<Word> ReadLayer(std::span<const Word> state, Word invocations,
                                     Word invocation, Word lds_words = 0,
                                     GraphicsOutputLayout layout =
                                         GraphicsOutputLayout::AllEnabled()) {
    return ReadRenderTargetIndex(state, invocations, invocation, lds_words, layout);
}

inline std::optional<Word> ReadPointSize(std::span<const Word> state, Word invocations,
                                         Word invocation, Word lds_words = 0,
                                         GraphicsOutputLayout layout =
                                             GraphicsOutputLayout::AllEnabled()) {
    const auto misc = ReadMisc(state, invocations, invocation, layout, lds_words);
    if (!misc || !(misc->written & 1u))
        return std::nullopt;
    return misc->values[0];
}

inline std::optional<bool> ReadEdgeFlag(std::span<const Word> state, Word invocations,
                                        Word invocation, Word lds_words = 0,
                                        GraphicsOutputLayout layout =
                                            GraphicsOutputLayout::AllEnabled()) {
    const auto misc = ReadMisc(state, invocations, invocation, layout, lds_words);
    if (!misc || !(misc->written & 2u))
        return std::nullopt;
    // The guest exports MISC.y as a float. Admit the boolean encodings only;
    // a noncanonical value must not silently decide polygon edge coverage.
    if (misc->values[1] == 0u)
        return false;
    if (misc->values[1] == 0x3f800000u)
        return true;
    return std::nullopt;
}

inline std::optional<bool> ReadVertexKillFlag(std::span<const Word> state, Word invocations,
                                              Word invocation, Word lds_words = 0,
                                              GraphicsOutputLayout layout =
                                                  GraphicsOutputLayout::AllEnabled()) {
    const auto misc = ReadMisc(state, invocations, invocation, layout, lds_words);
    if (!misc || !(misc->written & 4u))
        return std::nullopt;
    // Candidate interpretation: MISC.z is a canonical float boolean and 1
    // discards every assembled primitive that references this vertex.
    if (misc->values[2] == 0u)
        return false;
    if (misc->values[2] == 0x3f800000u)
        return true;
    return std::nullopt;
}

inline bool ReadVertexDistances(std::span<const Word> state, Word invocations, Word invocation,
                                Word clip_mask, Word cull_mask, VertexOutput& output,
                                Word lds_words = 0,
                                GraphicsOutputLayout layout = GraphicsOutputLayout::AllEnabled()) {
    if (!layout.Valid() || (clip_mask | cull_mask) & ~0xffu || (clip_mask & cull_mask)) {
        // A component cannot be both clip and cull distance.  Choosing one
        // side here would make the export ABI depend on helper call order.
        return false;
    }
    clip_mask &= 0xffu;
    cull_mask &= 0xffu;
    output.clip_distance_mask = clip_mask;
    output.cull_distance_mask = cull_mask;
    for (Word vector = 0; vector < 2; ++vector) {
        const auto kind = vector == 0 ? GraphicsOutputVector::ClipCull0
                                      : GraphicsOutputVector::ClipCull1;
        const Word first = vector * 4;
        const Word needed = ((clip_mask | cull_mask) >> first) & 15u;
        if (!needed)
            continue;
        const auto target = layout.RawTarget(kind);
        if (!target)
            return false;
        const auto distances = ReadTarget(state, invocations, invocation, *target, lds_words);
        if (!distances || (distances->written & needed) != needed)
            return false;
        for (Word component = 0; component < 4; ++component) {
            const Word index = first + component;
            if (!(needed & (1u << component)))
                continue;
            const Word value = distances->values[component];
            if (!std::isfinite(std::bit_cast<float>(value)))
                return false;
            if (clip_mask & (1u << index))
                output.clip_distances[index] = value;
            else
                output.cull_distances[index] = value;
        }
    }
    return true;
}

// Collect the output slots in the original admission order. The primitive
// stream refers to these slots, never to a deduplicated domain-point index.
inline std::optional<std::vector<VertexOutput>> GatherTesOutputs(
    const Tessellation::ReplayPlan& plan, std::span<const std::vector<Word>> states,
    std::span<const Word> parameters, Word clip_distance_mask = 0,
    Word cull_distance_mask = 0,
    GraphicsOutputLayout layout = GraphicsOutputLayout::AllEnabled()) {
    if (!layout.Valid() || !plan || states.size() != plan.waves.size() || parameters.size() > 32) {
        return std::nullopt;
    }
    Word seen = 0;
    for (Word target : parameters) {
        if (target < 32 || target > 63 || (seen & (1u << (target - 32)))) {
            return std::nullopt;
        }
        seen |= 1u << (target - 32);
    }
    std::vector<VertexOutput> outputs;
    outputs.reserve(plan.invocations.size());
    for (Word w = 0; w < plan.waves.size(); ++w) {
        const auto& wave = plan.waves[w];
        if (wave.first_output != outputs.size() || wave.count == 0 || wave.count > Virtual::Width ||
            wave.first_output > plan.invocations.size() ||
            wave.count > plan.invocations.size() - wave.first_output) {
            return std::nullopt;
        }
        for (Word lane = 0; lane < wave.count; ++lane) {
            const auto& inv = plan.invocations[wave.first_output + lane];
            if (inv.patch != wave.patch || inv.wave != w || inv.lane != lane) {
                return std::nullopt;
            }
            const auto pos = ReadTarget(states[w], wave.count, lane, 12);
            if (!pos || pos->written != 15) {
                return std::nullopt;
            }
            VertexOutput out{wave.patch, pos->values, {}};
            if (!ReadVertexDistances(states[w], wave.count, lane, clip_distance_mask,
                                     cull_distance_mask, out, 0, layout)) {
                return std::nullopt;
            }
            if (const auto layer = ReadLayer(states[w], wave.count, lane, 0, layout)) {
                out.layer = *layer;
                out.has_layer = true;
                out.render_target_index = *layer;
                out.has_render_target_index = true;
            }
            for (Word target : parameters) {
                auto param = ReadTarget(states[w], wave.count, lane, target);
                if (!param) {
                    return std::nullopt;
                }
                out.parameters.push_back(*param);
            }
            outputs.push_back(std::move(out));
        }
    }
    if (outputs.size() != plan.invocations.size()) {
        return std::nullopt;
    }
    for (const auto& primitive : plan.primitives) {
        if (!primitive.corners || primitive.corners > 3 ||
            primitive.provoking_slot >= primitive.corners) {
            return std::nullopt;
        }
        for (Word c = 0; c < primitive.corners; ++c) {
            const auto slot = primitive.output_slots[c];
            if (slot >= outputs.size() || outputs[slot].patch != primitive.patch) {
                return std::nullopt;
            }
        }
    }
    return outputs;
}

// Unclipped reference path only. Clip planes and clipping-induced attributes
// need an explicit implementation; reject positions outside the clip volume.
// Quantization is a candidate round-to-nearest, not a PS4-certified rule.
struct Viewport {
    double scale_x{}, scale_y{}, scale_z = 1.0;
    double offset_x{}, offset_y{}, offset_z{};
};

inline std::optional<Fragment::Vertex> Project(const VertexOutput& output, const Viewport& vp) {
    const double x = std::bit_cast<float>(output.position[0]);
    const double y = std::bit_cast<float>(output.position[1]);
    const double z = std::bit_cast<float>(output.position[2]);
    const double w = std::bit_cast<float>(output.position[3]);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(w) ||
        w <= 0.0 || x < -w || x > w || y < -w || y > w || z < 0.0 || z > w) {
        return std::nullopt;
    }
    const double sx = (x / w * vp.scale_x + vp.offset_x) * Fragment::Subpixel;
    const double sy = (y / w * vp.scale_y + vp.offset_y) * Fragment::Subpixel;
    const double sz = z / w * vp.scale_z + vp.offset_z;
    if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz) ||
        std::abs(sx) > Fragment::CoordLimit || std::abs(sy) > Fragment::CoordLimit) {
        return std::nullopt;
    }
    return Fragment::Vertex{{std::llround(sx), std::llround(sy)}, 1.0 / w, sz};
}

inline std::optional<Fragment::Triangle> SetupReplayTriangle(
    const Tessellation::ReplayPrimitive& primitive, std::span<const VertexOutput> vertices,
    const Viewport& viewport) {
    if (primitive.corners != 3 || primitive.provoking_slot >= 3) {
        return std::nullopt;
    }
    std::array<Fragment::Vertex, 3> setup{};
    for (Word c = 0; c < 3; ++c) {
        const auto slot = primitive.output_slots[c];
        if (slot >= vertices.size() || vertices[slot].patch != primitive.patch) {
            return std::nullopt;
        }
        const auto vertex = Project(vertices[slot], viewport);
        if (!vertex) {
            return std::nullopt;
        }
        setup[c] = *vertex;
    }
    return Fragment::SetupTriangle(setup, primitive.provoking_slot);
}

// Explicit diagnostic input layout. Guest PS input enables and interpolant
// mapping are separate, so this is not a fixed PS4 VGPR convention.
struct FragmentInputLayout {
    Word x, y, coverage;
};

inline std::optional<WorkgroupState> PrepareFragmentState(
    std::span<const Fragment::QuadRecord> quads, const Fragment::FragmentWave& wave,
    std::span<const Word> user_data, bool strict, Word lds_bytes = 0) {
    if (strict || wave.quad_count == 0 || wave.quad_count > 16 || wave.first_quad > quads.size() ||
        wave.quad_count > quads.size() - wave.first_quad ||
        wave.valid != Virtual::ValidMask(wave.quad_count * 4) || (wave.coverage & wave.helper) ||
        (wave.coverage | wave.helper) != wave.valid ||
        user_data.size() > Virtual::ScalarRegisters) {
        return std::nullopt;
    }
    const auto lds_mode = lds_bytes ? Virtual::LdsMode::FragmentLanePrivate
                                    : Virtual::LdsMode::Reference;
    WorkgroupState result(wave.quad_count * 4, lds_bytes, lds_mode);
    if (!result.IsValid())
        return std::nullopt;
    auto& state = result.Waves()[0];
    state.exec = wave.coverage;
    state.export_lanes = wave.coverage;
    state.gws_export_mask = true;
    for (Word reg = 0; reg < user_data.size(); ++reg) {
        state.SetScalar(reg, user_data[reg]);
    }
    for (Word q = 0; q < wave.quad_count; ++q) {
        const auto& quad = quads[wave.first_quad + q];
        if (quad.context != wave.context || quad.covered != ((wave.coverage >> (q * 4)) & 15) ||
            quad.helpers != ((wave.helper >> (q * 4)) & 15)) {
            return std::nullopt;
        }
        for (Word lane = 0; lane < 4; ++lane) {
            const auto& input = quad.lanes[lane];
            if ((input.coverage != 0) != bool(quad.covered & (1u << lane))) {
                return std::nullopt;
            }
            // Validity is independent of the selected input-register layout.
        }
    }
    return result;
}

inline std::optional<WorkgroupState> PrepareFragmentWave(
    std::span<const Fragment::QuadRecord> quads, const Fragment::FragmentWave& wave,
    const FragmentInputLayout& layout, std::span<const Word> user_data, bool strict) {
    if (layout.x >= Virtual::VectorRegisters || layout.y >= Virtual::VectorRegisters ||
        layout.coverage >= Virtual::VectorRegisters || layout.x == layout.y ||
        layout.x == layout.coverage || layout.y == layout.coverage)
        return std::nullopt;
    auto result = PrepareFragmentState(quads, wave, user_data, strict);
    if (!result)
        return std::nullopt;
    auto& state = result->Waves()[0];
    for (Word q = 0; q < wave.quad_count; ++q) {
        for (Word lane = 0; lane < 4; ++lane) {
            const auto& input = quads[wave.first_quad + q].lanes[lane];
            const Word slot = q * 4 + lane;
            state.SetVector(layout.x, slot, std::bit_cast<Word>(input.x));
            state.SetVector(layout.y, slot, std::bit_cast<Word>(input.y));
            state.SetVector(layout.coverage, slot, input.coverage);
        }
    }
    return result;
}

// Explicit MRTZ contract: uncompressed depth and/or a raw sample mask.
// Stencil and alpha-to-coverage are not inferred from untyped exports.
struct FragmentExportLayout {
    bool depth{};
    bool sample_mask{};
    Word mask_log2_samples{};
    Word packed_fp16_targets{};
    bool dual_source{};
    Word packed_unorm16_targets{}, packed_snorm16_targets{};
    bool valid_mask_required{};
    Word integer_targets{}, packed_uint16_targets{}, packed_sint16_targets{};
    bool stencil_test_ref{}, stencil_op_ref{};
    // Guest EXP register enable bits are intersected with the configured
    // export format, then mapped to attachment component order. Keep the
    // defaults identical to the previous ABGR32/identity profile.
    std::array<Word, Fragment::TargetCount> component_masks{15, 15, 15, 15, 15, 15, 15, 15};
    std::array<Word, Fragment::TargetCount> component_maps{
        0x7654, 0x7654, 0x7654, 0x7654, 0x7654, 0x7654, 0x7654, 0x7654};

    constexpr bool ValidComponents() const {
        if ((integer_targets & ~255u) || (packed_uint16_targets & packed_sint16_targets) ||
            ((packed_uint16_targets | packed_sint16_targets) & ~integer_targets) ||
            (integer_targets & (packed_fp16_targets | packed_unorm16_targets | packed_snorm16_targets)) ||
            (dual_source && (integer_targets & 3u)))
            return false;
        for (Word t = 0; t < Fragment::TargetCount; ++t) {
            if ((component_masks[t] & ~15u) || component_maps[t] > 0xffffu ||
                ((PackedTargets() & (1u << t)) && component_masks[t] != 15))
                return false;
            for (Word c = 0; c < 4; ++c) {
                const Word selector = (component_maps[t] >> (4 * c)) & 15u;
                if (selector >= 8u)
                    return false;
            }
        }
        return true;
    }
    constexpr Word MapComponent(Word target, Word component) const {
        const Word selector = (component_maps[target] >> (4 * component)) & 15u;
        // Match CompMapping::Map in the native EXP translator. Constants
        // in the format mapping leave the corresponding source slot alone.
        return selector >= 4 ? selector - 4 : component;
    }
    constexpr Word PackedTargets() const {
        return packed_fp16_targets | packed_unorm16_targets | packed_snorm16_targets |
               packed_uint16_targets | packed_sint16_targets;
    }
    constexpr Word Components() const {
        return (depth ? 1u : 0u) | ((stencil_test_ref || stencil_op_ref) ? 2u : 0u) |
               (sample_mask ? 4u : 0u);
    }
};

// Bit-exact binary16 to binary32 expansion, including signed zero and
// subnormals. Nonfinite exports are rejected by the merger's contract.
constexpr Word ExpandHalf(Word h) {
    h &= 0xffffu;
    const Word sign = (h & 0x8000u) << 16;
    const Word exponent = (h >> 10) & 31u;
    Word fraction = h & 1023u;
    if (exponent == 31)
        return sign | 0x7f800000u | (fraction << 13);
    if (exponent)
        return sign | ((exponent + 112u) << 23) | (fraction << 13);
    if (!fraction)
        return sign;
    Word e = 113;
    while (!(fraction & 1024u)) {
        fraction <<= 1;
        --e;
    }
    return sign | (e << 23) | ((fraction & 1023u) << 13);
}

// Helper lanes never create output-merger events.
inline std::optional<Fragment::ShaderResult> ReadFragmentColor(std::span<const Word> state,
                                                               Word invocations, Word lane,
                                                               FragmentExportLayout layout = {},
                                                               Word sample = 0,
                                                               Word lds_words = 0) {
    if (lane >= invocations || state.size() != Gpu::GroupWords(invocations, lds_words) ||
        state.empty() || state[0] != static_cast<Word>(Virtual::Status::Halted) ||
        (layout.sample_mask && layout.mask_log2_samples > 4) || sample >= 16 ||
        (layout.PackedTargets() & ~255u) || !layout.ValidComponents() ||
        (layout.packed_fp16_targets & (layout.packed_unorm16_targets | layout.packed_snorm16_targets)) ||
        (layout.packed_unorm16_targets & layout.packed_snorm16_targets))
        return std::nullopt;
    Fragment::ShaderResult result;
    result.integer_targets = layout.integer_targets;
    const auto wave = state.subspan(
        Gpu::HeaderWords + (lane / Virtual::Width) * Gpu::WaveWords, Gpu::WaveWords);
    if (!wave[Gpu::Halted] || !(wave[Gpu::ExportDone] & Virtual::ExportDoneBit))
        return std::nullopt;
    const bool has_valid_mask = (wave[Gpu::ExportDone] & Virtual::ExportValidMaskBit) != 0;
    if (layout.valid_mask_required && !has_valid_mask)
        return std::nullopt;
    const Word slot = lane % Virtual::Width;
    if (wave[Gpu::Killed] != 0) {
        result.killed = true;
        return result;
    }
    if (has_valid_mask && !(wave[Gpu::ExportValid + slot / 32] & (1u << (slot % 32)))) {
        result.killed = true;
        return result;
    }
    for (Word target = 0; target < Fragment::TargetCount; ++target) {
        const auto value = ReadTarget(state, invocations, lane, target, lds_words);
        if (!value) {
            return std::nullopt;
        }
        const bool integer = (layout.integer_targets & (1u << target)) != 0;
        if (layout.PackedTargets() & (1u << target)) {
            const Word bit = 1u << target;
            const auto format = (layout.packed_unorm16_targets & bit) ? Fragment::ColorFormat::Unorm16
                : (layout.packed_snorm16_targets & bit) ? Fragment::ColorFormat::Snorm16
                                                       : Fragment::ColorFormat::Float16;
            if (value->written & ~5u)
                return std::nullopt;
            for (Word pair = 0; pair < 4; pair += 2) {
                if (value->written & (1u << pair)) {
                    result.written[target] |= 3u << pair;
                    if (integer) {
                        const Word lo = value->values[pair] & 65535u;
                        const Word hi = value->values[pair] >> 16;
                        const bool sign = (layout.packed_sint16_targets & bit) != 0;
                        result.integer_colors[target][pair] = sign ? (lo ^ 32768u) - 32768u : lo;
                        result.integer_colors[target][pair + 1] = sign ? (hi ^ 32768u) - 32768u : hi;
                    } else {
                        result.colors[target][pair] =
                            Fragment::DecodeColor(format, value->values[pair] & 65535u, pair);
                        result.colors[target][pair + 1] =
                            Fragment::DecodeColor(format, value->values[pair] >> 16, pair + 1);
                    }
                }
            }
        } else {
            result.written[target] = value->written & layout.component_masks[target];
            for (Word c = 0; c < 4; ++c) {
                if (result.written[target] & (1u << c)) {
                    if (integer)
                        result.integer_colors[target][c] = value->values[c];
                    else
                        result.colors[target][c] = std::bit_cast<float>(value->values[c]);
                }
            }
        }
        const auto guest_values = result.colors[target];
        const auto guest_integer_values = result.integer_colors[target];
        const Word guest_mask = result.written[target];
        result.colors[target] = {};
        result.integer_colors[target] = {};
        result.written[target] = 0;
        for (Word c = 0; c < 4; ++c) {
            const Word source = layout.MapComponent(target, c);
            if (!(guest_mask & (1u << source)))
                continue;
            if (integer)
                result.integer_colors[target][c] = guest_integer_values[source];
            else
                result.colors[target][c] = guest_values[source];
            result.written[target] |= 1u << c;
        }
    }
    if (layout.dual_source) {
        // Liverpool uses the MRT1 export as source 1 for target zero.
        // An unwritten component is not a defined blending operand.
        if (result.written[1] != 15)
            return std::nullopt;
        result.source1 = result.colors[1];
        result.written[1] = 0;
        result.colors[1] = {};
        for (Word t = 2; t < Fragment::TargetCount; ++t)
            if (result.written[t])
                return std::nullopt;
    }
    const auto depth = ReadTarget(state, invocations, lane, 8, lds_words);
    if (!depth || depth->written != layout.Components())
        return std::nullopt;
    if (layout.depth) {
        const float value = std::bit_cast<float>(depth->values[0]);
        if (!std::isfinite(value))
            return std::nullopt;
        result.depth = value;
    }
    if (layout.stencil_test_ref || layout.stencil_op_ref) {
        // Uncompressed MRTZ.G contains the reference as integer bits.
        // Values outside the eight-bit stencil domain remain unverified.
        const Word value = depth->values[1];
        if (value > 255)
            return std::nullopt;
        if (layout.stencil_test_ref)
            result.stencil_test_ref = static_cast<std::uint8_t>(value);
        if (layout.stencil_op_ref)
            result.stencil_op_ref = static_cast<std::uint8_t>(value);
    }
    if (layout.sample_mask) {
        const Word mask_index = sample & ((1u << layout.mask_log2_samples) - 1u);
        result.sample_enabled = (depth->values[2] & (1u << mask_index)) != 0;
    }
    return result;
}

} // namespace Shader::Replay
