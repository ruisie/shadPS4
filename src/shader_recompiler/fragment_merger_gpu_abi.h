// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <limits>
#include "shader_recompiler/fragment_merger.h"

namespace Shader::Fragment::GpuMerge {

constexpr Raw AbiVersion = 12;
constexpr Raw ConfigWords = 137;
constexpr Raw SampleWords = 36;
constexpr Raw EventWords = 49;
constexpr Raw OutputWords = 36;
// Output words 28..35 are reserved for future per-target metadata. Word 28
// carries the target-slot mask for the EQAA compactor; the remaining words
// stay zero so older staging layouts cannot be mistaken for a valid mask.
constexpr Raw OutputTargetMaskWord = 28;
constexpr Raw LocalSize = 64;

struct Dispatch {
    Raw version = AbiVersion;
    Raw samples{};
    Raw events{};
    Raw reserved0{};
    Raw reserved1{};
    Raw reserved2{};
};
static_assert(sizeof(Dispatch) == 6 * sizeof(Raw));
static_assert(static_cast<Raw>(MergeStatus::Success) == 0);
static_assert(static_cast<Raw>(MergeStatus::InvalidExport) == 2);
static_assert(static_cast<Raw>(MergeStatus::UnsupportedSchedule) == 4);
static_assert(static_cast<Raw>(ColorFormat::Ufloat111110) == 15);
static_assert(static_cast<Raw>(ColorFormat::Unorm565) == 16);
static_assert(static_cast<Raw>(ColorFormat::Unorm5551) == 17);
static_assert(static_cast<Raw>(ColorFormat::Unorm4444) == 18);
static_assert(static_cast<Raw>(ColorFormat::Unorm5551AlphaLow) == 19);
static_assert(static_cast<Raw>(ColorFormat::Uint1010102) == 20);
static_assert(static_cast<Raw>(ColorFormat::Sint1010102) == 21);
static_assert(static_cast<Raw>(ColorFormat::E5B9G9R9) == 22);
static_assert(static_cast<Raw>(ColorFormat::Snorm1010102) == 23);
static_assert(static_cast<Raw>(ColorFormat::Uint5551) == 24);
static_assert(static_cast<Raw>(ColorFormat::Uint4444) == 25);
static_assert(static_cast<Raw>(ColorFormat::Uint565) == 26);
static_assert(static_cast<Raw>(ColorFormat::Sint565) == 27);
static_assert(static_cast<Raw>(ColorFormat::Sint5551) == 28);
static_assert(static_cast<Raw>(ColorFormat::Sint4444) == 29);
static_assert(static_cast<Raw>(ColorFormat::Uint5551AlphaLow) == 30);
static_assert(static_cast<Raw>(ColorFormat::Sint5551AlphaLow) == 31);

struct Input {
    MergeStatus status = MergeStatus::Success;
    Dispatch dispatch;
    std::vector<Raw> words;
};

inline Input Pack(const MergerState& state, std::span<const SampleState> samples,
                  std::span<const OrderedSampleEvent> events, std::uint64_t max_words) {
    const auto fail = [](MergeStatus status) {
        Input result;
        result.status = status;
        return result;
    };
    if (state.schedule != Schedule::Late) {
        return fail(MergeStatus::UnsupportedSchedule);
    }
    if (!ValidState(state) || samples.empty() || samples.size() > std::numeric_limits<Raw>::max() ||
        events.size() > std::numeric_limits<Raw>::max()) {
        return fail(MergeStatus::InvalidState);
    }
    const auto size = ConfigWords + std::uint64_t{samples.size()} * SampleWords +
                      std::uint64_t{events.size()} * EventWords;
    if (size > max_words || size > std::numeric_limits<Raw>::max() ||
        std::uint64_t{samples.size()} * OutputWords > max_words) {
        return fail(MergeStatus::InvalidState);
    }
    std::vector<Raw> counts(samples.size());
    bool first = true;
    std::uint64_t last = 0;
    for (const auto& event : events) {
        if (event.sample >= samples.size() || (!first && event.ordinal <= last)) {
            return fail(MergeStatus::InvalidOrder);
        }
        first = false;
        last = event.ordinal;
        ++counts[event.sample];
    }
    Input result;
    result.dispatch.samples = static_cast<Raw>(samples.size());
    result.dispatch.events = static_cast<Raw>(events.size());
    auto& data = result.words;
    data.resize(static_cast<std::size_t>(size));
    data[0] = static_cast<Raw>(state.depth_format);
    data[1] = Raw{state.depth_test} | (Raw{state.depth_write} << 1) |
              (Raw{state.depth_bounds} << 2) | (Raw{state.stencil_test} << 3) |
              (Raw{state.backface_stencil} << 4) | (Raw{state.color_on_depth_fail} << 5) |
              (Raw{state.disable_color_on_pass} << 6) | (Raw{state.depth_bounds_stored} << 7);
    data[2] = static_cast<Raw>(state.depth_compare);
    data[3] = std::bit_cast<Raw>(state.min_depth);
    data[4] = std::bit_cast<Raw>(state.max_depth);
    const auto pack_face = [&](const StencilFace& face, Raw at) {
        data[at] = static_cast<Raw>(face.compare);
        data[at + 1] = static_cast<Raw>(face.fail);
        data[at + 2] = static_cast<Raw>(face.depth_fail);
        data[at + 3] = static_cast<Raw>(face.pass);
        data[at + 4] = face.test_ref;
        data[at + 5] = face.op_ref;
        data[at + 6] = face.read_mask;
        data[at + 7] = face.write_mask;
    };
    pack_face(state.front, 5);
    pack_face(state.back, 13);
    for (Raw c = 0; c < 4; ++c) {
        data[21 + c] = std::bit_cast<Raw>(state.blend_constant[c]);
    }
    for (Raw t = 0; t < TargetCount; ++t) {
        const auto& target = state.targets[t];
        const Raw at = 25 + t * 14;
        data[at] = static_cast<Raw>(target.format);
        data[at + 1] = Raw{target.blend} | (Raw{target.separate_alpha} << 1) |
                       (Raw{target.scaled_minmax} << 2) | (Raw{target.logic} << 3);
        data[at + 2] = target.write_mask;
        data[at + 3] = target.rop3;
        for (Raw c = 0; c < 4; ++c)
            data[at + 4 + c] = target.brush[c];
        const auto equation = [&](const BlendEquation& e, Raw offset) {
            data[at + offset] = static_cast<Raw>(e.src);
            data[at + offset + 1] = static_cast<Raw>(e.dst);
            data[at + offset + 2] = static_cast<Raw>(e.op);
        };
        equation(target.rgb, 8);
        equation(target.alpha, 11);
    }

    std::vector<Raw> cursor(samples.size());
    Raw prefix = 0;
    for (Raw i = 0; i < samples.size(); ++i) {
        const auto& sample = samples[i];
        if (!ValidSample(state, sample)) {
            return fail(MergeStatus::InvalidState);
        }
        const auto at = ConfigWords + std::size_t{i} * SampleWords;
        data[at] = sample.depth;
        data[at + 1] = sample.stencil;
        for (Raw t = 0; t < TargetCount; ++t) {
            for (Raw c = 0; c < 4; ++c)
                data[at + 2 + t * 4 + c] = sample.colors[t][c];
        }
        data[at + 34] = cursor[i] = prefix;
        data[at + 35] = counts[i];
        prefix += counts[i];
    }
    const auto event_base = ConfigWords + samples.size() * SampleWords;
    for (const auto& event : events) {
        const auto at = event_base + std::size_t{cursor[event.sample]++} * EventWords;
        const auto& shader = event.shader;
        if (event.input.covered && !shader.killed && shader.sample_enabled &&
            !ValidIntegerExports(state, shader))
            return fail(MergeStatus::InvalidExport);
        data[at] = std::bit_cast<Raw>(event.input.depth);
        data[at + 1] =
            Raw{event.input.covered} | (Raw{event.input.front_face} << 1) |
            (Raw{shader.killed} << 2) | (Raw{shader.sample_enabled} << 3) |
            (Raw{shader.depth.has_value()} << 4) | (Raw{shader.stencil_test_ref.has_value()} << 5) |
            (Raw{shader.stencil_op_ref.has_value()} << 6) | (Raw{shader.source1.has_value()} << 7);
        if (shader.depth)
            data[at + 2] = std::bit_cast<Raw>(*shader.depth);
        if (shader.stencil_test_ref)
            data[at + 3] = *shader.stencil_test_ref;
        if (shader.stencil_op_ref)
            data[at + 4] = *shader.stencil_op_ref;
        if (shader.source1) {
            for (Raw c = 0; c < 4; ++c)
                data[at + 5 + c] = std::bit_cast<Raw>((*shader.source1)[c]);
        }
        for (Raw t = 0; t < TargetCount; ++t) {
            data[at + 9 + t * 5] = shader.written[t];
            for (Raw c = 0; c < 4; ++c) {
                data[at + 10 + t * 5 + c] = (shader.integer_targets & (1u << t))
                    ? shader.integer_colors[t][c] : std::bit_cast<Raw>(shader.colors[t][c]);
            }
        }
    }
    return result;
}

// Output staging remains private until every sample reports success. This
// is only valid for late, effect-independent shader exports: it never retries
// guest memory side effects or publishes a partial draw on an error.
inline BatchResult Commit(const MergerState& state, const Dispatch& dispatch,
                          std::span<const Raw> words, std::span<SampleState> samples,
                          std::span<Raw> target_updates) {
    if (state.schedule != Schedule::Late) {
        return {MergeStatus::UnsupportedSchedule};
    }
    if (dispatch.version != AbiVersion || dispatch.samples != samples.size() ||
        dispatch.reserved0 || dispatch.reserved1 || dispatch.reserved2 ||
        dispatch.samples > words.size() / OutputWords ||
        (!target_updates.empty() && target_updates.size() != samples.size())) {
        return {MergeStatus::InvalidState};
    }
    std::vector<SampleState> next(samples.size());
    BatchResult result;
    for (Raw i = 0; i < samples.size(); ++i) {
        const auto at = std::size_t{i} * OutputWords;
        if (words[at] != 0) {
            if (words[at] <= static_cast<Raw>(MergeStatus::UnsupportedSchedule)) {
                return {static_cast<MergeStatus>(words[at])};
            }
            return {MergeStatus::InvalidState};
        }
        if (words[at + 3] > 255) {
            return {MergeStatus::InvalidState};
        }
        result.passed += words[at + 1];
        auto& dest = next[i];
        dest.depth = words[at + 2];
        dest.stencil = static_cast<std::uint8_t>(words[at + 3]);
        for (Raw t = 0; t < TargetCount; ++t) {
            for (Raw c = 0; c < 4; ++c)
                dest.colors[t][c] = words[at + 4 + t * 4 + c];
        }
        if (words[at + OutputTargetMaskWord] & ~((Raw{1} << TargetCount) - 1u)) {
            return {MergeStatus::InvalidState};
        }
        if (!target_updates.empty())
            target_updates[i] = words[at + OutputTargetMaskWord];
        if (!ValidSample(state, dest)) {
            return {MergeStatus::InvalidState};
        }
    }
    if (result.passed > dispatch.events) {
        return {MergeStatus::InvalidState};
    }
    std::ranges::copy(next, samples.begin());
    return result;
}

inline BatchResult Commit(const MergerState& state, const Dispatch& dispatch,
                          std::span<const Raw> words, std::span<SampleState> samples) {
    return Commit(state, dispatch, words, samples, {});
}

} // namespace Shader::Fragment::GpuMerge
