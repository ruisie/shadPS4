// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader_recompiler/logical_wave_layout.h"
#include "shader_recompiler/virtual_wave_gpu_abi.h"

namespace Shader::Virtual {

struct ComputeBatchPlan {
    Word groups{};
    Word capacity{};
    Word group_words{};
    std::uint64_t resource_offset{};
    std::uint64_t state_bytes{};

    Word Count(Word first) const {
        return first < groups ? std::min(capacity, groups - first) : 0;
    }
};

// Reuse bounded group-state storage across batches while retaining one
// private resource snapshot for the entire dispatch.
inline std::optional<ComputeBatchPlan> PlanComputeBatches(std::array<Word, 3> dimensions,
                                                          Word group_words, Word bindings,
                                                          std::uint64_t resource_bytes,
                                                          std::uint64_t max_state_bytes) {
    if (!group_words || bindings > Gpu::MaxRawBuffers || (bindings == 0) != (resource_bytes == 0) ||
        resource_bytes % sizeof(Word)) {
        return std::nullopt;
    }
    std::uint64_t groups = 1;
    for (Word d : dimensions) {
        if (!d || groups > std::numeric_limits<Word>::max() / d) {
            return std::nullopt;
        }
        groups *= d;
    }
    const std::uint64_t table_bytes = std::uint64_t{bindings} * Gpu::RawBufferHeader * sizeof(Word);
    const std::uint64_t group_bytes = std::uint64_t{group_words} * sizeof(Word);
    if (resource_bytes > max_state_bytes || table_bytes > max_state_bytes - resource_bytes ||
        group_bytes > max_state_bytes - resource_bytes - table_bytes) {
        return std::nullopt;
    }
    const auto capacity =
        std::min(groups, (max_state_bytes - resource_bytes - table_bytes) / group_bytes);
    const auto resource_offset = capacity * group_bytes + table_bytes;
    return ComputeBatchPlan{static_cast<Word>(groups), static_cast<Word>(capacity), group_words,
                            resource_offset, resource_offset + resource_bytes};
}

struct ComputeInputs {
    std::array<Word, 3> local_size{};
    std::array<Word, 3> group_id{};
    Word enabled_group_ids{};
    Word lds_bytes{};
    std::span<const Word> user_data;
    LdsMode lds_mode = LdsMode::Reference;
};

struct ComputeScalarInputs {
    std::array<Word, 19> words{};
    Word count{};

    std::span<const Word> Values() const {
        return std::span{words}.first(count);
    }
};

inline std::optional<ComputeScalarInputs> PrepareComputeScalars(
    std::span<const Word> user_data, Word enabled_group_ids, const std::array<Word, 3>& group_id) {
    if (user_data.size() > 16 || (enabled_group_ids & ~7u))
        return std::nullopt;
    ComputeScalarInputs inputs;
    std::ranges::copy(user_data, inputs.words.begin());
    inputs.count = static_cast<Word>(user_data.size());
    for (Word axis = 0; axis < 3; ++axis) {
        if (enabled_group_ids & (1u << axis))
            inputs.words[inputs.count++] = group_id[axis];
    }
    return inputs;
}

// GCN compute prologue, matching the existing translator's SGPR/VGPR layout.
// No graphics-stage placement assumptions are used here.
inline std::optional<WorkgroupState> PrepareCompute(const ComputeInputs& input) {
    const auto layout =
        LogicalWaveLayout::Make(input.local_size[0], input.local_size[1], input.local_size[2]);
    const auto scalar = PrepareComputeScalars(input.user_data, input.enabled_group_ids, input.group_id);
    if (!layout || layout->invocations > WorkgroupState::MaxInvocations ||
        !scalar) {
        return std::nullopt;
    }
    WorkgroupState group(layout->invocations, input.lds_bytes, input.lds_mode);
    if (!group.IsValid()) {
        return std::nullopt;
    }
    for (Word w = 0; w < group.Waves().size(); ++w) {
        auto& wave = group.Waves()[w];
        Word sgpr = 0;
        for (const Word value : scalar->Values())
            wave.SetScalar(sgpr++, value);
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(wave.valid & LaneBit(lane)))
                continue;
            const Word index = w * Width + lane;
            const Word xy = index / input.local_size[0];
            wave.SetVector(0, lane, index % input.local_size[0]);
            wave.SetVector(1, lane, xy % input.local_size[1]);
            wave.SetVector(2, lane, xy / input.local_size[1]);
        }
    }
    return group;
}

} // namespace Shader::Virtual
