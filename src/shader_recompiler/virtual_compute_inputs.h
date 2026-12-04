// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader_recompiler/logical_wave_layout.h"
#include "shader_recompiler/virtual_wave_gpu_abi.h"

namespace Shader::Virtual {

struct ComputeInputs {
    std::array<Word, 3> local_size{};
    std::array<Word, 3> group_id{};
    Word enabled_group_ids{};
    Word lds_bytes{};
    std::span<const Word> user_data;
};

// GCN compute prologue, matching the existing translator's SGPR/VGPR layout.
// No graphics-stage placement assumptions are used here.
inline std::optional<WorkgroupState> PrepareCompute(const ComputeInputs& input) {
    const auto layout = LogicalWaveLayout::Make(input.local_size[0], input.local_size[1],
                                                 input.local_size[2]);
    if (!layout || layout->invocations > WorkgroupState::MaxInvocations ||
        input.user_data.size() > 16 || (input.enabled_group_ids & ~7u)) {
        return std::nullopt;
    }
    WorkgroupState group(layout->invocations, input.lds_bytes);
    if (!group.IsValid()) {
        return std::nullopt;
    }
    for (Word w = 0; w < group.Waves().size(); ++w) {
        auto& wave = group.Waves()[w];
        Word sgpr = 0;
        for (const Word value : input.user_data) wave.SetScalar(sgpr++, value);
        for (Word axis = 0; axis < 3; ++axis) {
            if (input.enabled_group_ids & (1u << axis)) {
                wave.SetScalar(sgpr++, input.group_id[axis]);
            }
        }
        for (Word lane = 0; lane < Width; ++lane) {
            if (!(wave.valid & LaneBit(lane))) continue;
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
