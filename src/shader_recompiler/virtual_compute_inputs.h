// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <limits>
#include <vector>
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

// A bounded host scheduler for workgroups that communicate through atomics
// and polling loops. S_BARRIER remains workgroup-local. Round-robin
// time slicing offers one possible forward-progress schedule, not a new
// guest-wide barrier or a claim about PS4 workgroup residency.
class ComputeReplaySchedule {
public:
    struct Batch {
        Word first{};
        Word count{};
    };

    static constexpr std::uint64_t MaxCheckpointBytes = 256ull * 1024 * 1024;
    static constexpr Word MaxTrackedGroups = 16384;

    static std::optional<ComputeReplaySchedule> Create(
        const ComputeBatchPlan& plan, Word slices, bool has_backedge,
        std::uint64_t checkpoint_limit = MaxCheckpointBytes, bool requires_global_sync = false,
        bool force_serial = false) {
        if (!plan.groups || plan.groups > MaxTrackedGroups || !plan.capacity ||
            plan.capacity > plan.groups ||
            !plan.group_words || !slices)
            return std::nullopt;
        ComputeReplaySchedule schedule;
        schedule.plan = plan;
        schedule.slice_limit = slices;
        // Even an acyclic shader can suspend at a GWS instruction.
        // Such dispatches must never finish one group before starting peers.
        schedule.interleaved = !force_serial &&
                               (has_backedge || requires_global_sync) && plan.groups > 1;
        if (schedule.interleaved && plan.capacity < plan.groups) {
            const std::uint64_t bytes_per_group = std::uint64_t{plan.group_words} * sizeof(Word);
            if (plan.groups > checkpoint_limit / bytes_per_group)
                return std::nullopt;
            const std::uint64_t words = std::uint64_t{plan.groups} * plan.group_words;
            if (words > std::numeric_limits<std::size_t>::max() / sizeof(Word))
                return std::nullopt;
            schedule.checkpoint.resize(static_cast<std::size_t>(words));
        }
        schedule.remaining = plan.groups;
        schedule.states.resize(plan.groups);
        return schedule;
    }

    bool Interleaved() const { return interleaved; }
    bool Spilled() const { return !checkpoint.empty(); }
    bool Done() const { return remaining == 0; }
    Word Remaining() const { return remaining; }
    Word SliceLimit() const { return slice_limit; }

    Batch GetBatch(Word first) const {
        return {first, plan.Count(first)};
    }
    bool ValidBatch(Batch batch) const {
        return batch.count && batch.first < plan.groups &&
               batch.first % plan.capacity == 0 && batch.count == plan.Count(batch.first);
    }

    bool Live(Word absolute) const {
        return absolute < states.size() && states[absolute].status != Status::Halted &&
               states[absolute].issued < slice_limit && !states[absolute].failed &&
               (!interleaved || states[absolute].issued == states[absolute].observed);
    }
    bool BatchLive(Batch batch) const {
        if (!ValidBatch(batch))
            return false;
        for (Word i = 0; i < batch.count; ++i)
            if (Live(batch.first + i))
                return true;
        return false;
    }

    bool Issue(Word absolute) {
        if (!Live(absolute))
            return false;
        ++states[absolute].issued;
        return true;
    }

    // All observed group results must correspond to an issued GPU slice.
    // ResourceUnavailable is retained as an ordinary failure, so the
    // caller can capture descriptors and restart the entire dispatch.
    bool Observe(Word absolute, Word status) {
        if (absolute >= states.size() || status > static_cast<Word>(Status::ResourceUnavailable))
            return false;
        auto& group = states[absolute];
        if (!group.issued || group.observed >= group.issued || group.status == Status::Halted ||
            group.failed)
            return false;
        group.observed = group.issued;
        group.status = static_cast<Status>(status);
        if (group.status == Status::Halted) {
            --remaining;
            return true;
        }
        group.failed = group.status != Status::Advanced &&
                       group.status != Status::BudgetExhausted;
        return true;
    }

    bool Exhausted(Word absolute) const {
        return absolute < states.size() && states[absolute].status != Status::Halted &&
               !states[absolute].failed && states[absolute].issued >= slice_limit &&
               states[absolute].issued == states[absolute].observed;
    }
    bool Failed(Word absolute) const {
        return absolute >= states.size() || states[absolute].failed;
    }

    std::span<Word> Checkpoint(Batch batch) {
        if (!Spilled() || !ValidBatch(batch))
            return {};
        return std::span{checkpoint}.subspan(
            std::size_t{batch.first} * plan.group_words,
            std::size_t{batch.count} * plan.group_words);
    }

    bool Save(Batch batch, std::span<const Word> words) {
        auto dest = Checkpoint(batch);
        if (dest.empty() || dest.size() != words.size())
            return false;
        std::ranges::copy(words, dest.begin());
        return true;
    }

    bool Restore(Batch batch, std::span<Word> words) {
        const auto source = Checkpoint(batch);
        if (source.empty() || source.size() != words.size())
            return false;
        std::ranges::copy(source, words.begin());
        return true;
    }

private:
    struct Group {
        Status status{Status::Advanced};
        Word issued{};
        Word observed{};
        bool failed{};
    };
    ComputeBatchPlan plan;
    Word slice_limit{};
    Word remaining{};
    bool interleaved{};
    std::vector<Group> states;
    std::vector<Word> checkpoint;
};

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
