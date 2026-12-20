// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

#include "shader_recompiler/virtual_wave_executor.h"

namespace Shader::Replay {

struct StreamOutBufferState {
    std::uint64_t base{};
    std::uint64_t capacity{};
    std::uint64_t stride{};
    Virtual::Word filled_size{};
};

struct StreamOutState {
    Virtual::Word enabled_stream_mask{};
    std::array<Virtual::Word, 4> stream_buffer_masks{};
    std::array<StreamOutBufferState, 4> buffers{};
};

struct StreamOutPayload {
    Virtual::Word stream{};
    std::span<const Virtual::Word> components;
};

struct StreamOutWritebackRange {
    std::uint64_t address{};
    std::uint64_t size{};
};

struct StreamOutBufferWrite {
    Virtual::Word buffer{};
    std::uint64_t address{};
    std::vector<Virtual::Word> words;

    std::uint64_t SizeBytes() const {
        return std::uint64_t{words.size()} * sizeof(Virtual::Word);
    }
};

struct StreamOutCounterPlan {
    std::array<Virtual::Word, 4> filled_sizes{};
    std::array<std::uint64_t, 4> bytes_written{};
    std::vector<StreamOutBufferWrite> writes;
};

inline bool StreamOutRangesOverlap(std::uint64_t a, std::uint64_t a_size,
                                   std::uint64_t b, std::uint64_t b_size) {
    if (!a_size || !b_size || a_size > std::numeric_limits<std::uint64_t>::max() - a ||
        b_size > std::numeric_limits<std::uint64_t>::max() - b)
        return false;
    return a < b + b_size && b < a + a_size;
}

// Stream-out is a fixed-function write of the final stage's exported values;
// shader VMEM trace records therefore cannot prove that its buffer was filled.
// This candidate serializes enabled export components in target/component
// order, pads each record to the programmed stride, and rejects ambiguous
// multiple-stream aliases and any overlap with ordinary shader writeback.
inline std::optional<StreamOutCounterPlan> PlanStreamOutCounters(
    const StreamOutState& state, std::span<const StreamOutPayload> records,
    std::span<const StreamOutWritebackRange> protected_ranges = {},
    std::uint64_t max_write_bytes = 256ull * 1024 * 1024) {
    if ((state.enabled_stream_mask & ~15u) ||
        std::ranges::any_of(state.stream_buffer_masks,
                            [](Virtual::Word mask) { return mask & ~15u; }) ||
        std::ranges::any_of(records, [](const auto& record) { return record.stream >= 4; }) ||
        std::ranges::any_of(protected_ranges, [](const auto& range) {
            return !range.size || range.size > std::numeric_limits<std::uint64_t>::max() -
                                                   range.address;
        }))
        return std::nullopt;

    std::array<Virtual::Word, 4> buffer_stream{};
    std::array<bool, 4> buffer_mapped{};
    for (Virtual::Word stream = 0; stream < 4; ++stream) {
        if (!(state.enabled_stream_mask & (1u << stream)))
            continue;
        for (Virtual::Word buffer = 0; buffer < 4; ++buffer) {
            if (!(state.stream_buffer_masks[stream] & (1u << buffer)))
                continue;
            if (buffer_mapped[buffer] && buffer_stream[buffer] != stream)
                return std::nullopt;
            buffer_mapped[buffer] = true;
            buffer_stream[buffer] = stream;
        }
    }

    StreamOutCounterPlan plan{};
    plan.writes.reserve(4);
    std::uint64_t total_bytes = 0;
    for (Virtual::Word buffer = 0; buffer < 4; ++buffer) {
        const auto& target = state.buffers[buffer];
        plan.filled_sizes[buffer] = target.filled_size;
        if (!buffer_mapped[buffer])
            continue;
        const auto stream = buffer_stream[buffer];
        const auto record_count = static_cast<std::uint64_t>(
            std::ranges::count(records, stream, &StreamOutPayload::stream));
        if (!record_count)
            continue;
        if (!target.base || !target.capacity || !target.stride || target.stride % 4 ||
            target.filled_size > target.capacity ||
            target.stride / 4 > std::numeric_limits<std::size_t>::max())
            return std::nullopt;
        if (record_count > std::numeric_limits<std::uint64_t>::max() / target.stride ||
            target.stride / 4 > std::numeric_limits<std::size_t>::max() / record_count)
            return std::nullopt;
        const std::uint64_t bytes = record_count * target.stride;
        const std::uint64_t begin = target.base + target.filled_size;
        if (begin < target.base || bytes > target.capacity - target.filled_size ||
            bytes > std::numeric_limits<Virtual::Word>::max() - target.filled_size ||
            bytes > std::numeric_limits<std::uint64_t>::max() - begin ||
            bytes > max_write_bytes - total_bytes)
            return std::nullopt;
        for (const auto& range : protected_ranges) {
            if (StreamOutRangesOverlap(begin, bytes, range.address, range.size))
                return std::nullopt;
        }

        StreamOutBufferWrite write{buffer, begin, {}};
        const std::size_t stride_words = static_cast<std::size_t>(target.stride / 4);
        write.words.reserve(static_cast<std::size_t>(record_count * stride_words));
        for (const auto& record : records) {
            if (record.stream != stream)
                continue;
            if (record.components.size() > stride_words)
                return std::nullopt;
            write.words.insert(write.words.end(), record.components.begin(),
                               record.components.end());
            write.words.resize(write.words.size() + stride_words - record.components.size(), 0);
        }
        if (write.SizeBytes() != bytes)
            return std::nullopt;
        for (const auto& prior : plan.writes) {
            if (StreamOutRangesOverlap(begin, bytes, prior.address, prior.SizeBytes()))
                return std::nullopt;
        }
        plan.bytes_written[buffer] = bytes;
        plan.filled_sizes[buffer] = static_cast<Virtual::Word>(target.filled_size + bytes);
        total_bytes += bytes;
        plan.writes.push_back(std::move(write));
    }

    return plan;
}

} // namespace Shader::Replay
