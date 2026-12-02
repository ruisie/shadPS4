// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstdint>

namespace VideoCore {

struct ReadbackRange {
    std::uint64_t start;
    std::uint64_t end;
};

// Only synchronous requests may expand beyond the pages of the original range.
// The asynchronous caller owns the pages of its request, not an entire window.
constexpr ReadbackRange GetReadbackRange(std::uint64_t address, std::uint64_t size,
                                         std::uint64_t arena_start, std::uint64_t arena_end,
                                         bool async) {
    constexpr std::uint64_t PageSize = 4096;
    constexpr std::uint64_t WindowSize = 512 * 1024;
    if (size == 0 || address < arena_start || address >= arena_end ||
        size > arena_end - address) {
        return {};
    }
    const auto request_end = address + size;
    const auto page_start = address - address % PageSize;
    const auto tail = request_end % PageSize;
    const auto page_end = request_end + std::min((PageSize - tail) % PageSize,
                                                 arena_end - request_end);
    if (async) {
        return {std::max(page_start, arena_start), page_end};
    }
    const auto window_start = std::max(address - address % WindowSize, arena_start);
    const auto window_end = window_start + std::min(WindowSize, arena_end - window_start);
    return {window_start, std::max(page_end, window_end)};
}

} // namespace VideoCore
