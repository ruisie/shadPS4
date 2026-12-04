// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>
#include <limits>
#include <optional>

namespace Shader {
struct LogicalWaveLayout {
    static constexpr std::uint32_t Width = 64;
    static constexpr std::uint32_t LaneMask = Width - 1;
    static constexpr std::uint32_t WordBytes = 4;
    std::uint32_t invocations;

    static constexpr std::optional<LogicalWaveLayout> Make(std::uint32_t x, std::uint32_t y,
                                                           std::uint32_t z) {
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max() / WordBytes;
        if (x == 0 || y == 0 || z == 0 || x > limit / y || x * y > limit / z) {
            return std::nullopt;
        }
        return LogicalWaveLayout{x * y * z};
    }

    constexpr std::uint32_t ScratchBytes() const {
        return invocations * WordBytes;
    }
    constexpr bool FitsScratch(std::uint32_t guest_bytes, std::uint32_t max_bytes) const {
        const auto aligned_guest =
            (std::uint64_t{guest_bytes} + WordBytes - 1) & ~std::uint64_t{WordBytes - 1};
        return aligned_guest + ScratchBytes() <= max_bytes;
    }
    static constexpr std::uint32_t Lane(std::uint32_t index) {
        return index & LaneMask;
    }
    static constexpr std::uint32_t Base(std::uint32_t index) {
        return index & ~LaneMask;
    }
    static constexpr std::uint32_t Wave(std::uint32_t index) {
        return index / Width;
    }
    constexpr bool Valid(std::uint32_t index) const {
        return index < invocations;
    }
    constexpr std::uint32_t SafeIndex(std::uint32_t index) const {
        return Valid(index) ? index : invocations - 1;
    }
};
} // namespace Shader
