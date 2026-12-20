// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include <cstdint>

namespace Shader::Gcn::TextureLowering {

// MIMG address tuples reserve the first four VADDR entries for coordinate
// components; the optional packed gather offset follows those coordinates.
inline constexpr std::uint32_t GatherPackedOffsetVaddrIndex = 4;

struct NativeGatherOperands {
    bool has_lod{};
    bool has_bias{};
    bool has_lod_clamp{};
    bool force_level_zero{};
    bool has_derivatives{};
    bool has_coarse_derivatives{};
    bool is_depth{};
    bool has_offset{};
    bool offset_is_constant{};
    std::uint32_t packed_offset{};
    std::uint32_t dmask{};
};

inline constexpr bool IsPortableGatherOffset(std::uint32_t packed_offset) {
    for (std::uint32_t shift = 0; shift <= 16; shift += 8) {
        const std::uint32_t component = (packed_offset >> shift) & 0x3Fu;
        const std::int32_t signed_component = static_cast<std::int32_t>(component << 26) >> 26;
        if (signed_component < -8 || signed_component > 7) {
            return false;
        }
    }
    return true;
}

inline constexpr bool CanUseNativeGather(const NativeGatherOperands& operands) {
    if (operands.has_lod || operands.has_bias || operands.has_lod_clamp ||
        operands.force_level_zero || operands.has_derivatives ||
        operands.has_coarse_derivatives || std::popcount(operands.dmask) != 1 ||
        (operands.is_depth && (operands.dmask & 1u) == 0)) {
        return false;
    }
    return !operands.has_offset ||
           (operands.offset_is_constant && IsPortableGatherOffset(operands.packed_offset));
}

} // namespace Shader::Gcn::TextureLowering
