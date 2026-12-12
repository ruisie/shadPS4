// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>
#include <optional>

namespace Shader::Gcn {

struct HardwareRegisterField {
    std::uint32_t reg;
    std::uint32_t offset;
    std::uint32_t width;

    constexpr bool Within(std::uint32_t first, std::uint32_t end) const {
        return offset >= first && offset < end && width != 0 && width <= end - offset;
    }

    constexpr std::uint32_t Mask() const {
        return 0xffffffffu >> (32u - width);
    }

    constexpr std::uint32_t Read(std::uint32_t word) const {
        return (word >> offset) & Mask();
    }
};

constexpr HardwareRegisterField DecodeHardwareRegisterField(std::uint32_t selector) {
    return {selector & 63u, (selector >> 6u) & 31u, ((selector >> 11u) & 31u) + 1u};
}

inline constexpr std::uint32_t ModeRegister = 1u;
inline constexpr std::uint32_t HardwareIdRegister = 4u;

constexpr bool IsFloatModeField(HardwareRegisterField field) {
    return field.reg == ModeRegister && field.Within(0, 8);
}

constexpr std::optional<std::uint32_t> ReadInitialFloatMode(
    HardwareRegisterField field, std::optional<std::uint32_t> fp32,
    std::optional<std::uint32_t> fp64) {
    if (!IsFloatModeField(field))
        return std::nullopt;
    const std::uint32_t mask = field.Mask() << field.offset;
    if (((mask & 0x33u) != 0 && (!fp32 || *fp32 > 15u)) ||
        ((mask & 0xccu) != 0 && (!fp64 || *fp64 > 15u)))
        return std::nullopt;
    const std::uint32_t single = fp32.value_or(0);
    const std::uint32_t wide = fp64.value_or(0);
    const std::uint32_t mode = (single & 3u) | ((wide & 3u) << 2u) |
                               ((single & 12u) << 2u) | ((wide & 12u) << 4u);
    return field.Read(mode);
}

} // namespace Shader::Gcn
