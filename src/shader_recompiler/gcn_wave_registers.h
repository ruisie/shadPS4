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
inline constexpr std::uint32_t ModeLodClampedBit = 10;
inline constexpr std::uint32_t ModeDebugBit = 11;
inline constexpr std::uint32_t StatusRegister = 2u;
inline constexpr std::uint32_t TrapStatusRegister = 3u;
inline constexpr std::uint32_t HardwareIdRegister = 4u;
inline constexpr std::uint32_t TrapExceptionMask = 0x1ffu;
inline constexpr std::uint32_t StatusScc = 1u << 0;
inline constexpr std::uint32_t StatusWavePriority = 3u << 3;
inline constexpr std::uint32_t StatusPrivileged = 1u << 5;
inline constexpr std::uint32_t StatusTrapEnabled = 1u << 6;
inline constexpr std::uint32_t StatusThreadTraceEnabled = 1u << 7;
inline constexpr std::uint32_t StatusInThreadGroup = 1u << 11;
inline constexpr std::uint32_t StatusCondDebugUser = 1u << 20;
inline constexpr std::uint32_t StatusCondDebugSystem = 1u << 21;
inline constexpr std::uint32_t StatusInBarrier = 1u << 12;
inline constexpr std::uint32_t StatusHalted = 1u << 13;
inline constexpr std::uint32_t StatusTrapPending = 1u << 14;
inline constexpr std::uint32_t StatusExecZero = 1u << 9;
inline constexpr std::uint32_t StatusVccZero = 1u << 10;
inline constexpr std::uint32_t StatusValid = 1u << 16;
inline constexpr std::uint32_t LogicalWaveStatus =
    StatusScc | StatusWavePriority | StatusPrivileged | StatusTrapEnabled | StatusThreadTraceEnabled |
    StatusExecZero | StatusVccZero | StatusInThreadGroup | StatusInBarrier | StatusHalted |
    StatusTrapPending |
    StatusValid | StatusCondDebugUser | StatusCondDebugSystem;

constexpr bool IsFloatModeField(HardwareRegisterField field) {
    return field.reg == ModeRegister && field.Within(0, 8);
}

constexpr bool IsLodClampedModeField(HardwareRegisterField field) {
    return field.reg == ModeRegister && field.Within(ModeLodClampedBit, ModeLodClampedBit + 1);
}

constexpr bool IsLodClampedModeReadField(HardwareRegisterField field) {
    return field.reg == ModeRegister && field.offset == ModeLodClampedBit &&
           field.Within(ModeLodClampedBit, ModeDebugBit + 1);
}

constexpr bool IsKnownZeroModeField(HardwareRegisterField field) {
    return field.reg == ModeRegister && field.Within(ModeDebugBit, ModeDebugBit + 1);
}

constexpr bool IsLogicalWaveStatusField(HardwareRegisterField field) {
    return field.reg == StatusRegister && field.Within(0, 32) &&
           ((field.Mask() << field.offset) & ~LogicalWaveStatus) == 0;
}

constexpr bool IsTrapExceptionField(HardwareRegisterField field) {
    return field.reg == TrapStatusRegister && field.Within(0, 9);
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
