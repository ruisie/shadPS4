// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace AmdGpu {

enum class Type0Status { Applied, NotType0, Truncated, InvalidRegisterRange };

struct Type0Result {
    Type0Status status;
    std::size_t packet_dwords;
};

// Type-0 contains a 16-bit base DWORD register index, a 14-bit count
// (payload DWORDs minus one) and a sequential register payload.
// Validate the entire packet before writing any registers.
template <typename Write>
constexpr Type0Result ApplyPm4Type0(std::span<const std::uint32_t> packet,
                                   std::size_t register_count, Write&& write) {
    if (packet.empty() || packet[0] >> 30 != 0) {
        return {Type0Status::NotType0, 0};
    }
    const std::size_t count = ((packet[0] >> 16) & 0x3fffu) + 1;
    const std::size_t base = packet[0] & 0xffffu;
    if (count + 1 > packet.size()) {
        return {Type0Status::Truncated, count + 1};
    }
    if (base >= register_count || count > register_count - base) {
        return {Type0Status::InvalidRegisterRange, count + 1};
    }
    for (std::size_t i = 0; i < count; ++i) {
        write(base + i, packet[i + 1]);
    }
    return {Type0Status::Applied, count + 1};
}

} // namespace AmdGpu
