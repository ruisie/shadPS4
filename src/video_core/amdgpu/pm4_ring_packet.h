// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace AmdGpu {

constexpr std::size_t Pm4PacketDwords(std::uint32_t header) {
    switch (header >> 30) {
    case 0:
        return ((header >> 16) & 0x3fffu) + 2;
    case 3:
        // The special count=-1 NOP is a single DWORD of padding.
        if ((header & 0xffffff00u) == 0xffff1000u) {
            return 1;
        }
        return ((header >> 16) & 0x3fffu) + 2;
    case 2:
        return 1;
    default:
        return 0; // Reserved packet type on this command processor.
    }
}

// Match only a complete future DISPATCH_DIRECT packet in this submission.
inline const std::uint32_t* Pm4DispatchPatchTarget(std::span<const std::uint32_t> future,
                                                   std::uintptr_t destination,
                                                   std::size_t bytes) {
    constexpr std::size_t word = sizeof(std::uint32_t);
    constexpr std::size_t dispatch_words = 5;
    if (bytes != 3 * word || future.size() < dispatch_words) {
        return nullptr;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(future.data());
    if (destination < base || destination - base < word ||
        (destination - base) % word != 0) {
        return nullptr;
    }
    const auto index = (destination - base) / word - 1;
    if (index > future.size() - dispatch_words) {
        return nullptr;
    }
    const auto header = future[index];
    const auto count = Pm4PacketDwords(header);
    if ((header & 0xc000ff00u) != 0xc0001500u || count < dispatch_words ||
        count > future.size() - index) {
        return nullptr;
    }
    // The same opcode bits can occur inside another packet's payload.
    for (std::size_t cursor = 0; cursor < index;) {
        const auto packet_words = Pm4PacketDwords(future[cursor]);
        if (packet_words == 0 || packet_words > index - cursor) {
            return nullptr;
        }
        cursor += packet_words;
    }
    return future.data() + index;
}

struct Pm4RingPacket {
    std::span<const std::uint32_t> words;
    std::size_t consumed{};
    bool invalid{};
};

// One assembler per ring. Complete packets remain valid until the next Read.
// Incomplete packets may arrive in any number of successive submissions.
class Pm4RingAssembler {
public:
    Pm4RingPacket Read(std::span<const std::uint32_t> input) {
        if (!partial) {
            storage.clear();
        }
        if (input.empty()) {
            return {};
        }
        const auto count = Pm4PacketDwords(partial ? storage.front() : input.front());
        if (count == 0) {
            partial = false;
            storage.clear();
            return {{}, input.size(), true};
        }
        if (!partial && input.size() >= count) {
            return {input.first(count), count, false};
        }
        const auto consumed = std::min(input.size(), count - storage.size());
        storage.insert(storage.end(), input.begin(), input.begin() + consumed);
        partial = storage.size() != count;
        return {partial ? std::span<const std::uint32_t>{} : std::span<const std::uint32_t>{storage},
                consumed, false};
    }

private:
    std::vector<std::uint32_t> storage;
    bool partial{};
};

} // namespace AmdGpu
