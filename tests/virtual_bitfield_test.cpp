// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include "shader_recompiler/virtual_bitfield.h"

using namespace Shader::Virtual::Bitfield;

template <typename UInt>
static UInt Reference(UInt value, Word offset, Word width, bool sign_extend) {
    constexpr Word bits = std::numeric_limits<UInt>::digits;
    offset %= bits;
    UInt result = 0;
    Word i = 0;
    for (; i < width && offset + i < bits; ++i)
        result |= ((value >> (offset + i)) & 1u) << i;
    if (sign_extend && i && ((result >> (i - 1)) & 1u))
        for (; i < bits; ++i)
            result |= UInt{1} << i;
    return result;
}

int main() {
    std::uint64_t checks = 0;
    const auto check_masks = [&checks]<typename UInt>() {
        constexpr Word bits = std::numeric_limits<UInt>::digits;
        for (Word width = 0; width < 2 * bits; ++width) {
            for (Word offset = 0; offset < 2 * bits; ++offset) {
                UInt expected = 0;
                const Word first = offset % bits;
                for (Word bit = first; bit < bits && bit < first + width % bits; ++bit)
                    expected |= UInt{1} << bit;
                assert(MakeMask<UInt>(width, offset) == expected);
                ++checks;
            }
        }
    };
    check_masks.operator()<Word>();
    check_masks.operator()<std::uint64_t>();
    std::array<Word, 266> values{0, 1, 0xffffffffu, 0x80000000u, 0x7fffffffu,
                                 0xaaaaaaaau, 0x55555555u, 0x12345678u, 0x87654321u, 0xffu};
    Word random = 0x3bd92e17u;
    for (std::size_t i = 10; i < values.size(); ++i) {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        values[i] = random;
    }
    for (Word value : values) {
        for (Word offset = 0; offset < 64; ++offset) {
            for (Word width = 0; width < 128; ++width) {
                for (bool sign : {false, true}) {
                    const Word control = (width << 16) | offset | 0xff80ff80u;
                    assert(ScalarExtract(value, control, sign) ==
                           Reference(value, offset, width, sign));
                    assert(VectorExtract(value, offset | 0xffff0000u, width | 0x80000000u,
                                         sign) == Reference(value, offset, width % 32, sign));
                    checks += 2;
                }
            }
        }
        for (Word other : values) {
            const auto a = std::uint64_t{value}, b = std::uint64_t{other};
            for (Word c : {0u, 1u, 0xffffffffu, 0x80000000u}) {
                assert(Sad(value, other, c) == static_cast<Word>((a > b ? a - b : b - a) + c));
                ++checks;
            }
        }
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint64_t value = (std::uint64_t{values[i]} << 32) |
                                    values[values.size() - 1 - i];
        for (Word offset = 0; offset < 64; ++offset) {
            for (Word width = 0; width < 128; ++width) {
                for (bool sign : {false, true}) {
                    const Word control = (width << 16) | offset | 0xff80ff80u;
                    assert(ScalarExtract64(value, control, sign) ==
                           Reference(value, offset, width, sign));
                    ++checks;
                }
            }
        }
    }
    std::cout << "virtual bitfield/SAD checks: " << checks << '\n';
}
