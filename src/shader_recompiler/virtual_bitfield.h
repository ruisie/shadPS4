// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>
#include <limits>

namespace Shader::Virtual::Bitfield {
using Word = std::uint32_t;

template <typename UInt>
constexpr UInt MakeMask(Word width, Word offset) {
    constexpr Word bits = std::numeric_limits<UInt>::digits;
    return ((UInt{1} << (width & (bits - 1))) - 1) << (offset & (bits - 1));
}

template <typename UInt>
constexpr UInt Extract(UInt value, Word offset, Word width, bool sign_extend) {
    constexpr Word bits = std::numeric_limits<UInt>::digits;
    offset &= bits - 1;
    const Word available = bits - offset;
    width = width < available ? width : available;
    if (width == 0)
        return 0;
    const UInt mask = width == bits ? ~UInt{0} : (UInt{1} << width) - 1;
    const UInt field = (value >> offset) & mask;
    const UInt sign = UInt{1} << (width - 1);
    return sign_extend ? (field ^ sign) - sign : field;
}
constexpr Word ScalarExtract(Word value, Word control, bool sign_extend) {
    return Extract(value, control & 31u, (control >> 16) & 127u, sign_extend);
}
constexpr std::uint64_t ScalarExtract64(std::uint64_t value, Word control, bool sign_extend) {
    return Extract(value, control & 63u, (control >> 16) & 127u, sign_extend);
}
constexpr Word VectorExtract(Word value, Word offset, Word width, bool sign_extend) {
    return Extract(value, offset & 31u, width & 31u, sign_extend);
}
constexpr Word Sad(Word a, Word b, Word accumulator) {
    return (a >= b ? a - b : b - a) + accumulator;
}
} // namespace Shader::Virtual::Bitfield
