// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>

namespace Shader::Virtual::Bitfield {
using Word = std::uint32_t;

// Offset is a five-bit field. A field extending above bit 31 terminates at
// bit 31. Avoid shifts by 32 and signed overflow on all hosts.
constexpr Word Extract(Word value, Word offset, Word width, bool sign_extend) {
    offset &= 31u;
    const Word available = 32u - offset;
    width = width < available ? width : available;
    if (width == 0)
        return 0;
    const Word mask = width == 32 ? ~Word{0} : (Word{1} << width) - 1;
    const Word field = (value >> offset) & mask;
    const Word sign = Word{1} << (width - 1);
    return sign_extend ? (field ^ sign) - sign : field;
}
constexpr Word ScalarExtract(Word value, Word control, bool sign_extend) {
    return Extract(value, control & 31u, (control >> 16) & 127u, sign_extend);
}
constexpr Word VectorExtract(Word value, Word offset, Word width, bool sign_extend) {
    return Extract(value, offset & 31u, width & 31u, sign_extend);
}
constexpr Word Sad(Word a, Word b, Word accumulator) {
    return (a >= b ? a - b : b - a) + accumulator;
}
} // namespace Shader::Virtual::Bitfield
