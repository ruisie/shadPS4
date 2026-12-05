// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include <cstdint>

namespace Shader::Virtual::IntegerConversion {
using Word = std::uint32_t;

// Integer inputs are not floating-point encodings. The FP32 rounding mode
// applies to the result; integer bits must never pass through denorm flushing.
constexpr Word ToFloat(Word value, bool signed_input, Word mode) {
    const Word sign = signed_input ? value & 0x80000000u : 0u;
    const Word magnitude = sign ? 0u - value : value;
    if (!magnitude)
        return 0;
    const Word exponent = std::bit_width(magnitude) - 1;
    Word significand;
    if (exponent <= 23) {
        significand = magnitude << (23 - exponent);
    } else {
        const Word shift = exponent - 23;
        significand = magnitude >> shift;
        const Word remainder = magnitude & ((1u << shift) - 1);
        const Word half = 1u << (shift - 1);
        const Word rounding = mode & 3u;
        const bool up = rounding == 0 ? remainder > half ||
                                           (remainder == half && (significand & 1u))
                        : rounding == 1 ? !sign && remainder != 0
                        : rounding == 2 ? sign && remainder != 0
                                        : false;
        significand += Word{up};
    }
    // Addition intentionally carries a rounded significand into the exponent.
    return sign | (((exponent + 127) << 23) + significand - 0x800000u);
}

// Truncate toward zero, saturate before conversion, and map either NaN sign
// to zero. No host float-to-integer cast on out-of-range input is required.
constexpr Word FromFloat(Word bits, bool signed_result) {
    const Word magnitude = bits & 0x7fffffffu;
    const bool negative = (bits >> 31) != 0;
    if (magnitude > 0x7f800000u || (!signed_result && negative))
        return 0;
    const int exponent = static_cast<int>(magnitude >> 23) - 127;
    if (exponent < 0)
        return 0;
    if (signed_result && exponent >= 31)
        return negative ? 0x80000000u : 0x7fffffffu;
    if (exponent >= 32)
        return 0xffffffffu;
    const Word sig = (magnitude & 0x7fffffu) | 0x800000u;
    const Word integer = exponent >= 23 ? sig << (exponent - 23) : sig >> (23 - exponent);
    return negative ? 0u - integer : integer;
}

constexpr Word ByteToFloat(Word value, Word byte) {
    return ToFloat((value >> (8 * (byte & 3u))) & 255u, false, 0);
}
} // namespace Shader::Virtual::IntegerConversion
