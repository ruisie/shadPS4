// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include <cstdint>

namespace Shader::Virtual::Float16 {

using Word = std::uint32_t;

enum class Rounding : Word {
    NearestEven,
    TowardPositive,
    TowardNegative,
    TowardZero,
};

constexpr Word ToFloatBits(Word half) {
    const Word sign = (half & 0x8000u) << 16;
    const Word exponent = (half >> 10) & 31u;
    const Word fraction = half & 0x3ffu;
    if (exponent != 0)
        return sign | ((exponent == 31 ? 255u : exponent + 112) << 23) | (fraction << 13);
    if (fraction == 0)
        return sign;
    const Word top = std::bit_width(fraction) - 1;
    return sign | ((top + 103) << 23) | ((fraction << (23 - top)) & 0x7fffffu);
}

constexpr Word ToQuietFloatBits(Word half) {
    const Word bits = ToFloatBits(half);
    return (bits & 0x7fffffffu) > 0x7f800000u ? bits | 0x400000u : bits;
}

constexpr Word FromFloatBits(Word bits, Rounding rounding) {
    const Word sign = (bits >> 16) & 0x8000u;
    const Word exponent = (bits >> 23) & 255u;
    const Word fraction = bits & 0x7fffffu;
    if (exponent == 255)
        return sign | 0x7c00u | (fraction != 0 ? (fraction >> 13) | 0x200u : 0);
    const bool rounds_away =
        rounding == (sign ? Rounding::TowardNegative : Rounding::TowardPositive);
    if (exponent > 142)
        return sign | (rounds_away || rounding == Rounding::NearestEven ? 0x7c00u : 0x7bffu);

    const Word significand = fraction | (exponent != 0 ? 0x800000u : 0u);
    const Word half_exponent = exponent > 112 ? exponent - 112 : 0;
    const Word shift = half_exponent != 0 ? 13 : 126 - (exponent != 0 ? exponent : 1);
    Word rounded = 0;
    if (shift >= 32) {
        rounded = rounds_away && significand != 0;
    } else {
        rounded = significand >> shift;
        const Word halfway = 1u << (shift - 1);
        const Word remainder = significand & ((halfway << 1) - 1);
        const bool nearest = rounding == Rounding::NearestEven &&
                             (remainder > halfway || (remainder == halfway && (rounded & 1u)));
        rounded += Word{nearest || (rounds_away && remainder != 0)};
    }
    // Allow a carry from the rounded significand into the next exponent.
    return sign | (half_exponent != 0 ? ((half_exponent - 1) << 10) + rounded : rounded);
}

} // namespace Shader::Virtual::Float16
