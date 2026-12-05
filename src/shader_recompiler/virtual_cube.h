// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>

namespace Shader::Virtual::Cube {

using Word = std::uint32_t;
enum class Function : Word { Face, S, T, Major };
constexpr Word Sign = 0x80000000u;
constexpr Word Magnitude(Word x) { return x & ~Sign; }
constexpr bool Negative(Word x) { return x > Sign; }
constexpr bool NormalOrZero(Word x) {
    const Word mag = Magnitude(x);
    return mag == 0 || (mag >= 0x00800000u && mag < 0x7f800000u);
}
// Match the existing portable SPIR-V cube calculation (Z > Y > X on ties).
// This is a candidate for the guest hardware semantics, not a PS4 measurement.
constexpr unsigned Axis(Word x, Word y, Word z) {
    const Word ax = Magnitude(x), ay = Magnitude(y), az = Magnitude(z);
    return az >= ax && az >= ay ? 2 : ay >= ax ? 1 : 0;
}
// Subnormal inputs and nonfinite inputs require guest-specific evidence.
// Doubling a normal value is exact unless it overflows. Reject that case too.
constexpr bool Valid(Function fn, Word x, Word y, Word z) {
    if (fn > Function::Major || !NormalOrZero(x) || !NormalOrZero(y) || !NormalOrZero(z))
        return false;
    if (fn != Function::Major)
        return true;
    const auto axis = Axis(x, y, z);
    return Magnitude(axis == 2 ? z : axis == 1 ? y : x) < 0x7f000000u;
}
// Precondition: Valid(fn, x, y, z). All operations use binary32 words,
// without host floating point rounding or denormal control dependencies.
constexpr Word Evaluate(Function fn, Word x, Word y, Word z) {
    const auto axis = Axis(x, y, z);
    const Word major = axis == 2 ? z : axis == 1 ? y : x;
    const bool negative = Negative(major);
    switch (fn) {
    case Function::Face: {
        constexpr Word faces[] = {0, 0x3f800000u, 0x40000000u, 0x40400000u,
                                  0x40800000u, 0x40a00000u};
        return faces[2 * axis + unsigned(negative)];
    }
    case Function::S:
        return axis == 0 ? (negative ? z : z ^ Sign)
                         : axis == 1 ? x : (negative ? x ^ Sign : x);
    case Function::T:
        return axis == 1 ? (negative ? z ^ Sign : z) : y ^ Sign;
    case Function::Major:
        return Magnitude(major) == 0 ? major : major + 0x00800000u;
    }
    return 0; // Unreachable for valid inputs.
}
} // namespace Shader::Virtual::Cube
