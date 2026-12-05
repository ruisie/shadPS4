// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>
#include <utility>
#include "shader_recompiler/virtual_float16.h"
#include "shader_recompiler/virtual_integer_conversion.h"

namespace Shader::Virtual::Float32 {

// Finite binary32 arithmetic. Rounding and denormal controls follow the
// guest register encoding. Nonfinite inputs require separate certification.
using Word = std::uint32_t;
enum class Function : Word {
    Add,
    Sub,
    Mul,
    Trunc,
    Ceil,
    Floor,
    RoundEven,
    I32ToF32,
    U32ToF32,
    F32ToI32,
    F32ToU32,
    Byte0ToF32,
    Byte1ToF32,
    Byte2ToF32,
    Byte3ToF32,
    F32ToF16,
    F16ToF32,
    PackF16Rtz,
};
static_assert(static_cast<Word>(Function::I32ToF32) == 7);
static_assert(static_cast<Word>(Function::Byte3ToF32) == 14);
static_assert(static_cast<Word>(Function::F32ToF16) == 15);
static_assert(static_cast<Word>(Function::F16ToF32) == 16);
static_assert(static_cast<Word>(Function::PackF16Rtz) == 17);

constexpr bool IsConversion(Function f) {
    return f >= Function::I32ToF32 && f <= Function::PackF16Rtz;
}
static_assert(static_cast<Word>(Function::Trunc) == 3);
static_assert(static_cast<Word>(Function::Ceil) == 4);
static_assert(static_cast<Word>(Function::Floor) == 5);
static_assert(static_cast<Word>(Function::RoundEven) == 6);
constexpr Word Sign = 0x80000000u;
constexpr Word Fraction = 0x007fffffu;
constexpr Word Infinity = 0x7f800000u;

constexpr bool Finite(Word x) {
    return (x & Infinity) != Infinity;
}
constexpr Word FlushInput(Word x, Word mode) {
    return (mode & 4u) == 0 && (x & Infinity) == 0 ? x & Sign : x;
}
constexpr Word ShiftJam(Word x, unsigned n) {
    if (!n)
        return x;
    if (n >= 32)
        return Word{x != 0};
    return (x >> n) | Word{(x << (32 - n)) != 0};
}
constexpr Word RoundPack(Word sign, int exp, Word sig, Word mode) {
    if (exp < 1) {
        sig = ShiftJam(sig, static_cast<unsigned>(1 - exp));
        exp = 1;
    }
    const Word remainder = sig & 7u;
    Word rounded = sig >> 3;
    const Word rounding = mode & 3u;
    const bool up = rounding == 0   ? (remainder > 4 || (remainder == 4 && (rounded & 1u)))
                    : rounding == 1 ? (sign == 0 && remainder != 0)
                    : rounding == 2 ? (sign != 0 && remainder != 0)
                                    : false;
    rounded += Word{up};
    if (rounded >= 0x1000000u) {
        rounded >>= 1;
        ++exp;
    }
    if (exp >= 255) {
        const bool inf =
            rounding == 0 || (rounding == 1 && sign == 0) || (rounding == 2 && sign != 0);
        return sign | (inf ? Infinity : Infinity - 1);
    }
    if (exp == 1 && rounded < 0x800000u) {
        return sign | ((mode & 8u) ? rounded : 0);
    }
    return sign | (Word(exp) << 23) | (rounded & Fraction);
}
constexpr Word Add(Word a, Word b, Word mode) {
    Word sign = a & Sign;
    int ea = static_cast<int>((a >> 23) & 255u), eb = static_cast<int>((b >> 23) & 255u);
    Word sa = (a & Fraction) | (ea ? 0x800000u : 0);
    Word sb = (b & Fraction) | (eb ? 0x800000u : 0);
    ea = ea ? ea : 1;
    eb = eb ? eb : 1;
    if (ea < eb || (ea == eb && sa < sb)) {
        std::swap(a, b);
        std::swap(ea, eb);
        std::swap(sa, sb);
        sign = a & Sign;
    }
    sa <<= 3;
    sb = ShiftJam(sb << 3, static_cast<unsigned>(ea - eb));
    Word sig;
    if (((a ^ b) & Sign) == 0) {
        sig = sa + sb;
        if (sig & 0x8000000u) {
            sig = ShiftJam(sig, 1);
            ++ea;
        }
    } else {
        sig = sa - sb;
        if (!sig)
            return (mode & 3u) == 2 ? Sign : 0;
        while (sig < 0x4000000u && ea > 1) {
            sig <<= 1;
            --ea;
        }
    }
    return RoundPack(sign, ea, sig, mode);
}
constexpr Word Mul(Word a, Word b, Word mode) {
    const Word sign = (a ^ b) & Sign;
    int ea = static_cast<int>((a >> 23) & 255u), eb = static_cast<int>((b >> 23) & 255u);
    Word sa = (a & Fraction) | (ea ? 0x800000u : 0);
    Word sb = (b & Fraction) | (eb ? 0x800000u : 0);
    if (!sa || !sb)
        return sign;
    ea = ea ? ea : 1;
    eb = eb ? eb : 1;
    while (sa < 0x800000u) {
        sa <<= 1;
        --ea;
    }
    while (sb < 0x800000u) {
        sb <<= 1;
        --eb;
    }
    const std::uint64_t product = std::uint64_t{sa} * sb;
    const bool high = (product & (std::uint64_t{1} << 47)) != 0;
    const unsigned shift = high ? 21 : 20;
    const Word sig = static_cast<Word>(product >> shift) |
                     Word{(product & ((std::uint64_t{1} << shift) - 1)) != 0};
    return RoundPack(sign, ea + eb - 127 + int(high), sig, mode);
}
// Keep the exact 48-bit product and align the addend at bit 62.
// A sticky bit represents discarded low bits. Only the final result is
// rounded, even when the intermediate product would overflow binary32.
constexpr std::uint64_t ShiftJam64(std::uint64_t x, unsigned n) {
    if (!n)
        return x;
    if (n >= 64)
        return x != 0;
    return (x >> n) | std::uint64_t{(x << (64 - n)) != 0};
}
struct Normalized {
    Word sig{};
    int exp{};
};
constexpr Normalized Normalize(Word x) {
    int exp = static_cast<int>((x >> 23) & 255u);
    Word sig = (x & Fraction) | (exp ? 0x800000u : 0);
    exp = exp ? exp : 1;
    if (sig) {
        while (sig < 0x800000u) {
            sig <<= 1;
            --exp;
        }
    }
    return {sig, exp};
}
constexpr Word Fma(Word a, Word b, Word c, Word mode) {
    a = FlushInput(a, mode);
    b = FlushInput(b, mode);
    c = FlushInput(c, mode);
    const auto na = Normalize(a), nb = Normalize(b), nc = Normalize(c);
    Word sign = (a ^ b) & Sign, cs = c & Sign;
    if (!na.sig || !nb.sig)
        return Add(sign, c, mode);
    if (!nc.sig)
        return Mul(a, b, mode);
    const std::uint64_t product = std::uint64_t{na.sig} * nb.sig;
    const bool high = (product & (std::uint64_t{1} << 47)) != 0;
    int ep = na.exp + nb.exp - 127 + int(high), ec = nc.exp;
    std::uint64_t x = product << (high ? 15 : 16);
    std::uint64_t y = std::uint64_t{nc.sig} << 39;
    if (ep < ec || (ep == ec && x < y)) {
        std::swap(x, y);
        std::swap(ep, ec);
        std::swap(sign, cs);
    }
    y = ShiftJam64(y, static_cast<unsigned>(ep - ec));
    if (sign == cs) {
        x += y;
        if (x & (std::uint64_t{1} << 63)) {
            x = ShiftJam64(x, 1);
            ++ep;
        }
    } else {
        x -= y;
        if (!x)
            return (mode & 3u) == 2 ? Sign : 0;
        while (x < (std::uint64_t{1} << 62)) {
            x <<= 1;
            --ep;
        }
    }
    return RoundPack(sign, ep, static_cast<Word>(ShiftJam64(x, 36)), mode);
}

constexpr Word RoundIntegral(Function f, Word value) {
    const Word sign = value & Sign;
    const Word magnitude = value & ~Sign;
    const int exponent = static_cast<int>(magnitude >> 23) - 127;
    if (magnitude == 0 || exponent >= 23)
        return value;

    const bool away = (f == Function::Ceil && !sign) || (f == Function::Floor && sign);
    if (exponent < 0) {
        const bool up = away || (f == Function::RoundEven && magnitude > 0x3f000000u);
        return sign | (up ? 0x3f800000u : 0u);
    }
    const Word unit = Word{1} << (23 - exponent);
    const Word remainder = magnitude & (unit - 1);
    const Word halfway = unit >> 1;
    const bool nearest = f == Function::RoundEven &&
                         (remainder > halfway || (remainder == halfway && (magnitude & unit)));
    const Word truncated = magnitude - remainder;
    return sign | (truncated + (nearest || (away && remainder) ? unit : 0u));
}

constexpr Word Evaluate(Function f, Word a, Word b, Word mode) {
    // GCN 1.0/1.1 preserves half denormals in these conversions. The
    // single-value narrowing conversion takes the FP32 rounding direction.
    if (f == Function::F32ToF16)
        return Float16::FromFloatBits(a, static_cast<Float16::Rounding>(mode & 3u));
    if (f == Function::F16ToF32) {
        const Word bits = Float16::ToFloatBits(a);
        return (bits & ~Sign) > Infinity ? bits | 0x400000u : bits;
    }
    if (f == Function::PackF16Rtz) {
        return Float16::FromFloatBits(a, Float16::Rounding::TowardZero) |
               (Float16::FromFloatBits(b, Float16::Rounding::TowardZero) << 16);
    }
    if (f == Function::I32ToF32 || f == Function::U32ToF32)
        return IntegerConversion::ToFloat(a, f == Function::I32ToF32, mode);
    if (f == Function::F32ToI32 || f == Function::F32ToU32)
        return IntegerConversion::FromFloat(a, f == Function::F32ToI32);
    if (f >= Function::Byte0ToF32)
        return IntegerConversion::ByteToFloat(a, static_cast<Word>(f) -
                                                     static_cast<Word>(Function::Byte0ToF32));
    a = FlushInput(a, mode);
    if (f >= Function::Trunc)
        return RoundIntegral(f, a);
    b = FlushInput(b, mode);
    return f == Function::Mul ? Mul(a, b, mode) : Add(a, f == Function::Sub ? b ^ Sign : b, mode);
}

} // namespace Shader::Virtual::Float32
