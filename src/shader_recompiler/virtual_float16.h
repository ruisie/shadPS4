// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include <cstdint>
#include <utility>

namespace Shader::Virtual::Float16 {

using Word = std::uint32_t;

enum class Rounding : Word {
    NearestEven,
    TowardPositive,
    TowardNegative,
    TowardZero,
};

enum class Function : Word { Add, Sub, Mul, Min, Max, SubReverse, Fused };

constexpr Word Sign = 0x8000u;
constexpr Word Infinity = 0x7c00u;
constexpr Word Hidden = 0x400u;
constexpr Word Fraction = Hidden - 1;

constexpr bool Finite(Word half) {
    return (half & Infinity) != Infinity;
}

constexpr bool IsInfinity(Word value) {
    return (value & 0x7fffu) == Infinity;
}
constexpr Word QuietNan(Word value) {
    return value | (Hidden >> 1);
}

constexpr Word Flush(Word half, bool keep_denormals) {
    return keep_denormals || (half & Infinity) ? half : half & Sign;
}

constexpr Word ShiftJam(Word value, unsigned shift) {
    if (shift == 0)
        return value;
    if (shift >= 32)
        return Word{value != 0};
    return (value >> shift) | Word{(value << (32 - shift)) != 0};
}

constexpr Word RoundPack(Word sign, int exponent, Word significand, Word mode) {
    if (exponent < 1) {
        significand = ShiftJam(significand, static_cast<unsigned>(1 - exponent));
        exponent = 1;
    }
    const auto rounding = static_cast<Rounding>(mode & 3u);
    const bool away =
        rounding == (sign ? Rounding::TowardNegative : Rounding::TowardPositive);
    const Word remainder = significand & 7u;
    Word rounded = significand >> 3;
    if ((rounding == Rounding::NearestEven &&
         (remainder > 4 || (remainder == 4 && (rounded & 1)))) ||
        (away && remainder))
        ++rounded;
    if (rounded >= 2 * Hidden) {
        rounded >>= 1;
        ++exponent;
    }
    if (exponent >= 31)
        return sign | ((away || rounding == Rounding::NearestEven) ? Infinity : Infinity - 1);
    if (exponent == 1 && rounded < Hidden)
        return sign | ((mode & 8u) ? rounded : 0);
    return sign | (static_cast<Word>(exponent) << 10) | (rounded & Fraction);
}

constexpr Word Add(Word a, Word b, Word mode) {
    if ((a & ~Sign) < (b & ~Sign))
        std::swap(a, b);
    const Word sign = a & Sign;
    const Word field_a = (a & Infinity) >> 10;
    const Word field_b = (b & Infinity) >> 10;
    int exponent = field_a ? static_cast<int>(field_a) : 1;
    const int exponent_b = field_b ? static_cast<int>(field_b) : 1;
    Word sig_a = ((a & Fraction) | (field_a ? Hidden : 0)) << 3;
    const Word sig_b = ((b & Fraction) | (field_b ? Hidden : 0)) << 3;
    const Word aligned = ShiftJam(sig_b, static_cast<unsigned>(exponent - exponent_b));
    if ((b & Sign) == sign) {
        sig_a += aligned;
        if (sig_a >= (2 * Hidden << 3)) {
            sig_a = ShiftJam(sig_a, 1);
            ++exponent;
        }
    } else {
        sig_a -= aligned;
        if (sig_a == 0)
            return (mode & 3u) == static_cast<Word>(Rounding::TowardNegative) ? Sign : 0;
        while (exponent > 1 && sig_a < (Hidden << 3)) {
            sig_a <<= 1;
            --exponent;
        }
    }
    return RoundPack(sign, exponent, sig_a, mode);
}

constexpr Word Mul(Word a, Word b, Word mode) {
    const Word sign = (a ^ b) & Sign;
    if (!(a & ~Sign) || !(b & ~Sign))
        return sign;
    const auto normalize = [](Word value) {
        const Word field = (value & Infinity) >> 10;
        const Word fraction = value & Fraction;
        if (field)
            return std::pair{fraction | Hidden, static_cast<int>(field)};
        const int shift = 11 - static_cast<int>(std::bit_width(fraction));
        return std::pair{fraction << shift, 1 - shift};
    };
    const auto [sig_a, exp_a] = normalize(a);
    const auto [sig_b, exp_b] = normalize(b);
    const Word product = sig_a * sig_b;
    const bool carry = product >= 2 * Hidden * Hidden;
    return RoundPack(sign, exp_a + exp_b - 15 + static_cast<int>(carry),
                     ShiftJam(product, carry ? 8 : 7), mode);
}

constexpr bool Admissible(Function function, Word a, Word b, Word mode, Word c = 0) {
    a = Flush(a & 0xffffu, mode & 4u);
    b = Flush(b & 0xffffu, mode & 4u);
    c = Flush(c & 0xffffu, mode & 4u);
    if (function <= Function::Mul || function == Function::SubReverse ||
        function == Function::Fused)
        return true;
    const auto nan = [](Word value) { return (value & ~Sign) > Infinity; };
    if (nan(a) || nan(b))
        return false;
    if (function == Function::Add || function == Function::Sub ||
        function == Function::SubReverse) {
        return !IsInfinity(a) || !IsInfinity(b) ||
               bool((a ^ b) & Sign) == (function != Function::Add);
    }
    if (function == Function::Mul) {
        if (!IsInfinity(a) && !IsInfinity(b))
            return true;
        return (a & ~Sign) && (b & ~Sign);
    }
    return true;
}

constexpr Word Fma(Word a, Word b, Word c, Word mode) {
    a = Flush(a & 0xffffu, mode & 4u);
    b = Flush(b & 0xffffu, mode & 4u);
    c = Flush(c & 0xffffu, mode & 4u);
    const auto nan = [](Word value) { return (value & ~Sign) > Infinity; };
    const auto signaling = [&](Word value) { return nan(value) && !(value & (Hidden >> 1)); };
    if (signaling(a)) return QuietNan(a);
    if (signaling(b)) return QuietNan(b);
    if (signaling(c)) return QuietNan(c);
    if (nan(a)) return QuietNan(a);
    if (nan(b)) return QuietNan(b);
    if (nan(c)) return QuietNan(c);
    const bool a_infinite = IsInfinity(a), b_infinite = IsInfinity(b);
    if (a_infinite || b_infinite) {
        const Word product_sign = (a ^ b) & Sign;
        if ((a_infinite && !(b & ~Sign)) || (b_infinite && !(a & ~Sign)) ||
            (IsInfinity(c) && ((c ^ product_sign) & Sign)))
            return QuietNan(Infinity);
        return product_sign | Infinity;
    }
    if (IsInfinity(c))
        return c;
    const auto unpack = [](Word value) {
        const Word exponent = (value & Infinity) >> 10;
        return std::pair{(value & Fraction) | (exponent ? Hidden : 0u),
                         (exponent ? static_cast<int>(exponent) : 1) - 25};
    };
    const auto [sig_a, exp_a] = unpack(a);
    const auto [sig_b, exp_b] = unpack(b);
    const auto [sig_c, exp_c] = unpack(c);
    const Word product = sig_a * sig_b;
    const Word product_sign = (a ^ b) & Sign;
    const Word addend_sign = c & Sign;
    if (!product && !sig_c)
        return product_sign == addend_sign ? product_sign : ((mode & 3u) == 2u ? Sign : 0u);
    const int product_top = product ? static_cast<int>(std::bit_width(product)) - 1 : 0;
    const int addend_top = sig_c ? static_cast<int>(std::bit_width(sig_c)) - 1 : 0;
    const int p_exp = exp_a + exp_b + product_top;
    const int c_exp = exp_c + addend_top;
    const int exponent = !product ? c_exp : !sig_c ? p_exp : (p_exp > c_exp ? p_exp : c_exp);
    const auto shift_jam = [](std::uint64_t value, unsigned shift) -> std::uint64_t {
        if (shift == 0)
            return value;
        if (shift >= 64)
            return value != 0;
        return (value >> shift) | ((value << (64 - shift)) != 0);
    };
    // Close exponents align exactly. Distant terms retain the sticky bit below the guard bits.
    constexpr int precision = 58;
    const auto p = product ? shift_jam(std::uint64_t{product} << (precision - product_top),
                                       static_cast<unsigned>(exponent - p_exp)) : 0;
    const auto q = sig_c ? shift_jam(std::uint64_t{sig_c} << (precision - addend_top),
                                     static_cast<unsigned>(exponent - c_exp)) : 0;
    const auto magnitude = product_sign == addend_sign ? p + q : p >= q ? p - q : q - p;
    if (!magnitude)
        return (mode & 3u) == 2u ? Sign : 0;
    const Word sign = p >= q ? product_sign : addend_sign;
    const int top = static_cast<int>(std::bit_width(magnitude)) - 1;
    const auto significand = top >= 13 ? shift_jam(magnitude, static_cast<unsigned>(top - 13))
                                      : magnitude << (13 - top);
    return RoundPack(sign, exponent - precision + top + 15, static_cast<Word>(significand), mode);
}

constexpr Word Evaluate(Function function, Word a, Word b, Word mode, Word c = 0) {
    a = Flush(a & 0xffffu, mode & 4u);
    b = Flush(b & 0xffffu, mode & 4u);
    c = Flush(c & 0xffffu, mode & 4u);
    if (function == Function::SubReverse) {
        std::swap(a, b);
        function = Function::Sub;
    }
    if (function <= Function::Mul) {
        const auto nan = [](Word value) { return (value & ~Sign) > Infinity; };
        const auto signaling = [&](Word value) { return nan(value) && !(value & (Hidden >> 1)); };
        if (signaling(a)) return QuietNan(a);
        if (signaling(b)) return QuietNan(b);
        if (nan(a)) return QuietNan(a);
        if (nan(b)) return QuietNan(b);
        if (function == Function::Mul) {
            const Word a_abs = a & ~Sign, b_abs = b & ~Sign;
            if ((a_abs == Infinity && b_abs == 0) || (b_abs == Infinity && a_abs == 0))
                return QuietNan(Infinity);
            if (a_abs == Infinity || b_abs == Infinity)
                return ((a ^ b) & Sign) | Infinity;
            return Mul(a, b, mode);
        }
        if (function == Function::Sub)
            b ^= Sign;
        if (IsInfinity(a) && IsInfinity(b) && ((a ^ b) & Sign))
            return QuietNan(Infinity);
        return IsInfinity(a) ? a : IsInfinity(b) ? b : Add(a, b, mode);
    }
    if (function == Function::Fused)
        return Fma(a, b, c, mode);
    switch (function) {
    case Function::Min:
    case Function::Max: {
        const auto key = [](Word half) { return half & Sign ? half ^ 0xffffu : half | Sign; };
        const bool less = key(a) < key(b);
        const Word value = (less == (function == Function::Min)) ? a : b;
        return Flush(value, mode & 8u);
    }
    default:
        return 0;
    }
}

// Scale a binary16 significand by an integral power of two without
// passing through a host floating-point operation. The exponent operand is
// a signed 16-bit value; all intermediate exponent arithmetic fits int32.
// Normalize finite nonzero binary16 magnitudes into an eleven-bit
// significand and a signed biased exponent. This works for subnormals
// without requiring the host's half-float feature or FP control modes.
constexpr std::pair<Word, int> Normalize(Word value) {
    const Word field = (value & Infinity) >> 10;
    Word significand = (value & Fraction) | (field ? Hidden : 0u);
    int exponent = field ? static_cast<int>(field) : 1;
    if (significand)
        while (significand < Hidden) {
            significand <<= 1;
            --exponent;
        }
    return {significand, exponent};
}

enum class UnaryFunction : Word { Reciprocal, Sqrt };

constexpr bool UnaryAdmissible(UnaryFunction fn, Word value, Word mode) {
    value = Flush(value & 0xffffu, mode & 4u);
    if ((value & ~Sign) > Infinity)
        return true;
    return fn == UnaryFunction::Reciprocal || fn == UnaryFunction::Sqrt;
}

// Exact binary16 division of one by a nonzero magnitude using a
// restoring integer quotient with guard/round/sticky bits. Guest
// reciprocal approximation tolerance is a separate verification gate.
constexpr Word Reciprocal(Word value, Word mode) {
    value = Flush(value & 0xffffu, mode & 4u);
    if ((value & ~Sign) > Infinity)
        return QuietNan(value);
    const Word sign = value & Sign;
    if (!(value & ~Sign))
        return sign | Infinity;
    if (IsInfinity(value))
        return sign;
    const auto [denominator, biased] = Normalize(value);
    Word remainder = Hidden;
    int exponent = 30 - biased;
    if (remainder < denominator) {
        remainder <<= 1;
        --exponent;
    }
    Word quotient = 0;
    for (Word bit = 0; bit < 14; ++bit) {
        quotient <<= 1;
        if (remainder >= denominator) {
            remainder -= denominator;
            quotient |= 1;
        }
        if (bit != 13)
            remainder <<= 1;
    }
    return RoundPack(sign, exponent, quotient | Word(remainder != 0), mode);
}

// The radicand has at most 28 bits, including the exponent parity.
// Fourteen restoring steps deliver the 11 significant and three
// rounding bits; unlike binary32 conversion this cannot double round.
constexpr Word Sqrt(Word value, Word mode) {
    value = Flush(value & 0xffffu, mode & 4u);
    if (!(value & ~Sign) || value == Infinity)
        return value;
    if ((value & ~Sign) > Infinity)
        return QuietNan(value);
    if (value & Sign)
        return QuietNan(Infinity);
    const auto [significand, biased] = Normalize(value);
    const int exponent = biased - 15;
    const Word odd = static_cast<Word>(exponent) & 1u;
    Word radicand = significand << (16 + odd);
    Word remainder = 0, root = 0;
    for (Word bit = 0; bit < 14; ++bit) {
        remainder = (remainder << 2) | (radicand >> 26);
        radicand = (radicand << 2) & ((1u << 28) - 1);
        const Word trial = (root << 2) | 1u;
        root <<= 1;
        if (remainder >= trial) {
            remainder -= trial;
            root |= 1u;
        }
    }
    return RoundPack(0, (exponent - static_cast<int>(odd)) / 2 + 15,
                     root | Word(remainder != 0), mode);
}

constexpr Word EvaluateUnary(UnaryFunction fn, Word value, Word mode) {
    return fn == UnaryFunction::Reciprocal ? Reciprocal(value, mode) : Sqrt(value, mode);
}

constexpr Word Ldexp(Word value, Word exponent_bits, Word mode) {
    value = Flush(value & 0xffffu, mode & 4u);
    if ((value & ~Sign) > Infinity)
        return QuietNan(value);
    if (!(value & ~Sign) || IsInfinity(value))
        return value;
    const int power = static_cast<int>(exponent_bits & 32767u) -
                      static_cast<int>(exponent_bits & 32768u);
    const Word field = (value & Infinity) >> 10;
    Word significand = (value & Fraction) | (field ? Hidden : 0u);
    int exponent = field ? static_cast<int>(field) : 1;
    while (significand < Hidden) {
        significand <<= 1;
        --exponent;
    }
    return RoundPack(value & Sign, exponent + power, significand << 3, mode);
}

// Compare separate and fused multiply-add candidates. Do not select a
// rounding model for guest MAD in a case where the results differ.
constexpr bool UnambiguousMad(Word a, Word b, Word c, Word mode, Word& result) {
    if (!Admissible(Function::Mul, a, b, mode) ||
        !Admissible(Function::Fused, a, b, mode, c))
        return false;
    const Word product = Evaluate(Function::Mul, a, b, mode);
    if (!Admissible(Function::Add, product, c, mode))
        return false;
    const Word separate = Evaluate(Function::Add, product, c, mode);
    const Word fused = Evaluate(Function::Fused, a, b, mode, c);
    if (separate != fused)
        return false;
    result = separate;
    return true;
}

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
