// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <optional>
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
    Min,
    Max,
    Fract,
    FrexpExponent,
    FrexpMantissa,
    Ldexp,
    FloorToI32,
    RoundPlusHalfToI32,
    OffsetI4ToF32,
    Reciprocal,
    Sqrt,
    ReciprocalSqrt,
    LegacyMul,
    LegacyMin,
    LegacyMax,
    ReciprocalClamp,
    ReciprocalLegacy,
    ReciprocalSqrtClamp,
    ReciprocalSqrtLegacy,
    Exp2,
    Log2,
    Log2Clamp,
    SinTurns,
    CosTurns,
    PackUnorm16,
    PackSnorm16,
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
constexpr bool IsNan(Word value) {
    return (value & ~Sign) > Infinity;
}
constexpr bool IsSignalingNan(Word value) {
    return IsNan(value) && (value & 0x00400000u) == 0;
}
constexpr Word QuietNan(Word value) {
    return value | 0x00400000u;
}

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
constexpr Word Mul(Word a, Word b, Word mode, int scale = 0) {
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
    return RoundPack(sign, ea + eb - 127 + int(high) + scale, sig, mode);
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
constexpr Word Fma(Word a, Word b, Word c, Word mode, int scale = 0) {
    a = FlushInput(a, mode);
    b = FlushInput(b, mode);
    c = FlushInput(c, mode);
    if (IsSignalingNan(a)) return QuietNan(a);
    if (IsSignalingNan(b)) return QuietNan(b);
    if (IsSignalingNan(c)) return QuietNan(c);
    if (IsNan(a)) return QuietNan(a);
    if (IsNan(b)) return QuietNan(b);
    if (IsNan(c)) return QuietNan(c);
    const bool a_infinite = (a & ~Sign) == Infinity;
    const bool b_infinite = (b & ~Sign) == Infinity;
    if (a_infinite || b_infinite) {
        const Word product_sign = (a ^ b) & Sign;
        if ((a_infinite && (b & ~Sign) == 0) || (b_infinite && (a & ~Sign) == 0) ||
            ((c & ~Sign) == Infinity && ((c ^ product_sign) & Sign)))
            return 0x7fc00000u;
        return product_sign | Infinity;
    }
    if ((c & ~Sign) == Infinity)
        return c;
    const auto na = Normalize(a), nb = Normalize(b), nc = Normalize(c);
    Word sign = (a ^ b) & Sign, cs = c & Sign;
    if (!na.sig || !nb.sig) {
        if (scale == 0 || !nc.sig)
            return Add(sign, c, mode);
        return RoundPack(cs, nc.exp + scale, nc.sig << 3, mode);
    }
    if (!nc.sig)
        return Mul(a, b, mode, scale);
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
    return RoundPack(sign, ep + scale, static_cast<Word>(ShiftJam64(x, 36)), mode);
}

// Integer-only normalized division and restoring square root. The
// numerical result is correctly rounded in the selected binary32 mode.
// The guest approximation table is not part of this candidate.
constexpr Word Divide(Word numerator, Word denominator, Word mode) {
    numerator = FlushInput(numerator, mode);
    denominator = FlushInput(denominator, mode);
    auto n = Normalize(numerator);
    const auto d = Normalize(denominator);
    const Word sign = (numerator ^ denominator) & Sign;
    if (!d.sig) return sign | Infinity;
    if (!n.sig) return sign;
    int exp = n.exp - d.exp + 127;
    if (n.sig < d.sig) {
        n.sig <<= 1;
        --exp;
    }
    Word quotient = 0;
    for (unsigned bit = 0; bit < 27; ++bit) {
        quotient <<= 1;
        if (n.sig >= d.sig) {
            n.sig -= d.sig;
            quotient |= 1;
        }
        if (bit != 26)
            n.sig <<= 1;
    }
    return RoundPack(sign, exp, quotient | Word(n.sig != 0), mode);
}
constexpr Word Sqrt(Word input, Word mode) {
    input = FlushInput(input, mode);
    if ((input & ~Sign) == 0 || input == Infinity)
        return input;
    if (IsNan(input) || (input & Sign))
        return QuietNan(input & Sign ? Infinity : input);
    const auto normalized = Normalize(input);
    const int exp = normalized.exp - 127;
    const unsigned odd = static_cast<unsigned>(exp) & 1u;
    // Read a 54-bit radicand. Root has 24 significand and three GRS
    // bits, so all restoring remainder/trial values fit in 32 bits.
    std::uint64_t radicand = std::uint64_t(normalized.sig) << (29 + odd);
    Word remainder = 0, root = 0;
    for (unsigned bit = 0; bit < 27; ++bit) {
        remainder = (remainder << 2) | Word(radicand >> 52);
        radicand = (radicand << 2) & ((std::uint64_t{1} << 54) - 1);
        const Word trial = (root << 2) | 1u;
        root <<= 1;
        if (remainder >= trial) {
            remainder -= trial;
            root |= 1u;
        }
    }
    return RoundPack(0, (exp - int(odd)) / 2 + 127, root | Word(remainder != 0), mode);
}
constexpr bool Approximation(Function f) {
    return f >= Function::Reciprocal && f <= Function::ReciprocalSqrt;
}
constexpr bool ApproximationAdmissible(Function f, Word a, Word mode) {
    a = FlushInput(a, mode);
    if (IsNan(a))
        return true;
    if (f == Function::Reciprocal) {
        if ((a & ~Sign) == 0 || (a & ~Sign) == Infinity)
            return true;
        const Word exp = (a >> 23) & 255u;
        return exp >= 2 && exp <= 252;
    }
    if (a & Sign)
        return true;
    return !(a & ~Sign) || a == Infinity || a == (Sign | Infinity) ||
           (Finite(a) && !(a & Sign));
}
constexpr Word EvalApproximation(Function f, Word a, Word mode) {
    a = FlushInput(a, mode);
    constexpr Word one = 0x3f800000u;
    if (IsNan(a))
        return QuietNan(a);
    if (f == Function::Reciprocal) {
        if ((a & ~Sign) == Infinity) return a & Sign;
        if ((a & ~Sign) == 0) return (a & Sign) | Infinity;
        return Divide(one, a, mode);
    }
    if ((a & Sign) && (a & ~Sign))
        return QuietNan(Infinity);
    const Word root = Sqrt(a, mode);
    if (f == Function::Sqrt) return root;
    if (root == Infinity) return 0;
    // RSQ is intentionally a two-step numerical candidate, not a claim
    // of a correctly rounded reciprocal square root or PS4 ROM result.
    return Divide(one, root, mode);
}

enum class DivisionFunction : Word { Scale, Fmas, Fixup };
struct DivisionScaleResult { Word value; bool flag; };
constexpr bool Normal(Word x) { return (x & Infinity) != 0 && Finite(x); }
constexpr int Exponent(Word x) { return int((x >> 23) & 255u); }
constexpr Word FlushOutput(Word value, Word mode);
constexpr std::optional<Word> DivisionScaleInput(Word input, int amount, Word mode) {
    input = FlushInput(input, mode);
    if (!Finite(input))
        return std::nullopt;
    if (!(input & ~Sign))
        return input;
    const auto normalized = Normalize(input);
    const Word result = RoundPack(input & Sign, normalized.exp + amount,
                                  normalized.sig << 3, mode);
    return result;
}
constexpr std::optional<DivisionScaleResult> DivisionScale(Word input, Word denominator,
                                                            Word numerator, Word mode) {
    input = FlushInput(input, mode);
    denominator = FlushInput(denominator, mode);
    numerator = FlushInput(numerator, mode);
    if (!Finite(input))
        return DivisionScaleResult{IsNan(input) ? QuietNan(input) : input, false};
    if (!Finite(denominator) || !Finite(numerator) || !(denominator & ~Sign) ||
        !(numerator & ~Sign))
        return DivisionScaleResult{input, false};
    // Normalize first so subnormal operands use their effective exponent.
    const int d = Normalize(denominator).exp, n = Normalize(numerator).exp, delta = n - d;
    int scale = 0;
    if (delta >= 96) {
        scale = input == denominator ? 64 : 0;
    } else if (d >= 253) {
        scale = input == denominator || delta > -96 ? -64 : 0;
    } else if (delta <= -96) {
        scale = input == numerator ? 64 : 0;
    } else if (n <= 24) {
        scale = 64;
    }
    Word value = input;
    if (scale) {
        const auto scaled = DivisionScaleInput(input, scale, mode);
        if (!scaled)
            return std::nullopt;
        value = *scaled;
    }
    return DivisionScaleResult{value, scale != 0};
}
constexpr std::optional<Word> DivisionFixup(Word quotient, Word denominator, Word numerator,
                                             Word mode) {
    quotient = FlushInput(quotient, mode);
    denominator = FlushInput(denominator, mode);
    numerator = FlushInput(numerator, mode);
    const Word quotient_denominator_sign = (quotient ^ denominator) & Sign;
    const Word operand_sign = (denominator ^ numerator) & Sign;
    // FIXUP selects and quiets an input NaN before considering the ordinary
    // zero/infinity cases. Preserve that source payload instead of relying on
    // a host exception result.
    if (IsSignalingNan(numerator))
        return FlushOutput(QuietNan(numerator), mode);
    if (IsNan(denominator))
        return FlushOutput(QuietNan(denominator), mode);
    if (IsNan(numerator))
        return FlushOutput(QuietNan(numerator), mode);
    const Word d = denominator & ~Sign, n = numerator & ~Sign;
    if ((!d && !n) || (d == Infinity && n == Infinity))
        return 0xffc00000u;
    if (!d || n == Infinity)
        return (d ? operand_sign : quotient_denominator_sign) | Infinity;
    if (d == Infinity || !n)
        return d == Infinity ? quotient_denominator_sign : operand_sign;
    // The public FIXUP rule retains the quotient candidate, including its
    // sign. A NaN candidate has no useful finite magnitude, so repair it with
    // the same integer-only divider used by the virtual arithmetic profile.
    const Word result = IsNan(quotient) ? Divide(numerator, denominator, mode) : quotient;
    return FlushOutput(result, mode);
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

// Ordered binary32 keys are monotonic across finite values and infinities.
// Signed zero has a stable ordering for min/max; NaN selection remains
// outside this candidate profile until the guest's IEEE mode is measured.
constexpr Word OrderedKey(Word value) {
    return value & Sign ? ~value : value ^ Sign;
}
constexpr Word FlushOutput(Word value, Word mode) {
    return !(mode & 8u) && !(value & Infinity) ? value & Sign : value;
}
constexpr Word SelectMinMax(Word a, Word b, bool maximum, Word mode) {
    a = FlushInput(a, mode);
    b = FlushInput(b, mode);
    const bool less = OrderedKey(a) < OrderedKey(b);
    return FlushOutput((less != maximum) ? a : b, mode);
}
constexpr Word FrexpExponent(Word a, Word mode) {
    const auto n = Normalize(FlushInput(a, mode));
    return n.sig ? static_cast<Word>(n.exp - 126) : 0u;
}
constexpr Word FrexpMantissa(Word a, Word mode) {
    a = FlushInput(a, mode);
    const auto n = Normalize(a);
    return n.sig ? (a & Sign) | (126u << 23) | (n.sig & Fraction) : a & Sign;
}
constexpr Word Scale(Word a, Word exponent, Word mode) {
    a = FlushInput(a, mode);
    if (IsNan(a))
        return QuietNan(a);
    if ((a & ~Sign) == Infinity || !(a & ~Sign))
        return a;
    const auto n = Normalize(a);
    if (!n.sig)
        return a & Sign;
    // Bound the integer exponent before adding it, avoiding overflow and
    // keeping RoundPack's sticky shift within its defined integer domain.
    const auto signed_exponent = static_cast<std::int32_t>(
        exponent <= 0x7fffffffu ? static_cast<std::int64_t>(exponent)
                                : static_cast<std::int64_t>(exponent) - 0x100000000ll);
    const int scale = signed_exponent > 512 ? 512 :
                      signed_exponent < -512 ? -512 : signed_exponent;
    return RoundPack(a & Sign, n.exp + scale, n.sig << 3, mode);
}
constexpr Word FractionalPart(Word a, Word mode) {
    a = FlushInput(a, mode);
    if (IsNan(a))
        return QuietNan(a);
    if ((a & ~Sign) == Infinity)
        return QuietNan(Infinity);
    // Integral inputs, including signed zero, have a positive zero
    // fractional part. For negative nonintegers the floor is below a.
    const Word floor = RoundIntegral(Function::Floor, a);
    if ((floor & ~Sign) == (a & ~Sign) && ((floor ^ a) & Sign) == 0)
        return 0;
    return Add(a, floor ^ Sign, mode);
}
// Floating VOP3 modifiers are applied in guest order. Integer-valued
// sources and results must not be reinterpreted as binary32.
constexpr bool LegacyZero(Word value, Word mode) {
    return (FlushInput(value, mode) & ~Sign) == 0;
}
constexpr Word LegacyMultiply(Word a, Word b, Word mode) {
    if (LegacyZero(a, mode) || LegacyZero(b, mode))
        return 0;
    return Mul(FlushInput(a, mode), FlushInput(b, mode), mode);
}
constexpr bool LegacyMultiplyAdmissible(Word a, Word b, Word mode) {
    return LegacyZero(a, mode) || LegacyZero(b, mode) || (Finite(a) && Finite(b));
}
// Candidate numerical SFU profile. All arithmetic is evaluated through the
// same binary32 integer implementation as the ordinary ALU. This avoids
// depending on the host GPU's transcendental instructions or subgroup size.
// The GCN approximation ROM and exceptional NaN payloads are not certified.
// Polynomial evaluation uses RN and preserved internal denormals; guest
// denormal controls are applied at the input/output boundary.
constexpr bool ExtendedApproximation(Function f) {
    return f >= Function::ReciprocalClamp && f <= Function::CosTurns;
}
constexpr bool ExtendedApproximationAdmissible(Function f, Word input, Word mode) {
    const Word a = FlushInput(input, mode);
    const Word magnitude = a & ~Sign;
    if (f == Function::ReciprocalClamp || f == Function::ReciprocalLegacy)
        return ApproximationAdmissible(Function::Reciprocal, a, mode);
    if (f == Function::ReciprocalSqrtClamp || f == Function::ReciprocalSqrtLegacy)
        return ApproximationAdmissible(Function::ReciprocalSqrt, a, mode);
    if (IsNan(a))
        return true;
    if ((f == Function::Log2 || f == Function::Log2Clamp) && (a & Sign) && magnitude)
        return true;
    if ((f == Function::SinTurns || f == Function::CosTurns) && magnitude == Infinity)
        return true;
    if (mode & 3u)
        return false;
    if (f == Function::Exp2)
        return true;
    if (f == Function::Log2 || f == Function::Log2Clamp)
        return true;
    // Only the documented bounded-turn profile. Larger inputs need an
    // observation of the specific GCN generation.
    return magnitude <= 0x43800000u; // 256 turns
}
template <std::size_t N>
constexpr Word SfuPolynomial(const Word (&coefficients)[N], Word x) {
    Word value = coefficients[N - 1];
    for (std::size_t i = N - 1; i > 0; --i)
        value = Fma(value, x, coefficients[i - 1], 12);
    return value;
}
constexpr Word SfuExp2(Word a, Word mode) {
    const Word magnitude = a & ~Sign;
    if (magnitude == Infinity)
        return a & Sign ? 0u : Infinity;
    if (a & Sign ? magnitude >= 0x43160000u : magnitude >= 0x43000000u)
        return a & Sign ? 0u : Infinity; // <= -150 or >= 128
    const Word integral = RoundIntegral(Function::RoundEven, a);
    const Word exponent = IntegerConversion::FromFloat(integral, true);
    const Word remainder = Add(a, integral ^ Sign, 12);
    constexpr Word coefficients[] = {0x3f800000u, 0x3f317218u, 0x3e75fdf0u, 0x3d635847u, 0x3c1d955bu, 0x3aaec3ffu, 0x39218489u, 0x377fe5feu, 0x35b16011u};
    return Scale(SfuPolynomial(coefficients, remainder), exponent, mode);
}
constexpr Word SfuLog2(Word a, Word mode, bool clamped) {
    if (!(a & ~Sign))
        return clamped ? 0xff7fffffu : 0xff800000u;
    if (a == Infinity)
        return clamped ? 0x7f7fffffu : Infinity;
    const auto normalized = Normalize(a);
    int exponent = normalized.exp - 127;
    Word mantissa = 0x3f800000u | (normalized.sig & Fraction);
    // Center on 1 to avoid cancellation near a power of two.
    if (mantissa > 0x3fb504f3u) {
        mantissa -= 1u << 23;
        ++exponent;
    }
    const Word one = 0x3f800000u;
    const Word y = Divide(Add(mantissa, one ^ Sign, 12),
                          Add(mantissa, one, 12), 12);
    constexpr Word coefficients[] = {0x4038aa3bu, 0x3f76384fu, 0x3f13bb63u, 0x3ed30bb1u, 0x3ea4258au, 0x3e864d42u, 0x3e6347abu};
    const Word tail = Mul(y, SfuPolynomial(coefficients, Mul(y, y, 12)), 12);
    return FlushOutput(Add(IntegerConversion::ToFloat(static_cast<Word>(exponent), true, 12),
                           tail, 12), mode);
}
constexpr Word SfuTrig(Word a, Word mode, bool cosine) {
    const Word magnitude = a & ~Sign;
    const Word quarter = 0x3e800000u, half = 0x3f000000u, one = 0x3f800000u;
    Word phase = Add(magnitude, RoundIntegral(Function::Floor, magnitude) ^ Sign, 12);
    Word sign = cosine ? 0u : a & Sign;
    if (phase > half) {
        phase = Add(one, phase ^ Sign, 12);
        if (!cosine) sign ^= Sign;
    }
    if (phase > quarter) {
        phase = Add(half, phase ^ Sign, 12);
        if (cosine) sign ^= Sign;
    }
    if (!phase)
        return cosine ? sign | one : (magnitude ? 0u : sign);
    if (phase == quarter)
        return cosine ? 0u : sign | one;
    // Reduce to [0, pi/4]. Work in turns until the last multiplication;
    // quarter/half turn cancellation is exact in binary32.
    if (phase > 0x3e000000u) {
        phase = Add(quarter, phase ^ Sign, 12);
        cosine = !cosine;
    }
    const Word x = Mul(phase, 0x40c90fdbu, 12);
    const Word x2 = Mul(x, x, 12);
    constexpr Word sin_coefficients[] = {0x3f800000u, 0xbe2aaaabu, 0x3c088889u, 0xb9500d01u, 0x3638ef1du, 0xb2d7322bu};
    constexpr Word cos_coefficients[] = {0x3f800000u, 0xbf000000u, 0x3d2aaaabu, 0xbab60b61u, 0x37d00d01u, 0xb493f27eu, 0x310f76c7u};
    const Word value = cosine ? SfuPolynomial(cos_coefficients, x2)
                              : Mul(x, SfuPolynomial(sin_coefficients, x2), 12);
    return FlushOutput(value | sign, mode);
}
constexpr Word EvalExtendedApproximation(Function f, Word a, Word mode) {
    a = FlushInput(a, mode);
    if (IsNan(a))
        return QuietNan(a);
    if ((f == Function::Log2 || f == Function::Log2Clamp) &&
        (a & Sign) && (a & ~Sign))
        return QuietNan(Infinity);
    if ((f == Function::SinTurns || f == Function::CosTurns) &&
        (a & ~Sign) == Infinity)
        return QuietNan(Infinity);
    switch (f) {
    case Function::Exp2: return SfuExp2(a, mode);
    case Function::Log2: case Function::Log2Clamp:
        return SfuLog2(a, mode, f == Function::Log2Clamp);
    case Function::SinTurns: case Function::CosTurns:
        return SfuTrig(a, mode, f == Function::CosTurns);
    default: break;
    }
    const bool reciprocal = f == Function::ReciprocalClamp || f == Function::ReciprocalLegacy;
    const bool legacy = f == Function::ReciprocalLegacy || f == Function::ReciprocalSqrtLegacy;
    if (legacy && !(a & ~Sign))
        return reciprocal ? a & Sign : 0u;
    const Word result = EvalApproximation(reciprocal ? Function::Reciprocal :
                                                       Function::ReciprocalSqrt, a, mode);
    if ((result & ~Sign) == Infinity)
        return legacy && reciprocal ? result & Sign : (result & Sign) | 0x7f7fffffu;
    return result;
}

// Shared normalized packing. Quantize the exact binary32 significand
// directly, rather than rounding a floating product before rounding to
// integer. The maximum is limited to the 16-bit storage formats.
constexpr Word QuantizeUnitMagnitude(Word magnitude, Word maximum) {
    if (magnitude >= 0x3f800000u)
        return maximum;
    const Word exponent = (magnitude >> 23) & 255u;
    if (!exponent)
        return 0;
    const Word shift = 150u - exponent;
    if (shift >= 64)
        return 0;
    const std::uint64_t product = std::uint64_t{(magnitude & Fraction) | 0x800000u} * maximum;
    const auto quotient = product >> shift;
    const auto remainder = product & ((std::uint64_t{1} << shift) - 1);
    const auto midpoint = std::uint64_t{1} << (shift - 1);
    return static_cast<Word>(quotient + (remainder > midpoint ||
                                         (remainder == midpoint && (quotient & 1u))));
}
constexpr Word QuantizeNormalized(Word value, Word maximum, bool signed_format) {
    if (IsNan(value) || (!signed_format && (value & Sign)))
        return 0;
    const Word magnitude = QuantizeUnitMagnitude(value & ~Sign, maximum);
    return (value & Sign) ? 0u - magnitude : magnitude;
}
constexpr Word PackNormalized16(Word a, Word b, bool signed_format) {
    const Word maximum = signed_format ? 32767u : 65535u;
    return (QuantizeNormalized(a, maximum, signed_format) & 65535u) |
           ((QuantizeNormalized(b, maximum, signed_format) & 65535u) << 16);
}
constexpr Word PackByte(Word a, Word selector, Word old, Word mode = 0) {
    a = FlushInput(a, mode);
    constexpr std::array rounding{Function::RoundEven, Function::Ceil, Function::Floor,
                                  Function::Trunc};
    Word byte = 0;
    if (!IsNan(a) && !(a & Sign)) {
        byte = a >= 0x437f0000u ? 255u :
               IntegerConversion::FromFloat(RoundIntegral(rounding[mode & 3u], a), false);
    }
    const Word shift = (selector & 3u) * 8;
    return (old & ~(255u << shift)) | (byte << shift);
}
constexpr bool IsNormalizedPack(Function f) {
    return f == Function::PackUnorm16 || f == Function::PackSnorm16;
}

constexpr bool HasFloatResult(Function f) {
    return f <= Function::RoundEven ||
           (f >= Function::Min && f <= Function::Fract) ||
           f == Function::FrexpMantissa || f == Function::Ldexp || Approximation(f) ||
           (f >= Function::LegacyMul && f <= Function::LegacyMax) || ExtendedApproximation(f);
}
constexpr Word ModifyInput(Word bits, Word modifier) {
    if (modifier & 1u)
        bits &= ~Sign;
    if (modifier & 2u)
        bits ^= Sign;
    return bits;
}
constexpr Word ModifyOutput(Word result, Word modifier, Word mode) {
    const Word scale = modifier & 3u;
    if (scale && Finite(result))
        result = Scale(result, scale == 1 ? 1u : scale == 2 ? 2u : ~Word{0}, mode);
    if (modifier & 4u) {
        if (result & Sign)
            return 0;
        if (result > 0x3f800000u)
            return 0x3f800000u;
    }
    return result;
}
constexpr bool ValidModifiers(Function f, Word modifiers) {
    if (IsNormalizedPack(f))
        return modifiers <= 15u; // source ABS/NEG only, result is packed bits
    if (modifiers > 127u || (modifiers && !HasFloatResult(f)))
        return false;
    if (f == Function::Ldexp || (f >= Function::Trunc && f <= Function::RoundEven) ||
        f == Function::Fract || f == Function::FrexpMantissa || Approximation(f) ||
        ExtendedApproximation(f))
        return !(modifiers & 12u);
    return true;
}
constexpr bool ValidOperands(Function f, Word a, Word b, Word mode) {
    if (f <= Function::Mul)
        return true;
    if (f >= Function::Trunc && f <= Function::RoundEven)
        return true;
    if (IsNormalizedPack(f)) return !IsNan(a) && !IsNan(b);
    if (ExtendedApproximation(f)) return ExtendedApproximationAdmissible(f, a, mode);
    if (Approximation(f)) return ApproximationAdmissible(f, a, mode);
    if (f == Function::LegacyMul) return LegacyMultiplyAdmissible(a,b,mode);
    if (f == Function::LegacyMin || f == Function::LegacyMax)
        return !IsNan(b); // NaN result payload and clamp behavior remain unverified.
    if (IsConversion(f) || f == Function::OffsetI4ToF32)
        return true;
    if (f == Function::Min || f == Function::Max)
        return !IsNan(a) && !IsNan(b);
    if (f == Function::Fract)
        return true;
    if (f == Function::Ldexp)
        return true;
    if (f == Function::RoundPlusHalfToI32 || f == Function::FloorToI32) {
        // Only finite values with defined signed conversion are admitted.
        // Keep the integer saturation/exception profile of CVT_I32 separate.
        if (!Finite(a))
            return false;
        a = FlushInput(a, mode);
        const Word magnitude = a & ~Sign;
        return magnitude < 0x4f000000u || a == 0xcf000000u;
    }
    return Finite(a) && Finite(b);
}
enum class Ternary : Word {
    Fused,
    MultiplyAdd,
    Min3,
    Max3,
    Median3,
    LegacyMultiplyAdd,
    MultiplyLit,
    PackByteAccumulate,
};
constexpr bool LitPositive(Word value, Word mode) {
    value = FlushInput(value, mode);
    return value && value <= 0x7f800000u;
}
constexpr bool ValidTernary(Ternary f, Word a, Word b, Word c, Word mode) {
    if (f == Ternary::PackByteAccumulate)
        return true;
    if (f == Ternary::MultiplyLit)
        return !LitPositive(c, mode) || LegacyMultiplyAdmissible(a, b, mode);
    if (f == Ternary::Min3 || f == Ternary::Max3 || f == Ternary::Median3)
        return !IsNan(a) && !IsNan(b) && !IsNan(c);
    if (f == Ternary::LegacyMultiplyAdd)
        return Finite(c) && LegacyMultiplyAdmissible(a,b,mode) &&
               Finite(LegacyMultiply(a,b,mode));
    if (f == Ternary::Fused)
        return true;
    if (!Finite(a) || !Finite(b) || !Finite(c))
        return false;
    if (f == Ternary::MultiplyAdd)
        return Finite(Mul(FlushInput(a, mode), FlushInput(b, mode), mode));
    return f == Ternary::Fused;
}
constexpr Word EvaluateTernary(Ternary f, Word a, Word b, Word c, Word mode) {
    switch (f) {
    case Ternary::Fused:
        return Fma(a, b, c, mode);
    case Ternary::LegacyMultiplyAdd:
        return Add(FlushInput(LegacyMultiply(a,b,mode),mode),FlushInput(c,mode),mode);
    case Ternary::MultiplyLit:
        return LitPositive(c, mode) ? LegacyMultiply(a, b, mode) : 0xff7fffffu;
    case Ternary::PackByteAccumulate:
        return PackByte(a, b, c, mode);
    case Ternary::MultiplyAdd: {
        const Word product = Mul(FlushInput(a, mode), FlushInput(b, mode), mode);
        return Add(FlushInput(product, mode), FlushInput(c, mode), mode);
    }
    case Ternary::Min3:
    case Ternary::Max3:
    case Ternary::Median3: {
        // Sort inputs before flushing results so a subnormal intermediate
        // is not converted to zero before it is compared with the third.
        a = FlushInput(a, mode);
        b = FlushInput(b, mode);
        c = FlushInput(c, mode);
        if (OrderedKey(b) < OrderedKey(a))
            std::swap(a, b);
        if (OrderedKey(c) < OrderedKey(b))
            std::swap(b, c);
        if (OrderedKey(b) < OrderedKey(a))
            std::swap(a, b);
        return FlushOutput(f == Ternary::Min3 ? a : f == Ternary::Max3 ? c : b, mode);
    }
    }
    return 0;
}

constexpr Word Evaluate(Function f, Word a, Word b, Word mode) {
    if (f <= Function::Mul) {
        a = FlushInput(a, mode);
        b = FlushInput(b, mode);
        if (IsSignalingNan(a)) return QuietNan(a);
        if (IsSignalingNan(b)) return QuietNan(b);
        if (IsNan(a)) return QuietNan(a);
        if (IsNan(b)) return QuietNan(b);
        if (f == Function::Mul) {
            const Word a_abs = a & ~Sign, b_abs = b & ~Sign;
            if ((a_abs == Infinity && b_abs == 0) || (b_abs == Infinity && a_abs == 0))
                return 0x7fc00000u;
            if (a_abs == Infinity || b_abs == Infinity)
                return ((a ^ b) & Sign) | Infinity;
            return Mul(a, b, mode);
        }
        if (f == Function::Sub)
            b ^= Sign;
        const Word a_abs = a & ~Sign, b_abs = b & ~Sign;
        if (a_abs == Infinity && b_abs == Infinity && ((a ^ b) & Sign))
            return 0x7fc00000u;
        return a_abs == Infinity ? a : b_abs == Infinity ? b : Add(a, b, mode);
    }
    if (IsNormalizedPack(f)) return PackNormalized16(a, b, f == Function::PackSnorm16);
    if (ExtendedApproximation(f)) return EvalExtendedApproximation(f, a, mode);
    if (Approximation(f)) return EvalApproximation(f, a, mode);
    if (f == Function::LegacyMul) return LegacyMultiply(a,b,mode);
    if (f == Function::LegacyMin || f == Function::LegacyMax)
        return IsNan(a) ? FlushOutput(FlushInput(b,mode),mode) :
               SelectMinMax(a,b,f == Function::LegacyMax,mode);
    // GCN 1.0/1.1 preserves half denormals in these conversions. The
    // single-value narrowing conversion takes the FP32 rounding direction.
    if (f == Function::F32ToF16)
        return Float16::FromFloatBits(a, static_cast<Float16::Rounding>(mode & 3u));
    if (f == Function::F16ToF32)
        return Float16::ToQuietFloatBits(a);
    if (f == Function::PackF16Rtz) {
        return Float16::FromFloatBits(a, Float16::Rounding::TowardZero) |
               (Float16::FromFloatBits(b, Float16::Rounding::TowardZero) << 16);
    }
    if (f == Function::I32ToF32 || f == Function::U32ToF32)
        return IntegerConversion::ToFloat(a, f == Function::I32ToF32, mode);
    if (f == Function::F32ToI32 || f == Function::F32ToU32)
        return IntegerConversion::FromFloat(a, f == Function::F32ToI32);
    if (f == Function::OffsetI4ToF32) {
        const Word nibble = a & 15u;
        return Scale(IntegerConversion::ToFloat((nibble ^ 8u) - 8u, true, 0),
                     0xfffffffcu, 12);
    }
    if (f == Function::Min || f == Function::Max)
        return SelectMinMax(a, b, f == Function::Max, mode);
    if (f == Function::Fract)
        return FractionalPart(a, mode);
    if (f == Function::FrexpExponent)
        return FrexpExponent(a, mode);
    if (f == Function::FrexpMantissa)
        return FrexpMantissa(a, mode);
    if (f == Function::Ldexp)
        return Scale(a, b, mode);
    if (f == Function::FloorToI32 || f == Function::RoundPlusHalfToI32) {
        a = FlushInput(a, mode);
        if (f == Function::RoundPlusHalfToI32 && (a & ~Sign) < 0x4b000000u)
            a = Add(a, 0x3f000000u, mode);
        return IntegerConversion::FromFloat(RoundIntegral(Function::Floor, a), true);
    }
    if (f >= Function::Byte0ToF32 && f <= Function::Byte3ToF32)
        return IntegerConversion::ByteToFloat(a, static_cast<Word>(f) -
                                                     static_cast<Word>(Function::Byte0ToF32));
    a = FlushInput(a, mode);
    if (f >= Function::Trunc)
        return IsNan(a) ? QuietNan(a) : RoundIntegral(f, a);
    b = FlushInput(b, mode);
    return f == Function::Mul ? Mul(a, b, mode) : Add(a, f == Function::Sub ? b ^ Sign : b, mode);
}

} // namespace Shader::Virtual::Float32
