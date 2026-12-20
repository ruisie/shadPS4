// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Shader::Fragment {

// Candidate output-merger semantics, independent of Vulkan attachment
// support. Guest register decoding and PS4-specific numeric/schedule
// certification are deliberately separate from these operations.
using Raw = std::uint32_t;
using Color = std::array<float, 4>;
using RawColor = std::array<Raw, 4>;

enum class Compare : std::uint8_t {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
};

template <typename T>
constexpr bool Test(Compare op, T incoming, T stored) {
    switch (op) {
    case Compare::Never:
        return false;
    case Compare::Less:
        return incoming < stored;
    case Compare::Equal:
        return incoming == stored;
    case Compare::LessEqual:
        return incoming <= stored;
    case Compare::Greater:
        return incoming > stored;
    case Compare::NotEqual:
        return incoming != stored;
    case Compare::GreaterEqual:
        return incoming >= stored;
    case Compare::Always:
        return true;
    }
    return false;
}

enum class StencilOp : std::uint8_t {
    Keep,
    Zero,
    Ones,
    ReplaceTest,
    ReplaceOp,
    AddClamp,
    SubClamp,
    Invert,
    AddWrap,
    SubWrap,
    And,
    Or,
    Xor,
    Nand,
    Nor,
    Xnor,
};

struct StencilFace {
    Compare compare = Compare::Always;
    StencilOp fail = StencilOp::Keep;
    StencilOp depth_fail = StencilOp::Keep;
    StencilOp pass = StencilOp::Keep;
    std::uint8_t test_ref{};
    std::uint8_t op_ref{};
    std::uint8_t read_mask = 255;
    std::uint8_t write_mask = 255;
};

constexpr std::uint8_t ApplyStencil(StencilOp op, std::uint8_t old, const StencilFace& face) {
    Raw value = old;
    switch (op) {
    case StencilOp::Keep:
        break;
    case StencilOp::Zero:
        value = 0;
        break;
    case StencilOp::Ones:
        value = 255;
        break;
    case StencilOp::ReplaceTest:
        value = face.test_ref;
        break;
    case StencilOp::ReplaceOp:
        value = face.op_ref;
        break;
    case StencilOp::AddClamp:
        value = std::min<Raw>(old + 1u, 255u);
        break;
    case StencilOp::SubClamp:
        value = old == 0 ? 0 : old - 1u;
        break;
    case StencilOp::Invert:
        value = ~Raw{old};
        break;
    case StencilOp::AddWrap:
        value = old + 1u;
        break;
    case StencilOp::SubWrap:
        value = old - 1u;
        break;
    case StencilOp::And:
        value = old & face.op_ref;
        break;
    case StencilOp::Or:
        value = old | face.op_ref;
        break;
    case StencilOp::Xor:
        value = old ^ face.op_ref;
        break;
    case StencilOp::Nand:
        value = ~(old & face.op_ref);
        break;
    case StencilOp::Nor:
        value = ~(old | face.op_ref);
        break;
    case StencilOp::Xnor:
        value = ~(old ^ face.op_ref);
        break;
    }
    return static_cast<std::uint8_t>((old & ~face.write_mask) | (value & face.write_mask));
}

enum class DepthFormat : std::uint8_t { None = 0, Unorm16 = 1, Float32 = 2, Unorm24 = 3 };
// Relation of a shader depth export to the interpolated/input depth. ExactInput
// means there is no depth export; the other constrained cases are inclusive.
enum class ShaderDepthRelation : std::uint8_t {
    ExactInput,
    LessEqualInput,
    GreaterEqualInput,
    Unconstrained,
};
enum class ColorFormat : std::uint8_t {
    None, Unorm8, Srgb8, Float32, Unorm16, Float16, Unorm1010102, Snorm8, Snorm16,
    Uint8, Sint8, Uint16, Sint16, Uint32, Sint32, Ufloat111110, Unorm565, Unorm5551,
    Unorm4444, Unorm5551AlphaLow, Uint1010102, Sint1010102, E5B9G9R9, Snorm1010102,
    Uint5551, Uint4444, Uint565, Sint565, Sint5551, Sint4444,
    Uint5551AlphaLow, Sint5551AlphaLow,
};

constexpr bool PackedUnorm16Color(ColorFormat f) {
    return f == ColorFormat::Unorm565 || f == ColorFormat::Unorm5551 ||
           f == ColorFormat::Unorm4444 || f == ColorFormat::Unorm5551AlphaLow;
}

constexpr bool IntegerColor(ColorFormat f) {
    return (f >= ColorFormat::Uint8 && f <= ColorFormat::Sint32) ||
           f == ColorFormat::Uint1010102 || f == ColorFormat::Sint1010102 ||
           f == ColorFormat::Uint5551 || f == ColorFormat::Uint4444 ||
           f == ColorFormat::Uint565 || f == ColorFormat::Sint565 ||
           f == ColorFormat::Sint5551 || f == ColorFormat::Sint4444 ||
           f == ColorFormat::Uint5551AlphaLow || f == ColorFormat::Sint5551AlphaLow;
}
constexpr bool SignedColor(ColorFormat f) {
    return f == ColorFormat::Sint8 || f == ColorFormat::Sint16 || f == ColorFormat::Sint32 ||
           f == ColorFormat::Sint1010102 || f == ColorFormat::Sint565 ||
           f == ColorFormat::Sint5551 || f == ColorFormat::Sint4444 ||
           f == ColorFormat::Sint5551AlphaLow;
}

constexpr Raw ColorComponentMask(ColorFormat f, unsigned c) {
    switch (f) {
    case ColorFormat::None: return 0;
    case ColorFormat::Unorm8:
    case ColorFormat::Srgb8:
    case ColorFormat::Snorm8:
    case ColorFormat::Uint8:
    case ColorFormat::Sint8: return 255;
    case ColorFormat::Unorm16:
    case ColorFormat::Float16:
    case ColorFormat::Snorm16:
    case ColorFormat::Uint16:
    case ColorFormat::Sint16: return 65535;
    case ColorFormat::Unorm1010102:
    case ColorFormat::Uint1010102:
    case ColorFormat::Sint1010102:
    case ColorFormat::Snorm1010102: return c == 3 ? 3u : 1023u;
    case ColorFormat::Ufloat111110: return c < 2 ? 2047u : c == 2 ? 1023u : 0u;
    case ColorFormat::Unorm565: return c == 3 ? 0u : c == 1 ? 63u : 31u;
    case ColorFormat::Uint565:
    case ColorFormat::Sint565: return c == 3 ? 0u : c == 1 ? 63u : 31u;
    case ColorFormat::Unorm5551:
    case ColorFormat::Unorm5551AlphaLow:
    case ColorFormat::Uint5551:
    case ColorFormat::Uint5551AlphaLow: return c == 3 ? 1u : 31u;
    case ColorFormat::Sint5551: return c == 3 ? 1u : 31u;
    case ColorFormat::Sint5551AlphaLow: return c == 3 ? 1u : 31u;
    case ColorFormat::Unorm4444:
    case ColorFormat::Uint4444:
    case ColorFormat::Sint4444: return 15u;
    case ColorFormat::Float32:
    case ColorFormat::Uint32:
    case ColorFormat::Sint32: return 0xffffffffu;
    case ColorFormat::E5B9G9R9: return c < 3 ? 0xffffffffu : 0u;
    }
    return 0;
}

constexpr bool ValidColorFormat(ColorFormat f) {
    return static_cast<unsigned>(f) <= static_cast<unsigned>(ColorFormat::Sint5551AlphaLow);
}

// E5B9G9R9 stores three unsigned 9-bit mantissas under one 5-bit exponent.
// The canonical merger representation is three exact binary32 values plus
// the original packed dword in channel 3. Keeping that dword lets a read and
// an unchanged write preserve non-canonical encodings byte for byte.
inline float DecodeE5B9G9R9(Raw packed, unsigned channel) {
    if (channel >= 3)
        return 1.f;
    const Raw mantissa = (packed >> (channel * 9u)) & 0x1ffu;
    const Raw exponent = packed >> 27u;
    return std::ldexp(static_cast<float>(mantissa), static_cast<int>(exponent) - 24);
}

inline Raw EncodeE5B9G9R9(const std::array<float, 3>& value) {
    const float maximum = std::max({value[0], value[1], value[2]});
    if (!(maximum > 0.f))
        return 0;
    const int exponent = std::clamp(std::ilogb(maximum) + 16, 0, 31);
    const auto round_even = [](double x) -> Raw {
        const double lower = std::floor(x);
        const double fraction = x - lower;
        const auto integer = static_cast<Raw>(lower);
        return integer + Raw(fraction > 0.5 || (fraction == 0.5 && (integer & 1u)));
    };
    auto pack_at = [&](int shared_exponent) {
        const int scale_exponent = shared_exponent - 24;
        Raw packed = Raw(shared_exponent) << 27u;
        bool overflow = false;
        for (unsigned c = 0; c < 3; ++c) {
            const double clamped = std::clamp(static_cast<double>(value[c]), 0.0, 65408.0);
            const double scaled = std::ldexp(clamped, -scale_exponent);
            const Raw mantissa = round_even(scaled);
            overflow |= mantissa >= 512u;
            packed |= std::min(mantissa, 511u) << (c * 9u);
        }
        return std::pair{packed, overflow};
    };
    auto [packed, overflow] = pack_at(exponent);
    if (overflow && exponent < 31)
        packed = pack_at(exponent + 1).first;
    return packed;
}

// Integer binary32 -> binary16, round-to-nearest-even, with defined
// subnormal, signed-zero and overflow behavior independent of host FP16.
constexpr Raw RoundShiftEven(Raw v, unsigned shift) {
    const Raw q = v >> shift;
    const Raw rem = v & ((1u << shift) - 1u), half = 1u << (shift - 1);
    return q + Raw(rem > half || (rem == half && (q & 1u)));
}
constexpr Raw EncodeHalf(float value) {
    const Raw bits = std::bit_cast<Raw>(value);
    const Raw sign = (bits >> 16) & 0x8000u;
    const Raw exp = (bits >> 23) & 255u, frac = bits & 0x7fffffu;
    if (exp == 255)
        return sign | (frac ? 0x7e00u : 0x7c00u);
    if (exp < 102)
        return sign;
    if (exp < 113)
        return sign | RoundShiftEven(frac | 0x800000u, 126 - exp);
    if (exp > 142)
        return sign | 0x7c00u;
    return sign | (((exp - 112u) << 10) + RoundShiftEven(frac, 13));
}
constexpr float DecodeHalf(Raw bits) {
    const Raw sign = (bits & 0x8000u) << 16;
    const Raw exp = (bits >> 10) & 31u;
    Raw frac = bits & 1023u;
    if (exp == 31)
        return std::bit_cast<float>(sign | 0x7f800000u | (frac << 13));
    if (exp)
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (frac << 13));
    if (!frac)
        return std::bit_cast<float>(sign);
    Raw e = 113;
    while (!(frac & 1024u)) {
        frac <<= 1;
        --e;
    }
    return std::bit_cast<float>(sign | (e << 23) | ((frac & 1023u) << 13));
}

constexpr Raw UfloatFractionBits(unsigned c) {
    return c < 2 ? 6u : 5u;
}

constexpr Raw EncodeUfloat(float value, Raw fraction_bits) {
    const Raw bits = std::bit_cast<Raw>(value);
    const Raw exponent = (bits >> 23) & 255u;
    const Raw fraction = bits & 0x7fffffu;
    if ((bits & 0x80000000u) || exponent < 112u - fraction_bits)
        return 0;
    if (exponent > 142u)
        return 31u << fraction_bits;
    const Raw shift = 23u - fraction_bits;
    if (exponent < 113u)
        return RoundShiftEven(fraction | 0x800000u, shift + 113u - exponent);
    return ((exponent - 112u) << fraction_bits) + RoundShiftEven(fraction, shift);
}
enum class BlendFactor : std::uint8_t {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    DstColor,
    OneMinusDstColor,
    SrcAlphaSaturate,
    ConstantColor,
    OneMinusConstantColor,
    Src1Color,
    OneMinusSrc1Color,
    Src1Alpha,
    OneMinusSrc1Alpha,
    ConstantAlpha,
    OneMinusConstantAlpha,
};
enum class BlendOp : std::uint8_t { Add, Subtract, Min, Max, ReverseSubtract };

struct BlendEquation {
    BlendFactor src = BlendFactor::One;
    BlendFactor dst = BlendFactor::Zero;
    BlendOp op = BlendOp::Add;
};

struct ColorTarget {
    ColorFormat format = ColorFormat::None;
    bool blend{};
    bool separate_alpha{};
    bool scaled_minmax{};
    BlendEquation rgb;
    BlendEquation alpha;
    Raw write_mask = 15;
    bool logic{};
    std::uint8_t rop3 = 0xcc;
    RawColor brush{};
};

constexpr bool SupportsGuestColorLogic(Raw rop3, ColorFormat format, bool blend,
                                       bool rop3_disabled) {
    const bool supported = format == ColorFormat::Unorm8 || format == ColorFormat::Unorm16 ||
                           format == ColorFormat::Srgb8 || format == ColorFormat::Snorm8 ||
                           format == ColorFormat::Snorm16 ||
                           format == ColorFormat::Unorm1010102 ||
                           format == ColorFormat::Snorm1010102 ||
                           PackedUnorm16Color(format) || IntegerColor(format);
    return rop3 == 0xccu || (supported && !blend && !rop3_disabled && rop3 <= 0xffu &&
                             (rop3 >> 4) == (rop3 & 15u));
}

// Liverpool CB_BLEND_CONTROL factors are sparse, unlike the portable enum.
// The single-export replay path must reject dual-source factors rather than
// treating the unavailable second export as zero.
constexpr std::optional<BlendFactor> DecodeSingleSourceBlendFactor(Raw value) {
    if (value <= 10)
        return static_cast<BlendFactor>(value);
    switch (value) {
    case 13:
        return BlendFactor::ConstantColor;
    case 14:
        return BlendFactor::OneMinusConstantColor;
    case 19:
        return BlendFactor::ConstantAlpha;
    case 20:
        return BlendFactor::OneMinusConstantAlpha;
    default:
        return std::nullopt;
    }
}

constexpr bool IsDualSourceFactor(Raw value) {
    return value >= 15 && value <= 18;
}

constexpr std::optional<BlendFactor> DecodeGuestBlendFactor(Raw value, bool dual_source) {
    if (dual_source && IsDualSourceFactor(value))
        return static_cast<BlendFactor>(value - 2);
    return DecodeSingleSourceBlendFactor(value);
}

constexpr std::optional<BlendEquation> DecodeGuestBlendEquation(Raw src, Raw dst, Raw op,
                                                               bool dual_source) {
    const auto s = DecodeGuestBlendFactor(src, dual_source);
    const auto d = DecodeGuestBlendFactor(dst, dual_source);
    if (!s || !d || op > static_cast<Raw>(BlendOp::ReverseSubtract))
        return std::nullopt;
    return BlendEquation{*s, *d, static_cast<BlendOp>(op)};
}

constexpr std::optional<BlendEquation> DecodeSingleSourceBlendEquation(Raw src, Raw dst, Raw op) {
    const auto s = DecodeSingleSourceBlendFactor(src);
    const auto d = DecodeSingleSourceBlendFactor(dst);
    if (!s || !d || op > static_cast<Raw>(BlendOp::ReverseSubtract))
        return std::nullopt;
    return BlendEquation{*s, *d, static_cast<BlendOp>(op)};
}

constexpr unsigned TargetCount = 8;

enum class Schedule : std::uint8_t {
    Late,
    EarlyCommit,
    EarlyTestLateCommit,
    // ReZ, EQAA, hardware-specific early failure execution and feedback
    // require a separate, validated schedule before admission.
};

struct MergerState {
    Schedule schedule = Schedule::Late;
    DepthFormat depth_format = DepthFormat::None;
    bool depth_test{};
    bool depth_write{};
    Compare depth_compare = Compare::Always;
    bool depth_bounds{};
    float min_depth{};
    float max_depth = 1.f;
    bool stencil_test{};
    bool backface_stencil{};
    StencilFace front;
    StencilFace back;
    bool color_on_depth_fail{};
    bool disable_color_on_pass{};
    Color blend_constant{};
    std::array<ColorTarget, TargetCount> targets{};
    // The ordinary Vulkan path tests the stored attachment depth. Keep the
    // incoming-depth candidate available to explicitly configured tests.
    bool depth_bounds_stored{};
};

// A measured profile describes one register configuration, including the
// actual per-parity sample-bit thresholds. Do not infer thresholds from sample
// count or dither offsets: their guest mapping is hardware-specific.
struct AlphaCoverageProfile {
    Raw samples{};
    std::array<Raw, 4> dither{};
    std::array<std::array<float, 16>, 4> threshold{};
    std::array<Raw, 4> inclusive{};

    bool Valid() const {
        if (!samples || samples > 16 || (samples & (samples - 1)))
            return false;
        const Raw all = (1u << samples) - 1;
        for (Raw lane = 0; lane < 4; ++lane) {
            if (dither[lane] > 7 || (inclusive[lane] & ~all))
                return false;
            for (Raw s = 0; s < samples; ++s) {
                const float t = threshold[lane][s];
                if (!std::isfinite(t) || t <= 0.f || t >= 1.f)
                    return false;
            }
        }
        return true;
    }
};

struct AlphaCoverageState {
    bool enabled{};
    std::array<Raw, 4> dither{};
    const AlphaCoverageProfile* profile{};
    bool eqaa_disable{};
    bool use_register_candidate{};
};

inline std::optional<Raw> AlphaCoverageMask(const AlphaCoverageState& state, Raw samples,
                                            Raw lane, float alpha) {
    if (!samples || samples > 16 || (samples & (samples - 1)) || lane >= 4)
        return std::nullopt;
    const Raw all = (1u << samples) - 1;
    if (!state.enabled)
        return all;
    if (!std::ranges::all_of(state.dither, [](Raw d) { return d <= 7; }))
        return std::nullopt;
    if (std::isnan(alpha))
        return state.use_register_candidate ? std::optional<Raw>{0u} : std::nullopt;
    if (!std::isfinite(alpha) && !state.use_register_candidate)
        return std::nullopt;
    if (alpha <= 0.f)
        return 0u;
    if (alpha >= 1.f)
        return all;
    if (state.profile) {
        if (!state.profile->Valid() || state.profile->samples != samples ||
            state.profile->dither != state.dither)
            return std::nullopt;
        Raw mask = 0;
        for (Raw s = 0; s < samples; ++s) {
            const float threshold = state.profile->threshold[lane][s];
            if (alpha > threshold ||
                (alpha == threshold && (state.profile->inclusive[lane] & (1u << s))))
                mask |= 1u << s;
        }
        return mask;
    }
    if (!state.use_register_candidate)
        return std::nullopt;

    // Mirror the existing native export lowering: quantize alpha to 8*N
    // levels, apply the 3-bit pixel-parity offset, then distribute covered
    // samples through the EQAA bit hierarchy unless that mapping is disabled.
    Raw log2_samples = 0;
    for (Raw count = samples; count > 1; count >>= 1)
        ++log2_samples;
    const Raw max_level = 8u * samples;
    const Raw level = static_cast<Raw>(std::floor(alpha * static_cast<float>(max_level)));
    const auto covered = [&](Raw log2_count) {
        const Raw level_count = level >> (log2_samples - log2_count);
        return std::min((level_count + state.dither[lane]) >> 3, 1u << log2_count);
    };
    const auto low_bits = [](Raw count) { return (1u << count) - 1u; };
    if (state.eqaa_disable)
        return low_bits(covered(log2_samples));

    Raw mask = 0;
    Raw covered_count = covered(log2_samples);
    for (Raw log2_count = log2_samples; log2_count > 0; --log2_count) {
        const Raw covered_half = covered(log2_count - 1);
        const Raw bits = low_bits(covered_count - covered_half);
        mask |= bits << (1u << (log2_count - 1));
        covered_count = covered_half;
    }
    return mask | covered_count;
}

struct SampleState {
    Raw depth{};
    std::uint8_t stencil{};
    std::array<RawColor, TargetCount> colors{};
};

struct SampleInput {
    float depth{};
    bool covered{};
    bool front_face = true;
};

struct ShaderResult {
    bool killed{};
    bool sample_enabled = true;
    std::optional<float> depth;
    std::optional<std::uint8_t> stencil_test_ref;
    std::optional<std::uint8_t> stencil_op_ref;
    std::array<Color, TargetCount> colors{};
    std::array<Raw, TargetCount> written{};
    std::optional<Color> source1;
    // Raw integer exports never transit an FP register or a float bit cast.
    std::array<RawColor, TargetCount> integer_colors{};
    Raw integer_targets{};
};

enum class MergeStatus : std::uint8_t {
    Success,
    InvalidState,
    InvalidExport,
    InvalidOrder,
    UnsupportedSchedule,
};

constexpr bool ValidCompare(Compare op) {
    return static_cast<unsigned>(op) <= static_cast<unsigned>(Compare::Always);
}

constexpr bool ValidFace(const StencilFace& face) {
    return ValidCompare(face.compare) && static_cast<unsigned>(face.fail) <= 15 &&
           static_cast<unsigned>(face.depth_fail) <= 15 && static_cast<unsigned>(face.pass) <= 15;
}

constexpr bool ValidEquation(const BlendEquation& e) {
    return static_cast<unsigned>(e.src) <=
               static_cast<unsigned>(BlendFactor::OneMinusConstantAlpha) &&
           static_cast<unsigned>(e.dst) <=
               static_cast<unsigned>(BlendFactor::OneMinusConstantAlpha) &&
           static_cast<unsigned>(e.op) <= static_cast<unsigned>(BlendOp::ReverseSubtract);
}

inline bool ValidState(const MergerState& s) {
    if (static_cast<unsigned>(s.schedule) > static_cast<unsigned>(Schedule::EarlyTestLateCommit) ||
        static_cast<unsigned>(s.depth_format) > static_cast<unsigned>(DepthFormat::Unorm24) ||
        !ValidCompare(s.depth_compare) || !ValidFace(s.front) || !ValidFace(s.back) ||
        ((s.depth_test || s.depth_write || s.depth_bounds) &&
         s.depth_format == DepthFormat::None) ||
        (s.depth_write && !s.depth_test) || !std::isfinite(s.min_depth) ||
        !std::isfinite(s.max_depth) || s.min_depth > s.max_depth) {
        return false;
    }
    for (const auto& t : s.targets) {
        if (!ValidColorFormat(t.format) ||
            (t.write_mask & ~15u) || !ValidEquation(t.rgb) || !ValidEquation(t.alpha) ||
            (t.format == ColorFormat::Ufloat111110 && ((t.write_mask & 8u) || t.logic)) ||
            ((t.format == ColorFormat::Unorm565 || t.format == ColorFormat::Uint565 ||
              t.format == ColorFormat::Sint565) && (t.write_mask & 8u)) ||
            (t.format == ColorFormat::E5B9G9R9 &&
             (t.write_mask != 7u || t.blend || t.logic || t.rop3 != 0xccu)) ||
            (t.blend && (t.logic || IntegerColor(t.format)))) {
            return false;
        }
    }
    return std::ranges::all_of(s.blend_constant, [](float x) { return std::isfinite(x); });
}

inline Raw EncodeDepth(DepthFormat format, float v) {
    if (format == DepthFormat::Unorm16) {
        return static_cast<Raw>(std::floor(std::clamp(v, 0.f, 1.f) * 65535.f + 0.5f));
    }
    if (format == DepthFormat::Unorm24) {
        const double scaled = static_cast<double>(std::clamp(v, 0.f, 1.f)) * 16777215.0;
        const double lower_value = std::floor(scaled);
        const auto lower = static_cast<Raw>(lower_value);
        const double fraction = scaled - lower_value;
        return lower + static_cast<Raw>(fraction > 0.5 ||
                                        (fraction == 0.5 && (lower & 1u) != 0));
    }
    return std::bit_cast<Raw>(v);
}

inline float DecodeDepth(DepthFormat format, Raw v) {
    if (format == DepthFormat::Unorm16)
        return static_cast<float>(v) / 65535.f;
    if (format == DepthFormat::Unorm24)
        return static_cast<float>(v) / 16777215.f;
    return std::bit_cast<float>(v);
}

inline bool ValidSample(const MergerState& s, const SampleState& sample) {
    if (s.depth_format == DepthFormat::Unorm16 && sample.depth > 65535) {
        return false;
    }
    if (s.depth_format == DepthFormat::Unorm24 && sample.depth > 0xffffffu) {
        return false;
    }
    if (s.depth_format == DepthFormat::Float32 &&
        !std::isfinite(DecodeDepth(s.depth_format, sample.depth))) {
        return false;
    }
    for (unsigned t = 0; t < TargetCount; ++t) {
        const auto f = s.targets[t].format;
        if (f != ColorFormat::None) {
            for (unsigned c = 0; c < 4; ++c)
                if (ColorComponentMask(f, c) &&
                    sample.colors[t][c] > ColorComponentMask(f, c))
                    return false;
        }
    }
    return true;
}

// Return true only when every legal shader depth allowed by `relation` fails
// the depth comparison. Depth-bounds state is deliberately ignored: it never
// narrows the candidate export range used for this proof.
inline bool ProvesEarlyDepthFailure(const MergerState& state, float input_depth,
                                    Raw stored_depth, ShaderDepthRelation relation) {
    if (!ValidState(state) || !state.depth_test || state.depth_format == DepthFormat::None ||
        !std::isfinite(input_depth) ||
        static_cast<unsigned>(relation) > static_cast<unsigned>(ShaderDepthRelation::Unconstrained)) {
        return false;
    }
    if ((state.depth_format == DepthFormat::Unorm16 && stored_depth > 0xffffu) ||
        (state.depth_format == DepthFormat::Unorm24 && stored_depth > 0xffffffu)) {
        return false;
    }

    const float stored = DecodeDepth(state.depth_format, stored_depth);
    if (!std::isfinite(stored))
        return false;

    const Raw encoded_input = EncodeDepth(state.depth_format, input_depth);
    const float input = DecodeDepth(state.depth_format, encoded_input);
    if (relation == ShaderDepthRelation::ExactInput)
        return !Test(state.depth_compare, input, stored);

    float minimum;
    float maximum;
    if (state.depth_format == DepthFormat::Float32) {
        minimum = -std::numeric_limits<float>::max();
        maximum = std::numeric_limits<float>::max();
    } else {
        const Raw max_raw = state.depth_format == DepthFormat::Unorm16 ? 0xffffu : 0xffffffu;
        minimum = DecodeDepth(state.depth_format, 0);
        maximum = DecodeDepth(state.depth_format, max_raw);
    }
    if (relation == ShaderDepthRelation::LessEqualInput)
        maximum = input;
    else if (relation == ShaderDepthRelation::GreaterEqualInput)
        minimum = input;

    switch (state.depth_compare) {
    case Compare::Never:
        return true;
    case Compare::Less:
        return minimum >= stored;
    case Compare::Equal:
        return stored < minimum || stored > maximum;
    case Compare::LessEqual:
        return minimum > stored;
    case Compare::Greater:
        return maximum <= stored;
    case Compare::NotEqual:
        return minimum == maximum && stored == minimum;
    case Compare::GreaterEqual:
        return maximum < stored;
    case Compare::Always:
        return false;
    }
    return false;
}

// Narrow integer writes are admitted only when representable. Saturation
// or truncation outside the destination range needs guest-specific evidence.
constexpr std::optional<Raw> EncodeIntegerColor(ColorFormat format, Raw value, unsigned c) {
    if (!IntegerColor(format) || c >= 4)
        return std::nullopt;
    const Raw mask = ColorComponentMask(format, c);
    if (mask == 0xffffffffu)
        return value;
    if (!SignedColor(format))
        return value <= mask ? std::optional<Raw>{value} : std::nullopt;
    const Raw sign = (mask + 1u) >> 1;
    const Raw narrowed = value & mask;
    return ((narrowed ^ sign) - sign) == value ? std::optional<Raw>{narrowed} : std::nullopt;
}
inline bool ValidIntegerExports(const MergerState& state, const ShaderResult& shader) {
    if (shader.integer_targets & ~255u)
        return false;
    for (unsigned t = 0; t < TargetCount; ++t) {
        if (state.targets[t].format != ColorFormat::None && shader.written[t] &&
            bool(shader.integer_targets & (1u << t)) != IntegerColor(state.targets[t].format))
            return false;
    }
    return true;
}

inline float DecodeColor(ColorFormat f, Raw v, unsigned c) {
    if (f == ColorFormat::Float32)
        return std::bit_cast<float>(v);
    if (f == ColorFormat::Float16)
        return DecodeHalf(v);
    if (f == ColorFormat::Ufloat111110)
        return c == 3 ? 1.f : DecodeHalf(v << (10u - UfloatFractionBits(c)));
    if (f == ColorFormat::E5B9G9R9)
        return c == 3 ? 1.f : std::bit_cast<float>(v);
    if (f == ColorFormat::Unorm565 && c == 3)
        return 1.f;
    const Raw mask = ColorComponentMask(f, c);
    if (!mask)
        return 0.f;
    if (f == ColorFormat::Snorm8 || f == ColorFormat::Snorm16 ||
        f == ColorFormat::Snorm1010102) {
        const auto sign = (mask + 1u) >> 1;
        const auto signed_value = static_cast<std::int32_t>(v ^ sign) - static_cast<std::int32_t>(sign);
        return std::max(-1.f, static_cast<float>(signed_value) / float(sign - 1u));
    }
    const float x = static_cast<float>(v) / float(mask);
    if (f != ColorFormat::Srgb8 || c == 3)
        return x;
    return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f);
}

inline Raw EncodeColor(ColorFormat f, float x, unsigned c) {
    if (f == ColorFormat::Float32)
        return std::bit_cast<Raw>(x);
    if (f == ColorFormat::Float16)
        return EncodeHalf(x);
    if (f == ColorFormat::Ufloat111110)
        return c == 3 ? 0u : EncodeUfloat(x, UfloatFractionBits(c));
    if (f == ColorFormat::E5B9G9R9)
        return c == 3 ? 0x3f800000u : std::bit_cast<Raw>(x);
    const Raw mask = ColorComponentMask(f, c);
    if (f == ColorFormat::Snorm8 || f == ColorFormat::Snorm16 ||
        f == ColorFormat::Snorm1010102) {
        const float magnitude = std::floor(std::abs(std::clamp(x, -1.f, 1.f)) *
                                           float(mask >> 1) + 0.5f);
        const auto signed_value = static_cast<std::int32_t>(std::signbit(x) ? -magnitude : magnitude);
        return static_cast<Raw>(signed_value) & mask;
    }
    x = std::clamp(x, 0.f, 1.f);
    if (f == ColorFormat::Srgb8 && c != 3) {
        x = x <= 0.0031308f ? x * 12.92f : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
    }
    return static_cast<Raw>(std::floor(std::clamp(x, 0.f, 1.f) * float(mask) + 0.5f));
}

// The merger uses four canonical raw channels even for an R or RG
// attachment. The transfer representation carries the actual component
// count and packed field widths. Missing RGB is zero and missing alpha
// is one, just as a native Vulkan attachment is read by the blend unit.
// Raw words are retained rather than round-tripping through float, so a
// disabled color write mask preserves signed zero, NaNs and SNORM minima.
struct ColorAttachmentLayout {
    ColorFormat format = ColorFormat::None;
    Raw channels{};
    Raw bytes_per_pixel{};

    static constexpr std::optional<ColorAttachmentLayout> Describe(ColorFormat format,
                                                                    Raw channels) {
        if (!ValidColorFormat(format) || format == ColorFormat::None ||
            (channels != 1 && channels != 2 && channels != 3 && channels != 4))
            return std::nullopt;
        Raw bytes = 0;
        if (format == ColorFormat::Ufloat111110) {
            if (channels != 3)
                return std::nullopt;
            bytes = 4;
        } else if (format == ColorFormat::E5B9G9R9) {
            if (channels != 3)
                return std::nullopt;
            bytes = 4;
        } else if (format == ColorFormat::Unorm1010102 ||
                   format == ColorFormat::Uint1010102 || format == ColorFormat::Sint1010102 ||
                   format == ColorFormat::Snorm1010102) {
            if (channels != 4)
                return std::nullopt;
            bytes = 4;
        } else if (PackedUnorm16Color(format) || format == ColorFormat::Uint5551 ||
                   format == ColorFormat::Uint4444 || format == ColorFormat::Sint5551 ||
                   format == ColorFormat::Sint4444 || format == ColorFormat::Uint565 ||
                   format == ColorFormat::Sint565 ||
                   format == ColorFormat::Uint5551AlphaLow ||
                   format == ColorFormat::Sint5551AlphaLow) {
            if (channels != (format == ColorFormat::Unorm565 ||
                             format == ColorFormat::Uint565 ||
                             format == ColorFormat::Sint565 ? 3u : 4u))
                return std::nullopt;
            bytes = 2;
        } else {
            const Raw component_mask = ColorComponentMask(format, 0);
            bytes = (component_mask == 255u ? 1u : component_mask == 65535u ? 2u : 4u) *
                    channels;
        }
        return ColorAttachmentLayout{format, channels, bytes};
    }

    constexpr bool Valid() const {
        const auto expected = Describe(format, channels);
        return expected && expected->bytes_per_pixel == bytes_per_pixel;
    }

    constexpr Raw PresentMask() const {
        return Valid() ? (1u << channels) - 1u : 0u;
    }

    constexpr Raw FieldWidth(Raw channel) const {
        if (format == ColorFormat::E5B9G9R9)
            return channel < 3 ? 32u : 0u;
        if (format == ColorFormat::Unorm1010102 || format == ColorFormat::Uint1010102 ||
            format == ColorFormat::Sint1010102 || format == ColorFormat::Snorm1010102)
            return channel == 3 ? 2u : 10u;
        if (format == ColorFormat::Ufloat111110)
            return channel == 3 ? 0u : UfloatFractionBits(channel) + 5u;
        return std::bit_width(ColorComponentMask(format, channel));
    }

    constexpr Raw FieldOffset(Raw channel) const {
        if (format == ColorFormat::Unorm1010102 || format == ColorFormat::Uint1010102 ||
            format == ColorFormat::Sint1010102 || format == ColorFormat::Snorm1010102)
            return channel * 10;
        if (format == ColorFormat::Ufloat111110)
            return channel * 11;
        if (format == ColorFormat::E5B9G9R9)
            return 0;
        if (format == ColorFormat::Unorm565 || format == ColorFormat::Uint565 ||
            format == ColorFormat::Sint565)
            return std::array{11u, 5u, 0u}[channel];
        if (format == ColorFormat::Unorm5551)
            return std::array{10u, 5u, 0u, 15u}[channel];
        if (format == ColorFormat::Uint5551)
            return std::array{10u, 5u, 0u, 15u}[channel];
        if (format == ColorFormat::Sint5551)
            return std::array{10u, 5u, 0u, 15u}[channel];
        if (format == ColorFormat::Uint5551AlphaLow ||
            format == ColorFormat::Sint5551AlphaLow)
            return std::array{11u, 6u, 1u, 0u}[channel];
        if (format == ColorFormat::Unorm5551AlphaLow)
            return std::array{11u, 6u, 1u, 0u}[channel];
        if (format == ColorFormat::Unorm4444)
            return std::array{4u, 8u, 12u, 0u}[channel];
        if (format == ColorFormat::Uint4444)
            return std::array{4u, 8u, 12u, 0u}[channel];
        if (format == ColorFormat::Sint4444)
            return std::array{4u, 8u, 12u, 0u}[channel];
        return channel * FieldWidth(0);
    }

    static constexpr Raw ReadField(std::span<const std::uint8_t> source, Raw offset, Raw width) {
        Raw result = 0;
        for (Raw bit = 0; bit < width; ++bit) {
            const Raw position = offset + bit;
            result |= Raw((source[position / 8] >> (position % 8)) & 1u) << bit;
        }
        return result;
    }

    static constexpr void WriteField(std::span<std::uint8_t> destination, Raw offset, Raw width,
                                     Raw value) {
        for (Raw bit = 0; bit < width; ++bit) {
            const Raw position = offset + bit;
            const Raw mask = 1u << (position % 8);
            destination[position / 8] = static_cast<std::uint8_t>(
                (destination[position / 8] & ~mask) | (((value >> bit) & 1u) ? mask : 0));
        }
    }

    constexpr Raw DefaultAlpha() const {
        if (IntegerColor(format)) return 1u;
        switch (format) {
        case ColorFormat::Float32: return 0x3f800000u;
        case ColorFormat::Float16: return 0x3c00u;
        case ColorFormat::Snorm8: return 0x7fu;
        case ColorFormat::Snorm16: return 0x7fffu;
        case ColorFormat::Ufloat111110:
        case ColorFormat::Unorm565: return 1u;
        case ColorFormat::E5B9G9R9: return 0x3f800000u;
        default: return ColorComponentMask(format, 3);
        }
    }

    constexpr std::optional<RawColor> Decode(std::span<const std::uint8_t> source) const {
        if (!Valid() || source.size() != bytes_per_pixel)
            return std::nullopt;
        if (format == ColorFormat::E5B9G9R9) {
            const Raw packed = ReadField(source, 0, 32);
            return RawColor{std::bit_cast<Raw>(DecodeE5B9G9R9(packed, 0)),
                            std::bit_cast<Raw>(DecodeE5B9G9R9(packed, 1)),
                            std::bit_cast<Raw>(DecodeE5B9G9R9(packed, 2)), packed};
        }
        RawColor raw{0, 0, 0, DefaultAlpha()};
        for (Raw c = 0; c < channels; ++c)
            raw[c] = ReadField(source, FieldOffset(c), FieldWidth(c));
        return raw;
    }

    constexpr bool Encode(const RawColor& raw, std::span<std::uint8_t> destination) const {
        if (!Valid() || destination.size() != bytes_per_pixel)
            return false;
        if (format == ColorFormat::E5B9G9R9) {
            const std::array<float, 3> value{std::bit_cast<float>(raw[0]),
                                             std::bit_cast<float>(raw[1]),
                                             std::bit_cast<float>(raw[2])};
            if (!std::ranges::all_of(value, [](float x) { return std::isfinite(x) && x >= 0.f; }))
                return false;
            bool unchanged = true;
            for (unsigned c = 0; c < 3; ++c) {
                unchanged &= std::bit_cast<Raw>(value[c]) ==
                             std::bit_cast<Raw>(DecodeE5B9G9R9(raw[3], c));
            }
            const Raw packed = unchanged ? raw[3] : EncodeE5B9G9R9(value);
            WriteField(destination, 0, 32, packed);
            return true;
        }
        for (Raw c = 0; c < channels; ++c)
            if (raw[c] > ColorComponentMask(format, c))
                return false;
        // No output is changed until all present components are validated.
        for (Raw c = 0; c < channels; ++c)
            WriteField(destination, FieldOffset(c), FieldWidth(c), raw[c]);
        return true;
    }
};

// ROP3 index is (brush << 2) | (source << 1) | destination.
// This gives COPY=0xcc, NOOP=0xaa, XOR=0x66, brush XOR dst=0x5a.
constexpr Raw Logic(std::uint8_t rop, Raw src, Raw dst, Raw brush) {
    Raw out = 0;
    for (unsigned i = 0; i < 8; ++i) {
        if (rop & (1u << i)) {
            out |= ((i & 4) ? brush : ~brush) & ((i & 2) ? src : ~src) & ((i & 1) ? dst : ~dst);
        }
    }
    return out;
}

inline std::optional<float> Factor(BlendFactor f, unsigned c, const Color& src, const Color& dst,
                                   const Color& constant, const std::optional<Color>& src1) {
    switch (f) {
    case BlendFactor::Zero:
        return 0.f;
    case BlendFactor::One:
        return 1.f;
    case BlendFactor::SrcColor:
        return src[c];
    case BlendFactor::OneMinusSrcColor:
        return 1.f - src[c];
    case BlendFactor::SrcAlpha:
        return src[3];
    case BlendFactor::OneMinusSrcAlpha:
        return 1.f - src[3];
    case BlendFactor::DstAlpha:
        return dst[3];
    case BlendFactor::OneMinusDstAlpha:
        return 1.f - dst[3];
    case BlendFactor::DstColor:
        return dst[c];
    case BlendFactor::OneMinusDstColor:
        return 1.f - dst[c];
    case BlendFactor::SrcAlphaSaturate:
        return c == 3 ? 1.f : std::min(src[3], 1.f - dst[3]);
    case BlendFactor::ConstantColor:
        return constant[c];
    case BlendFactor::OneMinusConstantColor:
        return 1.f - constant[c];
    case BlendFactor::ConstantAlpha:
        return constant[3];
    case BlendFactor::OneMinusConstantAlpha:
        return 1.f - constant[3];
    case BlendFactor::Src1Color:
        if (src1)
            return (*src1)[c];
        break;
    case BlendFactor::OneMinusSrc1Color:
        if (src1)
            return 1.f - (*src1)[c];
        break;
    case BlendFactor::Src1Alpha:
        if (src1)
            return (*src1)[3];
        break;
    case BlendFactor::OneMinusSrc1Alpha:
        if (src1)
            return 1.f - (*src1)[3];
        break;
    }
    return std::nullopt;
}

inline std::optional<float> Blend(const ColorTarget& target, const Color& src, const Color& dst,
                                  const Color& constant, const std::optional<Color>& src1,
                                  unsigned component) {
    if (!target.blend)
        return src[component];
    const auto& eq = component == 3 && target.separate_alpha ? target.alpha : target.rgb;
    float a = src[component], b = dst[component];
    if (target.scaled_minmax || (eq.op != BlendOp::Min && eq.op != BlendOp::Max)) {
        const auto sf = Factor(eq.src, component, src, dst, constant, src1);
        const auto df = Factor(eq.dst, component, src, dst, constant, src1);
        if (!sf || !df)
            return std::nullopt;
        a *= *sf;
        b *= *df;
    }
    switch (eq.op) {
    case BlendOp::Add:
        return a + b;
    case BlendOp::Subtract:
        return a - b;
    case BlendOp::ReverseSubtract:
        return b - a;
    case BlendOp::Min:
        return std::min(a, b);
    case BlendOp::Max:
        return std::max(a, b);
    }
    return std::nullopt;
}

struct DepthOutcome {
    bool stencil_pass{};
    bool depth_pass{};
    bool color_allowed{};
};

inline DepthOutcome DepthStencil(const MergerState& state, const SampleInput& input,
                                 const ShaderResult* shader, SampleState& sample, bool commit) {
    auto face = input.front_face || !state.backface_stencil ? state.front : state.back;
    if (shader && shader->stencil_test_ref)
        face.test_ref = *shader->stencil_test_ref;
    if (shader && shader->stencil_op_ref)
        face.op_ref = *shader->stencil_op_ref;
    const bool sp = !state.stencil_test || Test(face.compare, face.test_ref & face.read_mask,
                                                sample.stencil & face.read_mask);
    const float z = shader && shader->depth ? *shader->depth : input.depth;
    const Raw raw = EncodeDepth(state.depth_format, z);
    const float effective = DecodeDepth(state.depth_format, raw);
    const float stored = DecodeDepth(state.depth_format, sample.depth);
    const float bound_depth = state.depth_bounds_stored ? stored : effective;
    const bool bounds =
        !state.depth_bounds || (bound_depth >= state.min_depth && bound_depth <= state.max_depth);
    const bool dp =
        bounds && (!state.depth_test || Test(state.depth_compare, effective, stored));
    if (commit) {
        if (state.stencil_test) {
            sample.stencil = ApplyStencil(!sp   ? face.fail
                                          : !dp ? face.depth_fail
                                                : face.pass,
                                          sample.stencil, face);
        }
        if (sp && dp && state.depth_write)
            sample.depth = raw;
    }
    return {sp, dp, sp && (dp ? !state.disable_color_on_pass : state.color_on_depth_fail)};
}

struct Admission {
    MergeStatus status = MergeStatus::Success;
    bool invoke{};
    bool early_committed{};
    DepthOutcome early{};
};

// The owning scheduler must keep this sample ordered from Admit through
// Finish. EarlyCommit never rolls back depth/stencil after shader kill.
// EarlyTestLateCommit is a noncommitting observation only: shader execution
// remains admitted, and final depth/stencil tests use the exported values.
inline Admission Admit(const MergerState& s, const SampleInput& input, SampleState& sample) {
    if (!ValidState(s) || !ValidSample(s, sample) || !std::isfinite(input.depth)) {
        return {MergeStatus::InvalidState};
    }
    if (!input.covered)
        return {};
    if (s.schedule == Schedule::Late)
        return {MergeStatus::Success, true};
    const bool commit = s.schedule == Schedule::EarlyCommit;
    const auto result = DepthStencil(s, input, nullptr, sample, commit);
    return {MergeStatus::Success,
            !commit || (result.stencil_pass && result.depth_pass) || result.color_allowed, commit,
            result};
}

struct MergeResult {
    MergeStatus status = MergeStatus::Success;
    bool query_pass{};
    Raw targets_written{};
};

inline MergeResult Finish(const MergerState& s, const SampleInput& input,
                          const Admission& admission, const ShaderResult& shader,
                          SampleState& sample) {
    if (admission.status != MergeStatus::Success)
        return {admission.status};
    if (!ValidState(s) || !ValidSample(s, sample) || !std::isfinite(input.depth) ||
        (admission.early_committed != (input.covered && s.schedule == Schedule::EarlyCommit))) {
        return {MergeStatus::InvalidState};
    }
    const bool early_pass =
        admission.early_committed && admission.early.stencil_pass && admission.early.depth_pass;
    if (s.schedule == Schedule::EarlyCommit &&
        (shader.depth || shader.stencil_test_ref || shader.stencil_op_ref)) {
        return {MergeStatus::UnsupportedSchedule};
    }
    if (!admission.invoke || !input.covered || shader.killed || !shader.sample_enabled) {
        return {MergeStatus::Success, early_pass};
    }
    if (!ValidIntegerExports(s, shader))
        return {MergeStatus::InvalidExport};
    if (shader.depth && !std::isfinite(*shader.depth))
        return {MergeStatus::InvalidExport};
    // Transactional per-sample late update; an unsupported color export
    // cannot partially change depth/stencil or some MRTs.
    SampleState next = sample;
    const auto outcome =
        admission.early_committed ? admission.early : DepthStencil(s, input, &shader, next, true);
    MergeResult result{MergeStatus::Success,
                       early_pass || (outcome.stencil_pass && outcome.depth_pass)};
    for (unsigned t = 0; t < TargetCount; ++t) {
        const auto& target = s.targets[t];
        if (shader.written[t] & ~15u)
            return {MergeStatus::InvalidExport};
        const Raw mask = shader.written[t] & target.write_mask;
        if (target.format == ColorFormat::E5B9G9R9 && mask && mask != 7u)
            return {MergeStatus::InvalidExport};
        if (target.format == ColorFormat::None || !mask || !outcome.color_allowed)
            continue;
        if (IntegerColor(target.format)) {
            for (unsigned c = 0; c < 4; ++c) {
                if (!(mask & (1u << c)))
                    continue;
                const auto encoded = EncodeIntegerColor(target.format, shader.integer_colors[t][c], c);
                if (!encoded)
                    return {MergeStatus::InvalidExport};
                Raw raw = *encoded;
                if (target.logic)
                    raw = Logic(target.rop3, raw, sample.colors[t][c], target.brush[c]) &
                          ColorComponentMask(target.format, c);
                next.colors[t][c] = raw;
            }
            result.targets_written |= 1u << t;
            continue;
        }
        const auto& src = shader.colors[t];
        Color dst{};
        for (unsigned c = 0; c < 4; ++c) {
            dst[c] = DecodeColor(target.format, sample.colors[t][c], c);
        }
        // Only blending consumes the whole source/destination vectors here.
        // A masked component (or the absent alpha of RGB9E5) must not make
        // an otherwise defined write fail just because its raw export is NaN.
        if (target.blend &&
            (!std::ranges::all_of(src, [](float x) { return std::isfinite(x); }) ||
             !std::ranges::all_of(dst, [](float x) { return std::isfinite(x); }))) {
            return {MergeStatus::InvalidExport};
        }
        for (unsigned c = 0; c < 4; ++c) {
            if (!(mask & (1u << c)))
                continue;
            const auto value = Blend(target, src, dst, s.blend_constant, shader.source1, c);
            if (!value || !std::isfinite(*value))
                return {MergeStatus::InvalidExport};
            if (target.format == ColorFormat::E5B9G9R9 && c < 3 && *value < 0.f)
                return {MergeStatus::InvalidExport};
            Raw raw = EncodeColor(target.format, *value, c);
            if (target.format == ColorFormat::Ufloat111110 &&
                raw >= (31u << UfloatFractionBits(c)))
                return {MergeStatus::InvalidExport};
            if (target.logic) {
                raw = Logic(target.rop3, raw, sample.colors[t][c], target.brush[c]);
                raw &= ColorComponentMask(target.format, c);
            }
            next.colors[t][c] = raw;
        }
        result.targets_written |= 1u << t;
    }
    sample = next;
    return result;
}

// Apply one already ordered late-Z event to a single logical sample. This is
// also used by candidate physical-anchor replay, where multiple logical
// coverage IDs share one depth/stencil value and therefore cannot be merged
// independently as a batch.
inline MergeResult MergeLateSample(const MergerState& state, const SampleInput& input,
                                   const ShaderResult& shader, SampleState& sample) {
    if (state.schedule != Schedule::Late)
        return {MergeStatus::UnsupportedSchedule};
    const auto admission = Admit(state, input, sample);
    return Finish(state, input, admission, shader, sample);
}

struct OrderedSampleEvent {
    std::uint64_t ordinal{};
    Raw sample{};
    SampleInput input;
    ShaderResult shader;
};

struct BatchResult {
    MergeStatus status = MergeStatus::Success;
    std::uint64_t passed{};
};

// Late-only, already-executed, effect-independent shader exports. Stable
// primitive order is supplied by the caller. Never replay early shader effects
// or retry an already committed draw. Failures leave the attachment unchanged.
inline BatchResult MergeLateBatch(const MergerState& state, std::span<SampleState> samples,
                                  std::span<const OrderedSampleEvent> events,
                                  std::span<Raw> target_updates) {
    if (state.schedule != Schedule::Late)
        return {MergeStatus::UnsupportedSchedule};
    if (!ValidState(state) || (!target_updates.empty() && target_updates.size() != samples.size()))
        return {MergeStatus::InvalidState};
    std::vector<SampleState> next(samples.begin(), samples.end());
    BatchResult result;
    std::uint64_t last = 0;
    bool first = true;
    for (const auto& event : events) {
        if ((!first && event.ordinal <= last) || event.sample >= next.size()) {
            return {MergeStatus::InvalidOrder};
        }
        first = false;
        last = event.ordinal;
        auto& dest = next[event.sample];
        const auto merged = MergeLateSample(state, event.input, event.shader, dest);
        if (merged.status != MergeStatus::Success)
            return {merged.status};
        result.passed += merged.query_pass;
        if (!target_updates.empty())
            target_updates[event.sample] |= merged.targets_written;
    }
    std::ranges::copy(next, samples.begin());
    return result;
}

inline BatchResult MergeLateBatch(const MergerState& state, std::span<SampleState> samples,
                                  std::span<const OrderedSampleEvent> events) {
    return MergeLateBatch(state, samples, events, {});
}

} // namespace Shader::Fragment
