// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include "shader_recompiler/virtual_texture_bptc.h"

namespace Shader::Virtual::Texture {

// Candidate normalized BC decoding. Endpoints and selectors are interpreted
// in byte order, not host struct layout. Exact PS4 interpolation precision
// remains an evidence gate; no host texture filter is used here.
enum class BlockFormat { BC1Rgb, BC1Rgba, BC2, BC3, BC4U, BC4S, BC5U, BC5S, BC6U, BC6S, BC7 };
using Texel = std::array<float, 4>;
using Block = std::array<Texel, 16>;

// The normalized image component mapping uses one selector nibble per channel.
constexpr bool CanSwizzleRgba32f(std::uint16_t mapping) {
    for (unsigned component = 0; component < 4; ++component) {
        const unsigned selector = (mapping >> (component * 4)) & 15u;
        if (selector > 7 || selector == 2 || selector == 3)
            return false;
    }
    return true;
}

inline bool SwizzleRgba32f(std::span<std::uint32_t> rgba, std::uint16_t mapping,
                           bool integer = false) {
    if (rgba.size() % 4 != 0 || !CanSwizzleRgba32f(mapping))
        return false;
    if (mapping == 0x7654u)
        return true;
    std::array<unsigned, 4> selectors{};
    for (unsigned component = 0; component < 4; ++component)
        selectors[component] = (mapping >> (component * 4)) & 15u;
    for (std::size_t offset = 0; offset < rgba.size(); offset += 4) {
        const std::array<std::uint32_t, 8> source{0,
                                                  integer ? 1u : std::bit_cast<std::uint32_t>(1.0f),
                                                  0,
                                                  0,
                                                  rgba[offset],
                                                  rgba[offset + 1],
                                                  rgba[offset + 2],
                                                  rgba[offset + 3]};
        for (unsigned component = 0; component < 4; ++component)
            rgba[offset + component] = source[selectors[component]];
    }
    return true;
}

constexpr unsigned BlockBytes(BlockFormat format) {
    switch (format) {
    case BlockFormat::BC1Rgb:
    case BlockFormat::BC1Rgba:
    case BlockFormat::BC4U:
    case BlockFormat::BC4S:
        return 8;
    default:
        return 16;
    }
}
constexpr std::uint64_t ReadLittle(std::span<const std::uint8_t> bytes) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < bytes.size(); ++i)
        value |= std::uint64_t{bytes[i]} << (i * 8);
    return value;
}
// Uncompressed Vulkan texels are decoded into the same RGBA32F ABI as BC
// images. Fields are numbered from the least-significant bit of the first
// byte, so packed formats never depend on host struct layout.
enum class ComponentEncoding : std::uint8_t {
    Unorm,
    Snorm,
    Float16,
    Float32,
    UnsignedFloat,
    SharedExponent,
    Uint,
    Sint,
};

struct TexelField {
    unsigned offset{};
    unsigned width{};
    ComponentEncoding encoding{};
};

struct LinearFormat {
    unsigned bytes{};
    std::array<TexelField, 4> fields{};

    constexpr bool Integer() const {
        for (const auto& field : fields) {
            if (field.width)
                return field.encoding == ComponentEncoding::Uint ||
                       field.encoding == ComponentEncoding::Sint;
        }
        return false;
    }

    constexpr unsigned Components() const {
        unsigned count = 0;
        for (const auto& field : fields)
            count += field.width != 0;
        return count;
    }

    constexpr bool Valid() const {
        // The renderer uses 16-byte-aligned transfer regions. All currently
        // admitted formats have a texel size dividing that alignment.
        if (!bytes || bytes > 16 || !std::has_single_bit(bytes))
            return false;
        bool any = false;
        bool shared = false;
        const bool integer = Integer();
        for (unsigned c = 0; c < fields.size(); ++c) {
            const auto& f = fields[c];
            if (!f.width)
                continue;
            any = true;
            if (integer != (f.encoding == ComponentEncoding::Uint ||
                            f.encoding == ComponentEncoding::Sint))
                return false;
            if (f.width > 32 || f.offset >= bytes * 8 || f.width > bytes * 8 - f.offset)
                return false;
            switch (f.encoding) {
            case ComponentEncoding::Unorm:
                if (f.width > 16)
                    return false;
                break;
            case ComponentEncoding::Snorm:
                if (f.width < 2 || f.width > 16)
                    return false;
                break;
            case ComponentEncoding::Float16:
                if (f.width != 16)
                    return false;
                break;
            case ComponentEncoding::Float32:
                if (f.width != 32)
                    return false;
                break;
            case ComponentEncoding::Uint:
            case ComponentEncoding::Sint:
                // The canonical register value is exactly one dword.
                break;
            case ComponentEncoding::UnsignedFloat:
                if (f.width != 10 && f.width != 11)
                    return false;
                break;
            case ComponentEncoding::SharedExponent:
                if (bytes != 4 || c >= 3 || f.width != 9 || f.offset != 9 * c)
                    return false;
                shared = true;
                break;
            default:
                return false;
            }
            for (unsigned other = 0; other < c; ++other) {
                const auto& g = fields[other];
                if (g.width && f.offset < g.offset + g.width && g.offset < f.offset + f.width)
                    return false;
            }
        }
        if (shared) {
            if (fields[3].width)
                return false;
            for (unsigned c = 0; c < 3; ++c)
                if (fields[c].encoding != ComponentEncoding::SharedExponent || !fields[c].width)
                    return false;
        }
        return any;
    }
};

constexpr LinearFormat PlainFormat(ComponentEncoding encoding, unsigned bits, unsigned channels) {
    LinearFormat result{};
    if (!bits || bits > 32 || bits % 8 || !channels || channels > 4)
        return result;
    result.bytes = bits / 8 * channels;
    for (unsigned c = 0; c < channels; ++c)
        result.fields[c] = {bits * c, bits, encoding};
    return result;
}

// Packed field orders follow VkFormat, not the guest descriptor's component
// names. The renderer applies the descriptor's remapped swizzle afterwards.
constexpr LinearFormat R5G6B5Unorm{
    2, {{{11, 5, ComponentEncoding::Unorm}, {5, 6, ComponentEncoding::Unorm},
         {0, 5, ComponentEncoding::Unorm}, {}}}};
constexpr LinearFormat A1R5G5B5Unorm{
    2, {{{10, 5, ComponentEncoding::Unorm}, {5, 5, ComponentEncoding::Unorm},
         {0, 5, ComponentEncoding::Unorm}, {15, 1, ComponentEncoding::Unorm}}}};
constexpr LinearFormat R5G5B5A1Unorm{
    2, {{{11, 5, ComponentEncoding::Unorm}, {6, 5, ComponentEncoding::Unorm},
         {1, 5, ComponentEncoding::Unorm}, {0, 1, ComponentEncoding::Unorm}}}};
constexpr LinearFormat B4G4R4A4Unorm{
    2, {{{4, 4, ComponentEncoding::Unorm}, {8, 4, ComponentEncoding::Unorm},
         {12, 4, ComponentEncoding::Unorm}, {0, 4, ComponentEncoding::Unorm}}}};
constexpr LinearFormat A2B10G10R10Unorm{
    4, {{{0, 10, ComponentEncoding::Unorm}, {10, 10, ComponentEncoding::Unorm},
         {20, 10, ComponentEncoding::Unorm}, {30, 2, ComponentEncoding::Unorm}}}};
constexpr LinearFormat A2B10G10R10Snorm{
    4, {{{0, 10, ComponentEncoding::Snorm}, {10, 10, ComponentEncoding::Snorm},
         {20, 10, ComponentEncoding::Snorm}, {30, 2, ComponentEncoding::Snorm}}}};
constexpr LinearFormat A2B10G10R10Uint{
    4, {{{0, 10, ComponentEncoding::Uint}, {10, 10, ComponentEncoding::Uint},
         {20, 10, ComponentEncoding::Uint}, {30, 2, ComponentEncoding::Uint}}}};
constexpr LinearFormat A2B10G10R10Sint{
    4, {{{0, 10, ComponentEncoding::Sint}, {10, 10, ComponentEncoding::Sint},
         {20, 10, ComponentEncoding::Sint}, {30, 2, ComponentEncoding::Sint}}}};
constexpr LinearFormat B10G11R11Float{
    4, {{{0, 11, ComponentEncoding::UnsignedFloat}, {11, 11, ComponentEncoding::UnsignedFloat},
         {22, 10, ComponentEncoding::UnsignedFloat}, {}}}};
constexpr LinearFormat E5B9G9R9Float{
    4, {{{0, 9, ComponentEncoding::SharedExponent}, {9, 9, ComponentEncoding::SharedExponent},
         {18, 9, ComponentEncoding::SharedExponent}, {}}}};

constexpr std::uint32_t ExtractField(std::span<const std::uint8_t> texel, const TexelField& field) {
    const unsigned shift = field.offset % 8;
    const unsigned count = (shift + field.width + 7) / 8;
    const auto raw = ReadLittle(texel.subspan(field.offset / 8, count));
    const auto mask = (std::uint64_t{1} << field.width) - 1;
    return static_cast<std::uint32_t>((raw >> shift) & mask);
}

inline std::uint32_t DecodeField(std::span<const std::uint8_t> texel, const TexelField& field) {
    const auto raw = ExtractField(texel, field);
    switch (field.encoding) {
    case ComponentEncoding::Unorm:
        return std::bit_cast<std::uint32_t>(static_cast<float>(raw) /
                                           static_cast<float>((1u << field.width) - 1));
    case ComponentEncoding::Snorm: {
        const auto sign = 1u << (field.width - 1);
        const int signed_value =
            raw & sign ? static_cast<int>(raw) - static_cast<int>(1u << field.width)
                       : static_cast<int>(raw);
        return std::bit_cast<std::uint32_t>(
            std::max(-1.f, static_cast<float>(signed_value) / static_cast<float>(sign - 1)));
    }
    case ComponentEncoding::Float16:
        return std::bit_cast<std::uint32_t>(Bptc::HalfToFloat(raw));
    case ComponentEncoding::Float32:
        // No floating-point arithmetic: preserve payloads and signed zero.
        return raw;
    case ComponentEncoding::Uint:
        return raw;
    case ComponentEncoding::Sint: {
        if (field.width == 32)
            return raw;
        const std::uint32_t sign = 1u << (field.width - 1);
        return (raw ^ sign) - sign;
    }
    case ComponentEncoding::UnsignedFloat:
        // The five exponent bits have binary16's bias. Extend the fraction
        // without rounding; this also preserves zero, infinity and NaN.
        return std::bit_cast<std::uint32_t>(Bptc::HalfToFloat(raw << (15 - field.width)));
    case ComponentEncoding::SharedExponent: {
        const int exponent = static_cast<int>(texel[3] >> 3);
        return std::bit_cast<std::uint32_t>(std::ldexp(static_cast<float>(raw), exponent - 24));
    }
    }
    return 0;
}

// The complete source and destination lengths are checked before any output
// changes. Missing color components are zero; missing alpha is one.
inline bool DecodeLinearImage(const LinearFormat& format, unsigned width, unsigned height,
                              std::span<const std::uint8_t> bytes,
                              std::span<std::uint32_t> output) {
    if (!format.Valid() || !width || !height || width > 16384 || height > 16384)
        return false;
    const std::uint64_t count = std::uint64_t{width} * height;
    if (bytes.size() != count * format.bytes || output.size() != count * 4)
        return false;
    const auto one = format.Integer() ? 1u : 0x3f800000u;
    for (std::size_t pixel = 0; pixel < count; ++pixel) {
        const auto texel = bytes.subspan(pixel * format.bytes, format.bytes);
        for (unsigned c = 0; c < 4; ++c) {
            const auto& field = format.fields[c];
            output[pixel * 4 + c] = field.width ? DecodeField(texel, field)
                                               : (c == 3 ? one : 0u);
        }
    }
    return true;
}

// Integer image stores are admitted only if every component fits the
// destination field exactly. Conversion of an out-of-range VGPR is a
// separate guest semantics problem: do not silently truncate or saturate.
constexpr bool IntegerFieldFits(std::uint32_t value, const TexelField& field) {
    if (!field.width)
        return true;
    if (field.width == 32)
        return field.encoding == ComponentEncoding::Uint ||
               field.encoding == ComponentEncoding::Sint;
    if (field.encoding == ComponentEncoding::Uint)
        return value < (1u << field.width);
    if (field.encoding == ComponentEncoding::Sint) {
        const auto raw = value & ((1u << field.width) - 1);
        const auto sign = 1u << (field.width - 1);
        return ((raw ^ sign) - sign) == value;
    }
    return false;
}

inline void InsertIntegerField(std::span<std::uint8_t> texel, const TexelField& field,
                               std::uint32_t value) {
    // Called only after the complete format and image have been validated.
    // Byte-by-byte insertion also handles fields crossing a byte boundary.
    for (unsigned bit = 0; bit < field.width; ++bit) {
        const unsigned position = field.offset + bit;
        const unsigned mask = 1u << (position % 8);
        const unsigned raw = (value >> bit) & 1u;
        texel[position / 8] = static_cast<std::uint8_t>(
            (texel[position / 8] & ~mask) | (raw ? mask : 0u));
    }
}

inline bool EncodeLinearIntegerImage(const LinearFormat& format, unsigned width, unsigned height,
                                     std::span<const std::uint32_t> source,
                                     std::span<std::uint8_t> bytes) {
    if (!format.Valid() || !format.Integer() || !width || !height ||
        width > 16384 || height > 16384)
        return false;
    const std::uint64_t count = std::uint64_t{width} * height;
    if (source.size() != count * 4 || bytes.size() != count * format.bytes)
        return false;
    // Check the entire image before altering the output span. A renderer
    // transaction can therefore reject a single out-of-range lane without
    // publishing a partially encoded image.
    for (std::size_t pixel = 0; pixel < count; ++pixel) {
        for (unsigned c = 0; c < format.fields.size(); ++c)
            if (!IntegerFieldFits(source[pixel * 4 + c], format.fields[c]))
                return false;
    }
    for (std::size_t pixel = 0; pixel < count; ++pixel) {
        const auto texel = bytes.subspan(pixel * format.bytes, format.bytes);
        std::ranges::fill(texel, std::uint8_t{0});
        for (unsigned c = 0; c < format.fields.size(); ++c) {
            const auto& field = format.fields[c];
            if (field.width)
                InsertIntegerField(texel, field, source[pixel * 4 + c]);
        }
    }
    return true;
}

constexpr Texel Color565(unsigned value) {
    return {float((value >> 11) & 31) / 31.f, float((value >> 5) & 63) / 63.f,
            float(value & 31) / 31.f, 1.f};
}
constexpr float Blend(float a, float b, unsigned numerator, unsigned denominator) {
    return (a * float(denominator - numerator) + b * float(numerator)) / float(denominator);
}

inline void DecodeColor(std::span<const std::uint8_t> bytes, Block& out, bool four_color,
                        bool transparent) {
    const unsigned a = static_cast<unsigned>(ReadLittle(bytes.first(2)));
    const unsigned b = static_cast<unsigned>(ReadLittle(bytes.subspan(2, 2)));
    const auto selectors = ReadLittle(bytes.subspan(4, 4));
    std::array<Texel, 4> palette{Color565(a), Color565(b), {}, {}};
    if (a > b || four_color) {
        for (unsigned c = 0; c < 4; ++c) {
            palette[2][c] = Blend(palette[0][c], palette[1][c], 1, 3);
            palette[3][c] = Blend(palette[0][c], palette[1][c], 2, 3);
        }
    } else {
        for (unsigned c = 0; c < 4; ++c)
            palette[2][c] = Blend(palette[0][c], palette[1][c], 1, 2);
        palette[3] = {0.f, 0.f, 0.f, transparent ? 0.f : 1.f};
    }
    for (unsigned i = 0; i < 16; ++i)
        out[i] = palette[(selectors >> (i * 2)) & 3];
}

inline void DecodeChannel(std::span<const std::uint8_t> bytes, Block& out, unsigned channel,
                          bool signed_normalized) {
    const auto endpoint = [&](unsigned i) {
        const int v = bytes[i];
        return signed_normalized ? std::max(-127, v >= 128 ? v - 256 : v) : v;
    };
    const int a = endpoint(0), b = endpoint(1);
    const float denominator = signed_normalized ? 127.f : 255.f;
    std::array<float, 8> palette{float(a) / denominator, float(b) / denominator};
    if (a > b) {
        for (unsigned i = 2; i < 8; ++i)
            palette[i] = Blend(palette[0], palette[1], i - 1, 7);
    } else {
        for (unsigned i = 2; i < 6; ++i)
            palette[i] = Blend(palette[0], palette[1], i - 1, 5);
        palette[6] = signed_normalized ? -1.f : 0.f;
        palette[7] = 1.f;
    }
    const auto selectors = ReadLittle(bytes.subspan(2, 6));
    for (unsigned i = 0; i < 16; ++i)
        out[i][channel] = palette[(selectors >> (i * 3)) & 7];
}

inline bool DecodeBlock(BlockFormat format, std::span<const std::uint8_t> bytes, Block& out) {
    if (bytes.size() != BlockBytes(format))
        return false;
    switch (format) {
    case BlockFormat::BC6U:
    case BlockFormat::BC6S:
        return Bptc::DecodeBC6H(bytes.first<16>(), out, format == BlockFormat::BC6S);
    case BlockFormat::BC7:
        return Bptc::DecodeBC7(bytes.first<16>(), out);
    case BlockFormat::BC1Rgb:
    case BlockFormat::BC1Rgba:
        DecodeColor(bytes, out, false, format == BlockFormat::BC1Rgba);
        return true;
    case BlockFormat::BC2: {
        DecodeColor(bytes.subspan(8), out, true, false);
        const auto alpha = ReadLittle(bytes.first(8));
        for (unsigned i = 0; i < 16; ++i)
            out[i][3] = float((alpha >> (i * 4)) & 15) / 15.f;
        return true;
    }
    case BlockFormat::BC3:
        DecodeColor(bytes.subspan(8), out, true, false);
        DecodeChannel(bytes.first(8), out, 3, false);
        return true;
    case BlockFormat::BC4U:
    case BlockFormat::BC4S:
    case BlockFormat::BC5U:
    case BlockFormat::BC5S: {
        out.fill({0.f, 0.f, 0.f, 1.f});
        const bool snorm = format == BlockFormat::BC4S || format == BlockFormat::BC5S;
        DecodeChannel(bytes.first(8), out, 0, snorm);
        if (format == BlockFormat::BC5U || format == BlockFormat::BC5S)
            DecodeChannel(bytes.subspan(8), out, 1, snorm);
        return true;
    }
    }
    return false;
}

// Canonical tightly-packed RGBA32F words, including partial edge blocks.
inline bool DecodeImage(BlockFormat format, unsigned width, unsigned height,
                        std::span<const std::uint8_t> bytes, std::span<std::uint32_t> output) {
    if (!width || !height || width > 16384 || height > 16384)
        return false;
    const unsigned bw = (width + 3) / 4, bh = (height + 3) / 4;
    const unsigned block_bytes = BlockBytes(format);
    if (bytes.size() != std::uint64_t{bw} * bh * block_bytes ||
        output.size() != std::uint64_t{width} * height * 4)
        return false;
    for (unsigned by = 0; by < bh; ++by) {
        for (unsigned bx = 0; bx < bw; ++bx) {
            Block block{};
            const auto offset = (std::uint64_t{by} * bw + bx) * block_bytes;
            if (!DecodeBlock(format, bytes.subspan(offset, block_bytes), block))
                return false;
            for (unsigned y = 0; y < 4 && by * 4 + y < height; ++y) {
                for (unsigned x = 0; x < 4 && bx * 4 + x < width; ++x) {
                    const auto dest = (std::uint64_t{by * 4 + y} * width + bx * 4 + x) * 4;
                    for (unsigned c = 0; c < 4; ++c)
                        output[dest + c] = std::bit_cast<std::uint32_t>(block[y * 4 + x][c]);
                }
            }
        }
    }
    return true;
}
} // namespace Shader::Virtual::Texture
