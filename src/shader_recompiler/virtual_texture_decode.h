// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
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

inline bool SwizzleRgba32f(std::span<std::uint32_t> rgba, std::uint16_t mapping) {
    if (rgba.size() % 4 != 0 || !CanSwizzleRgba32f(mapping))
        return false;
    if (mapping == 0x7654u)
        return true;
    std::array<unsigned, 4> selectors{};
    for (unsigned component = 0; component < 4; ++component)
        selectors[component] = (mapping >> (component * 4)) & 15u;
    for (std::size_t offset = 0; offset < rgba.size(); offset += 4) {
        const std::array<std::uint32_t, 8> source{0,
                                                  std::bit_cast<std::uint32_t>(1.0f),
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
