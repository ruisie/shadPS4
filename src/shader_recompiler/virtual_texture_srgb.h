// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace Shader::Virtual::Texture {

// Candidate sRGB transfer for canonical RGBA32F texture snapshots. Decode
// compressed endpoints/selectors first, then convert RGB before sampling.
// Alpha is linear and must retain its original bits. The guest-specific
// decode precision and rounding are not established by this conversion.
inline float SrgbToLinear(float encoded) {
    const double x = encoded;
    return static_cast<float>(x <= 0.04045 ? x / 12.92 :
                              std::pow((x + 0.055) / 1.055, 2.4));
}

// Validate the complete input before changing any words. The texture snapshot
// only accepts normalized sRGB formats; reject malformed RGB values.
inline bool LinearizeSrgbImage(std::span<std::uint32_t> rgba) {
    if (rgba.size() % 4 != 0)
        return false;
    for (std::size_t i = 0; i < rgba.size(); i += 4) {
        for (unsigned c = 0; c < 3; ++c) {
            const auto x = std::bit_cast<float>(rgba[i + c]);
            if (!(x >= 0.f && x <= 1.f))
                return false;
        }
    }
    for (std::size_t i = 0; i < rgba.size(); i += 4) {
        for (unsigned c = 0; c < 3; ++c)
            rgba[i + c] = std::bit_cast<std::uint32_t>(
                SrgbToLinear(std::bit_cast<float>(rgba[i + c])));
    }
    return true;
}

} // namespace Shader::Virtual::Texture
