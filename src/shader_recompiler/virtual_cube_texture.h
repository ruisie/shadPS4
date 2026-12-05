// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include <cstdint>

namespace Shader::Virtual::CubeTexture {
using Word = std::uint32_t;

// Match the existing SPIR-V cube-as-2D-array path. This candidate profile
// admits normalized face-local coordinates and integral guest face IDs only.
constexpr bool ValidLayout(Word width, Word height, Word slices) {
    return width != 0 && width <= 16384 && width == height && slices != 0 &&
           slices <= 16384 && slices % 6 == 0;
}
constexpr bool FixCoordinates(Word& x, Word& y, Word& z, Word slices) {
    if (!slices || slices > 16384 || slices % 6 || x < 0x3f800000u ||
        x > 0x40000000u || y < 0x3f800000u || y > 0x40000000u || z > 0x47000000u)
        return false;
    const float face = std::bit_cast<float>(z);
    const Word encoded = static_cast<Word>(face);
    // Guest encodes a cube index in bits above the low three face bits.
    if (face != static_cast<float>(encoded) || (encoded & 7u) >= 6u)
        return false;
    const Word layer = (encoded / 8u) * 6u + (encoded & 7u);
    if (layer >= slices)
        return false;
    // Subtracting 1.0 from [1,2] is exact in binary32 (Sterbenz lemma).
    x = std::bit_cast<Word>(std::bit_cast<float>(x) - 1.0f);
    y = std::bit_cast<Word>(std::bit_cast<float>(y) - 1.0f);
    z = std::bit_cast<Word>(static_cast<float>(layer));
    return true;
}
} // namespace Shader::Virtual::CubeTexture
