// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader_recompiler/virtual_texture_srgb.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "FAIL at line " << __LINE__ << ": " << #condition << '\n'; \
    std::abort(); \
} } while (false)

using namespace Shader::Virtual::Texture;
using Word = std::uint32_t;
constexpr Word Bits(float v) { return std::bit_cast<Word>(v); }
constexpr float Float(Word v) { return std::bit_cast<float>(v); }

int main() {
    CHECK(SrgbToLinear(0.f) == 0.f);
    CHECK(SrgbToLinear(1.f) == 1.f);
    CHECK(std::abs(SrgbToLinear(0.04045f) - 0.003130805f) < 1e-8f);
    CHECK(std::abs(SrgbToLinear(0.5f) - 0.21404114f) < 1e-7f);
    // All 8-bit input codes, monotonicity, range and reference landmarks.
    float previous = -1.f;
    for (unsigned i = 0; i < 256; ++i) {
        auto x = float(i) / 255.f;
        auto y = SrgbToLinear(x);
        CHECK(y > previous && y >= 0.f && y <= x);
        previous = y;
    }
    std::array<Word, 8> pixels{Bits(0.5f), Bits(1.f), Bits(0.f), 0x7fc12345,
                               Bits(0.25f), Bits(0.75f), Bits(0.1f), 0x80000000};
    CHECK(LinearizeSrgbImage(pixels));
    CHECK(std::abs(Float(pixels[0]) - 0.21404114f) < 1e-7f);
    CHECK(pixels[1] == Bits(1.f) && pixels[2] == Bits(0.f));
    CHECK(pixels[3] == 0x7fc12345 && pixels[7] == 0x80000000);
    // Invalid data in a later pixel must not modify earlier pixels.
    for (float bad : {-0.01f, 1.01f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        std::array<Word, 8> invalid{Bits(0.5f), Bits(0.5f), Bits(0.5f), Bits(1.f),
                                    Bits(0.f), Bits(bad), Bits(1.f), Bits(1.f)};
        auto before = invalid;
        CHECK(!LinearizeSrgbImage(invalid));
        CHECK(invalid == before);
    }
    std::array<Word, 3> short_pixel{Bits(0.5f), Bits(1.f), Bits(0.f)};
    const auto before = short_pixel;
    CHECK(!LinearizeSrgbImage(short_pixel));
    CHECK(short_pixel == before);
    CHECK(LinearizeSrgbImage({}));
    std::cout << "PASS: 256 codes, transfer landmarks, RGBA conversion, alpha preservation, invalid input, empty span\n";
}
