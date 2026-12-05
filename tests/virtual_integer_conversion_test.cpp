// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include "shader_recompiler/virtual_integer_conversion.h"

using namespace Shader::Virtual::IntegerConversion;

static Word ReferenceToFloat(Word value, bool is_signed, Word mode) {
    const double exact = is_signed ? double(std::bit_cast<std::int32_t>(value)) : double(value);
    const volatile double input = exact;
    float rounded = static_cast<float>(input);
    const float infinity = std::numeric_limits<float>::infinity();
    if (mode == 1 && rounded < exact)
        rounded = std::nextafter(rounded, infinity);
    if (mode == 2 && rounded > exact)
        rounded = std::nextafter(rounded, -infinity);
    if (mode == 3 && ((exact > 0 && rounded > exact) || (exact < 0 && rounded < exact)))
        rounded = std::nextafter(rounded, 0.f);
    return std::bit_cast<Word>(rounded);
}

static Word ReferenceFromFloat(Word bits, bool is_signed) {
    const double value = std::bit_cast<float>(bits);
    if (std::isnan(value))
        return 0;
    if (is_signed) {
        if (value <= -2147483648.0)
            return 0x80000000u;
        if (value >= 2147483647.0)
            return 0x7fffffffu;
        return static_cast<Word>(static_cast<std::int32_t>(value));
    }
    if (value <= 0)
        return 0;
    if (value >= 4294967295.0)
        return 0xffffffffu;
    return static_cast<Word>(value);
}

int main() {
    std::uint64_t checks = 0;
    const auto check = [&](Word value) {
        for (bool is_signed : {false, true}) {
            for (Word mode = 0; mode < 16; ++mode) {
                assert(ToFloat(value, is_signed, mode) ==
                       ReferenceToFloat(value, is_signed, mode & 3u));
                ++checks;
            }
            assert(FromFloat(value, is_signed) == ReferenceFromFloat(value, is_signed));
            ++checks;
        }
        for (Word byte = 0; byte < 4; ++byte) {
            assert(ByteToFloat(value, byte) ==
                   std::bit_cast<Word>(float((value >> (8 * byte)) & 255u)));
            ++checks;
        }
    };
    for (Word value : {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu, 0x7f800000u,
                       0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
                       0x4effffffu, 0x4f000000u, 0xcf000000u, 0x4f7fffffu, 0x4f800000u})
        check(value);
    for (Word bit = 0; bit < 32; ++bit) {
        for (Word offset = 0; offset < 1024; ++offset) {
            check((1u << bit) + offset);
            check((1u << bit) - offset);
        }
    }
    std::mt19937 rng(1234567);
    for (unsigned i = 0; i < 300000; ++i)
        check(rng());
    std::cout << "Independent integer conversion checks: " << checks << '\n';
}
