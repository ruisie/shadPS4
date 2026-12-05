// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <iostream>
#include "shader_recompiler/virtual_cube.h"

using namespace Shader::Virtual::Cube;
constexpr Word Bits(float f) { return std::bit_cast<Word>(f); }

// Separate arithmetic oracle follows the six face equations of the existing
// portable SPIR-V backend; it does not use the integer-word implementation.
static std::array<float, 4> Reference(float x, float y, float z) {
    const auto ax = std::fabs(x), ay = std::fabs(y), az = std::fabs(z);
    if (az >= ax && az >= ay)
        return {z < 0 ? 5.f : 4.f, z < 0 ? -x : x, -y, 2 * z};
    if (ay >= ax)
        return {y < 0 ? 3.f : 2.f, x, y < 0 ? -z : z, 2 * y};
    return {x < 0 ? 1.f : 0.f, x < 0 ? z : -z, -y, 2 * x};
}
int main() {
    constexpr std::array<float, 10> values = {-8, -2, -1, -0.f, 0.f, 1, 2, 8,
                                             0x1p-126f, -0x1p-126f};
    unsigned count = 0;
    const auto check = [&](float x, float y, float z) {
        const auto expected = Reference(x, y, z);
        for (unsigned i = 0; i < 4; ++i) {
            const auto fn = static_cast<Function>(i);
            assert(Valid(fn, Bits(x), Bits(y), Bits(z)));
            assert(Evaluate(fn, Bits(x), Bits(y), Bits(z)) == Bits(expected[i]));
            ++count;
        }
    };
    for (float x : values)
        for (float y : values)
            for (float z : values)
                check(x, y, z);
    Word seed = 0x274bc601u;
    const auto random_normal = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return std::bit_cast<float>((seed & 0x807fffffu) | ((1u + ((seed >> 23) % 253u)) << 23));
    };
    for (unsigned i = 0; i < 100000; ++i) {
        const auto x = random_normal(), y = random_normal(), z = random_normal();
        check(x, y, z);
    }
    for (Word invalid : {1u, 0x807fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u}) {
        for (unsigned i = 0; i < 4; ++i) {
            const auto fn = static_cast<Function>(i);
            assert(!Valid(fn, invalid, 0, 0));
            assert(!Valid(fn, 0, invalid, 0));
            assert(!Valid(fn, 0, 0, invalid));
        }
    }
    assert(!Valid(Function::Major, 0x7f000000u, 0, 0));
    assert(!Valid(Function::Major, 0, 0xff7fffffu, 0));
    assert(Valid(Function::Face, 0x7f7fffffu, 0, 0));
    assert(Evaluate(Function::Major, 0x7effffffu, 0, 0) == 0x7f7fffffu);
    assert(!Valid(static_cast<Function>(4), 0, 0, 0));
    std::cout << "cube word comparisons: " << count << '\n';
}
