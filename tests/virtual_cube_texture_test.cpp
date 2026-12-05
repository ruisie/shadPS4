// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/virtual_cube_texture.h"

using namespace Shader::Virtual::CubeTexture;
constexpr Word Bits(float x) { return std::bit_cast<Word>(x); }
int main() {
    static_assert(ValidLayout(1, 1, 6));
    static_assert(ValidLayout(16384, 16384, 16380));
    static_assert(!ValidLayout(1, 2, 6));
    static_assert(!ValidLayout(1, 1, 8));
    static_assert(!ValidLayout(0, 0, 6));
    static_assert(!ValidLayout(16385, 16385, 6));
    unsigned checked = 0;
    for (Word cubes : {1u, 2u, 3u, 100u, 2730u}) {
        for (Word c = 0; c < cubes; ++c) {
            for (Word f = 0; f < 8; ++f) {
                Word x = Bits(1.25f), y = Bits(1.75f), z = Bits(float(c * 8 + f));
                const bool ok = FixCoordinates(x, y, z, cubes * 6);
                assert(ok == (f < 6));
                if (ok) {
                    assert(x == Bits(0.25f) && y == Bits(0.75f));
                    assert(z == Bits(float(c * 6 + f)));
                } else {
                    assert(x == Bits(1.25f) && y == Bits(1.75f));
                }
                ++checked;
            }
        }
    }
    // Exhaust every binary32 coordinate in [1,2]. The expected difference
    // is the exact integer significand times 2^-23, independently computed.
    for (Word i = 0; i <= 0x800000u; ++i) {
        Word x = 0x3f800000u + i, y = x, z = 0;
        assert(FixCoordinates(x, y, z, 6));
        assert(x == Bits(float(i) / 8388608.f) && y == x && z == 0);
        ++checked;
    }
    for (Word invalid : {Bits(-1.f), Bits(0.5f), Bits(6.f), Bits(7.f), Bits(8.f),
                         0x7f800000u, 0x7fc00000u, 0xff800000u, 0x80000000u}) {
        Word x = Bits(1.f), y = Bits(2.f), z = invalid;
        assert(!FixCoordinates(x, y, z, 6));
        assert(x == Bits(1.f) && y == Bits(2.f) && z == invalid);
        ++checked;
    }
    for (Word invalid : {Bits(0.999999f), Bits(2.000001f), 0x7fc00000u, 0xff800000u}) {
        Word x = invalid, y = Bits(1.f), z = 0;
        assert(!FixCoordinates(x, y, z, 6));
        x = Bits(1.f); y = invalid;
        assert(!FixCoordinates(x, y, z, 6));
        checked += 2;
    }
    std::cout << "cube texture coordinate checks: " << checked << '\n';
}
