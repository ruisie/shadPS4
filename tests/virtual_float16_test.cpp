// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include "shader_recompiler/virtual_float16.h"

using namespace Shader::Virtual::Float16;

static double HalfMagnitude(Word magnitude) {
    const int exponent = static_cast<int>(magnitude / 1024);
    const Word fraction = magnitude % 1024;
    return exponent == 0 ? std::ldexp(double(fraction), -24)
                         : std::ldexp(double(1024 + fraction), exponent - 25);
}

int main() {
    std::array<double, 0x7c00> finite{};
    for (Word h = 0; h < finite.size(); ++h)
        finite[h] = HalfMagnitude(h);

    std::uint64_t checks = 0;
    for (Word h = 0; h <= 0xffff; ++h) {
        const Word magnitude = h & 0x7fffu;
        const Word sign = (h & 0x8000u) << 16;
        const Word expected =
            sign | (magnitude >= finite.size()
                        ? (0x7f800000u | ((magnitude & 1023u) << 13))
                        : std::bit_cast<Word>(static_cast<float>(finite[magnitude])));
        assert(ToFloatBits(h | 0xabcd0000u) == expected);
        ++checks;
    }

    // Scaling a half by a power of two is exact in binary64 over this range.
    // Use the ordered table of representable half values as the rounding
    // oracle, independently of the integer implementation of Ldexp.
    for(Word h=0;h<=0xffffu;++h) {
        const Word magnitude=h&0x7fffu, sign=h&0x8000u;
        if(magnitude>0x7c00u) continue;
        for(int power:{-40,-25,-24,-15,-14,-10,-2,-1,0,1,2,10,14,15,24,25,40}) {
            for(Word mode=0;mode<16;++mode) {
                Word expected=sign;
                if(magnitude==0x7c00u) expected=h;
                else if(magnitude&&((mode&4u)||magnitude>=0x400u)) {
                    const double scaled=std::ldexp(finite[magnitude],power);
                    const auto upper=std::lower_bound(finite.begin(),finite.end(),scaled);
                    const Word ceil=static_cast<Word>(upper-finite.begin());
                    const bool exact=upper!=finite.end()&&*upper==scaled;
                    const Word floor=exact?ceil:ceil-1;
                    const double up=(upper==finite.end()?65536.0:*upper)-scaled;
                    const double down=scaled-finite[floor];
                    Word rounded=floor;
                    switch(mode&3u) {
                    case 0: rounded=up<down||(up==down&&(floor&1u))?ceil:floor; break;
                    case 1: rounded=sign?floor:ceil; break;
                    case 2: rounded=sign?ceil:floor; break;
                    case 3: break;
                    }
                    if(!(mode&8u)&&rounded<0x400u) rounded=0;
                    expected|=rounded;
                }
                assert(Ldexp(h,static_cast<Word>(power)&65535u,mode)==expected);
                ++checks;
            }
        }
    }

    const auto check = [&](float input) {
        const double value = std::abs(double(input));
        const bool negative = std::signbit(input);
        const Word sign = negative ? 0x8000u : 0u;
        const Word bits = std::bit_cast<Word>(input);
        if (!std::isfinite(value)) {
            assert(std::isinf(value));
            for (auto rounding : {Rounding::NearestEven, Rounding::TowardPositive,
                                  Rounding::TowardNegative, Rounding::TowardZero}) {
                assert(FromFloatBits(bits, rounding) == (sign | 0x7c00u));
                ++checks;
            }
            return;
        }

        const auto upper = std::lower_bound(finite.begin(), finite.end(), value);
        const Word ceil = static_cast<Word>(upper - finite.begin());
        const bool exact = upper != finite.end() && *upper == value;
        const Word floor = exact ? ceil : ceil - 1;
        const double upper_value = upper != finite.end() ? *upper : 65536.0;
        const double down = value - finite[floor];
        const double up = upper_value - value;
        const Word nearest = up < down || (up == down && (floor & 1u)) ? ceil : floor;
        assert(FromFloatBits(bits, Rounding::NearestEven) == (sign | nearest));
        assert(FromFloatBits(bits, Rounding::TowardPositive) == (sign | (negative ? floor : ceil)));
        assert(FromFloatBits(bits, Rounding::TowardNegative) == (sign | (negative ? ceil : floor)));
        assert(FromFloatBits(bits, Rounding::TowardZero) == (sign | floor));
        checks += 4;
    };

    for (Word h = 0; h < finite.size(); ++h) {
        const double next = h + 1 < finite.size() ? finite[h + 1] : 65536.0;
        const float midpoint = static_cast<float>((finite[h] + next) / 2);
        for (const float value : {static_cast<float>(finite[h]), std::nextafter(midpoint, 0.f),
                                  midpoint, std::nextafter(midpoint, 65536.f)}) {
            check(value);
            check(-value);
        }
    }
    check(std::numeric_limits<float>::infinity());
    check(-std::numeric_limits<float>::infinity());
    std::mt19937 random(160032);
    for (unsigned i = 0; i < 100000; ++i) {
        const Word bits = random();
        if ((bits & 0x7fffffffu) <= 0x7f800000u)
            check(std::bit_cast<float>(bits));
    }
    assert(FromFloatBits(0x7f800001u, Rounding::NearestEven) == 0x7e00u);
    assert(FromFloatBits(0xffb00000u, Rounding::TowardZero) == 0xff80u);
    std::cout << "Independent binary16 conversion checks: " << checks + 2 << '\n';
}
