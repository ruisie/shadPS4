// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <bit>
#include <cmath>
#include <iostream>
#include <random>
#include "shader_recompiler/virtual_float32.h"

using namespace Shader::Virtual::Float32;

int main() {
    std::mt19937 rng(271828);
    std::size_t checks = 0;
    for (unsigned i = 0; i < 300000; ++i) {
        const Word a = rng(), b = rng();
        if (!Finite(a) || !Finite(b)) continue;
        const volatile float x = std::bit_cast<float>(a), y = std::bit_cast<float>(b);
        const volatile float sum = x + y, sub = x - y, mul = x * y;
        assert(Evaluate(Function::Add,a,b,12)==std::bit_cast<Word>(static_cast<float>(sum)));
        assert(Evaluate(Function::Sub,a,b,12)==std::bit_cast<Word>(static_cast<float>(sub)));
        assert(Evaluate(Function::Mul,a,b,12)==std::bit_cast<Word>(static_cast<float>(mul)));
        checks += 3;
        assert(Evaluate(Function::Trunc, a, 0, 12) == std::bit_cast<Word>(std::trunc(x)));
        assert(Evaluate(Function::Ceil, a, 0, 12) == std::bit_cast<Word>(std::ceil(x)));
        assert(Evaluate(Function::Floor, a, 0, 12) == std::bit_cast<Word>(std::floor(x)));
        assert(Evaluate(Function::RoundEven, a, 0, 12) == std::bit_cast<Word>(std::nearbyint(x)));
        checks += 4;
        const Word c = rng();
        if (Finite(c)) {
            const float fused = std::fma(static_cast<float>(x), static_cast<float>(y),
                                         std::bit_cast<float>(c));
            assert(Fma(a, b, c, 12) == std::bit_cast<Word>(fused));
            ++checks;
        }
    }
    for (Word mode=0;mode<16;++mode) {
        const Word one=0x3f800000u, half_ulp=0x33800000u;
        assert(Evaluate(Function::Add,one,half_ulp,mode)==one+Word{(mode&3u)==1u});
        assert(Evaluate(Function::Add,one|Sign,half_ulp|Sign,mode)==
               ((one|Sign)+Word{(mode&3u)==2u}));
        assert(Evaluate(Function::Sub,one,one,mode)==((mode&3u)==2u?Sign:0u));
        assert(Evaluate(Function::Mul,0x00800000u,0x3f000000u,mode)==
               ((mode&8u)?0x00400000u:0u));
        assert(Evaluate(Function::Add,1u,1u,mode)==((mode&12u)==12u?2u:0u));
        assert(Evaluate(Function::Mul,0x7f7fffffu,0x40000000u,mode)==
               ((mode&3u)<=1u?Infinity:Infinity-1));
        assert(Evaluate(Function::RoundEven, 0x3fc00000u, 0, mode) == 0x40000000u);
        assert(Evaluate(Function::RoundEven, 0x40200000u, 0, mode) == 0x40000000u);
        assert(Evaluate(Function::RoundEven, 0xbf000000u, 0, mode) == Sign);
        assert(Evaluate(Function::Floor, Sign | 1u, 0, mode) == ((mode & 4u) ? Sign | one : Sign));
        assert(Evaluate(Function::Ceil, 1u, 0, mode) == ((mode & 4u) ? one : 0u));
        checks += 11;
    }
    std::cout << "Finite FP32 independent numerical checks: " << checks << '\n';
}
