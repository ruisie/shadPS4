// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <bit>
#include <cmath>
#include <iostream>
#include <random>
#include "shader_recompiler/virtual_float32.h"
#include "shader_recompiler/virtual_float64.h"

using namespace Shader::Virtual::Float32;

static void TestBinary64() {
    namespace D=Shader::Virtual::Float64;
    using F=D::Function;
    std::mt19937_64 rng(271828);
    std::size_t checks=0;
    for(unsigned i=0;i<300000;++i) {
        const D::Bits a=rng(),b=rng();
        if(!D::Finite(a)||!D::Finite(b))continue;
        const volatile double x=std::bit_cast<double>(a),y=std::bit_cast<double>(b);
        const volatile double sum=x+y,mul=x*y;
        assert(D::Eval(F::Add,a,b,12)==std::bit_cast<D::Bits>(static_cast<double>(sum)));
        assert(D::Eval(F::Mul,a,b,12)==std::bit_cast<D::Bits>(static_cast<double>(mul)));
        assert(D::Eval(F::Trunc,a,0,12)==std::bit_cast<D::Bits>(std::trunc(x)));
        assert(D::Eval(F::Ceil,a,0,12)==std::bit_cast<D::Bits>(std::ceil(x)));
        assert(D::Eval(F::Floor,a,0,12)==std::bit_cast<D::Bits>(std::floor(x)));
        assert(D::Eval(F::RoundEven,a,0,12)==std::bit_cast<D::Bits>(std::nearbyint(x)));
        checks+=6;
    }
    constexpr D::Bits one=0x3ff0000000000000ull,half=0x3fe0000000000000ull,
        two=0x4000000000000000ull,half_ulp=0x3ca0000000000000ull,minimum=0x0010000000000000ull;
    for(Word mode=0;mode<16;++mode) {
        assert(D::Eval(F::Add,one,half_ulp,mode)==one+D::Bits((mode&3u)==1u));
        assert(D::Eval(F::Add,one|D::Sign,half_ulp|D::Sign,mode)==
               (one|D::Sign)+D::Bits((mode&3u)==2u));
        assert(D::Eval(F::Add,one,one|D::Sign,mode)==((mode&3u)==2u?D::Sign:0));
        assert(D::Eval(F::Mul,minimum,half,mode)==((mode&8u)?minimum/2:0));
        assert(D::Eval(F::Add,1,1,mode)==((mode&12u)==12u?2u:0u));
        assert(D::Eval(F::Mul,D::Infinity-1,two,mode)==
               ((mode&3u)<=1u?D::Infinity:D::Infinity-1));
        assert(D::Eval(F::RoundEven,0x3ff8000000000000ull,0,mode)==two);
        assert(D::Eval(F::RoundEven,0x4004000000000000ull,0,mode)==two);
        assert(D::Eval(F::RoundEven,D::Sign|half,0,mode)==D::Sign);
        assert(D::Eval(F::Floor,D::Sign|1,0,mode)==(D::Sign|((mode&4u)?one:0)));
        assert(D::Eval(F::Ceil,1,0,mode)==((mode&4u)?one:0));
        checks+=11;
    }
    std::cout<<"Finite FP64 independent numerical checks: "<<checks<<'\\n';
}

int main() {
    TestBinary64();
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
