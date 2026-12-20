// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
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
        if(y!=0.0) {
            const volatile double quotient=x/y;
            assert(D::Divide(a,b,12)==std::bit_cast<D::Bits>(static_cast<double>(quotient)));
            ++checks;
        }
        const D::Bits c=rng();
        if(D::Finite(c)) {
            const double expected=std::fma(double(x),double(y),std::bit_cast<double>(c));
            assert(D::Fma(a,b,c,12)==std::bit_cast<D::Bits>(expected));
            ++checks;
        }
        const Word bits=Word(rng());
        const auto signed_bits=std::bit_cast<std::int32_t>(bits);
        assert(D::FromInteger(bits,true)==std::bit_cast<D::Bits>(double(signed_bits)));
        assert(D::FromInteger(bits,false)==std::bit_cast<D::Bits>(double(bits)));
        if(Finite(bits)) {
            const float v=std::bit_cast<float>(bits);
            assert(D::FromF32(bits,12)==std::bit_cast<D::Bits>(double(v)));
            ++checks;
        }
        const volatile float narrow=static_cast<float>(x);
        assert(D::ToF32(a,12,12)==std::bit_cast<Word>(static_cast<float>(narrow)));
        if(x>=-2147483648.0&&x<2147483648.0){
            assert(D::ToInteger(a,true,12)==std::bit_cast<Word>(std::int32_t(x)));
            ++checks;
        }
        if(x>=0&&x<4294967296.0){
            assert(D::ToInteger(a,false,12)==Word(x));
            ++checks;
        }
        checks+=3;
    }
    constexpr D::Bits one=0x3ff0000000000000ull,half=0x3fe0000000000000ull,
        two=0x4000000000000000ull,half_ulp=0x3ca0000000000000ull,minimum=0x0010000000000000ull;
    assert(D::Fma(one+1,one-2,D::Sign|one,12)==(D::Sign|(D::Bits(1023-104)<<52)));
    assert(D::Fma(D::Infinity-1,two,D::Sign|(D::Infinity-1),12)==D::Infinity-1);
    assert(D::Fma(one,two,one,12,64)==std::bit_cast<D::Bits>(std::ldexp(3.0,64)));
    assert(D::Fma(0,two,one,12,64)==std::bit_cast<D::Bits>(std::ldexp(1.0,64)));
    assert(D::Fma(one,two,0,12,64)==std::bit_cast<D::Bits>(std::ldexp(2.0,64)));
    assert(D::Divide(one,two,12)==half);
    assert(D::DivisionOrdinary(one,two));
    assert(!D::DivisionOrdinary(1,two));
    assert(D::ToInteger(D::Infinity-1,true,12)==0x7fffffffu);
    assert(D::ToInteger(D::Sign|(D::Infinity-1),true,12)==0x80000000u);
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
    std::cout<<"Finite FP64 independent numerical checks: "<<checks<<'\n';
}

static void TestExtended32() {
    using F = Function;
    constexpr Word one = 0x3f800000u, half = 0x3f000000u;
    constexpr Word two = 0x40000000u, three = 0x40400000u;
    constexpr Word negative_one = Sign | one;
    assert(Evaluate(F::Min, one, negative_one, 12) == negative_one);
    assert(Evaluate(F::Max, one, negative_one, 12) == one);
    assert(Evaluate(F::Min, Sign, 0, 12) == Sign);
    assert(Evaluate(F::Max, Sign, 0, 12) == 0);
    assert(Evaluate(F::Min, Infinity, one, 12) == one);
    assert(Evaluate(F::Max, Sign | Infinity, negative_one, 12) == negative_one);
    assert(Evaluate(F::Fract, 0xbfc00000u, 0, 12) == half);
    assert(Evaluate(F::Fract, 0x3fc00000u, 0, 12) == half);
    assert(Evaluate(F::FrexpExponent, one, 0, 12) == 1);
    assert(Evaluate(F::FrexpMantissa, one, 0, 12) == half);
    assert(Evaluate(F::FrexpMantissa, Sign, 0, 12) == Sign);
    assert(Evaluate(F::Ldexp, one, 1, 12) == two);
    assert(Evaluate(F::Ldexp, one, 0xffffffffu, 12) == half);
    assert(Evaluate(F::FloorToI32, 0xbfc00000u, 0, 12) == 0xfffffffeu);
    assert(Evaluate(F::RoundPlusHalfToI32, 0x3fc00000u, 0, 12) == 2);
    assert(Evaluate(F::RoundPlusHalfToI32, 0xbfc00000u, 0, 12) == 0xffffffffu);
    assert(EvaluateTernary(Ternary::Min3, two, three, one, 12) == one);
    assert(EvaluateTernary(Ternary::Max3, two, three, one, 12) == three);
    assert(EvaluateTernary(Ternary::Median3, two, three, one, 12) == two);
    assert(EvaluateTernary(Ternary::MultiplyAdd, one, two, one, 12) == three);
    assert(ModifyInput(negative_one, 1) == one);
    assert(ModifyInput(negative_one, 2) == one);
    assert(ModifyInput(negative_one, 3) == negative_one);
    assert(ModifyOutput(one, 1, 12) == two);
    assert(ModifyOutput(one, 3, 12) == half);
    assert(ModifyOutput(two, 4, 12) == one);
    assert(ModifyOutput(negative_one, 4, 12) == 0);
    assert(ModifyOutput(Sign, 4, 12) == 0);
    assert(!ValidModifiers(F::FloorToI32, 4));
    assert(!ValidModifiers(F::Ldexp, 4));
    assert(!ValidModifiers(F::Fract, 4));
    assert(!ValidModifiers(F::Add, 128));
    assert(ValidModifiers(F::Add, 127));
    for (Word mode = 0; mode < 16; ++mode) {
        assert(Evaluate(F::Ldexp, 0x00800000u, 0xffffffffu, mode) ==
               ((mode & 8u) ? 0x00400000u : 0u));
        assert(Evaluate(F::Ldexp, 1, 0, mode) == ((mode & 12u) == 12u ? 1u : 0u));
        assert(ModifyOutput(0x00800000u, 3, mode) ==
               ((mode & 8u) ? 0x00400000u : 0u));
    }
    std::mt19937 rng(314159);
    for (unsigned i = 0; i < 100000; ++i) {
        const Word a = rng();
        if (!Finite(a)) continue;
        const float x = std::bit_cast<float>(a);
        int exponent = 0;
        const float mantissa = std::frexp(x, &exponent);
        assert(Evaluate(F::FrexpExponent, a, 0, 12) == std::bit_cast<Word>(exponent));
        assert(Evaluate(F::FrexpMantissa, a, 0, 12) == std::bit_cast<Word>(mantissa));
        const int delta = int(rng() % 601) - 300;
        assert(Evaluate(F::Ldexp, a, std::bit_cast<Word>(delta), 12) ==
               std::bit_cast<Word>(std::ldexp(x, delta)));
        if (std::abs(x) >= 0.5f && std::abs(x) < 4194304.f)
            assert(Evaluate(F::Fract, a, 0, 12) ==
                   std::bit_cast<Word>(x - std::floor(x)));
        const Word b = rng(), c = rng();
        if (!Finite(b) || !Finite(c)) continue;
        const float y = std::bit_cast<float>(b), z = std::bit_cast<float>(c);
        const volatile float product = x * y;
        const float rounded = product + z;
        if (Finite(std::bit_cast<Word>(rounded))) {
            assert(EvaluateTernary(Ternary::MultiplyAdd, a, b, c, 12) ==
                   std::bit_cast<Word>(rounded));
        }
        if (x != 0.f && y != 0.f && z != 0.f) {
            const float lower = std::min(x, std::min(y, z));
            const float upper = std::max(x, std::max(y, z));
            const float median = std::max(std::min(x, y), std::min(std::max(x, y), z));
            assert(EvaluateTernary(Ternary::Min3, a, b, c, 12) == std::bit_cast<Word>(lower));
            assert(EvaluateTernary(Ternary::Max3, a, b, c, 12) == std::bit_cast<Word>(upper));
            assert(EvaluateTernary(Ternary::Median3, a, b, c, 12) == std::bit_cast<Word>(median));
        }
    }
}

static void TestExtended64() {
    namespace D = Shader::Virtual::Float64;
    using F = D::Function;
    constexpr D::Bits one = 0x3ff0000000000000ull;
    constexpr D::Bits half = 0x3fe0000000000000ull;
    constexpr D::Bits minimum = 0x0010000000000000ull;
    constexpr D::Bits quiet_nan = 0x7ff8000000000000ull;
    constexpr D::Bits signaling_nan = 0x7ff0000000000001ull;
    assert(D::Eval(F::Fract, 0xbff8000000000000ull, 0, 12) == half);
    assert(D::Eval(F::FrexpExponent, one, 0, 12) == 1);
    assert(D::Eval(F::FrexpMantissa, one, 0, 12) == half);
    assert(D::Eval(F::Ldexp, one, 0xffffffffu, 12) == half);
    for (Word mode = 0; mode < 16; ++mode) {
        assert(D::Eval(F::Ldexp, minimum, 0xffffffffu, mode) ==
               ((mode & 8u) ? minimum / 2 : 0u));
    }
    for (Word mode = 0; mode < 16; ++mode) {
        assert(D::SqrtAdmissible(D::Sign | one, mode));
        assert(D::Sqrt(D::Sign | one, mode) == quiet_nan);
        assert(D::Sqrt(D::Sign | D::Infinity, mode) == quiet_nan);
        assert(D::Sqrt(signaling_nan, mode) == (signaling_nan | (D::Hidden >> 1)));
        assert(D::Eval(F::ReciprocalSqrt, D::Sign | one, 0, mode) == quiet_nan);
        assert(D::Eval(F::ReciprocalSqrt, D::Sign, 0, mode) == (D::Sign | D::Infinity));
    }
    std::mt19937_64 rng(314159);
    for (unsigned i = 0; i < 100000; ++i) {
        const D::Bits a = rng();
        if (!D::Finite(a)) continue;
        const double x = std::bit_cast<double>(a);
        int exponent = 0;
        const double mantissa = std::frexp(x, &exponent);
        assert(Word(D::Eval(F::FrexpExponent, a, 0, 12)) == std::bit_cast<Word>(exponent));
        assert(D::Eval(F::FrexpMantissa, a, 0, 12) == std::bit_cast<D::Bits>(mantissa));
        const int delta = int(rng() % 4401) - 2200;
        assert(D::Eval(F::Ldexp, a, std::bit_cast<Word>(delta), 12) ==
               std::bit_cast<D::Bits>(std::ldexp(x, delta)));
        if (std::abs(x) >= 0.5 && std::abs(x) < 2251799813685248.0)
            assert(D::Eval(F::Fract, a, 0, 12) ==
                   std::bit_cast<D::Bits>(x - std::floor(x)));
    }
}

static void TestDivisionAndModifiers() {
    constexpr Word one = 0x3f800000u, two = 0x40000000u, four = 0x40800000u;
    constexpr Word half = 0x3f000000u;
    assert(Divide(one, two, 12) == half);
    assert(Evaluate(Function::LegacyMul, Sign, Infinity, 12)==0);
    assert(Evaluate(Function::LegacyMul, 0, 0x7fc00001u, 12)==0);
    assert(Evaluate(Function::LegacyMul, two, two, 12)==four);
    assert(Evaluate(Function::LegacyMin, 0x7fc00001u, two, 12)==two);
    assert(Evaluate(Function::LegacyMax, 0x7fc00001u, one, 12)==one);
    assert(!ValidOperands(Function::LegacyMax,one,0x7fc00001u,12));
    assert(ValidTernary(Ternary::LegacyMultiplyAdd,0,Infinity,two,12));
    assert(EvaluateTernary(Ternary::LegacyMultiplyAdd,0,Infinity,two,12)==two);
    assert(EvaluateTernary(Ternary::LegacyMultiplyAdd,two,two,one,12)==0x40a00000u);
    assert(Divide(one | Sign, two, 12) == (half | Sign));
    assert(Divide(one, Sign, 12) == (Infinity | Sign));
    assert(Divide(Sign, one, 12) == Sign);
    assert(Sqrt(four, 12) == two);
    assert(Sqrt(Sign, 12) == Sign);
    assert(Sqrt(Infinity, 12) == Infinity);
    assert(EvalApproximation(Function::ReciprocalSqrt, four, 12) == half);
    assert(EvalApproximation(Function::Reciprocal, Infinity, 12) == 0);
    assert(!ApproximationAdmissible(Function::Sqrt, one | Sign, 12));
    assert(!ApproximationAdmissible(Function::Reciprocal, 0x7fc00000u, 12));
    assert(DivisionScale(one, one, two)->value == one);
    assert(!DivisionScale(one, two, four));
    assert(!DivisionScale(one, 1, one));
    assert(DivisionFixup(half, two | Sign, one) == (half | Sign));
    assert(DivisionFixup(0, Sign, one) == (Infinity | Sign));
    assert(!DivisionFixup(0, 0, 0));
    assert(!DivisionFixup(0, Infinity, Infinity));
    assert(Divide(one, 0x40400000u, 12) == 0x3eaaaaabu);
    assert(Divide(one, 0x40400000u, 13) == 0x3eaaaaabu);
    assert(Divide(one, 0x40400000u, 15) == 0x3eaaaaaau);
    std::mt19937 rng(424242);
    for (unsigned i = 0; i < 250000; ++i) {
        const Word a = rng(), b = rng();
        if (!Finite(a) || !Finite(b)) continue;
        const volatile float x = std::bit_cast<float>(a);
        const volatile float y = std::bit_cast<float>(b);
        if (y != 0.f) {
            const volatile float z = x / y;
            assert(Divide(a,b,12) == std::bit_cast<Word>(static_cast<float>(z)));
        }
        const Word positive = a & ~Sign;
        const float z = std::sqrt(std::bit_cast<float>(positive));
        assert(Sqrt(positive,12) == std::bit_cast<Word>(z));
    }
    namespace D = Shader::Virtual::Float64;
    constexpr D::Bits d_one = 0x3ff0000000000000ull;
    constexpr D::Bits d_two = 0x4000000000000000ull;
    assert(D::ModifyInput(d_one | D::Sign,1) == d_one);
    assert(D::ModifyInput(d_one,2) == (d_one | D::Sign));
    assert(D::ModifyInput(d_one | D::Sign,3) == (d_one | D::Sign));
    assert(D::ModifyOutput(d_one,1,12) == d_two);
    assert(D::ModifyOutput(d_two,3,12) == d_one);
    assert(D::ModifyOutput(d_two,4,12) == d_one);
    assert(D::ModifyOutput(d_one | D::Sign,4,12) == 0);
    assert(!D::ValidModifiers(D::Function::Ldexp,4));
    assert(!D::ValidModifiers(D::Function::FrexpExponent,64));
    assert(D::ValidModifiers(D::Function::Add,127));
}

static void TestSfuCandidate() {
    using F = Function;
    const auto bits = [](float x) { return std::bit_cast<Word>(x); };
    const auto value = [](Word x) { return std::bit_cast<float>(x); };
    const auto run = [&](F f, float x, Word mode=12u) {
        assert(ValidOperands(f,bits(x),0,mode));
        return Evaluate(f,bits(x),0,mode);
    };
    assert(run(F::Exp2,0.f)==bits(1.f));
    assert(run(F::Exp2,-0.f)==bits(1.f));
    assert(run(F::Exp2,128.f)==Infinity);
    assert(run(F::Exp2,-150.f)==0);
    assert(run(F::Exp2,-149.f)==1);
    assert(run(F::Exp2,-149.f,4)==0);
    for (int n=-149;n<=127;++n)
        assert(run(F::Exp2,float(n))==bits(std::ldexp(1.f,n)));
    for (int n=-149;n<=127;++n)
        assert(run(F::Log2,std::ldexp(1.f,n))==bits(float(n)));
    assert(run(F::Log2,0.f)==0xff800000u);
    assert(run(F::Log2,-0.f)==0xff800000u);
    assert(run(F::Log2Clamp,0.f)==0xff7fffffu);
    assert(run(F::Log2Clamp,value(Infinity))==0x7f7fffffu);
    assert(run(F::ReciprocalClamp,0.f)==0x7f7fffffu);
    assert(run(F::ReciprocalClamp,-0.f)==0xff7fffffu);
    assert(run(F::ReciprocalLegacy,0.f)==0);
    assert(run(F::ReciprocalLegacy,-0.f)==Sign);
    assert(run(F::ReciprocalSqrtClamp,0.f)==0x7f7fffffu);
    assert(run(F::ReciprocalSqrtLegacy,-0.f)==0);
    for (float x:{0.125f,0.5f,1.f,2.f,4.f,16.f,128.f}) {
        assert(run(F::ReciprocalClamp,x)==run(F::Reciprocal,x));
        assert(run(F::ReciprocalLegacy,x)==run(F::Reciprocal,x));
        assert(run(F::ReciprocalSqrtClamp,x)==run(F::ReciprocalSqrt,x));
        assert(run(F::ReciprocalSqrtLegacy,x)==run(F::ReciprocalSqrt,x));
    }
    assert(run(F::SinTurns,-0.f)==Sign);
    assert(run(F::CosTurns,-0.f)==bits(1.f));
    for (int i=-256;i<=256;++i) {
        const float x=float(i);
        assert(run(F::SinTurns,x)==0 || run(F::SinTurns,x)==Sign);
        assert(run(F::CosTurns,x)==bits(1.f));
        if(i<256) {
            assert(run(F::SinTurns,x+0.25f)==bits(1.f));
            assert(run(F::CosTurns,x+0.25f)==0);
            assert(run(F::SinTurns,x+0.5f)==0);
            assert(run(F::CosTurns,x+0.5f)==bits(-1.f));
            assert(run(F::SinTurns,x+0.75f)==bits(-1.f));
            assert(run(F::CosTurns,x+0.75f)==0);
        }
    }
    // These accuracy thresholds test the numerical candidate, not the
    // console SFU ROM. Host libm is used only as an independent oracle.
    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> exp_input(-126.f,127.f);
    std::uniform_real_distribution<float> phase_input(-256.f,256.f);
    constexpr double tau=6.283185307179586476925286766559;
    for(unsigned i=0;i<50000;++i) {
        const float x=exp_input(rng);
        const double exp_expected=std::exp2(double(x));
        const double exp_actual=value(run(F::Exp2,x));
        assert(std::abs(exp_actual-exp_expected)<=exp_expected*2e-6);
        const Word log_bits=(rng() & 0x7fffffffu);
        if(log_bits && Finite(log_bits)) {
            const double expected=std::log2(double(value(log_bits)));
            const double actual=value(run(F::Log2,value(log_bits)));
            assert(std::abs(actual-expected)<=std::max(1e-10,std::abs(expected)*2e-6));
        }
        const float phase=phase_input(rng);
        assert(std::abs(double(value(run(F::SinTurns,phase)))-
                        std::sin(double(phase)*tau))<2e-6);
        assert(std::abs(double(value(run(F::CosTurns,phase)))-
                        std::cos(double(phase)*tau))<2e-6);
    }
    for(Word bad:{0x7fc00000u,0xffc00000u}) {
        assert(!ValidOperands(F::Exp2,bad,0,12));
        assert(!ValidOperands(F::Log2,bad,0,12));
        assert(!ValidOperands(F::SinTurns,bad,0,12));
    }
    assert(!ValidOperands(F::Log2,bits(-1.f),0,12));
    assert(!ValidOperands(F::SinTurns,bits(257.f),0,12));
    assert(!ValidOperands(F::Exp2,bits(1.f),0,13));
}

static void TestNormalizedPacking() {
    using F=Function;
    const auto bits=[](float x){return std::bit_cast<Word>(x);};
    assert(PackNormalized16(bits(0.5f),bits(1.f),false)==0xffff8000u);
    assert(PackNormalized16(bits(-1.f),bits(1.f),true)==0x7fff8001u);
    assert(PackNormalized16(bits(-0.5f),bits(0.5f),true)==0x4000c000u);
    assert(PackNormalized16(bits(-2.f),bits(2.f),false)==0xffff0000u);
    assert(PackNormalized16(0xff800000u,Infinity,true)==0x7fff8001u);
    assert(ValidModifiers(F::PackUnorm16,15));
    assert(!ValidModifiers(F::PackUnorm16,16));
    assert(!ValidOperands(F::PackSnorm16,0x7fc00000u,0,12));
    // Exhaust every physical normalized code, including signed extremes.
    for(Word i=0;i<=65535;++i) {
        const float x=float(double(i)/65535.0);
        assert((PackNormalized16(bits(x),0,false)&65535u)==i);
    }
    for(int i=-32767;i<=32767;++i) {
        const float x=float(double(i)/32767.0);
        assert((PackNormalized16(bits(x),0,true)&65535u)==(Word(i)&65535u));
    }
    for(Word selector=0;selector<16;++selector) {
        const Word shift=(selector&3u)*8u,old=0xa1b2c3d4u;
        const auto expected=[&](Word v){return (old&~(255u<<shift))|(v<<shift);};
        assert(PackByte(bits(0.5f),selector,old)==expected(0));
        assert(PackByte(bits(1.5f),selector,old)==expected(2));
        assert(PackByte(bits(2.5f),selector,old)==expected(2));
        assert(PackByte(bits(254.5f),selector,old)==expected(254));
        assert(PackByte(bits(255.5f),selector,old)==expected(255));
        assert(PackByte(bits(-1.f),selector,old)==expected(0));
        assert(PackByte(0x7fc00000u,selector,old)==expected(0));
        assert(PackByte(Infinity,selector,old)==expected(255));
    }
}

int main() {
    TestSfuCandidate();
    TestNormalizedPacking();
    TestDivisionAndModifiers();
    TestBinary64();
    TestExtended32();
    TestExtended64();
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
