// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <utility>
#include "shader_recompiler/virtual_float32.h"

namespace Shader::Virtual::Float64 {
using Word=std::uint32_t;
using Bits=std::uint64_t;
enum class Function : Word {
    Add, Mul, Trunc, Ceil, Floor, RoundEven, Reciprocal, Sqrt, Min, Max,
    Fract, FrexpExponent, FrexpMantissa, Ldexp,
    ReciprocalSqrt, ReciprocalClamp, ReciprocalSqrtClamp,
};
constexpr bool NarrowResult(Function fn) {
    return fn == Function::FrexpExponent;
}
constexpr bool IntegerOperand(Function fn) {
    return fn == Function::Ldexp;
}
constexpr Word EncodeFunction(Function fn) {
    const auto value = static_cast<Word>(fn);
    return (value & 7u) | ((value & 8u) << 6) | ((value & 16u) << 8);
}
constexpr Function DecodeFunction(Bits control) {
    return static_cast<Function>((control & 7u) | ((control >> 6) & 8u) |
                                 ((control >> 8) & 16u));
}
constexpr bool IsBinary(Function fn) {
    return fn <= Function::Mul || fn == Function::Min || fn == Function::Max ||
           IntegerOperand(fn);
}
constexpr Bits Sign=Bits{1}<<63, Hidden=Bits{1}<<52, Fraction=Hidden-1,
               Infinity=Bits{0x7ff}<<52;
constexpr bool Finite(Bits x) { return (x&Infinity)!=Infinity; }
constexpr bool IsInfinity(Bits x) { return (x & ~Sign) == Infinity; }
constexpr bool IsNaN(Bits x) { return !Finite(x) && !IsInfinity(x); }
constexpr bool IsSignalingNaN(Bits x) { return IsNaN(x) && (x & (Bits{1} << 51)) == 0; }
constexpr Bits QuietNaN(Bits x) { return x | (Bits{1} << 51); }
constexpr bool IsZero(Bits x) { return !(x & ~Sign); }
constexpr bool IsSubnormal(Bits x) { return !(x & Infinity) && !IsZero(x); }
constexpr Bits Flush(Bits x,Word mode) {
    return !(mode&4u) && !(x&Infinity) ? x&Sign : x;
}
constexpr Bits FlushOutput(Bits value, Word mode) {
    return !(mode & 8u) && !(value & Infinity) ? value & Sign : value;
}
constexpr Bits Jam(Bits x,unsigned n) {
    if(!n) return x;
    if(n>=64) return Bits{x!=0};
    return (x>>n)|Bits{(x<<(64-n))!=0};
}
constexpr Bits RoundPack(Bits sign,int exp,Bits sig,Word mode) {
    if(exp<1) {sig=Jam(sig,unsigned(1-exp));exp=1;}
    const Word rem=sig&7u, round=mode&3u;
    Bits value=sig>>3;
    const bool up=round==0?(rem>4||(rem==4&&(value&1))):
                  round==1?(!sign&&rem):round==2?(sign&&rem):false;
    value+=Bits{up};
    if(value>=Hidden*2) {value>>=1;++exp;}
    if(exp>=2047) {
        const bool inf=round==0||(round==1&&!sign)||(round==2&&sign);
        return sign|(inf?Infinity:Infinity-1);
    }
    if(exp==1 && value<Hidden)
        return sign|((mode&8u)?value:0);
    return sign|(Bits(exp)<<52)|(value&Fraction);
}
constexpr Bits Add(Bits a,Bits b,Word mode) {
    int ea=int((a>>52)&2047u),eb=int((b>>52)&2047u);
    Bits sa=(a&Fraction)|(ea?Hidden:0),sb=(b&Fraction)|(eb?Hidden:0);
    if(!ea)ea=1;
    if(!eb)eb=1;
    if(ea<eb||(ea==eb&&sa<sb)) {
        std::swap(a,b);std::swap(sa,sb);std::swap(ea,eb);
    }
    sa<<=3;sb=Jam(sb<<3,unsigned(ea-eb));
    Bits sig;
    if(!((a^b)&Sign)) {
        sig=sa+sb;
        if(sig&(Hidden<<4)){sig=Jam(sig,1);++ea;}
    } else {
        sig=sa-sb;
        if(!sig)return (mode&3u)==2?Sign:0;
        while(sig<(Hidden<<3)&&ea>1){sig<<=1;--ea;}
    }
    return RoundPack(a&Sign,ea,sig,mode);
}
// Exact product, four little-endian 32-bit limbs. No __int128 or host FP64.
constexpr std::array<Word,4> Product(Bits a,Bits b) {
    std::array<Word,4> p{};
    for(unsigned i=0;i<2;++i)for(unsigned j=0;j<2;++j) {
        const Bits m=Bits(Word(a>>(32*i)))*Word(b>>(32*j));
        const unsigned k=i+j;
        Bits sum=Bits(p[k])+Word(m);
        p[k]=Word(sum);
        sum=Bits(p[k+1])+Word(m>>32)+(sum>>32);
        p[k+1]=Word(sum);
        for(unsigned n=k+2;n<4;++n) {
            sum=Bits(p[n])+(sum>>32);
            p[n]=Word(sum);
        }
    }
    return p;
}
constexpr Bits Mul(Bits a,Bits b,Word mode,int scale=0) {
    const Bits sign=(a^b)&Sign;
    int ea=int((a>>52)&2047u),eb=int((b>>52)&2047u);
    Bits sa=(a&Fraction)|(ea?Hidden:0),sb=(b&Fraction)|(eb?Hidden:0);
    if(!sa||!sb)return sign;
    if(!ea)ea=1;
    if(!eb)eb=1;
    while(sa<Hidden){sa<<=1;--ea;}
    while(sb<Hidden){sb<<=1;--eb;}
    const auto p=Product(sa,sb);
    const bool high=(p[3]&512u)!=0;
    const unsigned k=high?18:17; // exact product >> 50 or >> 49
    const Word lo=(p[1]>>k)|(p[2]<<(32-k));
    const Word hi=(p[2]>>k)|(p[3]<<(32-k));
    const Bits sig=Bits(lo)|(Bits(hi)<<32)|
                   Bits{p[0]!=0||(p[1]&((1u<<k)-1))!=0};
    return RoundPack(sign,ea+eb-1023+int(high)+scale,sig,mode);
}
constexpr Bits Integral(Function f,Bits x) {
    const Bits sign=x&Sign,mag=x&~Sign;
    if(!mag)return x;
    const int exp=int(mag>>52)-1023;
    if(exp>=52)return x;
    constexpr Bits One=Bits{1023}<<52, Half=Bits{1022}<<52;
    if(exp<0) {
        const bool up=(f==Function::Ceil&&!sign)||(f==Function::Floor&&sign)||
                      (f==Function::RoundEven&&mag>Half);
        return sign|(up?One:0);
    }
    const Bits unit=Bits{1}<<(52-exp),rem=mag&(unit-1),base=mag-rem;
    const bool up=(f==Function::Ceil&&!sign&&rem)||(f==Function::Floor&&sign&&rem)||
                  (f==Function::RoundEven&&(rem>unit/2||(rem==unit/2&&(base&unit))));
    return sign|(base+(up?unit:0));
}
constexpr Bits Divide(Bits a,Bits b,Word mode);
constexpr Bits Sqrt(Bits input, Word mode);
constexpr Bits ReciprocalSqrt(Bits input, Word mode);
constexpr Bits ClampInfinity(Bits value) {
    return IsInfinity(value) ? (value & Sign) | (Infinity - 1) : value;
}
constexpr void Normalize(Bits x, Bits& sig, int& exp);
constexpr Bits Scale(Bits input, Word exponent, Word mode) {
    input = Flush(input, mode);
    if (IsNaN(input))
        return QuietNaN(input);
    if (IsZero(input) || IsInfinity(input))
        return input;
    Bits sig; int exp;
    Normalize(input, sig, exp);
    if (!sig)
        return input & Sign;
    const auto delta = std::bit_cast<std::int32_t>(exponent);
    const int bounded = delta > 4096 ? 4096 : delta < -4096 ? -4096 : delta;
    return RoundPack(input & Sign, exp + bounded, sig << 3, mode);
}
// Modifier fields are independent of the FP64 arithmetic encoding.
constexpr Bits ModifyInput(Bits value, Word modifier) {
    if (modifier & 1u) value &= ~Sign;
    if (modifier & 2u) value ^= Sign;
    return value;
}
constexpr Bits ModifyOutput(Bits value, Word modifier, Word mode) {
    const Word scale = modifier & 3u;
    if (scale && Finite(value))
        value = Scale(value, scale == 1 ? 1u : scale == 2 ? 2u : ~Word{0}, mode);
    if (modifier & 4u) {
        if (value & Sign) return 0;
        constexpr Bits one = Bits{1023} << 52;
        return value > one ? one : value;
    }
    return value;
}

// GCN's trig pre-op returns an exponent-selected 53-bit slice of 2/pi for
// software range reduction. The 112 24-bit chunks cover every selector and
// encoded exponent, without host floating-point or subgroup dependence.
constexpr Bits TrigPreop(Bits input, Word selector, Word mode, Word output = 0) {
    constexpr std::array<Word, 112> chunks{
        0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62, 0x95993C, 0x439041,
        0xFE5163, 0xABDEBB, 0xC561B7, 0x246E3A, 0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C,
        0xFE1DEB, 0x1CB129, 0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C, 0x7026B4, 0x5F7E41,
        0x3991D6, 0x398353, 0x39F49C, 0x845F8B, 0xBDF928, 0x3B1FF8, 0x97FFDE, 0x05980F,
        0xEF2F11, 0x8B5A0A, 0x6D1F6D, 0x367ECF, 0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D,
        0x7527BA, 0xC7EBE5, 0xF17B3D, 0x0739F7, 0x8A5292, 0xEA6BFB, 0x5FB11F, 0x8D5D08,
        0x560330, 0x46FC7B, 0x6BABF0, 0xCFBC20, 0x9AF436, 0x1DA9E3, 0x91615E, 0xE61B08,
        0x659985, 0x5F14A0, 0x68408D, 0xFFD880, 0x4D7327, 0x310606, 0x1556CA, 0x73A8C9,
        0x60E27B, 0xC08C6B, 0x47C419, 0xC367CD, 0xDCE809, 0x2A8359, 0xC4768B, 0x961CA6,
        0xDDAF44, 0xD15719, 0x053EA5, 0xFF0705, 0x3F7E33, 0xE832C2, 0xDE4F98, 0x327DBB,
        0xC33D26, 0xEF6B1E, 0x5EF89F, 0x3A1F35, 0xCAF27F, 0x1D87F1, 0x21907C, 0x7C246A,
        0xFA6ED5, 0x772D30, 0x433B15, 0xC614B5, 0x9D19C3, 0xC2C4AD, 0x414D2C, 0x5D000C,
        0x467D86, 0x2D71E3, 0x9AC69B, 0x006233, 0x7CD2B4, 0x97A7B4, 0xD55537, 0xF63ED7,
        0x1810A3, 0xFC764D, 0x2A9D64, 0xABD770, 0xF87C63, 0x57B07A, 0xE71517, 0x5649C0,
    };
    constexpr unsigned valid_bits = chunks.size() * 24;
    static_assert(valid_bits >= 53u * 31u + (2047u - 1077u) + 53u);
    const unsigned exponent = static_cast<unsigned>((input >> 52) & 0x7ffu);
    const unsigned shift = 53u * (selector & 31u) + (exponent > 1077u ? exponent - 1077u : 0u);
    const unsigned first = shift < valid_bits ? shift : valid_bits;
    Bits significand = 0;
    for (unsigned bit = first; bit < first + 53; ++bit) {
        const Word value = bit < valid_bits ? chunks[bit / 24u] >> (23u - bit % 24u) : 0u;
        significand = (significand << 1) | (value & 1u);
    }
    if (!significand)
        return 0;
    unsigned leading = 0;
    for (Bits value = significand; value > 1; value >>= 1)
        ++leading;
    const int scale = -53 - static_cast<int>(shift) + (exponent >= 1968u ? 128 : 0);
    const int result_exponent = static_cast<int>(leading) + scale;
    Bits result = 0;
    if (result_exponent < -1022) {
        const int adjustment = scale + 1074;
        result = adjustment >= 0 ? (adjustment >= 64 ? 0 : significand << adjustment)
                                 : adjustment > -64 ? significand >> -adjustment : 0;
    } else {
        result = (Bits(result_exponent + 1023) << 52) |
                 ((significand << (52u - leading)) & Fraction);
    }
    return ModifyOutput(result, output, mode);
}
constexpr bool ValidModifiers(Function fn, Word modifiers) {
    if (modifiers > 127u)
        return false;
    if ((!IsBinary(fn) || IntegerOperand(fn)) && (modifiers & 12u))
        return false;
    return !NarrowResult(fn) || !(modifiers & 112u);
}
constexpr Bits Eval(Function f,Bits a,Bits b,Word mode) {
    a=Flush(a,mode);
    if (f == Function::Ldexp)
        return Scale(a, Word(b), mode);
    if (f == Function::FrexpExponent || f == Function::FrexpMantissa) {
        Bits sig; int exp;
        Normalize(a, sig, exp);
        if (f == Function::FrexpExponent)
            return sig ? Word(exp - 1022) : 0u;
        return (a & Sign) | (sig ? (Bits{1022} << 52) | (sig & Fraction) : 0);
    }
    if (f == Function::Fract) {
        if (IsNaN(a)) return QuietNaN(a);
        if (IsInfinity(a)) return Bits{0x7ff8000000000000ull};
        const Bits floor = Integral(Function::Floor, a);
        return floor == a ? 0 : Add(a, floor ^ Sign, mode);
    }
    b=Flush(b,mode);
    if (f >= Function::Trunc && f <= Function::RoundEven)
        return IsNaN(a) ? QuietNaN(a) : Integral(f, a);
    if (f == Function::Add) {
        if (IsSignalingNaN(a)) return QuietNaN(a);
        if (IsSignalingNaN(b)) return QuietNaN(b);
        if (IsNaN(a)) return QuietNaN(a);
        if (IsNaN(b)) return QuietNaN(b);
        if (IsInfinity(a) && IsInfinity(b) && ((a ^ b) & Sign))
            return Bits{0x7ff8000000000000ull};
        if (IsInfinity(a)) return a;
        if (IsInfinity(b)) return b;
        return Add(a, b, mode);
    }
    if (f == Function::Mul) {
        if (IsSignalingNaN(a)) return QuietNaN(a);
        if (IsSignalingNaN(b)) return QuietNaN(b);
        if (IsNaN(a)) return QuietNaN(a);
        if (IsNaN(b)) return QuietNaN(b);
        if ((IsInfinity(a) && IsZero(b)) || (IsInfinity(b) && IsZero(a)))
            return Bits{0x7ff8000000000000ull};
        if (IsInfinity(a) || IsInfinity(b)) return ((a ^ b) & Sign) | Infinity;
        return Mul(a, b, mode);
    }
    if (f == Function::Min || f == Function::Max) {
        const bool minimum = f == Function::Min;
        if (IsZero(a) && IsZero(b))
            return minimum ? a | b : a & b;
        // Sign-flipped magnitude ordering puts all negative values first.
        const Bits ka = (a & Sign) ? ~a : a ^ Sign;
        const Bits kb = (b & Sign) ? ~b : b ^ Sign;
        return (ka < kb) == minimum ? a : b;
    }
    if (f == Function::Reciprocal || f == Function::ReciprocalClamp) {
        const Bits result = IsNaN(a) ? QuietNaN(a) : IsInfinity(a) ? a & Sign :
                            IsZero(a) ? a | Infinity : Divide(Bits{1023} << 52, a, mode);
        return f == Function::ReciprocalClamp ? ClampInfinity(result) : result;
    }
    if (f == Function::ReciprocalSqrt || f == Function::ReciprocalSqrtClamp) {
        const Bits result = ReciprocalSqrt(a, mode);
        return f == Function::ReciprocalSqrtClamp ? ClampInfinity(result) : result;
    }
    if (f == Function::Sqrt) return Sqrt(a, mode);
    return Integral(f,a);
}
// Preserve the exact 106-bit product through alignment and cancellation.
// Bit 126 is the normalized leading bit; bit zero is sticky.
using Wide=std::array<Word,4>;
constexpr bool Zero(const Wide& x) { return !(x[0]|x[1]|x[2]|x[3]); }
constexpr bool Less(const Wide& a,const Wide& b) {
    for(int i=3;i>=0;--i)if(a[i]!=b[i])return a[i]<b[i];
    return false;
}
constexpr Wide Shl(const Wide& a,unsigned shift) {
    Wide result{};
    if(shift>=128)return result;
    const unsigned words=shift/32,bits=shift%32;
    for(unsigned i=words;i<4;++i){
        result[i]=a[i-words]<<bits;
        if(bits&&i>words)result[i]|=a[i-words-1]>>(32-bits);
    }
    return result;
}
constexpr Wide ShrJam(const Wide& a,unsigned shift) {
    if(!shift)return a;
    if(shift>=128)return {Word(!Zero(a)),0,0,0};
    Wide result{};
    const unsigned words=shift/32,bits=shift%32;
    bool sticky=false;
    for(unsigned i=0;i<words;++i)sticky|=a[i]!=0;
    if(bits)sticky|=(a[words]<<(32-bits))!=0;
    for(unsigned i=0;i+words<4;++i){
        result[i]=a[i+words]>>bits;
        if(bits&&i+words+1<4)result[i]|=a[i+words+1]<<(32-bits);
    }
    result[0]|=Word(sticky);
    return result;
}
constexpr Wide AddWide(const Wide& a,const Wide& b) {
    Wide result{};Bits carry=0;
    for(unsigned i=0;i<4;++i){
        const Bits sum=Bits(a[i])+b[i]+carry;
        result[i]=Word(sum);carry=sum>>32;
    }
    return result;
}
constexpr Wide SubWide(const Wide& a,const Wide& b) {
    Wide result{};Bits borrow=0;
    for(unsigned i=0;i<4;++i){
        const Bits rhs=Bits(b[i])+borrow;
        result[i]=Word(Bits(a[i])-rhs);borrow=Bits(a[i])<rhs;
    }
    return result;
}
constexpr void Normalize(Bits x,Bits& sig,int& exp) {
    exp=int((x>>52)&2047u);sig=(x&Fraction)|(exp?Hidden:0);
    if(!exp)exp=1;
    if(sig)while(sig<Hidden){sig<<=1;--exp;}
}
constexpr bool SqrtAdmissible(Bits, Word) {
    // Ordinary shader execution has no exception-trap observer in this
    // virtual ABI. Preserve the IEEE result for every operand instead of
    // failing the complete wave on a negative value or a NaN.
    return true;
}
constexpr Bits Sqrt(Bits input, Word mode) {
    if (!(input & ~Sign) || input == Infinity)
        return input;
    if (IsNaN(input))
        return QuietNaN(input);
    if (input & Sign)
        return Infinity | (Hidden >> 1);

    Bits significand;
    int biased_exponent;
    Normalize(input, significand, biased_exponent);
    const int exponent = biased_exponent - 1023;
    const auto odd = static_cast<unsigned>(exponent) & 1u;
    // Read the 112-bit radicand from its high end, two bits per root bit.
    Bits radicand = significand << (10 + odd);
    Bits remainder = 0;
    Bits root = 0;
    for (unsigned bit = 0; bit < 56; ++bit) {
        remainder = (remainder << 2) | (radicand >> 62);
        radicand <<= 2;
        const Bits trial = (root << 2) | 1;
        root <<= 1;
        if (remainder >= trial) {
            remainder -= trial;
            root |= 1;
        }
    }
    return RoundPack(0, (exponent - static_cast<int>(odd)) / 2 + 1023,
                     root | Bits{remainder != 0}, mode);
}
// Exact integer reciprocal-square-root candidate. The 56-bit fixed-point
// quotient q satisfies q*q*m <= 2^164. Here m is a normalized significand
// (53 or 54 bits), with the exponent made even. Six limbs cover every
// trial product without a host FP64 operation, double rounding, or __int128.
using TripleProduct = std::array<Word, 6>;
constexpr TripleProduct SquareTimes(Bits q, Bits m) {
    const auto square = Product(q, q);
    TripleProduct result{};
    for (unsigned i = 0; i < square.size(); ++i) {
        for (unsigned j = 0; j < 2; ++j) {
            const Bits product = Bits{square[i]} * Word(m >> (j * 32));
            const unsigned k = i + j;
            Bits sum = Bits{result[k]} + Word(product);
            result[k] = Word(sum);
            sum = Bits{result[k + 1]} + Word(product >> 32) + (sum >> 32);
            result[k + 1] = Word(sum);
            for (unsigned n = k + 2; n < result.size(); ++n) {
                sum = Bits{result[n]} + (sum >> 32);
                result[n] = Word(sum);
            }
        }
    }
    return result;
}

// Compare with the exact power of two rather than an approximation to it.
constexpr int CompareReciprocalSqrtTarget(const TripleProduct& value) {
    constexpr TripleProduct target{0, 0, 0, 0, 0, 16};
    for (unsigned i = value.size(); i > 0; --i) {
        if (value[i - 1] != target[i - 1])
            return value[i - 1] < target[i - 1] ? -1 : 1;
    }
    return 0;
}

constexpr Bits ReciprocalSqrt(Bits input, Word mode) {
    input = Flush(input, mode);
    if (IsZero(input))
        return input | Infinity;
    if (IsNaN(input))
        return QuietNaN(input);
    if (input & Sign)
        return Infinity | (Hidden >> 1);
    if (input == Infinity)
        return 0;

    Bits significand;
    int biased_exponent;
    Normalize(input, significand, biased_exponent);
    const int exponent = biased_exponent - 1023;
    const unsigned odd = static_cast<unsigned>(exponent) & 1u;
    const Bits m = significand << odd;
    const int half = (exponent - static_cast<int>(odd)) / 2;
    if (m == Hidden)
        return RoundPack(0, 1023 - half, Hidden << 3, mode);

    // The normalized result is 2/sqrt(m/2^52), strictly between 1 and 2.
    // Choose each bit from most to least significant, preserving the exact
    // remainder information for all four rounding modes.
    Bits q = 0;
    for (int bit = 55; bit >= 0; --bit) {
        const Bits trial = q | (Bits{1} << bit);
        if (CompareReciprocalSqrtTarget(SquareTimes(trial, m)) <= 0)
            q = trial;
    }
    const bool inexact = CompareReciprocalSqrtTarget(SquareTimes(q, m)) != 0;
    return RoundPack(0, 1022 - half, q | Bits{inexact}, mode);
}

constexpr bool Normal(Bits x) {return (x&Infinity)!=0&&Finite(x);}
constexpr int Exponent(Bits x) {return int((x>>52)&2047u);}
// Normalized long division with 53 significand bits and three GRS bits.
constexpr Bits Divide(Bits a,Bits b,Word mode) {
    a=Flush(a,mode);b=Flush(b,mode);
    Bits sa,sb;int ea,eb;
    Normalize(a,sa,ea);Normalize(b,sb,eb);
    const Bits sign=(a^b)&Sign;
    if(!sb)return sign|Infinity; // callers gate division-by-zero exception cases
    if(!sa)return sign;
    int exp=ea-eb+1023;
    if(sa<sb){sa<<=1;--exp;}
    Bits q=0;
    for(unsigned i=0;i<56;++i){
        q<<=1;
        if(sa>=sb){sa-=sb;q|=1;}
        if(i!=55)sa<<=1;
    }
    q|=Bits(sa!=0);
    return RoundPack(sign,exp,q,mode);
}
// RCP is an approximate guest instruction. This is an explicit numerical
// candidate, limited to normal operands and a normal mathematical result.
constexpr bool ReciprocalAdmissible(Bits x) {
    return Normal(x)&&Exponent(x)>=2&&Exponent(x)<=2044;
}
constexpr bool AluAdmissible(Function f, Bits a, Bits b, Word mode) {
    if (f == Function::Ldexp)
        return true;
    if (f == Function::Add || f == Function::Mul ||
        (f >= Function::Trunc && f <= Function::RoundEven))
        return true;
    if (f == Function::Fract)
        return true;
    if ((f == Function::Min || f == Function::Max) && (IsSubnormal(a) || IsSubnormal(b)))
        return false;
    a = Flush(a, mode);
    if (f >= Function::Fract && f <= Function::Ldexp)
        return Finite(a);
    b = Flush(b, mode);
    const bool root = f == Function::Reciprocal || f == Function::ReciprocalClamp ||
                      f == Function::ReciprocalSqrt ||
                      f == Function::ReciprocalSqrtClamp || f == Function::Sqrt;
    if ((IsNaN(a) && !root) || IsNaN(b)) return false;
    switch (f) {
    case Function::Add:
        return !IsInfinity(a) || !IsInfinity(b) || a == b;
    case Function::Mul:
        return !(IsInfinity(a) && IsZero(b)) && !(IsInfinity(b) && IsZero(a));
    case Function::Reciprocal:
        return IsNaN(a) || IsZero(a) || IsInfinity(a) || ReciprocalAdmissible(a);
    case Function::ReciprocalClamp:
        return IsNaN(a) || IsZero(a) || IsInfinity(a) || Normal(a);
    case Function::ReciprocalSqrt:
    case Function::ReciprocalSqrtClamp:
        return SqrtAdmissible(a, mode);
    case Function::Sqrt:
        return SqrtAdmissible(a, mode);
    default:
        return true;
    }
}
enum class DivisionFunction : Word { Scale, Fmas, Fixup };

struct DivisionScaleResult {
    Bits value;
    bool flag;
};

constexpr std::optional<DivisionScaleResult> DivisionScale(Bits input, Bits denominator,
                                                            Bits numerator, Word mode) {
    input = Flush(input, mode);
    denominator = Flush(denominator, mode);
    numerator = Flush(numerator, mode);
    if (!Finite(input))
        return DivisionScaleResult{IsNaN(input) ? QuietNaN(input) : input, false};
    if (!Finite(denominator) || !Finite(numerator) || IsZero(denominator) ||
        IsZero(numerator))
        return DivisionScaleResult{input, false};
    Bits denominator_significand, numerator_significand;
    int d, n;
    Normalize(denominator, denominator_significand, d);
    Normalize(numerator, numerator_significand, n);
    const int delta = n - d;
    int scale = 0;
    if (delta >= 768) {
        scale = input == denominator ? 128 : 0;
    } else if (d >= 2045) {
        scale = input == denominator || delta > -768 ? -128 : 0;
    } else if (delta <= -768) {
        scale = input == numerator ? 128 : 0;
    } else if (n <= 54) {
        scale = 128;
    }
    Bits value = input;
    if (scale) {
        value = Scale(input, Word(scale), mode);
    }
    return DivisionScaleResult{value, scale != 0};
}

constexpr std::optional<Bits> DivisionFixup(Bits quotient, Bits denominator, Bits numerator,
                                             Word mode) {
    quotient = Flush(quotient, mode);
    denominator = Flush(denominator, mode);
    numerator = Flush(numerator, mode);
    const Bits quotient_denominator_sign = (quotient ^ denominator) & Sign;
    const Bits operand_sign = (denominator ^ numerator) & Sign;
    // Preserve the selected guest NaN payload and only set its quiet bit.
    // Host floating-point exception results are not a stable substitute.
    if (IsSignalingNaN(numerator))
        return FlushOutput(QuietNaN(numerator), mode);
    if (IsNaN(denominator))
        return FlushOutput(QuietNaN(denominator), mode);
    if (IsNaN(numerator))
        return FlushOutput(QuietNaN(numerator), mode);
    const bool dz = IsZero(denominator), nz = IsZero(numerator);
    const bool di = IsInfinity(denominator), ni = IsInfinity(numerator);
    if ((dz && nz) || (di && ni))
        return 0xfff8000000000000ull;
    if (dz || ni)
        return (dz ? quotient_denominator_sign : operand_sign) | Infinity;
    if (di || nz)
        return di ? quotient_denominator_sign : operand_sign;
    // DIV_FMAS supplies the rounded magnitude for finite nonzero operands,
    // including subnormals retained by MODE. Repair a NaN candidate with the
    // integer-only divider so every defined finite ratio has a result.
    const Bits result = IsNaN(quotient) ? Divide(numerator, denominator, mode) : quotient;
    return FlushOutput(result, mode);
}
constexpr bool FmaAdmissible(Bits, Bits, Bits, Word) {
    return true;
}
constexpr Bits Fma(Bits a,Bits b,Bits c,Word mode,int scale=0) {
    a=Flush(a,mode);b=Flush(b,mode);c=Flush(c,mode);
    if (IsSignalingNaN(a)) return QuietNaN(a);
    if (IsSignalingNaN(b)) return QuietNaN(b);
    if (IsSignalingNaN(c)) return QuietNaN(c);
    if (IsNaN(a)) return QuietNaN(a);
    if (IsNaN(b)) return QuietNaN(b);
    if (IsNaN(c)) return QuietNaN(c);
    const bool a_infinite = IsInfinity(a), b_infinite = IsInfinity(b);
    if (a_infinite || b_infinite) {
        const Bits product_sign = (a ^ b) & Sign;
        if ((a_infinite && IsZero(b)) || (b_infinite && IsZero(a)) ||
            (IsInfinity(c) && ((c ^ product_sign) & Sign)))
            return Bits{0x7ff8000000000000ull};
        return product_sign | Infinity;
    }
    if (IsInfinity(c)) return c;
    Bits sa,sb,sc;int ea,eb,ec;
    Normalize(a,sa,ea);Normalize(b,sb,eb);Normalize(c,sc,ec);
    Bits sign=(a^b)&Sign,cs=c&Sign;
    if(!sa||!sb)return !sc?Add(sign,c,mode):RoundPack(cs,ec+scale,sc<<3,mode);
    if(!sc)return Mul(a,b,mode,scale);
    Wide p=Product(sa,sb);
    const bool high=(p[3]&512u)!=0;
    int ep=ea+eb-1023+int(high);
    p=Shl(p,high?21:22);
    Wide q=Shl({Word(sc),Word(sc>>32),0,0},74);
    if(ep<ec||(ep==ec&&Less(p,q))){
        std::swap(ep,ec);std::swap(p,q);std::swap(sign,cs);
    }
    q=ShrJam(q,unsigned(ep-ec));
    Wide result;
    if(sign==cs){
        result=AddWide(p,q);
        if(result[3]&0x80000000u){result=ShrJam(result,1);++ep;}
    }else{
        result=SubWide(p,q);
        if(Zero(result))return (mode&3u)==2?Sign:0;
        while(!(result[3]&0x40000000u)){result=Shl(result,1);--ep;}
    }
    const auto sig=ShrJam(result,71);
    return RoundPack(sign,ep+scale,Bits(sig[0])|(Bits(sig[1])<<32),mode);
}

// Width-aware conversion. Use explicit source/destination modes; the finite
// profile never depends on native FP64 arithmetic or an overflowing cast.
enum class Conversion : Word { I32ToF64, U32ToF64, F32ToF64, F64ToI32, F64ToU32, F64ToF32 };
constexpr bool WideSource(Conversion f) { return f>=Conversion::F64ToI32; }
constexpr bool WideResult(Conversion f) { return !WideSource(f); }
constexpr bool ConversionAdmissible(Conversion f, Bits input) {
    if (f == Conversion::F32ToF64 || f == Conversion::F64ToF32)
        return true;
    return !WideSource(f) || Finite(input);
}
constexpr Bits FromInteger(Word input,bool signed_input) {
    const Bits sign=signed_input&&(input>>31)?Sign:0;
    const Word magnitude=sign?0u-input:input;
    if(!magnitude)return 0;
    const unsigned exponent=std::bit_width(magnitude)-1;
    return sign|(Bits(exponent+1023)<<52)|((Bits(magnitude)<<(52-exponent))&Fraction);
}
constexpr Bits FromF32(Word input,Word mode32) {
    input=Float32::FlushInput(input,mode32);
    const Bits sign=Bits(input&Float32::Sign)<<32;
    int exponent=int((input>>23)&255u);
    if (exponent == 255) {
        const Word payload = input & Float32::Fraction;
        return payload ? sign | Infinity | (Bits(payload) << 29) | (Bits{1} << 51)
                       : sign | Infinity;
    }
    Word sig=(input&Float32::Fraction)|(exponent?0x800000u:0u);
    if(!sig)return sign;
    if(!exponent)exponent=1;
    while(sig<0x800000u){sig<<=1;--exponent;}
    return sign|(Bits(exponent+896)<<52)|(Bits(sig&Float32::Fraction)<<29);
}
constexpr Word ToF32(Bits input,Word mode64,Word mode32) {
    input=Flush(input,mode64);
    const Word sign=Word(input>>32)&Float32::Sign;
    if (IsInfinity(input)) return sign | 0x7f800000u;
    if (IsNan(input)) {
        const Word payload = Word((input & Fraction) >> 29) | 0x00400000u;
        return sign | 0x7f800000u | payload;
    }
    int exp=int((input>>52)&2047u);
    Bits sig=(input&Fraction)|(exp?Hidden:0);
    if(!sig)return sign;
    if(!exp)exp=1;
    while(sig<Hidden){sig<<=1;--exp;}
    return Float32::RoundPack(sign,exp-896,Word(Jam(sig,26)),mode32);
}
constexpr Word ToInteger(Bits input,bool signed_result,Word mode64) {
    input=Flush(input,mode64);
    const bool negative=(input&Sign)!=0;
    if(!signed_result&&negative)return 0;
    const int exp=int((input>>52)&2047u)-1023;
    if(exp<0)return 0;
    if(signed_result&&exp>=31)return negative?0x80000000u:0x7fffffffu;
    if(exp>=32)return 0xffffffffu;
    const Word value=Word(((input&Fraction)|Hidden)>>(52-exp));
    return negative?0u-value:value;
}
constexpr Bits Convert(Conversion f,Bits input,Word mode32,Word mode64) {
    switch(f) {
    case Conversion::I32ToF64:return FromInteger(Word(input),true);
    case Conversion::U32ToF64:return FromInteger(Word(input),false);
    case Conversion::F32ToF64:return FromF32(Word(input),mode32);
    case Conversion::F64ToI32:return ToInteger(input,true,mode64);
    case Conversion::F64ToU32:return ToInteger(input,false,mode64);
    case Conversion::F64ToF32:return ToF32(input,mode64,mode32);
    }
    return 0;
}
} // namespace Shader::Virtual::Float64
