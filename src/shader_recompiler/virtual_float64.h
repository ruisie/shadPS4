// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <utility>

namespace Shader::Virtual::Float64 {
using Word=std::uint32_t;
using Bits=std::uint64_t;
enum class Function : Word { Add, Mul, Trunc, Ceil, Floor, RoundEven };
constexpr Bits Sign=Bits{1}<<63, Hidden=Bits{1}<<52, Fraction=Hidden-1,
               Infinity=Bits{0x7ff}<<52;
constexpr bool Finite(Bits x) { return (x&Infinity)!=Infinity; }
constexpr Bits Flush(Bits x,Word mode) {
    return !(mode&4u) && !(x&Infinity) ? x&Sign : x;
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
constexpr Bits Mul(Bits a,Bits b,Word mode) {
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
    return RoundPack(sign,ea+eb-1023+int(high),sig,mode);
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
constexpr Bits Eval(Function f,Bits a,Bits b,Word mode) {
    a=Flush(a,mode);b=Flush(b,mode);
    if(f==Function::Add)return Add(a,b,mode);
    if(f==Function::Mul)return Mul(a,b,mode);
    return Integral(f,a);
}
} // namespace Shader::Virtual::Float64
