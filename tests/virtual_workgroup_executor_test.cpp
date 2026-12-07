// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <cmath>
#include <iostream>
#include "shader_recompiler/virtual_workgroup_executor.h"

using namespace Shader::Virtual;

static constexpr Word FloatBits(float value) {
    return std::bit_cast<Word>(value);
}

static void TestFormattedStoreConversions() {
    const auto unorm8 = FormattedBufferLayout::Decode(1,0);
    const auto snorm16 = FormattedBufferLayout::Decode(2 | (1u << 4),0);
    const auto uint8 = FormattedBufferLayout::Decode(1 | (4u << 4),0);
    const auto sint16 = FormattedBufferLayout::Decode(2 | (5u << 4),0);
    const auto half = FormattedBufferLayout::Decode(2 | (7u << 4),0);
    const auto f32 = FormattedBufferLayout::Decode(4 | (7u << 4),0);
    assert(unorm8 && snorm16 && uint8 && sint16 && half && f32);
    assert(unorm8->Encode(FloatBits(-1.f)) == 0);
    assert(unorm8->Encode(FloatBits(0.f)) == 0);
    assert(unorm8->Encode(FloatBits(0.5f)) == 128);
    assert(unorm8->Encode(FloatBits(1.f)) == 255);
    assert(unorm8->Encode(FloatBits(2.f)) == 255);
    assert(unorm8->Encode(1u) == 0);
    assert(!unorm8->Encode(0x7fc00000u));
    assert(!unorm8->Encode(0x7f800000u));
    assert(snorm16->Encode(FloatBits(-1.f)) == 0x8001u);
    assert(snorm16->Encode(FloatBits(-0.5f)) == 0xc000u);
    assert(snorm16->Encode(FloatBits(0.5f)) == 0x4000u);
    assert(snorm16->Encode(FloatBits(1.f)) == 0x7fffu);
    assert(snorm16->Encode(FloatBits(-2.f)) == 0x8001u);
    assert(uint8->Encode(255) == 255 && !uint8->Encode(256));
    assert(sint16->Encode(32767) == 0x7fffu && !sint16->Encode(32768));
    assert(sint16->Encode(0xffff8000u) == 0x8000u);
    assert(!sint16->Encode(0xffff7fffu));
    assert(half->Encode(FloatBits(1.f)) == 0x3c00u);
    assert(half->Encode(FloatBits(-0.5f)) == 0xb800u);
    assert(half->Encode(0x80000000u) == 0x8000u);
    assert(!half->Encode(FloatBits(100000.f)));
    assert(f32->Encode(0x7fc12345u) == 0x7fc12345u);
    // Every representable UNORM8/SNORM16 component survives a decode/encode.
    for (Word v=0; v<256; ++v) {
        const Word data[]={v};
        assert(unorm8->Encode(unorm8->Read(data,0,0)) == v);
    }
    for (Word v=0; v<65536; ++v) {
        const Word data[]={v};
        const Word expected=v==0x8000u?0x8001u:v;
        assert(snorm16->Encode(snorm16->Read(data,0,0)) == expected);
    }
    const auto layout = FormattedBufferLayout::Decode(10 | (4u << 4),0);
    assert(layout && layout->SupportsStore(4) && !layout->SupportsStore(2));
    const Word identity = 4u | (5u<<3) | (6u<<6) | (7u<<9);
    const auto raw = FormattedBufferLayout::Decode(0,identity | (10u<<15) | (4u<<12));
    assert(raw && raw->SupportsStore(4));
    const auto swapped = FormattedBufferLayout::Decode(0,(identity^1u) | (10u<<15) | (4u<<12));
    assert(swapped && !swapped->SupportsStore(4));
}

static void TestFormattedStoreTransactions() {
    const auto flags = [](Word format, Word number, Word count, bool store, Word addr) {
        return Mask{addr} | (Mask{count-1} << 13) |
               (Mask{format | (number<<4)} << BufferFormatShift) |
               (store ? BufferTransferStore : 0);
    };
    const std::array<Word,4> descriptor{0x1000,4u<<16,65,0};
    std::vector<Word> data(65,0xa5a5a5a5u);
    WorkgroupState group(65,0);
    Word absolute=0;
    for (auto& wave:group.Waves()) {
        for (Word i=0;i<4;++i) wave.SetScalar(i,descriptor[i]);
        for (Word lane=0;lane<Width;++lane) if (wave.valid & LaneBit(lane)) {
            wave.SetVector(0,lane,absolute++);
            wave.SetVector(4,lane,FloatBits(0.5f));
            wave.SetVector(5,lane,FloatBits(1.f));
            wave.SetVector(6,lane,FloatBits(-1.f));
            wave.SetVector(7,lane,FloatBits(0.f));
        }
    }
    const Instruction code[]={
        {Op::FormattedBufferRead,4,0,0,flags(10,0,4,true,BufferAddress::Indexed)},
        {Op::FormattedBufferRead,8,0,0,flags(10,0,4,false,BufferAddress::Indexed)},
        {Op::Halt}
    };
    RawBufferView resource{descriptor,data,0};
    assert(group.Run(code,16,&resource)==Status::Halted);
    assert(std::ranges::all_of(data,[](Word v){return v==0x0000ff80u;}));
    const auto decoded = FormattedBufferLayout::Decode(10,0);
    assert(decoded);
    for(const auto& wave:group.Waves())
        for(Word lane=0;lane<Width;++lane) if(wave.valid&LaneBit(lane)) {
            assert(wave.vgpr[8][lane]==decoded->Read(data,0,0));
            assert(wave.vgpr[9][lane]==FloatBits(1.f));
            assert(wave.vgpr[10][lane]==0 && wave.vgpr[11][lane]==0);
        }

    // Two 16-bit formats may occupy opposite halves of one physical dword.
    const std::array<Word,4> packed_descriptor{0x2000,0,4,0};
    std::array<Word,1> packed_data{0x11223344u};
    RawBufferView packed{packed_descriptor,packed_data,0};
    WorkgroupState pair(2,0);
    auto& w=pair.Waves()[0];
    for(Word i=0;i<4;++i)w.SetScalar(i,packed_descriptor[i]);
    w.SetVector(0,0,0);
    w.SetVector(0,1,2);
    w.SetVector(1,0,0x1234);
    w.SetVector(1,1,0xabcd);
    const Instruction store[]={
        {Op::FormattedBufferRead,1,0,0,flags(2,4,1,true,0)}, {Op::Halt}};
    assert(pair.Run(store,4,&packed)==Status::Halted);
    assert(packed_data[0]==0xabcd1234u);

    // Overlapping packed component stores reject the complete instruction.
    for (Word mode=0; mode<4; ++mode) {
        packed_data[0]=0x11223344u;
        WorkgroupState failed(2,0);
        auto& fw=failed.Waves()[0];
        for(Word i=0;i<4;++i)fw.SetScalar(i,packed_descriptor[i]);
        fw.SetVector(0,0,0);
        fw.SetVector(0,1,mode==0?0u:mode==1?4u:2u);
        fw.SetVector(1,0,3);
        fw.SetVector(1,1,mode==2?65536u:5u);
        packed.read_only=mode==3;
        const auto expected=mode==0?Status::ConflictingWrites:
                            mode==2?Status::InvalidProgram:Status::MemoryFault;
        assert(failed.Run(store,4,&packed)==expected);
        assert(packed_data[0]==0x11223344u && fw.pc==0);
    }
}

static void TestBoundedImageAtomics() {
    for (const auto fn : {AtomicFunction::Inc,AtomicFunction::Dec}) {
        for (const bool returns : {false,true}) {
            for (Word initial : {0u,1u,2u,3u,0xffffffffu}) {
                WorkgroupState group(2,0);
                auto& wave=group.Waves()[0];
                for(Word i=0;i<8;++i)wave.SetScalar(i,i+1);
                for(Word lane=0;lane<2;++lane) {
                    wave.SetVector(0,lane,0);
                    wave.SetVector(1,lane,0);
                    wave.SetVector(2,lane,2);
                }
                std::array<Word,6> data{1,1,initial,0,0,1};
                RawBufferView bindings[]={
                    {{1,2,3,4},data,0,ResourceKind::ImageWriteLow},
                    {{5,6,7,8},data,4,ResourceKind::ImageWriteHigh}
                };
                const Instruction code[]={
                    {Op::ImageAtomic2D,2,0,0,Word(fn)|(returns?16u:0u)},
                    {Op::Halt}};
                assert(group.Run(code,4,std::span{bindings})==Status::Halted);
                const Word intermediate=AtomicValue(fn,initial,2,0);
                assert(data[2]==AtomicValue(fn,intermediate,2,0));
                assert(wave.vgpr[2][0]==(returns?initial:2));
                assert(wave.vgpr[2][1]==(returns?intermediate:2));
            }
        }
    }
}

static void TestUnequalPackedBufferFormats() {
    constexpr Word identity=4u|(5u<<3)|(6u<<6)|(7u<<9);
    for(Word format:{6u,7u,8u,9u}) {
        const Word components=format<=7?3:4;
        for(Word number:{0u,1u,4u,5u,7u}) {
            const auto layout=FormattedBufferLayout::Decode(format|(number<<4),0);
            const bool valid=format<=7?number==7:number!=7;
            assert(bool(layout)==valid);
            if(!layout)continue;
            assert(layout->Bytes()==4&&layout->components==components);
            assert(layout->FieldShift(components)==32);
            assert(layout->SupportsStore(components));
            assert(!layout->SupportsStore(components-1));
            for(Word k=0;k<components;++k) {
                const Word bits=layout->FieldBits(k);
                const Word mask=FormattedBufferLayout::FieldMask(bits);
                const Word shift=layout->FieldShift(k);
                // Exhaust every encoded field independently. Other fields
                // must retain their original bytes during a store.
                for(Word v=0;v<=mask;++v) {
                    std::array<Word,1> storage{0xa5a5a5a5u};
                    layout->Store(storage,0,k,v);
                    assert(storage[0]==((0xa5a5a5a5u&~(mask<<shift))|(v<<shift)));
                    const Word value=layout->Read(storage,0,k);
                    const auto back=layout->Encode(value,k);
                    if(number==7 && (v>>(bits-5))==31u) {
                        assert(!back);
                        continue;
                    }
                    const Word canonical=number==1&&v==(1u<<(bits-1))?v+1:v;
                    assert(back&&*back==canonical);
                }
            }
            auto raw=FormattedBufferLayout::Decode(0,(format<<15)|(number<<12)|identity);
            assert(raw&&raw->packed_format==format);
            const std::array<Word,1> storage{0xd2e341a5u};
            for(Word k=0;k<components;++k)
                assert(raw->Read(storage,0,k)==layout->Read(storage,0,k));
        }
    }
    // Mini-float ties must round directly at the target field precision.
    for(Word bits:{10u,11u}) {
        const Word fraction_bits=bits-5,one=15u<<fraction_bits;
        const float unit=std::ldexp(1.f,-int(fraction_bits));
        assert(FormattedBufferLayout::EncodeUnsignedFloat(FloatBits(1.f+unit/2),bits)==one);
        assert(FormattedBufferLayout::EncodeUnsignedFloat(FloatBits(1.f+1.5f*unit),bits)==one+2);
        assert(FormattedBufferLayout::EncodeUnsignedFloat(FloatBits(0.f),bits)==0);
        assert(FormattedBufferLayout::EncodeUnsignedFloat(FloatBits(-0.f),bits)==0);
        assert(!FormattedBufferLayout::EncodeUnsignedFloat(FloatBits(-1.f),bits));
        assert(!FormattedBufferLayout::EncodeUnsignedFloat(0x7f800000u,bits));
        assert(!FormattedBufferLayout::EncodeUnsignedFloat(FloatBits(65536.f),bits));
    }
}

static void TestFloatAtomicTransactions() {
    const std::array<Word,6> inputs{0xff800000u,FloatBits(-3.f),0x80000000u,
                                   0,FloatBits(3.f),0x7f800000u};
    for(auto fn:{AtomicFunction::MinF,AtomicFunction::MaxF}) {
        for(Word old:inputs)for(Word value:inputs) {
            const auto expected=fn==AtomicFunction::MinF?
                std::min(Float32::OrderedKey(old),Float32::OrderedKey(value)):
                std::max(Float32::OrderedKey(old),Float32::OrderedKey(value));
            const Word result=AtomicValue(fn,old,value,0);
            assert(Float32::OrderedKey(result)==expected);
        }
        for(Word resource_kind=0;resource_kind<3;++resource_kind) {
            for(Word failure=0;failure<4;++failure) {
                WorkgroupState group(64,4);
                auto& wave=group.Waves()[0];
                const Word initial=failure==2?0x7fc00000u:FloatBits(2.f);
                const Word second=failure==1?0x7fc00000u:
                                  failure==3?1u:FloatBits(-3.f);
                assert(group.InitializeLds(0,initial));
                wave.exec=LaneBit(0)|LaneBit(63);
                const std::array<Word,4> descriptor{0x1000,0,4,0};
                std::array<Word,1> buffer{initial};
                std::array<Word,6> image{1,1,initial,0,0,1};
                RawBufferView buffer_view{descriptor,buffer,0};
                RawBufferView image_views[]={
                    {{1,2,3,4},image,0,ResourceKind::ImageWriteLow},
                    {{5,6,7,8},image,4,ResourceKind::ImageWriteHigh}};
                if(resource_kind==2)
                    for(Word r=0;r<8;++r)wave.SetScalar(r,r+1);
                else
                    for(Word r=0;r<4;++r)wave.SetScalar(r,descriptor[r]);
                for(Word lane:{0u,63u}) {
                    wave.SetVector(0,lane,0);
                    wave.SetVector(1,lane,0);
                    wave.SetVector(2,lane,lane==0?FloatBits(1.f):second);
                    wave.SetVector(3,lane,0xdeadbeefu);
                }
                const Instruction operation=resource_kind==0?
                    Instruction{Op::LdsWideAccess,3,0,2,(2u<<17)|(1u<<19)|(Word(fn)<<20)}:
                    resource_kind==1?
                    Instruction{Op::BufferAtomic32,2,0,0,BufferAddress::NoVector|
                                      (Word(fn)<<13)|(1u<<17)}:
                    Instruction{Op::ImageAtomic2D,2,0,0,Word(fn)|16u};
                const Instruction code[]={operation,{Op::Halt}};
                const std::span<RawBufferView> resources=resource_kind==0?
                    std::span<RawBufferView>{}:resource_kind==1?
                    std::span<RawBufferView>{&buffer_view,1}:std::span<RawBufferView>{image_views};
                assert(group.Run(code,4,resources)==
                       (failure?Status::UndefinedInput:Status::Halted));
                const Word actual=resource_kind==0?group.LdsValue(0):
                                  resource_kind==1?buffer[0]:image[2];
                const Word intermediate=AtomicValue(fn,initial,FloatBits(1.f),0);
                assert(actual==(failure?initial:AtomicValue(fn,intermediate,second,0)));
                const Word dst=resource_kind==0?3:2;
                assert(wave.vgpr[dst][0]==(failure?(dst==3?0xdeadbeefu:FloatBits(1.f)):initial));
                assert(wave.vgpr[dst][63]==(failure?(dst==3?0xdeadbeefu:second):intermediate));
            }
        }
    }
}

int main() {
    TestUnequalPackedBufferFormats();
    TestFloatAtomicTransactions();
    TestFormattedStoreConversions();
    TestFormattedStoreTransactions();
    TestBoundedImageAtomics();
    using namespace Shader::Virtual;
    std::size_t checks = 0;
    for (unsigned n = 1; n <= 1024; ++n) {
        WorkgroupState group(n, 4);
        assert(group.InitializeLds(0, 0));
        auto waves = group.Waves();
        const Instruction code[] = {
            {Op::VImm, 0, 0, 0, 0},
            {Op::VImm, 1, 0, 0, 1},
            {Op::LdsAtomicAdd32, 1, 0, 1},
            {Op::Barrier},
            {Op::LdsRead32, 2, 0},
            {Op::Barrier},
            {Op::Halt},
        };
        assert(group.Run(code, waves.size() * 7) == Status::Halted);
        assert(group.BarrierGeneration() == 2);
        std::vector<bool> seen(n);
        for (auto& wave : waves) {
            for (unsigned lane = 0; lane < Width; ++lane) {
                if (!(wave.valid & LaneBit(lane))) {
                    continue;
                }
                assert(wave.vgpr[2][lane] == n);
                const auto old = wave.vgpr[1][lane];
                assert(old < n && !seen[old]);
                seen[old] = true;
                ++checks;
            }
        }
        assert(std::ranges::all_of(seen, [](bool value) { return value; }));
    }
    // A wave with EXEC zero still reaches scalar S_BARRIER.
    WorkgroupState exchange(65, 4);
    exchange.Waves()[1].exec = 0;
    const Instruction barrier[] = {{Op::Barrier}, {Op::Halt}};
    assert(exchange.Run(barrier, 4) == Status::Halted);
    assert(exchange.BarrierGeneration() == 1);

    WorkgroupState mismatch(65, 4);
    mismatch.Waves()[1].pc = 1;
    const Instruction different[] = {{Op::Barrier}, {Op::Barrier}, {Op::Halt}};
    assert(mismatch.Run(different, 2) == Status::BarrierMismatch);
    WorkgroupState early(65, 4);
    early.Waves()[1].pc = 1;
    assert(early.Run(barrier, 3) == Status::Halted);
    assert(early.BarrierGeneration() == 1);
    assert(early.Waves()[1].pc == 1);

    WorkgroupState bad(2, 4);
    auto& wave = bad.Waves()[0];
    wave.SetVector(0, 0, 0);
    wave.SetVector(0, 1, 4);
    wave.SetVector(1, 0, 10);
    wave.SetVector(1, 1, 20);
    const Instruction store[] = {{Op::LdsWrite32, 0, 0, 1}};
    assert(bad.Run(store, 1) == Status::MemoryFault && wave.pc == 0);
    wave.SetVector(0, 1, 0);
    assert(bad.Run(store, 1) == Status::ConflictingWrites && wave.pc == 0);
    const Instruction read[] = {{Op::LdsRead32, 2, 0}};
    assert(bad.Run(read, 1) == Status::UndefinedInput && wave.vector_defined[2] == 0);
    WorkgroupState invalid(0, 4);
    assert(invalid.Run(barrier, 2) == Status::InvalidProgram);
    std::cout << "virtual workgroup lane checks: " << checks << '\n';
}
