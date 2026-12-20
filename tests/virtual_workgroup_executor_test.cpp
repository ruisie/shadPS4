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

static void TestSystemCoherentImageTransactions() {
    constexpr Word system = ImageSystemCoherent;
    const std::array<Word, 8> descriptor{1, 4u << 20, 1, 4u | (5u << 3) |
                                                (6u << 6) | (7u << 9),
                                         0, 0, 0, 0};
    std::array<Word, 6> data{1, 1, 0, 0, 0, 1};
    RawBufferView bindings[] = {
        {std::array<Word, 4>{descriptor[0], descriptor[1], descriptor[2], descriptor[3]}, data,
         0, ResourceKind::ImageWriteLow},
        {std::array<Word, 4>{descriptor[4], descriptor[5], descriptor[6], descriptor[7]}, data,
         4, ResourceKind::ImageWriteHigh},
    };
    WorkgroupState group(1, 0);
    auto& wave = group.Waves()[0];
    for (Word i = 0; i < 8; ++i)
        wave.SetScalar(i, descriptor[i]);
    wave.SetVector(0, 0, 0);
    wave.SetVector(1, 0, 0);
    wave.SetVector(2, 0, 9);
    const Instruction code[] = {
        {Op::ImageStore2D, 2, 0, 0, system | 1u},
        {Op::ImageLoad2D, 4, 0, 0, system | 1u},
        {Op::ImageAtomic2D, 6, 0, 0, system | Word(AtomicFunction::Add) | 16u},
        {Op::Halt},
    };
    assert(group.Run(code, 8, std::span{bindings}) == Status::Halted);
    assert(data[2] == 18u);
    assert(wave.vgpr[4][0] == 9u);
    assert(wave.vgpr[6][0] == 9u);
}

static void TestBufferTfePreservesStatusRegister() {
    const std::array<Word, 4> descriptor{0x1000, 0, 1, 0};
    std::array<Word, 1> data{0x12345678u};
    RawBufferView resource{descriptor, data, 0};
    WorkgroupState group(1, 0);
    auto& wave = group.Waves()[0];
    for (Word i = 0; i < 4; ++i)
        wave.SetScalar(i, descriptor[i]);
    wave.SetVector(4, 0, 0xdeadbeefu);
    wave.SetVector(5, 0, 0xcafebabeu);
    const Instruction code[] = {
        {Op::BufferRead32, 4, 0, 0, BufferAddress::NoVector | BufferTfe}, {Op::Halt}};
    assert(group.Run(code, 4, &resource) == Status::Halted);
    assert(wave.vgpr[4][0] == data[0]);
    assert(wave.vgpr[5][0] == 0xcafebabeu);
    assert((wave.vector_defined[5] & LaneBit(0)) != 0);

    WorkgroupState rejected(1, 0);
    auto& rejected_wave = rejected.Waves()[0];
    for (Word i = 0; i < 4; ++i)
        rejected_wave.SetScalar(i, descriptor[i]);
    rejected_wave.SetVector(4, 0, 0xdeadbeefu);
    const Instruction invalid[] = {
        {Op::BufferWrite32, 4, 0, 0, BufferAddress::NoVector | BufferTfe}};
    assert(rejected.Run(invalid, 1, &resource) == Status::InvalidProgram);
    assert(data[0] == 0x12345678u);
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

static void TestConditionalExchange128() {
    WorkgroupState group(1, 16);
    const std::array<Word, 4> initial{0x11111111u, 0x22222222u, 0x33333333u,
                                      0x44444444u};
    const std::array<Word, 4> replacement{0x800000aau, 0x000000bbu, 0x800000ccu,
                                          0x000000ddu};
    for (Word i = 0; i < initial.size(); ++i)
        assert(group.InitializeLds(i * sizeof(Word), initial[i]));
    auto& wave = group.Waves()[0];
    wave.SetVector(0, 0, 0);
    for (Word i = 0; i < replacement.size(); ++i)
        wave.SetVector(4 + i, 0, replacement[i]);
    const Mask extension = DataShareAtomicExtension(AtomicFunction::ConditionalExchange) |
                           LdsAtomicWide128;
    const Instruction code[] = {
        {Op::LdsWideAccess, 8, 0, 4,
         (1u << 16) | (2u << 17) | (1u << 19) |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << 20) |
             (extension << 32)},
        {Op::Halt},
    };
    assert(group.Run(code, 4) == Status::Halted);
    for (Word i = 0; i < initial.size(); ++i) {
        assert(wave.vgpr[8 + i][0] == initial[i]);
        const Word expected = replacement[i] & 0x80000000u ? replacement[i] : initial[i];
        assert(group.LdsValue(i) == expected);
    }
}

static void TestConditionalExchange128LaneOrderAndAliasing() {
    WorkgroupState group(64, 16);
    const std::array<Word, 4> initial{0x11111111u, 0x22222222u, 0x33333333u,
                                      0x44444444u};
    for (Word i = 0; i < initial.size(); ++i)
        assert(group.InitializeLds(i * sizeof(Word), initial[i]));
    auto& wave = group.Waves()[0];
    wave.exec = LaneBit(31) | LaneBit(32);
    wave.SetVector(0, 31, 0);
    wave.SetVector(0, 32, 0);
    const std::array<Word, 4> lane31{0x80000031u, 0x00000031u, 0x80000033u,
                                    0x00000033u};
    const std::array<Word, 4> lane32{0x80000032u, 0x80000042u, 0x00000032u,
                                    0x80000043u};
    for (Word i = 0; i < lane31.size(); ++i) {
        wave.SetVector(8 + i, 31, lane31[i]);
        wave.SetVector(8 + i, 32, lane32[i]);
    }
    const Mask extension = DataShareAtomicExtension(AtomicFunction::ConditionalExchange) |
                           LdsAtomicWide128;
    const Instruction code[] = {
        {Op::LdsWideAccess, 8, 0, 8,
         (1u << 16) | (2u << 17) | (1u << 19) |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << 20) |
             (extension << 32)},
        {Op::Halt},
    };
    assert(group.Run(code, 4) == Status::Halted);
    const std::array<Word, 4> after_lane31{lane31[0], initial[1], lane31[2], initial[3]};
    const std::array<Word, 4> final{lane32[0], lane32[1], lane31[2], lane32[3]};
    for (Word i = 0; i < initial.size(); ++i) {
        assert(wave.vgpr[8 + i][31] == initial[i]);
        assert(wave.vgpr[8 + i][32] == after_lane31[i]);
        assert(group.LdsValue(i) == final[i]);
    }
}

static void TestConditionalExchange128Preflight() {
    const std::array<Word, 4> initial{0x11111111u, 0x22222222u, 0x33333333u,
                                      0x44444444u};
    const Mask extension = DataShareAtomicExtension(AtomicFunction::ConditionalExchange) |
                           LdsAtomicWide128;
    const Instruction code[] = {
        {Op::LdsWideAccess, 8, 0, 4,
         (1u << 16) | (2u << 17) | (1u << 19) |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << 20) |
             (extension << 32)},
        {Op::Halt},
    };

    WorkgroupState misaligned(64, 16);
    for (Word i = 0; i < initial.size(); ++i)
        assert(misaligned.InitializeLds(i * sizeof(Word), initial[i]));
    auto& bad_address_wave = misaligned.Waves()[0];
    bad_address_wave.exec = LaneBit(0) | LaneBit(32);
    bad_address_wave.SetVector(0, 0, 0);
    bad_address_wave.SetVector(0, 32, 4);
    for (Word i = 0; i < 4; ++i) {
        bad_address_wave.SetVector(4 + i, 0, 0x80000010u + i);
        bad_address_wave.SetVector(4 + i, 32, 0x80000020u + i);
        bad_address_wave.SetVector(8 + i, 0, 0xdead0000u + i);
        bad_address_wave.SetVector(8 + i, 32, 0xdead1000u + i);
    }
    assert(misaligned.Run(code, 4) == Status::MemoryFault);
    assert(bad_address_wave.pc == 0);
    for (Word i = 0; i < initial.size(); ++i) {
        assert(misaligned.LdsValue(i) == initial[i]);
        assert(bad_address_wave.vgpr[8 + i][0] == 0xdead0000u + i);
        assert(bad_address_wave.vgpr[8 + i][32] == 0xdead1000u + i);
    }

    WorkgroupState undefined_old(1, 16);
    for (Word i = 0; i < initial.size(); ++i)
        assert(undefined_old.InitializeLds(i * sizeof(Word), initial[i], i == 3 ? 7u : 15u));
    auto& undefined_wave = undefined_old.Waves()[0];
    undefined_wave.SetVector(0, 0, 0);
    for (Word i = 0; i < 4; ++i) {
        undefined_wave.SetVector(4 + i, 0, 0x80000030u + i);
        undefined_wave.SetVector(8 + i, 0, 0xbeef0000u + i);
    }
    assert(undefined_old.Run(code, 4) == Status::UndefinedInput);
    assert(undefined_wave.pc == 0);
    for (Word i = 0; i < initial.size(); ++i) {
        assert(undefined_old.LdsValue(i) == initial[i]);
        assert(undefined_wave.vgpr[8 + i][0] == 0xbeef0000u + i);
    }
}

static void TestGdsConditionalExchange128() {
    WorkgroupState group(1, 0);
    std::array<Word, 4> gds{0x01010101u, 0x02020202u, 0x03030303u, 0x04040404u};
    RawBufferView binding{{}, gds, 0, ResourceKind::GdsAtomicSnapshot};
    auto& wave = group.Waves()[0];
    wave.m0 = 16;
    wave.m0_defined = true;
    wave.SetVector(0, 0, 0);
    const std::array<Word, 4> replacement{0x80000011u, 0x00000022u, 0x80000033u,
                                          0x00000044u};
    for (Word i = 0; i < replacement.size(); ++i)
        wave.SetVector(4 + i, 0, replacement[i]);
    const Mask extension = GdsWideTransfer | GdsWide128 |
                           DataShareAtomicExtension(AtomicFunction::ConditionalExchange);
    const Instruction code[] = {
        {Op::GdsAccess64, 8, 0, 4,
         GdsWrite | GdsAtomic | GdsReturn |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << GdsFunctionShift) |
             (extension << 32)},
        {Op::Halt},
    };
    std::array resources{binding};
    assert(group.Run(code, 4, resources) == Status::Halted);
    const std::array<Word, 4> expected{replacement[0], gds[1], replacement[2], gds[3]};
    for (Word i = 0; i < expected.size(); ++i) {
        assert(wave.vgpr[8 + i][0] == (i + 1) * 0x01010101u);
        assert(gds[i] == expected[i]);
    }
}

static void TestGdsConditionalExchange128LaneOrderAndPreflight() {
    const std::array<Word, 4> initial{0x11111111u, 0x22222222u, 0x33333333u,
                                      0x44444444u};
    const Mask extension = GdsWideTransfer | GdsWide128 |
                           DataShareAtomicExtension(AtomicFunction::ConditionalExchange);
    const Instruction code[] = {
        {Op::GdsAccess64, 8, 0, 8,
         GdsWrite | GdsAtomic | GdsReturn |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << GdsFunctionShift) |
             (extension << 32)},
        {Op::Halt},
    };

    WorkgroupState ordered(64, 0);
    std::array<Word, 4> gds = initial;
    RawBufferView binding{{}, gds, 0, ResourceKind::GdsAtomicSnapshot};
    auto& wave = ordered.Waves()[0];
    wave.m0 = 16;
    wave.m0_defined = true;
    wave.exec = LaneBit(31) | LaneBit(32);
    wave.SetVector(0, 31, 0);
    wave.SetVector(0, 32, 0);
    const std::array<Word, 4> lane31{0x80000031u, 0x00000031u, 0x80000033u,
                                    0x00000033u};
    const std::array<Word, 4> lane32{0x80000032u, 0x80000042u, 0x00000032u,
                                    0x80000043u};
    for (Word i = 0; i < lane31.size(); ++i) {
        wave.SetVector(8 + i, 31, lane31[i]);
        wave.SetVector(8 + i, 32, lane32[i]);
    }
    std::array resources{binding};
    assert(ordered.Run(code, 4, resources) == Status::Halted);
    const std::array<Word, 4> after_lane31{lane31[0], initial[1], lane31[2], initial[3]};
    const std::array<Word, 4> final{lane32[0], lane32[1], lane31[2], lane32[3]};
    for (Word i = 0; i < initial.size(); ++i) {
        assert(wave.vgpr[8 + i][31] == initial[i]);
        assert(wave.vgpr[8 + i][32] == after_lane31[i]);
        assert(gds[i] == final[i]);
    }

    WorkgroupState invalid(64, 0);
    std::array<Word, 4> unchanged = initial;
    RawBufferView invalid_binding{{}, unchanged, 0, ResourceKind::GdsAtomicSnapshot};
    auto& invalid_wave = invalid.Waves()[0];
    invalid_wave.m0 = 16;
    invalid_wave.m0_defined = true;
    invalid_wave.exec = LaneBit(0) | LaneBit(32);
    invalid_wave.SetVector(0, 0, 0);
    invalid_wave.SetVector(0, 32, 4);
    for (Word i = 0; i < 4; ++i) {
        invalid_wave.SetVector(4 + i, 0, 0x80000010u + i);
        invalid_wave.SetVector(4 + i, 32, 0x80000020u + i);
        invalid_wave.SetVector(8 + i, 0, 0xdead0000u + i);
        invalid_wave.SetVector(8 + i, 32, 0xdead1000u + i);
    }
    std::array invalid_resources{invalid_binding};
    const Instruction invalid_code[] = {
        {Op::GdsAccess64, 8, 0, 4,
         GdsWrite | GdsAtomic | GdsReturn |
             (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << GdsFunctionShift) |
             (extension << 32)},
        {Op::Halt},
    };
    assert(invalid.Run(invalid_code, 4, invalid_resources) == Status::MemoryFault);
    assert(invalid_wave.pc == 0);
    for (Word i = 0; i < initial.size(); ++i) {
        assert(unchanged[i] == initial[i]);
        assert(invalid_wave.vgpr[8 + i][0] == 0xdead0000u + i);
        assert(invalid_wave.vgpr[8 + i][32] == 0xdead1000u + i);
    }
}

static void TestOrderedGdsCountWaveOrderReleaseAndSwap() {
    constexpr Word base = 16;
    constexpr Word size = 32;
    constexpr Word offset = 8;
    constexpr Word word = (base + offset) / sizeof(Word);
    constexpr Word add_flags = GdsWrite | GdsAtomic | GdsReturn |
                               (Word(AtomicFunction::Add) << GdsFunctionShift);
    const auto ordered = [](Word flags, bool release, bool done, bool swap = false) {
        return flags | (Mask{GdsOrderedCount | GdsOrderedControl(release, done, 0, swap)} << 32);
    };
    const Instruction add_code[]{
        {Op::GdsAccess32, 10, 1, 0, ordered(offset | add_flags, true, false)},
        {Op::GdsAccess32, 11, 2, 0, ordered(offset | add_flags, true, false)},
        {Op::GdsAccess32, 12, 3, 0, ordered(offset | add_flags, true, true)},
        {Op::Halt},
    };
    WorkgroupState group(128, 0);
    std::array<Word, 16> gds{};
    gds[word] = 7;
    auto& first = group.Waves()[0];
    auto& second = group.Waves()[1];
    first.exec = LaneBit(31) | LaneBit(32);
    second.exec = LaneBit(0) | LaneBit(31);
    for (auto* wave : {&first, &second}) {
        wave->m0 = (base << 16) | size;
        wave->m0_defined = true;
    }
    for (Word reg = 1; reg <= 3; ++reg) {
        first.SetVector(reg, 31, reg == 1 ? 1u : reg == 2 ? 2u : 4u);
        first.SetVector(reg, 32, 0xdead0000u + reg);
        second.SetVector(reg, 0, reg == 1 ? 100u : reg == 2 ? 200u : 400u);
        second.SetVector(reg, 31, 0xbeef0000u + reg);
    }
    RawBufferView resource{{}, gds, 0, ResourceKind::GdsAtomicSnapshot};
    std::array resources{resource};
    assert(group.Run(add_code, 32, resources) == Status::Halted);
    assert(gds[word] == 714u);
    constexpr std::array first_old{7u, 8u, 10u};
    constexpr std::array second_old{14u, 114u, 314u};
    for (Word operation = 0; operation < 3; ++operation) {
        for (Word lane : {31u, 32u})
            assert(first.vgpr[10 + operation][lane] == first_old[operation]);
        for (Word lane : {0u, 31u})
            assert(second.vgpr[10 + operation][lane] == second_old[operation]);
    }

    WorkgroupState swap_group(64, 0);
    std::array<Word, 16> swap_gds{};
    swap_gds[word] = 0x12345678u;
    auto& swap_wave = swap_group.Waves()[0];
    swap_wave.m0 = (base << 16) | size;
    swap_wave.m0_defined = true;
    swap_wave.exec = LaneBit(5) | LaneBit(6);
    swap_wave.SetVector(1, 5, 0xabcdef01u);
    swap_wave.SetVector(1, 6, 0x11111111u);
    const Word swap_flags = GdsWrite | GdsAtomic | GdsReturn |
                            (Word(AtomicFunction::Swap) << GdsFunctionShift);
    const Instruction swap_code[]{
        {Op::GdsAccess32, 9, 1, 0,
         ordered(offset | swap_flags, true, true, true)},
        {Op::Halt},
    };
    RawBufferView swap_resource{{}, swap_gds, 0, ResourceKind::GdsAtomicSnapshot};
    std::array swap_resources{swap_resource};
    assert(swap_group.Run(swap_code, 8, swap_resources) == Status::Halted);
    assert(swap_gds[word] == 0xabcdef01u);
    assert(swap_wave.vgpr[9][5] == 0x12345678u && swap_wave.vgpr[9][6] == 0x12345678u);

    WorkgroupState empty_group(64, 0);
    std::array<Word, 16> empty_gds{};
    empty_gds[word] = 55;
    auto& empty_wave = empty_group.Waves()[0];
    empty_wave.exec = 0;
    empty_wave.m0 = (base << 16) | size;
    empty_wave.m0_defined = true;
    RawBufferView empty_resource{{}, empty_gds, 0, ResourceKind::GdsAtomicSnapshot};
    std::array empty_resources{empty_resource};
    assert(empty_group.Run(swap_code, 8, empty_resources) == Status::Halted);
    assert(empty_gds[word] == 55 && empty_wave.vector_defined[9] == 0);
}

static void TestPackedImageCodec() {
    constexpr Word identity = 4u | (5u << 3) | (6u << 6) | (7u << 9);
    // Every narrow integer encoding must survive the canonical snapshot.
    // The expected signed extension is derived independently of the codec.
    for (Word format : {1u, 2u, 3u}) {
        const Word bits = format == 1 ? 8u : 16u;
        const Word limit = 1u << bits;
        for (Word number : {4u, 5u}) {
            const Word word1 = (format << 20) | (number << 26);
            const auto transfer = PackedImageTransfer::Describe(word1, identity);
            assert(transfer && transfer->WordCount() == 1 && transfer->FullMask() == 1);
            assert(!PackedImageTransfer::Describe(word1, identity ^ 1u));
            assert(!transfer->Accepts(0, false) && !transfer->Accepts(2, false));
            for (Word raw = 0; raw < limit; ++raw) {
                const Word words[] = {0xbeef0000u | raw};
                const auto canonical = transfer->Store(words);
                assert(canonical);
                const auto unsigned_result = transfer->Load(*canonical, false);
                const auto signed_result = transfer->Load(*canonical, true);
                assert(unsigned_result && signed_result);
                assert((*unsigned_result)[0] == raw);
                const Word expected = raw & (limit / 2) ? raw | ~(limit - 1) : raw;
                assert((*signed_result)[0] == expected);
                for (Word c = 1; c < 4; ++c)
                    assert((*unsigned_result)[c] == 0 && (*signed_result)[c] == 0);
            }
        }
    }

    // Noninteger, unequal fields, raw 32-bit float and multicomponent
    // integer views use physical bytes rather than typed register order.
    struct Case {
        Word format;
        Word number;
        Word bytes;
        std::array<Word, 4> raw;
    };
    const Case cases[] = {
        {1, 0, 1, {0x80, 0, 0, 0}},
        {2, 7, 2, {0xbc00, 0, 0, 0}},
        {5, 7, 4, {0x40003c00, 0, 0, 0}},
        {6, 7, 4, {0, 0, 0, 0}},
        {9, 4, 4, {0xe1f3a507, 0, 0, 0}},
        {10, 0, 4, {0xff807f01, 0, 0, 0}},
        {12, 4, 8, {0x0011ffff, 0xabcd1234, 0, 0}},
        {4, 7, 4, {0x7fc12345, 0, 0, 0}},
        {11, 4, 8, {0xabcdef01, 0x12345678, 0, 0}},
        {14, 7, 16, {0x80000000, 0x3f800000, 0x7f800000, 0x7fc12345}},
    };
    for (const auto& c : cases) {
        const auto transfer = PackedImageTransfer::Describe((c.format << 20) | (c.number << 26),
                                                            identity);
        assert(transfer && transfer->codec.Bytes() == c.bytes);
        const Word n = (c.bytes + 3) / 4;
        assert(transfer->WordCount() == n);
        const auto canonical = transfer->Store(std::span{c.raw}.first(n));
        assert(canonical);
        const auto raw = transfer->Load(*canonical, false);
        assert(raw && *raw == c.raw);
        for (Word mask = 0; mask < 16; ++mask) {
            assert(transfer->Accepts(mask, false) == (mask && !(mask & ~transfer->FullMask())));
            assert(transfer->Accepts(mask, true) == (mask == transfer->FullMask()));
        }
        auto broken = *canonical;
        if (transfer->codec.codec.format.components < 4) {
            broken[3] ^= 1u;
            assert(!transfer->Load(broken, false));
        }
    }

    // Redundant SNORM -1 and nonfinite half cannot be represented by the
    // lossless snapshot. Do not silently modify these physical encodings.
    const auto snorm = PackedImageTransfer::Describe((1u << 20) | (1u << 26), identity);
    const auto half = PackedImageTransfer::Describe((2u << 20) | (7u << 26), identity);
    assert(snorm && half);
    const Word snorm_min[] = {0x80};
    const Word half_inf[] = {0x7c00};
    const Word half_nan[] = {0x7e01};
    assert(!snorm->Store(snorm_min));
    assert(!half->Store(half_inf));
    assert(!half->Store(half_nan));
}

static void TestPackedImageTransactions() {
    using K = ResourceKind;
    constexpr Word identity = 4u | (5u << 3) | (6u << 6) | (7u << 9);
    constexpr Word format = (2u << 20) | (7u << 26);
    const std::array<Word, 8> descriptor{1, format, 1, identity | (9u << 28), 0, 0, 0, 0};
    const auto transfer = PackedImageTransfer::Describe(format, identity);
    assert(transfer);
    const std::array<Word, 4> initial{FloatBits(1.f), 0, 0, FloatBits(1.f)};
    for (bool invalid : {false, true}) {
        for (bool conflict : {false, true}) {
            WorkgroupState group(64, 0);
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(31) | LaneBit(32);
            for (Word k = 0; k < 8; ++k) wave.SetScalar(k, descriptor[k]);
            std::vector<Word> image{2, 1};
            image.insert(image.end(), initial.begin(), initial.end());
            image.insert(image.end(), initial.begin(), initial.end());
            const auto before = image;
            RawBufferView bindings[] = {
                {{descriptor[0], descriptor[1], descriptor[2], descriptor[3]}, image, 0,
                 K::ImageWriteLow},
                {{descriptor[4], descriptor[5], descriptor[6], descriptor[7]}, image, 4,
                 K::ImageWriteHigh},
            };
            for (Word lane : {31u, 32u}) {
                wave.SetVector(0, lane, conflict ? 0u : lane - 31u);
                wave.SetVector(1, lane, 0u);
                wave.SetVector(4, lane, lane == 31 ? 0x4000u :
                                             invalid ? 0x7e01u : 0xbc00u);
                wave.SetVector(8, lane, 0xdeadbeefu);
            }
            const Instruction code[] = {
                {Op::ImageStore2D, 4, 0, 0, ImagePacked | 1u},
                {Op::ImageLoad2D, 8, 0, 0, ImagePacked | ImagePackedSigned | 1u},
                {Op::Halt},
            };
            const auto expected = invalid ? Status::UndefinedInput :
                                  conflict ? Status::ConflictingWrites : Status::Halted;
            assert(group.Run(code, 8, std::span{bindings}) == expected);
            if (expected != Status::Halted) {
                assert(image == before && wave.pc == 0);
                assert(wave.vgpr[8][31] == 0xdeadbeefu && wave.vgpr[8][32] == 0xdeadbeefu);
            } else {
                assert(image[2] == FloatBits(2.f) && image[6] == FloatBits(-1.f));
                assert(wave.vgpr[8][31] == 0x4000u && wave.vgpr[8][32] == 0xffffbc00u);
            }
        }
    }
}

int main() {
    TestPackedImageCodec();
    TestPackedImageTransactions();
    TestUnequalPackedBufferFormats();
    TestFloatAtomicTransactions();
    TestConditionalExchange128();
    TestConditionalExchange128LaneOrderAndAliasing();
    TestConditionalExchange128Preflight();
    TestGdsConditionalExchange128();
    TestGdsConditionalExchange128LaneOrderAndPreflight();
    TestOrderedGdsCountWaveOrderReleaseAndSwap();
    TestFormattedStoreConversions();
    TestFormattedStoreTransactions();
    TestBoundedImageAtomics();
    TestSystemCoherentImageTransactions();
    TestBufferTfePreservesStatusRegister();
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
