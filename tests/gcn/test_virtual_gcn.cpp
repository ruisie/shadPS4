// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <tuple>

#include <gtest/gtest.h>
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/virtual_gcn_compiler.h"
#include "shader_recompiler/virtual_wave_gpu_abi.h"

using namespace Shader::Virtual;

TEST(VirtualGcn, ResolvesIndirectBaseValueRegistersByHardwareStage) {
    using Shader::HwStage;
    using Shader::IndirectUserDataRegister;
    EXPECT_EQ(IndirectUserDataRegister(0x4c, HwStage::Vertex), 0u);
    EXPECT_EQ(IndirectUserDataRegister(0x5b, HwStage::Vertex), 15u);
    EXPECT_FALSE(IndirectUserDataRegister(0, HwStage::Vertex));
    EXPECT_FALSE(IndirectUserDataRegister(0x4b, HwStage::Vertex));
    EXPECT_FALSE(IndirectUserDataRegister(0x5c, HwStage::Vertex));
    EXPECT_EQ(IndirectUserDataRegister(0xd0, HwStage::Export), 4u);
    EXPECT_EQ(IndirectUserDataRegister(0x150, HwStage::Local), 4u);
    EXPECT_FALSE(IndirectUserDataRegister(0x150, HwStage::Compute));
}

TEST(VirtualGcn, DecodesScalarBranchAndVectorMove) {
    const u32 raw[] = {
        0xBE8003FFu, 0xffffffffu, // s_mov_b32 s0, 0xffffffff
        0xBE810381u,              // s_mov_b32 s1, 1
        0x80020100u,              // s_add_u32 s2, s0, s1
        0xBF850001u,              // s_cbranch_scc1 +1
        0xBE820389u,              // s_mov_b32 s2, 9 (skipped)
        0x7E000202u,              // v_mov_b32 v0, s2
        0xBF810000u,              // s_endpgm
    };
    Shader::Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
    Shader::Gcn::GcnDecodeContext decoder;
    std::vector<Shader::Gcn::GcnInst> decoded;
    while (!slice.atEnd()) {
        decoded.push_back(decoder.decodeInstruction(slice));
    }
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
    ASSERT_EQ(program.code.size(), 7u);
    EXPECT_EQ(program.code[3].imm, 5u);
    WaveState wave(64);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 10), Status::Halted);
    EXPECT_TRUE(wave.scc);
    EXPECT_EQ(wave.sgpr[2], 0u);
    EXPECT_EQ(wave.vector_defined[0], ValidMask(64));
    for (unsigned lane = 0; lane < Width; ++lane) {
        EXPECT_EQ(wave.vgpr[0][lane], 0u);
    }
}

TEST(VirtualGcn, VirtualizesFedMoveAsBitPreservingVectorMove) {
    const u32 raw[] = {
        0x7E001202u, // v_mov_fed_b32 v0, v2 (ECC injection is not guest-visible)
        0xBF810000u, // s_endpgm
    };
    Shader::Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
    Shader::Gcn::GcnDecodeContext decoder;
    std::vector<Shader::Gcn::GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    ASSERT_EQ(decoded.size(), 2u);
    EXPECT_EQ(decoded[0].opcode, Shader::Gcn::Opcode::V_MOV_FED_B32);

    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
    ASSERT_EQ(program.code.size(), 2u);
    EXPECT_EQ(program.code[0].op, Op::VMove);

    WaveState wave(64);
    for (Word lane = 0; lane < Width; ++lane)
        wave.SetVector(2, lane, 0x7f800001u + lane);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 4), Status::Halted);
    EXPECT_EQ(wave.vector_defined[0], ValidMask(64));
    for (Word lane = 0; lane < Width; ++lane)
        EXPECT_EQ(wave.vgpr[0][lane], 0x7f800001u + lane);
}

TEST(VirtualGcn, RejectsUnsupportedAndMidInstructionBranches) {
    using namespace Shader::Gcn;
    GcnInst unsupported{};
    unsupported.opcode = Opcode::S_TRAP;
    unsupported.length = 4;
    const auto result = CompileVirtualProgram(std::span{&unsupported, 1});
    EXPECT_EQ(result.status, CompileStatus::UnsupportedOpcode);
    EXPECT_TRUE(result.code.empty());

    GcnInst branch{};
    branch.opcode = Opcode::S_BRANCH;
    branch.length = 4;
    branch.control.sopp.simm = 1;
    GcnInst literal{};
    literal.opcode = Opcode::S_MOV_B32;
    literal.length = 8;
    const GcnInst program[] = {branch, literal};
    const auto invalid = CompileVirtualProgram(program);
    EXPECT_EQ(invalid.status, CompileStatus::InvalidBranch);
    EXPECT_TRUE(invalid.code.empty());
}

TEST(VirtualGcn, SaveExecHandlesAliasingAndScalarScc) {
    WaveState wave(64);
    wave.exec = LaneBit(40) | LaneBit(2);
    wave.SetScalar(4, 0);
    wave.SetScalar(5, 1u << 8);
    const Instruction code[] = {
        {Op::SaveExecAnd, 4, 4},
        {Op::BranchSccZero, 0, 0, 0, 3},
        {Op::RestoreExec, 0, 4},
        {Op::Halt},
    };
    ASSERT_EQ(Step(wave, code), Status::Advanced);
    EXPECT_EQ(wave.exec, LaneBit(40));
    EXPECT_EQ(wave.sgpr[4], 4u);
    EXPECT_EQ(wave.sgpr[5], 1u << 8);
    EXPECT_TRUE(wave.scc);
    EXPECT_EQ(Shader::Virtual::Run(wave, code, 3), Status::Halted);
    EXPECT_EQ(wave.exec, LaneBit(40) | LaneBit(2));

    WaveState masks(64);
    const Instruction vcc[] = {
        {Op::MoveMaskWord, 1, 0, 1, 1},
        {Op::BranchVccNonzero, 0, 0, 0, 3},
        {Op::MoveMaskWord, 0, 0, 1, 0},
        {Op::Halt},
    };
    ASSERT_EQ(Step(masks, vcc), Status::Advanced);
    EXPECT_EQ(Step(masks, vcc), Status::UndefinedInput);
    masks.pc = 2;
    ASSERT_EQ(Step(masks, vcc), Status::Advanced);
    masks.pc = 1;
    EXPECT_EQ(Step(masks, vcc), Status::Advanced);
    EXPECT_EQ(masks.pc, 3u);
}

TEST(VirtualGcn, GeometryMessagesRequireExplicitStage) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xBF900022u, 0xBF900012u, 0xBF900032u, 0xBF900003u, 0xBF810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    EXPECT_FALSE(CompileVirtualProgram(decoded));
    const auto program = CompileVirtualProgram(decoded, {}, false, 0, {}, 4);
    ASSERT_TRUE(program);
    ASSERT_EQ(program.code.size(), 5u);
    for (Word i = 0; i < 3; ++i)
        EXPECT_EQ(program.code[i].op, Op::GeometryEmit);
    EXPECT_EQ(program.code[0].imm, 2u);
    EXPECT_EQ(program.code[1].imm, 1u);
    EXPECT_EQ(program.code[2].imm, 3u);
    EXPECT_EQ(program.code[3].op, Op::Nop);
}

TEST(VirtualGcn, DecodesRawExportWithComponentMask) {
    // exp pos0, v0, off, v2, off done; s_endpgm.
    const u32 raw[] = {0xF80008C5u, 0x00020000u, 0xBF810000u};
    Shader::Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
    Shader::Gcn::GcnDecodeContext decoder;
    std::vector<Shader::Gcn::GcnInst> decoded;
    while (!slice.atEnd()) {
        decoded.push_back(decoder.decodeInstruction(slice));
    }
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status);
    ASSERT_EQ(program.code.size(), 2u);
    EXPECT_EQ(program.code[0].op, Op::Export);
    EXPECT_EQ(program.code[0].dst, 12u);
    EXPECT_EQ(program.code[0].a, 5u);
    WaveState wave(64);
    wave.exec = LaneBit(63);
    wave.SetVector(0, 63, 17);
    wave.SetVector(2, 63, 29);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 4), Status::Halted);
    EXPECT_EQ(wave.export_defined[48], LaneBit(63));
    EXPECT_EQ(wave.export_defined[50], LaneBit(63));
    EXPECT_EQ(wave.export_defined[49], 0u);
    EXPECT_EQ(wave.exports[48][63], 17u);
    EXPECT_EQ(wave.exports[50][63], 29u);
    EXPECT_TRUE(wave.export_done);
    decoded[0].control.exp.compr = 1;
    EXPECT_EQ(CompileVirtualProgram(decoded).status, CompileStatus::UnsupportedOperand);
}

TEST(VirtualGcn, DecodesExplicitPackedFragmentExport) {
    using namespace Shader::Gcn;
    // exp mrt0, v0, v1, off, off compr done.
    const u32 raw[] = {0xF8000C0Fu, 0x00000100u, 0xBF810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    EXPECT_EQ(CompileVirtualProgram(decoded).status, CompileStatus::UnsupportedOperand);
    const auto program = CompileVirtualProgram(decoded, 12, true, 1);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.code[0].op, Op::Export);
    EXPECT_EQ(program.code[0].a, 5u);
    EXPECT_EQ(program.code[0].imm, 0x00010000u);
    WaveState wave(1);
    wave.SetVector(0, 0, 0x38003400u);
    wave.SetVector(1, 0, 0x3c003a00u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 4), Status::Halted);
    EXPECT_EQ(wave.exports[0][0], 0x38003400u);
    EXPECT_EQ(wave.exports[2][0], 0x3c003a00u);
}

TEST(VirtualGcn, DecodesImageLoadAndCompactsDmask) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xF0000500u, 0x00000200u, 0xBF810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.image_mask, 1u);
    EXPECT_EQ(program.code[0].op, Op::ImageLoad2D);
    EXPECT_EQ(program.code[0].imm, 5u);
    WorkgroupState group(1,0);
    auto& wave = group.Waves()[0];
    for (Word i = 0; i < 8; ++i)
        wave.SetScalar(i,i+1);
    wave.SetVector(0,0,1);
    wave.SetVector(1,0,0);
    Word data[] = {2,1,0,0,0,0,10,20,30,40};
    RawBufferView bindings[] = {
        {{1,2,3,4},data,0,ResourceKind::ImageLow},
        {{5,6,7,8},data,4,ResourceKind::ImageHigh}};
    ASSERT_EQ(group.Run(program.code, 4, std::span{bindings}),Status::Halted);
    EXPECT_EQ(wave.vgpr[2][0],10u);
    EXPECT_EQ(wave.vgpr[3][0],30u);
}

TEST(VirtualGcn, DecodesImageAtomicSubtractWithOptionalOldValue) {
    using namespace Shader::Gcn;
    for (const bool returns : {false, true}) {
        const u32 raw[] = {0xf0481100u | (returns ? 0x2000u : 0u), 0x00000200u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode, Opcode::IMAGE_ATOMIC_SUB);
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        EXPECT_EQ(program.write_image_mask, 1u);
        EXPECT_EQ(program.code[0].op, Op::ImageAtomic2D);
        EXPECT_EQ(program.code[0].imm,
                  static_cast<Word>(AtomicFunction::Sub) | (returns ? 16u : 0u));

        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word sgpr = 0; sgpr < 8; ++sgpr)
            wave.SetScalar(sgpr, sgpr + 1);
        wave.SetVector(0, 0, 0);
        wave.SetVector(1, 0, 0);
        wave.SetVector(2, 0, 5);
        Word data[] = {1, 1, 3, 0, 0, 1};
        RawBufferView bindings[] = {
            {{1, 2, 3, 4}, data, 0, ResourceKind::ImageWriteLow},
            {{5, 6, 7, 8}, data, 4, ResourceKind::ImageWriteHigh},
        };
        ASSERT_EQ(group.Run(program.code, 4, std::span{bindings}), Status::Halted);
        EXPECT_EQ(data[2], 0xfffffffeu);
        EXPECT_EQ(wave.vgpr[2][0], returns ? 3u : 5u);
    }
}

TEST(VirtualGcn, DecodesExplicitLevelZeroTextureSample) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xF09C0F00u,0x00400200u,0xBF810000u};
    GcnCodeSlice slice(raw,raw+std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.code[0].op,Op::ImageLoad2D);
    EXPECT_EQ(program.code[0].imm,15u|16u|128u|(8u<<8));
}

TEST(VirtualGcn, DecodesExplicitTextureGradientsBeforeCoordinates) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xF0880F00u, 0x00400800u, 0xBF810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    ASSERT_EQ(decoded[0].opcode, Opcode::IMAGE_SAMPLE_D);
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.code[0].op, Op::ImageLoad2D);
    EXPECT_EQ(program.code[0].imm, 15u | 16u | ImageExplicitGradients | (8u << 8));
    EXPECT_EQ(program.code[0].a, 0u);

    WorkgroupState group(1, 0);
    auto& wave = group.Waves()[0];
    for (Word i = 0; i < 8; ++i)
        wave.SetScalar(i, i + 1);
    wave.SetScalar(8, 0);
    wave.SetScalar(9, 256u << 12);
    wave.SetScalar(10, 1u << 26);
    wave.SetScalar(11, 0);
    // V2 is the vertical X derivative. A full image width per pixel selects mip 1.
    for (Word reg = 0; reg < 6; ++reg)
        wave.SetVector(reg, 0, reg == 2 ? 0xbf800000u : 0);
    Word data[] = {2, 1, 10, 0, 0, 0, 20, 0, 0, 0, 30, 0, 0, 0};
    RawBufferView bindings[] = {
        {{1, 2, 3, 4}, data, 0, ResourceKind::ImageLow},
        {{5, 6, 7, 8}, data, 4, ResourceKind::ImageHigh},
    };
    ASSERT_EQ(group.Run(program.code, 8, std::span{bindings}), Status::Halted);
    EXPECT_EQ(wave.vgpr[8][0], 30u);

    decoded[0].src[0].code = 251;
    EXPECT_FALSE(CompileVirtualProgram(decoded));
    decoded[0].src[0].code = 250;
    EXPECT_TRUE(CompileVirtualProgram(decoded));
    decoded[0].control.mimg.unrm = 1;
    EXPECT_FALSE(CompileVirtualProgram(decoded));
}

TEST(VirtualGcn, DecodesFragmentTextureBiasBeforeCoordinates) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xf0940100u, 0x00400800u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    ASSERT_EQ(decoded[0].opcode, Opcode::IMAGE_SAMPLE_B);
    EXPECT_FALSE(CompileVirtualProgram(decoded));
    const auto program = CompileVirtualProgram(decoded, 12, true);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.code[0].imm, 1u | 16u | 65536u | ImageShaderLodBias | (8u << 8));
    decoded[0].src[0].code = 254;
    EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
    decoded[0].src[0].code = 253;
    EXPECT_TRUE(CompileVirtualProgram(decoded, 12, true));
}

TEST(VirtualGcn, DecodesPackedTexelOffsetBeforeOtherTextureOperands) {
    using namespace Shader::Gcn;
    constexpr std::pair<Word, Word> cases[] = {
        {48, 65536u},
        {50, ImageExplicitGradients},
        {52, 32768u},
        {53, 65536u | ImageShaderLodBias},
        {55, 128u},
    };
    for (const auto& [encoding, flags] : cases) {
        SCOPED_TRACE(encoding);
        const u32 raw[] = {0xf0000100u | (encoding << 18), 0x00400800u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        const auto program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        EXPECT_EQ(program.code[0].op, Op::ImageLoad2D);
        EXPECT_EQ(program.code[0].imm, 1u | 16u | ImageTexelOffset | flags | (8u << 8));
        if (encoding != 55)
            continue;

        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word sgpr = 0; sgpr < 12; ++sgpr)
            wave.SetScalar(sgpr, sgpr < 8 ? sgpr + 1 : 0);
        wave.SetVector(0, 0, 0x00003f01u);
        wave.SetVector(1, 0, 0x3e800000u);
        wave.SetVector(2, 0, 0x3f400000u);
        Word data[] = {2, 2, 10, 0, 0, 0, 20, 0, 0, 0, 30, 0, 0, 0, 40, 0, 0, 0};
        RawBufferView bindings[] = {
            {{1, 2, 3, 4}, data, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, data, 4, ResourceKind::ImageHigh},
        };
        ASSERT_EQ(group.Run(program.code, 4, std::span{bindings}), Status::Halted);
        EXPECT_EQ(wave.vgpr[8][0], 20u);
        decoded[0].src[0].code = 254;
        EXPECT_FALSE(CompileVirtualProgram(decoded));
        decoded[0].src[0].code = 253;
        EXPECT_TRUE(CompileVirtualProgram(decoded));
    }
}

TEST(VirtualGcn, DecodesLevelZeroTextureGather) {
    using namespace Shader::Gcn;
    for (const Word encoding : {71u, 87u}) {
        const bool offset = encoding == 87;
        const u32 raw[] = {0xf0000200u | (encoding << 18), 0x00400000u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode, offset ? Opcode::IMAGE_GATHER4_LZ_O : Opcode::IMAGE_GATHER4_LZ);
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        EXPECT_EQ(program.code[0].imm,
                  2u | 16u | 128u | ImageGather | (offset ? ImageTexelOffset : 0u) | (8u << 8));
        decoded[0].control.mimg.dmask = 3;
        EXPECT_FALSE(CompileVirtualProgram(decoded));
        decoded[0].control.mimg.dmask = 2;
        decoded[0].dst[0].code = 253;
        EXPECT_FALSE(CompileVirtualProgram(decoded));
        decoded[0].dst[0].code = 252;
        EXPECT_TRUE(CompileVirtualProgram(decoded));
    }
}

TEST(VirtualGcn, DecodesSelectedMipTextureGatherForms) {
    using namespace Shader::Gcn;
    struct Case {
        Word opcode;
        Word flags;
        bool depth;
        bool bias;
        bool offset;
        bool explicit_lod;
    };
    constexpr Case cases[] = {
        {64, 65536u, false, false, false, false},
        {68, 32768u, false, false, false, true},
        {69, 65536u | ImageShaderLodBias, false, true, false, false},
        {72, 65536u, true, false, false, false},
        {76, 32768u, true, false, false, true},
        {77, 65536u | ImageShaderLodBias, true, true, false, false},
        {80, 65536u | ImageTexelOffset, false, false, true, false},
        {84, 32768u | ImageTexelOffset, false, false, true, true},
        {85, 65536u | ImageShaderLodBias | ImageTexelOffset, false, true, true, false},
        {88, 65536u | ImageTexelOffset, true, false, true, false},
        {92, 32768u | ImageTexelOffset, true, false, true, true},
        {93, 65536u | ImageShaderLodBias | ImageTexelOffset, true, true, true, false},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.opcode);
        const Word dmask = test.depth ? 1u : 4u;
        const u32 raw[] = {0xf0000000u | (dmask << 8) | (test.opcode << 18),
                           0x00400800u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        auto program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        EXPECT_EQ(program.code[0].op, Op::ImageLoad2D);
        const Word base = dmask | 16u | ImageGather |
                          (test.depth ? ImageDepthCompare : 0u) | (8u << 8);
        EXPECT_EQ(program.code[0].imm, base | test.flags);
        EXPECT_EQ(program.image_mask, 1u);
        EXPECT_EQ(program.write_image_mask, 0u);

        // The uniform compute profile has no implicit quad derivatives.
        // A non-biased gather still has the single-mip fallback.
        auto compute = CompileVirtualProgram(decoded, 12, false);
        if (test.bias) {
            EXPECT_FALSE(compute);
        } else {
            ASSERT_TRUE(compute);
            EXPECT_EQ(compute.code[0].imm, base | (test.flags & ~65536u));
        }
        decoded[0].control.mimg.da = true;
        program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        EXPECT_EQ(program.code[0].imm, base | test.flags | ImageArrayView);
        const Word count = 3u + Word(test.depth) + Word(test.bias) +
                           Word(test.offset) + Word(test.explicit_lod);
        decoded[0].src[0].code = VectorRegisters - count;
        EXPECT_TRUE(CompileVirtualProgram(decoded, 12, true));
        ++decoded[0].src[0].code;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].src[0].code = 0;
        decoded[0].control.mimg.dmask = 3;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].control.mimg.dmask = dmask;
        decoded[0].control.mimg.unrm = true;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
    }
}

TEST(VirtualGcn, DecodesDepthComparisonSampleForms) {
    using namespace Shader::Gcn;
    struct Case {
        Word opcode;
        Word flags;
        Word address_words;
        bool gather;
    };
    constexpr Case cases[] = {
        {40, 65536u, 3, false},
        {42, ImageExplicitGradients, 7, false},
        {44, 32768u, 4, false},
        {45, 65536u | ImageShaderLodBias, 4, false},
        {47, 128u, 3, false},
        {56, 65536u | ImageTexelOffset, 4, false},
        {58, ImageExplicitGradients | ImageTexelOffset, 8, false},
        {60, 32768u | ImageTexelOffset, 5, false},
        {61, 65536u | ImageShaderLodBias | ImageTexelOffset, 5, false},
        {63, 128u | ImageTexelOffset, 4, false},
        {79, 128u | ImageGather, 3, true},
        {95, 128u | ImageGather | ImageTexelOffset, 4, true},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.opcode);
        const u32 raw[] = {0xf0000100u | (test.opcode << 18), 0x00400800u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        auto program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        EXPECT_EQ(program.code[0].op, Op::ImageLoad2D);
        EXPECT_EQ(program.code[0].imm,
                  1u | 16u | ImageDepthCompare | test.flags | (8u << 8));
        EXPECT_EQ(program.code[0].a, 0u);
        EXPECT_EQ(program.code[0].dst, 8u);
        EXPECT_EQ(program.image_mask, 1u);
        EXPECT_EQ(program.write_image_mask, 0u);

        decoded[0].src[0].code = VectorRegisters - test.address_words;
        EXPECT_TRUE(CompileVirtualProgram(decoded, 12, true));
        ++decoded[0].src[0].code;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].src[0].code = 0;
        decoded[0].control.mimg.unrm = true;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].control.mimg.unrm = false;
        decoded[0].control.mimg.da = true;
        program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        EXPECT_TRUE(program.code[0].imm & ImageArrayView);
        decoded[0].src[0].code = VectorRegisters - test.address_words - 1;
        EXPECT_TRUE(CompileVirtualProgram(decoded, 12, true));
        ++decoded[0].src[0].code;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].src[0].code = 0;
        if (test.gather) {
            decoded[0].control.mimg.dmask = 2;
            EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
            decoded[0].control.mimg.dmask = 1;
            decoded[0].dst[0].code = 252;
            EXPECT_TRUE(CompileVirtualProgram(decoded, 12, true));
            decoded[0].dst[0].code = 253;
            EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        } else {
            decoded[0].control.mimg.dmask = 15;
            decoded[0].dst[0].code = 252;
            EXPECT_TRUE(CompileVirtualProgram(decoded, 12, true));
            decoded[0].dst[0].code = 253;
            EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        }
    }
}

TEST(VirtualGcn, DepthSnapshotComparisonDoesNotModifyStorageOnFailure) {
    constexpr Word one = 0x3f800000u;
    constexpr Word half = 0x3f000000u;
    constexpr Word quarter = 0x3e800000u;
    constexpr Word marker = 0xdeadbeefu;
    constexpr Word flags = 1u | 16u | 128u | ImageDepthCompare | (8u << 8);
    const Instruction sample[] = {{Op::ImageLoad2D, 8, 0, 0, flags}, {Op::Halt}};
    const Instruction store[] = {{Op::ImageStore2D, 8, 1, 0, 1u}, {Op::Halt}};
    for (bool malformed : {false, true}) {
        WorkgroupState group(2, 0);
        auto& wave = group.Waves()[0];
        for (Word sgpr = 0; sgpr < 8; ++sgpr)
            wave.SetScalar(sgpr, sgpr + 1);
        wave.SetScalar(8, 2u | (2u << 3) | (1u << 12));
        wave.SetScalar(9, 0);
        wave.SetScalar(10, 0);
        wave.SetScalar(11, 0);
        wave.SetVector(0, 0, quarter);
        wave.SetVector(0, 1, half);
        wave.SetVector(1, 0, quarter);
        wave.SetVector(1, 1, half);
        wave.SetVector(2, 0, half);
        wave.SetVector(2, 1, half);
        wave.SetVector(8, 0, marker);
        wave.SetVector(8, 1, marker);
        std::array<Word, 6> pixels{
            1u | ImageSnapshotDepth, 1u, malformed ? 0x7fc00000u : half, 0, 0, one};
        const auto initial = pixels;
        RawBufferView bindings[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageHigh},
        };
        EXPECT_EQ(group.Run(sample, 8, std::span{bindings}),
                  malformed ? Status::UndefinedInput : Status::Halted);
        EXPECT_EQ(wave.vgpr[8][0], malformed ? marker : one);
        EXPECT_EQ(wave.vgpr[8][1], malformed ? marker : 0u);
        EXPECT_EQ(pixels, initial);

        // Even if a writable binding is forged, the header must prevent
        // the VM from treating a canonical depth image as raw storage.
        WorkgroupState write_group(1, 0);
        auto& write_wave = write_group.Waves()[0];
        for (Word sgpr = 0; sgpr < 8; ++sgpr)
            write_wave.SetScalar(sgpr, sgpr + 1);
        write_wave.SetVector(1, 0, 0);
        write_wave.SetVector(2, 0, 0);
        write_wave.SetVector(8, 0, marker);
        RawBufferView writable[] = {
            {{1, 2, 3, 4}, pixels, 0, ResourceKind::ImageWriteLow},
            {{5, 6, 7, 8}, pixels, 4, ResourceKind::ImageWriteHigh},
        };
        EXPECT_EQ(write_group.Run(store, 8, std::span{writable}), Status::MemoryFault);
        EXPECT_EQ(pixels, initial);
    }
}

TEST(VirtualGcn, DecodesSubwordAndDualLds) {
    using namespace Shader::Gcn;
    // DS op encodings: write_b8, read_i8, write2_b32, read2_b32.
    const u32 raw[] = {0xD8780000u, 0x00000100u, 0xD8E40000u, 0x02000000u,
                       0xD8380100u, 0x00030100u, 0xD8DC0100u, 0x04000000u,
                       0xBF810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
    WorkgroupState group(1, 8);
    auto& wave = group.Waves()[0];
    wave.SetVector(0, 0, 0);
    wave.SetVector(1, 0, 0x80);
    wave.SetVector(3, 0, 123);
    ASSERT_EQ(group.Run(program.code, 16), Status::Halted);
    EXPECT_EQ(wave.vgpr[2][0], 0xffffff80u);
    EXPECT_EQ(wave.vgpr[4][0], 0x80u);
    EXPECT_EQ(wave.vgpr[5][0], 123u);
}

TEST(VirtualGcn, DecodesSpecialRegistersAndFpCompare) {
    using namespace Shader::Gcn;
    // s_mov_b32 m0, 1; s_mov_b32 s0, m0; v_cmp_eq_f32 vcc, v0, v1
    const u32 raw[] = {0xBEFC0381u, 0xBE80037Cu, 0x7C040300u, 0xBF810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded, 12);
    ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
    WaveState wave(1);
    wave.SetVector(0, 0, 0);
    wave.SetVector(1, 0, 0x80000000u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 16), Status::Halted);
    EXPECT_EQ(wave.m0, 1u);
    EXPECT_EQ(wave.sgpr[0], 1u);
    EXPECT_EQ(wave.vcc, 1u);
}

TEST(VirtualGcn, DecodesVectorBitOperations) {
    using namespace Shader::Gcn;
    const u32 raw[] = {
        0x7E027100u, // v_bfrev_b32 v1, v0
        0x7E047300u, // v_ffbh_u32 v2, v0
        0x7E067700u, // v_ffbh_i32 v3, v0
        0x44080300u, // v_bcnt_u32_b32 v4, v0, v1
        0xBF810000u,
    };
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
    WaveState wave(1);
    wave.SetVector(0, 0, 0x80000000u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 5), Status::Halted);
    EXPECT_EQ(wave.vgpr[1][0], 1u);
    EXPECT_EQ(wave.vgpr[2][0], 0u);
    EXPECT_EQ(wave.vgpr[3][0], 1u);
    EXPECT_EQ(wave.vgpr[4][0], 2u);
}

TEST(VirtualGcn, DecodesWaveLaneCountsAndProducts) {
    using namespace Shader::Gcn;
    const u32 raw[] = {
        0x460202C1u, // v_mbcnt_lo_u32_b32 v1, -1, v1
        0x480402C1u, // v_mbcnt_hi_u32_b32 v2, -1, v1
        0x12060100u, // v_mul_i32_i24 v3, v0, v0
        0x16080100u, // v_mul_u32_u24 v4, v0, v0
        0xBF810000u,
    };
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
    WaveState wave(64);
    for (unsigned lane = 0; lane < Width; ++lane) {
        wave.SetVector(0, lane, 0xffffffu);
        wave.SetVector(1, lane, 0u);
    }
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 5), Status::Halted);
    for (unsigned lane = 0; lane < Width; ++lane) {
        EXPECT_EQ(wave.vgpr[2][lane], lane);
        EXPECT_EQ(wave.vgpr[3][lane], 1u);
        EXPECT_EQ(wave.vgpr[4][lane], 0xfe000001u);
    }
}

TEST(VirtualGcn, DecodesSwizzleAndScalarBufferLoad) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xD8D4801Bu, 0x01000000u,
                       0xC2440102u, 0xBF810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
    EXPECT_EQ(program.code[0].op, Op::Swizzle);
    EXPECT_EQ(program.code[1].op, Op::ScalarBufferRead);
}

TEST(VirtualGcn, DecodesRawIndexedBufferLoadStore) {
    // buffer_load_dword v1, v0, s[0:3], 0 idxen
    // buffer_store_dword v1, v0, s[0:3], 0 idxen
    const u32 raw[] = {0xE0302000u, 0x80000100u, 0xE0702000u, 0x80000100u,
                       0xBF810000u};
    Shader::Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
    Shader::Gcn::GcnDecodeContext decoder;
    std::vector<Shader::Gcn::GcnInst> decoded;
    while (!slice.atEnd()) decoded.push_back(decoder.decodeInstruction(slice));
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program) << static_cast<int>(program.status);
    ASSERT_EQ(program.code.size(), 3u);
    ASSERT_TRUE(program.raw_buffer_sgpr);
    EXPECT_EQ(*program.raw_buffer_sgpr, 0u);
    EXPECT_TRUE(program.writes_buffer);
    EXPECT_EQ(program.code[0].op, Op::BufferRead32);
    EXPECT_EQ(program.code[1].op, Op::BufferWrite32);
    EXPECT_EQ(program.code[0].imm, 4096u);
}

TEST(VirtualGcn, GeometryCopyPreservesHighestParameterExportTarget) {
    using namespace Shader::Gcn;
    // buffer_load_dword v1 with byte offset 8, exp param31.x v1, s_endpgm.
    const u32 raw[] = {0xe0302008u, 0x80000100u, 0xf8000bf1u, 1u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd()) {
        decoded.push_back(decoder.decodeInstruction(slice));
    }
    auto attributes = ParseVirtualGeometryCopy(decoded);
    ASSERT_TRUE(attributes);
    ASSERT_EQ(attributes->size(), 1u);
    EXPECT_EQ(attributes->front().byte_offset, 8u);
    EXPECT_EQ(attributes->front().target, 63u);
    EXPECT_EQ(attributes->front().component, 0u);
}

TEST(VirtualGcn, GeometryCopyAdmitsSpecialPositionExports) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xe0302008u, 0x80000100u, 0xf8000bf1u, 1u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice),
                       decoder.decodeInstruction(slice)};
    for (const Word target : {13u, 14u, 15u}) {
        auto copy = decoded;
        copy[1].control.exp.target = target;
        const auto attributes = ParseVirtualGeometryCopy(copy);
        ASSERT_TRUE(attributes) << target;
        ASSERT_EQ(attributes->size(), 1u);
        EXPECT_EQ(attributes->front().target, target);
        EXPECT_EQ(attributes->front().component, 0u);
    }
}

TEST(VirtualGcn, LowersBitfieldExtractAndSad) {
    using namespace Shader::Gcn;
    using F = OperandField;
    const Opcode opcodes[] = {Opcode::S_BFE_U32, Opcode::S_BFE_I32, Opcode::V_BFE_U32,
                              Opcode::V_BFE_I32, Opcode::V_SAD_U32};
    std::array<GcnInst, 6> source{};
    for (unsigned i = 0; i < 5; ++i) {
        auto& inst = source[i];
        inst.opcode = opcodes[i];
        inst.length = i < 2 ? 4 : 8;
        inst.dst[0].field = i < 2 ? F::ScalarGPR : F::VectorGPR;
        inst.dst[0].code = i;
        inst.src[0].field = i < 2 ? F::ScalarGPR : F::VectorGPR;
        inst.src[0].code = 10;
        inst.src[1].field = F::LiteralConst;
        inst.src[1].code = i < 2 ? (31u | (32u << 16)) : 31u;
        inst.src[2].field = F::LiteralConst;
        inst.src[2].code = 31;
    }
    source[5].opcode = Opcode::S_ENDPGM;
    source[5].length = 4;
    const auto program = CompileVirtualProgram(source);
    ASSERT_TRUE(program);
    ASSERT_EQ(program.code.size(), source.size());
    WaveState wave(64);
    wave.SetScalar(10, 0x80000000u);
    for (Word lane = 0; lane < Width; ++lane)
        wave.SetVector(10, lane, 0x80000000u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 10), Status::Halted);
    EXPECT_EQ(wave.sgpr[0], 1u);
    EXPECT_EQ(wave.sgpr[1], 0xffffffffu);
    for (Word lane = 0; lane < Width; ++lane) {
        EXPECT_EQ(wave.vgpr[2][lane], 1u);
        EXPECT_EQ(wave.vgpr[3][lane], 0xffffffffu);
        EXPECT_EQ(wave.vgpr[4][lane], 0x80000000u);
    }
}

TEST(VirtualGcn, ScalarSignExtensionPreservesConditionFlagAndIgnoresExec) {
    using namespace Shader::Gcn;
    for (const auto& [opcode, expected] :
         {std::pair{25u, 0xffffff80u}, std::pair{26u, 0xffff8080u}}) {
        const u32 raw[] = {0xbe800000u | (opcode << 8), 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        for (const bool scc : {false, true}) {
            WorkgroupState group(1, 0);
            auto& wave = group.Waves()[0];
            wave.exec = 0;
            wave.scc = scc;
            wave.scc_defined = true;
            wave.SetScalar(0, 0x12348080u);
            ASSERT_EQ(group.Run(program.code, 4), Status::Halted);
            EXPECT_EQ(wave.sgpr[0], expected);
            EXPECT_EQ(wave.scc, scc);
            EXPECT_TRUE(wave.scc_defined);
        }
    }
}

TEST(VirtualGcn, ScalarAbsoluteAndBitSetInstructionsWithEmptyExec) {
    using namespace Shader::Gcn;
    struct Case { u32 raw; Opcode opcode; Word a, b, expected; bool scc; };
    const Case cases[] = {
        {0xbe803400u, Opcode::S_ABS_I32, 0x80000000u, 0, 0x80000000u, true},
        {0xbe803400u, Opcode::S_ABS_I32, 0, 0, 0, false},
        {0x96000100u, Opcode::S_ABSDIFF_I32, 1, 4, 3, true},
        {0x96000100u, Opcode::S_ABSDIFF_I32, 4, 4, 0, false},
        {0xbe801b01u, Opcode::S_BITSET0_B32, 0xffffffffu, 63, 0x7fffffffu, true},
        {0xbe801d01u, Opcode::S_BITSET1_B32, 0, 63, 0x80000000u, true},
    };
    for (const auto& c : cases) {
        const u32 raw[] = {c.raw,0xbf810000u};
        GcnCodeSlice slice(raw,raw+std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode,c.opcode);
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        WorkgroupState group(1,0);
        auto& wave = group.Waves()[0];
        wave.exec = 0;
        wave.scc = wave.scc_defined = true;
        wave.SetScalar(0,c.a);
        wave.SetScalar(1,c.b);
        ASSERT_EQ(group.Run(program.code,4),Status::Halted);
        EXPECT_EQ(wave.sgpr[0],c.expected);
        EXPECT_TRUE(wave.scc_defined);
        EXPECT_EQ(wave.scc,c.scc);
    }
}

TEST(VirtualGcn, SignedScansImmediateMultiplyAndPairBitUpdates) {
    using namespace Shader::Gcn;
    struct Case { u32 raw; Opcode opcode; Word lo, hi, index, result_lo, result_hi; };
    const Case cases[] = {
        {0xb800fffeu, Opcode::S_MULK_I32, 7u, 0u, 0u, 0xfffffff2u, 0u},
        {0xbe801700u, Opcode::S_FLBIT_I32, 0xfffffffeu, 0u, 0u, 31u, 0u},
        {0xbe801800u, Opcode::S_FLBIT_I32_I64, 0xfffffffeu, 0xffffffffu, 0u, 63u, 0xffffffffu},
        {0xbe801c02u, Opcode::S_BITSET0_B64, 0xffffffffu, 0xffffffffu, 63u, 0xffffffffu, 0x7fffffffu},
        {0xbe801e02u, Opcode::S_BITSET1_B64, 0u, 0u, 96u, 0u, 1u},
    };
    for (const auto& c : cases) {
        const u32 raw[] = {c.raw, 0xbf810000u};
        GcnCodeSlice slice(raw, raw+std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode,c.opcode);
        const auto program=CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        for (bool scc : {false,true}) {
            WaveState wave(64);
            wave.exec=0;
            wave.scc=scc;
            wave.scc_defined=true;
            wave.SetScalar(0,c.lo);
            wave.SetScalar(1,c.hi);
            wave.SetScalar(2,c.index);
            ASSERT_EQ(Shader::Virtual::Run(wave,program.code,4),Status::Halted);
            EXPECT_EQ(wave.sgpr[0],c.result_lo);
            EXPECT_EQ(wave.sgpr[1],c.result_hi);
            EXPECT_TRUE(wave.scc_defined);
            EXPECT_EQ(wave.scc,scc);
            EXPECT_EQ(wave.exec,0u);
        }
    }
}

TEST(VirtualGcn, Binary64ComparePredicatesAndExec) {
    using namespace Shader::Gcn;
    // v_cmp[_x]_*_f64 vcc, v[0:1], v[2:3]
    for (Word predicate=0;predicate<32;++predicate) {
        const u32 raw[]={0x7c000500u | ((32u+predicate)<<17),0xbf810000u};
        GcnCodeSlice slice(raw,raw+std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        EXPECT_EQ(static_cast<Word>(decoded[0].opcode),
                  static_cast<Word>(Opcode::V_CMP_F_F64)+predicate);
        EXPECT_FALSE(CompileVirtualProgram(decoded));
        for (Word mode : {0u,12u}) {
            const auto program=CompileVirtualProgram(decoded,12,false,0,{},{},{},{},mode);
            ASSERT_TRUE(program);
            WaveState wave(64);
            wave.exec=LaneBit(0)|LaneBit(31)|LaneBit(32)|LaneBit(63);
            const auto active=wave.exec;
            const auto pair=[&](Word reg,Word lane,Mask bits) {
                wave.SetVector(reg,lane,static_cast<Word>(bits));
                wave.SetVector(reg+1,lane,static_cast<Word>(bits>>32));
            };
            pair(0,0,0x8000000000000000ull); pair(2,0,0);
            pair(0,31,0xfff0000000000000ull); pair(2,31,0xbff0000000000000ull);
            pair(0,32,0x7ff8000000000001ull); pair(2,32,0x3ff0000000000000ull);
            pair(0,63,1); pair(2,63,0);
            Mask expected=0;
            if(predicate&2u) expected|=LaneBit(0);
            if(predicate&1u) expected|=LaneBit(31);
            if(predicate&8u) expected|=LaneBit(32);
            if(predicate&(mode&4u?4u:2u)) expected|=LaneBit(63);
            ASSERT_EQ(Shader::Virtual::Run(wave,program.code,4),Status::Halted);
            EXPECT_EQ(wave.vcc,expected);
            EXPECT_EQ(wave.exec,(predicate&16u)?expected:active);
        }
    }
}

TEST(VirtualGcn, DecodesBinary64ArithmeticAndIntegralRounding) {
    using namespace Shader::Gcn;
    struct Case { Opcode opcode; u32 encoding; bool binary; Mask a,b,expected; };
    const Case cases[]={
        {Opcode::V_ADD_F64,356,true,0x3ff0000000000000ull,0x4000000000000000ull,0x4008000000000000ull},
        {Opcode::V_MUL_F64,357,true,0x3ff8000000000000ull,0x4000000000000000ull,0x4008000000000000ull},
        {Opcode::V_TRUNC_F64,23,false,0xbff8000000000000ull,0,0xbff0000000000000ull},
        {Opcode::V_CEIL_F64,24,false,0xbff8000000000000ull,0,0xbff0000000000000ull},
        {Opcode::V_FLOOR_F64,26,false,0xbff8000000000000ull,0,0xc000000000000000ull},
        {Opcode::V_RNDNE_F64,25,false,0x4004000000000000ull,0,0x4000000000000000ull},
    };
    for(const auto& c:cases) {
        const u32 raw[]={c.binary?(0xd0000000u|(c.encoding<<17)):
                            (0x7e000100u|(c.encoding<<9)),
                          c.binary?0x00020500u:0xbf810000u,0xbf810000u};
        GcnCodeSlice slice(raw,raw+(c.binary?3:2));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode,c.opcode);
        const auto program=CompileVirtualProgram(decoded,12,false,0,{},{},{},{},12);
        ASSERT_TRUE(program);
        WaveState wave(64);
        wave.exec=LaneBit(32)|LaneBit(63);
        for(Word lane:{32u,63u}) {
            wave.SetVector(0,lane,static_cast<Word>(c.a));
            wave.SetVector(1,lane,static_cast<Word>(c.a>>32));
            wave.SetVector(2,lane,static_cast<Word>(c.b));
            wave.SetVector(3,lane,static_cast<Word>(c.b>>32));
        }
        ASSERT_EQ(Shader::Virtual::Run(wave,program.code,4),Status::Halted);
        for(Word lane:{32u,63u})
            EXPECT_EQ(Mask{wave.vgpr[0][lane]}|(Mask{wave.vgpr[1][lane]}<<32),c.expected);
    }
}

TEST(VirtualGcn, DecodesBinary64Conversions) {
    using namespace Shader::Gcn;
    struct Case {Opcode opcode;Word raw;Mask input,expected;bool wide;};
    const Case cases[]={
        {Opcode::V_CVT_F64_I32,4u,0x80000000u,0xc1e0000000000000ull,true},
        {Opcode::V_CVT_F64_U32,22u,0xffffffffu,0x41efffffffe00000ull,true},
        {Opcode::V_CVT_F64_F32,16u,0x3fc00000u,0x3ff8000000000000ull,true},
        {Opcode::V_CVT_I32_F64,3u,0xbff8000000000000ull,0xffffffffu,false},
        {Opcode::V_CVT_U32_F64,21u,0x400e000000000000ull,3u,false},
        {Opcode::V_CVT_F32_F64,15u,0x3ff8000000000000ull,0x3fc00000u,false},
    };
    for(const auto& c:cases){
        const u32 raw[]={0x7e000100u|(c.raw<<9),0xbf810000u};
        GcnCodeSlice slice(raw,raw+std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode,c.opcode);
        const auto program=CompileVirtualProgram(decoded,12,false,0,{},{},{},{},12);
        ASSERT_TRUE(program);
        WaveState wave(64);
        wave.exec=LaneBit(63);
        wave.SetVector(0,63,Word(c.input));
        wave.SetVector(1,63,Word(c.input>>32));
        ASSERT_EQ(Shader::Virtual::Run(wave,program.code,4),Status::Halted);
        EXPECT_EQ(wave.vgpr[0][63],Word(c.expected));
        if(c.wide)EXPECT_EQ(wave.vgpr[1][63],Word(c.expected>>32));
        else EXPECT_EQ(wave.vgpr[1][63],Word(c.input>>32));
    }
}
TEST(VirtualGcn, DecodesDppAndSdwaWithoutLosingModifierBits) {
    using namespace Shader::Gcn;
    const auto decode=[](std::span<const u32> raw){
        GcnCodeSlice slice(raw.data(),raw.data()+raw.size());
        GcnDecodeContext decoder;
        return std::array{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
    };
    // v_mov_b32 v0,v0 wave_shr:1, all rows/banks; raw BC=0.
    const auto dpp=decode(std::array{0x7e0002fau,0xff013800u,0xbf810000u});
    ASSERT_EQ(dpp[0].opcode,Opcode::V_MOV_B32);
    ASSERT_TRUE(dpp[0].src[0].dpp);
    EXPECT_EQ(dpp[0].src[0].dpp->raw_control,0x138u);
    EXPECT_EQ(dpp[0].length,8u);
    const auto dpp_program=CompileVirtualProgram(dpp);
    ASSERT_TRUE(dpp_program);
    WaveState wave(64);
    for(Word lane=0;lane<64;++lane)wave.SetVector(0,lane,lane+100);
    ASSERT_EQ(Shader::Virtual::Run(wave,dpp_program.code,4),Status::Halted);
    EXPECT_EQ(wave.vgpr[0][0],100u);
    EXPECT_EQ(wave.vgpr[0][31],130u);
    EXPECT_EQ(wave.vgpr[0][32],131u);
    EXPECT_EQ(wave.vgpr[0][63],162u);
    const auto rejected=decode(std::array{0x7e0002fau,0xff014400u,0xbf810000u});
    EXPECT_FALSE(CompileVirtualProgram(rejected));

    // v_mov_b32 v0,v1, byte2 -> byte1, preserve unselected destination.
    const auto sdwa=decode(std::array{0x7e0002f9u,0x06021101u,0xbf810000u});
    ASSERT_EQ(sdwa[0].opcode,Opcode::V_MOV_B32);
    EXPECT_TRUE(sdwa[0].src[0].sdwa);
    EXPECT_EQ(sdwa[0].src[0].sdwa_sel,SdwaSelector::Byte2);
    EXPECT_EQ(sdwa[0].dst[0].sdwa_sel,SdwaSelector::Byte1);
    EXPECT_EQ(sdwa[0].dst[0].sdwa_dst,SdwaDstUnused::Preserve);
    const auto sdwa_program=CompileVirtualProgram(sdwa);
    ASSERT_TRUE(sdwa_program);
    WaveState subword(64);
    subword.exec=LaneBit(32);
    subword.SetVector(0,32,0xdeadbeefu);
    subword.SetVector(1,32,0x12345678u);
    ASSERT_EQ(Shader::Virtual::Run(subword,sdwa_program.code,4),Status::Halted);
    EXPECT_EQ(subword.vgpr[0][32],0xdead34efu);
    WaveState undefined(64);
    undefined.exec=LaneBit(32);
    undefined.SetVector(1,32,0x12345678u);
    EXPECT_EQ(Shader::Virtual::Run(undefined,sdwa_program.code,4),Status::UndefinedInput);
    EXPECT_EQ(undefined.vector_defined[0],0u);
}

TEST(VirtualGcn, DecodesRelativeMovesWithBoundedM0) {
    using namespace Shader::Gcn;
    const u32 raw[] = {
        0xbe802e02u, // s_movrels_b32 s0, s2
        0xbe822f04u, // s_movrels_b64 s[2:3], s[4:5]
        0xbe843000u, // s_movreld_b32 s4, s0
        0xbe863102u, // s_movreld_b64 s[6:7], s[2:3]
        0x7e008700u, // v_movrels_b32 v0, v0
        0x7e088500u, // v_movreld_b32 v4, v0
        0x7e0c8900u, // v_movrelsd_b32 v6, v0
        0xbf810000u,
    };
    const Opcode expected[] = {
        Opcode::S_MOVRELS_B32, Opcode::S_MOVRELS_B64,
        Opcode::S_MOVRELD_B32, Opcode::S_MOVRELD_B64,
        Opcode::V_MOVRELS_B32, Opcode::V_MOVRELD_B32, Opcode::V_MOVRELSD_B32,
    };
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd()) decoded.push_back(decoder.decodeInstruction(slice));
    ASSERT_EQ(decoded.size(), 8u);
    for (unsigned j=0;j<7;++j) EXPECT_EQ(decoded[j].opcode,expected[j]);
    const auto program=CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    WaveState wave(64);
    wave.m0=2; wave.m0_defined=true; wave.exec=LaneBit(31)|LaneBit(32)|LaneBit(63);
    wave.SetScalar(4,11); wave.SetScalar(6,21); wave.SetScalar(7,22);
    for(unsigned lane:{31u,32u,63u}) wave.SetVector(2,lane,lane+100);
    ASSERT_EQ(Shader::Virtual::Run(wave,program.code,16),Status::Halted);
    EXPECT_EQ(wave.sgpr[0],11u); EXPECT_EQ(wave.sgpr[2],21u); EXPECT_EQ(wave.sgpr[3],22u);
    EXPECT_EQ(wave.sgpr[6],11u); EXPECT_EQ(wave.sgpr[8],21u); EXPECT_EQ(wave.sgpr[9],22u);
    for(unsigned lane:{31u,32u,63u}) {
        EXPECT_EQ(wave.vgpr[0][lane],lane+100);
        EXPECT_EQ(wave.vgpr[6][lane],lane+100);
        EXPECT_EQ(wave.vgpr[8][lane],lane+100);
    }
    EXPECT_EQ(wave.vector_defined[8],wave.exec);
    WaveState rejected(64);
    rejected.m0=0xffffffffu; rejected.m0_defined=true;
    EXPECT_EQ(Shader::Virtual::Run(rejected,program.code,16),Status::UndefinedInput);
    EXPECT_FALSE(rejected.scalar_defined[0]);
}

TEST(VirtualGcn, DecodesWideIntegerCompareAndShift) {
    using namespace Shader::Gcn;
    const u32 raw[] = {
        0x7c000500u | (161u<<17), // v_cmp_lt_i64 vcc, v[0:1], v[2:3]
        0xd0000004u | (353u<<17), 0x00020500u, // v_lshl_b64 v[4:5], v[0:1], v2
        0xbf810000u,
    };
    GcnCodeSlice slice(raw,raw+std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while(!slice.atEnd())decoded.push_back(decoder.decodeInstruction(slice));
    ASSERT_EQ(decoded.size(),3u);
    EXPECT_EQ(decoded[0].opcode,Opcode::V_CMP_LT_I64);
    EXPECT_EQ(decoded[1].opcode,Opcode::V_LSHL_B64);
    const auto program=CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    WaveState wave(64);
    wave.exec=LaneBit(31)|LaneBit(32);
    wave.SetVector(0,31,1); wave.SetVector(1,31,0x80000000u);
    wave.SetVector(0,32,2); wave.SetVector(1,32,0);
    for(unsigned lane:{31u,32u}) {wave.SetVector(2,lane,32);wave.SetVector(3,lane,0);}
    ASSERT_EQ(Shader::Virtual::Run(wave,program.code,8),Status::Halted);
    EXPECT_EQ(wave.vcc,LaneBit(31)|LaneBit(32));
    EXPECT_EQ(wave.vgpr[4][31],0u);EXPECT_EQ(wave.vgpr[5][31],1u);
    EXPECT_EQ(wave.vgpr[4][32],0u);EXPECT_EQ(wave.vgpr[5][32],2u);
}

TEST(VirtualGcn, DecodesUnsigned16VopcCompareAndRejectsReservedVariants) {
    using namespace Shader::Gcn;
    const u32 compare = 0x7c000500u | (169u << 17); // v_cmp_lt_u16 vcc, v0, v2
    const u32 raw[] = {compare, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};

    ASSERT_EQ(decoded[0].opcode, Opcode::V_CMP_LT_U16);
    EXPECT_EQ(decoded[0].encoding, InstEncoding::VOPC);
    EXPECT_EQ(decoded[0].inst_class, InstClass::VectorIntCmp16);
    EXPECT_EQ(decoded[0].src_count, 2u);
    EXPECT_EQ(decoded[0].src[0].type, ScalarType::Uint16);
    EXPECT_EQ(decoded[0].src[1].type, ScalarType::Uint16);
    EXPECT_EQ(decoded[0].dst[1].field, OperandField::VccLo);
    const auto format = InstructionFormat(InstEncoding::VOPC, 169);
    EXPECT_EQ(format.inst_class, InstClass::VectorIntCmp16);
    EXPECT_EQ(format.src_type, ScalarType::Uint16);
    const auto comparison = DecodeIntegerCompare16(decoded[0].opcode);
    ASSERT_TRUE(comparison);
    EXPECT_EQ(comparison->predicate, 1u);
    EXPECT_FALSE(comparison->is_signed);
    EXPECT_FALSE(comparison->update_exec);

    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.code[0].op, Op::VectorCompare);

    WaveState wave(64);
    wave.exec = LaneBit(0) | LaneBit(1) | LaneBit(31) | LaneBit(32) | LaneBit(63);
    wave.vcc = ~Mask{};
    wave.vcc_defined = 3;
    wave.SetVector(0, 0, 0x0000ffffu);
    wave.SetVector(2, 0, 1u);
    wave.SetVector(0, 1, 1u);
    wave.SetVector(2, 1, 2u);
    wave.SetVector(0, 31, 0xabcd0001u);
    wave.SetVector(2, 31, 0x1234ffffu);
    wave.SetVector(0, 32, 0x00010000u);
    wave.SetVector(2, 32, 0x00020000u);
    wave.SetVector(0, 63, 0x1234ffffu);
    wave.SetVector(2, 63, 0xabcd0001u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 8), Status::Halted);
    EXPECT_EQ(wave.vcc, LaneBit(1) | LaneBit(31));
    EXPECT_EQ(wave.exec, LaneBit(0) | LaneBit(1) | LaneBit(31) | LaneBit(32) | LaneBit(63));

    const u32 raw_sdwa[] = {
        (compare & ~0x1ffu) | static_cast<u32>(OperandField::Sdwa),
        7u << 16, // Reserved src0 selector.
        0xbf810000u,
    };
    GcnCodeSlice sdwa_slice(raw_sdwa, raw_sdwa + std::size(raw_sdwa));
    GcnDecodeContext sdwa_decoder;
    const std::array malformed{sdwa_decoder.decodeInstruction(sdwa_slice),
                               sdwa_decoder.decodeInstruction(sdwa_slice)};
    EXPECT_TRUE(malformed[0].src[0].sdwa);
    EXPECT_EQ(malformed[0].src[0].sdwa_sel, SdwaSelector::Invalid);
    EXPECT_EQ(CompileVirtualProgram(malformed).status, CompileStatus::UnsupportedOperand);

    constexpr u32 reserved_opcode = 175;
    EXPECT_EQ(InstructionFormat(InstEncoding::VOPC, reserved_opcode).src_type,
              ScalarType::Undefined);
    const auto reserved = static_cast<Opcode>(u32(Opcode::V_CMP_LT_U16) +
                                               (reserved_opcode - 169u));
    EXPECT_FALSE(DecodeIntegerCompare16(reserved));
    auto reserved_program = decoded;
    reserved_program[0].opcode = reserved;
    EXPECT_EQ(CompileVirtualProgram(reserved_program).status, CompileStatus::UnsupportedOpcode);
}

TEST(VirtualGcn, DecodesFloatClassAndExecUpdate) {
    using namespace Shader::Gcn;
    const Opcode expected[]={Opcode::V_CMP_CLASS_F32,Opcode::V_CMPX_CLASS_F32,
                             Opcode::V_CMP_CLASS_F64,Opcode::V_CMPX_CLASS_F64};
    const Word enc[]={136,152,168,184};
    for(unsigned j=0;j<4;++j){
        const u32 raw[]={0x7c000500u|(enc[j]<<17),0xbf810000u};
        GcnCodeSlice slice(raw,raw+std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode,expected[j]);
        const auto program=CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        WaveState wave(64);
        wave.exec=LaneBit(31)|LaneBit(32);
        wave.SetVector(0,31,j>=2?0u:0x80000000u);
        wave.SetVector(1,31,0x80000000u);
        wave.SetVector(0,32,1);wave.SetVector(1,32,0);
        wave.SetVector(2,31,1u<<5);wave.SetVector(2,32,1u<<5);
        ASSERT_EQ(Shader::Virtual::Run(wave,program.code,8),Status::Halted);
        EXPECT_EQ(wave.vcc,LaneBit(31));
        EXPECT_EQ(wave.exec,(j&1u)?LaneBit(31):LaneBit(31)|LaneBit(32));
    }
}

TEST(VirtualGcn, DecodesScalarBitMasksWithDwordOperands) {
    using namespace Shader::Gcn;
    for (const bool wide : {false, true}) {
        const u32 raw[] = {wide ? 0x92800100u : 0x92000100u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode, wide ? Opcode::S_BFM_B64 : Opcode::S_BFM_B32);
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        wave.exec = 0;
        wave.scc = true;
        wave.scc_defined = true;
        wave.SetScalar(0, 0xffffffe2u);
        wave.SetScalar(1, 0xffffffdeu);
        ASSERT_EQ(group.Run(program.code, 4), Status::Halted);
        EXPECT_EQ(wave.sgpr[0], 0xc0000000u);
        EXPECT_EQ(wave.sgpr[1], wide ? 0xffffffffu : 0xffffffdeu);
        EXPECT_TRUE(wave.scc_defined && wave.scc);
    }
}

TEST(VirtualGcn, DecodesScalarBitCompareAtDwordAndPairBoundaries) {
    using namespace Shader::Gcn;
    constexpr std::array opcodes{Opcode::S_BITCMP0_B32, Opcode::S_BITCMP1_B32,
                                 Opcode::S_BITCMP0_B64, Opcode::S_BITCMP1_B64};
    constexpr std::array expected{true, false, false, true};
    for (Word i = 0; i < opcodes.size(); ++i) {
        const u32 raw[] = {0xbf000200u | ((12u + i) << 16), 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode, opcodes[i]);
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program);
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        wave.exec = 0;
        wave.SetScalar(0, 0);
        wave.SetScalar(1, 0x80000000u);
        wave.SetScalar(2, 0xffffffffu);
        ASSERT_EQ(group.Run(program.code, 4), Status::Halted);
        EXPECT_TRUE(wave.scc_defined);
        EXPECT_EQ(wave.scc, expected[i]);
        EXPECT_EQ(wave.exec, 0);
    }
}

TEST(VirtualGcn, DecodesScalarZeroBitOperationsAndReverse) {
    using namespace Shader::Gcn;
    const u32 raw[] = {
        0xbe800d0au, // s_bcnt0_i32_b32 s0, s10
        0xbe81110au, // s_ff0_i32_b32 s1, s10
        0xbe820b0cu, // s_brev_b32 s2, s12
        0xbe8b120au, // s_ff0_i32_b64 s11, s[10:11]
        0xbe830e0eu, // s_bcnt0_i32_b64 s3, s[14:15]
        0xbf810000u, // s_endpgm
    };
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd()) {
        decoded.push_back(decoder.decodeInstruction(slice));
    }
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    WaveState wave(64);
    wave.exec = 0;
    wave.scc_defined = wave.scc = true;
    wave.SetScalar(10, 0xffffffffu);
    wave.SetScalar(11, 0x7fffffffu);
    wave.SetScalar(12, 0x80000006u);
    wave.SetScalar(14, 0);
    wave.SetScalar(15, 0);
    for (unsigned i = 0; i < 4; ++i) {
        ASSERT_EQ(Step(wave, program.code), Status::Advanced);
        EXPECT_TRUE(wave.scc_defined);
        EXPECT_FALSE(wave.scc);
    }
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 2), Status::Halted);
    EXPECT_EQ(wave.sgpr[0], 0u);
    EXPECT_EQ(wave.sgpr[1], 0xffffffffu);
    EXPECT_EQ(wave.sgpr[2], 0x60000001u);
    EXPECT_EQ(wave.sgpr[11], 63u);
    EXPECT_EQ(wave.sgpr[3], 64u);
    EXPECT_TRUE(wave.scc);
    EXPECT_EQ(wave.exec, 0u);
}

TEST(VirtualGcn, DecodesScalarBitReverse64WithAliasedDestination) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xbe8a0c0au, 0xbf810000u}; // s_brev_b64 s[10:11], s[10:11]; s_endpgm
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const GcnInst decoded[] = {decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    ASSERT_EQ(decoded[0].opcode, Opcode::S_BREV_B64);
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    WaveState wave(64);
    wave.SetScalar(10, 0x80000006u);
    wave.SetScalar(11, 0x40000001u);
    wave.exec = 0;
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 2), Status::Halted);
    EXPECT_EQ(wave.sgpr[10], 0x80000002u);
    EXPECT_EQ(wave.sgpr[11], 0x60000001u);
    EXPECT_FALSE(wave.scc_defined);
    EXPECT_EQ(wave.exec, 0u);
}

TEST(VirtualGcn, DecodesScalarExtract64WithDwordControl) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0x94940c0au, 0x950a0c0au, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const GcnInst decoded[] = {decoder.decodeInstruction(slice), decoder.decodeInstruction(slice),
                               decoder.decodeInstruction(slice)};
    ASSERT_EQ(decoded[0].opcode, Opcode::S_BFE_U64);
    ASSERT_EQ(decoded[1].opcode, Opcode::S_BFE_I64);
    ASSERT_EQ(decoded[0].src[1].type, ScalarType::Uint32);
    ASSERT_EQ(decoded[1].src[1].type, ScalarType::Uint32);
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    WaveState wave(64);
    wave.exec = 0;
    wave.SetScalar(10, 0x80000000u);
    wave.SetScalar(11, 0x80000001u);
    wave.SetScalar(12, (37u << 16) | 30u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 3), Status::Halted);
    EXPECT_EQ(wave.sgpr[20], 6u);
    EXPECT_EQ(wave.sgpr[21], 2u);
    EXPECT_EQ(wave.sgpr[10], 6u);
    EXPECT_EQ(wave.sgpr[11], 0xfffffffeu);
    EXPECT_TRUE(wave.scc_defined && wave.scc);
}

TEST(VirtualGcn, DecodesFixedModeFp32Rounding) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0x7e00420au, 0x7e02440au, 0x7e04460au, 0x7e06480au, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd()) {
        decoded.push_back(decoder.decodeInstruction(slice));
    }
    const auto program = CompileVirtualProgram(decoded, 15);
    ASSERT_TRUE(program);
    WaveState wave(64);
    wave.exec = LaneBit(0) | LaneBit(63);
    wave.SetScalar(10, 0xbfc00000u); // -1.5
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 5), Status::Halted);
    for (Word lane : {0u, 63u}) {
        EXPECT_EQ(wave.vgpr[0][lane], 0xbf800000u);
        EXPECT_EQ(wave.vgpr[1][lane], 0xbf800000u);
        EXPECT_EQ(wave.vgpr[2][lane], 0xc0000000u);
        EXPECT_EQ(wave.vgpr[3][lane], 0xc0000000u);
    }
    EXPECT_EQ(wave.vector_defined[3], wave.exec);
}

TEST(VirtualGcn, DecodesIntegerFloatAndByteConversions) {
    using namespace Shader::Gcn;
    const Opcode opcodes[] = {Opcode::V_CVT_F32_I32, Opcode::V_CVT_F32_U32, Opcode::V_CVT_I32_F32, Opcode::V_CVT_U32_F32,
                              Opcode::V_CVT_F32_UBYTE0, Opcode::V_CVT_F32_UBYTE1, Opcode::V_CVT_F32_UBYTE2, Opcode::V_CVT_F32_UBYTE3};
    // VOP1: vdst = 0..7, src0 = v10.
    const u32 raw[] = {0x7e000b0au, 0x7e020d0au, 0x7e04110au, 0x7e060f0au,
                       0x7e08230au, 0x7e0a250au, 0x7e0c270au, 0x7e0e290au, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    ASSERT_EQ(decoded.size(), 9u);
    for (Word i = 0; i < 8; ++i)
        ASSERT_EQ(decoded[i].opcode, opcodes[i]);
    const auto program = CompileVirtualProgram(decoded, 12);
    ASSERT_TRUE(program);
    WaveState wave(64);
    wave.exec = LaneBit(0) | LaneBit(63);
    wave.SetVector(10, 0, 0xffffffffu);
    wave.SetVector(10, 63, 0x80000000u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 9), Status::Halted);
    EXPECT_EQ(wave.vgpr[0][0], 0xbf800000u);
    EXPECT_EQ(wave.vgpr[1][0], 0x4f800000u);
    EXPECT_EQ(wave.vgpr[2][0], 0u);
    EXPECT_EQ(wave.vgpr[3][0], 0u);
    EXPECT_EQ(wave.vgpr[0][63], 0xcf000000u);
    EXPECT_EQ(wave.vgpr[1][63], 0x4f000000u);
    EXPECT_EQ(wave.vgpr[2][63], 0u);
    EXPECT_EQ(wave.vgpr[3][63], 0u);
    for (Word i = 4; i < 8; ++i) {
        EXPECT_EQ(wave.vgpr[i][0], 0x437f0000u);
        EXPECT_EQ(wave.vgpr[i][63], i == 7 ? 0x43000000u : 0u);
        EXPECT_EQ(wave.vector_defined[i], wave.exec);
    }
}

TEST(VirtualGcn, DecodesHalfConversionsAndPackedOperandOrder) {
    using namespace Shader::Gcn;
    const u32 raw[] = {
        0x7e00150au,          // v_cvt_f16_f32 v0, v10
        0xd3160001u, 0x100u,  // v_cvt_f32_f16_e64 v1, v0
        0x5e14170au,          // v_cvt_pkrtz_f16_f32 v10, v10, v11
        0x7e0616ffu, 0x8001u, // v_cvt_f32_f16 v3, -min_subnormal
        0xbf810000u,
    };
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));

    ASSERT_EQ(decoded.size(), 5u);
    EXPECT_EQ(decoded[0].opcode, Opcode::V_CVT_F16_F32);
    EXPECT_EQ(decoded[1].opcode, Opcode::V_CVT_F32_F16);
    EXPECT_EQ(decoded[2].opcode, Opcode::V_CVT_PKRTZ_F16_F32);
    EXPECT_EQ(CompileVirtualProgram(decoded).status, CompileStatus::UnsupportedOperand);
    const auto program = CompileVirtualProgram(decoded, 1);
    ASSERT_TRUE(program);

    WaveState wave(64);
    wave.exec = LaneBit(31) | LaneBit(32);
    wave.SetVector(10, 31, 0x3f801000u);
    wave.SetVector(10, 32, 0x33800000u);
    wave.SetVector(11, 31, 0xc0000000u);
    wave.SetVector(11, 32, 0x80000000u);
    wave.SetVector(10, 63, 0xdeadbeefu);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 5), Status::Halted);
    EXPECT_EQ(wave.vgpr[0][31], 0x3c01u);
    EXPECT_EQ(wave.vgpr[1][31], 0x3f802000u);
    EXPECT_EQ(wave.vgpr[10][31], 0xc0003c00u);
    EXPECT_EQ(wave.vgpr[0][32], 0x0001u);
    EXPECT_EQ(wave.vgpr[1][32], 0x33800000u);
    EXPECT_EQ(wave.vgpr[10][32], 0x80000001u);
    EXPECT_EQ(wave.vgpr[3][32], 0xb3800000u);
    EXPECT_EQ(wave.vgpr[10][63], 0xdeadbeefu);

    decoded[1].src[0].op_sel.op_sel = true;
    EXPECT_EQ(CompileVirtualProgram(decoded, 1).status, CompileStatus::UnsupportedOperand);
}

TEST(VirtualGcn, DecodesSaturatingIntegerPack) {
    using namespace Shader::Gcn;
    const u32 raw[] = {
        0x6000170au, // v_cvt_pk_u16_u32 v0, v10, v11
        0x6214170au, // v_cvt_pk_i16_i32 v10, v10, v11
        0xbf810000u,
    };
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    std::vector<GcnInst> decoded;
    while (!slice.atEnd())
        decoded.push_back(decoder.decodeInstruction(slice));
    EXPECT_EQ(decoded[0].opcode, Opcode::V_CVT_PK_U16_U32);
    EXPECT_EQ(decoded[1].opcode, Opcode::V_CVT_PK_I16_I32);
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);

    WaveState wave(64);
    wave.exec = LaneBit(31) | LaneBit(32);
    wave.SetVector(10, 31, 0x10000u);
    wave.SetVector(11, 31, 1u);
    wave.SetVector(10, 32, 0xffff7fffu);
    wave.SetVector(11, 32, 0x8000u);
    wave.SetVector(0, 63, 0x12345678u);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 3), Status::Halted);
    EXPECT_EQ(wave.vgpr[0][31], 0x0001ffffu);
    EXPECT_EQ(wave.vgpr[10][31], 0x00017fffu);
    EXPECT_EQ(wave.vgpr[0][32], 0x8000ffffu);
    EXPECT_EQ(wave.vgpr[10][32], 0x7fff8000u);
    EXPECT_EQ(wave.vgpr[0][63], 0x12345678u);
}

TEST(VirtualGcn, DecodesScalarImmediateMoveAddAndCompare) {
    using namespace Shader::Gcn;
    const auto sopk = [](OpcodeSOPK op, u32 reg, u16 value) {
        return 0xb0000000u | (static_cast<u32>(op) << 23) | (reg << 16) | value;
    };
    const auto compile = [](std::span<const u32> raw) {
        GcnCodeSlice slice(raw.data(), raw.data() + raw.size());
        GcnDecodeContext decoder;
        std::vector<GcnInst> decoded;
        while (!slice.atEnd())
            decoded.push_back(decoder.decodeInstruction(slice));
        return CompileVirtualProgram(decoded);
    };
    const auto move_add = compile(std::array{
        sopk(OpcodeSOPK::S_MOVK_I32, 0, 0xffffu),
        sopk(OpcodeSOPK::S_ADDK_I32, 1, 1u),
        0xbf810000u,
    });
    ASSERT_TRUE(move_add);
    WaveState wave(64);
    wave.exec = 0;
    wave.SetScalar(1, 0x7fffffffu);
    ASSERT_EQ(Shader::Virtual::Run(wave, move_add.code, 3), Status::Halted);
    EXPECT_EQ(wave.sgpr[0], 0xffffffffu);
    EXPECT_EQ(wave.sgpr[1], 0x80000000u);
    EXPECT_TRUE(wave.scc);

    const std::array opcodes{
        OpcodeSOPK::S_CMPK_EQ_I32, OpcodeSOPK::S_CMPK_LG_I32, OpcodeSOPK::S_CMPK_GT_I32,
        OpcodeSOPK::S_CMPK_GE_I32, OpcodeSOPK::S_CMPK_LT_I32, OpcodeSOPK::S_CMPK_LE_I32,
        OpcodeSOPK::S_CMPK_EQ_U32, OpcodeSOPK::S_CMPK_LG_U32, OpcodeSOPK::S_CMPK_GT_U32,
        OpcodeSOPK::S_CMPK_GE_U32, OpcodeSOPK::S_CMPK_LT_U32, OpcodeSOPK::S_CMPK_LE_U32,
    };
    constexpr std::array expected{true,  false, false, true, false, true,
                                  false, true,  true,  true, false, false};
    for (std::size_t i = 0; i < opcodes.size(); ++i) {
        SCOPED_TRACE(i);
        const auto compare = compile(std::array{sopk(opcodes[i], 0, 0xffffu), 0xbf810000u});
        ASSERT_TRUE(compare);
        wave.pc = 0;
        wave.halted = false;
        ASSERT_EQ(Shader::Virtual::Run(wave, compare.code, 2), Status::Halted);
        EXPECT_EQ(wave.scc, expected[i]);
        EXPECT_EQ(wave.sgpr[0], 0xffffffffu);
    }
}

TEST(VirtualGcn, DataShareNopDoesNotRequireLdsOrDefinedVectorOperands) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xd8500000u, 0x0000007fu, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    EXPECT_EQ(decoded[0].opcode, Opcode::DS_NOP);
    EXPECT_EQ(decoded[0].src_count, 1u);
    EXPECT_EQ(decoded[0].dst_count, 0u);
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    WaveState wave(64);
    ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 2), Status::Halted);
    EXPECT_EQ(wave.vector_defined[127], 0u);
}

TEST(VirtualGcn, DecodesReverseSubtractLdsWithAndWithoutReturn) {
    using namespace Shader::Gcn;
    for (const bool wide : {false, true}) {
        for (const bool returns : {false, true}) {
            // DS_RSUB uses byte offsets and the RTN forms return both old dwords at width 64.
            const Word opcode = 2 + (wide ? 64 : 0) + (returns ? 32 : 0);
            const u32 raw[] = {0xd8000008u | (opcode << 18), 0x06000200u, 0xbf810000u};
            GcnCodeSlice slice(raw, raw + std::size(raw));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
            const auto program = CompileVirtualProgram(decoded);
            ASSERT_TRUE(program) << opcode;
            WorkgroupState group(1, 16);
            auto& wave = group.Waves()[0];
            ASSERT_TRUE(group.InitializeLds(8, 5));
            ASSERT_TRUE(group.InitializeLds(12, 1));
            wave.SetVector(0, 0, 0);
            wave.SetVector(2, 0, 2);
            wave.SetVector(3, 0, 0);
            wave.SetVector(6, 0, 123);
            wave.SetVector(7, 0, 456);
            ASSERT_EQ(group.Run(program.code, 8), Status::Halted);
            EXPECT_EQ(group.LdsValue(2), 0xfffffffdu);
            EXPECT_EQ(group.LdsValue(3), wide ? 0xfffffffeu : 1u);
            EXPECT_EQ(wave.vgpr[6][0], returns ? 5u : 123u);
            EXPECT_EQ(wave.vgpr[7][0], returns && wide ? 1u : 456u);
        }
    }
}

TEST(VirtualGcn, DecodesAllFormattedBufferStoreWidths) {
    using namespace Shader::Gcn;
    const std::array<Opcode,4> untyped{
        Opcode::BUFFER_STORE_FORMAT_X, Opcode::BUFFER_STORE_FORMAT_XY,
        Opcode::BUFFER_STORE_FORMAT_XYZ, Opcode::BUFFER_STORE_FORMAT_XYZW};
    const std::array<Opcode,4> typed{
        Opcode::TBUFFER_STORE_FORMAT_X, Opcode::TBUFFER_STORE_FORMAT_XY,
        Opcode::TBUFFER_STORE_FORMAT_XYZ, Opcode::TBUFFER_STORE_FORMAT_XYZW};
    constexpr Word formats[]={4,11,13,14};
    for (bool is_typed : {false,true}) {
        for (Word width=1;width<=4;++width) {
            const Word opcode=width+3;
            const Word first=is_typed
                ? 0xe8002000u | (opcode<<16) | (formats[width-1]<<19) | (4u<<23)
                : 0xe0002000u | (opcode<<18);
            const Word raw[]={first,0x80000100u,0xbf810000u};
            GcnCodeSlice slice(raw,raw+std::size(raw));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
            ASSERT_EQ(decoded[0].opcode,(is_typed?typed:untyped)[width-1]);
            const auto program=CompileVirtualProgram(decoded);
            ASSERT_TRUE(program) << int(program.status);
            ASSERT_EQ(program.code.size(),2u);
            EXPECT_EQ(program.code[0].op,Op::FormattedBufferRead);
            EXPECT_EQ(program.code[0].dst,1u);
            EXPECT_EQ(program.code[0].a,0u);
            EXPECT_EQ(program.code[0].b,0u);
            EXPECT_EQ(program.code[0].imm & BufferTransferStore,BufferTransferStore);
            EXPECT_EQ(1u+((program.code[0].imm>>13)&3u),width);
            EXPECT_EQ((program.code[0].imm>>BufferFormatShift)&127u,
                      is_typed?formats[width-1]|(4u<<4):0u);
            EXPECT_TRUE(program.writes_buffer);
            EXPECT_EQ(program.buffer_mask,1u);
            EXPECT_EQ(program.write_buffer_mask,1u);
        }
    }
}

TEST(VirtualGcn, DecodesBoundedImageIncrementAndDecrement) {
    using namespace Shader::Gcn;
    for (Word op : {27u,28u}) {
        for(bool returns : {false,true}) {
            const Word raw[]={0xf0001100u | (op<<18) | (returns?0x2000u:0u),
                              0x00000200u,0xbf810000u};
            GcnCodeSlice slice(raw,raw+std::size(raw));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
            ASSERT_EQ(decoded[0].opcode,op==27?Opcode::IMAGE_ATOMIC_INC:Opcode::IMAGE_ATOMIC_DEC);
            const auto program=CompileVirtualProgram(decoded);
            ASSERT_TRUE(program);
            EXPECT_EQ(program.write_image_mask,1u);
            EXPECT_EQ(program.code[0].op,Op::ImageAtomic2D);
            EXPECT_EQ(program.code[0].imm,
                      Word(op==27?AtomicFunction::Inc:AtomicFunction::Dec)|(returns?16u:0u));
        }
    }
}

TEST(VirtualGcn, DecodesExtendedSfuInstructions) {
    using namespace Shader::Gcn;
    using F=Float32::Function;
    struct Case { Word raw; Opcode opcode; F function; };
    const Case cases[]={
        {37,Opcode::V_EXP_F32,F::Exp2},
        {38,Opcode::V_LOG_CLAMP_F32,F::Log2Clamp},
        {39,Opcode::V_LOG_F32,F::Log2},
        {40,Opcode::V_RCP_CLAMP_F32,F::ReciprocalClamp},
        {41,Opcode::V_RCP_LEGACY_F32,F::ReciprocalLegacy},
        {43,Opcode::V_RCP_IFLAG_F32,F::Reciprocal},
        {44,Opcode::V_RSQ_CLAMP_F32,F::ReciprocalSqrtClamp},
        {45,Opcode::V_RSQ_LEGACY_F32,F::ReciprocalSqrtLegacy},
        {53,Opcode::V_SIN_F32,F::SinTurns},
        {54,Opcode::V_COS_F32,F::CosTurns}
    };
    for(const auto& test:cases) {
        const Word raw[]={0x7e000000u|(3u<<17)|(test.raw<<9)|257u,0xbf810000u};
        GcnCodeSlice slice(raw,raw+std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode,test.opcode);
        const auto result=CompileVirtualProgram(decoded,12);
        ASSERT_TRUE(result) << int(result.status);
        ASSERT_EQ(result.code.size(),2u);
        EXPECT_EQ(result.code[0].op,Op::FloatAlu);
        EXPECT_EQ(result.code[0].dst,3u);
        EXPECT_EQ(result.code[0].a,1u);
        EXPECT_EQ(result.code[0].imm,Word(test.function)|(2u<<8)|(12u<<12));
        EXPECT_FALSE(CompileVirtualProgram(decoded));
    }
}

TEST(VirtualGcn, DecodesNormalizedPacking) {
    using namespace Shader::Gcn;
    for(Word opcode:{45u,46u}) {
        const Word raw[]={(opcode<<25)|(3u<<17)|(2u<<9)|257u,0xbf810000u};
        GcnCodeSlice slice(raw,raw+std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode,opcode==45?Opcode::V_CVT_PKNORM_I16_F32:
                                              Opcode::V_CVT_PKNORM_U16_F32);
        const auto result=CompileVirtualProgram(decoded,12);
        ASSERT_TRUE(result);
        ASSERT_EQ(result.code.size(),2u);
        EXPECT_EQ(result.code[0].op,Op::FloatAlu);
        EXPECT_EQ(result.code[0].imm,Word(opcode==45?Float32::Function::PackSnorm16:
                                                    Float32::Function::PackUnorm16)|
                                      (2u<<8)|(2u<<10)|(12u<<12));
    }
}

TEST(VirtualGcn, LowersMixedFloatInputSelectionAndOutputHalves) {
    using namespace Shader::Gcn;
    const Opcode opcodes[]={Opcode::V_MAD_MIX_F32,Opcode::V_MAD_MIXLO_F16,
                           Opcode::V_MAD_MIXHI_F16};
    for(Word output=0;output<3;++output) {
        GcnInst instruction{};
        instruction.opcode=opcodes[output];
        instruction.encoding=InstEncoding::VOP3P;
        instruction.length=8;
        instruction.src_count=3;
        instruction.dst_count=1;
        instruction.dst[0].field=OperandField::VectorGPR;
        instruction.dst[0].code=4;
        for(Word k=0;k<3;++k) {
            instruction.src[k].field=OperandField::VectorGPR;
            instruction.src[k].code=k;
        }
        instruction.src[0].op_sel.op_sel_hi=true;
        instruction.src[1].op_sel.op_sel_hi=true;
        instruction.src[1].op_sel.op_sel=true;
        instruction.src[2].input_modifier.neg_hi=true;
        instruction.src[2].input_modifier.neg=true;
        GcnInst halt{};
        halt.opcode=Opcode::S_ENDPGM;
        halt.length=4;
        const std::array decoded{instruction,halt};
        const auto result=CompileVirtualProgram(decoded,12,false,0,{},{},{},{},12);
        ASSERT_TRUE(result);
        ASSERT_EQ(result.code.size(),2u);
        const auto& op=result.code[0];
        EXPECT_EQ(op.op,Op::MixedFloatAlu);
        EXPECT_EQ(op.dst,4u);
        EXPECT_EQ(op.a,0u);
        EXPECT_EQ(op.b,1u);
        EXPECT_EQ(op.imm,Mask{output|(12u<<2)|(12u<<6)|(2u<<10)|(2u<<12)|
                         (2u<<14)|(3u<<16)|(2u<<19)|(4u<<22)|(4u<<25)}|
                         (Mask{2}<<32));
        EXPECT_FALSE(CompileVirtualProgram(decoded,12));
    }
}

TEST(VirtualGcn, DecodesFloatImageAndBufferMinMax) {
    using namespace Shader::Gcn;
    for(Word index=0;index<2;++index) {
        for(bool returns:{false,true}) {
            const Word image_raw[]={0xf0001100u|((30u+index)<<18)|(returns?0x2000u:0u),
                                    0x00000200u,0xbf810000u};
            GcnCodeSlice image_slice(image_raw,image_raw+std::size(image_raw));
            GcnDecodeContext image_decoder;
            const std::array image{image_decoder.decodeInstruction(image_slice),
                                   image_decoder.decodeInstruction(image_slice)};
            ASSERT_EQ(image[0].opcode,index?Opcode::IMAGE_ATOMIC_FMAX:Opcode::IMAGE_ATOMIC_FMIN);
            const auto ip=CompileVirtualProgram(image);
            ASSERT_TRUE(ip);
            const Word fn=Word(index?AtomicFunction::MaxF:AtomicFunction::MinF);
            EXPECT_EQ(ip.code[0].op,Op::ImageAtomic2D);
            EXPECT_EQ(ip.code[0].imm,fn|(returns?16u:0u));
            EXPECT_EQ(ip.write_image_mask,1u);
            const Word buffer_raw[]={0xe0002000u|((63u+index)<<18)|(returns?0x4000u:0u),
                                     0x80000100u,0xbf810000u};
            GcnCodeSlice buffer_slice(buffer_raw,buffer_raw+std::size(buffer_raw));
            GcnDecodeContext buffer_decoder;
            const std::array buffer{buffer_decoder.decodeInstruction(buffer_slice),
                                    buffer_decoder.decodeInstruction(buffer_slice)};
            ASSERT_EQ(buffer[0].opcode,index?Opcode::BUFFER_ATOMIC_FMAX:Opcode::BUFFER_ATOMIC_FMIN);
            const auto bp=CompileVirtualProgram(buffer);
            ASSERT_TRUE(bp);
            EXPECT_EQ(bp.code[0].op,Op::BufferAtomic32);
            EXPECT_EQ((bp.code[0].imm>>13)&15u,fn);
            EXPECT_EQ(bool(bp.code[0].imm&(1u<<17)),returns);
            EXPECT_EQ(bp.write_buffer_mask,1u);
        }
    }
}

TEST(VirtualGcn, RelocatedScalarPcCallAndReturn) {
    using namespace Shader::Gcn;
    constexpr Mask base=0x00000012fffffff0ull;
    const auto pair=[](Word code) {
        InstOperand result{};
        result.field=OperandField::ScalarGPR;
        result.code=code;
        return result;
    };
    const auto instruction=[&](Opcode opcode, Word dst, Word src, Word length=4) {
        GcnInst result{};
        result.opcode=opcode;
        result.length=length;
        result.encoding=InstEncoding::SOP1;
        result.dst[0]=pair(dst);
        result.src[0]=pair(src);
        return result;
    };
    // GETPC returns the following instruction's guest address. The
    // indirect call jumps across a 64-bit address carry and returns via s2.
    std::array source{
        instruction(Opcode::S_GETPC_B64,0,0),
        instruction(Opcode::S_SWAPPC_B64,2,4),
        instruction(Opcode::S_ENDPGM,0,0),
        instruction(Opcode::S_MOV_B64,6,0,8),
        instruction(Opcode::S_SETPC_B64,0,2),
    };
    const auto compile=[&](std::optional<Mask> address) {
        return CompileVirtualProgram(source,{},false,0,{},{},{},{},{},{},nullptr,address);
    };
    EXPECT_FALSE(compile({}));
    EXPECT_FALSE(compile(base+2));
    EXPECT_FALSE(compile(~Mask{3}));
    auto compiled=compile(base);
    ASSERT_TRUE(compiled);
    ASSERT_EQ(compiled.code.size(),source.size()*2);
    EXPECT_EQ(compiled.code[0].op,Op::ScalarPcImmediate);
    EXPECT_EQ(compiled.code[0].imm,base+4);
    EXPECT_EQ(compiled.code[1].op,Op::ScalarIndirectPc);
    EXPECT_EQ(compiled.code[1].imm,base+8);
    EXPECT_EQ(compiled.code[4].dst,NoPcLink);
    const Word offsets[]={0,4,8,12,20};
    for(Word k=0;k<source.size();++k) {
        const auto& entry=compiled.code[source.size()+k];
        EXPECT_EQ(entry.op,Op::GuestPcEntry);
        EXPECT_EQ(entry.dst,k);
        EXPECT_EQ(entry.imm,base+offsets[k]);
    }
    WorkgroupState group(65,0);
    for(auto& wave:group.Waves()) {
        wave.SetScalar(4,Word(base+12));
        wave.SetScalar(5,Word((base+12)>>32));
    }
    ASSERT_EQ(group.Run(compiled.code,64),Status::Halted);
    for(const auto& wave:group.Waves()) {
        EXPECT_EQ(wave.sgpr[0],Word(base+4));
        EXPECT_EQ(wave.sgpr[1],Word((base+4)>>32));
        EXPECT_EQ(wave.sgpr[2],Word(base+8));
        EXPECT_EQ(wave.sgpr[3],Word((base+8)>>32));
        EXPECT_EQ(wave.sgpr[6],Word(base+4));
        EXPECT_EQ(wave.sgpr[7],Word((base+4)>>32));
    }
    for(Mask bad:{base+2,base+16,base+24,base-4}) {
        WorkgroupState failed(1,0);
        auto& wave=failed.Waves()[0];
        wave.SetScalar(4,Word(bad));
        wave.SetScalar(5,Word(bad>>32));
        wave.SetScalar(2,0xaaaaaaaa);
        wave.SetScalar(3,0xbbbbbbbb);
        EXPECT_EQ(failed.Run(compiled.code,64),Status::MemoryFault);
        EXPECT_EQ(wave.sgpr[2],0xaaaaaaaau);
        EXPECT_EQ(wave.sgpr[3],0xbbbbbbbbu);
    }
    auto relocated=compile(base+0x1000);
    ASSERT_TRUE(relocated);
    EXPECT_EQ(relocated.code[0].imm,compiled.code[0].imm+0x1000);
    EXPECT_EQ(relocated.code.back().imm,compiled.code.back().imm+0x1000);
}

TEST(VirtualGcn, VirtualShaderEngineRegisterFields) {
    using namespace Shader::Gcn;
    for(Word reg:{3u,4u,5u}) {
        for(Word offset=0;offset<32;++offset) {
            for(Word width=1;width<=32;++width) {
                GcnInst read{};
                read.opcode=Opcode::S_GETREG_B32;
                read.encoding=InstEncoding::SOPK;
                read.length=4;
                read.dst[0].field=OperandField::ScalarGPR;
                read.dst[0].code=0;
                read.control.sopk.simm=reg|(offset<<6)|((width-1)<<11);
                GcnInst halt{};
                halt.opcode=Opcode::S_ENDPGM;
                halt.length=4;
                const std::array source{read,halt};
                const auto compiled=CompileVirtualProgram(source);
                const bool valid=reg==4&&offset>=13&&offset+width<=15;
                ASSERT_EQ(bool(compiled),valid);
                if(valid) {
                    EXPECT_EQ(compiled.code[0].op,Op::SImm);
                    EXPECT_EQ(compiled.code[0].imm,0u);
                }
            }
        }
    }
}

TEST(VirtualGcn, LowersRelativeLdsSourceTwoInstructions) {
    using namespace Shader::Gcn;
    struct Case { Opcode opcode; AtomicFunction fn; bool wide; };
    const Case cases[]={
        {Opcode::DS_ADD_SRC2_U32,AtomicFunction::Add,false},
        {Opcode::DS_SUB_SRC2_U32,AtomicFunction::Sub,false},
        {Opcode::DS_RSUB_SRC2_U32,AtomicFunction::RSub,false},
        {Opcode::DS_INC_SRC2_U32,AtomicFunction::Inc,false},
        {Opcode::DS_DEC_SRC2_U32,AtomicFunction::Dec,false},
        {Opcode::DS_MIN_SRC2_I32,AtomicFunction::MinS,false},
        {Opcode::DS_MAX_SRC2_I32,AtomicFunction::MaxS,false},
        {Opcode::DS_MIN_SRC2_U32,AtomicFunction::MinU,false},
        {Opcode::DS_MAX_SRC2_U32,AtomicFunction::MaxU,false},
        {Opcode::DS_AND_SRC2_B32,AtomicFunction::And,false},
        {Opcode::DS_OR_SRC2_B32,AtomicFunction::Or,false},
        {Opcode::DS_XOR_SRC2_B32,AtomicFunction::Xor,false},
        {Opcode::DS_WRITE_SRC2_B32,AtomicFunction::Swap,false},
        {Opcode::DS_ADD_SRC2_U64,AtomicFunction::Add,true},
        {Opcode::DS_SUB_SRC2_U64,AtomicFunction::Sub,true},
        {Opcode::DS_RSUB_SRC2_U64,AtomicFunction::RSub,true},
        {Opcode::DS_INC_SRC2_U64,AtomicFunction::Inc,true},
        {Opcode::DS_DEC_SRC2_U64,AtomicFunction::Dec,true},
        {Opcode::DS_MIN_SRC2_I64,AtomicFunction::MinS,true},
        {Opcode::DS_MAX_SRC2_I64,AtomicFunction::MaxS,true},
        {Opcode::DS_MIN_SRC2_U64,AtomicFunction::MinU,true},
        {Opcode::DS_MAX_SRC2_U64,AtomicFunction::MaxU,true},
        {Opcode::DS_AND_SRC2_B64,AtomicFunction::And,true},
        {Opcode::DS_OR_SRC2_B64,AtomicFunction::Or,true},
        {Opcode::DS_XOR_SRC2_B64,AtomicFunction::Xor,true},
        {Opcode::DS_WRITE_SRC2_B64,AtomicFunction::Swap,true},
        {Opcode::DS_MIN_SRC2_F32,AtomicFunction::MinF,false},
        {Opcode::DS_MAX_SRC2_F32,AtomicFunction::MaxF,false},
        {Opcode::DS_MIN_SRC2_F64,AtomicFunction::MinF,true},
        {Opcode::DS_MAX_SRC2_F64,AtomicFunction::MaxF,true},
    };
    for(const auto& test:cases) {
        for(Word offset:{0u,4u,0x3ffeu,0x4000u,0x7ffeu}) {
            GcnInst ds{};
            ds.opcode=test.opcode;
            ds.encoding=InstEncoding::DS;
            ds.length=8;
            ds.src[0].field=OperandField::VectorGPR;
            ds.src[0].code=7;
            ds.control.ds.offset0=offset&255u;
            ds.control.ds.offset1=offset>>8;
            GcnInst end{};
            end.opcode=Opcode::S_ENDPGM;
            end.length=4;
            std::array source{ds,end};
            const auto compiled=CompileVirtualProgram(source);
            ASSERT_TRUE(compiled);
            ASSERT_EQ(compiled.code.size(),2u);
            EXPECT_EQ(compiled.code[0].op,Op::LdsSource2);
            EXPECT_EQ(compiled.code[0].a,7u);
            EXPECT_EQ(compiled.code[0].dst,0u);
            EXPECT_EQ(compiled.code[0].b,0u);
            EXPECT_EQ(compiled.code[0].imm,offset|(test.wide?LdsSource2Wide:0u)|
                       (Word(test.fn)<<LdsSource2FunctionShift));
            EXPECT_FALSE(compiled.uses_gds);
            source[0].control.ds.gds=true;
            const auto gds = CompileVirtualProgram(source);
            ASSERT_TRUE(gds);
            EXPECT_TRUE(gds.uses_gds && gds.writes_gds);
            ASSERT_EQ(gds.code.size(),2u);
            EXPECT_EQ(gds.code[0].op,test.wide?Op::GdsAccess64:Op::GdsAccess32);
            EXPECT_EQ(gds.code[0].a,compiled.code[0].a);
            EXPECT_EQ(gds.code[0].dst,0u);
            EXPECT_EQ(gds.code[0].b,0u);
            EXPECT_EQ(gds.code[0].imm, Mask{offset|GdsWrite} |
                      (Mask{GdsSource2Control(test.fn)}<<32));
            source[0].control.ds.offset1|=128u;
            const auto packed_gds = CompileVirtualProgram(source);
            ASSERT_TRUE(packed_gds);
            EXPECT_EQ(packed_gds.code[0].op,gds.code[0].op);
            EXPECT_EQ(packed_gds.code[0].a,7u);
            EXPECT_EQ(packed_gds.code[0].imm,Mask{GdsWrite} |
                      (Mask{GdsSource2Control(test.fn,true)}<<32));
            source[0].control.ds.gds=false;
            const auto packed_lds = CompileVirtualProgram(source);
            ASSERT_TRUE(packed_lds);
            EXPECT_EQ(packed_lds.code[0].op,Op::LdsSource2);
            EXPECT_EQ(packed_lds.code[0].a,7u);
            EXPECT_EQ(packed_lds.code[0].imm,LdsSource2AddressOffset |
                      (test.wide?LdsSource2Wide:0u) |
                      (Word(test.fn)<<LdsSource2FunctionShift));
        }
    }
}

TEST(VirtualGcn, LowersGdsWaveCounters) {
    using namespace Shader::Gcn;
    for(bool append:{false,true}) {
        for(Word offset:{0u,4u,0x1234u,0xfffcu}) {
            GcnInst ds{};
            ds.opcode=append?Opcode::DS_APPEND:Opcode::DS_CONSUME;
            ds.encoding=InstEncoding::DS;
            ds.length=8;
            ds.dst[0].field=OperandField::VectorGPR;
            ds.dst[0].code=9;
            ds.control.ds.gds=true;
            ds.control.ds.offset0=offset&255u;
            ds.control.ds.offset1=offset>>8;
            GcnInst end{};
            end.opcode=Opcode::S_ENDPGM;
            end.length=4;
            std::array source{ds,end};
            const auto compiled=CompileVirtualProgram(source);
            ASSERT_TRUE(compiled);
            ASSERT_EQ(compiled.code.size(),2u);
            EXPECT_TRUE(compiled.uses_gds&&compiled.writes_gds);
            EXPECT_EQ(compiled.code[0].op,Op::GdsAccess32);
            EXPECT_EQ(compiled.code[0].dst,9u);
            EXPECT_EQ(compiled.code[0].a,0u);
            EXPECT_EQ(compiled.code[0].b,0u);
            EXPECT_EQ(compiled.code[0].imm,offset|GdsWrite|GdsAtomic|GdsReturn|
                GdsWaveCounter|(Word(append?AtomicFunction::Add:AtomicFunction::Sub)<<GdsFunctionShift));
            source[0].control.ds.gds=false;
            EXPECT_FALSE(CompileVirtualProgram(source));
        }
    }
}

TEST(VirtualGcn, LowersOrderedGdsCountAndRejectsInvalidControls) {
    using namespace Shader::Gcn;
    const auto make_instruction = [](bool swap, Word stage, bool release, bool done) {
        GcnInst ds{};
        ds.opcode = Opcode::DS_ORDERED_COUNT;
        ds.encoding = InstEncoding::DS;
        ds.length = 8;
        ds.dst[0].field = OperandField::VectorGPR;
        ds.dst[0].code = 9;
        ds.src[0].field = OperandField::VectorGPR;
        ds.src[0].code = 7;
        ds.control.ds.gds = true;
        ds.control.ds.offset0 = 0x24;
        ds.control.ds.offset1 = static_cast<u8>((stage << 2) | (release ? 1u : 0u) |
                                                (done ? 2u : 0u) | (swap ? 0x10u : 0u));
        return ds;
    };
    GcnInst end{};
    end.opcode = Opcode::S_ENDPGM;
    end.length = 4;
    for (const auto [swap, stage, release, done] :
         {std::tuple{false, 0u, true, false}, std::tuple{true, 3u, true, true}}) {
        std::array source{make_instruction(swap, stage, release, done), end};
        const auto compiled = CompileVirtualProgram(source);
        ASSERT_TRUE(compiled);
        ASSERT_EQ(compiled.code.size(), 2u);
        EXPECT_TRUE(compiled.uses_gds && compiled.writes_gds && compiled.uses_ordered_gds);
        const Word function = static_cast<Word>(swap ? AtomicFunction::Swap : AtomicFunction::Add);
        const Word controls = GdsOrderedCount |
                              GdsOrderedControl(release, done, stage, swap);
        EXPECT_EQ(compiled.code[0].op, Op::GdsAccess32);
        EXPECT_EQ(compiled.code[0].dst, 9u);
        EXPECT_EQ(compiled.code[0].a, 7u);
        EXPECT_EQ(compiled.code[0].b, 0u);
        EXPECT_EQ(compiled.code[0].imm,
                  Mask{0x24u | GdsWrite | GdsAtomic | GdsReturn | (function << GdsFunctionShift)} |
                      (Mask{controls} << 32));
        EXPECT_TRUE(GdsOrderedStageMatches(compiled.code[0], stage));
        EXPECT_FALSE(GdsOrderedStageMatches(compiled.code[0], stage == 0 ? 1u : 0u));
    }

    for (Word failure = 0; failure < 4; ++failure) {
        auto ds = make_instruction(false, 0, true, false);
        if (failure == 0)
            ds.control.ds.gds = false;
        else if (failure == 1)
            ds.control.ds.offset0 |= 1u;
        else if (failure == 2)
            ds.control.ds.offset1 |= 0x20u;
        else
            ds = make_instruction(false, 0, false, true); // done requires release
        std::array source{ds, end};
        EXPECT_FALSE(CompileVirtualProgram(source)) << "invalid ordered control " << failure;
    }
}

TEST(VirtualGcn, LowersConditionalExchange128) {
    using namespace Shader::Gcn;
    GcnInst ds{};
    ds.opcode = Opcode::DS_CONDXCHG32_RTN_B128;
    ds.encoding = InstEncoding::DS;
    ds.length = 8;
    ds.dst[0].field = OperandField::VectorGPR;
    ds.dst[0].code = 8;
    ds.src[0].field = OperandField::VectorGPR;
    ds.src[0].code = 0;
    ds.src[1].field = OperandField::VectorGPR;
    ds.src[1].code = 4;
    ds.control.ds.offset0 = 12;
    GcnInst end{};
    end.opcode = Opcode::S_ENDPGM;
    end.length = 4;
    std::array source{ds, end};
    const auto compiled = CompileVirtualProgram(source);
    ASSERT_TRUE(compiled);
    ASSERT_EQ(compiled.code.size(), 2u);
    EXPECT_EQ(compiled.code[0].op, Op::LdsWideAccess);
    EXPECT_EQ(compiled.code[0].dst, 8u);
    EXPECT_EQ(compiled.code[0].a, 0u);
    EXPECT_EQ(compiled.code[0].b, 4u);
    EXPECT_EQ(compiled.code[0].imm,
              Mask{12u | (1u << 16) | (2u << 17) | (1u << 19) |
                   (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange) << 20)} |
                  (Mask{DataShareAtomicExtension(AtomicFunction::ConditionalExchange) |
                        LdsAtomicWide128}
                   << 32));
    ds.control.ds.gds = true;
    const auto gds = CompileVirtualProgram(std::array{ds, end});
    ASSERT_TRUE(gds);
    EXPECT_TRUE(gds.uses_gds && gds.writes_gds);
    EXPECT_EQ(gds.code[0].op, Op::GdsAccess64);
    EXPECT_EQ(gds.code[0].imm,
              Mask{GdsWrite | GdsAtomic | GdsReturn |
                   (EncodeDataShareAtomic(AtomicFunction::ConditionalExchange)
                    << GdsFunctionShift)} |
                  (Mask{GdsWideTransfer | GdsWide128 |
                        DataShareAtomicExtension(AtomicFunction::ConditionalExchange)}
                   << 32));
}

TEST(VirtualGcn, LowersSelectedHalfArithmeticAndPreservesOtherHalf) {
    using namespace Shader::Gcn;
    using Fn=Half16Function;
    const std::pair<Opcode,Fn> cases[]={
        {Opcode::V_ADD_F16,Fn::Add},{Opcode::V_SUB_F16,Fn::Sub},
        {Opcode::V_SUBREV_F16,Fn::SubReverse},{Opcode::V_MUL_F16,Fn::Mul},
        {Opcode::V_MIN_F16,Fn::Min},{Opcode::V_MAX_F16,Fn::Max},
        {Opcode::V_LDEXP_F16,Fn::Ldexp},{Opcode::V_MAD_F16,Fn::Mad},
        {Opcode::V_ADD_NC_U16,Fn::AddU},{Opcode::V_ADD_NC_I16,Fn::AddS},
        {Opcode::V_SUB_NC_I16,Fn::SubS},{Opcode::V_MAD_I16,Fn::MadS},
    };
    GcnInst halt{};
    halt.opcode=Opcode::S_ENDPGM;
    halt.length=4;
    for(const auto& [opcode,fn]:cases) {
        const Word count=Half16Ternary(fn)?3u:2u;
        for(Word selectors=0;selectors<(1u<<count);++selectors)
            for(bool high:{false,true})for(bool clamp:{false,true}) {
                GcnInst inst{};
                inst.opcode=opcode;
                inst.encoding=InstEncoding::VOP3;
                inst.length=8;
                inst.src_count=count;
                inst.dst_count=1;
                inst.dst[0].field=OperandField::VectorGPR;
                inst.dst[0].code=9;
                inst.dst[0].op_sel.op_sel=high;
                inst.dst[0].output_modifier.clamp=clamp;
                for(Word k=0;k<count;++k) {
                    inst.src[k].field=k==1?OperandField::ScalarGPR:OperandField::VectorGPR;
                    inst.src[k].code=k+2;
                    inst.src[k].op_sel.op_sel=(selectors&(1u<<k))!=0;
                    if(Half16FloatOperand(fn,k)) {
                        inst.src[k].input_modifier.abs=k==0;
                        inst.src[k].input_modifier.neg=k==0;
                    }
                }
                std::array source{inst,halt};
                const auto result=CompileVirtualProgram(source,12,false,0,{},{},{},{},12);
                ASSERT_TRUE(result);
                ASSERT_EQ(result.code.size(),2u);
                const auto& op=result.code.front();
                EXPECT_EQ(op.op,Op::Half16Alu);
                EXPECT_EQ(op.dst,9u);
                EXPECT_EQ(op.a,2u);
                EXPECT_EQ(op.b,3u);
                const Word flags=Word(op.imm);
                EXPECT_EQ(DecodeHalf16Function(flags),fn);
                EXPECT_EQ((flags>>13)&7u,selectors);
                EXPECT_EQ(bool(flags&Half16DestinationHigh),high);
                EXPECT_EQ(bool(flags&Half16Clamp),clamp);
                EXPECT_EQ((flags>>3)&15u,Half16Floating(fn)?12u:0u);
                EXPECT_EQ(Word(op.imm>>32),count==3?4u:0u);
                EXPECT_TRUE(Half16ControlValid(flags,Word(op.imm>>32)));
                source[0].dst[0].output_modifier.multiplier=2.f;
                EXPECT_FALSE(CompileVirtualProgram(source,12,false,0,{},{},{},{},12));
                source[0]=inst;
                if(Half16Floating(fn)) {
                    EXPECT_FALSE(CompileVirtualProgram(source));
                } else {
                    source[0].src[0].input_modifier.neg=true;
                    EXPECT_FALSE(CompileVirtualProgram(source));
                }
            }
    }
}

TEST(VirtualGcn, LowersPackedByteAndQuadSadInstructions) {
    using namespace Shader::Gcn;
    GcnInst halt{};
    halt.opcode=Opcode::S_ENDPGM;
    halt.length=4;
    const auto make=[&](Opcode opcode) {
        GcnInst inst{};
        inst.opcode=opcode;
        inst.encoding=InstEncoding::VOP3;
        inst.length=8;
        inst.src_count=3;
        inst.dst_count=1;
        inst.dst[0].field=OperandField::VectorGPR;
        inst.dst[0].code=12;
        for(Word k=0;k<3;++k) {
            inst.src[k].field=OperandField::VectorGPR;
            inst.src[k].code=4*k;
        }
        return inst;
    };
    const std::pair<Opcode,TernaryFunction> narrow[]={
        {Opcode::V_SAD_HI_U8,TernaryFunction::SadHigh8},
        {Opcode::V_MSAD_U8,TernaryFunction::MaskedSad8},
        {Opcode::V_LERP_U8,TernaryFunction::Lerp8},
    };
    for(const auto& [opcode,fn]:narrow) {
        std::array source{make(opcode),halt};
        const auto result=CompileVirtualProgram(source);
        ASSERT_TRUE(result);
        ASSERT_EQ(result.code.size(),2u);
        EXPECT_EQ(result.code[0].op,Op::VectorTernary);
        EXPECT_EQ(result.code[0].imm,TernaryControl(fn,OperandKind::Vector,
            OperandKind::Vector,OperandKind::Vector,8));
        source[0].src[1].input_modifier.neg=true;
        EXPECT_FALSE(CompileVirtualProgram(source));
    }
    const std::pair<Opcode,QuadSadFunction> wide[]={
        {Opcode::V_QSAD_PK_U16_U8,QuadSadFunction::Packed},
        {Opcode::V_MQSAD_PK_U16_U8,QuadSadFunction::MaskedPacked},
        {Opcode::V_MQSAD_U32_U8,QuadSadFunction::MaskedWide},
    };
    for(const auto& [opcode,fn]:wide)for(bool ref_vector:{false,true})
        for(bool accum_vector:{false,true}) {
            auto inst=make(opcode);
            inst.src[0].field=ref_vector?OperandField::VectorGPR:OperandField::ScalarGPR;
            inst.src[2].field=accum_vector?OperandField::VectorGPR:OperandField::ScalarGPR;
            const Word count=QuadSadWords(fn);
            inst.dst[0].code=VectorRegisters-count;
            std::array source{inst,halt};
            auto result=CompileVirtualProgram(source);
            ASSERT_TRUE(result);
            ASSERT_EQ(result.code.size(),2u);
            const auto& op=result.code[0];
            EXPECT_EQ(op.op,Op::VectorQuadSad);
            EXPECT_EQ(op.dst,VectorRegisters-count);
            EXPECT_EQ(op.a,0u);
            EXPECT_EQ(op.b,4u);
            const Word control=Word(fn)|(Word(ref_vector)<<2)|
                               (Word(OperandKind::Vector)<<3)|(Word(accum_vector)<<5);
            EXPECT_EQ(op.imm,Mask{8}|(Mask{control}<<32));
            source[0].dst[0].code++;
            EXPECT_FALSE(CompileVirtualProgram(source));
            source[0]=inst;
            source[0].src[2].code=accum_vector?VectorRegisters-count+1:ScalarRegisters-1;
            EXPECT_FALSE(CompileVirtualProgram(source));
            source[0]=inst;
            source[0].dst[0].output_modifier.clamp=true;
            EXPECT_FALSE(CompileVirtualProgram(source));
        }
}

TEST(VirtualGcn, LowersQuadMaskCompressionWithoutTreatingItAsWqm) {
    using namespace Shader::Gcn;
    GcnInst halt{};
    halt.opcode=Opcode::S_ENDPGM;
    halt.length=4;
    for(bool wide:{false,true}) {
        GcnInst inst{};
        inst.opcode=wide?Opcode::S_QUADMASK_B64:Opcode::S_QUADMASK_B32;
        inst.encoding=InstEncoding::SOP1;
        inst.length=4;
        inst.src_count=1;
        inst.dst_count=1;
        inst.src[0].field=OperandField::ScalarGPR;
        inst.src[0].code=0;
        inst.dst[0].field=OperandField::ScalarGPR;
        inst.dst[0].code=4;
        const std::array source{inst,halt};
        const auto result=CompileVirtualProgram(source);
        ASSERT_TRUE(result);
        EXPECT_EQ(result.code[0].op,wide?Op::PairAlu:Op::ScalarAlu);
        EXPECT_EQ(Word(result.code[0].imm)&255u,wide?Word(PairFunction::QuadMask):
                                                    Word(AluFunction::QuadMask));
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.SetScalar(0,0x10001001u);
        wave.SetScalar(1,0x00000010u);
        ASSERT_EQ(group.Run(result.code,8),Status::Halted);
        EXPECT_EQ(wave.sgpr[4],wide?0x289u:0x89u);
        if(wide)EXPECT_EQ(wave.sgpr[5],0u);
        EXPECT_TRUE(wave.scc_defined&&wave.scc);
    }
}

TEST(VirtualGcn, DecodesExplicitVop3CarryDestinations) {
    using namespace Shader::Gcn;
    using F=AluFunction;
    struct Case { OpcodeVOP3 encoding; Opcode opcode; F fn; };
    const Case cases[]={
        {OpcodeVOP3::V_ADD_I32,Opcode::V_ADD_I32,F::AddU},
        {OpcodeVOP3::V_SUB_I32,Opcode::V_SUB_I32,F::SubU},
        {OpcodeVOP3::V_SUBREV_I32,Opcode::V_SUBREV_I32,F::SubU},
        {OpcodeVOP3::V_ADDC_U32,Opcode::V_ADDC_U32,F::AddC},
        {OpcodeVOP3::V_SUBB_U32,Opcode::V_SUBB_U32,F::SubB},
        {OpcodeVOP3::V_SUBBREV_U32,Opcode::V_SUBBREV_U32,F::SubB},
    };
    for(const auto& test:cases)
        for(Word sdst:{0u,2u,16u,32u,64u,102u,106u}) {
            const bool reverse=test.opcode==Opcode::V_SUBREV_I32||
                               test.opcode==Opcode::V_SUBBREV_U32;
            const Word src2=VectorMaskReads(test.fn)?16u:0u;
            const u32 raw[]={0xd0000000u|(Word(test.encoding)<<17u)|(sdst<<8u)|3u,
                             256u|(257u<<9u)|(src2<<18u),0xbf810000u};
            GcnCodeSlice slice(raw,raw+std::size(raw));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice),decoder.decodeInstruction(slice)};
            ASSERT_EQ(decoded[0].opcode,test.opcode);
            EXPECT_FALSE(decoded[0].dst[0].op_sel.op_sel);
            for(Word k=0;k<3;++k)EXPECT_FALSE(decoded[0].src[k].op_sel.op_sel);
            const auto program=CompileVirtualProgram(decoded);
            ASSERT_TRUE(program) << sdst << " " << Word(test.encoding);
            ASSERT_EQ(program.code.size(),2u);
            const auto& op=program.code[0];
            EXPECT_EQ(op.op,Op::VectorMaskAlu);
            EXPECT_EQ(op.dst,3u);
            EXPECT_EQ(op.a,reverse?1u:0u);
            EXPECT_EQ(op.b,reverse?0u:1u);
            EXPECT_EQ(op.imm,VectorMaskAluControl(test.fn,OperandKind::Vector,OperandKind::Vector,
                VectorMaskReads(test.fn)?17u:0u,sdst==106u?0u:sdst+1u));
            auto malformed=decoded;
            malformed[0].dst[1].field=OperandField::ScalarGPR;
            malformed[0].dst[1].code=3;
            EXPECT_FALSE(CompileVirtualProgram(malformed));
        }
}

TEST(VirtualGcn, LowersHalfUnaryWithVop1AndVop3Modifiers) {
    using namespace Shader::Gcn;
    for(auto opcode:{Opcode::V_RCP_F16,Opcode::V_SQRT_F16})
        for(auto encoding:{InstEncoding::VOP1,InstEncoding::VOP3}) {
            GcnInst inst{};
            inst.opcode=opcode;inst.encoding=encoding;
            inst.src_count=inst.dst_count=1;
            inst.length=encoding==InstEncoding::VOP1?4:8;
            inst.dst[0].field=OperandField::VectorGPR;
            inst.dst[0].code=3;
            inst.src[0].field=OperandField::ScalarGPR;
            inst.src[0].code=2;
            const bool extended=encoding==InstEncoding::VOP3;
            inst.src[0].op_sel.op_sel=extended;
            inst.src[0].input_modifier.abs=extended;
            inst.dst[0].op_sel.op_sel=extended;
            GcnInst halt{};
            halt.opcode=Opcode::S_ENDPGM;halt.length=4;
            const std::array source{inst,halt};
            const auto result=CompileVirtualProgram(source,12,false,0,{},{},{},{},12);
            ASSERT_TRUE(result);
            const auto& op=result.code[0];
            EXPECT_EQ(op.op,Op::Half16Alu);
            EXPECT_EQ(op.a,2u);
            EXPECT_EQ(op.b,0u);
            EXPECT_EQ(Word(op.imm>>32),0u);
            EXPECT_EQ(DecodeHalf16Function(Word(op.imm)),opcode==Opcode::V_RCP_F16?
                      Half16Function::Reciprocal:Half16Function::Sqrt);
            WaveState wave(64);
            wave.exec=LaneBit(31)|LaneBit(32);
            wave.SetScalar(2,extended?0xc4000000u:0x4400u);
            for(Word lane:{31u,32u})wave.SetVector(3,lane,0xdeadbeefu);
            ASSERT_EQ(Shader::Virtual::Run(wave,result.code,8),Status::Halted);
            const Word value=opcode==Opcode::V_RCP_F16?0x3400u:0x4000u;
            for(Word lane:{31u,32u})
                EXPECT_EQ(wave.vgpr[3][lane],extended?(value<<16)|0xbeefu:0xdead0000u|value);
            EXPECT_FALSE(CompileVirtualProgram(source));
        }
}

TEST(VirtualGcn, WideMaskDestinationsShareEncodingContract) {
    using namespace Shader::Gcn;
    const Opcode cases[]={Opcode::V_CMP_EQ_U64,Opcode::V_CMP_LT_F64,
                          Opcode::V_MAD_U64_U32,Opcode::V_DIV_SCALE_F32,
                          Opcode::V_DIV_SCALE_F64};
    for(auto opcode:cases)for(Word destination:{0u,16u,102u}) {
        GcnInst inst{};
        inst.opcode=opcode;inst.encoding=InstEncoding::VOP3;inst.length=8;
        inst.dst[0].field=OperandField::VectorGPR;
        inst.dst[0].code=12;
        inst.dst[1].field=OperandField::ScalarGPR;
        inst.dst[1].code=destination;
        for(Word k=0;k<3;++k) {
            inst.src[k].field=OperandField::VectorGPR;
            inst.src[k].code=k*2;
        }
        inst.src_count=(opcode==Opcode::V_CMP_EQ_U64||opcode==Opcode::V_CMP_LT_F64)?2:3;
        inst.dst_count=2;
        GcnInst halt{};halt.opcode=Opcode::S_ENDPGM;halt.length=4;
        const std::array source{inst,halt};
        const auto result=CompileVirtualProgram(source,12,false,0,{},{},{},{},12);
        ASSERT_TRUE(result);
        const auto& op=result.code[0];
        switch(opcode) {
        case Opcode::V_CMP_EQ_U64:
            EXPECT_EQ(op.op,Op::Int64Compare);EXPECT_EQ(op.dst,destination+1);break;
        case Opcode::V_CMP_LT_F64:
            EXPECT_EQ(op.op,Op::Float64Compare);EXPECT_EQ(op.dst,destination+1);break;
        case Opcode::V_MAD_U64_U32:
            EXPECT_EQ(op.op,Op::Vector64Mad);EXPECT_EQ(Word(op.imm>>40),destination+1);break;
        case Opcode::V_DIV_SCALE_F32:
            EXPECT_EQ(op.op,Op::Float32Divide);EXPECT_EQ(Word(op.imm>>48),destination+1);break;
        case Opcode::V_DIV_SCALE_F64:
            EXPECT_EQ(op.op,Op::Float64Divide);EXPECT_EQ(Word(op.imm>>48),destination+1);break;
        default:FAIL();break;
        }
        auto malformed=source;malformed[0].dst[1].code=destination+1;
        EXPECT_FALSE(CompileVirtualProgram(malformed,12,false,0,{},{},{},{},12));
    }
}


TEST(VirtualGcn, InlineInverseTwoPiRetainsExactBinary32Bits) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0x7e0002f8u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    ASSERT_EQ(decoded[0].opcode, Opcode::V_MOV_B32);
    ASSERT_EQ(decoded[0].src[0].field, OperandField::Inv2Pi);
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    for (Word count : {1u, 32u, 33u, 64u}) {
        WaveState wave(count);
        ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 4), Status::Halted);
        EXPECT_EQ(wave.vector_defined[0], ValidMask(count));
        for (Word lane = 0; lane < count; ++lane)
            EXPECT_EQ(wave.vgpr[0][lane], 0x3e22f983u);
    }
}

namespace {
std::array<Shader::Gcn::GcnInst, 3> DecodeGeometryCopyFixture() {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xe0302008u, 0x80000100u, 0xf8000bf1u, 1u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    return {decoder.decodeInstruction(slice), decoder.decodeInstruction(slice),
            decoder.decodeInstruction(slice)};
}

Shader::Gcn::InstOperand CopyImmediate(Word value) {
    Shader::Gcn::InstOperand operand{};
    operand.field = Shader::Gcn::OperandField::LiteralConst;
    operand.code = value;
    return operand;
}

Shader::Gcn::InstOperand CopyRegister(Shader::Gcn::OperandField field, Word reg) {
    Shader::Gcn::InstOperand operand{};
    operand.field = field;
    operand.code = reg;
    return operand;
}

Shader::Gcn::GcnInst CopyMove(Word dst, Word src) {
    using namespace Shader::Gcn;
    GcnInst move{};
    move.opcode = Opcode::V_MOV_B32;
    move.encoding = InstEncoding::VOP1;
    move.length = 4;
    move.dst[0] = CopyRegister(OperandField::VectorGPR, dst);
    move.src[0] = CopyRegister(OperandField::VectorGPR, src);
    return move;
}
} // namespace

TEST(VirtualGcn, GeometryCopyFoldsConstantAddressArithmetic) {
    using namespace Shader::Gcn;
    using F = OperandField;
    struct Case {
        Opcode op;
        Word lhs, rhs, expected;
    };
    const Case cases[] = {
        {Opcode::S_ADD_U32, 0xffffffffu, 1, 0},
        {Opcode::S_ADD_U32, 64, 16, 80},
        {Opcode::S_ADD_I32, 0xfffffff0u, 32, 16},
        {Opcode::S_SUB_U32, 128, 32, 96},
        {Opcode::S_SUB_I32, 0, 0xfffffff0u, 16},
        {Opcode::S_MUL_I32, 8, 16, 128},
        {Opcode::S_MUL_I32, 0xffffffffu, 0xffffffffu, 1},
        {Opcode::S_AND_B32, 0xabcdu, 0xffu, 0xcdu},
        {Opcode::S_OR_B32, 0x10u, 0x80u, 0x90u},
        {Opcode::S_XOR_B32, 0xffu, 0x0fu, 0xf0u},
        {Opcode::S_LSHL_B32, 3, 5, 96},
        {Opcode::S_LSHR_B32, 0x80000000u, 28, 8},
        {Opcode::S_BFM_B32, 3, 4, 0x70u},
        {Opcode::S_NOT_B32, 0xfffffff7u, 0, 8},
    };
    for (const auto& item : cases) {
        auto fixture = DecodeGeometryCopyFixture();
        auto& load = fixture[0];
        load.control.mubuf.offset = 0;
        load.src[3] = CopyRegister(F::ScalarGPR, 8);
        GcnInst fold{};
        fold.opcode = item.op;
        fold.length = 4;
        fold.dst[0] = CopyRegister(F::ScalarGPR, 8);
        fold.src[0] = CopyImmediate(item.lhs);
        fold.src[1] = CopyImmediate(item.rhs);
        const std::array code{fold, fixture[0], fixture[1], fixture[2]};
        const auto mapping = ParseVirtualGeometryCopy(code);
        ASSERT_TRUE(mapping) << static_cast<unsigned>(item.op);
        ASSERT_EQ(mapping->size(), 1u);
        EXPECT_EQ(mapping->front().byte_offset, item.expected);
        EXPECT_EQ(mapping->front().target, 63u);
        EXPECT_EQ(mapping->front().component, 0u);
    }
}

TEST(VirtualGcn, GeometryCopyRejectsUnknownOrOverflowingAddressArithmetic) {
    using namespace Shader::Gcn;
    using F = OperandField;
    auto fixture = DecodeGeometryCopyFixture();
    fixture[0].src[3] = CopyRegister(F::ScalarGPR, 8);
    GcnInst fold{};
    fold.opcode = Opcode::S_ADD_U32;
    fold.length = 4;
    fold.dst[0] = CopyRegister(F::ScalarGPR, 8);
    fold.src[0] = CopyRegister(F::ScalarGPR, 9);
    fold.src[1] = CopyImmediate(0);
    EXPECT_FALSE(ParseVirtualGeometryCopy(
        std::array{fold, fixture[0], fixture[1], fixture[2]}));
    fold.src[0] = CopyImmediate(0xffffffffu);
    EXPECT_FALSE(ParseVirtualGeometryCopy(
        std::array{fold, fixture[0], fixture[1], fixture[2]}));
    for (auto opcode : {Opcode::S_LSHL_B32, Opcode::S_LSHR_B32}) {
        fold.opcode = opcode;
        fold.src[0] = CopyImmediate(1);
        fold.src[1] = CopyImmediate(32);
        EXPECT_FALSE(ParseVirtualGeometryCopy(
            std::array{fold, fixture[0], fixture[1], fixture[2]}));
    }
}

TEST(VirtualGcn, GeometryCopyTracksVectorMovesAndOverwrite) {
    using namespace Shader::Gcn;
    auto fixture = DecodeGeometryCopyFixture();
    fixture[1].src[0].code = 3;
    const auto copy = CopyMove(2, 1);
    const auto second = CopyMove(3, 2);
    const std::array code{fixture[0], copy, second, fixture[1], fixture[2]};
    const auto mapping = ParseVirtualGeometryCopy(code);
    ASSERT_TRUE(mapping);
    ASSERT_EQ(mapping->size(), 1u);
    EXPECT_EQ(mapping->front().byte_offset, 8u);
    // A different load into the original source must not change the
    // provenance already copied to another VGPR.
    auto overwrite = fixture[0];
    overwrite.control.mubuf.offset = 16;
    const auto preserved = ParseVirtualGeometryCopy(
        std::array{fixture[0], copy, overwrite, second, fixture[1], fixture[2]});
    ASSERT_TRUE(preserved);
    EXPECT_EQ(preserved->front().byte_offset, 8u);
    const auto unknown = CopyMove(2, 4);
    EXPECT_FALSE(ParseVirtualGeometryCopy(
        std::array{fixture[0], unknown, second, fixture[1], fixture[2]}));
}

TEST(VirtualGcn, GeometryCopyRejectsUnrepresentableRingAddressing) {
    using namespace Shader::Gcn;
    auto fixture = DecodeGeometryCopyFixture();
    for (Word mode = 0; mode < 5; ++mode) {
        auto bad = fixture;
        switch (mode) {
        case 0: bad[0].control.mubuf.idxen = false; break;
        case 1: bad[0].control.mubuf.offen = true; break;
        case 2: bad[0].src[0].code = 1; break;
        case 3: bad[0].control.mubuf.addr64 = true; break;
        case 4: bad[0].control.mubuf.tfe = true; break;
        }
        EXPECT_FALSE(ParseVirtualGeometryCopy(bad)) << mode;
    }
    const auto clobber = CopyMove(0, 1);
    EXPECT_FALSE(ParseVirtualGeometryCopy(
        std::array{fixture[0], clobber, fixture[0], fixture[1], fixture[2]}));
    // A second resource cannot be merged into the first ring map.
    auto other = fixture[0];
    other.src[2].code++;
    EXPECT_FALSE(ParseVirtualGeometryCopy(
        std::array{fixture[0], other, fixture[1], fixture[2]}));
    // Nor may the same descriptor be changed between loads.
    GcnInst change{};
    change.opcode = Opcode::S_MOV_B32;
    change.length = 4;
    change.dst[0] = CopyRegister(OperandField::ScalarGPR, fixture[0].src[2].code * 4);
    change.src[0] = CopyImmediate(1);
    EXPECT_FALSE(ParseVirtualGeometryCopy(
        std::array{fixture[0], change, fixture[0], fixture[1], fixture[2]}));
}

TEST(VirtualGcn, DecodesPairedLdsExchangeWithAliasedDestination) {
    using namespace Shader::Gcn;
    for (const bool wide : {false, true}) {
        for (const bool stride64 : {false, true}) {
            const Word width = wide ? 2u : 1u;
            const Word bytes = width * 4u;
            const Word offset = bytes * (stride64 ? 64u : 1u);
            const Word opcode = 46 + (wide ? 64 : 0) + (stride64 ? 1 : 0);
            // Offset0=0, offset1=1, address v0, data v2 and v4, destination v0.
            const u32 raw[] = {0xd8000100u | (opcode << 18), 0x00040200u, 0xbf810000u};
            GcnCodeSlice slice(raw, raw + std::size(raw));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
            const auto program = CompileVirtualProgram(decoded);
            ASSERT_TRUE(program) << opcode;
            ASSERT_EQ(program.code[0].op, Op::LdsTransfer);
            EXPECT_EQ(program.code[0].imm >> 32, 1u);

            WorkgroupState group(64, offset + bytes);
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(0) | LaneBit(40);
            for (Word k = 0; k < width; ++k) {
                ASSERT_TRUE(group.InitializeLds(k * 4, 10 + k));
                ASSERT_TRUE(group.InitializeLds(offset + k * 4, 20 + k));
            }
            for (Word lane : {0u, 40u}) {
                wave.SetVector(0, lane, 0);
                for (Word k = 0; k < width; ++k) {
                    wave.SetVector(2 + k, lane, 100 + lane + k);
                    wave.SetVector(4 + k, lane, 200 + lane + k);
                }
            }
            ASSERT_EQ(group.Run(program.code, 8), Status::Halted);
            for (Word k = 0; k < width; ++k) {
                EXPECT_EQ(wave.vgpr[k][0], 10 + k);
                EXPECT_EQ(wave.vgpr[width + k][0], 20 + k);
                EXPECT_EQ(wave.vgpr[k][40], 100 + k);
                EXPECT_EQ(wave.vgpr[width + k][40], 200 + k);
                EXPECT_EQ(group.LdsValue(k), 140 + k);
                EXPECT_EQ(group.LdsValue(offset / 4 + k), 240 + k);
            }
            EXPECT_FALSE(wave.vector_defined[0] & LaneBit(1));

            auto equal = decoded;
            equal[0].control.ds.offset1 = 0;
            EXPECT_FALSE(CompileVirtualProgram(equal));
            auto gds = decoded;
            gds[0].control.ds.gds = true;
            const auto gds_program = CompileVirtualProgram(gds);
            ASSERT_TRUE(gds_program);
            EXPECT_TRUE(gds_program.uses_gds && gds_program.writes_gds);
            EXPECT_EQ(gds_program.code[0].op, wide ? Op::GdsAccess64 : Op::GdsAccess32);
            EXPECT_EQ(gds_program.code[0].imm,
                      Mask{0x100u | GdsWrite | GdsAtomic | GdsReturn} |
                          (Mask{GdsPairControl(stride64, 4)} << 32));
            WorkgroupState gds_group(64, 0);
            auto& gw = gds_group.Waves()[0];
            gw.exec = LaneBit(0) | LaneBit(40);
            gw.m0 = offset + bytes;
            gw.m0_defined = true;
            std::vector<Word> backing((offset + bytes) / 4);
            for (Word k = 0; k < width; ++k) {
                backing[k] = 10 + k;
                backing[offset / 4 + k] = 20 + k;
            }
            for (Word lane : {0u, 40u}) {
                gw.SetVector(0, lane, 0);
                for (Word k = 0; k < width; ++k) {
                    gw.SetVector(2 + k, lane, 100 + lane + k);
                    gw.SetVector(4 + k, lane, 200 + lane + k);
                }
            }
            RawBufferView view{{}, backing, 0, ResourceKind::GdsAtomicSnapshot};
            ASSERT_EQ(gds_group.Run(gds_program.code, 8, &view), Status::Halted);
            for (Word k = 0; k < width; ++k) {
                EXPECT_EQ(gw.vgpr[k][0], 10 + k);
                EXPECT_EQ(gw.vgpr[width + k][0], 20 + k);
                EXPECT_EQ(gw.vgpr[k][40], 100 + k);
                EXPECT_EQ(gw.vgpr[width + k][40], 200 + k);
                EXPECT_EQ(backing[k], 140 + k);
                EXPECT_EQ(backing[offset / 4 + k], 240 + k);
            }
            gds[0].control.ds.offset1 = 0;
            EXPECT_FALSE(CompileVirtualProgram(gds));

            // A later lane's invalid address cannot commit an earlier exchange.
            WorkgroupState failed(64, offset + bytes);
            auto& fw = failed.Waves()[0];
            fw.exec = LaneBit(0) | LaneBit(40);
            for (Word k = 0; k < width; ++k) {
                ASSERT_TRUE(failed.InitializeLds(k * 4, 10 + k));
                ASSERT_TRUE(failed.InitializeLds(offset + k * 4, 20 + k));
            }
            for (Word lane : {0u, 40u}) {
                fw.SetVector(0, lane, lane == 0 ? 0 : offset + bytes);
                for (Word k = 0; k < width; ++k) {
                    fw.SetVector(2 + k, lane, 100 + k);
                    fw.SetVector(4 + k, lane, 200 + k);
                }
            }
            EXPECT_EQ(failed.Run(program.code, 8), Status::MemoryFault);
            for (Word k = 0; k < width; ++k) {
                EXPECT_EQ(failed.LdsValue(k), 10 + k);
                EXPECT_EQ(failed.LdsValue(offset / 4 + k), 20 + k);
            }
        }
    }
}

TEST(VirtualGcn, Binary64AtomicMinMaxOrderedBitPatterns) {
    constexpr Mask negative_inf = 0xfff0000000000000ull;
    constexpr Mask negative_one = 0xbff0000000000000ull;
    constexpr Mask negative_zero = 0x8000000000000000ull;
    constexpr Mask positive_zero = 0;
    constexpr Mask positive_one = 0x3ff0000000000000ull;
    constexpr Mask positive_inf = 0x7ff0000000000000ull;
    constexpr std::array ordered{negative_inf, negative_one, negative_zero,
                                 positive_zero, positive_one, positive_inf};
    for (std::size_t a = 0; a < ordered.size(); ++a) {
        for (std::size_t b = 0; b < ordered.size(); ++b) {
            ASSERT_TRUE(FloatAtomicWidthAdmissible(AtomicFunction::MinF, ordered[a], ordered[b], true));
            EXPECT_EQ(AtomicValue64(AtomicFunction::MinF, ordered[a], ordered[b], 0),
                      ordered[std::min(a, b)]);
            EXPECT_EQ(AtomicValue64(AtomicFunction::MaxF, ordered[a], ordered[b], 0),
                      ordered[std::max(a, b)]);
        }
    }
    for (Mask invalid : {Mask{1}, Mask{0x8000000000000001ull}, Mask{0x7ff8000000000000ull},
                         Mask{0xfff0000000000001ull}}) {
        EXPECT_FALSE(FloatAtomicWidthAdmissible(AtomicFunction::MinF, invalid, positive_one, true));
        EXPECT_FALSE(FloatAtomicWidthAdmissible(AtomicFunction::MaxF, positive_one, invalid, true));
        EXPECT_TRUE(FloatAtomicWidthAdmissible(AtomicFunction::Add, positive_one, invalid, true));
    }
}

TEST(VirtualGcn, DecodesBinary64LdsFloatingMinMax) {
    using namespace Shader::Gcn;
    for (bool maximum : {false, true}) {
        for (bool returns : {false, true}) {
            Word opcode = 82 + Word{maximum} + (returns ? 32u : 0u);
            const u32 raw[] = {0xd8000008u | (opcode << 18), 0x06000200u, 0xbf810000u};
            GcnCodeSlice slice(raw, raw + std::size(raw));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
            const auto program = CompileVirtualProgram(decoded);
            ASSERT_TRUE(program) << opcode;
            WorkgroupState group(64, 16);
            auto& wave = group.Waves()[0];
            wave.exec = LaneBit(0) | LaneBit(40);
            ASSERT_TRUE(group.InitializeLds(8, 0));
            ASSERT_TRUE(group.InitializeLds(12, 0x3ff00000u));
            for (Word lane : {0u, 40u}) {
                wave.SetVector(0, lane, 0);
                wave.SetVector(2, lane, 0);
                wave.SetVector(3, lane, lane == 0 ? 0xbff00000u : 0x40000000u);
                wave.SetVector(6, lane, 11);
                wave.SetVector(7, lane, 12);
            }
            ASSERT_EQ(group.Run(program.code, 8), Status::Halted);
            EXPECT_EQ(group.LdsValue(2), 0u);
            EXPECT_EQ(group.LdsValue(3), maximum ? 0x40000000u : 0xbff00000u);
            EXPECT_EQ(wave.vgpr[6][0], returns ? 0u : 11u);
            EXPECT_EQ(wave.vgpr[7][0], returns ? 0x3ff00000u : 12u);
            EXPECT_EQ(wave.vgpr[7][40], returns ? (maximum ? 0x3ff00000u : 0xbff00000u) : 12u);

            WorkgroupState invalid(64, 16);
            ASSERT_TRUE(invalid.InitializeLds(8, 0));
            ASSERT_TRUE(invalid.InitializeLds(12, 0x3ff00000u));
            auto& bad = invalid.Waves()[0];
            bad.exec = LaneBit(0) | LaneBit(40);
            for (Word lane : {0u, 40u}) {
                bad.SetVector(0, lane, 0);
                bad.SetVector(2, lane, 0);
                bad.SetVector(3, lane, lane == 0 ? 0xbff00000u : 0x7ff80000u);
            }
            EXPECT_EQ(invalid.Run(program.code, 8), Status::UndefinedInput);
            EXPECT_EQ(invalid.LdsValue(3), 0x3ff00000u);
        }
    }
}

TEST(VirtualGcn, DecodesBinary64LdsSourceTwoMinMax) {
    using namespace Shader::Gcn;
    for (bool maximum : {false, true}) {
        const Word opcode = 210 + Word{maximum};
        const u32 raw[] = {0xd8000002u | (opcode << 18), 0u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program) << opcode;
        WorkgroupState group(1, 16);
        auto& wave = group.Waves()[0];
        wave.SetVector(0, 0, 0);
        ASSERT_TRUE(group.InitializeLds(0, 0));
        ASSERT_TRUE(group.InitializeLds(4, 0x3ff00000u));
        ASSERT_TRUE(group.InitializeLds(8, 0));
        ASSERT_TRUE(group.InitializeLds(12, 0xbff00000u));
        ASSERT_EQ(group.Run(program.code, 8), Status::Halted);
        EXPECT_EQ(group.LdsValue(1), maximum ? 0x3ff00000u : 0xbff00000u);
        EXPECT_EQ(group.LdsValue(3), 0xbff00000u);
    }
}

TEST(VirtualGcn, DecodesCoarseTextureGradientProfile) {
    using namespace Shader::Gcn;
    for (u32 encoding = 104; encoding <= 111; ++encoding) {
        SCOPED_TRACE(encoding);
        const u32 raw[] = {0xf0000100u | (encoding << 18), 0x00400800u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        ASSERT_EQ(static_cast<u32>(decoded[0].opcode), encoding);
        const auto program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        ASSERT_EQ(program.code[0].op, Op::ImageLoad2D);
        const Word options = (encoding & 1u ? ImageShaderLodClamp : 0u) |
                             (encoding & 2u ? ImageDepthCompare : 0u) |
                             (encoding & 4u ? ImageTexelOffset : 0u);
        EXPECT_EQ(program.code[0].imm,
                  15u | 16u | ImageExplicitGradients | ImageCoarseGradients | options |
                      (8u << 8));
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, false));
    }
}

TEST(VirtualGcn, DecodesTrailingShaderLodClampVariants) {
    using namespace Shader::Gcn;
    struct Variant {
        Word encoding;
        Word flags;
        Word operands;
    };
    constexpr Word implicit = 65536u, gradient = ImageExplicitGradients;
    constexpr Word bias = ImageShaderLodBias, offset = ImageTexelOffset;
    constexpr Word depth = ImageDepthCompare, gather = ImageGather;
    constexpr Variant variants[] = {
        {33, implicit, 3},
        {35, gradient, 7},
        {38, implicit | bias, 4},
        {41, implicit | depth, 4},
        {43, gradient | depth, 8},
        {46, implicit | depth | bias, 5},
        {49, implicit | offset, 4},
        {51, gradient | offset, 8},
        {54, implicit | bias | offset, 5},
        {57, implicit | depth | offset, 5},
        {59, gradient | depth | offset, 9},
        {62, implicit | depth | bias | offset, 6},
        {65, implicit | gather, 3},
        {70, implicit | gather | bias, 4},
        {73, implicit | gather | depth, 4},
        {78, implicit | gather | depth | bias, 5},
        {81, implicit | gather | offset, 4},
        {86, implicit | gather | offset | bias, 5},
        {89, implicit | gather | offset | depth, 5},
        {94, implicit | gather | offset | depth | bias, 6},
    };
    for (const auto& variant : variants) {
        SCOPED_TRACE(variant.encoding);
        const u32 raw[] = {0xf0000100u | (variant.encoding << 18), 0x00400800u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        const auto program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        ASSERT_EQ(program.code[0].op, Op::ImageLoad2D);
        EXPECT_EQ(program.code[0].imm,
                  1u | 16u | ImageShaderLodClamp | variant.flags | (8u << 8));
        EXPECT_EQ(bool(CompileVirtualProgram(decoded, 12, false)), bool(variant.flags & gradient));
        decoded[0].src[0].code = 256 - variant.operands;
        EXPECT_TRUE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].src[0].code++;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].src[0].code = 0;
        decoded[0].control.mimg.unrm = true;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
    }
}

TEST(VirtualGcn, ExplicitGradientShaderLodClampSelectsTrailingMinimum) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xf0000100u | (35u << 18), 0x00400800u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    const auto program = CompileVirtualProgram(decoded, 12, false);
    ASSERT_TRUE(program);
    for (const Word clamp : {0u, 0x3f800000u, 0x40000000u, 0x7fc00000u}) {
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word reg = 0; reg < 8; ++reg)
            wave.SetScalar(reg, reg + 1);
        wave.SetScalar(8, 0);
        wave.SetScalar(9, 256u << 12);
        wave.SetScalar(10, 1u << 26);
        wave.SetScalar(11, 0);
        for (Word reg = 0; reg < 6; ++reg)
            wave.SetVector(reg, 0, 0);
        wave.SetVector(6, 0, clamp);
        wave.SetVector(8, 0, 0xdeadbeefu);
        Word data[] = {2, 1, 10, 0, 0, 0, 20, 0, 0, 0, 30, 0, 0, 0};
        RawBufferView bindings[] = {
            {{1, 2, 3, 4}, data, 0, ResourceKind::ImageLow},
            {{5, 6, 7, 8}, data, 4, ResourceKind::ImageHigh},
        };
        const auto status = group.Run(program.code, 8, std::span{bindings});
        if (clamp == 0 || clamp == 0x3f800000u) {
            EXPECT_EQ(status, Status::Halted);
            EXPECT_EQ(wave.vgpr[8][0], clamp ? 30u : 10u);
        } else {
            EXPECT_EQ(status, Status::UndefinedInput);
            EXPECT_EQ(wave.vgpr[8][0], 0xdeadbeefu);
        }
    }
}

TEST(VirtualGcn, MaskedOrAndFloatCompareAtomicAreDistinctFromIntegerCompare) {
    EXPECT_EQ(AtomicValue(AtomicFunction::MaskedOr, 0xf0u, 0x81u, 0xf0u), 0x81u);
    EXPECT_EQ(AtomicValue64(AtomicFunction::MaskedOr, 0xffff0000ffff0000ull,
                           0x100000002ull, 0xffff000000000000ull), 0x1ffff0002ull);
    EXPECT_EQ(AtomicValue(AtomicFunction::CmpSwapF, 0x80000000u, 0x3f800000u, 0), 0x3f800000u);
    EXPECT_EQ(AtomicValue(AtomicFunction::CmpSwap, 0x80000000u, 0x3f800000u, 0), 0x80000000u);
    EXPECT_EQ(AtomicValue64(AtomicFunction::CmpSwapF, 0x8000000000000000ull,
                           0x3ff0000000000000ull, 0), 0x3ff0000000000000ull);
    EXPECT_EQ(AtomicValue64(AtomicFunction::CmpSwapF, 0x3ff0000000000000ull, 0, 0),
              0x3ff0000000000000ull);
    EXPECT_FALSE(AtomicInputsAdmissible(AtomicFunction::CmpSwapF, 0, 0x3f800000u, 1, false));
    EXPECT_FALSE(AtomicInputsAdmissible(AtomicFunction::CmpSwapF, 0, 0, 0x7ff8000000000000ull, true));
}

TEST(VirtualGcn, DecodesMaskedOrAndFloatCompareLdsAllWidthsAndReturnForms) {
    using namespace Shader::Gcn;
    for (bool floating : {false, true}) {
        for (bool wide : {false, true}) {
            for (bool returns : {false, true}) {
                const Word opcode = (floating ? 17u : 12u) + (wide ? 64u : 0u) +
                                    (returns ? 32u : 0u);
                const u32 raw[] = {0xd8000000u | (opcode << 18), 0x06040200u, 0xbf810000u};
                GcnCodeSlice slice(raw, raw + std::size(raw));
                GcnDecodeContext decoder;
                const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
                const auto program = CompileVirtualProgram(decoded);
                ASSERT_TRUE(program) << opcode;
                EXPECT_EQ(program.code[0].imm >> 32, floating ? 2u : 1u);
                EXPECT_EQ(program.code[0].b, 4u);
                WorkgroupState group(64, 8);
                auto& wave = group.Waves()[0];
                wave.exec = LaneBit(0) | LaneBit(40);
                const Word old_lo = floating && wide ? 0 : floating ? 0x80000000u : 0xf0u;
                const Word old_hi = floating ? 0x80000000u : 0xffffu;
                ASSERT_TRUE(group.InitializeLds(0, old_lo));
                ASSERT_TRUE(group.InitializeLds(4, old_hi));
                for (Word lane : {0u, 40u}) {
                    wave.SetVector(0, lane, 0);
                    wave.SetVector(2, lane, floating ? 0u : 0xf0u);
                    wave.SetVector(3, lane, floating ? 0u : 0xffu);
                    wave.SetVector(4, lane, floating ? (wide ? 0u : 0x3f800000u) : 0x81u);
                    wave.SetVector(5, lane, floating ? 0x3ff00000u : 0x10000u);
                    wave.SetVector(6, lane, 77);
                    wave.SetVector(7, lane, 88);
                }
                ASSERT_EQ(group.Run(program.code, 8), Status::Halted);
                const Word result_lo = floating ? (wide ? 0u : 0x3f800000u) : 0x81u;
                const Word result_hi = floating ? 0x3ff00000u : 0x1ff00u;
                EXPECT_EQ(group.LdsValue(0), result_lo);
                EXPECT_EQ(group.LdsValue(1), wide ? result_hi : old_hi);
                EXPECT_EQ(wave.vgpr[6][0], returns ? old_lo : 77u);
                EXPECT_EQ(wave.vgpr[6][40], returns ? result_lo : 77u);
                EXPECT_EQ(wave.vgpr[7][0], returns && wide ? old_hi : 88u);
                EXPECT_EQ(wave.vgpr[7][40], returns && wide ? result_hi : 88u);
            }
        }
    }
}

TEST(VirtualGcn, DecodesBufferAndImageFloatCompareWithoutIntegerFallback) {
    using namespace Shader::Gcn;
    for (Word opcode : {62u, 94u}) {
        // Buffer atomics consume replacement followed by comparison.
        const u32 raw[] = {0xe0004000u | (opcode << 18), 0x80000800u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program) << opcode;
        EXPECT_EQ(program.code[0].op, opcode == 94 ? Op::BufferAtomic64 : Op::BufferAtomic32);
        EXPECT_EQ((program.code[0].imm >> 13) & 15u, 13u);
        EXPECT_EQ(DecodeBufferImageAtomic(13u), AtomicFunction::CmpSwapF);
    }
    const u32 raw[] = {0xf0000300u | (29u << 18), 0x00000800u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.code[0].op, Op::ImageAtomic2D);
    EXPECT_EQ(program.code[0].imm & 15u, 13u);
}

TEST(VirtualGcn, Binary64ReciprocalSqrtIntegerCandidateRounding) {
    using namespace Shader::Virtual::Float64;
    constexpr Bits one = 0x3ff0000000000000ull;
    constexpr Bits two = 0x4000000000000000ull;
    constexpr Bits quarter = 0x3fd0000000000000ull;
    constexpr Bits four = 0x4010000000000000ull;
    constexpr Bits half = 0x3fe0000000000000ull;
    for (Word mode : {12u, 13u, 14u, 15u}) {
        EXPECT_EQ(ReciprocalSqrt(one, mode), one);
        EXPECT_EQ(ReciprocalSqrt(four, mode), half);
        EXPECT_EQ(ReciprocalSqrt(quarter, mode), two);
        EXPECT_EQ(ReciprocalSqrt(0x0010000000000000ull, mode), 0x5fe0000000000000ull);
        EXPECT_EQ(ReciprocalSqrt(0, mode), Infinity);
        EXPECT_EQ(ReciprocalSqrt(Sign, mode), Sign | Infinity);
        EXPECT_EQ(ReciprocalSqrt(Infinity, mode), 0u);
        EXPECT_EQ(Eval(Function::ReciprocalSqrtClamp, 0, 0, mode), Infinity - 1);
        EXPECT_EQ(Eval(Function::ReciprocalSqrtClamp, Sign, 0, mode), Sign | (Infinity - 1));
        EXPECT_EQ(Eval(Function::ReciprocalClamp, 0, 0, mode), Infinity - 1);
        EXPECT_EQ(Eval(Function::ReciprocalClamp, Sign, 0, mode), Sign | (Infinity - 1));
        EXPECT_FALSE(AluAdmissible(Function::ReciprocalSqrt, Sign | one, 0, mode));
        EXPECT_FALSE(AluAdmissible(Function::ReciprocalSqrt, Infinity | 1, 0, mode));
    }
    EXPECT_EQ(ReciprocalSqrt(two, 12), 0x3fe6a09e667f3bcdull);
    EXPECT_EQ(ReciprocalSqrt(two, 13), 0x3fe6a09e667f3bcdull);
    EXPECT_EQ(ReciprocalSqrt(two, 14), 0x3fe6a09e667f3bccull);
    EXPECT_EQ(ReciprocalSqrt(two, 15), 0x3fe6a09e667f3bccull);
}

TEST(VirtualGcn, Binary64ReciprocalClampAndRsqrtDecodeAndUpperLanes) {
    using namespace Shader::Gcn;
    using F = Float64::Function;
    struct Case {
        Opcode opcode;
        Word encoding;
        F function;
        Mask input, result;
    };
    constexpr Case cases[] = {
        {Opcode::V_RCP_CLAMP_F64, 48, F::ReciprocalClamp, 0, 0x7fefffffffffffffull},
        {Opcode::V_RSQ_F64, 49, F::ReciprocalSqrt, 0x4000000000000000ull, 0x3fe6a09e667f3bcdull},
        {Opcode::V_RSQ_CLAMP_F64, 50, F::ReciprocalSqrtClamp, 0x8000000000000000ull,
         0xffefffffffffffffull},
    };
    for (const auto& c : cases) {
        for (bool vop3 : {false, true}) {
            const u32 raw[] = {vop3 ? (0xd0000002u | ((c.encoding + 384u) << 17))
                                   : (0x7e040100u | (c.encoding << 9)),
                               vop3 ? 0x00000100u : 0xbf810000u, 0xbf810000u};
            GcnCodeSlice slice(raw, raw + (vop3 ? 3 : 2));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
            ASSERT_EQ(decoded[0].opcode, c.opcode);
            const auto program = CompileVirtualProgram(decoded, 12, false, 0, {}, {}, {}, {}, 12);
            ASSERT_TRUE(program) << c.encoding;
            EXPECT_EQ(Float64::DecodeFunction(program.code[0].imm), c.function);
            WaveState wave(64);
            wave.exec = LaneBit(0) | LaneBit(32) | LaneBit(63);
            for (Word lane : {0u, 32u, 63u}) {
                wave.SetVector(0, lane, Word(c.input));
                wave.SetVector(1, lane, Word(c.input >> 32));
            }
            ASSERT_EQ(Shader::Virtual::Run(wave, program.code, 4), Status::Halted);
            for (Word lane : {0u, 32u, 63u})
                EXPECT_EQ(Mask{wave.vgpr[2][lane]} | (Mask{wave.vgpr[3][lane]} << 32), c.result);
        }
    }
}

TEST(VirtualGcn, ImageQueryLodPreservesClampedAndRawResultsAcrossUpperQuad) {
    using namespace Shader::Gcn;
    for (Word dmask : {1u, 2u, 3u}) {
        const u32 raw[] = {0xf0000000u | (96u << 18) | (dmask << 8),
                           0x00400800u, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        auto decoded = std::array{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode, Opcode::IMAGE_GET_LOD);
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, false));
        const auto program = CompileVirtualProgram(decoded, 12, true);
        ASSERT_TRUE(program);
        EXPECT_EQ(program.code[0].op, Op::ImageLoad2D);
        EXPECT_EQ(program.code[0].imm, dmask | 16u | 65536u | ImageQueryLod | (8u << 8));
        for (bool linear : {false, true}) {
            for (Word gradient : {0x3e800000u, 0x3f800000u, 0u}) {
                WorkgroupState group(64, 0);
                auto& wave = group.Waves()[0];
                wave.exec = LaneBit(0) | LaneBit(32);
                for (Word reg = 0; reg < 8; ++reg)
                    wave.SetScalar(reg, reg + 1);
                wave.SetScalar(8, 0);
                wave.SetScalar(9, 256u << 12);
                wave.SetScalar(10, ((linear ? 2u : 1u) << 26) | 128u);
                wave.SetScalar(11, 0);
                for (Word first : {0u, 32u}) {
                    for (Word i = 0; i < 4; ++i) {
                        wave.SetVector(0, first + i, (i & 1) ? gradient : 0u);
                        wave.SetVector(1, first + i, 0);
                        wave.SetVector(8, first + i, 0xdeadbeefu);
                        wave.SetVector(9, first + i, 0xcafebabeu);
                    }
                }
                Word data[] = {2, 1, 10, 0, 0, 0, 20, 0, 0, 0, 30, 0, 0, 0};
                RawBufferView bindings[] = {
                    {{1, 2, 3, 4}, data, 0, ResourceKind::ImageLow},
                    {{5, 6, 7, 8}, data, 4, ResourceKind::ImageHigh},
                };
                const auto status = group.Run(program.code, 8, std::span{bindings});
                if (!gradient) {
                    EXPECT_EQ(status, Status::UndefinedInput);
                    EXPECT_EQ(wave.vgpr[8][0], 0xdeadbeefu);
                    EXPECT_EQ(wave.vgpr[8][32], 0xdeadbeefu);
                    continue;
                }
                ASSERT_EQ(status, Status::Halted);
                const Word clamped = gradient == 0x3e800000u ? 0u : 0x3f800000u;
                const Word raw_lod = gradient == 0x3e800000u ? 0xbf000000u : 0x3fc00000u;
                for (Word lane : {0u, 32u}) {
                    Word dest = 8;
                    if (dmask & 1) EXPECT_EQ(wave.vgpr[dest++][lane], clamped);
                    if (dmask & 2) EXPECT_EQ(wave.vgpr[dest++][lane], raw_lod);
                }
            }
        }
        decoded[0].control.mimg.dmask = 4;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
        decoded[0].control.mimg.dmask = dmask;
        decoded[0].control.mimg.unrm = 1;
        EXPECT_FALSE(CompileVirtualProgram(decoded, 12, true));
    }
}

TEST(VirtualGcn, WrapAtomicPreservesOldValueAndSerializesAcrossHalfWaves) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xd8000000u | (52u << 18), 0x06040200u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    EXPECT_EQ(program.code[0].imm >> 32, 3u);
    EXPECT_EQ(program.code[0].b, 4u);

    for (const auto initial : {0u, 7u, 8u, 9u, 0xffffffffu}) {
        WorkgroupState group(64, 8);
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(0) | LaneBit(40);
        ASSERT_TRUE(group.InitializeLds(0, initial));
        wave.SetVector(0, 0, 0);
        wave.SetVector(0, 40, 0);
        wave.SetVector(2, 0, 8);
        wave.SetVector(2, 40, 5);
        wave.SetVector(4, 0, 3);
        wave.SetVector(4, 40, 2);
        wave.SetVector(6, 1, 0xdeadbeefu);
        const Word first = initial >= 8 ? initial - 8 : initial + 3;
        const Word second = first >= 5 ? first - 5 : first + 2;
        ASSERT_EQ(group.Run(program.code, 8), Status::Halted);
        EXPECT_EQ(wave.vgpr[6][0], initial);
        EXPECT_EQ(wave.vgpr[6][40], first);
        EXPECT_EQ(wave.vgpr[6][1], 0xdeadbeefu);
        EXPECT_EQ(group.LdsValue(0), second);
    }
}

TEST(VirtualGcn, WrapAtomicRejectsNonReturningAndWideEncodings) {
    using namespace Shader::Gcn;
    const u32 raw[] = {0xd8000000u | (52u << 18), 0x06040200u, 0xbf810000u};
    GcnCodeSlice slice(raw, raw + std::size(raw));
    GcnDecodeContext decoder;
    const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
    const auto program = CompileVirtualProgram(decoded);
    ASSERT_TRUE(program);
    for (const bool wide : {false, true}) {
        auto invalid = program.code;
        if (wide) {
            invalid[0].imm |= Mask{1} << 16;
        } else {
            invalid[0].imm &= ~(Mask{1} << 19);
        }
        WorkgroupState group(64, 8);
        auto& wave = group.Waves()[0];
        wave.exec = LaneBit(0);
        wave.SetVector(0, 0, 0);
        wave.SetVector(2, 0, 8);
        wave.SetVector(4, 0, 3);
        wave.SetVector(6, 0, 99);
        ASSERT_TRUE(group.InitializeLds(0, 7));
        EXPECT_EQ(group.Run(invalid, 8), Status::InvalidProgram);
        EXPECT_EQ(group.LdsValue(0), 7u);
        EXPECT_EQ(wave.vgpr[6][0], 99u);
    }
}

TEST(VirtualGcn, DecodesAllPackedImageTransfersWithoutConflatingDmaskAndComponents) {
    using namespace Shader::Gcn;
    struct Case {
        Word encoding;
        Opcode opcode;
        bool store;
        bool mip;
        bool sign;
    };
    const Case cases[] = {
        {2, Opcode::IMAGE_LOAD_PCK, false, false, false},
        {3, Opcode::IMAGE_LOAD_PCK_SGN, false, false, true},
        {4, Opcode::IMAGE_LOAD_MIP_PCK, false, true, false},
        {5, Opcode::IMAGE_LOAD_MIP_PCK_SGN, false, true, true},
        {10, Opcode::IMAGE_STORE_PCK, true, false, false},
        {11, Opcode::IMAGE_STORE_MIP_PCK, true, true, false},
    };
    for (const auto& c : cases) {
        for (Word dmask : {1u, 3u, 5u, 15u}) {
            const u32 raw[] = {0xf0000000u | (c.encoding << 18) | (dmask << 8),
                               0x00000800u, 0xbf810000u};
            GcnCodeSlice slice(raw, raw + std::size(raw));
            GcnDecodeContext decoder;
            const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
            ASSERT_EQ(decoded[0].opcode, c.opcode);
            const auto program = CompileVirtualProgram(decoded);
            ASSERT_TRUE(program);
            EXPECT_EQ(program.image_mask, 1u);
            EXPECT_EQ(program.write_image_mask, c.store ? 1u : 0u);
            EXPECT_EQ(program.code[0].op, c.store ? Op::ImageStore2D : Op::ImageLoad2D);
            EXPECT_EQ(program.code[0].imm, dmask | ImagePacked |
                      (c.mip ? ImageMipOperand : 0u) | (c.sign ? ImagePackedSigned : 0u));
        }
    }
}

TEST(VirtualGcn, SignedSopkImmediatePreservesNegativeValueAndOverflow) {
    using namespace Shader::Gcn;
    const auto run = [](u32 opcode, u32 immediate, u32 input, bool initial_scc) {
        // SOPK s0, simm16 followed by S_ENDPGM.
        const u32 raw[] = {0xb0000000u | (opcode << 23) | immediate, 0xbf810000u};
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        const std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        const auto program = CompileVirtualProgram(decoded);
        EXPECT_TRUE(program);
        WaveState wave(64);
        wave.SetScalar(0, input);
        wave.scc = initial_scc;
        wave.scc_defined = true;
        if (program) {
            EXPECT_EQ(Run(wave, program.code, 8), Status::Halted);
        }
        return std::pair{wave.sgpr[0], wave.scc};
    };
    for (const u32 immediate : {0u, 1u, 0x7fffu, 0x8000u, 0xffffu}) {
        const u32 signed_value = immediate & 0x8000u ? immediate | 0xffff0000u : immediate;
        for (const u32 input : {0u, 1u, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
            for (const bool scc : {false, true}) {
                SCOPED_TRACE(immediate);
                SCOPED_TRACE(input);
                SCOPED_TRACE(scc);
                const auto mov = run(0, immediate, input, scc);
                EXPECT_EQ(mov.first, signed_value);
                EXPECT_EQ(mov.second, scc);
                const auto cmov = run(2, immediate, input, scc);
                EXPECT_EQ(cmov.first, scc ? signed_value : input);
                EXPECT_EQ(cmov.second, scc);
                const auto add = run(15, immediate, input, scc);
                const u32 sum = input + signed_value;
                const bool overflow = ((input ^ sum) & (signed_value ^ sum) & 0x80000000u) != 0;
                EXPECT_EQ(add.first, sum);
                EXPECT_EQ(add.second, overflow);
                const auto mul = run(16, immediate, input, scc);
                EXPECT_EQ(mul.first, input * signed_value);
                EXPECT_EQ(mul.second, scc);
                const auto signed_equal = run(3, immediate, input, scc);
                const auto unsigned_equal = run(9, immediate, input, scc);
                EXPECT_EQ(signed_equal.first, input);
                EXPECT_EQ(unsigned_equal.first, input);
                EXPECT_EQ(signed_equal.second, input == signed_value);
                EXPECT_EQ(unsigned_equal.second, input == immediate);
            }
        }
    }
}

TEST(VirtualGcn, DecodesPairedGdsTransfersWithIndependentOffsets) {
    using namespace Shader::Gcn;
    struct Case {
        Word encoding;
        Opcode opcode;
        bool store;
        bool wide;
        bool stride64;
    };
    constexpr Case cases[] = {
        {14, Opcode::DS_WRITE2_B32, true, false, false},
        {15, Opcode::DS_WRITE2ST64_B32, true, false, true},
        {55, Opcode::DS_READ2_B32, false, false, false},
        {56, Opcode::DS_READ2ST64_B32, false, false, true},
        {78, Opcode::DS_WRITE2_B64, true, true, false},
        {79, Opcode::DS_WRITE2ST64_B64, true, true, true},
        {119, Opcode::DS_READ2_B64, false, true, false},
        {120, Opcode::DS_READ2ST64_B64, false, true, true},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.encoding);
        const u32 raw[] = {
            0xd8000000u | (test.encoding << 18) | (1u << 17) | (3u << 8) | 1u,
            2u | (4u << 8) | (8u << 16) | (12u << 24),
            0xbf810000u,
        };
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
        ASSERT_EQ(decoded[0].opcode, test.opcode);
        ASSERT_TRUE(decoded[0].control.ds.gds);
        const auto compiled = CompileVirtualProgram(decoded);
        ASSERT_TRUE(compiled);
        ASSERT_EQ(compiled.code.size(), 2u);
        EXPECT_TRUE(compiled.uses_gds);
        EXPECT_EQ(compiled.writes_gds, test.store);
        EXPECT_EQ(compiled.code[0].op, test.wide ? Op::GdsAccess64 : Op::GdsAccess32);
        EXPECT_EQ(compiled.code[0].a, 2u);
        EXPECT_EQ(compiled.code[0].b, test.store ? 4u : 0u);
        EXPECT_EQ(compiled.code[0].dst, test.store ? 0u : 12u);
        EXPECT_EQ(compiled.code[0].imm,
                  Mask{0x301u | (test.store ? GdsWrite : 0u)} |
                      (Mask{GdsPairControl(test.stride64, test.store ? 8u : 0u)} << 32));
        // LDS remains a separate address space and instruction family.
        auto lds = decoded;
        lds[0].control.ds.gds = false;
        const auto lds_program = CompileVirtualProgram(lds);
        ASSERT_TRUE(lds_program);
        EXPECT_FALSE(lds_program.uses_gds);
        EXPECT_EQ(lds_program.code[0].op, Op::LdsTransfer);
        // Equal offsets degenerate to a single hardware access. The
        // second destination's guest semantics are not yet certified.
        decoded[0].control.ds.offset1 = decoded[0].control.ds.offset0;
        EXPECT_FALSE(CompileVirtualProgram(decoded));
        decoded[0].control.ds.offset1 = 3;
        if (test.store) {
            decoded[0].src[2].code = VectorRegisters;
        } else {
            decoded[0].dst[0].code = VectorRegisters - 1;
        }
        EXPECT_FALSE(CompileVirtualProgram(decoded));
    }
}

TEST(VirtualGcn, DecodesExtendedAndNarrowGdsTransfers) {
    using namespace Shader::Gcn;
    struct Case { Word encoding; Opcode opcode; bool store; Word control; };
    const Case cases[] = {
        {29, Opcode::DS_WRITE_B8, true, GdsNarrowControl(false, false)},
        {30, Opcode::DS_WRITE_B16, true, GdsNarrowControl(true, false)},
        {57, Opcode::DS_READ_I8, false, GdsNarrowControl(false, true)},
        {58, Opcode::DS_READ_U8, false, GdsNarrowControl(false, false)},
        {59, Opcode::DS_READ_I16, false, GdsNarrowControl(true, true)},
        {60, Opcode::DS_READ_U16, false, GdsNarrowControl(true, false)},
        {222, Opcode::DS_WRITE_B96, true, GdsWideControl(3)},
        {223, Opcode::DS_WRITE_B128, true, GdsWideControl(4)},
        {254, Opcode::DS_READ_B96, false, GdsWideControl(3)},
        {255, Opcode::DS_READ_B128, false, GdsWideControl(4)},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.encoding);
        GcnInst ds{};
        ds.opcode = test.opcode;
        ds.encoding = InstEncoding::DS;
        ds.length = 8;
        ds.control.ds.gds = true;
        ds.control.ds.offset0 = 16;
        ds.control.ds.size = test.control & GdsWideTransfer ?
            (test.control & GdsWide128 ? 16 : 12) :
            (test.control & GdsNarrow16 ? 2 : 1);
        ds.src[0].field = OperandField::VectorGPR;
        ds.src[0].code = 2;
        ds.src[1].field = OperandField::VectorGPR;
        ds.src[1].code = 4;
        ds.dst[0].field = OperandField::VectorGPR;
        ds.dst[0].code = 12;
        GcnInst end{};
        end.opcode = Opcode::S_ENDPGM;
        end.length = 4;
        const auto program = CompileVirtualProgram(std::array{ds, end});
        ASSERT_TRUE(program);
        ASSERT_EQ(program.code.size(), 2u);
        EXPECT_TRUE(program.uses_gds);
        EXPECT_EQ(program.writes_gds, test.store);
        EXPECT_EQ(program.code[0].op, Op::GdsAccess32);
        EXPECT_EQ(program.code[0].a, 2u);
        EXPECT_EQ(program.code[0].b, test.store ? 4u : 0u);
        EXPECT_EQ(program.code[0].dst, test.store ? 0u : 12u);
        EXPECT_EQ(program.code[0].imm, Mask{16u | (test.store ? GdsWrite : 0u)} |
                  (Mask{test.control} << 32));
    }
}

TEST(VirtualGcn, DecodesGlobalWaveSynchronizationWithoutGdsMemory) {
    using namespace Shader::Gcn;
    struct Case { Word encoding; Opcode opcode; GwsFunction function; };
    constexpr Case cases[] = {
        {24, Opcode::DS_GWS_SEMA_RELEASE_ALL, GwsFunction::ReleaseAll},
        {25, Opcode::DS_GWS_INIT, GwsFunction::Init},
        {26, Opcode::DS_GWS_SEMA_V, GwsFunction::Signal},
        {27, Opcode::DS_GWS_SEMA_BR, GwsFunction::BulkSignal},
        {28, Opcode::DS_GWS_SEMA_P, GwsFunction::Acquire},
        {29, Opcode::DS_GWS_BARRIER, GwsFunction::Barrier},
    };
    for (const auto& test : cases) {
        for (Word offset : {0u, 1u, 31u, 63u}) {
            SCOPED_TRACE(test.encoding);
            const u32 raw[] = {
                0xd8000000u | (test.encoding << 18) | (1u << 17) | offset,
                7u << 8, 0xbf810000u,
            };
            GcnCodeSlice slice(raw, raw + std::size(raw));
            GcnDecodeContext decoder;
            std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
            ASSERT_EQ(decoded[0].opcode, test.opcode);
            ASSERT_TRUE(decoded[0].control.ds.gds);
            const auto program = CompileVirtualProgram(decoded);
            ASSERT_TRUE(program);
            EXPECT_TRUE(program.uses_gws);
            EXPECT_FALSE(program.uses_gds || program.writes_gds);
            ASSERT_EQ(program.code.size(), 2u);
            EXPECT_EQ(program.code[0].op, Op::Gws);
            EXPECT_EQ(program.code[0].a, GwsHasValue(test.function) ? 7u : 0u);
            EXPECT_EQ(program.code[0].dst, 0u);
            EXPECT_EQ(program.code[0].b, 0u);
            EXPECT_EQ(program.code[0].imm, GwsControl(test.function, offset));
            decoded[0].control.ds.gds = false;
            EXPECT_FALSE(CompileVirtualProgram(decoded));
            decoded[0].control.ds.gds = true;
            decoded[0].control.ds.offset1 = 1;
            EXPECT_FALSE(CompileVirtualProgram(decoded));
            decoded[0].control.ds.offset1 = 0;
            decoded[0].control.ds.offset0 = 64;
            EXPECT_FALSE(CompileVirtualProgram(decoded));
        }
    }
}

TEST(VirtualGcn, GwsDrainCertificateRequiresWaitcntOnEveryEntryPath) {
    using namespace Shader::Gcn;
    // A SOPP branch's displacement is relative to the following dword.
    // In the bypass case S_BRANCH reaches the DS directly, rather than
    // executing the adjacent LGKMCNT(0) first.
    for (bool bypass : {false, true}) {
        for (Word lgkm : {0u, 1u, 15u}) {
            const u32 raw[] = {
                bypass ? 0xbf820001u : 0xbf800000u,
                0xbf8c007fu | (lgkm << 8),
                0xd8000000u | (29u << 18) | (1u << 17) | 3u,
                7u << 8,
                0xbf810000u,
            };
            GcnCodeSlice slice(raw, raw + std::size(raw));
            GcnDecodeContext decoder;
            std::array decoded{decoder.decodeInstruction(slice), decoder.decodeInstruction(slice),
                               decoder.decodeInstruction(slice), decoder.decodeInstruction(slice)};
            ASSERT_EQ(decoded[1].opcode, Opcode::S_WAITCNT);
            ASSERT_EQ(decoded[2].opcode, Opcode::DS_GWS_BARRIER);
            const auto compiled = CompileVirtualProgram(decoded);
            ASSERT_TRUE(compiled);
            ASSERT_EQ(compiled.code[2].op, Op::Gws);
            EXPECT_EQ(DecodeGwsFunction(compiled.code[2].imm), GwsFunction::Barrier);
            EXPECT_EQ(compiled.code[2].imm & 63u, 3u);
            EXPECT_EQ(IsGwsMemoryBarrier(compiled.code[2]), !bypass && !lgkm);
        }
    }
}

TEST(VirtualGcn, DrainCertificateFollowsControlFlowJoinsAndLoops) {
    using namespace Shader::Gcn;
    constexpr u32 wait = 0xbf8c007fu;
    constexpr u32 partial_wait = 0xbf8c017fu;
    constexpr u32 nop = 0xbf800000u;
    constexpr u32 end = 0xbf810000u;
    constexpr u32 gws = 0xd8000000u | (29u << 18) | (1u << 17);
    constexpr u32 gds = 0xd8000000u | (13u << 18) | (1u << 17);
    const auto check = [&](std::span<const u32> raw, std::size_t barrier, bool expected) {
        GcnCodeSlice slice(raw.data(), raw.data() + raw.size());
        GcnDecodeContext decoder;
        std::vector<GcnInst> decoded;
        while (!slice.atEnd())
            decoded.push_back(decoder.decodeInstruction(slice));
        const auto program = CompileVirtualProgram(decoded);
        ASSERT_TRUE(program) << static_cast<int>(program.status) << " at " << program.byte_pc;
        ASSERT_LT(barrier, program.code.size());
        ASSERT_EQ(program.code[barrier].op, Op::Gws);
        EXPECT_EQ(IsGwsMemoryBarrier(program.code[barrier]), expected);
    };
    // Both legs drain before the join, even though the barrier is a
    // branch target and has no immediately preceding waitcnt.
    for (bool both : {false, true}) {
        const u32 diamond[] = {
            0xbf850002u, wait, 0xbf820001u, both ? wait : partial_wait,
            nop, gws, 7u << 8, end,
        };
        check(diamond, 5, both);
    }
    const u32 loop[] = {
        wait, nop, 0xbf85fffeu, gws, 7u << 8, end,
    };
    check(loop, 3, true);
    // A loop back-edge after an unclassified LDS/GDS request must
    // invalidate a fact that was initially true on the entry edge.
    const u32 loop_with_gds[] = {
        wait, nop, 0xbf850003u, gds, 4u << 8, 0xbf82fffbu,
        gws, 7u << 8, end,
    };
    check(loop_with_gds, 5, false);
    const u32 consecutive[] = {
        wait, gws, 7u << 8, gws, 7u << 8, end,
    };
    check(consecutive, 1, true);
    check(consecutive, 2, false);
}

TEST(VirtualGcn, SemaphoreSignalDrainCertificateRequiresEveryPredecessor) {
    using namespace Shader::Gcn;
    constexpr u32 wait = 0xbf8c007fu;
    constexpr u32 partial_wait = 0xbf8c017fu;
    constexpr u32 signal = 0xd8000000u | (26u << 18) | (1u << 17) | 2u;
    constexpr u32 acquire = 0xd8000000u | (28u << 18) | (1u << 17) | 2u;
    constexpr u32 end = 0xbf810000u;
    for (bool both : {false, true}) {
        const u32 raw[] = {
            0xbf850002u, wait, 0xbf820001u, both ? wait : partial_wait,
            signal, 0u, wait, acquire, 0u, end,
        };
        GcnCodeSlice slice(raw, raw + std::size(raw));
        GcnDecodeContext decoder;
        std::vector<GcnInst> decoded;
        while (!slice.atEnd())
            decoded.push_back(decoder.decodeInstruction(slice));
        const auto result = CompileVirtualProgram(decoded);
        ASSERT_TRUE(result);
        ASSERT_EQ(result.code.size(), 8u);
        ASSERT_EQ(result.code[4].op, Op::Gws);
        EXPECT_EQ(result.code[4].imm, GwsControl(GwsFunction::Signal, 2, both));
        EXPECT_EQ(result.code[6].imm, GwsControl(GwsFunction::Acquire, 2));
        EXPECT_FALSE(IsGwsMemoryBarrier(result.code[4]));
    }
}
