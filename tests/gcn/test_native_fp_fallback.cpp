// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>

#include <gtest/gtest.h>

#include "gcn/instructions.hpp"
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"

namespace {

bool NativeTranslationRequiresVirtualExecution(u64 raw_instruction) {
    const std::array words{static_cast<u32>(raw_instruction),
                           static_cast<u32>(raw_instruction >> 32)};
    Shader::Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
    Shader::Gcn::GcnDecodeContext decoder;
    const auto instruction = decoder.decodeInstruction(slice);

    Shader::Info info{};
    info.hw_stage = Shader::HwStage::Compute;
    info.sw_stage = Shader::SwStage::Compute;
    Shader::RuntimeInfo runtime_info{};
    runtime_info.Initialize(Shader::HwStage::Compute, Shader::SwStage::Compute);
    Shader::Profile profile{};
    Shader::Pools pools{};
    auto* block = pools.block_pool.Create(pools.inst_pool);

    Shader::Gcn::Translator translator(info, runtime_info, profile);
    translator.Translate(block, 0, Shader::IR::Condition::True,
                         std::span<const Shader::Gcn::GcnInst>{&instruction, 1});
    return info.translation_failed && info.requires_virtual_execution;
}

} // namespace

TEST(NativeFpFallback, DivisionInstructionsAreRejectedForVirtualExecution) {
    constexpr std::array opcodes{
        OpcodeVOP3::V_DIV_SCALE_F32,
        OpcodeVOP3::V_DIV_FMAS_F32,
        OpcodeVOP3::V_DIV_FIXUP_F32,
        OpcodeVOP3::V_DIV_SCALE_F64,
        OpcodeVOP3::V_DIV_FMAS_F64,
        OpcodeVOP3::V_DIV_FIXUP_F64,
    };

    for (const auto opcode : opcodes) {
        SCOPED_TRACE(static_cast<u32>(opcode));
        EXPECT_TRUE(NativeTranslationRequiresVirtualExecution(
            VOP3A(opcode, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).Get()));
    }
}

TEST(NativeFpFallback, Fp64SquareRootIsRejectedForVirtualExecution) {
    EXPECT_TRUE(NativeTranslationRequiresVirtualExecution(
        VOP1(OpcodeVOP1::V_SQRT_F64, VOperand8::V0, SOperand9::V1).Get()));
}

TEST(NativeFpFallback, PackedByteAccumulateIsRejectedForVirtualExecution) {
    EXPECT_TRUE(NativeTranslationRequiresVirtualExecution(
        VOP2(OpcodeVOP2::V_CVT_PKACCUM_U8_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1)
            .Get()));
}
