// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cmath>
#include <unordered_map>
#include <utility>

#include <gtest/gtest.h>
#include <half.hpp>
#include <spirv/unified1/spirv.hpp11>

#include "gcn_test_runner.hpp"
#include "instructions.hpp"
#include "shader_recompiler/frontend/control_flow_graph.h"
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"
#include "translator.hpp"
#include "video_core/amdgpu/regs_shader.h"

class GcnTest : public ::testing::Test {
protected:
    void SetUp() override {}

    void TearDown() override {}

    static void TearDownTestSuite() {
        gcn_test::Runner::DestroyInstance();
    }
};

struct F32x2 {
    float a;
    float b;
};

struct FrontFaceSpirvInfo {
    bool has_front_facing{};
    u32 select_count{};
    u32 true_value{};
    u32 false_value{};
};

FrontFaceSpirvInfo InspectFrontFaceSpirv(const std::vector<u32>& spirv) {
    FrontFaceSpirvInfo info{};
    if (spirv.size() < 5U) {
        ADD_FAILURE() << "SPIR-V header is truncated";
        return info;
    }

    std::unordered_map<u32, u32> constants;
    u32 true_value_id{};
    u32 false_value_id{};
    for (size_t offset = 5; offset < spirv.size();) {
        const u32 instruction = spirv[offset];
        const u32 word_count = instruction >> 16;
        const auto opcode = static_cast<spv::Op>(instruction & 0xffffU);
        if (word_count == 0U || offset + word_count > spirv.size()) {
            ADD_FAILURE() << "Malformed SPIR-V instruction at word " << offset;
            return info;
        }

        if (opcode == spv::Op::OpDecorate && word_count >= 4U &&
            spirv[offset + 2] == static_cast<u32>(spv::Decoration::BuiltIn) &&
            spirv[offset + 3] == static_cast<u32>(spv::BuiltIn::FrontFacing)) {
            info.has_front_facing = true;
        } else if (opcode == spv::Op::OpConstant && word_count == 4U) {
            constants.emplace(spirv[offset + 2], spirv[offset + 3]);
        } else if (opcode == spv::Op::OpSelect && word_count == 6U) {
            ++info.select_count;
            true_value_id = spirv[offset + 4];
            false_value_id = spirv[offset + 5];
        }
        offset += word_count;
    }

    if (info.select_count == 1U && constants.contains(true_value_id) &&
        constants.contains(false_value_id)) {
        info.true_value = constants.at(true_value_id);
        info.false_value = constants.at(false_value_id);
    }
    return info;
}

struct PullModelSpirvInfo {
    u32 bary_coord_khr_count{};
    u32 frag_coord_count{};
    u32 pull_model_amd_count{};
    u32 fragment_barycentric_khr_count{};
    u32 fmul_count{};
};

PullModelSpirvInfo InspectPullModelSpirv(const std::vector<u32>& spirv) {
    PullModelSpirvInfo info{};
    if (spirv.size() < 5U) {
        ADD_FAILURE() << "SPIR-V header is truncated";
        return info;
    }

    for (size_t offset = 5; offset < spirv.size();) {
        const u32 instruction = spirv[offset];
        const u32 word_count = instruction >> 16;
        const auto opcode = static_cast<spv::Op>(instruction & 0xffffU);
        if (word_count == 0U || offset + word_count > spirv.size()) {
            ADD_FAILURE() << "Malformed SPIR-V instruction at word " << offset;
            return info;
        }

        if (opcode == spv::Op::OpCapability && word_count >= 2U &&
            spirv[offset + 1] == static_cast<u32>(spv::Capability::FragmentBarycentricKHR)) {
            ++info.fragment_barycentric_khr_count;
        } else if (opcode == spv::Op::OpDecorate && word_count >= 4U &&
                   spirv[offset + 2] == static_cast<u32>(spv::Decoration::BuiltIn)) {
            const auto builtin = static_cast<spv::BuiltIn>(spirv[offset + 3]);
            switch (builtin) {
            case spv::BuiltIn::BaryCoordKHR:
                ++info.bary_coord_khr_count;
                break;
            case spv::BuiltIn::FragCoord:
                ++info.frag_coord_count;
                break;
            case spv::BuiltIn::BaryCoordPullModelAMD:
                ++info.pull_model_amd_count;
                break;
            default:
                break;
            }
        } else if (opcode == spv::Op::OpFMul) {
            ++info.fmul_count;
        }
        offset += word_count;
    }
    return info;
}

TEST_F(GcnTest, fragment_front_face_uses_float_sign_bits) {
    const auto info = InspectFrontFaceSpirv(TranslateFragmentFrontFaceToSpirv(false));

    EXPECT_TRUE(info.has_front_facing);
    EXPECT_EQ(info.select_count, 1U);
    EXPECT_EQ(info.true_value, 0x3f800000U);
    EXPECT_EQ(info.false_value, 0xbf800000U);
}

TEST_F(GcnTest, fragment_front_face_uses_all_bits) {
    const auto info = InspectFrontFaceSpirv(TranslateFragmentFrontFaceToSpirv(true));

    EXPECT_TRUE(info.has_front_facing);
    EXPECT_EQ(info.select_count, 1U);
    EXPECT_EQ(info.true_value, 1U);
    EXPECT_EQ(info.false_value, 0U);
}

TEST_F(GcnTest, khr_barycentrics_reconstruct_pull_model) {
    const auto info = InspectPullModelSpirv(TranslateFragmentPullModelToSpirv(false));

    EXPECT_EQ(info.bary_coord_khr_count, 1U);
    EXPECT_EQ(info.frag_coord_count, 1U);
    EXPECT_EQ(info.fragment_barycentric_khr_count, 1U);
    EXPECT_EQ(info.pull_model_amd_count, 0U);
    EXPECT_EQ(info.fmul_count, 2U);
}

TEST_F(GcnTest, amd_barycentrics_use_native_pull_model) {
    const auto info = InspectPullModelSpirv(TranslateFragmentPullModelToSpirv(true));

    EXPECT_EQ(info.pull_model_amd_count, 1U);
    EXPECT_EQ(info.frag_coord_count, 0U);
    EXPECT_EQ(info.bary_coord_khr_count, 0U);
    EXPECT_EQ(info.fmul_count, 0U);
}

TEST_F(GcnTest, interp_mov_selects_p10_p20_and_p0) {
    const auto p10 = TranslateFragmentInterpMovSelector(0, false, false);
    EXPECT_EQ(p10.attribute_indices, (std::vector<u32>{1U, 0U}));
    EXPECT_EQ(p10.fsub_count, 1U);

    const auto p20 = TranslateFragmentInterpMovSelector(1, false, false);
    EXPECT_EQ(p20.attribute_indices, (std::vector<u32>{2U, 0U}));
    EXPECT_EQ(p20.fsub_count, 1U);

    const auto p0 = TranslateFragmentInterpMovSelector(2, false, false);
    EXPECT_EQ(p0.attribute_indices, (std::vector<u32>{0U}));
    EXPECT_EQ(p0.fsub_count, 0U);
}

TEST_F(GcnTest, interp_mov_uses_vertex_values_only_for_passthrough_inputs) {
    for (const auto [flat_shade, offset5] :
         {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
        const auto p10 = TranslateFragmentInterpMovSelector(0, flat_shade, offset5);
        EXPECT_EQ(p10.attribute_indices, (std::vector<u32>{1U, 0U}));
        EXPECT_EQ(p10.fsub_count, 1U);
    }

    const auto p10 = TranslateFragmentInterpMovSelector(0, true, true);
    EXPECT_EQ(p10.attribute_indices, (std::vector<u32>{1U}));
    EXPECT_EQ(p10.fsub_count, 0U);
}

// Example
// TEST_F(GcnTest, test_name) {
//     // Runner sets the vulkan context
//     auto runner = gcn_test::Runner::instance().value();
//
//     // v_add_f32 v0, v0, v1
//     auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_ADD_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
//
//     // run<T> tells how to interpret the result (only 32bit as of now)
//     // the second argument is templated, it can be at most 4 u32s
//     // the data is accessible by the instruction in v0-4 and s0-4 (mirrored)
//     // the result has to be placed in v0
//     auto result = runner->run<float>(spirv, F32x2{1.5f, 6.0f});
//
//     EXPECT_TRUE(result.has_value());
//     EXPECT_EQ(*result, 7.5f);
// }

TEST_F(GcnTest, add_f32) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_ADD_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<float>(spirv, F32x2{1.5f, 6.0f});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 7.5f);
}

TEST_F(GcnTest, add_i32_carry_feeds_addc_u32) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 2> instructions{
        VOP2(OpcodeVOP2::V_ADD_I32, VOperand8::V1, SOperand9::S0, VOperand8::V1).Get(),
        VOP2(OpcodeVOP2::V_ADDC_U32, VOperand8::V0, SOperand9::S2, VOperand8::V3).Get(),
    };
    const auto spirv = TranslateToSpirv(instructions);

    const auto overflow = runner->run<u32>(spirv, std::array{0xffffffffU, 1U, 7U, 0U});
    ASSERT_TRUE(overflow.has_value());
    EXPECT_EQ(*overflow, 8U);

    const auto no_overflow = runner->run<u32>(spirv, std::array{2U, 1U, 7U, 0U});
    ASSERT_TRUE(no_overflow.has_value());
    EXPECT_EQ(*no_overflow, 7U);
}

TEST_F(GcnTest, add_nan) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_ADD_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<float>(spirv, F32x2{1.0f, std::numeric_limits<float>::quiet_NaN()});

    EXPECT_TRUE(result.has_value());
    EXPECT_TRUE(std::isnan(*result));
}

TEST_F(GcnTest, scalar_bitfield_extract_preserves_dword_boundaries) {
    auto runner = gcn_test::Runner::instance().value();
    const auto unsigned_high = TranslateToSpirv(std::array<u64, 2>{0x94840200u, 0x7e000205u});
    const auto signed_high = TranslateToSpirv(std::array<u64, 2>{0x95040200u, 0x7e000205u});
    const auto signed_dword = TranslateToSpirv(std::array<u64, 2>{0x94040200u, 0x7e000204u});

    const auto cross_dword = std::array{0x80000000u, 0x80000001u, (37u << 16) | 30u, 0u};
    EXPECT_EQ(runner->run<u32>(unsigned_high, cross_dword), 2u);
    EXPECT_EQ(runner->run<u32>(signed_high, cross_dword), 0xfffffffeu);
    EXPECT_EQ(runner->run<u32>(signed_high, std::array{0xffffffffu, 0xffffffffu, 63u, 0u}), 0u);
    EXPECT_EQ(runner->run<u32>(signed_dword, std::array{0x80000000u, 0u, (32u << 16) | 31u, 0u}),
              0xffffffffu);
}

TEST_F(GcnTest, vector_bitfield_extract_masks_immediates_and_bounds_fields) {
    auto runner = gcn_test::Runner::instance().value();
    const auto signed_field = TranslateToSpirv(
        VOP3A(OpcodeVOP3::V_BFE_I32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2)
            .Get());
    const auto unsigned_field = TranslateToSpirv(
        VOP3A(OpcodeVOP3::V_BFE_U32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2)
            .Get());
    const auto masked_width = TranslateToSpirv(
        VOP3A(OpcodeVOP3::V_BFE_U32, VOperand8::V0, SOperand9::V0, SOperand9::Const31,
              SOperand9::Const32).Get());
    const auto masked_offset = TranslateToSpirv(
        VOP3A(OpcodeVOP3::V_BFE_U32, VOperand8::V0, SOperand9::V0, SOperand9::Const32,
              SOperand9::Const1).Get());
    const auto operands = std::array{0x80000000u, 31u, 31u, 0u};
    EXPECT_EQ(runner->run<u32>(signed_field, operands), 0xffffffffu);
    EXPECT_EQ(runner->run<u32>(unsigned_field, operands), 1u);
    EXPECT_EQ(runner->run<u32>(masked_width, operands), 0u);
    EXPECT_EQ(runner->run<u32>(masked_offset, std::array{0x80000001u, 0u, 0u, 0u}), 1u);
}

using half = half_float::half;

struct F16x2 {
    half a;
    half b = half(0.0f);

    bool operator==(const F16x2& rhs) const = default;
};

static_assert(sizeof(F16x2) == sizeof(float));

TEST_F(GcnTest, add_f16) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_ADD_F16, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f)}, F16x2{half(1.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, F16x2{half(2.0f)});
}

TEST_F(GcnTest, add_f16_clamp) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ADD_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetClamp(true).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f)}, F16x2{half(1.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, F16x2{half(1.0f)}); //confirmed with neo
}

TEST_F(GcnTest, add_f16_neg) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ADD_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetNeg({true, true, false}).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f)}, F16x2{half(1.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ((*result).a, half(-2.0f)); //confirmed with neo
}

TEST_F(GcnTest, add_f16_opsel_hi) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ADD_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetOpSel({true, true, false, true}).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f), half(2.0f)}, F16x2{half(1.0f), half(2.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ((*result).a, half(1.0f));
    EXPECT_EQ((*result).b, half(4.0f));
}

TEST_F(GcnTest, sub_f16) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_SUB_F16, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(0.0f)}, F16x2{half(1.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, F16x2{half(-1.0f)}); //confirmed with neo
}

TEST_F(GcnTest, mul_legacy_nan) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_MUL_LEGACY_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<u32>(spirv, std::array{u32(0), u32(0x7fc00000)});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0);
}

TEST_F(GcnTest, mul_nan) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_MUL_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<float>(spirv, std::array{u32(0), u32(0x7fc00000)});

    EXPECT_TRUE(result.has_value());
    EXPECT_TRUE(std::isnan(*result));
}

TEST_F(GcnTest, min_legacy_nan) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_MIN_LEGACY_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<u32>(spirv, std::array{u32(0), u32(0x7fc00000)});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x7fc00000);
}

TEST_F(GcnTest, min_nan) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP2(OpcodeVOP2::V_MIN_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    auto result = runner->run<float>(spirv, std::array{u32(0), u32(0x7fc00000)});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0);
}

TEST_F(GcnTest, add3_u32_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ADD3_U32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).Get());
    auto result = runner->run<u32>(spirv, std::array{0, 1, 2});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 3);
}

TEST_F(GcnTest, add3_u32_2) {
    auto runner = gcn_test::Runner::instance().value();
    auto big = 2000000000;

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ADD3_U32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).Get());
    auto result = runner->run<u32>(spirv, std::array{big, big, big});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x65A0BC00);
}

TEST_F(GcnTest, add3_u32_3) {
    auto runner = gcn_test::Runner::instance().value();
    auto big = 2000000000;

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ADD3_U32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetClamp(true).Get());
    auto result = runner->run<u32>(spirv, std::array{big, big, big});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x65A0BC00);
}

TEST_F(GcnTest, add3_u32_4) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ADD3_U32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetNeg({1,0,0}).Get());
    auto result = runner->run<u32>(spirv, std::array{0, 1, 2});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x80000003);
}

TEST_F(GcnTest, or3_u32_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_OR3_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,3>{0xF0F0F0F0, 0x07070707, 0x11111111});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0xF7F7F7F7);
}

TEST_F(GcnTest, or3_u32_2) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_OR3_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).Get());
    auto result = runner->run<u32>(spirv, std::array{0x07070707, 0x11111111, 0x40404040});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x57575757);
}

TEST_F(GcnTest, or3_u32_3) {
    auto runner = gcn_test::Runner::instance().value();
    auto big = 2000000000;

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_OR3_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetClamp(true).Get());
    auto result = runner->run<u32>(spirv, std::array{0x07070707, 0x11111111, 0x40404040});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x57575757);
}

TEST_F(GcnTest, or3_u32_4) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_OR3_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetNeg({0,0,1}).Get());
    auto result = runner->run<u32>(spirv, std::array{0x07070707, 0x11111111, 0x40404040});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0xD7575757);
}

TEST_F(GcnTest, and_or_b32_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,3>{0xF0F0F0F0, 0x07070707, 0x11111111});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x11111111);
}

TEST_F(GcnTest, and_or_b32_2) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetOmod(Omod::Mul2).Get());
    auto result = runner->run<u32>(spirv, std::array{0x40404040, 0x40404040, 0x40404040});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x40404040);
}

TEST_F(GcnTest, and_or_b32_3) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetClamp(true).Get());
    auto result = runner->run<u32>(spirv, std::array{0x40404040, 0x40404040, 0x40404040});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x40404040);
}

TEST_F(GcnTest, and_or_b32_4) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetNeg({1,0,0}).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,3>{0x07070707, 0x11111111, 0xF0F0F0F0});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0xF1F1F1F1);
}

TEST_F(GcnTest, and_or_b32_5) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetNeg({1,0,0}).SetAbs({1,0,0}).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,3>{0x77777777, 0xB0B0B0B0, 0x11111111});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0xB1313131);
}

TEST_F(GcnTest, and_or_b32_6) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetOmod(Omod::Mul2).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,3>{0x40404040, 0xB0B0B0B0, 0x11111111});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x11111111);
}

TEST_F(GcnTest, and_or_b32_7) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetOmod(Omod::Div2).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,3>{0xB0B0B0B0, 0x77777777, 0x40404040});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x70707070);
}

TEST_F(GcnTest, and_or_b32_8) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_AND_OR_B32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetAbs({1,1,0}).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,3>{0xB0B0B0B0, 0x11111111, 0x11111111});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x11111111);
}

TEST_F(GcnTest, mad_mix_f32_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_MAD_MIX_F32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetOpSelHi({0}).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<float>(spirv, std::array{2.0f, 3.0f, 4.0f});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 10.0f);
}

TEST_F(GcnTest, mad_mix_f32_2) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_MAD_MIX_F32, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetOpSelHi({1,1,0}).SetOpSel({1,0,0}).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<float>(spirv, std::array<u32,3>{
        std::bit_cast<u32>(F16x2{half(44.0f), half(0.5f)}), std::bit_cast<u32>(F16x2{half(44.0f), half(0.5f)}), std::bit_cast<u32>(4.0f)}
    );

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 26.0f);
}

TEST_F(GcnTest, mad_mixlo_f16_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_MAD_MIXLO_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetOpSelHi({1,1,0}).SetOpSel({1,0,0}).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<F16x2>(spirv, std::array<u32,3>{
        std::bit_cast<u32>(F16x2{half(44.0f), half(0.5f)}), std::bit_cast<u32>(F16x2{half(44.0f), half(0.5f)}), std::bit_cast<u32>(4.0f)}
    );

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, (F16x2{half(26.0f), half(0.5f)}));
}

TEST_F(GcnTest, mad_mixhi_f16_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_MAD_MIXHI_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1, SOperand9::V2).SetOpSelHi({1,1,0}).SetOpSel({1,0,0}).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<F16x2>(spirv, std::array<u32,3>{
        std::bit_cast<u32>(F16x2{half(44.0f), half(0.5f)}), std::bit_cast<u32>(F16x2{half(44.0f), half(0.5f)}), std::bit_cast<u32>(4.0f)}
    );

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, (F16x2{half(44.0f), half(26.0f)}));
}

TEST_F(GcnTest, lshrrev_b16_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_LSHRREV_B16, VOperand8::V0, SOperand9::V0, SOperand9::V1).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,2>{0xFFFFFFF2, 0x88881000});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0xFFFF0400);
}

TEST_F(GcnTest, lshrrev_b16_2) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_LSHRREV_B16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetOpSel({0,0,0,1}).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,2>{0xFFFFFFF2, 0x88881000});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x0400FFF2);
}

TEST_F(GcnTest, lshrrev_b16_3) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_LSHRREV_B16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetOpSel({0,1,0,0}).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,2>{0xFFFFFFF2, 0x88881000});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0xFFFF2222);
}

TEST_F(GcnTest, lshlrev_b16_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_LSHLREV_B16, VOperand8::V0, SOperand9::V0, SOperand9::V1).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,2>{0xFFFFFFF3, 0x88888888});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0xFFFF4440);
}

TEST_F(GcnTest, ashrrev_i16_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3A(OpcodeVOP3::V_ASHRREV_I16, VOperand8::V0, SOperand9::V0, SOperand9::V1).Get());
    auto result = runner->run<u32>(spirv, std::array<u32,2>{0x1234FFF3, 0x88888888});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x1234F111);
}

TEST_F(GcnTest, pk_add_f16_1) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f), half(2.0f)}, F16x2{half(3.0f), half(4.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, (F16x2{half(4.0f), half(6.0f)}));
}

TEST_F(GcnTest, pk_add_f16_2) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::Const0, SOperand9::ConstInv2Pi).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<u32>(spirv, 0U);

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x00003118);
}

TEST_F(GcnTest, pk_add_f16_3) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::Const0, SOperand9::ConstInv2Pi).SetOpSel({0,1,1}).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<u32>(spirv, 0U);

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0);
}

TEST_F(GcnTest, pk_add_f16_4) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::Const0p5, SOperand9::Const0p5).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<u32>(spirv, 0U);

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x3C00);
}

TEST_F(GcnTest, pk_add_f16_5) {
    auto runner = gcn_test::Runner::instance().value();

    auto inst = VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::Const0, SOperand9::ConstInv2Pi).SetOpSelHi({0,0,0}).Get();
    auto spirv = TranslateToSpirv(inst);
    auto result = runner->run<u32>(spirv, 0U);

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x31183118);
}

TEST_F(GcnTest, pk_add_f16_neg_lo) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetNeg({1,1,0}).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f), half(2.0f)}, F16x2{half(3.0f), half(4.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, (F16x2{half(-4.0f), half(6.0f)}));
}

TEST_F(GcnTest, pk_add_f16_neg_hi) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetNegHi({1,1,0}).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f), half(2.0f)}, F16x2{half(3.0f), half(4.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, (F16x2{half(4.0f), half(-6.0f)}));
}

TEST_F(GcnTest, pk_add_f16_op_sel_reversed) {
    auto runner = gcn_test::Runner::instance().value();

    auto spirv = TranslateToSpirv(VOP3P(OpcodeVOP3P::V_PK_ADD_F16, VOperand8::V0, SOperand9::V0, SOperand9::V1).SetOpSel({1,1,1}).SetOpSelHi({0,0,0}).Get());
    auto result = runner->run<F16x2>(spirv, std::array{F16x2{half(1.0f), half(2.0f)}, F16x2{half(3.0f), half(4.0f)}});

    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(*result, (F16x2{half(6.0f), half(4.0f)}));
}

TEST_F(GcnTest, addk_i32_overflow_scc) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 3> instructions{
        SOPK(OpcodeSOPK::S_ADDK_I32, SOperand7::S0, 0xffff).Get(),
        SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S0, SOperand8::Const1, SOperand8::Const0).Get(),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
    };
    const auto spirv = TranslateToSpirv(instructions);
    auto overflow = runner->run<u32>(spirv, std::array{0x80000000U, 0U, 0U, 0U});
    ASSERT_TRUE(overflow.has_value());
    EXPECT_EQ(*overflow, 1U);

    auto no_overflow = runner->run<u32>(spirv, std::array{5U, 0U, 0U, 0U});
    ASSERT_TRUE(no_overflow.has_value());
    EXPECT_EQ(*no_overflow, 0U);
}

TEST_F(GcnTest, bitcmp1_b64_bit32) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 3> instructions{
        SOPC(OpcodeSOPC::S_BITCMP1_B64, SOperand8::S0, SOperand8::S2).Get(),
        SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S0, SOperand8::Const1, SOperand8::Const0).Get(),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
    };
    const auto spirv = TranslateToSpirv(instructions);

    auto result = runner->run<u32>(spirv, std::array{0U, 1U, 32U, 0U});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, 1U);
}

TEST_F(GcnTest, subb_u32_clears_vcc) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 3> instructions{
        VOP2(OpcodeVOP2::V_SUB_I32, VOperand8::V1, SOperand9::S0, VOperand8::V1).Get(),
        VOP2(OpcodeVOP2::V_SUBB_U32, VOperand8::V1, SOperand9::S2, VOperand8::V3).Get(),
        VOP2(OpcodeVOP2::V_ADDC_U32, VOperand8::V0, SOperand9::Const0, VOperand8::V3).Get(),
    };
    const auto spirv = TranslateToSpirv(instructions);

    auto result = runner->run<u32>(spirv, std::array{0U, 1U, 5U, 0U});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0U);
}

TEST_F(GcnTest, subb_u32_scc_wrap) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 4> instructions{
        SOP2(OpcodeSOP2::S_ADD_U32, SOperand7::S3, SOperand8::S0, SOperand8::S1).Get(),
        SOP2(OpcodeSOP2::S_SUBB_U32, SOperand7::S3, SOperand8::Const0, SOperand8::S2).Get(),
        SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S0, SOperand8::Const1, SOperand8::Const0).Get(),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
    };
    const auto spirv = TranslateToSpirv(instructions);

    auto result = runner->run<u32>(spirv, std::array{0xffffffffU, 1U, 0xffffffffU, 0U});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, 1U);
}

TEST_F(GcnTest, addc_u32_clears_scc) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 4> instructions{
        SOP2(OpcodeSOP2::S_ADD_U32, SOperand7::S3, SOperand8::S0, SOperand8::S1).Get(),
        SOP2(OpcodeSOP2::S_ADDC_U32, SOperand7::S3, SOperand8::Const0, SOperand8::Const0).Get(),
        SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S0, SOperand8::Const1, SOperand8::Const0).Get(),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
    };
    const auto spirv = TranslateToSpirv(instructions);

    auto result = runner->run<u32>(spirv, std::array{0xffffffffU, 1U, 0U, 0U});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0U);
}

TEST_F(GcnTest, addc_u32_result_uses_scc) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 3> instructions{
        SOP2(OpcodeSOP2::S_ADD_U32, SOperand7::S1, SOperand8::S0, SOperand8::S1).Get(),
        SOP2(OpcodeSOP2::S_ADDC_U32, SOperand7::S0, SOperand8::S2, SOperand8::S3).Get(),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
    };
    const auto spirv = TranslateToSpirv(instructions);

    auto overflow = runner->run<u32>(spirv, std::array{0xffffffffU, 1U, 7U, 0U});
    ASSERT_TRUE(overflow.has_value());
    EXPECT_EQ(*overflow, 8U);

    auto no_overflow = runner->run<u32>(spirv, std::array{2U, 1U, 7U, 0U});
    ASSERT_TRUE(no_overflow.has_value());
    EXPECT_EQ(*no_overflow, 7U);
}

TEST_F(GcnTest, pack_half_uses_fixed_round_toward_zero) {
    auto runner = gcn_test::Runner::instance().value();
    const auto pack =
        VOP2(OpcodeVOP2::V_CVT_PKRTZ_F16_F32, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get();
    const auto spirv = TranslateToSpirv(pack);
    const std::array cases{
        std::array{0x3f801fffu, 0xbf801fffu, 0xbc003c00u},
        std::array{0x7f7fffffu, 0xff800000u, 0xfc007bffu},
        std::array{0x7f800001u, 0x33800000u, 0x00017e00u},
        std::array{0x80000000u, 0x337fffffu, 0x00008000u},
        std::array{0x387fffffu, 0x38800000u, 0x040003ffu},
    };
    for (const auto& [low, high, expected] : cases) {
        const auto result = runner->run<u32>(spirv, std::array{low, high, 0u, 0u});
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(*result, expected);
    }
}

TEST_F(GcnTest, narrow_half_uses_guest_rounding_direction) {
    auto runner = gcn_test::Runner::instance().value();
    const auto narrow = VOP1(OpcodeVOP1::V_CVT_F16_F32, VOperand8::V0, SOperand9::V0).Get();
    struct HalfCase {
        u32 bits;
        std::array<u32, 4> expected;
    };
    constexpr std::array cases{
        HalfCase{0x3f801000u, {0x3c00u, 0x3c01u, 0x3c00u, 0x3c00u}},
        HalfCase{0xbf801000u, {0xbc00u, 0xbc00u, 0xbc01u, 0xbc00u}},
        HalfCase{0x477ff000u, {0x7c00u, 0x7c00u, 0x7bffu, 0x7bffu}},
        HalfCase{0xff7fffffu, {0xfc00u, 0xfbffu, 0xfc00u, 0xfbffu}},
        HalfCase{0x387fffffu, {0x0400u, 0x0400u, 0x03ffu, 0x03ffu}},
        HalfCase{0x00000001u, {0u, 1u, 0u, 0u}},
        HalfCase{0x80000000u, {0x8000u, 0x8000u, 0x8000u, 0x8000u}},
        HalfCase{0x7f800001u, {0x7e00u, 0x7e00u, 0x7e00u, 0x7e00u}},
    };
    for (u32 mode = 0; mode < 4; ++mode) {
        const auto spirv = TranslateToSpirv(narrow, static_cast<AmdGpu::FpRoundMode>(mode));
        for (const auto& [bits, expected] : cases) {
            SCOPED_TRACE(mode);
            SCOPED_TRACE(bits);
            const auto result = runner->run<u32>(spirv, std::array{bits, 0u, 0u, 0u});
            ASSERT_TRUE(result.has_value());
            EXPECT_EQ(*result, expected[mode]);
        }
    }
}

TEST_F(GcnTest, widen_half_preserves_subnormals_and_applies_sign_modifiers) {
    auto runner = gcn_test::Runner::instance().value();
    const auto widen = VOP1(OpcodeVOP1::V_CVT_F32_F16, VOperand8::V0, SOperand9::V0).Get();
    const auto spirv = TranslateToSpirv(widen);
    const std::array cases{
        std::array{0x12348001u, 0xb3800000u},
        std::array{0x432103ffu, 0x387fc000u},
        std::array{0x12348000u, 0x80000000u},
        std::array{0x43217c00u, 0x7f800000u},
        std::array{0xfffffc01u, 0xffc02000u},
    };
    for (const auto& [bits, expected] : cases) {
        const auto result = runner->run<u32>(spirv, std::array{bits, 0u, 0u, 0u});
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(*result, expected);
    }

    auto absolute =
        VOP3A(OpcodeVOP3::V_CVT_F32_F16, VOperand8::V0, SOperand9::V0, SOperand9::S0);
    absolute.SetAbs({true, false, false});
    auto negative = absolute;
    negative.SetNeg({true, false, false});
    const std::array input{0xbc00u, 0u, 0u, 0u};
    const auto positive_result = runner->run<u32>(TranslateToSpirv(absolute.Get()), input);
    const auto negative_result = runner->run<u32>(TranslateToSpirv(negative.Get()), input);
    ASSERT_TRUE(positive_result.has_value());
    ASSERT_TRUE(negative_result.has_value());
    EXPECT_EQ(*positive_result, 0x3f800000u);
    EXPECT_EQ(*negative_result, 0xbf800000u);
}

TEST_F(GcnTest, pack_integer_saturates_each_operand) {
    auto runner = gcn_test::Runner::instance().value();
    const auto pack = [](OpcodeVOP2 opcode) {
        return TranslateToSpirv(VOP2(opcode, VOperand8::V0, SOperand9::V0, VOperand8::V1).Get());
    };
    const auto unsigned_spirv = pack(OpcodeVOP2::V_CVT_PK_U16_U32);
    const auto signed_spirv = pack(OpcodeVOP2::V_CVT_PK_I16_I32);
    const std::array cases{
        std::array{0x10000u, 0x1234u, 0x1234ffffu, 0x12347fffu},
        std::array{0xffff7fffu, 0x8000u, 0x8000ffffu, 0x7fff8000u},
        std::array{0x7fffu, 0xffffffffu, 0xffff7fffu, 0xffff7fffu},
        std::array{0u, 0xffffu, 0xffff0000u, 0x7fff0000u},
    };
    for (const auto& [low, high, unsigned_expected, signed_expected] : cases) {
        const std::array input{low, high, 0u, 0u};
        const auto packed_unsigned = runner->run<u32>(unsigned_spirv, input);
        const auto packed_signed = runner->run<u32>(signed_spirv, input);
        ASSERT_TRUE(packed_unsigned.has_value());
        ASSERT_TRUE(packed_signed.has_value());
        EXPECT_EQ(*packed_unsigned, unsigned_expected);
        EXPECT_EQ(*packed_signed, signed_expected);
    }
}

TEST_F(GcnTest, scalar_immediate_compare_extends_by_signedness) {
    auto runner = gcn_test::Runner::instance().value();
    const auto compare = [](OpcodeSOPK opcode) {
        const std::array<u64, 3> instructions{
            SOPK(opcode, SOperand7::S0, 0xffffu).Get(),
            SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S1, SOperand8::Const1, SOperand8::Const0)
                .Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S1).Get(),
        };
        return TranslateToSpirv(instructions);
    };
    const auto signed_spirv = compare(OpcodeSOPK::S_CMPK_EQ_I32);
    const auto unsigned_spirv = compare(OpcodeSOPK::S_CMPK_EQ_U32);
    for (u32 input : {0xffffu, 0xffffffffu}) {
        const auto result_signed = runner->run<u32>(signed_spirv, std::array{input, 0u, 0u, 0u});
        const auto result_unsigned =
            runner->run<u32>(unsigned_spirv, std::array{input, 0u, 0u, 0u});
        ASSERT_TRUE(result_signed.has_value());
        ASSERT_TRUE(result_unsigned.has_value());
        EXPECT_EQ(*result_signed, u32{input == 0xffffffffu});
        EXPECT_EQ(*result_unsigned, u32{input == 0xffffu});
    }
}

TEST_F(GcnTest, floor_f64_literal_is_high_dword) {
    auto runner = gcn_test::Runner::instance().value();
    if (!runner->supports_float64()) {
        GTEST_SKIP() << "shaderFloat64 is not supported";
    }
    const u64 floor_literal =
        VOP1(OpcodeVOP1::V_FLOOR_F64, VOperand8::V0, SOperand9::LiteralConstant).Get() |
        (u64{0xc0040000U} << 32);
    const std::array<u64, 1> low{floor_literal};
    const std::array<u64, 2> high{
        floor_literal,
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::V1).Get(),
    };

    auto result_lo = runner->run<u32>(TranslateToSpirv(low), std::array{0U, 0U, 0U, 0U});
    auto result_hi = runner->run<u32>(TranslateToSpirv(high), std::array{0U, 0U, 0U, 0U});
    ASSERT_TRUE(result_lo.has_value());
    ASSERT_TRUE(result_hi.has_value());
    EXPECT_EQ(*result_lo, 0U);
    EXPECT_EQ(*result_hi, 0xc0080000U);
}

using Shader::Gcn::OpcodeDS;

static u64 EncodeDs(OpcodeDS opcode, u32 data = 0, u32 dst = 0, u32 offset = 8) {
    constexpr u32 address_vgpr = 4;
    return u64{0xd8000000u | (static_cast<u32>(opcode) << 18) | offset} |
           (u64{address_vgpr} << 32) | (u64{data} << 40) | (u64{dst} << 56);
}

TEST_F(GcnTest, scalar_sign_extension_uses_the_low_byte_or_halfword) {
    auto runner = gcn_test::Runner::instance().value();
    constexpr OpcodeSOP1 opcodes[] = {OpcodeSOP1::S_SEXT_I32_I8, OpcodeSOP1::S_SEXT_I32_I16};
    const auto test = [&](OpcodeSOP1 opcode, u32 input, u32 expected) {
        const std::array<u64, 2> instructions{
            SOP1(opcode, SOperand7::S0, SOperand8::S0).Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
        };
        const auto actual = runner->run<u32>(TranslateToSpirv(instructions),
                                             std::array{input, 0u, 0u, 0u});
        ASSERT_TRUE(actual.has_value());
        EXPECT_EQ(*actual, expected);
    };
    test(opcodes[0], 0x12348080u, 0xffffff80u);
    test(opcodes[0], 0x1234807fu, 0x7fu);
    test(opcodes[1], 0x12348080u, 0xffff8080u);
    test(opcodes[1], 0xffff7fffu, 0x7fffu);
}

TEST_F(GcnTest, image_atomic_subtract_uses_one_atomic_add_with_negated_operand) {
    using namespace Shader;
    const u32 raw[] = {0xf0483100u, 0x00000200u};
    Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
    Gcn::GcnDecodeContext decoder;
    const auto decoded = decoder.decodeInstruction(slice);
    Info info{};
    info.hw_stage = HwStage::Compute;
    info.sw_stage = SwStage::Compute;
    RuntimeInfo runtime{};
    runtime.Initialize(HwStage::Compute, SwStage::Compute);
    const Profile profile{};
    Pools pools{};
    auto* block = pools.block_pool.Create(pools.inst_pool);
    Gcn::Translator translator(info, runtime, profile);
    translator.EmitPrologue(block);
    translator.TranslateInstruction(decoded);

    const auto& instructions = block->Instructions();
    const auto is_atomic_add = [](const IR::Inst& inst) {
        return inst.GetOpcode() == IR::Opcode::ImageAtomicIAdd32;
    };
    const auto atomic = std::ranges::find_if(instructions, is_atomic_add);
    ASSERT_NE(atomic, instructions.end());
    EXPECT_EQ(std::ranges::count_if(instructions, is_atomic_add), 1);
    const auto* delta = atomic->Arg(2).Inst();
    ASSERT_NE(delta, nullptr);
    EXPECT_EQ(delta->GetOpcode(), IR::Opcode::ISub32);
    EXPECT_EQ(delta->Arg(0).U32(), 0u);
}

TEST_F(GcnTest, data_share_nop_leaves_registers_unmodified_without_lds) {
    auto runner = gcn_test::Runner::instance().value();
    const auto spirv = TranslateToSpirv(EncodeDs(OpcodeDS::DS_NOP, 0, 0, 0));
    const auto result = runner->run<u32>(spirv, std::array{0x12345678u, 0u, 0u, 0u});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, 0x12345678u);
}

TEST_F(GcnTest, lds_wide_atomics_preserve_high_bits_and_return_old_value) {
    auto runner = gcn_test::Runner::instance().value();
    if (!runner->supports_shared_int64_atomics()) {
        GTEST_SKIP() << "shaderSharedInt64Atomics is not supported";
    }

    struct AtomicCase {
        OpcodeDS opcode;
        u64 initial;
        u64 operand;
        u64 stored;
    };
    constexpr std::array cases{
        AtomicCase{OpcodeDS::DS_ADD_RTN_U64, 0xffffffffu, 3u, 0x100000002ull},
        AtomicCase{OpcodeDS::DS_SUB_RTN_U64, 0x100000000ull, 2u, 0xfffffffeu},
        AtomicCase{OpcodeDS::DS_RSUB_RTN_U64, 0x100000001ull, 2u, 0xffffffff00000001ull},
        AtomicCase{OpcodeDS::DS_INC_RTN_U64, 0x100000000ull, 0x100000000ull, 0u},
        AtomicCase{OpcodeDS::DS_DEC_RTN_U64, 0u, 0x100000004ull, 0x100000004ull},
        AtomicCase{OpcodeDS::DS_MIN_RTN_I64, 3u, 0x8000000000000004ull, 0x8000000000000004ull},
        AtomicCase{OpcodeDS::DS_MAX_RTN_I64, 0x8000000000000004ull, 3u, 3u},
        AtomicCase{OpcodeDS::DS_MIN_RTN_U64, 3u, 0x8000000000000004ull, 3u},
        AtomicCase{OpcodeDS::DS_MAX_RTN_U64, 3u, 0x8000000000000004ull, 0x8000000000000004ull},
        AtomicCase{OpcodeDS::DS_AND_RTN_B64, 0xf0f000001f1full, 0xff000000ff00ull, 0xf00000001f00ull},
        AtomicCase{OpcodeDS::DS_OR_RTN_B64, 0xf000000001ull, 0xf000000002ull, 0xf000000003ull},
        AtomicCase{OpcodeDS::DS_XOR_RTN_B64, 0xf000000000ull, 0xf100000002ull, 0x100000002ull},
    };

    for (const auto& [opcode, initial, operand, stored] : cases) {
        SCOPED_TRACE(static_cast<u32>(opcode));
        const std::array<u64, 4> instructions{
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V4, SOperand9::Const0).Get(),
            EncodeDs(OpcodeDS::DS_WRITE_B64, 0),
            EncodeDs(opcode, 2, 8),
            EncodeDs(OpcodeDS::DS_READ_B64, 0, 10),
        };
        const auto result = runner->run<std::array<u64, 2>>(
            TranslateLdsToSpirv(instructions), std::array{initial, operand});
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(*result, (std::array{initial, stored}));
    }
}

TEST_F(GcnTest, lds_wide_transfers_with_proven_address) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u32, 4> data{0x01234567u, 0x89abcdefu, 0xffffffffu, 0x76543210u};
    for (const bool wide128 : {false, true}) {
        SCOPED_TRACE(wide128);
        const std::array<u64, 5> instructions{
            SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, SOperand8::ConstNeg1).Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V4, SOperand9::Const0).Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V11, SOperand9::Const7).Get(),
            EncodeDs(wide128 ? OpcodeDS::DS_WRITE_B128 : OpcodeDS::DS_WRITE_B96, 0, 0, 16),
            EncodeDs(wide128 ? OpcodeDS::DS_READ_B128 : OpcodeDS::DS_READ_B96, 0, 8, 16),
        };
        auto expected = data;
        if (!wide128) {
            expected[3] = 7;
        }
        const auto result = runner->run<std::array<u32, 4>>(
            TranslateLdsToSpirv(instructions), data);
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(*result, expected);
    }
}

TEST(NativeShaderAdmission, LdsWideAffineAddresses) {
    using namespace Shader;
    struct Case {
        std::array<u32, 3> dims;
        u32 lds_bytes;
        SOperand9 shift;
        SOperand8 m0;
        bool set_m0;
        bool store;
        bool wide128;
        bool gds;
        bool valid;
    };
    const std::array cases{
        Case{{64, 1, 1}, 1024, SOperand9::Const4, SOperand8::ConstNeg1, true, true, true,
             false, true},
        Case{{64, 1, 1}, 1024, SOperand9::Const4, SOperand8::ConstNeg1, true, true, false,
             false, true},
        Case{{64, 1, 1}, 1024, SOperand9::Const4, SOperand8::ConstNeg1, true, false, true,
             false, true},
        Case{{64, 2, 1}, 1024, SOperand9::Const4, SOperand8::ConstNeg1, true, true, true,
             false, false},
        Case{{64, 1, 1}, 1024, SOperand9::Const3, SOperand8::ConstNeg1, true, true, true,
             false, false},
        Case{{64, 1, 1}, 1008, SOperand9::Const4, SOperand8::ConstNeg1, true, true, false,
             false, false},
        Case{{64, 1, 1}, 1024, SOperand9::Const4, SOperand8::Const32, true, true, true,
             false, false},
        Case{{64, 1, 1}, 1024, SOperand9::Const4, SOperand8::ConstNeg1, false, true, true,
             false, false},
        Case{{64, 1, 1}, 1024, SOperand9::Const4, SOperand8::ConstNeg1, true, true, true,
             true, false},
    };
    for (u32 i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& test = cases[i];
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.props.num_allocated_vgprs = 16;
        runtime.hw.cs.workgroup_size = test.dims;
        runtime.hw.cs.shared_memory_size = test.lds_bytes;
        const Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        std::vector<Gcn::GcnInst> decoded;
        Gcn::GcnDecodeContext decoder;
        const auto append = [&](u64 raw) {
            const std::array<u32, 2> words{static_cast<u32>(raw), static_cast<u32>(raw >> 32)};
            Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
            decoded.push_back(decoder.decodeInstruction(slice));
        };
        if (test.set_m0) {
            append(SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, test.m0).Get());
        }
        append(VOP2(OpcodeVOP2::V_LSHLREV_B32, VOperand8::V4, test.shift, VOperand8::V0).Get());
        const auto op = test.store
                            ? (test.wide128 ? OpcodeDS::DS_WRITE_B128 : OpcodeDS::DS_WRITE_B96)
                            : (test.wide128 ? OpcodeDS::DS_READ_B128 : OpcodeDS::DS_READ_B96);
        append(EncodeDs(op, 8, 8, 0) | (test.gds ? (1u << 17) : 0u));
        translator.Translate(block, 0, IR::Condition::True, decoded);
        translator.EmitPrologue(block);
        translator.ValidateLdsAccesses(std::span{&block, 1});
        ASSERT_EQ(info.translation_failed, !test.valid);
        if (!test.valid) {
            continue;
        }
        const auto count = std::ranges::count_if(block->Instructions(), [&](const IR::Inst& inst) {
            return inst.GetOpcode() == (test.store ? IR::Opcode::WriteSharedU32
                                                  : IR::Opcode::LoadSharedU32);
        });
        EXPECT_EQ(count, test.wide128 ? 4 : 3);
    }
}

TEST_F(GcnTest, native_sdwa_integer_bit_operations) {
    using Shader::Gcn::SdwaDstUnused;
    using Shader::Gcn::SdwaSelector;
    auto runner = gcn_test::Runner::instance().value();
    const auto ext = [](SdwaSelector src0, SdwaSelector src1, SdwaSelector dst,
                        SdwaDstUnused unused, bool sext = false) {
        return u64{1u | (u32(dst) << 8) | (u32(unused) << 11) | (u32(src0) << 16) |
                   (u32(sext) << 19) | (u32(src1) << 24)}
               << 32;
    };
    const auto unary = [](OpcodeVOP1 op) {
        return u64{VOP1(op, VOperand8::V0, SOperand9::Sdwa).Get()};
    };
    const auto binary = [](OpcodeVOP2 op) {
        return u64{VOP2(op, VOperand8::V0, SOperand9::Sdwa, VOperand8::V2).Get()};
    };
    using Sel = SdwaSelector;
    using Unused = SdwaDstUnused;
    struct Case {
        u64 inst;
        u32 a;
        u32 b;
        u32 expected;
    };
    const std::array cases{
        Case{binary(OpcodeVOP2::V_BCNT_U32_B32) |
                 ext(Sel::Byte2, Sel::Word0, Sel::Byte1, Unused::Preserve),
             0x12ff5678u, 0x12340005u, 0xdead0defu},
        Case{binary(OpcodeVOP2::V_BFM_B32) |
                 ext(Sel::Byte0, Sel::Byte1, Sel::Dword, Unused::Pad),
             0x12340004u, 0x43210500u, 0x1e0u},
        Case{binary(OpcodeVOP2::V_MUL_I32_I24) |
                 ext(Sel::Byte0, Sel::Byte1, Sel::Dword, Unused::Pad, true),
             0x123400feu, 0x43210300u, 0xfffffffau},
        Case{binary(OpcodeVOP2::V_MUL_U32_U24) |
                 ext(Sel::Byte0, Sel::Byte1, Sel::Dword, Unused::Pad),
             0x123400feu, 0x43210300u, 762u},
        Case{unary(OpcodeVOP1::V_FFBL_B32) |
                 ext(Sel::Byte2, Sel::Dword, Sel::Dword, Unused::Pad),
             0x12805678u, 0u, 7u},
        Case{unary(OpcodeVOP1::V_FFBH_U32) |
                 ext(Sel::Byte2, Sel::Dword, Sel::Dword, Unused::Pad),
             0x12805678u, 0u, 24u},
        Case{unary(OpcodeVOP1::V_FFBH_I32) |
                 ext(Sel::Byte2, Sel::Dword, Sel::Dword, Unused::Pad, true),
             0x12805678u, 0u, 25u},
        Case{unary(OpcodeVOP1::V_FFBH_I32) |
                 ext(Sel::Byte2, Sel::Dword, Sel::Dword, Unused::Pad, true),
             0x12ff5678u, 0u, 0xffffffffu},
        Case{unary(OpcodeVOP1::V_FFBH_U32) |
                 ext(Sel::Byte2, Sel::Dword, Sel::Dword, Unused::Pad),
             0x12005678u, 0u, 0xffffffffu},
        Case{unary(OpcodeVOP1::V_FFBL_B32) |
                 ext(Sel::Byte2, Sel::Dword, Sel::Dword, Unused::Pad),
             0x12005678u, 0u, 0xffffffffu},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.inst);
        const auto result = runner->run<u32>(TranslateToSpirv(test.inst),
                                             std::array{0xdeadbeefu, test.a, test.b, 0u});
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(*result, test.expected);
    }
}

TEST(NativeShaderAdmission, RejectsUnloweredInstructionModifiers) {
    using namespace Shader;
    const std::array modified_words{
        u64{VOP2(OpcodeVOP2::V_ADD_F32, VOperand8::V0, SOperand9::Sdwa, VOperand8::V2).Get()} |
            (u64{1} << 32),
        u64{VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::Dpp).Get()} |
            (u64{0xff000101} << 32),
        u64{VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::Dpp).Get()} |
            (u64{0xef00e401} << 32),
    };
    for (const u64 raw : modified_words) {
        SCOPED_TRACE(raw);
        const std::array words{static_cast<u32>(raw), static_cast<u32>(raw >> 32)};
        Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
        Gcn::GcnDecodeContext decoder;
        const auto decoded = decoder.decodeInstruction(slice);
        ASSERT_TRUE(decoded.src[0].sdwa || decoded.src[0].dpp);
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.hw.cs.workgroup_size = {1, 1, 1};
        const Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        translator.Translate(block, 0, IR::Condition::True, std::span{&decoded, 1});
        EXPECT_TRUE(info.translation_failed);
        EXPECT_TRUE(block->Instructions().empty());
    }
}

TEST(NativeShaderAdmission, LowersIdentityDppAndSdwaLaneOperations) {
    using namespace Shader;
    constexpr u64 sdwa_fields = u64{1u | (6u << 8) | (1u << 16) | (5u << 24)} << 32;
    const std::array cases{
        std::pair{u64{VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::Dpp).Get()} |
                      (u64{0xff00e401} << 32),
                  IR::Opcode::SetVectorRegister},
        std::pair{u64{VOP2(OpcodeVOP2::V_CNDMASK_B32, VOperand8::V0, SOperand9::Sdwa, VOperand8::V2)
                          .Get()} |
                      sdwa_fields,
                  IR::Opcode::InverseBallot},
        std::pair{
            u64{VOP2(OpcodeVOP2::V_MBCNT_HI_U32_B32, VOperand8::V0, SOperand9::Sdwa, VOperand8::V2)
                    .Get()} |
                sdwa_fields,
            IR::Opcode::MaskedBitCount32},
    };
    for (const auto& [raw, expected] : cases) {
        SCOPED_TRACE(raw);
        const std::array words{static_cast<u32>(raw), static_cast<u32>(raw >> 32)};
        Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
        Gcn::GcnDecodeContext decoder;
        const auto decoded = decoder.decodeInstruction(slice);
        ASSERT_TRUE(decoded.src[0].sdwa || decoded.src[0].dpp);
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.hw.cs.workgroup_size = {1, 1, 1};
        const Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        translator.Translate(block, 0, IR::Condition::True, std::span{&decoded, 1});
        EXPECT_FALSE(info.translation_failed);
        EXPECT_TRUE(std::ranges::any_of(block->Instructions(), [expected](const IR::Inst& inst) {
            return inst.GetOpcode() == expected;
        }));
    }
}

TEST_F(GcnTest, lds_native_byte_and_signed_halfword_transfers) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 8> instructions{
        SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, SOperand8::ConstNeg1).Get(),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V4, SOperand9::Const0).Get(),
        EncodeDs(OpcodeDS::DS_WRITE_B32, 0),
        EncodeDs(OpcodeDS::DS_WRITE_B8, 1, 0, 9),
        EncodeDs(OpcodeDS::DS_READ_I8, 0, 8, 9),
        EncodeDs(OpcodeDS::DS_READ_U8, 0, 9, 10),
        EncodeDs(OpcodeDS::DS_READ_I16, 0, 10, 10),
        EncodeDs(OpcodeDS::DS_READ_B32, 0, 11),
    };
    const auto result = runner->run<std::array<u32, 4>>(
        TranslateLdsToSpirv(instructions), std::array{0x80ff7f12u, 0xa5u, 0u, 0u});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, (std::array{0xffffffa5u, 0xffu, 0xffff80ffu, 0x80ffa512u}));
}

TEST(NativeShaderAdmission, LdsNarrowAddresses) {
    using namespace Shader;
    struct Case {
        OpcodeDS op;
        u32 offset;
        u32 group_size;
        SOperand8 m0;
        bool gds;
        bool valid;
    };
    const std::array cases{
        Case{OpcodeDS::DS_READ_I8, 3, 1, SOperand8::Const4, false, true},
        Case{OpcodeDS::DS_READ_I16, 2, 1, SOperand8::Const4, false, true},
        Case{OpcodeDS::DS_WRITE_B8, 3, 1, SOperand8::Const4, false, true},
        Case{OpcodeDS::DS_READ_I16, 1, 1, SOperand8::Const4, false, false},
        Case{OpcodeDS::DS_READ_U8, 2, 1, SOperand8::Const3, false, false},
        Case{OpcodeDS::DS_WRITE_B8, 0, 2, SOperand8::Const4, false, false},
        Case{OpcodeDS::DS_READ_U8, 0, 1, SOperand8::Const4, true, false},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(static_cast<u32>(test.op));
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.props.num_allocated_vgprs = 16;
        runtime.hw.cs.workgroup_size = {test.group_size, 1, 1};
        runtime.hw.cs.shared_memory_size = 4;
        const Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        translator.EmitPrologue(block);
        const std::array<u64, 3> raw{
            SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, test.m0).Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V4, SOperand9::Const0).Get(),
            EncodeDs(test.op, 0, 8, test.offset) | (test.gds ? (1u << 17) : 0u),
        };
        Gcn::GcnDecodeContext decoder;
        for (u64 value : raw) {
            const std::array<u32, 2> words{static_cast<u32>(value), static_cast<u32>(value >> 32)};
            Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
            translator.TranslateInstruction(decoder.decodeInstruction(slice));
        }
        translator.ValidateLdsAccesses(std::span{&block, 1});
        ASSERT_EQ(info.translation_failed, !test.valid);
        if (!test.valid) {
            continue;
        }
        const auto loads = std::ranges::count_if(block->Instructions(), [](const IR::Inst& inst) {
            return inst.GetOpcode() == IR::Opcode::LoadSharedU32;
        });
        const auto stores = std::ranges::count_if(block->Instructions(), [](const IR::Inst& inst) {
            return inst.GetOpcode() == IR::Opcode::WriteSharedU32;
        });
        EXPECT_EQ(loads, 1);
        EXPECT_EQ(stores, test.op == OpcodeDS::DS_WRITE_B8 ? 1 : 0);
    }
}

TEST(NativeShaderAdmission, LdsPackedSubwordOwnership) {
    using namespace Shader;
    struct Case {
        OpcodeDS store;
        OpcodeDS load;
        SOperand9 shift;
        u32 load_offset;
    };
    const std::array cases{
        Case{OpcodeDS::DS_WRITE_B8, OpcodeDS::DS_READ_U8, SOperand9::Const0, 0},
        Case{OpcodeDS::DS_WRITE_B8, OpcodeDS::DS_READ_U8, SOperand9::Const0, 1},
        Case{OpcodeDS::DS_WRITE_B16, OpcodeDS::DS_READ_U16, SOperand9::Const1, 0},
        Case{OpcodeDS::DS_WRITE_B16, OpcodeDS::DS_READ_U16, SOperand9::Const1, 2},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.load_offset);
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.props.num_allocated_vgprs = 16;
        runtime.hw.cs.workgroup_size = {2, 1, 1};
        runtime.hw.cs.shared_memory_size = 8;
        const Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        translator.EmitPrologue(block);
        const std::array<u64, 4> raw{
            SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, SOperand8::Const8).Get(),
            VOP2(OpcodeVOP2::V_LSHLREV_B32, VOperand8::V4, test.shift, VOperand8::V0).Get(),
            EncodeDs(test.store, 1, 0, 0),
            EncodeDs(test.load, 0, 8, test.load_offset),
        };
        Gcn::GcnDecodeContext decoder;
        for (const u64 value : raw) {
            const std::array words{static_cast<u32>(value), static_cast<u32>(value >> 32)};
            Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
            translator.TranslateInstruction(decoder.decodeInstruction(slice));
        }
        translator.ValidateLdsAccesses(std::span{&block, 1});
        EXPECT_EQ(info.translation_failed, test.load_offset != 0);
        if (!test.load_offset) {
            const auto atomics =
                std::ranges::count_if(block->Instructions(), [](const IR::Inst& inst) {
                    return inst.GetOpcode() == IR::Opcode::SharedAtomicAnd32 ||
                           inst.GetOpcode() == IR::Opcode::SharedAtomicOr32;
                });
            EXPECT_EQ(atomics, 3);
        }
    }
}

TEST(NativeShaderAdmission, LdsWideBitwiseAddresses) {
    using namespace Shader;
    for (const auto opcode : {OpcodeVOP2::V_XOR_B32, OpcodeVOP2::V_AND_B32, OpcodeVOP2::V_OR_B32}) {
        SCOPED_TRACE(static_cast<u32>(opcode));
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.props.num_allocated_vgprs = 16;
        runtime.hw.cs.workgroup_size = {64, 1, 1};
        runtime.hw.cs.shared_memory_size = 1024;
        const Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        translator.EmitPrologue(block);
        const std::array<u64, 4> raw{
            SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, SOperand8::ConstNeg1).Get(),
            VOP2(opcode, VOperand8::V4, SOperand9::Const1, VOperand8::V0).Get(),
            VOP2(OpcodeVOP2::V_LSHLREV_B32, VOperand8::V4, SOperand9::Const4, VOperand8::V4).Get(),
            EncodeDs(OpcodeDS::DS_WRITE_B128, 8, 0, 0),
        };
        Gcn::GcnDecodeContext decoder;
        for (const u64 value : raw) {
            const std::array words{static_cast<u32>(value), static_cast<u32>(value >> 32)};
            Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
            translator.TranslateInstruction(decoder.decodeInstruction(slice));
        }
        translator.ValidateLdsAccesses(std::span{&block, 1});
        EXPECT_EQ(info.translation_failed, opcode != OpcodeVOP2::V_XOR_B32);
    }
}

TEST(NativeShaderAdmission, LdsWideControlFlow) {
    using namespace Shader;
    // Definitions in the first block, address calculation in the second,
    // and the wide store in the third. M0 is copied through a scalar register.
    const auto mov_s0 = SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::S0, SOperand8::ConstNeg1).Get();
    const auto mov_m0 = SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, SOperand8::S0).Get();
    const auto shift =
        VOP2(OpcodeVOP2::V_LSHLREV_B32, VOperand8::V4, SOperand9::Const4, VOperand8::V0).Get();
    constexpr u32 branch_next = 0xbf820000u;
    constexpr u32 branch_conditional = 0xbf840001u; // s_cbranch_scc0 +1
    constexpr u32 branch_back = 0xbf84fffcu;        // back to the store
    constexpr u32 nop = 0xbf800000u;
    constexpr u32 end = 0xbf810000u;
    const u64 store = EncodeDs(OpcodeDS::DS_WRITE_B128, 8, 0, 0);
    const u64 change_m0 = SOP1(OpcodeSOP1::S_MOV_B32, SOperand7::M0, SOperand8::Const4).Get();
    struct Case {
        bool join;
        bool loop;
        bool change_m0_in_join;
        bool change_m0_in_loop;
        bool valid;
    };
    const std::array cases{
        Case{false, false, false, false, true}, Case{true, false, false, false, true},
        Case{true, false, true, false, false},  Case{true, true, false, false, true},
        Case{true, true, false, true, false},
    };

    for (u32 i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& test = cases[i];
        const std::array<u64, 10> raw{mov_s0,
                                      mov_m0,
                                      branch_next,
                                      shift,
                                      test.join ? branch_conditional : branch_next,
                                      test.change_m0_in_join ? change_m0 : nop,
                                      store,
                                      test.change_m0_in_loop ? change_m0 : nop,
                                      test.loop ? branch_back : nop,
                                      end};
        Gcn::GcnDecodeContext decoder;
        std::vector<Gcn::GcnInst> decoded;
        for (u64 value : raw) {
            const std::array<u32, 2> words{static_cast<u32>(value), static_cast<u32>(value >> 32)};
            Gcn::GcnCodeSlice slice(words.data(), words.data() + words.size());
            decoded.push_back(decoder.decodeInstruction(slice));
        }
        Common::ObjectPool<Gcn::Block> cfg_pool{32};
        Gcn::CFG cfg(cfg_pool, decoded);
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.props.num_allocated_vgprs = 16;
        runtime.hw.cs.workgroup_size = {64, 1, 1};
        runtime.hw.cs.shared_memory_size = 1024;
        const Profile profile{};
        Pools pools{};
        Gcn::Translator translator(info, runtime, profile);
        std::vector<IR::Block*> ir_blocks;
        for (auto& block : cfg) {
            auto* ir_block = pools.block_pool.Create(pools.inst_pool);
            block.ir_block = ir_block;
            ir_blocks.push_back(ir_block);
            translator.Translate(ir_block, block.begin, block.cond,
                                 std::span{decoded}.subspan(block.begin_index,
                                                           block.end_index - block.begin_index + 1));
        }
        translator.EmitPrologue(ir_blocks.front());
        for (auto& block : cfg) {
            for (const auto* target : {block.branch_true, block.branch_false}) {
                if (target) {
                    block.ir_block->AddBranch(target->ir_block);
                }
            }
        }
        translator.ValidateLdsAccesses(ir_blocks);
        EXPECT_EQ(info.translation_failed, !test.valid);
    }
}

TEST_F(GcnTest, lds_returning_dword_atomics) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 6> instructions{
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V4, SOperand9::Const0).Get(),
        EncodeDs(OpcodeDS::DS_WRITE_B32, 0),
        EncodeDs(OpcodeDS::DS_MIN_RTN_I32, 1, 8),
        EncodeDs(OpcodeDS::DS_MAX_RTN_I32, 2, 9),
        EncodeDs(OpcodeDS::DS_INC_RTN_U32, 2, 10),
        EncodeDs(OpcodeDS::DS_DEC_RTN_U32, 3, 11),
    };
    const auto result = runner->run<std::array<u32, 4>>(
        TranslateLdsToSpirv(instructions), std::array{1u, 0x80000000u, 7u, 9u});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, (std::array{1u, 0x80000000u, 7u, 0u}));
}

TEST_F(GcnTest, lds_reverse_subtract_dword_with_and_without_return) {
    auto runner = gcn_test::Runner::instance().value();
    const std::array<u64, 7> instructions{
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V4, SOperand9::Const0).Get(),
        EncodeDs(OpcodeDS::DS_WRITE_B32, 0),
        EncodeDs(OpcodeDS::DS_RSUB_RTN_U32, 1, 8),
        EncodeDs(OpcodeDS::DS_READ_B32, 0, 9),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V10, SOperand9::V3).Get(),
        EncodeDs(OpcodeDS::DS_RSUB_U32, 2, 10),
        EncodeDs(OpcodeDS::DS_READ_B32, 0, 11),
    };
    const auto result = runner->run<std::array<u32, 4>>(
        TranslateLdsToSpirv(instructions), std::array{5u, 2u, 3u, 123u});
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, (std::array{5u, 0xfffffffdu, 123u, 6u}));
}

TEST_F(GcnTest, scalar_negated_boolean_operations_update_scc) {
    auto runner = gcn_test::Runner::instance().value();
    constexpr OpcodeSOP2 opcodes[] = {
        OpcodeSOP2::S_ORN2_B32, OpcodeSOP2::S_NOR_B32, OpcodeSOP2::S_XNOR_B32,
    };
    const std::array inputs{
        std::array{0u, ~0u}, std::array{~0u, ~0u}, std::array{0u, 0u},
        std::array{0xaaaaaaaau, 0x55555555u},
        std::array{0x80000001u, 0x00000001u},
    };
    for (auto opcode : opcodes) {
        SCOPED_TRACE(static_cast<u32>(opcode));
        const auto alu = SOP2(opcode, SOperand7::S0, SOperand8::S0, SOperand8::S1).Get();
        const auto result_spirv = TranslateToSpirv(std::array<u64, 2>{
            alu, VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
        });
        const auto scc_spirv = TranslateToSpirv(std::array<u64, 3>{
            alu,
            SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S0, SOperand8::Const1,
                 SOperand8::Const0).Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
        });
        for (const auto& input : inputs) {
            const auto [a, b] = input;
            const u32 expected = opcode == OpcodeSOP2::S_ORN2_B32 ? a | ~b
                                 : opcode == OpcodeSOP2::S_NOR_B32 ? ~(a | b)
                                                                  : ~(a ^ b);
            const auto args = std::array{a, b, 0u, 0u};
            EXPECT_EQ(runner->run<u32>(result_spirv, args), expected);
            EXPECT_EQ(runner->run<u32>(scc_spirv, args), u32{expected != 0});
        }
    }
}

TEST_F(GcnTest, scalar_signed_flbit_ignores_sign_extension) {
    auto runner = gcn_test::Runner::instance().value();
    struct Case {
        u32 lo;
        u32 hi;
        u32 expected32;
        u32 expected64;
    };
    const Case cases[] = {
        {0, 0, ~0u, ~0u}, {~0u, ~0u, ~0u, ~0u}, {1, 0, 31, 63},
        {0x80000000u, 0, 1, 32}, {0, 0x80000000u, ~0u, 1},
        {0xfffffffeu, ~0u, 31, 63}, {0, 1, ~0u, 31},
        {0x40000000u, 0, 1, 33}, {0, ~0u, ~0u, 32},
    };
    for (bool wide : {false, true}) {
        const auto opcode = wide ? OpcodeSOP1::S_FLBIT_I32_I64 : OpcodeSOP1::S_FLBIT_I32;
        const auto alu = SOP1(opcode, SOperand7::S0, SOperand8::S0).Get();
        const auto spirv = TranslateToSpirv(std::array<u64, 2>{
            alu, VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
        });
        for (const auto& test : cases) {
            SCOPED_TRACE(wide);
            SCOPED_TRACE(test.lo);
            SCOPED_TRACE(test.hi);
            EXPECT_EQ(runner->run<u32>(spirv, std::array{test.lo, test.hi, 0u, 0u}),
                      wide ? test.expected64 : test.expected32);
        }
    }
}

TEST_F(GcnTest, scalar_quadmask_compresses_nonempty_quads) {
    auto runner = gcn_test::Runner::instance().value();
    for (bool wide : {false, true}) {
        const auto opcode = wide ? OpcodeSOP1::S_QUADMASK_B64 : OpcodeSOP1::S_QUADMASK_B32;
        const auto alu = SOP1(opcode, SOperand7::S0, SOperand8::S0).Get();
        const auto spirv = TranslateToSpirv(std::array<u64, 2>{
            alu, VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
        });
        const auto scc_spirv = TranslateToSpirv(std::array<u64, 3>{
            alu,
            SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S0, SOperand8::Const1,
                 SOperand8::Const0).Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
        });
        for (const u64 mask : {u64{0}, u64{1}, u64{1} << 31, u64{1} << 32,
                               u64{1} << 63, ~u64{0}, u64{0x8000010000000100ull}}) {
            const u32 quads = wide ? 16 : 8;
            u32 expected = 0;
            for (u32 quad = 0; quad < quads; ++quad) {
                if ((mask >> (quad * 4)) & 15u) {
                    expected |= 1u << quad;
                }
            }
            const auto args = std::array{static_cast<u32>(mask), static_cast<u32>(mask >> 32),
                                         0u, 0u};
            EXPECT_EQ(runner->run<u32>(spirv, args), expected);
            EXPECT_EQ(runner->run<u32>(scc_spirv, args), u32{expected != 0});
        }
        if (wide) {
            const auto high = TranslateToSpirv(std::array<u64, 2>{
                alu, VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S1).Get(),
            });
            EXPECT_EQ(runner->run<u32>(high, std::array{~0u, ~0u, 0u, 0u}), 0u);
        }
    }
}

TEST(NativeShaderAdmission, AllIntegerComparePredicatesHaveLowering) {
    using namespace Shader;
    // VOPC: eight predicates per integer family; CMPX also updates EXEC.
    for (u32 base : {128u, 144u, 160u, 176u, 192u, 208u, 224u, 240u}) {
        for (u32 predicate = 0; predicate < 8; ++predicate) {
            SCOPED_TRACE(base + predicate);
            Info info{};
            info.hw_stage = HwStage::Compute;
            info.sw_stage = SwStage::Compute;
            RuntimeInfo runtime{};
            runtime.Initialize(HwStage::Compute, SwStage::Compute);
            runtime.props.num_allocated_vgprs = 16;
            runtime.hw.cs.workgroup_size = {64, 1, 1};
            Profile profile{};
            profile.subgroup_size = 64;
            profile.support_int64 = true;
            Pools pools{};
            auto* block = pools.block_pool.Create(pools.inst_pool);
            Gcn::Translator translator(info, runtime, profile);
            translator.EmitPrologue(block);
            // SRC0=v2, VSRC1=v4; both are aligned pairs for 64-bit predicates.
            const u32 raw[] = {0x7c000000u | ((base + predicate) << 17) | (4u << 9) | 258u};
            Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
            Gcn::GcnDecodeContext decoder;
            translator.TranslateInstruction(decoder.decodeInstruction(slice));
            EXPECT_FALSE(info.translation_failed);
        }
    }
}

TEST(NativeShaderAdmission, F64RoundingRequiresHostFloat64) {
    using namespace Shader;
    for (const auto opcode : {OpcodeVOP1::V_CEIL_F64, OpcodeVOP1::V_RNDNE_F64}) {
        for (bool supported : {false, true}) {
            SCOPED_TRACE(static_cast<u32>(opcode));
            SCOPED_TRACE(supported);
            Info info{};
            info.hw_stage = HwStage::Compute;
            info.sw_stage = SwStage::Compute;
            RuntimeInfo runtime{};
            runtime.Initialize(HwStage::Compute, SwStage::Compute);
            runtime.props.num_allocated_vgprs = 16;
            runtime.hw.cs.workgroup_size = {1, 1, 1};
            Profile profile{};
            profile.support_float64 = supported;
            Pools pools{};
            auto* block = pools.block_pool.Create(pools.inst_pool);
            Gcn::Translator translator(info, runtime, profile);
            translator.EmitPrologue(block);
            const u32 raw[] = {
                static_cast<u32>(VOP1(opcode, VOperand8::V0, SOperand9::V2).Get()),
            };
            Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
            Gcn::GcnDecodeContext decoder;
            translator.TranslateInstruction(decoder.decodeInstruction(slice));
            EXPECT_EQ(info.translation_failed, !supported);
            EXPECT_EQ(info.requires_virtual_execution, !supported);
        }
    }
}

TEST_F(GcnTest, packed_byte_alu_matches_independent_byte_calculation) {
    auto runner = gcn_test::Runner::instance().value();
    constexpr OpcodeVOP3 opcodes[] = {
        OpcodeVOP3::V_SAD_U8, OpcodeVOP3::V_SAD_U16, OpcodeVOP3::V_SAD_HI_U8,
        OpcodeVOP3::V_MSAD_U8, OpcodeVOP3::V_LERP_U8,
    };
    const std::array inputs{
        std::array{0x12345678u, 0x90ab00cdu, 0x01000101u, 0u},
        std::array{0xffffffffu, 0u, 0xffffffffu, 0u},
        std::array{0u, 0xffffffffu, 0xfffffff0u, 0u},
        std::array{0x00ff007fu, 0x01010180u, 0x01000100u, 0u},
    };
    for (auto opcode : opcodes) {
        SCOPED_TRACE(static_cast<u32>(opcode));
        const auto inst = VOP3A(opcode, VOperand8::V0, SOperand9::V0,
                                SOperand9::V1, SOperand9::V2).Get();
        const auto spirv = TranslateToSpirv(inst);
        for (const auto& input : inputs) {
            const u32 width = opcode == OpcodeVOP3::V_SAD_U16 ? 16 : 8;
            const u32 field_mask = (1u << width) - 1;
            const bool lerp = opcode == OpcodeVOP3::V_LERP_U8;
            u32 expected = 0;
            for (u32 shift = 0; shift < 32; shift += width) {
                const u32 a = (input[0] >> shift) & field_mask;
                const u32 b = (input[1] >> shift) & field_mask;
                if (lerp) {
                    expected |= ((a + b + ((input[2] >> shift) & 1u)) / 2) << shift;
                } else if (opcode != OpcodeVOP3::V_MSAD_U8 || b != 0) {
                    expected += a >= b ? a - b : b - a;
                }
            }
            if (!lerp) {
                expected = input[2] + (opcode == OpcodeVOP3::V_SAD_HI_U8 ?
                                           expected << 16 : expected);
            }
            EXPECT_EQ(runner->run<u32>(spirv, input), expected);
        }
    }
}

TEST_F(GcnTest, quad_sad_stages_overlapping_outputs_and_wraps_each_field) {
    auto runner = gcn_test::Runner::instance().value();
    constexpr OpcodeVOP3 opcodes[] = {
        OpcodeVOP3::V_QSAD_PK_U16_U8, OpcodeVOP3::V_MQSAD_PK_U16_U8,
        OpcodeVOP3::V_MQSAD_U32_U8,
    };
    const std::array inputs{
        std::array{0x04030201u, 0x08070605u, 0x00100600u, 0xfffffffeu},
        std::array{0xffffffffu, 0xffffffffu, 0u, 0xffff0001u},
        std::array{0u, 0u, 0xffffffffu, 0xfffefdfcu},
    };
    for (const auto opcode : opcodes) {
        const bool wide = opcode == OpcodeVOP3::V_MQSAD_U32_U8;
        const bool masked = opcode != OpcodeVOP3::V_QSAD_PK_U16_U8;
        const u32 words = wide ? 4 : 2;
        for (u32 word = 0; word < words; ++word) {
            const auto alu = VOP3A(opcode, VOperand8::V0, SOperand9::V0, SOperand9::V2,
                                   SOperand9::V4).Get();
            const auto spirv = TranslateToSpirv(std::array<u64, 6>{
                VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V4, SOperand9::V3).Get(),
                VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V5, SOperand9::V3).Get(),
                VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V6, SOperand9::V3).Get(),
                VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V7, SOperand9::V3).Get(),
                alu,
                VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0,
                     static_cast<SOperand9>(256u + word)).Get(),
            });
            for (const auto& input : inputs) {
                std::array<u32, 4> expected{};
                for (u32 window = 0; window < 4; ++window) {
                    u32 difference = 0;
                    for (u32 byte = 0; byte < 4; ++byte) {
                        const u32 ref_index = window + byte;
                        const u32 a = (input[ref_index / 4] >> ((ref_index % 4) * 8)) & 255u;
                        const u32 b = (input[2] >> (byte * 8)) & 255u;
                        if (!masked || b) {
                            difference += a >= b ? a - b : b - a;
                        }
                    }
                    if (wide) {
                        expected[window] = input[3] + difference;
                    } else {
                        const u32 shift = 16 * (window % 2);
                        const u32 prior = (input[3] >> shift) & 65535u;
                        expected[window / 2] |= ((prior + difference) & 65535u) << shift;
                    }
                }
                SCOPED_TRACE(static_cast<u32>(opcode));
                SCOPED_TRACE(word);
                EXPECT_EQ(runner->run<u32>(spirv, input), expected[word]);
            }
        }
    }
}

TEST_F(GcnTest, scalar_negative_sopk_add_and_multiply) {
    auto runner = gcn_test::Runner::instance().value();
    for (const auto opcode : {OpcodeSOPK::S_ADDK_I32, OpcodeSOPK::S_MULK_I32}) {
        const auto spirv = TranslateToSpirv(std::array<u64, 2>{
            SOPK(opcode, SOperand7::S0, 0xffffu).Get(),
            VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
        });
        for (u32 input : {0u, 1u, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
            const u32 expected = opcode == OpcodeSOPK::S_ADDK_I32 ? input - 1u : 0u - input;
            EXPECT_EQ(runner->run<u32>(spirv, std::array{input, 0u, 0u, 0u}), expected);
        }
    }
    const auto overflow = TranslateToSpirv(std::array<u64, 3>{
        SOPK(OpcodeSOPK::S_ADDK_I32, SOperand7::S0, 0xffffu).Get(),
        SOP2(OpcodeSOP2::S_CSELECT_B32, SOperand7::S0, SOperand8::Const1,
             SOperand8::Const0).Get(),
        VOP1(OpcodeVOP1::V_MOV_B32, VOperand8::V0, SOperand9::S0).Get(),
    });
    EXPECT_EQ(runner->run<u32>(overflow, std::array{0x80000000u, 0u, 0u, 0u}), 1u);
    EXPECT_EQ(runner->run<u32>(overflow, std::array{0x7fffffffu, 0u, 0u, 0u}), 0u);
}

TEST(NativeShaderAdmission, UnknownHardwareRegisterDoesNotAbortTranslation) {
    using namespace Shader;
    for (const u32 selector : {4u | (13u << 6) | (1u << 11), 1u, 4u | (15u << 6)}) {
        Info info{};
        info.hw_stage = HwStage::Compute;
        info.sw_stage = SwStage::Compute;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Compute, SwStage::Compute);
        runtime.props.num_allocated_vgprs = 16;
        runtime.hw.cs.workgroup_size = {1, 1, 1};
        Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        translator.EmitPrologue(block);
        const u32 raw[] = {
            static_cast<u32>(SOPK(OpcodeSOPK::S_GETREG_B32, SOperand7::S0,
                                   static_cast<u16>(selector)).Get()),
        };
        Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
        Gcn::GcnDecodeContext decoder;
        translator.TranslateInstruction(decoder.decodeInstruction(slice));
        const bool valid = selector == (4u | (13u << 6) | (1u << 11));
        EXPECT_EQ(info.translation_failed, !valid);
        EXPECT_EQ(info.requires_virtual_execution, !valid);
    }
}

TEST(NativeShaderAdmission, CoarseTextureGradientSamplesUseVirtualExecution) {
    using namespace Shader;
    for (u32 encoding = 104; encoding <= 111; ++encoding) {
        SCOPED_TRACE(encoding);
        Info info{};
        info.hw_stage = HwStage::Fragment;
        info.sw_stage = SwStage::Fragment;
        RuntimeInfo runtime{};
        runtime.Initialize(HwStage::Fragment, SwStage::Fragment);
        runtime.props.num_allocated_vgprs = 16;
        Profile profile{};
        Pools pools{};
        auto* block = pools.block_pool.Create(pools.inst_pool);
        Gcn::Translator translator(info, runtime, profile);
        translator.EmitPrologue(block);
        const u32 raw[] = {0xf0000100u | (encoding << 18), 0x00400800u, 0xbf810000u};
        Gcn::GcnCodeSlice slice(raw, raw + std::size(raw));
        Gcn::GcnDecodeContext decoder;
        translator.TranslateInstruction(decoder.decodeInstruction(slice));
        EXPECT_TRUE(info.translation_failed);
        EXPECT_TRUE(info.requires_virtual_execution);
    }
}
