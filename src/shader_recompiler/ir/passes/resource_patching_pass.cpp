// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <limits>
#include <span>
#include <vector>
#include "core/emulator_settings.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/opcodes.h"
#include "shader_recompiler/ir/operand_helper.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/passes/resource_pass.h"
#include "shader_recompiler/ir/reinterpret.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/resource.h"
#include "video_core/amdgpu/resource.h"

namespace Shader::Optimization {
namespace {

IR::Type BufferDataType(const IR::Inst& inst, const Profile& profile) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferU8:
    case IR::Opcode::StoreBufferU8:
        return IR::Type::U8;
    case IR::Opcode::LoadBufferU16:
    case IR::Opcode::StoreBufferU16:
        return IR::Type::U16;
    case IR::Opcode::LoadBufferU64:
    case IR::Opcode::StoreBufferU64:
    case IR::Opcode::BufferAtomicIAdd64:
    case IR::Opcode::BufferAtomicISub64:
    case IR::Opcode::BufferAtomicAnd64:
    case IR::Opcode::BufferAtomicOr64:
    case IR::Opcode::BufferAtomicXor64:
    case IR::Opcode::BufferAtomicCmpSwap64:
    case IR::Opcode::BufferAtomicRSub64:
    case IR::Opcode::BufferAtomicMaskOr64:
    case IR::Opcode::BufferAtomicSwap64:
    case IR::Opcode::BufferAtomicInc64:
    case IR::Opcode::BufferAtomicDec64:
    case IR::Opcode::BufferAtomicSMax64:
    case IR::Opcode::BufferAtomicSMin64:
    case IR::Opcode::BufferAtomicUMax64:
    case IR::Opcode::BufferAtomicUMin64:
        return IR::Type::U64;
    case IR::Opcode::BufferAtomicFMax32:
    case IR::Opcode::BufferAtomicFMin32:
        return profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
    case IR::Opcode::LoadBufferFormatF32:
    case IR::Opcode::StoreBufferFormatF32:
        // Formatted buffer loads can use a variety of types.
        return IR::Type::U32 | IR::Type::F32 | IR::Type::U16 | IR::Type::U8;
    default:
        return IR::Type::U32;
    }
}

u32 BufferAddressShift(const IR::Inst& inst, AmdGpu::DataFormat data_format) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferU8:
    case IR::Opcode::StoreBufferU8:
        return 0;
    case IR::Opcode::LoadBufferU16:
    case IR::Opcode::StoreBufferU16:
        return 1;
    case IR::Opcode::LoadBufferU64:
    case IR::Opcode::StoreBufferU64:
    case IR::Opcode::BufferAtomicIAdd64:
    case IR::Opcode::BufferAtomicISub64:
    case IR::Opcode::BufferAtomicAnd64:
    case IR::Opcode::BufferAtomicOr64:
    case IR::Opcode::BufferAtomicXor64:
    case IR::Opcode::BufferAtomicCmpSwap64:
    case IR::Opcode::BufferAtomicRSub64:
    case IR::Opcode::BufferAtomicMaskOr64:
    case IR::Opcode::BufferAtomicSwap64:
    case IR::Opcode::BufferAtomicInc64:
    case IR::Opcode::BufferAtomicDec64:
    case IR::Opcode::BufferAtomicSMax64:
    case IR::Opcode::BufferAtomicSMin64:
    case IR::Opcode::BufferAtomicUMax64:
    case IR::Opcode::BufferAtomicUMin64:
        return 3;
    case IR::Opcode::LoadBufferFormatF32:
    case IR::Opcode::StoreBufferFormatF32: {
        switch (data_format) {
        case AmdGpu::DataFormat::Format8:
            return 0;
        case AmdGpu::DataFormat::Format8_8:
        case AmdGpu::DataFormat::Format16:
            return 1;
        case AmdGpu::DataFormat::Format8_8_8_8:
        case AmdGpu::DataFormat::Format16_16:
        case AmdGpu::DataFormat::Format10_11_11:
        case AmdGpu::DataFormat::Format2_10_10_10:
        case AmdGpu::DataFormat::Format16_16_16_16:
        case AmdGpu::DataFormat::Format32:
        case AmdGpu::DataFormat::Format32_32:
        case AmdGpu::DataFormat::Format32_32_32:
        case AmdGpu::DataFormat::Format32_32_32_32:
            return 2;
        default:
            return 0;
        }
        break;
    }
    case IR::Opcode::ReadConstBuffer:
        // Provided address is already in dwords
        return 0;
    default:
        return 2;
    }
}

class Descriptors {
public:
    explicit Descriptors(Info& info_)
        : info{info_}, buffer_resources{info_.buffers}, image_resources{info_.images},
          sampler_resources{info_.samplers}, fmask_resources(info_.fmasks) {}

    u32 Add(const BufferResource& desc) {
        const u32 index{Add(buffer_resources, desc, [&desc](const auto& existing) {
            return desc.sharp_fetch == existing.sharp_fetch && desc.post_op == existing.post_op &&
                   desc.post_op_dw1_mask == existing.post_op_dw1_mask &&
                   desc.buffer_type == existing.buffer_type;
        })};
        auto& buffer = buffer_resources[index];
        buffer.used_types |= desc.used_types;
        buffer.is_written |= desc.is_written;
        buffer.is_formatted |= desc.is_formatted;
        return index;
    }

    u32 Add(const ImageResource& desc) {
        const u32 index{Add(image_resources, desc, [&desc](const auto& existing) {
            return desc.sharp_fetch == existing.sharp_fetch && desc.is_array == existing.is_array &&
                   desc.mip_fallback_mode == existing.mip_fallback_mode &&
                   desc.constant_mip_index == existing.constant_mip_index &&
                   desc.post_op == existing.post_op &&
                   desc.post_op_dw1_mask == existing.post_op_dw1_mask;
        })};
        auto& image = image_resources[index];
        image.is_atomic |= desc.is_atomic;
        image.is_written |= desc.is_written;
        return index;
    }

    u32 Add(const SamplerResource& desc) {
        const u32 index{Add(sampler_resources, desc, [this, &desc](const auto& existing) {
            return desc.sharp_fetch == existing.sharp_fetch && desc.post_op == existing.post_op &&
                   desc.post_op_tsharp_dw3_off == existing.post_op_tsharp_dw3_off &&
                   desc.is_depth == existing.is_depth;
        })};
        return index;
    }

    u32 Add(const FMaskResource& desc) {
        u32 index = Add(fmask_resources, desc, [&desc](const auto& existing) {
            return desc.sharp_idx == existing.sharp_idx;
        });
        return index;
    }

private:
    template <typename Descriptors, typename Descriptor, typename Func>
    static u32 Add(Descriptors& descriptors, const Descriptor& desc, Func&& pred) {
        const auto it{std::ranges::find_if(descriptors, pred)};
        if (it != descriptors.end()) {
            return static_cast<u32>(std::distance(descriptors.begin(), it));
        }
        descriptors.push_back(desc);
        return static_cast<u32>(descriptors.size()) - 1;
    }

    const Info& info;
    BufferResourceList& buffer_resources;
    ImageResourceList& image_resources;
    SamplerResourceList& sampler_resources;
    FMaskResourceList& fmask_resources;
};

} // Anonymous namespace

using SharpSources = boost::container::small_vector<const IR::Inst*, 4>;

SharpLocation SharpLocationFromSource(const IR::Inst* inst) {
    SharpLocation location{};
    if (inst->GetOpcode() == IR::Opcode::GetUserData) {
        return static_cast<SharpLocation>(inst->Arg(0).ScalarReg());
    } else if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
        location = inst->Flags<IR::BufferInstInfo>().flatbuf_off_dw;
    } else if (inst->GetOpcode() == IR::Opcode::ReadConst) {
        location = inst->Flags<SharpLocation>();
    } else {
        return UNKNOWN_LOCATION;
    }
    if (location == 0) {
        LOG_WARNING(Render_Recompiler, "Sharp source was not flattened");
        return UNKNOWN_LOCATION;
    }
    return location;
}

template <typename T>
SharpFetch<T> ConstructSharpFetch(const SharpReference& sharp) {
    using Summary = SharpFetch<T>::Summary;
    SharpFetch<T> sharp_fetch{};
    for (u32 i = 0; i < sharp.num_dwords; i++) {
        auto dword = sharp.dwords[i];
        if (dword.IsImmediate()) {
            sharp_fetch.immediates[i] = dword.U32();
        } else {
            sharp_fetch.offsets[i] = SharpLocationFromSource(dword.Inst());
            sharp_fetch.load_mask |= (1 << i);
            if (sharp_fetch.offsets[i] == UNKNOWN_LOCATION) {
                sharp_fetch.summary = Summary::Invalid;
            }
        }
    }
    // A contiguous fetch is valid only when every descriptor word comes from memory.
    // In particular, immediate word zero must not be replaced by flatbuf[0].
    if (sharp_fetch.summary != Summary::Invalid && sharp.num_dwords != 0 &&
        sharp_fetch.load_mask == ((1u << sharp.num_dwords) - 1)) {
        const u32 base = sharp_fetch.offsets[0];
        for (u32 i = 1; i < sharp.num_dwords; ++i) {
            if (sharp_fetch.offsets[i] - base != i) {
                return sharp_fetch;
            }
        }
        sharp_fetch.summary = Summary::SingleLoad;
    }
    return sharp_fetch;
}

void PatchBufferSharp(const ResourceDiscovery& resource, Info& info, Descriptors& descriptors,
                      const Profile& profile) {
    IR::Inst& inst = *resource.user;

    const u32 buffer_binding = descriptors.Add(BufferResource{
        .sharp_fetch = ConstructSharpFetch<AmdGpu::Buffer>(resource.sharps[0]),
        .used_types = BufferDataType(inst, profile),
        .buffer_type = BufferType::Guest,
        .is_written = IsBufferStore(inst),
        .is_formatted = inst.GetOpcode() == IR::Opcode::LoadBufferFormatF32 ||
                        inst.GetOpcode() == IR::Opcode::StoreBufferFormatF32,
        .post_op = resource.sharps[0].post_op,
        .post_op_dw1_mask = resource.sharps[0].post_op_data.dw1_mask,
        .post_op_dw2_shift = resource.sharps[0].post_op_data.dw2_shift,
    });

    // Replace handle with binding index in buffer resource list.
    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    inst.SetArg(0, ir.Imm32(buffer_binding));
}

void PatchImageSharp(const ResourceDiscovery& resource, Info& info, Descriptors& descriptors,
                     const Profile& profile) {
    IR::Inst& inst = *resource.user;

    // Read image sharp.
    const auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const bool is_atomic = IsImageAtomicInstruction(inst);
    const bool is_written = inst.GetOpcode() == IR::Opcode::ImageWrite || is_atomic;
    // ImageRead with !is_written gets emitted as OpImageFetch with LOD operand, doesn't
    // need fallback (TODO is this 100% true?)
    const bool needs_mip_storage_fallback =
        inst_info.has_lod && is_written && !profile.supports_image_load_store_lod;
    ImageResource image_res = {
        .sharp_fetch = ConstructSharpFetch<AmdGpu::Image>(resource.sharps[0]),
        .is_depth = bool(inst_info.is_depth),
        .is_atomic = is_atomic,
        .is_array = bool(inst_info.is_array),
        .is_written = is_written,
        .is_r128 = bool(inst_info.is_r128),
        .post_op = resource.sharps[0].post_op,
        .post_op_dw1_mask = resource.sharps[0].post_op == SharpFetchPostOp::BitwiseAndDw1WithImm
                                ? resource.sharps[0].post_op_data.dw1_mask
                                : 0u,
    };

    auto image = image_res.GetSharp(info);
    ASSERT(image.GetType() != AmdGpu::ImageType::Invalid);

    if (needs_mip_storage_fallback) {
        // If the mip level to IMAGE_(LOAD/STORE)_MIP is a constant, set up ImageResource
        // so that we will only bind a single level.
        // If index is dynamic, we will bind levels as an array
        const auto view_type = image.GetViewType(image_res.is_array);

        IR::Inst* body = inst.Arg(1).Inst();
        const auto lod_arg = [&] -> IR::Value {
            switch (view_type) {
            case AmdGpu::ImageType::Color1D: // x, [lod]
                return body->Arg(1);
            case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
            case AmdGpu::ImageType::Color2D:      // x, y, [lod]
                return body->Arg(2);
            case AmdGpu::ImageType::Color2DArray: // x, y, slice, [lod]
            case AmdGpu::ImageType::Cube:         // x, y, face, [lod]
            case AmdGpu::ImageType::Color3D:      // x, y, z, [lod]
                return body->Arg(3);
            case AmdGpu::ImageType::Color2DMsaa:
            case AmdGpu::ImageType::Color2DMsaaArray:
            default:
                UNREACHABLE_MSG("Invalid image type {}", view_type);
            }
        }();

        if (lod_arg.IsImmediate()) {
            image_res.mip_fallback_mode = MipStorageFallbackMode::ConstantIndex;
            image_res.constant_mip_index = lod_arg.U32();
        } else {
            image_res.mip_fallback_mode = MipStorageFallbackMode::DynamicIndex;
        }
    }

    // Patch image instruction if image is FMask.
    if (AmdGpu::IsFmask(image.GetDataFmt())) {
        ASSERT_MSG(!is_written, "FMask storage instructions are not supported");

        IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
        switch (inst.GetOpcode()) {
        case IR::Opcode::ImageRead:
        case IR::Opcode::ImageSampleRaw: {
            IR::F32 fmaskx = ir.BitCast<IR::F32>(ir.Imm32(0x76543210));
            IR::F32 fmasky = ir.BitCast<IR::F32>(ir.Imm32(0xfedcba98));
            inst.ReplaceUsesWithAndRemove(ir.CompositeConstruct(fmaskx, fmasky));
            return;
        }
        case IR::Opcode::ImageQueryLodRaw:
        case IR::Opcode::ImageQueryLod:
            inst.ReplaceUsesWithAndRemove(ir.CompositeConstruct(ir.Imm32(1.f), ir.Imm32(1.f)));
            return;
        case IR::Opcode::ImageQueryDimensions: {
            IR::Value dims = ir.CompositeConstruct(ir.Imm32(static_cast<u32>(image.width)),  // x
                                                   ir.Imm32(static_cast<u32>(image.height)), // y
                                                   ir.Imm32(1), ir.Imm32(1)); // depth, mip
            inst.ReplaceUsesWithAndRemove(dims);

            // Track FMask resource to do specialization.
            descriptors.Add(FMaskResource{
                .sharp_idx = SharpLocationFromSource(resource.sharps[0].dwords[0].Inst()),
            });
            return;
        }
        default:
            UNREACHABLE_MSG("Can't patch fmask instruction {}", inst.GetOpcode());
        }
    }

    u32 image_binding = descriptors.Add(image_res);

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};

    if (inst.GetOpcode() == IR::Opcode::ImageSampleRaw ||
        inst.GetOpcode() == IR::Opcode::ImageQueryLodRaw) {
        auto& lod_prod = resource.sharps[1].post_op_data.lod_prod;
        const u32 sampler_binding = descriptors.Add(SamplerResource{
            .sharp_fetch = ConstructSharpFetch<AmdGpu::Sampler>(resource.sharps[1]),
            .post_op = resource.sharps[1].post_op,
            .post_op_tsharp_dw3_off =
                lod_prod.IsEmpty() ? UNKNOWN_LOCATION : SharpLocationFromSource(lod_prod.Inst()),
            .is_depth = bool(inst_info.is_depth), // true for the _C (compare) opcodes
        });
        inst.SetArg(0, ir.Imm32(image_binding | sampler_binding << 16));
    } else {
        inst.SetArg(0, ir.Imm32(image_binding));
    }
}

static std::pair<IR::Value, bool> IsMbcntWithExec(IR::Value value, IR::U1 exec) {
    if (value.IsImmediate()) {
        return {};
    }
    const IR::Inst* inst = value.Inst();
    if (inst->GetOpcode() != IR::Opcode::MaskedBitCount32 || inst->Arg(0).IsImmediate()) {
        return {};
    }
    const bool is_hi = inst->Arg(2).U1();
    IR::Inst* prod = inst->Arg(0).Inst();
    if (prod->GetOpcode() != IR::Opcode::CompositeExtractU32x2 || prod->Arg(0).IsImmediate() ||
        prod->Arg(1).U32() != is_hi) {
        return {};
    }
    prod = prod->Arg(0).Inst();
    if (prod->GetOpcode() != IR::Opcode::UnpackUint2x32 || prod->Arg(0).IsImmediate()) {
        return {};
    }
    prod = prod->Arg(0).Inst();
    if (prod->GetOpcode() != IR::Opcode::Ballot || (prod->Arg(0) != exec && !is_hi)) {
        return {};
    }
    return std::make_pair(inst->Arg(1), is_hi);
}

static IR::Use FindUniqueUser(IR::Inst* inst, auto&& pred) {
    IR::Use picked{};
    for (auto& use : inst->Uses()) {
        if (pred(use.user)) {
            ASSERT(!picked.user);
            picked = use;
        }
    }
    ASSERT(picked.user);
    return picked;
}

static void RemoveAppendBufferLaneOffset(IR::Inst& vx) {
    // Attempt to detect either of the following patterns and
    // remove the lane id addition/subtraction to ds instruction.
    //
    // ds_append       vX gds
    // v_mbcnt_hi_u32_b32 vY, exec_hi, vX
    // v_mbcnt_lo_u32_b32 idx, exec_lo, vY
    //
    // v_mbcnt_hi_u32_b32 vY, exec_hi, 0
    // v_mbcnt_lo_u32_b32 vZ, exec_lo, vY
    // ds_append       vX gds
    // v_add_i32       idx, vcc, vX, vZ
    //
    // ds_consume      vX gds
    // v_mbcnt_hi_u32_b32 vY, exec_hi, 0
    // v_mbcnt_lo_u32_b32 vZ, exec_lo, vY
    // v_sub_i32       vK, vcc, vX, vZ
    // v_subrev_i32    idx, vcc, 1, vK / v_add_i32    idx, vcc, -1, vK
    //
    // ds_consume      vX gds
    // v_mbcnt_hi_u32_b32 vY, exec_hi, 0
    // v_mbcnt_lo_u32_b32 vZ, exec_lo, vY
    // v_add_i32       vK, vcc, -1, vX
    // v_sub_i32       idx, vcc, vK, vZ

    IR::U1 exec{vx.Arg(1)};
    const auto uses = vx.Uses();
    for (auto use : uses) {
        const auto& [user, operand] = use;
        if (user->GetOpcode() == IR::Opcode::MaskedBitCount32) {
            // First pattern
            ASSERT(vx.GetOpcode() == IR::Opcode::DataAppend);
            IR::Inst* vy = user;
            auto [vx_2, is_hi_1] = IsMbcntWithExec(IR::Value{vy}, exec);
            ASSERT(!vx_2.IsEmpty() && vx_2 == IR::Value{&vx});
            const auto [idx, operand] = FindUniqueUser(vy, [](const IR::Inst* inst) {
                return inst->GetOpcode() == IR::Opcode::MaskedBitCount32;
            });
            auto [vy_2, is_hi_2] = IsMbcntWithExec(IR::Value{idx}, exec);
            ASSERT(!vy_2.IsEmpty() && vy_2 == IR::Value{vy});
            ASSERT(is_hi_1 != is_hi_2);
            idx->ReplaceUsesWithAndRemove(IR::Value{&vx});
            continue;
        }
        if (user->GetOpcode() != IR::Opcode::IAdd32 && user->GetOpcode() != IR::Opcode::ISub32) {
            continue;
        }
        const auto other = user->Arg(1 - operand);
        if (other.IsImmediate()) {
            ASSERT_MSG(other.U32() == 1u || other.U32() == std::numeric_limits<u32>::max() &&
                                                vx.GetOpcode() == IR::Opcode::DataConsume,
                       "Unexpected constant offset {} to DataConsume result", other.U32());
            use = FindUniqueUser(user, [](const IR::Inst* inst) {
                return inst->GetOpcode() == IR::Opcode::IAdd32 ||
                       inst->GetOpcode() == IR::Opcode::ISub32;
            });
        }

        // Other patterns
        auto vz = user->Arg(1 - operand);
        auto [vy, is_hi_1] = IsMbcntWithExec(vz, exec);
        ASSERT(!vy.IsEmpty() && !vy.IsImmediate());
        auto [zero_const, is_hi_2] = IsMbcntWithExec(vy, exec);
        ASSERT(!zero_const.IsEmpty() && zero_const.IsImmediate() && zero_const.U32() == 0u);
        ASSERT(is_hi_1 != is_hi_2);
        user->SetArg(1 - operand, IR::Value{u32{0u}});
    }
}

void PatchGlobalDataShareAccess(IR::Inst& inst, Info& info, Descriptors& descriptors,
                                const Profile& profile) {
    const u32 binding = descriptors.Add(BufferResource{
        .used_types = IR::Type::U32,
        .buffer_type = BufferType::GdsBuffer,
        .is_written = true,
    });

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};

    if (inst.GetOpcode() == IR::Opcode::SerialOrderedCount) {
        inst.SetArg(0, IR::Value{binding});
        descriptors.Add(BufferResource{
            .used_types = IR::Type::U32,
            .buffer_type = BufferType::OrderedCountDispatch,
        });
        return;
    }

    if (inst.GetOpcode() == IR::Opcode::DataAppend || inst.GetOpcode() == IR::Opcode::DataConsume) {
        RemoveAppendBufferLaneOffset(inst);
        const IR::Value replacement =
            inst.GetOpcode() == IR::Opcode::DataAppend
                ? ir.BufferAtomicIAdd(ir.Imm32(binding), inst.Arg(0), ir.Imm32(1u), {})
                : ir.BufferAtomicISub(ir.Imm32(binding), inst.Arg(0), ir.Imm32(1u), {});
        inst.ReplaceUsesWithAndRemove(replacement);
        return;
    }

    // Convert shared memory opcode to storage buffer atomic to GDS buffer.
    auto& buffer = info.buffers[binding];
    const IR::U32 offset = IR::U32{inst.Arg(0)};
    const IR::U32 address_words = ir.ShiftRightLogical(offset, ir.Imm32(1));
    const IR::U32 address_dwords = ir.ShiftRightLogical(offset, ir.Imm32(2));
    const IR::U32 address_qwords = ir.ShiftRightLogical(offset, ir.Imm32(3));
    const IR::U32 handle = ir.Imm32(binding);
    switch (inst.GetOpcode()) {
    case IR::Opcode::SharedAtomicIAdd32:
        inst.ReplaceUsesWith(ir.BufferAtomicIAdd(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicIAdd64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicIAdd(handle, address_qwords, IR::U64{inst.Arg(1)}, {}));
        break;
    case IR::Opcode::SharedAtomicSMin64:
    case IR::Opcode::SharedAtomicUMin64: {
        buffer.used_types |= IR::Type::U64;
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMin64;
        inst.ReplaceUsesWith(ir.BufferAtomicIMin(handle, address_qwords,
                                               IR::U64{inst.Arg(1)}, is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicSMax64:
    case IR::Opcode::SharedAtomicUMax64: {
        buffer.used_types |= IR::Type::U64;
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMax64;
        inst.ReplaceUsesWith(ir.BufferAtomicIMax(handle, address_qwords,
                                               IR::U64{inst.Arg(1)}, is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicISub32:
        inst.ReplaceUsesWith(ir.BufferAtomicISub(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicISub64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicISub(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32: {
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMin32;
        inst.ReplaceUsesWith(
            ir.BufferAtomicIMin(handle, address_dwords, inst.Arg(1), is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32: {
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMax32;
        inst.ReplaceUsesWith(
            ir.BufferAtomicIMax(handle, address_dwords, inst.Arg(1), is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicFMin32: {
        buffer.used_types |= profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
        inst.ReplaceUsesWith(ir.BufferAtomicFMin(handle, address_dwords, inst.Arg(1), {}));
        break;
    }
    case IR::Opcode::SharedAtomicFMax32: {
        buffer.used_types |= profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
        inst.ReplaceUsesWith(ir.BufferAtomicFMax(handle, address_dwords, inst.Arg(1), {}));
        break;
    }
    case IR::Opcode::SharedAtomicInc32:
        inst.ReplaceUsesWith(ir.BufferAtomicInc(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicInc64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicInc(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicDec32:
        inst.ReplaceUsesWith(ir.BufferAtomicDec(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicDec64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicDec(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicAnd32:
        inst.ReplaceUsesWith(ir.BufferAtomicAnd(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicAnd64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicAnd(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicOr32:
        inst.ReplaceUsesWith(ir.BufferAtomicOr(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicOr64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicOr(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicXor32:
        inst.ReplaceUsesWith(ir.BufferAtomicXor(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicXor64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicXor(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicRSub32:
        inst.ReplaceUsesWith(ir.BufferAtomicRSub(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicMaskOr32:
        inst.ReplaceUsesWith(ir.BufferAtomicMaskOr(handle, address_dwords, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::SharedAtomicRSub64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicRSub(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicMaskOr64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicMaskOr(handle, address_qwords, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::SharedAtomicSwap32:
        inst.ReplaceUsesWith(ir.BufferAtomicSwap(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicSwap64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicSwap(handle, address_qwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicCmpSwap32:
        // Args are (address, value, cmp_value)
        inst.ReplaceUsesWith(
            ir.BufferAtomicCmpSwap(handle, address_dwords, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::SharedAtomicCmpSwap64:
        buffer.used_types |= IR::Type::U64;
        inst.ReplaceUsesWith(ir.BufferAtomicCmpSwap(handle, address_qwords, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::LoadSharedU8: {
        inst.ReplaceUsesWith(ir.LoadBufferU8(handle, offset, {}));
        buffer.used_types |= IR::Type::U8;
        break;
    }
    case IR::Opcode::LoadSharedU16: {
        inst.ReplaceUsesWith(ir.LoadBufferU16(handle, address_words, {}));
        buffer.used_types |= IR::Type::U16;
        break;
    }
    case IR::Opcode::LoadSharedU32:
        inst.ReplaceUsesWith(ir.LoadBufferU32(1, handle, address_dwords, {}));
        break;
    case IR::Opcode::LoadSharedU64: {
        inst.ReplaceUsesWith(ir.LoadBufferU64(handle, address_qwords, {}));
        buffer.used_types |= IR::Type::U64;
        break;
    }
    case IR::Opcode::WriteSharedU8: {
        ir.StoreBufferU8(handle, offset, IR::U8{inst.Arg(1)}, {});
        inst.Invalidate();
        buffer.used_types |= IR::Type::U8;
        break;
    }
    case IR::Opcode::WriteSharedU16: {
        ir.StoreBufferU16(handle, address_words, IR::U16{inst.Arg(1)}, {});
        inst.Invalidate();
        buffer.used_types |= IR::Type::U16;
        break;
    }
    case IR::Opcode::WriteSharedU32:
        ir.StoreBufferU32(1, handle, address_dwords, inst.Arg(1), {});
        inst.Invalidate();
        break;
    case IR::Opcode::WriteSharedU64: {
        ir.StoreBufferU64(handle, address_qwords, IR::U64{inst.Arg(1)}, {});
        inst.Invalidate();
        buffer.used_types |= IR::Type::U64;
        break;
    }
    default:
        UNREACHABLE_MSG("Unexpected opcode {}", inst.GetOpcode());
    }
}

IR::U32 CalculateBufferAddress(IR::IREmitter& ir, const IR::Inst& inst, const Info& info,
                               const AmdGpu::Buffer& buffer, u32 stride) {
    const auto inst_info = inst.Flags<IR::BufferInstInfo>();
    const u32 inst_offset = inst_info.inst_offset.Value();
    const auto is_inst_typed = inst_info.inst_data_fmt != AmdGpu::DataFormat::FormatInvalid;
    const auto data_format = is_inst_typed
                                 ? AmdGpu::RemapDataFormat(inst_info.inst_data_fmt.Value())
                                 : buffer.GetDataFmt();
    const u32 shift = BufferAddressShift(inst, data_format);
    const u32 mask = (1 << shift) - 1;
    const IR::U32 soffset = IR::GetBufferSOffsetArg(&inst);

    // If address calculation is of the form "index * const_stride + offset" with offset constant
    // and both const_stride and offset are divisible with the element size, apply shift directly.
    if (inst_info.index_enable && !inst_info.voffset_enable && soffset.IsImmediate() &&
        !buffer.swizzle_enable && !buffer.add_tid_enable && (stride & mask) == 0) {
        const u32 total_offset = soffset.U32() + inst_offset;
        if ((total_offset & mask) == 0) {
            // buffer_offset = index * (const_stride >> shift) + (offset >> shift)
            const IR::U32 index = IR::GetBufferIndexArg(&inst);
            return ir.IAdd(ir.IMul(index, ir.Imm32(stride >> shift)),
                           ir.Imm32(total_offset >> shift));
        }
    }

    // index = (inst_idxen ? vgpr_index : 0) + (const_add_tid_enable ? thread_id[5:0] : 0)
    IR::U32 index = ir.Imm32(0U);
    if (inst_info.index_enable) {
        const IR::U32 vgpr_index = IR::GetBufferIndexArg(&inst);
        index = ir.IAdd(index, vgpr_index);
    }
    if (buffer.add_tid_enable) {
        ASSERT_MSG(info.sw_stage == SwStage::Compute,
                   "Thread ID buffer addressing is not supported outside of compute.");
        const IR::U32 thread_id{ir.LaneId()};
        index = ir.IAdd(index, thread_id);
    }
    // offset = (inst_offen ? vgpr_offset : 0) + inst_offset
    IR::U32 offset = ir.Imm32(inst_offset);
    offset = ir.IAdd(offset, soffset);
    if (inst_info.voffset_enable) {
        const IR::U32 voffset = IR::GetBufferVOffsetArg(&inst);
        offset = ir.IAdd(offset, voffset);
    }
    const IR::U32 const_stride = ir.Imm32(stride);
    IR::U32 buffer_offset;
    if (buffer.swizzle_enable) {
        const IR::U32 const_index_stride = ir.Imm32(buffer.GetIndexStride());
        const IR::U32 const_element_size = ir.Imm32(buffer.GetElementSize());
        // index_msb = index / const_index_stride
        const IR::U32 index_msb{ir.IDiv(index, const_index_stride)};
        // index_lsb = index % const_index_stride
        const IR::U32 index_lsb{ir.IMod(index, const_index_stride)};
        // offset_msb = offset / const_element_size
        const IR::U32 offset_msb{ir.IDiv(offset, const_element_size)};
        // offset_lsb = offset % const_element_size
        const IR::U32 offset_lsb{ir.IMod(offset, const_element_size)};
        // buffer_offset =
        //     (index_msb * const_stride + offset_msb * const_element_size) * const_index_stride
        //     + index_lsb * const_element_size + offset_lsb
        const IR::U32 buffer_offset_msb = ir.IMul(
            ir.IAdd(ir.IMul(index_msb, const_stride), ir.IMul(offset_msb, const_element_size)),
            const_index_stride);
        const IR::U32 buffer_offset_lsb =
            ir.IAdd(ir.IMul(index_lsb, const_element_size), offset_lsb);
        buffer_offset = ir.IAdd(buffer_offset_msb, buffer_offset_lsb);
    } else {
        // buffer_offset = index * const_stride + offset
        buffer_offset = ir.IAdd(ir.IMul(index, const_stride), offset);
    }
    if (shift != 0) {
        buffer_offset = ir.ShiftRightLogical(buffer_offset, ir.Imm32(shift));
    }
    return buffer_offset;
}

void PatchBufferArgs(IR::Inst& inst, Info& info) {
    const auto handle = inst.Arg(0);
    const auto buffer_res = info.buffers[handle.U32()];
    const auto buffer = buffer_res.GetSharp(info);

    // Address of constant buffer reads can be calculated at IR emission time.
    if (inst.GetOpcode() == IR::Opcode::ReadConstBuffer) {
        return;
    }

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    inst.SetArg(IR::LoadBufferArgs::Address,
                CalculateBufferAddress(ir, inst, info, buffer, buffer.stride));
}

void PatchImageSampleArgs(IR::Inst& inst, Info& info, const ImageResource& image_res,
                          const AmdGpu::Image& image) {
    const auto handle = inst.Arg(0);
    const auto& sampler_res = info.samplers[(handle.U32() >> 16) & 0xFFFF];
    const auto sampler = sampler_res.GetSharp(info);

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    const auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const auto view_type = image.GetViewType(image_res.is_array);

    IR::Inst* body1 = inst.Arg(2).Inst();
    IR::Inst* body2 = inst.Arg(3).Inst();
    IR::Inst* body3 = inst.Arg(4).Inst();
    IR::F32 body4 = IR::F32{inst.Arg(5)};
    const auto get_addr_reg = [&](u32 index) -> IR::F32 {
        if (index <= 3) {
            return IR::F32{body1->Arg(index)};
        }
        if (index >= 4 && index <= 7) {
            return IR::F32{body2->Arg(index - 4)};
        }
        if (index >= 8 && index <= 11) {
            return IR::F32{body3->Arg(index - 8)};
        }
        if (index == 12) {
            return body4;
        }
        UNREACHABLE();
    };
    u32 addr_reg = 0;

    // Load first address components as denoted in 8.2.4 VGPR Usage Sea Islands Series Instruction
    // Set Architecture
    const IR::Value offset = [&] -> IR::Value {
        if (!inst_info.has_offset) {
            return IR::U32{};
        }

        // The offsets are six-bit signed integers: X=[5:0], Y=[13:8], and Z=[21:16].
        IR::Value arg = get_addr_reg(addr_reg++);
        if (const IR::Inst* offset_inst = arg.TryInst()) {
            arg = offset_inst->GetOpcode() == IR::Opcode::BitCastF32U32
                      ? offset_inst->Arg(0)
                      : IR::Value{ir.BitCast<IR::U32>(IR::F32{arg})};
        }

        const auto read = [&](u32 off) -> IR::U32 {
            if (arg.IsImmediate()) {
                const u32 imm =
                    arg.Type() == IR::Type::F32 ? std::bit_cast<u32>(arg.F32()) : arg.U32();
                const u16 comp = (imm >> off) & 0x3F;
                return ir.Imm32(s32(comp << 26) >> 26);
            }
            return ir.BitFieldExtract(IR::U32{arg}, ir.Imm32(off), ir.Imm32(6), true);
        };

        switch (view_type) {
        case AmdGpu::ImageType::Color1D:
        case AmdGpu::ImageType::Color1DArray:
            return read(0);
        case AmdGpu::ImageType::Color2D:
        case AmdGpu::ImageType::Color2DMsaa:
        case AmdGpu::ImageType::Color2DArray:
        case AmdGpu::ImageType::Cube:
            return ir.CompositeConstruct(read(0), read(8));
        case AmdGpu::ImageType::Color3D:
            return ir.CompositeConstruct(read(0), read(8), read(16));
        default:
            UNREACHABLE();
        }
    }();
    const IR::F32 bias = inst_info.has_bias ? get_addr_reg(addr_reg++) : IR::F32{};
    const IR::F32 dref = inst_info.is_depth ? get_addr_reg(addr_reg++) : IR::F32{};
    auto [derivatives_dx, derivatives_dy] = [&] -> std::pair<IR::Value, IR::Value> {
        if (!inst_info.has_derivatives) {
            return {};
        }
        switch (view_type) {
        case AmdGpu::ImageType::Color1D:
        case AmdGpu::ImageType::Color1DArray:
            // du/dx, du/dy
            addr_reg = addr_reg + 2;
            return {get_addr_reg(addr_reg - 2), get_addr_reg(addr_reg - 1)};
        case AmdGpu::ImageType::Color2D:
        case AmdGpu::ImageType::Color2DMsaa:
        case AmdGpu::ImageType::Color2DArray:
        case AmdGpu::ImageType::Cube:
            // (du/dx, dv/dx), (du/dy, dv/dy)
            addr_reg = addr_reg + 4;
            return {ir.CompositeConstruct(get_addr_reg(addr_reg - 4), get_addr_reg(addr_reg - 3)),
                    ir.CompositeConstruct(get_addr_reg(addr_reg - 2), get_addr_reg(addr_reg - 1))};
        case AmdGpu::ImageType::Color3D:
            // (du/dx, dv/dx, dw/dx), (du/dy, dv/dy, dw/dy)
            addr_reg = addr_reg + 6;
            return {ir.CompositeConstruct(get_addr_reg(addr_reg - 6), get_addr_reg(addr_reg - 5),
                                          get_addr_reg(addr_reg - 4)),
                    ir.CompositeConstruct(get_addr_reg(addr_reg - 3), get_addr_reg(addr_reg - 2),
                                          get_addr_reg(addr_reg - 1))};
        default:
            UNREACHABLE();
        }
    }();

    const bool is_msaa = view_type == AmdGpu::ImageType::Color2DMsaa ||
                         view_type == AmdGpu::ImageType::Color2DMsaaArray;
    const bool unnormalized = sampler.force_unnormalized || inst_info.is_unnormalized;
    const bool needs_dimentions = (!is_msaa && unnormalized) || (is_msaa && !unnormalized);
    const auto dimensions =
        needs_dimentions ? ir.ImageQueryDimension(handle, ir.Imm32(0u), ir.Imm1(false), inst_info)
                         : IR::Value{};
    const auto get_coord = [&](u32 coord_idx, u32 dim_idx) -> IR::Value {
        const auto coord = get_addr_reg(coord_idx);
        if (is_msaa) {
            // For MSAA images preserve the unnormalized coord or manually unnormalize it
            if (unnormalized) {
                return ir.ConvertFToU(32, coord);
            } else {
                const auto dim =
                    ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
                return ir.ConvertFToU(32, ir.FPMul(coord, dim));
            }
        }
        if (unnormalized) {
            // Normalize the coordinate for sampling, dividing by its corresponding dimension.
            const auto dim =
                ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
            return ir.FPDiv(coord, dim);
        }
        return coord;
    };

    // Normalize spatial gradients using the same dimensions as coordinates.
    // Array layers and cube face selectors are not spatial coordinates.
    if (unnormalized && !is_msaa && inst_info.has_derivatives) {
        const u32 n = view_type == AmdGpu::ImageType::Color1D ||
                      view_type == AmdGpu::ImageType::Color1DArray ? 1 :
                      view_type == AmdGpu::ImageType::Color3D ? 3 : 2;
        const auto normalize = [&](const IR::Value& derivative) -> IR::Value {
            const auto scale = [&](u32 i) {
                return ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, i)});
            };
            if (n == 1) {
                return ir.FPDiv(IR::F32{derivative}, scale(0));
            }
            std::array<IR::Value, 3> components{};
            for (u32 i = 0; i < n; ++i) {
                components[i] = ir.FPDiv(IR::F32{ir.CompositeExtract(derivative, i)}, scale(i));
            }
            return ir.CompositeConstruct(std::span<const IR::Value>{components.data(), n});
        };
        derivatives_dx = normalize(derivatives_dx);
        derivatives_dy = normalize(derivatives_dy);
    }

    // Now we can load body components as noted in Table 8.9 Image Opcodes with Sampler
    const IR::Value coords = [&] -> IR::Value {
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x
            addr_reg = addr_reg + 1;
            return get_coord(addr_reg - 1, 0);
        case AmdGpu::ImageType::Color1DArray: // x, slice
            addr_reg += 2;
            return ir.CompositeConstruct(get_coord(addr_reg - 2, 0), get_addr_reg(addr_reg - 1));
        case AmdGpu::ImageType::Color2D:      // x, y
        case AmdGpu::ImageType::Color2DMsaa:  // x, y
            addr_reg = addr_reg + 2;
            return ir.CompositeConstruct(get_coord(addr_reg - 2, 0), get_coord(addr_reg - 1, 1));
        case AmdGpu::ImageType::Color2DArray: // x, y, slice
        case AmdGpu::ImageType::Cube:         // x, y, face
            addr_reg += 3;
            return ir.CompositeConstruct(get_coord(addr_reg - 3, 0), get_coord(addr_reg - 2, 1),
                                         get_addr_reg(addr_reg - 1));
        case AmdGpu::ImageType::Color2DMsaaArray:
            addr_reg += 3;
            return ir.CompositeConstruct(get_coord(addr_reg - 3, 0), get_coord(addr_reg - 2, 1),
                ir.ConvertFToU(32, get_addr_reg(addr_reg - 1)));
        case AmdGpu::ImageType::Color3D:      // x, y, z
            addr_reg = addr_reg + 3;
            return ir.CompositeConstruct(get_coord(addr_reg - 3, 0), get_coord(addr_reg - 2, 1),
                                         get_coord(addr_reg - 1, 2));
        default:
            UNREACHABLE();
        }
    }();

    ASSERT(!inst_info.has_lod || !inst_info.has_lod_clamp);
    const bool explicit_lod = inst_info.has_lod || inst_info.force_level0;
    const IR::F32 lod = inst_info.has_lod        ? get_addr_reg(addr_reg++)
                        : inst_info.force_level0 ? ir.Imm32(0.0f)
                                                 : IR::F32{};
    const IR::F32 lod_clamp = inst_info.has_lod_clamp ? get_addr_reg(addr_reg++) : IR::F32{};

    auto texel = [&] -> IR::Value {
        if (is_msaa) {
            return ir.ImageRead(handle, coords, {}, ir.Imm32(0U), inst_info);
        }
        if (inst_info.is_gather) {
            if (inst_info.is_depth) {
                return ir.ImageGatherDref(handle, coords, offset, dref, inst_info);
            }
            return ir.ImageGather(handle, coords, offset, inst_info);
        }
        if (inst_info.has_derivatives) {
            if (inst_info.is_depth) {
                return ir.ImageGradientDref(handle, coords, derivatives_dx, derivatives_dy,
                                            offset, lod_clamp, dref, inst_info);
            }
            return ir.ImageGradient(handle, coords, derivatives_dx, derivatives_dy, offset,
                                    lod_clamp, inst_info);
        }
        if (inst_info.is_depth) {
            if (explicit_lod) {
                return ir.ImageSampleDrefExplicitLod(handle, coords, dref, lod, offset, inst_info);
            }
            if (inst_info.has_lod_clamp) {
                return ir.ImageSampleDrefImplicitLodMin(handle, coords, dref, bias, offset,
                                                        lod_clamp, inst_info);
            }
            return ir.ImageSampleDrefImplicitLod(handle, coords, dref, bias, offset, inst_info);
        }
        if (explicit_lod) {
            return ir.ImageSampleExplicitLod(handle, coords, lod, offset, inst_info);
        }
        if (inst_info.has_lod_clamp) {
            return ir.ImageSampleImplicitLodMin(handle, coords, bias, offset, lod_clamp, inst_info);
        }
        return ir.ImageSampleImplicitLod(handle, coords, bias, offset, inst_info);
    }();

    auto converted = ApplyReadNumberConversionVec4(ir, texel, image.GetNumberConversion());
    if (sampler.force_degamma && image.GetNumberFmt() != AmdGpu::NumberFormat::Srgb) {
        converted = ApplyForceDegamma(ir, texel);
    }
    inst.ReplaceUsesWith(converted);
}

void PatchImageArgs(IR::Inst& inst, Info& info) {
    // Nothing to patch for dimension query.
    if (inst.GetOpcode() == IR::Opcode::ImageQueryDimensions) {
        return;
    }

    const auto image_handle = inst.Arg(0);
    const auto binding_index = image_handle.U32() & 0xFFFF;
    const auto& image_res = info.images[binding_index];
    auto image = image_res.GetSharp(info);

    // The view type picks which address registers get used below. Keep all of them alive so the
    // resources the shader needs, like the flatbuf, are the same for every view type.
    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    const bool is_sample = inst.GetOpcode() == IR::Opcode::ImageSampleRaw;
    if (inst.GetOpcode() == IR::Opcode::ImageQueryLodRaw) {
        const auto body = inst.Arg(2);
        const auto view = image.GetViewType(image_res.is_array);
        const auto x = ir.CompositeExtract(body, 0);
        const auto y = ir.CompositeExtract(body, 1);
        IR::Value coords;
        switch (view) {
        case AmdGpu::ImageType::Color1D:
        case AmdGpu::ImageType::Color1DArray:
            coords = x;
            break;
        case AmdGpu::ImageType::Color2D:
        case AmdGpu::ImageType::Color2DArray:
            coords = ir.CompositeConstruct(x, y);
            break;
        case AmdGpu::ImageType::Cube:
            // The backend represents cube textures as 2D arrays. Face/layer
            // is not a coordinate of OpImageQueryLod.
            coords = ir.CompositeConstruct(
                ir.FPSub(IR::F32{x}, ir.Imm32(1.f)),
                ir.FPSub(IR::F32{y}, ir.Imm32(1.f)));
            break;
        case AmdGpu::ImageType::Color3D:
            coords = ir.CompositeConstruct(x, y, ir.CompositeExtract(body, 2));
            break;
        default:
            LOG_ERROR(Render_Recompiler, "LOD query on unsupported image view {}", view);
            info.translation_failed = true;
            return;
        }
        if (image_res.is_written || info.sw_stage != SwStage::Fragment) {
            LOG_ERROR(Render_Recompiler, "LOD query needs a sampled image and fragment derivatives");
            info.translation_failed = true;
            return;
        }
        ir.KeepAlive(body);
        inst.ReplaceUsesWithAndRemove(ir.ImageQueryLod(image_handle, coords,
                                                       inst.Flags<IR::TextureInstInfo>()));
        return;
    }
    for (u32 arg = is_sample ? 2 : 1; arg <= (is_sample ? 5 : 1); ++arg) {
        if (inst.Arg(arg).TryInst()) {
            ir.KeepAlive(inst.Arg(arg));
        }
    }

    // Sample instructions must be handled separately using address register data.
    if (is_sample) {
        return PatchImageSampleArgs(inst, info, image_res, image);
    }

    auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const auto view_type = image.GetViewType(image_res.is_array);

    // Now that we know the image type, adjust texture coordinate vector.
    IR::Inst* body = inst.Arg(1).Inst();
    const auto [coords, arg] = [&] -> std::pair<IR::Value, IR::Value> {
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x, [lod]
            return {body->Arg(0), body->Arg(1)};
        case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
        case AmdGpu::ImageType::Color2D:      // x, y, [lod]
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)), body->Arg(2)};
        case AmdGpu::ImageType::Color2DMsaa: // x, y. (sample is passed on different argument)
        {
            auto skip_lod = false;
            if (inst_info.has_lod) {
                const auto mipid = body->Arg(2);
                if (mipid.IsImmediate() && mipid.U32() == 0) {
                    // if image_x_mip refers to a MSAA image, and mipid is 0, it is safe to be
                    // skipped and fragid is taken from the next arg
                    LOG_WARNING(Render_Recompiler, "Encountered a _mip instruction with MSAA "
                                                   "image, and mipid is 0, skipping LoD");
                    inst_info.has_lod.Assign(false);
                    skip_lod = true;
                } else {
                    UNREACHABLE_MSG(
                        "Encountered a _mip instruction with MSAA image, and mipid is non-zero");
                }
            }
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)), body->Arg(skip_lod ? 3 : 2)};
        }
        case AmdGpu::ImageType::Color2DArray:     // x, y, slice, [lod]
        case AmdGpu::ImageType::Color2DMsaaArray: // x, y, slice. (sample is passed on different
                                                  // argument)
        case AmdGpu::ImageType::Cube:             // x, y, face, [lod]
        case AmdGpu::ImageType::Color3D:          // x, y, z, [lod]
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1), body->Arg(2)), body->Arg(3)};
        default:
            UNREACHABLE_MSG("Unknown image type {}", view_type);
        }
    }();

    const auto has_ms = view_type == AmdGpu::ImageType::Color2DMsaa ||
                        view_type == AmdGpu::ImageType::Color2DMsaaArray;
    ASSERT(!inst_info.has_lod || !has_ms);
    // If we are binding a single mip level as fallback, drop the argument
    const auto lod =
        (inst_info.has_lod && image_res.mip_fallback_mode != MipStorageFallbackMode::ConstantIndex)
            ? IR::U32{arg}
            : IR::U32{};
    const auto ms = has_ms ? IR::U32{arg} : IR::U32{};

    const auto is_storage = image_res.is_written;
    const bool is_integer = AmdGpu::IsInteger(image.GetNumberFmt());
    if (inst.GetOpcode() == IR::Opcode::ImageRead) {
        const auto texel = ir.ImageRead(image_handle, coords, lod, ms, inst_info);
        auto converted = ApplyReadNumberConversionVec4(ir, texel, image.GetNumberConversion());
        if (is_storage) {
            // Storage image requires shader swizzle.
            converted = ApplySwizzle(ir, converted, image.LoadSwizzle(), is_integer);
        }
        inst.ReplaceUsesWith(converted);
    } else {
        inst.SetArg(1, coords);
        if (inst.GetOpcode() == IR::Opcode::ImageWrite) {
            inst.SetArg(2, lod);
            inst.SetArg(3, ms);

            auto texel = inst.Arg(4);
            if (is_storage) {
                // Storage image requires shader swizzle.
                texel = ApplySwizzle(ir, texel, image.StoreSwizzle(), is_integer);
            }
            const auto converted =
                ApplyWriteNumberConversionVec4(ir, texel, image.GetNumberConversion());
            inst.SetArg(4, converted);
        }
    }
}

// Runtime formatted V# loads share the raw DMA path. The format table
// describes the guest layout; host descriptor specialization is not needed.
struct RuntimeBufferFormat {
    AmdGpu::DataFormat data;
    u32 bytes;
    u32 components;
};

constexpr std::array RuntimeBufferFormats{
    RuntimeBufferFormat{AmdGpu::DataFormat::Format8, 1, 1},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format16, 2, 1},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format8_8, 2, 2},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format32, 4, 1},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format16_16, 4, 2},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format10_11_11, 4, 3},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format11_11_10, 4, 3},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format10_10_10_2, 4, 4},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format2_10_10_10, 4, 4},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format8_8_8_8, 4, 4},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format32_32, 8, 2},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format16_16_16_16, 8, 4},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format32_32_32, 12, 3},
    RuntimeBufferFormat{AmdGpu::DataFormat::Format32_32_32_32, 16, 4},
};

static bool SupportsRuntimeFormat(const RuntimeBufferFormat& layout,
                                  AmdGpu::NumberFormat number) {
    using DF = AmdGpu::DataFormat;
    using NF = AmdGpu::NumberFormat;
    const auto data = AmdGpu::RemapDataFormat(layout.data);
    const auto remapped = AmdGpu::RemapNumberFormat(number, layout.data);
    const bool byte = data == DF::Format8 || data == DF::Format8_8 ||
                      data == DF::Format8_8_8_8;
    const bool half = data == DF::Format16 || data == DF::Format16_16 ||
                      data == DF::Format16_16_16_16;
    if (number == NF::SnormNz && !byte && !half) {
        return false;
    }
    if (byte || half || data == DF::Format2_10_10_10) {
        return remapped == NF::Unorm || remapped == NF::Snorm ||
               remapped == NF::Uint || remapped == NF::Sint ||
               (half && remapped == NF::Float);
    }
    if (data == DF::Format10_11_11) {
        return remapped == NF::Float;
    }
    return remapped == NF::Uint || remapped == NF::Sint || remapped == NF::Float;
}

static std::array<IR::F32, 4> DecodeRuntimeFormatWords(
    IR::IREmitter& ir, const RuntimeBufferFormat& layout, AmdGpu::NumberFormat number,
    const std::array<IR::U32, 4>& raw) {
    using DF = AmdGpu::DataFormat;
    const auto data = AmdGpu::RemapDataFormat(layout.data);
    const auto nf = AmdGpu::RemapNumberFormat(number, layout.data);
    const auto conversion = AmdGpu::MapNumberConversion(number, layout.data);
    const auto zero = ir.Imm32(0.f);
    std::array<IR::F32, 4> decoded{zero, zero, zero, zero};
    const auto extract = [&](const IR::Value& vector, u32 first, u32 count) {
        for (u32 i = 0; i < count; ++i) {
            decoded[first + i] = IR::F32{ir.CompositeExtract(vector, i)};
        }
    };
    switch (data) {
    case DF::Format8:
    case DF::Format8_8:
    case DF::Format8_8_8_8:
        extract(ir.Unpack4x8(nf, raw[0]), 0, layout.components);
        break;
    case DF::Format16:
    case DF::Format16_16:
        extract(ir.Unpack2x16(nf, raw[0]), 0, layout.components);
        break;
    case DF::Format16_16_16_16:
        extract(ir.Unpack2x16(nf, raw[0]), 0, 2);
        extract(ir.Unpack2x16(nf, raw[1]), 2, 2);
        break;
    case DF::Format10_11_11:
        extract(ir.Unpack10_11_11(nf, raw[0]), 0, 3);
        break;
    case DF::Format2_10_10_10:
        extract(ir.Unpack2_10_10_10(nf, raw[0]), 0, 4);
        break;
    case DF::Format32:
    case DF::Format32_32:
    case DF::Format32_32_32:
    case DF::Format32_32_32_32:
        for (u32 i = 0; i < layout.components; ++i) {
            decoded[i] = ir.BitCast<IR::F32>(raw[i]);
        }
        break;
    default:
        UNREACHABLE();
    }
    for (u32 i = 0; i < layout.components; ++i) {
        decoded[i] = ApplyReadNumberConversion(ir, decoded[i], conversion);
    }
    // Restore guest component order after the remapped packed-format decode.
    const auto order = AmdGpu::HostChannelOrder(layout.data);
    return {decoded[order[0]], decoded[order[1]], decoded[order[2]], decoded[order[3]]};
}

static bool LowerRuntimeFormattedLoad(IR::Inst& inst, IR::IREmitter& ir,
                                      const IR::U64& byte_address, const IR::U32& dw3) {
    const auto flags = inst.Flags<IR::BufferInstInfo>();
    const bool instruction_typed = flags.inst_data_fmt != AmdGpu::DataFormat::FormatInvalid;
    const auto data = instruction_typed ? ir.Imm32(static_cast<u32>(flags.inst_data_fmt.Value()))
        : ir.BitFieldExtract(dw3, ir.Imm32(15), ir.Imm32(4));
    const auto number = instruction_typed ? ir.Imm32(static_cast<u32>(flags.inst_num_fmt.Value()))
        : ir.BitFieldExtract(dw3, ir.Imm32(12), ir.Imm32(3));

    struct Alternative {
        const RuntimeBufferFormat* layout;
        AmdGpu::NumberFormat number;
        IR::U1 predicate;
    };
    std::vector<Alternative> alternatives;
    IR::U32 byte_count = ir.Imm32(0);
    IR::U32 component_count = ir.Imm32(1);
    IR::U1 integer = ir.Imm1(false);
    for (const auto& layout : RuntimeBufferFormats) {
        if (instruction_typed && layout.data != flags.inst_data_fmt.Value()) {
            continue;
        }
        for (u32 n = 0; n < 8; ++n) {
            const auto nf = static_cast<AmdGpu::NumberFormat>(n);
            if ((instruction_typed && nf != flags.inst_num_fmt.Value()) ||
                !SupportsRuntimeFormat(layout, nf)) {
                continue;
            }
            const auto predicate = instruction_typed ? ir.Imm1(true) : ir.LogicalAnd(
                ir.IEqual(data, ir.Imm32(static_cast<u32>(layout.data))),
                ir.IEqual(number, ir.Imm32(n)));
            alternatives.push_back({&layout, nf, predicate});
            byte_count = IR::U32{ir.Select(predicate, ir.Imm32(layout.bytes), byte_count)};
            component_count = IR::U32{ir.Select(predicate, ir.Imm32(layout.components),
                                                component_count)};
            integer = IR::U1{ir.Select(predicate,
                ir.Imm1(AmdGpu::IsInteger(AmdGpu::RemapNumberFormat(nf, layout.data))), integer)};
        }
    }
    if (alternatives.empty()) {
        return false;
    }
    // Read at most four words. Unused words have width zero and never
    // touch the page table. In particular, an 8-bit format must not cause
    // speculative dword reads beyond the descriptor's byte extent.
    const auto first_width = ir.UMin(byte_count, ir.Imm32(4));
    const auto align_mask = ir.ISub(ir.UMax(first_width, ir.Imm32(1)), ir.Imm32(1));
    const IR::U64 address = ir.BitwiseAnd(byte_address,
        ir.BitwiseNot(IR::U64{ir.UConvert(64, align_mask)}));
    auto& block = *inst.GetParent();
    const auto point = IR::Block::InstructionList::s_iterator_to(inst);
    const auto vsharp = inst.Arg(0);
    std::array<IR::U32, 4> raw{};
    for (u32 i = 0; i < raw.size(); ++i) {
        const IR::U32 width = i == 0 ? first_width : IR::U32{ir.Select(
            ir.IGreaterThan(byte_count, ir.Imm32(4 * i), false),
            ir.Imm32(4), ir.Imm32(0))};
        const auto offset = ir.IAdd(address, ir.Imm64(u64{i} * 4));
        auto* read = &*block.PrependNewInst(point, IR::Opcode::ReadBufferDma,
                                           {vsharp, offset, width});
        raw[i] = IR::U32{read};
    }
    const auto zero = ir.Imm32(0.f);
    std::array<IR::F32, 4> values{zero, zero, zero, zero};
    for (const auto& alternative : alternatives) {
        const auto decoded = DecodeRuntimeFormatWords(ir, *alternative.layout,
                                                       alternative.number, raw);
        for (u32 i = 0; i < values.size(); ++i) {
            values[i] = IR::F32{ir.Select(alternative.predicate, decoded[i], values[i])};
        }
    }
    if (instruction_typed) {
        inst.ReplaceUsesWithAndRemove(ir.CompositeConstruct(values[0], values[1],
                                                           values[2], values[3]));
        return true;
    }

    // DstSelLoad normalizes channel selectors modulo the component count.
    // RawOne and numeric One must remain distinct for floating results.
    const auto one_bits = ir.Imm32(std::bit_cast<float>(u32{1}));
    const IR::F32 one{ir.Select(integer, one_bits, ir.Imm32(1.f))};
    const auto valid = ir.INotEqual(byte_count, ir.Imm32(0));
    std::array<IR::F32, 4> result{};
    for (u32 i = 0; i < result.size(); ++i) {
        const auto selector = ir.BitFieldExtract(dw3, ir.Imm32(i * 3), ir.Imm32(3));
        const auto channel = ir.IGreaterThanEqual(selector, ir.Imm32(4), false);
        const auto index = ir.IMod(ir.BitwiseAnd(selector, ir.Imm32(3)), component_count);
        IR::F32 selected = zero;
        for (u32 c = 0; c < values.size(); ++c) {
            selected = IR::F32{ir.Select(ir.IEqual(index, ir.Imm32(c)), values[c], selected)};
        }
        const IR::F32 reserved{ir.Select(ir.IEqual(component_count, ir.Imm32(1)),
                                         values[0], zero)};
        IR::F32 constant{ir.Select(ir.IEqual(selector, ir.Imm32(3)), reserved, zero)};
        constant = IR::F32{ir.Select(ir.IEqual(selector, ir.Imm32(2)), one_bits, constant)};
        constant = IR::F32{ir.Select(ir.IEqual(selector, ir.Imm32(1)), one, constant)};
        result[i] = IR::F32{ir.Select(valid, ir.Select(channel, selected, constant), zero)};
    }
    inst.ReplaceUsesWithAndRemove(ir.CompositeConstruct(result[0], result[1],
                                                       result[2], result[3]));
    return true;
}

// Runtime V# loads use the same guarded page-table path as scalar buffer
// reads. Preserve the descriptor's stride, swizzle and thread-id addressing;
// generate one checked dword access for every component.
static bool LowerRuntimeBufferLoad(IR::Inst& inst, const Info& info) {
    u32 components = 0;
    u32 width = 4;
    bool floating = false;
    bool wide = false;
    const bool formatted = inst.GetOpcode() == IR::Opcode::LoadBufferFormatF32;
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferU8: components = 1; width = 1; break;
    case IR::Opcode::LoadBufferU16: components = 1; width = 2; break;
    case IR::Opcode::LoadBufferU32: components = 1; break;
    case IR::Opcode::LoadBufferU32x2: components = 2; break;
    case IR::Opcode::LoadBufferU32x3: components = 3; break;
    case IR::Opcode::LoadBufferU32x4: components = 4; break;
    case IR::Opcode::LoadBufferU64: components = 2; wide = true; break;
    case IR::Opcode::LoadBufferF32: components = 1; floating = true; break;
    case IR::Opcode::LoadBufferF32x2: components = 2; floating = true; break;
    case IR::Opcode::LoadBufferF32x3: components = 3; floating = true; break;
    case IR::Opcode::LoadBufferF32x4: components = 4; floating = true; break;
    case IR::Opcode::LoadBufferFormatF32: break;
    default: return false;
    }
    const auto vsharp = inst.Arg(0);
    if (vsharp.Type() != IR::Type::U32x4) {
        return false;
    }
    const auto flags = inst.Flags<IR::BufferInstInfo>();
    auto& block = *inst.GetParent();
    const auto point = IR::Block::InstructionList::s_iterator_to(inst);
    IR::IREmitter ir{block, point};
    const IR::U32 dw1{ir.CompositeExtract(vsharp, 1u)};
    const IR::U32 dw3{ir.CompositeExtract(vsharp, 3u)};
    const auto field = [&](const IR::U32& value, u32 offset, u32 size) {
        return ir.BitFieldExtract(value, ir.Imm32(offset), ir.Imm32(size));
    };
    const auto u64_value = [&](const IR::U32& value) {
        return IR::U64{ir.UConvert(64, value)};
    };
    const auto stride = u64_value(field(dw1, 16, 14));
    const auto swizzle = ir.INotEqual(field(dw1, 31, 1), ir.Imm32(0u));
    const auto add_tid = ir.INotEqual(field(dw3, 23, 1), ir.Imm32(0u));
    IR::U64 index = flags.index_enable ? u64_value(IR::GetBufferIndexArg(&inst))
                                       : ir.Imm64(u64{0});
    if (info.sw_stage == SwStage::Compute) {
        index = ir.IAdd(index, IR::U64{ir.Select(add_tid, u64_value(ir.LaneId()),
                                               ir.Imm64(u64{0}))});
    }
    IR::U64 offset = ir.IAdd(u64_value(IR::GetBufferSOffsetArg(&inst)),
                             ir.Imm64(u64{flags.inst_offset.Value()}));
    if (flags.voffset_enable) {
        offset = ir.IAdd(offset, u64_value(IR::GetBufferVOffsetArg(&inst)));
    }
    const IR::U32 index_shift = ir.IAdd(field(dw3, 21, 2), ir.Imm32(3u));
    const IR::U32 element_shift = ir.IAdd(field(dw3, 19, 2), ir.Imm32(1u));
    const IR::U64 index_stride = ir.ShiftLeftLogical(ir.Imm64(u64{1}), index_shift);
    const IR::U64 element_size = ir.ShiftLeftLogical(ir.Imm64(u64{1}), element_shift);
    const IR::U64 index_high = ir.ShiftRightLogical(index, index_shift);
    const IR::U64 offset_high = ir.ShiftRightLogical(offset, element_shift);
    const IR::U64 index_low = ir.BitwiseAnd(index, ir.ISub(index_stride, ir.Imm64(u64{1})));
    const IR::U64 offset_low = ir.BitwiseAnd(offset, ir.ISub(element_size, ir.Imm64(u64{1})));
    const IR::U64 swizzled = ir.IAdd(
        ir.IMul(ir.IAdd(ir.IMul(index_high, stride), ir.IMul(offset_high, element_size)),
                index_stride),
        ir.IAdd(ir.IMul(index_low, element_size), offset_low));
    const IR::U64 linear = ir.IAdd(ir.IMul(index, stride), offset);
    IR::U64 address{ir.Select(swizzle, swizzled, linear)};
    // Runtime ADD_TID outside compute remains outside the admitted path.
    if (info.sw_stage != SwStage::Compute) {
        address = IR::U64{ir.Select(add_tid, ir.Imm64(u64{1} << 48), address)};
    }
    if (formatted) {
        return LowerRuntimeFormattedLoad(inst, ir, address, dw3);
    }
    address = ir.BitwiseAnd(address, ir.Imm64(~u64{width - 1}));
    std::array<IR::Value, 4> words{};
    for (u32 i = 0; i < components; ++i) {
        const auto byte_offset = ir.IAdd(address, ir.Imm64(u64{i} * width));
        auto* read = &*block.PrependNewInst(point, IR::Opcode::ReadBufferDma,
                                           {vsharp, byte_offset, ir.Imm32(width)});
        const IR::U32 value{read};
        words[i] = floating ? IR::Value{ir.BitCast<IR::F32>(value)} :
            width < 4 ? IR::Value{ir.UConvert(width * 8, value)} : IR::Value{value};
    }
    const auto result = components == 1 ? words[0] :
        ir.CompositeConstruct(std::span<const IR::Value>{words.data(), components});
    inst.ReplaceUsesWithAndRemove(wide ? IR::Value{ir.PackUint2x32(result)} : result);
    return true;
}

void ResourcePatchingPass(Shader::Info& info, const ResourceDiscoveryList& resources,
                          const Profile& profile) {
    // Iterate over discovered resources and patch them after finding the sharp.
    // Pass 1: Track resource sharps
    Descriptors descriptors{info};
    for (const auto& usage : resources) {
        IR::Inst& inst = *usage.user;
        // Only lower constant-buffer loads whose descriptor cannot be flattened.
        // Honor the existing explicit DMA opt-in and BDA capability checks.
        if (inst.GetOpcode() == IR::Opcode::ReadConstBuffer &&
            profile.CanUseRuntimeAddressing(info.sw_stage == SwStage::Fragment,
                                            info.sw_stage == SwStage::Compute) &&
            ConstructSharpFetch<AmdGpu::Buffer>(usage.sharps[0]).summary ==
                SharpFetch<AmdGpu::Buffer>::Summary::Invalid) {
            inst.ReplaceOpcode(IR::Opcode::ReadConstBufferDma);
            inst.SetFlags(u64{0});
            continue;
        }
        if (IsBufferInstruction(inst) &&
            profile.CanUseRuntimeAddressing(info.sw_stage == SwStage::Fragment,
                                            info.sw_stage == SwStage::Compute) &&
            ConstructSharpFetch<AmdGpu::Buffer>(usage.sharps[0]).summary ==
                SharpFetch<AmdGpu::Buffer>::Summary::Invalid &&
            LowerRuntimeBufferLoad(inst, info)) {
            continue;
        }
        if (IsBufferInstruction(inst)) {
            if (ConstructSharpFetch<AmdGpu::Buffer>(usage.sharps[0]).summary ==
                SharpFetch<AmdGpu::Buffer>::Summary::Invalid) {
                LOG_ERROR(Render_Recompiler, "Unresolved runtime buffer descriptor for {}", inst.GetOpcode());
                info.translation_failed = true;
                return;
            }
            PatchBufferSharp(usage, info, descriptors, profile);
        } else if (IsImageInstruction(inst)) {
            const bool invalid_image = ConstructSharpFetch<AmdGpu::Image>(usage.sharps[0]).summary ==
                                       SharpFetch<AmdGpu::Image>::Summary::Invalid;
            const bool invalid_sampler = (inst.GetOpcode() == IR::Opcode::ImageSampleRaw ||
                                          inst.GetOpcode() == IR::Opcode::ImageQueryLodRaw) &&
                ConstructSharpFetch<AmdGpu::Sampler>(usage.sharps[1]).summary ==
                    SharpFetch<AmdGpu::Sampler>::Summary::Invalid;
            if (invalid_image || invalid_sampler) {
                LOG_ERROR(Render_Recompiler, "Unresolved runtime image/sampler descriptor for {}", inst.GetOpcode());
                info.translation_failed = true;
                return;
            }
            if (inst.GetOpcode() == IR::Opcode::ImageSampleRaw) {
                const auto flags = inst.Flags<IR::TextureInstInfo>();
                if (flags.has_lod_clamp && (!profile.supports_image_min_lod || flags.is_gather)) {
                    LOG_ERROR(Render_Recompiler, "Image minimum LOD operand unsupported by host");
                    info.translation_failed = true;
                    return;
                }
            }
            PatchImageSharp(usage, info, descriptors, profile);
        }
    }

    // Pass 2: Patch instruction args
    for (const auto& usage : resources) {
        IR::Inst& inst = *usage.user;
        if (IsBufferInstruction(inst)) {
            PatchBufferArgs(inst, info);
        } else if (IsImageInstruction(inst)) {
            PatchImageArgs(inst, info);
            if (info.translation_failed) {
                return;
            }
        } else if (IsDataRingInstruction(inst)) {
            PatchGlobalDataShareAccess(inst, info, descriptors, profile);
        }
    }
}

} // namespace Shader::Optimization
