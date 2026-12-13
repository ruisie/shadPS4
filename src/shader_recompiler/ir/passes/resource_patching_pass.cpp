// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <optional>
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
    case IR::Opcode::BufferAtomicIRSub64:
    case IR::Opcode::BufferAtomicInc64:
    case IR::Opcode::BufferAtomicDec64:
    case IR::Opcode::BufferAtomicAnd64:
    case IR::Opcode::BufferAtomicOr64:
    case IR::Opcode::BufferAtomicXor64:
    case IR::Opcode::BufferAtomicMaskedOr64:
    case IR::Opcode::BufferAtomicFMinBits64:
    case IR::Opcode::BufferAtomicFMaxBits64:
    case IR::Opcode::BufferAtomicFCmpSwapBits64:
    case IR::Opcode::BufferAtomicCmpSwap64:
    case IR::Opcode::BufferAtomicSwap64:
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
    case IR::Opcode::BufferAtomicIRSub64:
    case IR::Opcode::BufferAtomicInc64:
    case IR::Opcode::BufferAtomicDec64:
    case IR::Opcode::BufferAtomicAnd64:
    case IR::Opcode::BufferAtomicOr64:
    case IR::Opcode::BufferAtomicXor64:
    case IR::Opcode::BufferAtomicMaskedOr64:
    case IR::Opcode::BufferAtomicFMinBits64:
    case IR::Opcode::BufferAtomicFMaxBits64:
    case IR::Opcode::BufferAtomicFCmpSwapBits64:
    case IR::Opcode::BufferAtomicCmpSwap64:
    case IR::Opcode::BufferAtomicSwap64:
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
        image.atomic_uint_view |= desc.atomic_uint_view;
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
    } else {
        location = inst->Flags<SharpLocation>();
    }
    if (location == 0) {
        LOG_WARNING(Render_Recompiler, "Sharp source was not flatenned");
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
    if (sharp_fetch.summary != Summary::Invalid) {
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

    const auto sharp_fetch = ConstructSharpFetch<AmdGpu::Buffer>(resource.sharps[0]);
    if (sharp_fetch.summary == SharpFetch<AmdGpu::Buffer>::Summary::Invalid) {
        LOG_ERROR(Render_Recompiler,
                  "Invalid buffer descriptor source requires virtual execution at shader {:#x}",
                  info.pgm_hash);
        info.translation_failed = true;
        info.requires_virtual_execution = true;
        return;
    }

    const u32 buffer_binding = descriptors.Add(BufferResource{
        .sharp_fetch = sharp_fetch,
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

// Native packed lowering is admitted only for plain integer components.
// Their typed Vulkan read/write is reversible without normalized/float
// rounding. Other formats can still use the physical virtual codec.
struct NativePackedImageLayout {
    u32 bits;
    u32 components;
    bool signed_components;

    u32 Bytes() const { return bits * components / 8; }
    u32 Words() const { return (Bytes() + 3) / 4; }
    u32 Mask() const { return (1u << Words()) - 1u; }

    static std::optional<NativePackedImageLayout> Describe(const AmdGpu::Image& image) {
        const auto number = image.GetNumberFmt();
        if (number != AmdGpu::NumberFormat::Uint && number != AmdGpu::NumberFormat::Sint)
            return std::nullopt;
        using D = AmdGpu::DataFormat;
        u32 bits = 0, count = 0;
        switch (image.GetDataFmt()) {
        case D::Format8: bits = 8; count = 1; break;
        case D::Format8_8: bits = 8; count = 2; break;
        case D::Format8_8_8_8: bits = 8; count = 4; break;
        case D::Format16: bits = 16; count = 1; break;
        case D::Format16_16: bits = 16; count = 2; break;
        case D::Format16_16_16_16: bits = 16; count = 4; break;
        case D::Format32: bits = 32; count = 1; break;
        case D::Format32_32: bits = 32; count = 2; break;
        case D::Format32_32_32_32: bits = 32; count = 4; break;
        default: return std::nullopt;
        }
        if (image.GetNumberConversion() != AmdGpu::NumberConversion::None ||
            image.GetDataFmt() != AmdGpu::DataFormat(image.data_format) ||
            image.compression_en || image.interlaced || image.color_transform)
            return std::nullopt;
        const auto selection = image.DstSelect();
        for (u32 c = 0; c < count; ++c)
            if (selection.Get(c) != AmdGpu::Channel(c))
                return std::nullopt;
        return NativePackedImageLayout{bits, count, number == AmdGpu::NumberFormat::Sint};
    }

    bool Accepts(u32 control, bool store) const {
        const u32 mask = control & 15u;
        return mask && !(mask & ~Mask()) && control < 32u &&
               (!store || (control == Mask()));
    }

    // Pack low-width typed components into successive physical dwords.
    // Truncate signed components before shifting, irrespective of _SGN.
    IR::Value Pack(IR::IREmitter& ir, const IR::Value& texel, bool sign) const {
        std::array<IR::U32, 4> words{ir.Imm32(0u), ir.Imm32(0u),
                                     ir.Imm32(0u), ir.Imm32(0u)};
        for (u32 c = 0; c < components; ++c) {
            auto component = ir.BitCast<IR::U32>(IR::F32{ir.CompositeExtract(texel, c)});
            const u32 at = c * bits;
            if (bits == 32) {
                words[at / 32] = component;
            } else {
                component = ir.BitFieldExtract(component, ir.Imm32(0u), ir.Imm32(bits), false);
                words[at / 32] = IR::U32{ir.BitFieldInsert(words[at / 32], component,
                                                           ir.Imm32(at % 32), ir.Imm32(bits))};
            }
        }
        if (sign && Bytes() < 4)
            words[0] = ir.BitFieldExtract(words[0], ir.Imm32(0u), ir.Imm32(Bytes() * 8), true);
        return ir.CompositeConstruct(words[0], words[1], words[2], words[3]);
    }

    // Recover each physical component, including signed narrow fields,
    // before the normal integer storage-image emitter consumes the vec4.
    IR::Value Unpack(IR::IREmitter& ir, const IR::Value& words) const {
        std::array<IR::F32, 4> texel{ir.Imm32(0.f), ir.Imm32(0.f),
                                      ir.Imm32(0.f), ir.BitCast<IR::F32>(ir.Imm32(1u))};
        for (u32 c = 0; c < components; ++c) {
            const u32 at = c * bits;
            auto component = IR::U32{ir.CompositeExtract(words, at / 32)};
            if (bits < 32)
                component = ir.BitFieldExtract(component, ir.Imm32(at % 32), ir.Imm32(bits),
                                               signed_components);
            texel[c] = ir.BitCast<IR::F32>(component);
        }
        return ir.CompositeConstruct(texel[0], texel[1], texel[2], texel[3]);
    }
};

bool IsPackedImageInstruction(const IR::Inst& inst) {
    return inst.GetOpcode() == IR::Opcode::ImageReadPackedRaw ||
           inst.GetOpcode() == IR::Opcode::ImageWritePackedRaw;
}

void RejectPackedImage(Info& info) {
    LOG_ERROR(Render_Recompiler, "Packed image view requires virtual execution at shader {:#x}",
              info.pgm_hash);
    info.translation_failed = true;
    info.requires_virtual_execution = true;
}

void RejectUnsupportedImage(Info& info, const char* kind) {
    LOG_ERROR(Render_Recompiler, "{} image operation requires virtual execution at shader {:#x}",
              kind, info.pgm_hash);
    info.translation_failed = true;
    info.requires_virtual_execution = true;
}

bool HasUnsupportedNativeSamplerClamp(const AmdGpu::Sampler& sampler) {
    const auto unsupported = [](const AmdGpu::ClampMode mode) {
        // Vulkan has no address mode for the guest's half-border variants.
        // Mapping them to clamp-to-border or mirror-clamp-to-edge changes
        // samples outside the [0, 1] interval, so they must not reach the
        // native sampler constructor.
        return mode == AmdGpu::ClampMode::ClampHalfBorder ||
               mode == AmdGpu::ClampMode::MirrorOnceHalfBorder ||
               mode == AmdGpu::ClampMode::MirrorOnceBorder;
    };
    return unsupported(sampler.clamp_x) || unsupported(sampler.clamp_y) ||
           unsupported(sampler.clamp_z);
}

void PatchImageSharp(const ResourceDiscovery& resource, Info& info, Descriptors& descriptors,
                     const Profile& profile) {
    IR::Inst& inst = *resource.user;

    // Read image sharp.
    const auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const bool is_atomic = IsImageAtomicInstruction(inst);
    const bool packed_store = inst.GetOpcode() == IR::Opcode::ImageWritePackedRaw;
    const bool is_written = inst.GetOpcode() == IR::Opcode::ImageWrite || packed_store || is_atomic;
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
    if (image.GetType() == AmdGpu::ImageType::Invalid) {
        RejectUnsupportedImage(info, "Invalid image descriptor");
        return;
    }

    if (IsPackedImageInstruction(inst)) {
        const auto layout = NativePackedImageLayout::Describe(image);
        const auto type = image.GetViewType(image_res.is_array);
        const auto control = inst.Arg(packed_store ? 3 : 2);
        if (!layout || !control.IsImmediate() || !layout->Accepts(control.U32(), packed_store) ||
            type == AmdGpu::ImageType::Cube || type == AmdGpu::ImageType::Color2DMsaa ||
            type == AmdGpu::ImageType::Color2DMsaaArray) {
            RejectPackedImage(info);
            return;
        }
    }

    if (is_atomic) {
        // Vulkan integer CAS requires the image sampled type to match the
        // texel pointer. Reinterpret only a compatible 32-bit scalar storage
        // image. Preserve the original descriptor for physical allocation,
        // number conversion, and swizzle semantics.
        const auto opcode = inst.GetOpcode();
        const bool floating = opcode == IR::Opcode::ImageAtomicFCmpSwapBits32 ||
                              opcode == IR::Opcode::ImageAtomicFMin32 ||
                              opcode == IR::Opcode::ImageAtomicFMax32;
        const auto format = image.GetNumberFmt();
        const auto view_type = image.GetViewType(image_res.is_array);
        const bool integer = format == AmdGpu::NumberFormat::Uint ||
                             format == AmdGpu::NumberFormat::Sint;
        const bool raw_float = format == AmdGpu::NumberFormat::Float;
        if (image.GetDataFmt() != AmdGpu::DataFormat::Format32 ||
            (floating ? !raw_float : !integer && !raw_float) ||
            view_type == AmdGpu::ImageType::Color2DMsaa ||
            view_type == AmdGpu::ImageType::Color2DMsaaArray ||
            image.compression_en || image_res.is_depth) {
            LOG_ERROR(Render_Recompiler, "Unsupported scalar image atomic format at shader {:#x}",
                      info.pgm_hash);
            info.translation_failed = true;
            info.requires_virtual_execution = true;
            return;
        }
        // Always use the same raw bit view for integer operations on float
        // or signed scalar images and float CAS. Min/max uses the same CAS
        // fallback for float storage, so different atomics can share a binding.
        image_res.atomic_uint_view = format != AmdGpu::NumberFormat::Uint;
    }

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
        if (is_written) {
            RejectUnsupportedImage(info, "FMask storage");
            return;
        }

        IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
        switch (inst.GetOpcode()) {
        case IR::Opcode::ImageRead:
        case IR::Opcode::ImageSampleRaw: {
            IR::F32 fmaskx = ir.BitCast<IR::F32>(ir.Imm32(0x76543210));
            IR::F32 fmasky = ir.BitCast<IR::F32>(ir.Imm32(0xfedcba98));
            inst.ReplaceUsesWith(ir.CompositeConstruct(fmaskx, fmasky));
            return;
        }
        case IR::Opcode::ImageQueryLodRaw:
        case IR::Opcode::ImageQueryLod:
            // FMask has no mip hierarchy. Keep the two-component result type.
            inst.ReplaceUsesWith(ir.CompositeConstruct(ir.Imm32(0.0f), ir.Imm32(0.0f)));
            return;
        case IR::Opcode::ImageQueryDimensions: {
            IR::Value dims = ir.CompositeConstruct(ir.Imm32(static_cast<u32>(image.width)),  // x
                                                   ir.Imm32(static_cast<u32>(image.height)), // y
                                                   ir.Imm32(1), ir.Imm32(1)); // depth, mip
            inst.ReplaceUsesWith(dims);

            // Track FMask resource to do specialization.
            descriptors.Add(FMaskResource{
                .sharp_idx = SharpLocationFromSource(resource.sharps[0].dwords[0].Inst()),
            });
            return;
        }
        default:
            RejectUnsupportedImage(info, "FMask");
            return;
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

static std::optional<IR::Use> FindUniqueUser(IR::Inst* inst, auto&& pred) {
    IR::Use picked{};
    for (auto& use : inst->Uses()) {
        if (pred(use.user)) {
            if (picked.user) {
                return std::nullopt;
            }
            picked = use;
        }
    }
    return picked.user ? std::optional{picked} : std::nullopt;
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
            if (vx.GetOpcode() != IR::Opcode::DataAppend)
                continue;
            IR::Inst* vy = user;
            auto [vx_2, is_hi_1] = IsMbcntWithExec(IR::Value{vy}, exec);
            if (vx_2.IsEmpty() || vx_2 != IR::Value{&vx})
                continue;
            const auto idx_use = FindUniqueUser(vy, [](const IR::Inst* inst) {
                return inst->GetOpcode() == IR::Opcode::MaskedBitCount32;
            });
            if (!idx_use)
                continue;
            const auto idx = idx_use->user;
            auto [vy_2, is_hi_2] = IsMbcntWithExec(IR::Value{idx}, exec);
            if (vy_2.IsEmpty() || vy_2 != IR::Value{vy} || is_hi_1 == is_hi_2)
                continue;
            idx->ReplaceUsesWithAndRemove(IR::Value{&vx});
            continue;
        }
        if (user->GetOpcode() != IR::Opcode::IAdd32 && user->GetOpcode() != IR::Opcode::ISub32) {
            continue;
        }
        const auto other = user->Arg(1 - operand);
        if (other.IsImmediate()) {
            if (other.U32() != 1u &&
                (other.U32() != std::numeric_limits<u32>::max() ||
                 vx.GetOpcode() != IR::Opcode::DataConsume))
                continue;
            const auto next_use = FindUniqueUser(user, [](const IR::Inst* inst) {
                return inst->GetOpcode() == IR::Opcode::IAdd32 ||
                       inst->GetOpcode() == IR::Opcode::ISub32;
            });
            if (!next_use)
                continue;
            use = *next_use;
        }

        // Other patterns
        auto vz = user->Arg(1 - operand);
        auto [vy, is_hi_1] = IsMbcntWithExec(vz, exec);
        if (vy.IsEmpty() || vy.IsImmediate())
            continue;
        auto [zero_const, is_hi_2] = IsMbcntWithExec(vy, exec);
        if (zero_const.IsEmpty() || !zero_const.IsImmediate() || zero_const.U32() != 0u ||
            is_hi_1 == is_hi_2)
            continue;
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
    const bool wide = inst.GetOpcode() == IR::Opcode::LoadSharedU64 ||
                      (inst.NumArgs() > 1 && inst.Arg(1).Type() == IR::Type::U64);
    if (wide) {
        buffer.used_types |= IR::Type::U64;
    }
    const IR::U32 atomic_address = wide ? address_qwords : address_dwords;
    switch (inst.GetOpcode()) {
    case IR::Opcode::SharedAtomicIAdd32:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicIAdd(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicIAdd64:
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicIAdd(handle, address_qwords, IR::U64{inst.Arg(1)}, {}));
        break;
    case IR::Opcode::SharedAtomicISub32:
    case IR::Opcode::SharedAtomicISub64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicISub(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicIRSub32:
    case IR::Opcode::SharedAtomicIRSub64:
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicIRSub(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32:
    case IR::Opcode::SharedAtomicSMin64:
    case IR::Opcode::SharedAtomicUMin64: {
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMin32 ||
                               inst.GetOpcode() == IR::Opcode::SharedAtomicSMin64;
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicIMin(handle, atomic_address, inst.Arg(1), is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32:
    case IR::Opcode::SharedAtomicSMax64:
    case IR::Opcode::SharedAtomicUMax64: {
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMax32 ||
                               inst.GetOpcode() == IR::Opcode::SharedAtomicSMax64;
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicIMax(handle, atomic_address, inst.Arg(1), is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicFMin32: {
        buffer.used_types |=
            profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMin(handle, address_dwords, inst.Arg(1), {}));
        break;
    }
    case IR::Opcode::SharedAtomicFMax32: {
        buffer.used_types |=
            profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMax(handle, address_dwords, inst.Arg(1), {}));
        break;
    }
    case IR::Opcode::SharedAtomicInc32:
    case IR::Opcode::SharedAtomicInc64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicInc(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicDec32:
    case IR::Opcode::SharedAtomicDec64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicDec(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicAnd32:
    case IR::Opcode::SharedAtomicAnd64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicAnd(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicOr32:
    case IR::Opcode::SharedAtomicOr64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicOr(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicXor32:
    case IR::Opcode::SharedAtomicXor64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicXor(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicSwap32:
    case IR::Opcode::SharedAtomicSwap64:
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicSwap(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicWrap32:
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicWrap(handle, atomic_address, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::SharedAtomicMaskedOr32:
    case IR::Opcode::SharedAtomicMaskedOr64:
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicMaskedOr(handle, atomic_address, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::SharedAtomicFMinBits64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMinBits64(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicFMaxBits64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFMaxBits64(handle, atomic_address, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicFCmpSwapBits32:
    case IR::Opcode::SharedAtomicFCmpSwapBits64:
        inst.ReplaceUsesWithAndRemove(ir.BufferAtomicFCmpSwapBits(handle, atomic_address, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::SharedAtomicCmpSwap32:
    case IR::Opcode::SharedAtomicCmpSwap64:
        // Args are (address, value, cmp_value)
        inst.ReplaceUsesWithAndRemove(
            ir.BufferAtomicCmpSwap(handle, atomic_address, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::LoadSharedU16: {
        inst.ReplaceUsesWithAndRemove(ir.LoadBufferU16(handle, address_words, {}));
        buffer.used_types |= IR::Type::U16;
        break;
    }
    case IR::Opcode::LoadSharedU32:
        inst.ReplaceUsesWithAndRemove(ir.LoadBufferU32(1, handle, address_dwords, {}));
        break;
    case IR::Opcode::LoadSharedU64: {
        inst.ReplaceUsesWithAndRemove(ir.LoadBufferU64(handle, address_qwords, {}));
        buffer.used_types |= IR::Type::U64;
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
    if (sampler_res.sharp_fetch.summary ==
            SharpFetch<AmdGpu::Sampler>::Summary::Invalid ||
        (sampler_res.post_op == SharpFetchPostOp::DisableAnisoIfSingleLod &&
         sampler_res.post_op_tsharp_dw3_off >= info.flattened_ud_buf.size())) {
        // GetSharp cannot recover a sampler from an unknown flat-buffer
        // source.  Do not let it manufacture a zero sampler or let the
        // post-op index read outside the captured user-data snapshot.
        RejectUnsupportedImage(info, "Invalid sampler descriptor");
        return;
    }
    const auto sampler = sampler_res.GetSharp(info);
    if (HasUnsupportedNativeSamplerClamp(sampler)) {
        RejectUnsupportedImage(info, "Unsupported sampler clamp");
        return;
    }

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
            ASSERT(offset_inst->GetOpcode() == IR::Opcode::BitCastF32U32);
            arg = offset_inst->Arg(0);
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
    const auto [derivatives_dx, derivatives_dy] = [&] -> std::pair<IR::Value, IR::Value> {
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

    // Now we can load body components as noted in Table 8.9 Image Opcodes with Sampler
    const IR::Value coords = [&] -> IR::Value {
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x
            addr_reg = addr_reg + 1;
            return get_coord(addr_reg - 1, 0);
        case AmdGpu::ImageType::Color1DArray: // x, slice
        case AmdGpu::ImageType::Color2D:      // x, y
        case AmdGpu::ImageType::Color2DMsaa:  // x, y
            addr_reg = addr_reg + 2;
            return ir.CompositeConstruct(get_coord(addr_reg - 2, 0), get_coord(addr_reg - 1, 1));
        case AmdGpu::ImageType::Color2DArray: // x, y, slice
        case AmdGpu::ImageType::Cube:         // x, y, face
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
                                            offset, dref, lod_clamp, inst_info);
            }
            return ir.ImageGradient(handle, coords, derivatives_dx, derivatives_dy, offset,
                                    lod_clamp, inst_info);
        }
        if (inst_info.is_depth) {
            if (explicit_lod) {
                return ir.ImageSampleDrefExplicitLod(handle, coords, dref, lod, offset, inst_info);
            }
            return ir.ImageSampleDrefImplicitLod(handle, coords, dref, bias, offset, inst_info, lod_clamp);
        }
        if (explicit_lod) {
            return ir.ImageSampleExplicitLod(handle, coords, lod, offset, inst_info);
        }
        return ir.ImageSampleImplicitLod(handle, coords, bias, offset, inst_info, lod_clamp);
    }();

    auto converted = ApplyReadNumberConversionVec4(ir, texel, image.GetNumberConversion());
    if (sampler.force_degamma && image.GetNumberFmt() != AmdGpu::NumberFormat::Srgb) {
        converted = ApplyForceDegamma(ir, texel);
    }
    inst.ReplaceUsesWith(converted);
}

void PatchImageArgs(IR::Inst& inst, Info& info, const Profile& profile) {
    // Nothing to patch for dimension query.
    if (inst.GetOpcode() == IR::Opcode::ImageQueryDimensions) {
        return;
    }

    const auto image_handle = inst.Arg(0);
    const auto binding_index = image_handle.U32() & 0xFFFF;
    const auto& image_res = info.images[binding_index];
    auto image = image_res.GetSharp(info);

    // Sample instructions must be handled separately using address register data.
    if (inst.GetOpcode() == IR::Opcode::ImageSampleRaw) {
        // A sampled image and an atomic storage image cannot share a single
        // SPIR-V descriptor declaration. Reject rather than binding an
        // integer storage view as a sampled float image.
        if (image_res.atomic_uint_view) {
            info.translation_failed = true;
            info.requires_virtual_execution = true;
            return;
        }
        return PatchImageSampleArgs(inst, info, image_res, image);
    }

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const auto view_type = image.GetViewType(image_res.is_array);

    if (inst.GetOpcode() == IR::Opcode::ImageQueryLodRaw) {
        if (image_res.is_written) {
            info.translation_failed = true;
            info.requires_virtual_execution = true;
            return;
        }
        // Array layer is not part of OpImageQueryLod's coordinate. The
        // backend also represents cube images as 2D arrays, so omit face.
        auto* body = inst.Arg(2).Inst();
        IR::Value coords;
        switch (view_type) {
        case AmdGpu::ImageType::Color1D:
        case AmdGpu::ImageType::Color1DArray:
            coords = body->Arg(0);
            break;
        case AmdGpu::ImageType::Color2D:
        case AmdGpu::ImageType::Color2DArray:
        case AmdGpu::ImageType::Cube:
            coords = ir.CompositeConstruct(body->Arg(0), body->Arg(1));
            break;
        case AmdGpu::ImageType::Color3D:
            coords = ir.CompositeConstruct(body->Arg(0), body->Arg(1), body->Arg(2));
            break;
        case AmdGpu::ImageType::Color2DMsaa:
        case AmdGpu::ImageType::Color2DMsaaArray:
            inst.ReplaceUsesWith(ir.CompositeConstruct(ir.Imm32(0.0f), ir.Imm32(0.0f)));
            return;
        default:
            UNREACHABLE_MSG("Unknown query LOD image type {}", view_type);
        }
        inst.ReplaceUsesWith(ir.ImageQueryLod(image_handle, coords, inst_info));
        return;
    }

    // Now that we know the image type, adjust texture coordinate vector.
    IR::Inst* body = inst.Arg(1).TryInst();
    if (!body) {
        RejectUnsupportedImage(info, "Malformed image coordinate");
        return;
    }
    const bool is_msaa = view_type == AmdGpu::ImageType::Color2DMsaa;
    const bool is_msaa_array = view_type == AmdGpu::ImageType::Color2DMsaaArray;
    if (inst_info.has_lod && is_msaa_array) {
        RejectUnsupportedImage(info, "MSAA array image LOD");
        return;
    }
    if (inst_info.has_lod && is_msaa) {
        if (body->NumArgs() <= 2) {
            RejectUnsupportedImage(info, "Malformed MSAA image LOD");
            return;
        }
        const auto mipid = body->Arg(2);
        if (!mipid.IsImmediate() || mipid.U32() != 0) {
            RejectUnsupportedImage(info, "Non-zero MSAA image LOD");
            return;
        }
    }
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

    const auto has_ms = is_msaa || is_msaa_array;
    // If we are binding a single mip level as fallback, drop the argument
    const auto lod =
        (inst_info.has_lod && image_res.mip_fallback_mode != MipStorageFallbackMode::ConstantIndex)
            ? IR::U32{arg}
            : IR::U32{};
    const auto ms = has_ms ? IR::U32{arg} : IR::U32{};

    const auto is_storage = image_res.is_written;
    const bool is_integer = AmdGpu::IsInteger(image.GetNumberFmt());
    if (IsPackedImageInstruction(inst)) {
        const auto layout = NativePackedImageLayout::Describe(image);
        const bool store = inst.GetOpcode() == IR::Opcode::ImageWritePackedRaw;
        // Do not let a merged floating atomic or incompatible sampled view
        // silently change the packed interpretation. Storage read with LOD
        // needs the extension in the existing SPIR-V image backend.
        if (!layout || image_res.atomic_uint_view ||
            (!store && is_storage && inst_info.has_lod && !profile.supports_image_load_store_lod)) {
            RejectPackedImage(info);
            return;
        }
        if (store) {
            const auto value = layout->Unpack(ir, inst.Arg(2));
            ir.ImageWrite(image_handle, coords, lod, ms, value, inst_info);
            inst.Invalidate();
        } else {
            const auto texel = ir.ImageRead(image_handle, coords, lod, ms, inst_info);
            const bool sign = (inst.Arg(2).U32() & 16u) != 0;
            inst.ReplaceUsesWith(layout->Pack(ir, texel, sign));
        }
        return;
    }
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

void ResourcePatchingPass(Shader::Info& info, const ResourceDiscoveryList& resources,
                          const Profile& profile) {
    // Iterate over discovered resources and patch them after finding the sharp.
    // Pass 1: Track resource sharps
    Descriptors descriptors{info};
    for (const auto& usage : resources) {
        IR::Inst& inst = *usage.user;
        if (IsBufferInstruction(inst)) {
            PatchBufferSharp(usage, info, descriptors, profile);
        } else if (IsImageInstruction(inst)) {
            PatchImageSharp(usage, info, descriptors, profile);
        }
        if (info.translation_failed)
            return;
    }

    // Pass 2: Patch instruction args
    for (const auto& usage : resources) {
        IR::Inst& inst = *usage.user;
        if (IsBufferInstruction(inst)) {
            PatchBufferArgs(inst, info);
        } else if (IsImageInstruction(inst)) {
            PatchImageArgs(inst, info, profile);
        } else if (IsDataRingInstruction(inst)) {
            PatchGlobalDataShareAccess(inst, info, descriptors, profile);
        }
        if (info.translation_failed)
            return;
    }
}

} // namespace Shader::Optimization
