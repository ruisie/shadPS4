// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <utility>
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/frontend/opcodes.h"
#include "shader_recompiler/ir/attribute.h"

namespace Shader::Gcn {

/**
 * s_load_dwordx4 s[8:11], s[2:3], 0x00
 * s_load_dwordx4 s[12:15], s[2:3], 0x04
 * s_load_dwordx4 s[16:19], s[2:3], 0x08
 * s_waitcnt     lgkmcnt(0)
 * buffer_load_format_xyzw v[4:7], v0, s[8:11], 0 idxen
 * buffer_load_format_xyz v[8:10], v0, s[12:15], 0 idxen
 * buffer_load_format_xy v[12:13], v0, s[16:19], 0 idxen
 * s_waitcnt     0
 * s_setpc_b64   s[0:1]

 * s_load_dwordx4  s[4:7], s[2:3], 0x0
 * s_waitcnt       lgkmcnt(0)
 * buffer_load_format_xyzw v[4:7], v0, s[4:7], 0 idxen
 * s_load_dwordx4  s[4:7], s[2:3], 0x8
 * s_waitcnt       lgkmcnt(0)
 * buffer_load_format_xyzw v[8:11], v0, s[4:7], 0 idxen
 * s_waitcnt       vmcnt(0) & expcnt(0) & lgkmcnt(0)
 * s_setpc_b64     s[0:1]

 * A normal fetch shader looks like the above, the instructions are generated
 * using input semantics on cpu side. Load instructions can either be separate or interleaved
 * We take the reverse way, extract the original input semantics from these instructions.
 **/

const u32* GetFetchShaderCode(const Info& info, u32 sgpr_base) {
    if ((sgpr_base & 1u) || sgpr_base >= info.user_data.size() ||
        info.user_data.size() - sgpr_base < 2 || (info.user_data[sgpr_base] & 3u))
        return nullptr;
    const u32* code;
    std::memcpy(&code, &info.user_data[sgpr_base], sizeof(code));
    return code;
}

bool ParseFetchShader(const Shader::Info& info, FetchShaderData& out_fetch_data) {
    if (!info.has_fetch_shader) {
        return false;
    }

    FetchShaderData data;

    struct VsharpLoad {
        u32 dword_offset{};
        u32 base_sgpr{};
        bool loaded{};
    };
    std::array<VsharpLoad, 104> loads{};

    const auto* code = GetFetchShaderCode(info, info.fetch_shader_sgpr_base);
    if (!code)
        return false;
    const u32* ptr = code;
    while (ptr - code < MaxFetchShaderWords) {
        const u32 word0 = *(ptr++);
        const auto encoding = GetInstructionEncoding(word0);

        if (encoding == InstEncoding::SOP1) {
            const auto opcode = OpcodeSOP1((word0 >> 8) & 0xff);
            const u32 link = word0 & 255u;
            if (opcode != OpcodeSOP1::S_SETPC_B64 || (link & 1u) || link >= ScalarGPRMax)
                return false;
            data.size = static_cast<u32>(ptr - code) * sizeof(u32);
            out_fetch_data = std::move(data);
            return true;
        } else if (encoding == InstEncoding::SMRD) {
            const auto opcode = OpcodeSMRD((word0 >> 22) & 0x1f);
            const u32 sdst = (word0 >> 15) & 0x7f;
            const u32 sbase = (word0 >> 9) & 0x3f;
            const u32 offset = word0 & 0xff;
            if (opcode != OpcodeSMRD::S_LOAD_DWORDX4 || (word0 & (1u << 8)) == 0 ||
                (sdst & 3u) || sdst > loads.size() - 4 || sbase * 2 + 1 >= info.user_data.size())
                return false;
            loads[sdst] = VsharpLoad{offset, sbase * 2, true};
        } else if (encoding == InstEncoding::VOP2) {
            const auto opcode = OpcodeVOP2((word0 >> 25) & 0x3f);
            const u32 src0 = word0 & 0x1ff;
            const u32 vsrc1 = (word0 >> 9) & 0xff;
            const u32 vdst = (word0 >> 17) & 0xff;
            if (opcode != OpcodeVOP2::V_ADD_I32 || src0 >= info.user_data.size() || src0 >= 16 ||
                vsrc1 != vdst || (vdst != 0 && vdst != 3) || !data.attributes.empty())
                return false;
            auto& offset = vdst == 0 ? data.vertex_offset_sgpr : data.instance_offset_sgpr;
            if (offset != -1)
                return false;
            offset = static_cast<s8>(src0);
        } else if (encoding == InstEncoding::MUBUF || encoding == InstEncoding::MTBUF) {
            if (ptr - code == MaxFetchShaderWords || data.attributes.size() == IR::NumParams ||
                (word0 & 4095u) > 255u || (word0 & 0x3000u) != 0x2000u)
                return false;
            const u32 word1 = *(ptr++);
            const u32 srsrc = ((word1 >> 16) & 0x1f) * 4;
            if (srsrc >= loads.size() || !loads[srsrc].loaded || (word1 & 255u) > 3u ||
                (word1 >> 24) != 128u)
                return false;
            auto& attrib = data.attributes.emplace_back();
            attrib.dest_vgpr = (word1 >> 8) & 0xff;
            if (encoding == InstEncoding::MUBUF) {
                const auto opcode = OpcodeMUBUF((word0 >> 18) & 0x7f);
                if (opcode > OpcodeMUBUF::BUFFER_LOAD_FORMAT_XYZW)
                    return false;
                attrib.num_elements = (std::to_underlying(opcode) -
                                       std::to_underlying(OpcodeMUBUF::BUFFER_LOAD_FORMAT_X)) +
                                      1;
            } else {
                const auto opcode = OpcodeMTBUF((word0 >> 16) & 0x7);
                if (opcode > OpcodeMTBUF::TBUFFER_LOAD_FORMAT_XYZW)
                    return false;
                attrib.num_elements = (std::to_underlying(opcode) -
                                       std::to_underlying(OpcodeMTBUF::TBUFFER_LOAD_FORMAT_X)) +
                                      1;
            }
            if (u32{attrib.dest_vgpr} + attrib.num_elements > 256)
                return false;
            attrib.sgpr_base = loads[srsrc].base_sgpr;
            attrib.dword_offset = loads[srsrc].dword_offset;
            attrib.inst_offset = word0 & 0xfff;
            attrib.instance_data = word1 & 0xff;
            if (encoding == InstEncoding::MTBUF) {
                attrib.data_format = (word0 >> 19) & 0xf;
                attrib.num_format = (word0 >> 23) & 0x7;
            } else {
                attrib.data_format = 0;
                attrib.num_format = 0;
            }
        } else if (encoding == InstEncoding::SOPP) {
            const auto opcode = OpcodeSOPP((word0 >> 16) & 0x7f);
            if (opcode != OpcodeSOPP::S_WAITCNT && opcode != OpcodeSOPP::S_NOP)
                return false;
        } else if (encoding == InstEncoding::VOP1) {
            if (OpcodeVOP1((word0 >> 9) & 255u) != OpcodeVOP1::V_MOV_B32 || (word0 & 511u) != 242u ||
                ((word0 >> 17) & 255u) < 4)
                return false;
        } else {
            return false;
        }
    }

    return false;
}

} // namespace Shader::Gcn
