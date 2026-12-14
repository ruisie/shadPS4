// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>
#include <span>
#include <vector>

#include "shader_recompiler/info.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"

extern std::unique_ptr<AmdGpu::Liverpool> liverpool;

namespace Vulkan {

static constexpr u64 COPY_SHADER_HASH = 0xfefebf9f;

static bool ExecuteCopyShaderHLE(const Shader::Info& info, const AmdGpu::ComputeProgram& cs_program,
                                 Rasterizer& rasterizer) {
    auto& runtime = rasterizer.GetRuntime();
    auto& buffer_cache = rasterizer.GetBufferCache();

    // Copy shader defines three formatted buffers as inputs: control, source, and destination.
    const auto ctl_buf_sharp = info.buffers[0].GetSharp(info);
    const auto src_buf_sharp = info.buffers[1].GetSharp(info);
    const auto dst_buf_sharp = info.buffers[2].GetSharp(info);
    const auto buf_stride = src_buf_sharp.GetStride();

    struct CopyShaderControl {
        u32 dst_idx;
        u32 src_idx;
        u32 end;
    };
    static_assert(sizeof(CopyShaderControl) == 12);
    if (ctl_buf_sharp.GetStride() != sizeof(CopyShaderControl) ||
        buf_stride != dst_buf_sharp.GetStride() || !ctl_buf_sharp.base_address ||
        !src_buf_sharp.base_address || !dst_buf_sharp.base_address || !buf_stride ||
        cs_program.dim_x > std::numeric_limits<u32>::max() / sizeof(CopyShaderControl)) {
        return false;
    }
    const u64 control_bytes = u64{cs_program.dim_x} * sizeof(CopyShaderControl);
    if (ctl_buf_sharp.GetSize() < control_bytes ||
        rasterizer.MappedSize(ctl_buf_sharp.base_address, control_bytes) < control_bytes) {
        return false;
    }
    std::vector<CopyShaderControl> ctl_storage(cs_program.dim_x);
    const auto ctl_words =
        std::span{reinterpret_cast<u32*>(ctl_storage.data()), ctl_storage.size_bytes() / sizeof(u32)};
    if (!rasterizer.ReadVirtualShaderMemory(ctl_buf_sharp.base_address, ctl_words)) {
        LOG_ERROR(Render_Vulkan,
                  "Rejecting copy shader HLE with unreadable control buffer at {:#x}",
                  ctl_buf_sharp.base_address);
        return false;
    }

    const VideoCore::Buffer* last_src_buf{};
    const VideoCore::Buffer* last_dst_buf{};
    static std::vector<vk::BufferCopy> copies;
    copies.clear();
    copies.reserve(cs_program.dim_x);

    const auto do_copies = [&]() {
        if (!copies.empty()) {
            runtime.CopyBuffer(last_src_buf, last_dst_buf, copies);
            copies.clear();
        }
    };

    for (u32 i = 0; i < cs_program.dim_x; i++) {
        const auto& [dst_idx, src_idx, end] = ctl_storage[i];
        const u64 local_dst_offset = u64{dst_idx} * buf_stride;
        const u64 local_src_offset = u64{src_idx} * buf_stride;
        const u64 local_size = (u64{end} + 1) * buf_stride;
        if (local_dst_offset > std::numeric_limits<u32>::max() ||
            local_src_offset > std::numeric_limits<u32>::max() ||
            local_size > std::numeric_limits<u32>::max() ||
            local_dst_offset > dst_buf_sharp.GetSize() ||
            local_size > dst_buf_sharp.GetSize() - local_dst_offset ||
            local_src_offset > src_buf_sharp.GetSize() ||
            local_size > src_buf_sharp.GetSize() - local_src_offset ||
            local_dst_offset > std::numeric_limits<VAddr>::max() - dst_buf_sharp.base_address ||
            local_src_offset > std::numeric_limits<VAddr>::max() - src_buf_sharp.base_address ||
            !rasterizer.IsMapped(dst_buf_sharp.base_address + local_dst_offset, local_size) ||
            !rasterizer.IsMapped(src_buf_sharp.base_address + local_src_offset, local_size)) {
            return false;
        }

        const auto [src_buf, src_buf_offset] = buffer_cache.ObtainBuffer(
            src_buf_sharp.base_address + local_src_offset, static_cast<u32>(local_size));
        const auto [dst_buf, dst_buf_offset] = buffer_cache.ObtainBuffer(
            dst_buf_sharp.base_address + local_dst_offset, static_cast<u32>(local_size),
            VideoCore::ObtainBufferFlags::IsWritten);

        if (last_src_buf != src_buf || last_dst_buf != dst_buf) {
            do_copies();
            last_src_buf = src_buf;
            last_dst_buf = dst_buf;
        }

        copies.emplace_back(src_buf_offset, dst_buf_offset, local_size);
    }
    do_copies();

    return true;
}

bool ExecuteShaderHLE(const Shader::Info& info, const AmdGpu::Regs& regs,
                      const AmdGpu::ComputeProgram& cs_program, Rasterizer& rasterizer) {
    switch (info.pgm_hash) {
    case COPY_SHADER_HASH:
        return ExecuteCopyShaderHLE(info, cs_program, rasterizer);
    default:
        return false;
    }
}

} // namespace Vulkan
