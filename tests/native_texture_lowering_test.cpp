// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <cstdint>
#include <initializer_list>

#include "shader_recompiler/frontend/translate/native_texture_lowering.h"

using Shader::Gcn::TextureLowering::CanUseNativeGather;
using Shader::Gcn::TextureLowering::GatherPackedOffsetVaddrIndex;
using Shader::Gcn::TextureLowering::IsPortableGatherOffset;
using Shader::Gcn::TextureLowering::NativeGatherOperands;

int main() {
    assert(GatherPackedOffsetVaddrIndex == 4);
    NativeGatherOperands plain{.dmask = 1u};
    assert(CanUseNativeGather(plain));

    NativeGatherOperands depth{.is_depth = true, .dmask = 1u};
    assert(CanUseNativeGather(depth));
    depth.dmask = 2u;
    assert(!CanUseNativeGather(depth));

    for (const auto offset : {0u, 0x00000738u, 0x00003807u, 0x00070000u}) {
        assert(IsPortableGatherOffset(offset));
    }
    for (const auto offset : {0x00000009u, 0x00000037u, 0x00000800u, 0x00080000u}) {
        assert(!IsPortableGatherOffset(offset));
    }

    NativeGatherOperands offset{.has_offset = true, .offset_is_constant = true,
                                .packed_offset = 0x00000738u, .dmask = 1u};
    assert(CanUseNativeGather(offset));
    offset.offset_is_constant = false;
    assert(!CanUseNativeGather(offset));
    offset.offset_is_constant = true;
    offset.packed_offset = 0x00000008u;
    assert(!CanUseNativeGather(offset));

    NativeGatherOperands modified{.dmask = 1u};
    modified.has_lod = true;
    assert(!CanUseNativeGather(modified));
    modified = {.has_bias = true, .dmask = 1u};
    assert(!CanUseNativeGather(modified));
    modified = {.has_lod_clamp = true, .dmask = 1u};
    assert(!CanUseNativeGather(modified));
    modified = {.force_level_zero = true, .dmask = 1u};
    assert(!CanUseNativeGather(modified));
    modified = {.has_derivatives = true, .dmask = 1u};
    assert(!CanUseNativeGather(modified));
    modified = {.has_coarse_derivatives = true, .dmask = 1u};
    assert(!CanUseNativeGather(modified));

    assert(!CanUseNativeGather({.dmask = 0u}));
    assert(!CanUseNativeGather({.dmask = 3u}));
}
