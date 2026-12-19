// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <optional>

#include "common/types.h"

namespace Shader {

// The guest export target is fixed by GCN. Renderer interfaces and private
// geometry streams may pack the enabled vectors independently.
enum class GraphicsOutputVector : u8 {
    Misc,
    ClipCull0,
    ClipCull1,
};

struct GraphicsOutputLayout {
    static constexpr u8 Unmapped = 3;
    static constexpr u32 FirstSpecialTarget = 13;

    std::array<u8, 3> packed_indices{Unmapped, Unmapped, Unmapped};
    u8 count{};

    static constexpr GraphicsOutputLayout Create(bool misc, bool ccdist0, bool ccdist1) {
        GraphicsOutputLayout layout{};
        const std::array enabled{misc, ccdist0, ccdist1};
        for (u32 vector = 0; vector < enabled.size(); ++vector) {
            if (enabled[vector])
                layout.packed_indices[vector] = layout.count++;
        }
        return layout;
    }

    static constexpr GraphicsOutputLayout AllEnabled() {
        return Create(true, true, true);
    }

    constexpr bool Valid() const {
        if (count > packed_indices.size())
            return false;
        u8 next = 0;
        for (u8 index : packed_indices) {
            if (index == Unmapped)
                continue;
            if (index >= count || index != next++)
                return false;
        }
        return next == count;
    }

    constexpr std::optional<u32> PackedIndex(GraphicsOutputVector vector) const {
        if (!Valid())
            return std::nullopt;
        const u32 index = static_cast<u32>(vector);
        if (index >= packed_indices.size() || packed_indices[index] == Unmapped)
            return std::nullopt;
        return packed_indices[index];
    }

    // OutputMap is indexed by the guest POS1/POS2/POS3 target, so its extent
    // includes holes before the highest enabled semantic vector.
    constexpr u32 OutputMapExtent() const {
        if (!Valid())
            return 0;
        for (u32 vector = packed_indices.size(); vector > 0; --vector) {
            if (packed_indices[vector - 1] != Unmapped)
                return vector;
        }
        return 0;
    }

    constexpr std::optional<u32> RawTarget(GraphicsOutputVector vector) const {
        const auto semantic = static_cast<u32>(vector);
        if (!PackedIndex(vector))
            return std::nullopt;
        return FirstSpecialTarget + semantic;
    }

    constexpr std::optional<GraphicsOutputVector> VectorForRawTarget(u32 target) const {
        if (!Valid() || target < FirstSpecialTarget || target >= FirstSpecialTarget + 3)
            return std::nullopt;
        const auto vector = static_cast<GraphicsOutputVector>(target - FirstSpecialTarget);
        return PackedIndex(vector) ? std::optional{vector} : std::nullopt;
    }

    constexpr std::optional<u32> PackedTarget(GraphicsOutputVector vector) const {
        const auto index = PackedIndex(vector);
        return index ? std::optional{FirstSpecialTarget + *index} : std::nullopt;
    }

    constexpr std::optional<GraphicsOutputVector> VectorForPackedTarget(u32 target) const {
        if (!Valid() || target < FirstSpecialTarget ||
            target >= FirstSpecialTarget + count)
            return std::nullopt;
        const u32 packed = target - FirstSpecialTarget;
        for (u32 vector = 0; vector < packed_indices.size(); ++vector) {
            if (packed_indices[vector] == packed)
                return static_cast<GraphicsOutputVector>(vector);
        }
        return std::nullopt;
    }

    // Six bits fit in the private GS stream header: two bits per semantic
    // vector, with 3 denoting an unmapped vector.
    constexpr u32 Encode() const {
        if (!Valid())
            return 0xffffffffu;
        return u32{packed_indices[0]} | (u32{packed_indices[1]} << 2) |
               (u32{packed_indices[2]} << 4);
    }

    static constexpr std::optional<GraphicsOutputLayout> Decode(u32 encoded) {
        if (encoded & ~0x3fu)
            return std::nullopt;
        GraphicsOutputLayout layout;
        for (u32 i = 0; i < layout.packed_indices.size(); ++i)
            layout.packed_indices[i] = static_cast<u8>((encoded >> (2 * i)) & 3u);
        for (u8 index : layout.packed_indices)
            layout.count += index != Unmapped;
        if (!layout.Valid())
            return std::nullopt;
        return layout;
    }

    bool operator==(const GraphicsOutputLayout&) const = default;
};

} // namespace Shader
