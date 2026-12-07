// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace Shader::Virtual {

// Physical subresource intervals, independent of snapshot-relative coordinates.
// These intervals are only comparable after backing identity has been proven.
struct ImageSubresourceRange {
    using U32 = std::uint32_t;
    U32 base_mip{};
    U32 mip_count{};
    U32 base_layer{};
    U32 layer_count{};

    bool Valid(U32 backing_mips, U32 backing_layers) const {
        return mip_count && layer_count && base_mip < backing_mips &&
               base_layer < backing_layers && mip_count <= backing_mips - base_mip &&
               layer_count <= backing_layers - base_layer;
    }

    static bool AxisOverlaps(U32 a, U32 ac, U32 b, U32 bc) {
        return ac && bc && (a <= b ? b - a < ac : a - b < bc);
    }

    bool Overlaps(const ImageSubresourceRange& other) const {
        return AxisOverlaps(base_mip, mip_count, other.base_mip, other.mip_count) &&
               AxisOverlaps(base_layer, layer_count, other.base_layer, other.layer_count);
    }

    // Independent snapshots may overlap only if neither can publish writes.
    // Disjoint writable views use distinct snapshots and upload only their
    // visible subresources. An unknown or invalid backing is never admitted.
    bool CanSnapshotSeparately(const ImageSubresourceRange& other, U32 backing_mips,
                               U32 backing_layers, bool writes, bool other_writes) const {
        return Valid(backing_mips, backing_layers) &&
               other.Valid(backing_mips, backing_layers) &&
               (!(writes || other_writes) || !Overlaps(other));
    }
};

struct ImageSnapshotLayout {
    using U32 = std::uint32_t;
    using U64 = std::uint64_t;
    static constexpr U32 Extended = 1u << 31;
    static constexpr U32 FixedBorder = 1u << 30;
    static constexpr U32 Depth = 1u << 29;
    static constexpr U32 Integer = 1u << 28;
    static constexpr U32 MaxLevels = 15;

    enum class Kind : U32 { Image2D, Array2D, Volume, Cube, Image1D, Array1D };

    U32 width, height, slices;
    Kind kind;
    U32 levels;
    U32 words;
    std::array<U32, MaxLevels> offsets;

    bool Is1D() const {
        return kind == Kind::Image1D || kind == Kind::Array1D;
    }

    bool IsArray() const {
        return kind == Kind::Array2D || kind == Kind::Array1D;
    }

    U32 HeaderWords() const {
        return kind == Kind::Image2D ? 2 : 4;
    }

    U32 Width(U32 level) const {
        return std::max(1u, width >> level);
    }

    U32 Height(U32 level) const {
        return std::max(1u, height >> level);
    }

    U32 Slices(U32 level) const {
        return kind == Kind::Volume ? std::max(1u, slices >> level) : slices;
    }

    U64 Texels(U32 level) const {
        return U64{Width(level)} * Height(level) * Slices(level);
    }

    std::array<U32, 4> Header() const {
        return {width | (kind == Kind::Image2D ? 0u : Extended), height, slices,
                static_cast<U32>(kind)};
    }

    std::optional<U32> Texel(U32 mip, U32 x, U32 y, U32 z) const {
        if (mip >= levels || x >= Width(mip) || y >= Height(mip) || z >= Slices(mip))
            return std::nullopt;
        return offsets[mip] + ((z * Height(mip) + y) * Width(mip) + x) * 4u;
    }

    bool ValidDimensions() const {
        return width && height && slices && width <= 16384 && height <= 16384 && slices <= 16384 &&
               kind <= Kind::Array1D &&
               ((kind != Kind::Image2D && kind != Kind::Image1D) || slices == 1) &&
               (!Is1D() || height == 1) &&
               (kind != Kind::Cube || (width == height && slices % 6 == 0));
    }

    U32 MaxMipCount() const {
        return std::bit_width(std::max({width, height, kind == Kind::Volume ? slices : 1u}));
    }

    static std::optional<ImageSnapshotLayout> Create(U32 width, U32 height, U32 slices, Kind kind,
                                                     U32 levels) {
        ImageSnapshotLayout layout{width, height, slices, kind, levels, 0, {}};
        if (!layout.ValidDimensions() || !levels || levels > layout.MaxMipCount())
            return std::nullopt;
        U64 offset = layout.HeaderWords();
        for (U32 level = 0; level < levels; ++level) {
            layout.offsets[level] = static_cast<U32>(offset);
            offset += layout.Texels(level) * 4;
            if (offset > std::numeric_limits<U32>::max())
                return std::nullopt;
        }
        layout.words = static_cast<U32>(offset);
        return layout;
    }

    static std::optional<ImageSnapshotLayout> Decode(std::span<const U32> data) {
        if (data.size() < 2 || data.size() > std::numeric_limits<U32>::max())
            return std::nullopt;
        const bool extended = (data[0] & Extended) != 0;
        if (extended && (data.size() < 4 || !data[3]))
            return std::nullopt;
        ImageSnapshotLayout layout{data[0] & ~(Extended | FixedBorder | Depth | Integer), data[1],
                                   extended ? data[2] : 1u,
                                   extended ? static_cast<Kind>(data[3]) : Kind::Image2D,
                                   0, static_cast<U32>(data.size()), {}};
        if (!layout.ValidDimensions() ||
            ((data[0] & Depth) && (data[0] & Integer)) ||
            ((data[0] & Depth) && layout.kind != Kind::Image2D && layout.kind != Kind::Array2D))
            return std::nullopt;
        const U32 max_levels = layout.MaxMipCount();
        U64 offset = layout.HeaderWords();
        while (offset < layout.words && layout.levels < max_levels) {
            const U32 level = layout.levels++;
            layout.offsets[level] = static_cast<U32>(offset);
            offset += layout.Texels(level) * 4;
        }
        if (!layout.levels || offset != layout.words)
            return std::nullopt;
        return layout;
    }
};

// A flat raw snapshot has four canonical words per texel. Two views
// of the same physical allocation can therefore be synchronized one
// complete mip/layer interval at a time without touching either header.
// Volume and cube layouts need different physical coordinates.
struct FlatImageSnapshot {
    using U32 = std::uint32_t;
    using U64 = std::uint64_t;
    ImageSubresourceRange range;
    ImageSnapshotLayout layout;

    static std::optional<FlatImageSnapshot> Describe(ImageSubresourceRange range,
                                                      U32 backing_mips, U32 backing_layers,
                                                      std::span<const U32> words) {
        if (!range.Valid(backing_mips, backing_layers))
            return std::nullopt;
        const auto layout = ImageSnapshotLayout::Decode(words);
        if (!layout || layout->kind == ImageSnapshotLayout::Kind::Cube ||
            layout->kind == ImageSnapshotLayout::Kind::Volume ||
            (words.front() & (ImageSnapshotLayout::FixedBorder | ImageSnapshotLayout::Depth |
                              ImageSnapshotLayout::Integer)) ||
            layout->levels != range.mip_count || layout->slices != range.layer_count)
            return std::nullopt;
        return FlatImageSnapshot{range, *layout};
    }

    struct Slice {
        U32 first;
        U32 count;
    };

    std::optional<Slice> Layers(U32 physical_mip, U32 first_layer, U32 layers) const {
        if (physical_mip < range.base_mip || first_layer < range.base_layer || !layers)
            return std::nullopt;
        const U32 mip = physical_mip - range.base_mip;
        const U32 layer = first_layer - range.base_layer;
        if (mip >= range.mip_count || layer >= range.layer_count ||
            layers > range.layer_count - layer)
            return std::nullopt;
        const U64 stride = U64{layout.Width(mip)} * layout.Height(mip) * 4;
        const U64 first = U64{layout.offsets[mip]} + stride * layer;
        const U64 count = stride * layers;
        if (first > layout.words || count > layout.words - first)
            return std::nullopt;
        return Slice{static_cast<U32>(first), static_cast<U32>(count)};
    }

    // Called with one contiguous span per shared mip. All arithmetic is
    // relative to the verified physical subresource coordinates. The
    // callback may compare the initial contents or plan a publication.
    template <typename Visit>
    bool VisitOverlap(const FlatImageSnapshot& other, Visit&& visit) const {
        if (layout.Is1D() != other.layout.Is1D() ||
            layout.IsArray() != other.layout.IsArray())
            return false;
        if (!range.Overlaps(other.range))
            return true;
        const U32 mip_start = std::max(range.base_mip, other.range.base_mip);
        const U32 layer_start = std::max(range.base_layer, other.range.base_layer);
        const U64 mip_end = std::min(U64{range.base_mip} + range.mip_count,
                                     U64{other.range.base_mip} + other.range.mip_count);
        const U64 layer_end = std::min(U64{range.base_layer} + range.layer_count,
                                       U64{other.range.base_layer} + other.range.layer_count);
        const U32 layers = static_cast<U32>(layer_end - layer_start);
        for (U64 physical = mip_start; physical < mip_end; ++physical) {
            const U32 m = static_cast<U32>(physical);
            const U32 a = m - range.base_mip, b = m - other.range.base_mip;
            if (layout.Width(a) != other.layout.Width(b) ||
                layout.Height(a) != other.layout.Height(b))
                return false;
            const auto lhs = Layers(m, layer_start, layers);
            const auto rhs = other.Layers(m, layer_start, layers);
            if (!lhs || !rhs || lhs->count != rhs->count || !visit(*lhs, *rhs))
                return false;
        }
        return true;
    }
};

} // namespace Shader::Virtual
