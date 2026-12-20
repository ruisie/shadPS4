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
            ((data[0] & Depth) && layout.kind != Kind::Image2D &&
             layout.kind != Kind::Array2D && layout.kind != Kind::Volume &&
             layout.kind != Kind::Cube && layout.kind != Kind::Image1D &&
             layout.kind != Kind::Array1D))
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

    using Descriptor = std::array<U32, 8>;

    // GCN image resource words: only the flat view's base mip and array
    // bounds may differ. All storage format, extent, pitch, tile mode,
    // swizzle, memory type and reserved bits remain part of the identity.
    static Descriptor BackingDescriptor(Descriptor descriptor) {
        descriptor[3] &= ~(15u << 12);
        descriptor[5] &= ~0x03ffffffu;
        return descriptor;
    }

    // 32-bit scalar/vector integer and float formats have identical
    // physical fields and identical raw canonical dwords. Changing the
    // numeric interpretation does not transform a stored texel. The
    // renderer separately proves that its Vulkan cache image uses this
    // same physical component layout. Narrow/packed/normalized formats
    // must retain their numeric format in the backing identity.
    static U32 Raw32Components(const Descriptor& descriptor) {
        const U32 data = (descriptor[1] >> 20u) & 63u;
        const U32 number = (descriptor[1] >> 26u) & 15u;
        if (number != 4u && number != 5u && number != 7u)
            return 0u;
        switch (data) {
        case 4u: return 1u;
        case 11u: return 2u;
        case 14u: return 4u;
        default: return 0u;
        }
    }

    static Descriptor RawBackingDescriptor(Descriptor descriptor) {
        if (Raw32Components(descriptor))
            descriptor[1] = (descriptor[1] & ~(15u << 26u)) | (4u << 26u);
        return BackingDescriptor(descriptor);
    }

    // These formats have a one-to-one mapping from every physical texel
    // encoding to the raw four-word snapshot. Equal byte counts alone
    // are NOT sufficient for compressed, SNORM or narrow floating formats:
    // their canonical representation can lose bits or reject NaN payloads.
    static constexpr U32 ReinterpretableBytes(U32 word1) {
        const U32 data = (word1 >> 20u) & 63u;
        const U32 number = (word1 >> 26u) & 15u;
        const bool integer = number == 4u || number == 5u;
        if (integer || number == 7u) {
            if (data == 4u) return 4;
            if (data == 8u && integer) return 4;
            if (data == 11u) return 8;
            if (data == 13u) return 12;
            if (data == 14u) return 16;
            if (data == 34u && number == 7u) return 4;
        }
        if (!integer && number != 0u)
            return 0;
        switch (data) {
        case 1u: return 1;
        case 2u:
        case 3u: return 2;
        case 5u:
        case 8u:
        case 9u:
        case 10u: return 4;
        case 34u: return number == 7u ? 4u : 0u;
        case 12u: return 8;
        default: return 0;
        }
    }

    static constexpr U32 ReinterpretableBytes(const Descriptor& descriptor) {
        return ReinterpretableBytes(descriptor[1]);
    }

    // Partial codecs have the same physical identity, but admission
    // additionally requires every captured and produced texel to
    // round-trip. SNORM's redundant minimum code and exceptional narrow
    // float encodings are rejected before publication.
    static constexpr U32 CoherentBytes(U32 word1) {
        if (const U32 bytes = ReinterpretableBytes(word1))
            return bytes;
        const U32 data = (word1 >> 20u) & 63u;
        const U32 number = (word1 >> 26u) & 15u;
        if (number == 1u)
            return ReinterpretableBytes(word1 & ~(15u << 26u));
        if (number != 7u)
            return 0;
        switch (data) {
        case 2u: return 2;
        case 5u:
        case 6u:
        case 7u: return 4;
        case 12u: return 8;
        case 13u: return 12;
        default: return 0;
        }
    }

    static constexpr U32 CoherentBytes(const Descriptor& descriptor) {
        return CoherentBytes(descriptor[1]);
    }

    static constexpr U32 CoherentComponents(U32 word1) {
        if (!CoherentBytes(word1))
            return 0;
        switch ((word1 >> 20u) & 63u) {
        case 1u:
        case 2u:
        case 4u: return 1;
        case 3u:
        case 5u:
        case 11u: return 2;
        case 6u:
        case 7u: return 3;
        case 8u: return 4;
        case 13u: return 3;
        case 34u: return 3;
        case 9u:
        case 10u:
        case 12u:
        case 14u: return 4;
        default: return 0;
        }
    }

    static constexpr bool IdentityPhysicalSelection(U32 word1, U32 word3) {
        const U32 components = CoherentComponents(word1);
        if (!components)
            return false;
        for (U32 c = 0; c < components; ++c)
            if (((word3 >> (3u * c)) & 7u) != 4u + c)
                return false;
        return true;
    }

    static constexpr bool PreservesFixedBorder(U32 word1, U32 word3) {
        if (CoherentComponents(word1) != 4 || ((word3 >> 9u) & 7u) != 7u)
            return false;
        for (U32 c = 0; c < 3; ++c) {
            const U32 selector = (word3 >> (3u * c)) & 7u;
            if (selector < 4 || selector >= 7)
                return false;
        }
        return true;
    }

    // Physical identity is independent of component boundaries for the
    // admitted fixed-size, bit-preserving codecs. Use a valid UINT format
    // of the same texel size as the representative key, so an unsupported
    // format can never collide with one of these normalized keys.
    static Descriptor CoherentBackingDescriptor(Descriptor descriptor) {
        const U32 bytes = CoherentBytes(descriptor);
        if (bytes) {
            // Missing channels carry no physical bits. The raw image path
            // admits only identity selection of actual components and does
            // not expose descriptor-selected absent components.
            if (IdentityPhysicalSelection(descriptor[1], descriptor[3]))
                descriptor[3] = (descriptor[3] & ~4095u) | 0xfacu;
            const U32 data = bytes == 1 ? 1u : bytes == 2 ? 2u : bytes == 4 ? 4u :
                             bytes == 8 ? 11u : bytes == 12 ? 13u : 14u;
            descriptor[1] = (descriptor[1] & ~(1023u << 20u)) |
                            (data << 20u) | (4u << 26u);
        }
        return BackingDescriptor(descriptor);
    }

    static std::optional<FlatImageSnapshot> FromDescriptor(
        const Descriptor& descriptor, std::span<const U32> words) {
        const U32 type = descriptor[3] >> 28;
        const bool one_d = type == 8 || type == 12;
        const bool array = type == 12 || type == 13;
        if (!one_d && !array && type != 9)
            return std::nullopt;
        const U32 width = (descriptor[2] & 16383u) + 1;
        const U32 height = ((descriptor[2] >> 14) & 16383u) + 1;
        const U32 base_mip = (descriptor[3] >> 12) & 15u;
        const U32 last_mip = (descriptor[3] >> 16) & 15u;
        const U32 base_layer = descriptor[5] & 8191u;
        const U32 last_layer = (descriptor[5] >> 13) & 8191u;
        U32 backing_layers = (descriptor[4] & 8191u) + 1;
        if (descriptor[3] & (1u << 25))
            backing_layers = std::bit_ceil(backing_layers);
        if (base_mip > last_mip || base_layer > last_layer ||
            last_mip >= std::bit_width(std::max(width, height)) ||
            (one_d && height != 1) ||
            (!array && (base_layer || last_layer || backing_layers != 1)))
            return std::nullopt;
        const ImageSubresourceRange range{base_mip, last_mip - base_mip + 1,
                                           base_layer, last_layer - base_layer + 1};
        auto result = Describe(range, last_mip + 1, backing_layers, words);
        if (!result || result->layout.Is1D() != one_d ||
            result->layout.IsArray() != array ||
            result->layout.width != std::max(1u, width >> base_mip) ||
            result->layout.height != std::max(1u, height >> base_mip))
            return std::nullopt;
        return result;
    }

    // Translate a source view-relative texel into another view's coordinate
    // system. A missing result means that the target does not expose the
    // physical subresource, not that its allocation is absent.
    std::optional<U32> MapTexel(const FlatImageSnapshot& target, U32 mip, U32 x,
                                U32 y, U32 layer) const {
        if (!layout.Texel(mip, x, y, layer))
            return std::nullopt;
        const U64 physical_mip = U64{range.base_mip} + mip;
        const U64 physical_layer = U64{range.base_layer} + layer;
        if (physical_mip < target.range.base_mip || physical_layer < target.range.base_layer ||
            physical_mip - target.range.base_mip >= target.range.mip_count ||
            physical_layer - target.range.base_layer >= target.range.layer_count)
            return std::nullopt;
        return target.layout.Texel(static_cast<U32>(physical_mip - target.range.base_mip), x, y,
                                  static_cast<U32>(physical_layer - target.range.base_layer));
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
