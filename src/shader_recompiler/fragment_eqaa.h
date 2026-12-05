// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader_recompiler/fragment_merger.h"

namespace Shader::Fragment {

// Distinct guest counts; the coverage ID is not a physical attachment index.
struct EqaaLayout {
    Raw coverage{}, anchors{}, fragments{}, exposed{}, iterations{}, exports{}, alpha{};

    constexpr bool Valid() const {
        const auto count = [](Raw n) { return n && n <= 16 && !(n & (n - 1)); };
        return count(coverage) && count(anchors) && count(fragments) && count(exposed) &&
               count(iterations) && count(exports) && count(alpha) &&
               anchors <= coverage && fragments <= coverage && exposed <= coverage &&
               iterations <= coverage && exports <= coverage && alpha <= coverage;
    }
};

constexpr std::optional<EqaaLayout> DecodeEqaaLayout(Raw coverage_log2, Raw anchor_log2,
    Raw fragment_log2, Raw exposed_log2, Raw iteration_log2, Raw export_log2, Raw alpha_log2) {
    if (coverage_log2 > 4 || anchor_log2 > 4 || fragment_log2 > 4 || exposed_log2 > 4 ||
        iteration_log2 > 4 || export_log2 > 4 || alpha_log2 > 4)
        return std::nullopt;
    const EqaaLayout result{1u << coverage_log2, 1u << anchor_log2, 1u << fragment_log2,
        1u << exposed_log2, 1u << iteration_log2, 1u << export_log2, 1u << alpha_log2};
    if (!result.Valid())
        return std::nullopt;
    return result;
}

inline constexpr Raw UndefinedEqaaSlot = 16;
using EqaaMap = std::array<Raw, 16>;

// The entry width and optional undefined code are format/profile inputs;
// neither is inferred from the fragment count.
inline std::optional<EqaaMap> DecodeEqaaMap(std::uint64_t packed, Raw coverage, Raw slots,
    Raw entry_bits, std::optional<Raw> undefined_code = std::nullopt) {
    if (!coverage || coverage > 16 || !slots || slots > 16 || !entry_bits ||
        entry_bits > 4 || coverage * entry_bits > 64 ||
        slots > (1u << entry_bits) ||
        (undefined_code && (*undefined_code < slots || *undefined_code >= (1u << entry_bits))))
        return std::nullopt;
    EqaaMap result;
    result.fill(UndefinedEqaaSlot);
    for (Raw c = 0; c < coverage; ++c) {
        const Raw id = (packed >> (c * entry_bits)) & ((1u << entry_bits) - 1);
        if (undefined_code && id == *undefined_code)
            continue;
        if (id >= slots)
            return std::nullopt;
        result[c] = id;
    }
    return result;
}

inline bool ValidEqaaMap(const EqaaMap& map, Raw coverage, Raw slots) {
    if (!coverage || coverage > 16 || !slots || slots > 16)
        return false;
    for (Raw c = 0; c < 16; ++c)
        if (map[c] != UndefinedEqaaSlot && (c >= coverage || map[c] >= slots))
            return false;
    return true;
}

struct EqaaAnchor {
    Raw depth{};
    std::uint8_t stencil{};
    bool operator==(const EqaaAnchor&) const = default;
};

// One target, one pixel. Physical depth and color slots are independent.
// Coverage-to-slot assignment is supplied by a verified profile/capture.
struct EqaaPixel {
    EqaaLayout layout;
    EqaaMap color_map{}, depth_map{};
    std::array<RawColor, 16> fragments{};
    std::array<EqaaAnchor, 16> anchors{};

    bool Valid() const {
        return layout.Valid() && ValidEqaaMap(color_map, layout.coverage, layout.fragments) &&
               ValidEqaaMap(depth_map, layout.coverage, layout.anchors);
    }

    std::optional<RawColor> ColorAt(Raw coverage_id) const {
        if (!Valid() || coverage_id >= layout.coverage ||
            color_map[coverage_id] == UndefinedEqaaSlot)
            return std::nullopt;
        return fragments[color_map[coverage_id]];
    }
    std::optional<EqaaAnchor> DepthAt(Raw coverage_id) const {
        if (!Valid() || coverage_id >= layout.coverage ||
            depth_map[coverage_id] == UndefinedEqaaSlot)
            return std::nullopt;
        return anchors[depth_map[coverage_id]];
    }

    // Resolve an explicitly defined map; repeated fragment references count
    // once per coverage sample, not once per physical slot. Undefined samples
    // cannot silently become fragment zero.
    std::optional<RawColor> Resolve(ColorFormat format) const {
        if (!Valid() || format == ColorFormat::None ||
            static_cast<unsigned>(format) > static_cast<unsigned>(ColorFormat::Float32))
            return std::nullopt;
        std::array<double, 4> total{};
        for (Raw c = 0; c < layout.coverage; ++c) {
            const auto color = ColorAt(c);
            if (!color)
                return std::nullopt;
            for (Raw k = 0; k < 4; ++k) {
                if ((format == ColorFormat::Unorm8 || format == ColorFormat::Srgb8) &&
                    (*color)[k] > 255)
                    return std::nullopt;
                const float value = DecodeColor(format, (*color)[k], k);
                if (!std::isfinite(value))
                    return std::nullopt;
                total[k] += value;
            }
        }
        RawColor result{};
        for (Raw k = 0; k < 4; ++k)
            result[k] = EncodeColor(format, static_cast<float>(total[k] / layout.coverage), k);
        return result;
    }

    // Publish a supplied reassignment atomically. Each defined logical
    // coverage value must fit its requested physical slot without conflict.
    // Unspecified logical writes retain the old value; unused physical slots
    // retain their bytes. This never invents a new allocation/eviction rule.
    template <typename T>
    static bool Reassign(const EqaaMap& old_map, const EqaaMap& next_map, Raw coverage,
                         Raw slots, const std::array<std::optional<T>, 16>& writes,
                         std::array<T, 16>& storage) {
        if (!ValidEqaaMap(old_map, coverage, slots) || !ValidEqaaMap(next_map, coverage, slots))
            return false;
        std::array<std::optional<T>, 16> requested{};
        for (Raw c = 0; c < 16; ++c) {
            if (c >= coverage) {
                if (writes[c]) return false;
                continue;
            }
            const auto old = old_map[c], next = next_map[c];
            const auto value = writes[c] ? writes[c] :
                old == UndefinedEqaaSlot ? std::optional<T>{} : std::optional<T>{storage[old]};
            if (next == UndefinedEqaaSlot) {
                if (value) return false;
                continue;
            }
            if (!value || (requested[next] && *requested[next] != *value))
                return false;
            requested[next] = value;
        }
        for (Raw slot = 0; slot < slots; ++slot)
            if (requested[slot])
                storage[slot] = *requested[slot];
        return true;
    }

    bool Commit(const EqaaMap& next_color, const EqaaMap& next_depth,
                const std::array<std::optional<RawColor>, 16>& color_writes,
                const std::array<std::optional<EqaaAnchor>, 16>& depth_writes) {
        if (!Valid())
            return false;
        auto next = *this;
        if (!Reassign(color_map, next_color, layout.coverage, layout.fragments,
                      color_writes, next.fragments) ||
            !Reassign(depth_map, next_depth, layout.coverage, layout.anchors,
                      depth_writes, next.anchors))
            return false;
        next.color_map = next_color;
        next.depth_map = next_depth;
        *this = next;
        return true;
    }
};

} // namespace Shader::Fragment
