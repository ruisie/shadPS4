// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <numeric>
#include <utility>
#include <limits>
#include <vector>
#include "shader_recompiler/fragment_merger.h"
#include "shader_recompiler/fragment_quad.h"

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

// Candidate depth-anchor assignment: each logical coverage position selects
// the nearest of the first `anchors` sample locations. Stable iteration order
// makes equal-distance ties choose the lower anchor ID. This is an inferred
// renderer policy, not a claim about PS4's private anchor allocator.
inline std::optional<EqaaMap> CandidateDepthAnchorMap(std::span<const Point> positions,
                                                       Raw anchors) {
    if (positions.empty() || positions.size() > 16)
        return std::nullopt;
    const Raw coverage = static_cast<Raw>(positions.size());
    if (!coverage || coverage > 16 || (coverage & (coverage - 1)) || !anchors ||
        anchors > coverage || (anchors & (anchors - 1)) ||
        !std::ranges::all_of(positions, [](Point p) {
            return p.x >= 0 && p.x < Subpixel && p.y >= 0 && p.y < Subpixel;
        })) {
        return std::nullopt;
    }
    EqaaMap result;
    result.fill(UndefinedEqaaSlot);
    for (Raw sample = 0; sample < coverage; ++sample) {
        Raw best = 0;
        std::int64_t best_distance = std::numeric_limits<std::int64_t>::max();
        for (Raw anchor = 0; anchor < anchors; ++anchor) {
            const auto dx = positions[sample].x - positions[anchor].x;
            const auto dy = positions[sample].y - positions[anchor].y;
            const auto distance = dx * dx + dy * dy;
            if (distance < best_distance) {
                best_distance = distance;
                best = anchor;
            }
        }
        result[sample] = best;
    }
    return result;
}

inline std::optional<std::vector<EqaaMap>> CandidateDepthAnchorMaps(
    std::span<const Point> phase_positions, Raw coverage, Raw anchors, Raw origin_x, Raw origin_y,
    Raw width, Raw height, Raw layers) {
    if (!coverage || coverage > 16 || (coverage & (coverage - 1)) ||
        !anchors || anchors > coverage || (anchors & (anchors - 1)) ||
        phase_positions.size() != std::size_t{coverage} * 4 || !width || !height || !layers ||
        std::uint64_t{origin_x} + width > std::numeric_limits<Raw>::max() ||
        std::uint64_t{origin_y} + height > std::numeric_limits<Raw>::max())
        return std::nullopt;
    const std::uint64_t pixels = std::uint64_t{width} * height;
    if (!pixels || pixels > std::numeric_limits<std::size_t>::max() / layers)
        return std::nullopt;
    std::vector<EqaaMap> result(static_cast<std::size_t>(pixels * layers));
    for (std::size_t pixel = 0; pixel < result.size(); ++pixel) {
        const Raw local_pixel = static_cast<Raw>(pixel % pixels);
        const Raw x = origin_x + local_pixel % width;
        const Raw y = origin_y + local_pixel / width;
        const Raw phase = (x & 1u) | ((y & 1u) << 1);
        const auto positions = phase_positions.subspan(std::size_t{phase} * coverage, coverage);
        const auto mapping = CandidateDepthAnchorMap(positions, anchors);
        if (!mapping)
            return std::nullopt;
        result[pixel] = *mapping;
    }
    return result;
}

// Publish one ordered logical depth/stencil update to all coverage IDs that
// share its physical anchor. Color and shader state remain sample-local.
inline bool PropagateEqaaDepthAnchor(std::span<SampleState> logical,
                                     std::span<const EqaaMap> maps, Raw coverage,
                                     Raw updated_sample) {
    if (!coverage || coverage > 16 || (coverage & (coverage - 1)) ||
        logical.size() % coverage || maps.size() != logical.size() / coverage ||
        updated_sample >= logical.size())
        return false;
    const Raw pixel = updated_sample / coverage;
    const Raw sample = updated_sample % coverage;
    const auto& map = maps[pixel];
    const Raw anchor = map[sample];
    if (anchor >= coverage)
        return false;
    const auto depth = logical[updated_sample].depth;
    const auto stencil = logical[updated_sample].stencil;
    const Raw base = pixel * coverage;
    for (Raw alias = 0; alias < coverage; ++alias) {
        if (map[alias] == anchor) {
            logical[base + alias].depth = depth;
            logical[base + alias].stencil = stencil;
        }
    }
    return true;
}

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

// Encode the same explicit map format used for capture import. The
// undefined code is never inferred from the entry width or slot count.
inline std::optional<std::uint64_t> EncodeEqaaMap(const EqaaMap& map, Raw coverage, Raw slots,
    Raw entry_bits, std::optional<Raw> undefined_code = std::nullopt) {
    if (!ValidEqaaMap(map, coverage, slots) || !entry_bits || entry_bits > 4 ||
        coverage * entry_bits > 64 || slots > (1u << entry_bits) ||
        (undefined_code && (*undefined_code < slots || *undefined_code >= (1u << entry_bits))))
        return std::nullopt;
    std::uint64_t packed = 0;
    for (Raw c = 0; c < coverage; ++c) {
        Raw code = map[c];
        if (code == UndefinedEqaaSlot) {
            if (!undefined_code)
                return std::nullopt;
            code = *undefined_code;
        }
        packed |= std::uint64_t{code} << (c * entry_bits);
    }
    return packed;
}

struct EqaaMapEncoding {
    Raw coverage{}, slots{}, bits{};
    std::optional<Raw> undefined_code;

    bool Valid() const {
        return coverage && coverage <= 16 && !(coverage & (coverage - 1)) &&
               slots && slots <= coverage && !(slots & (slots - 1)) &&
               bits && bits <= 4 && coverage * bits <= 64 && slots <= (1u << bits) &&
               (!undefined_code || (*undefined_code >= slots && *undefined_code < (1u << bits)));
    }
    Raw Bytes() const { return (coverage * bits + 7u) / 8u; }

    // Captured rows can include padding bytes or a larger hardware pitch.
    // The caller supplies a verified linear row layout, not a tiled FMASK
    // address. Preserve all padding, including unused high bits.
    std::optional<std::size_t> RequiredBytes(Raw width, Raw height, std::size_t pitch) const {
        if (!Valid() || !width || !height || width > std::numeric_limits<std::size_t>::max() / Bytes())
            return std::nullopt;
        const std::size_t row = std::size_t{width} * Bytes();
        if (pitch < row || std::size_t{height - 1} >
            (std::numeric_limits<std::size_t>::max() - row) / pitch)
            return std::nullopt;
        return std::size_t{height - 1} * pitch + row;
    }

    std::optional<std::vector<EqaaMap>> DecodeRows(std::span<const std::uint8_t> source,
        Raw width, Raw height, std::size_t pitch) const {
        const auto required = RequiredBytes(width, height, pitch);
        if (!required || *required > source.size() ||
            std::uint64_t{width} * height > 4194304u / coverage)
            return std::nullopt;
        std::vector<EqaaMap> result;
        result.reserve(std::size_t{width} * height);
        for (Raw y = 0; y < height; ++y) {
            for (Raw x = 0; x < width; ++x) {
                const auto offset = std::size_t{y} * pitch + std::size_t{x} * Bytes();
                std::uint64_t packed = 0;
                for (Raw byte = 0; byte < Bytes(); ++byte)
                    packed |= std::uint64_t{source[offset + byte]} << (8u * byte);
                auto map = DecodeEqaaMap(packed, coverage, slots, bits, undefined_code);
                if (!map)
                    return std::nullopt;
                result.push_back(*map);
            }
        }
        return result;
    }

    bool EncodeRows(std::span<const EqaaMap> maps, std::span<std::uint8_t> destination,
                    Raw width, Raw height, std::size_t pitch) const {
        const auto required = RequiredBytes(width, height, pitch);
        if (!required || *required > destination.size() ||
            std::uint64_t{width} * height != maps.size() ||
            maps.size() > 4194304u / coverage)
            return false;
        std::vector<std::uint64_t> packed;
        packed.reserve(maps.size());
        for (const auto& map : maps) {
            const auto value = EncodeEqaaMap(map, coverage, slots, bits, undefined_code);
            if (!value)
                return false;
            packed.push_back(*value);
        }
        const Raw remainder = (coverage * bits) & 7u;
        for (Raw y = 0; y < height; ++y) {
            for (Raw x = 0; x < width; ++x) {
                const auto offset = std::size_t{y} * pitch + std::size_t{x} * Bytes();
                const auto value = packed[std::size_t{y} * width + x];
                for (Raw byte = 0; byte < Bytes(); ++byte) {
                    const Raw mask = byte + 1 == Bytes() && remainder ? (1u << remainder) - 1u : 255u;
                    destination[offset + byte] = static_cast<std::uint8_t>(
                        (destination[offset + byte] & ~mask) | ((value >> (8u * byte)) & mask));
                }
            }
        }
        return true;
    }
};

struct EqaaAnchor {
    Raw depth{};
    std::uint8_t stencil{};
    bool operator==(const EqaaAnchor&) const = default;
};

inline std::optional<RawColor> EncodeE5Resolve(const std::array<double, 3>& total,
                                               Raw coverage) {
    if (!coverage)
        return std::nullopt;
    std::array<float, 3> average{};
    for (Raw component = 0; component < 3; ++component) {
        const double value = total[component] / coverage;
        if (!std::isfinite(value) || value < 0.0 || value > 65408.0)
            return std::nullopt;
        average[component] = static_cast<float>(value);
    }
    const Raw packed = EncodeE5B9G9R9(average);
    return RawColor{std::bit_cast<Raw>(DecodeE5B9G9R9(packed, 0)),
                    std::bit_cast<Raw>(DecodeE5B9G9R9(packed, 1)),
                    std::bit_cast<Raw>(DecodeE5B9G9R9(packed, 2)), packed};
}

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
            !ValidColorFormat(format) || IntegerColor(format))
            return std::nullopt;
        if (format == ColorFormat::E5B9G9R9) {
            std::array<double, 3> total{};
            for (Raw c = 0; c < layout.coverage; ++c) {
                const auto color = ColorAt(c);
                if (!color)
                    return std::nullopt;
                for (Raw component = 0; component < 3; ++component) {
                    const float value = std::bit_cast<float>((*color)[component]);
                    if (!std::isfinite(value) || value < 0.f)
                        return std::nullopt;
                    total[component] += value;
                }
            }
            return EncodeE5Resolve(total, layout.coverage);
        }
        std::array<double, 4> total{};
        for (Raw c = 0; c < layout.coverage; ++c) {
            const auto color = ColorAt(c);
            if (!color)
                return std::nullopt;
            for (Raw k = 0; k < 4; ++k) {
                if ((*color)[k] > ColorComponentMask(format, k))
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

// Physical color planes have independent FMASK mappings. Depth and
// stencil share the explicitly supplied anchor mapping. This adapter
// keeps guest layout transport separate from the ordered shader merger.
// There is no synthesized FMASK allocation or eviction policy.
struct EqaaColorPlane {
    Raw slots{};
    std::vector<EqaaMap> maps;
    std::vector<RawColor> storage;
    bool operator==(const EqaaColorPlane&) const = default;
};

struct EqaaDepthPlane {
    Raw slots{};
    std::vector<EqaaMap> maps;
    std::vector<EqaaAnchor> storage;
    bool operator==(const EqaaDepthPlane&) const = default;
};

struct EqaaFrame {
    Raw width{}, height{}, layers{1}, coverage{};
    std::array<EqaaColorPlane, TargetCount> colors;
    EqaaDepthPlane depth;

    static constexpr Raw MaxLogicalSamples = 4194304;

    bool operator==(const EqaaFrame&) const = default;

    std::optional<Raw> Pixels() const {
        if (!width || !height || !layers || !coverage || coverage > 16 ||
            (coverage & (coverage - 1u)))
            return std::nullopt;
        const auto count = std::uint64_t{width} * height * layers;
        if (count > MaxLogicalSamples / coverage)
            return std::nullopt;
        return static_cast<Raw>(count);
    }

    static bool CountValid(Raw slots, Raw coverage) {
        return slots && slots <= coverage && !(slots & (slots - 1));
    }

    template <typename Plane>
    bool PlaneValid(const Plane& plane, Raw pixels, bool enabled) const {
        if (!enabled)
            return !plane.slots && plane.maps.empty() && plane.storage.empty();
        return CountValid(plane.slots, coverage) && plane.maps.size() == pixels &&
               plane.storage.size() == std::uint64_t{pixels} * plane.slots &&
               std::ranges::all_of(plane.maps, [&](const EqaaMap& map) {
                   return ValidEqaaMap(map, coverage, plane.slots);
               });
    }

    static bool DepthEnabled(const MergerState& state) {
        return state.depth_test || state.depth_write || state.depth_bounds || state.stencil_test;
    }

    bool Valid(const MergerState& state) const {
        const auto pixels = Pixels();
        if (!pixels || !ValidState(state) || !PlaneValid(depth, *pixels, DepthEnabled(state)))
            return false;
        for (Raw target = 0; target < TargetCount; ++target) {
            const auto format = state.targets[target].format;
            if (!PlaneValid(colors[target], *pixels, format != ColorFormat::None))
                return false;
            for (const auto& value : colors[target].storage)
                for (Raw c = 0; c < 4; ++c)
                    if (value[c] > ColorComponentMask(format, c))
                        return false;
        }
        for (const auto& anchor : depth.storage) {
            if (state.depth_format == DepthFormat::Unorm16 && anchor.depth > 65535u)
                return false;
            if (state.depth_format == DepthFormat::Float32 &&
                !std::isfinite(DecodeDepth(state.depth_format, anchor.depth)))
                return false;
        }
        return true;
    }

    // The restricted replay contract requires a defined prior color/depth
    // value for every logical coverage ID. Undefined FMASK entries need a
    // separate allocation profile rather than an invented clear value.
    std::optional<std::vector<SampleState>> Expand(const MergerState& state) const {
        if (!Valid(state))
            return std::nullopt;
        const Raw pixels = *Pixels();
        std::vector<SampleState> logical(std::size_t{pixels} * coverage);
        for (Raw pixel = 0; pixel < pixels; ++pixel) {
            for (Raw sample = 0; sample < coverage; ++sample) {
                auto& value = logical[std::size_t{pixel} * coverage + sample];
                if (depth.slots) {
                    const Raw slot = depth.maps[pixel][sample];
                    if (slot == UndefinedEqaaSlot)
                        return std::nullopt;
                    const auto& anchor = depth.storage[std::size_t{pixel} * depth.slots + slot];
                    value.depth = anchor.depth;
                    value.stencil = anchor.stencil;
                }
                for (Raw target = 0; target < TargetCount; ++target) {
                    const auto& plane = colors[target];
                    if (!plane.slots)
                        continue;
                    const Raw slot = plane.maps[pixel][sample];
                    if (slot == UndefinedEqaaSlot)
                        return std::nullopt;
                    value.colors[target] =
                        plane.storage[std::size_t{pixel} * plane.slots + slot];
                }
                if (!ValidSample(state, value))
                    return std::nullopt;
            }
        }
        return logical;
    }
};

// Transport canonical physical planes through explicitly pitched word
// buffers. This does not interpret a tiled texture or infer FMASK; a
// cache/download adapter supplies the observed physical slot layout.
// Each color slot has four raw component words. Each depth/stencil slot
// has one raw depth word and one stencil word.
struct EqaaPlaneTransfer {
    Raw width{}, height{}, slots{}, components{};
    std::size_t row_pitch{}, pixel_stride{}, slot_stride{};

    std::optional<std::size_t> RequiredWords() const {
        if (!width || !height || !slots || slots > 16 ||
            (slots & (slots - 1)) || (components != 2 && components != 4) ||
            slot_stride < components)
            return std::nullopt;
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        if (slots - 1 > (max - components) / slot_stride)
            return std::nullopt;
        const auto pixel_words = (slots - 1) * slot_stride + components;
        if (pixel_stride < pixel_words ||
            width - 1 > (max - pixel_words) / pixel_stride)
            return std::nullopt;
        const auto row_words = (width - 1) * pixel_stride + pixel_words;
        if (row_pitch < row_words || height - 1 > (max - row_words) / row_pitch)
            return std::nullopt;
        if (std::uint64_t{width} * height > EqaaFrame::MaxLogicalSamples / slots)
            return std::nullopt;
        return (height - 1) * row_pitch + row_words;
    }

    std::size_t Offset(Raw x, Raw y, Raw slot) const {
        return std::size_t{y} * row_pitch + std::size_t{x} * pixel_stride +
               std::size_t{slot} * slot_stride;
    }

    std::size_t SlotCount() const {
        return std::size_t{width} * height * slots;
    }
};

template <typename Value, typename Decode>
std::optional<std::vector<Value>> DecodeEqaaPlane(
    const EqaaPlaneTransfer& transfer, std::span<const Raw> words, Decode&& decode) {
    const auto required = transfer.RequiredWords();
    if (!required || *required > words.size())
        return std::nullopt;
    std::vector<Value> result;
    result.reserve(transfer.SlotCount());
    for (Raw y = 0; y < transfer.height; ++y)
        for (Raw x = 0; x < transfer.width; ++x)
            for (Raw slot = 0; slot < transfer.slots; ++slot) {
                const auto value = decode(words.subspan(transfer.Offset(x,y,slot),
                                                         transfer.components));
                if (!value)
                    return std::nullopt;
                result.push_back(*value);
            }
    return result;
}

inline std::optional<std::vector<RawColor>> ImportEqaaColor(
    const EqaaPlaneTransfer& transfer, std::span<const Raw> words, ColorFormat format) {
    if (transfer.components != 4 || format == ColorFormat::None || !ValidColorFormat(format))
        return std::nullopt;
    return DecodeEqaaPlane<RawColor>(transfer, words,
        [format](std::span<const Raw> slot) -> std::optional<RawColor> {
            RawColor result{};
            for (Raw c = 0; c < 4; ++c) {
                if (slot[c] > ColorComponentMask(format,c))
                    return std::nullopt;
                result[c] = slot[c];
            }
            return result;
        });
}

inline std::optional<std::vector<EqaaAnchor>> ImportEqaaDepth(
    const EqaaPlaneTransfer& transfer, std::span<const Raw> words, DepthFormat format) {
    if (transfer.components != 2 || format > DepthFormat::Float32)
        return std::nullopt;
    return DecodeEqaaPlane<EqaaAnchor>(transfer, words,
        [format](std::span<const Raw> slot) -> std::optional<EqaaAnchor> {
            if (slot[1] > 255u || (format == DepthFormat::Unorm16 && slot[0] > 65535u) ||
                (format == DepthFormat::Float32 && !std::isfinite(DecodeDepth(format,slot[0]))))
                return std::nullopt;
            return EqaaAnchor{slot[0],static_cast<std::uint8_t>(slot[1])};
        });
}

// Validate every slot before touching the caller's transfer buffer. Padding
// and unmapped words are preserved; malformed late slots cannot result in
// partial uploads. Source data is staged separately to permit aliasing.
template <typename Value, typename Encode>
bool EncodeEqaaPlane(const EqaaPlaneTransfer& transfer, std::span<const Value> values,
                     std::span<Raw> words, Encode&& encode) {
    const auto required = transfer.RequiredWords();
    if (!required || *required > words.size() || values.size() != transfer.SlotCount())
        return false;
    std::vector<std::array<Raw,4>> staged;
    staged.reserve(values.size());
    for (const auto& value : values) {
        const auto encoded = encode(value);
        if (!encoded)
            return false;
        staged.push_back(*encoded);
    }
    std::size_t index = 0;
    for (Raw y = 0; y < transfer.height; ++y)
        for (Raw x = 0; x < transfer.width; ++x)
            for (Raw slot = 0; slot < transfer.slots; ++slot) {
                const auto offset = transfer.Offset(x,y,slot);
                std::ranges::copy(std::span{staged[index++]}.first(transfer.components),
                                  words.begin() + offset);
            }
    return true;
}

inline bool ExportEqaaColor(const EqaaPlaneTransfer& transfer, std::span<const RawColor> values,
                            std::span<Raw> words, ColorFormat format) {
    if (transfer.components != 4 || format == ColorFormat::None || !ValidColorFormat(format))
        return false;
    return EncodeEqaaPlane(transfer, values, words,
        [format](const RawColor& value) -> std::optional<std::array<Raw,4>> {
            for (Raw c = 0; c < 4; ++c)
                if (value[c] > ColorComponentMask(format,c))
                    return std::nullopt;
            return value;
        });
}

inline bool ExportEqaaDepth(const EqaaPlaneTransfer& transfer, std::span<const EqaaAnchor> values,
                            std::span<Raw> words, DepthFormat format) {
    if (transfer.components != 2 || format > DepthFormat::Float32)
        return false;
    return EncodeEqaaPlane(transfer, values, words,
        [format](const EqaaAnchor& value) -> std::optional<std::array<Raw,4>> {
            if ((format == DepthFormat::Unorm16 && value.depth > 65535u) ||
                (format == DepthFormat::Float32 && !std::isfinite(DecodeDepth(format,value.depth))))
                return std::nullopt;
            return std::array<Raw,4>{value.depth,value.stencil,0,0};
        });
}

// Reassign only the pixels for which a captured map changed. All other
// mappings remain unchanged. A map update applies after its event epoch;
// its target/plane identity and pixel are explicit and independently
// validated. TargetCount denotes the shared depth/stencil anchor plane.
struct EqaaMapUpdate {
    Raw pixel{}, target{};
    EqaaMap next{};
};

struct EqaaEpoch {
    std::size_t first_event{}, event_count{};
    std::span<const EqaaMapUpdate> updates;
};

enum class EqaaReplayStatus {
    Success,
    InvalidFrame,
    InvalidEpoch,
    InvalidMap,
    MergeFailed,
    ConflictingSlots,
    CapacityExceeded,
};

struct EqaaReplayResult {
    EqaaReplayStatus status = EqaaReplayStatus::Success;
    std::uint64_t passed{};
    std::size_t epochs{}, events{};
};

inline constexpr std::uint64_t MaxEqaaReplayBytes = 512ull * 1024 * 1024;
inline constexpr std::uint64_t MaxEqaaEpochSamples = 16777216;

// Preflight memory and work before allocating a draw-private frame.
// The caller can choose a lower limit, but never exceed the hard bound.
inline bool EqaaReplayFits(const EqaaFrame& frame, std::uint64_t limit = MaxEqaaReplayBytes) {
    const auto pixels = frame.Pixels();
    if (!pixels)
        return false;
    limit = std::min(limit, MaxEqaaReplayBytes);
    const auto consume = [&](std::uint64_t count, std::uint64_t element,
                             std::uint64_t copies) {
        if (count > limit / element / copies)
            return false;
        limit -= count * element * copies;
        return true;
    };
    // Expanded logical frame and a backend transactional scratch copy.
    if (!consume(std::uint64_t{*pixels} * frame.coverage, sizeof(SampleState), 2))
        return false;
    if (!consume(*pixels, sizeof(std::uint16_t), 1) ||
        !consume(frame.depth.maps.size(), sizeof(EqaaMap), 3) ||
        !consume(frame.depth.storage.size(), sizeof(EqaaAnchor), 3))
        return false;
    for (const auto& plane : frame.colors)
        if (!consume(plane.maps.size(), sizeof(EqaaMap), 3) ||
            !consume(plane.storage.size(), sizeof(RawColor), 3))
            return false;
    return true;
}

inline bool ApplyEqaaMapUpdates(EqaaFrame& frame, std::span<const EqaaMapUpdate> updates) {
    const auto pixels = frame.Pixels();
    if (!pixels)
        return false;
    // Reject duplicate updates, including two identical updates. A
    // captured epoch is a single complete observation of its mappings.
    std::vector<std::pair<Raw, Raw>> touched;
    touched.reserve(updates.size());
    for (const auto& update : updates) {
        if (update.pixel >= *pixels || update.target > TargetCount)
            return false;
        const Raw slots = update.target == TargetCount ? frame.depth.slots
                                                       : frame.colors[update.target].slots;
        const auto& maps = update.target == TargetCount ? frame.depth.maps
                                                        : frame.colors[update.target].maps;
        if (maps.size() != *pixels || !slots || !ValidEqaaMap(update.next, frame.coverage, slots))
            return false;
        for (Raw c = 0; c < frame.coverage; ++c)
            if (update.next[c] == UndefinedEqaaSlot)
                return false;
        touched.emplace_back(update.target, update.pixel);
    }
    std::ranges::sort(touched);
    if (std::adjacent_find(touched.begin(), touched.end()) != touched.end())
        return false;
    for (const auto& update : updates) {
        if (update.target == TargetCount)
            frame.depth.maps[update.pixel] = update.next;
        else
            frame.colors[update.target].maps[update.pixel] = update.next;
    }
    return true;
}

struct EqaaColorClass {
    RawColor value{};
    Raw count{};
    Raw first_sample{UndefinedEqaaSlot};
    Raw mapped_slot{UndefinedEqaaSlot};
    bool has_unupdated{};
    Raw assigned_slot{UndefinedEqaaSlot};
};

inline bool CompactEqaaColorPlane(EqaaColorPlane& plane, EqaaMap& map,
                                  std::span<const SampleState> logical, Raw logical_base,
                                  Raw coverage, Raw target, std::span<const Raw> updated_masks,
                                  bool preserve_matching_raw = true) {
    if (!plane.slots || plane.slots > coverage || target >= TargetCount ||
        logical_base % coverage != 0 ||
        logical_base > logical.size() || coverage > logical.size() - logical_base ||
        (!updated_masks.empty() &&
         (logical_base > updated_masks.size() || coverage > updated_masks.size() - logical_base)) ||
        !ValidEqaaMap(map, coverage, plane.slots))
        return false;

    std::array<EqaaColorClass, 16> classes{};
    std::array<bool, 16> previously_referenced{};
    const std::size_t storage_base = std::size_t{logical_base / coverage} * plane.slots;
    if (storage_base > plane.storage.size() || plane.slots > plane.storage.size() - storage_base)
        return false;
    Raw class_count = 0;
    for (Raw sample = 0; sample < coverage; ++sample) {
        const Raw old_slot = map[sample];
        if (old_slot == UndefinedEqaaSlot)
            return false;
        previously_referenced[old_slot] = true;
        const auto value = logical[logical_base + sample].colors[target];
        Raw found = UndefinedEqaaSlot;
        for (Raw i = 0; i < class_count; ++i) {
            if (classes[i].value == value) {
                found = i;
                break;
            }
        }
        if (found == UndefinedEqaaSlot) {
            if (class_count == classes.size())
                return false;
            found = class_count++;
            classes[found].value = value;
            classes[found].first_sample = sample;
        }
        auto& color = classes[found];
        ++color.count;
        color.mapped_slot = color.mapped_slot == UndefinedEqaaSlot
                                ? old_slot
                                : std::min(color.mapped_slot, old_slot);
        color.has_unupdated |= updated_masks.empty() ||
                               (updated_masks[logical_base + sample] & (1u << target)) == 0;
    }

    std::array<Raw, 16> order{};
    std::iota(order.begin(), order.begin() + class_count, 0u);
    const auto higher_priority = [&](Raw lhs, Raw rhs) {
        const auto& a = classes[lhs];
        const auto& b = classes[rhs];
        if (a.has_unupdated != b.has_unupdated)
            return a.has_unupdated > b.has_unupdated;
        if (a.count != b.count)
            return a.count > b.count;
        return a.first_sample < b.first_sample;
    };
    std::ranges::sort(order.begin(), order.begin() + class_count, higher_priority);

    const Raw kept = std::min(plane.slots, class_count);
    std::array<bool, 16> used{};
    for (Raw rank = 0; rank < kept; ++rank) {
        auto& color = classes[order[rank]];
        if (!preserve_matching_raw) {
            if (color.mapped_slot < plane.slots && !used[color.mapped_slot]) {
                color.assigned_slot = color.mapped_slot;
                used[color.assigned_slot] = true;
            }
            continue;
        }
        for (Raw slot = 0; slot < plane.slots; ++slot) {
            if (previously_referenced[slot] &&
                plane.storage[storage_base + slot] == color.value) {
                color.assigned_slot = slot;
                used[slot] = true;
                break;
            }
        }
    }
    for (Raw rank = 0; rank < kept; ++rank) {
        auto& color = classes[order[rank]];
        if (color.assigned_slot != UndefinedEqaaSlot)
            continue;
        const auto free = std::ranges::find(used, false);
        if (free == used.end())
            return false;
        color.assigned_slot = static_cast<Raw>(free - used.begin());
        used[color.assigned_slot] = true;
    }
    if (!kept)
        return false;

    const Raw fallback = classes[order[0]].assigned_slot;
    EqaaMap next = map;
    for (Raw sample = 0; sample < coverage; ++sample) {
        const auto value = logical[logical_base + sample].colors[target];
        const auto found = std::ranges::find_if(
            std::span{classes}.first(class_count), [&](const auto& color) {
                return color.value == value;
            });
        if (found == std::span{classes}.first(class_count).end())
            return false;
        next[sample] = found->assigned_slot != UndefinedEqaaSlot ? found->assigned_slot :
            (map[sample] != UndefinedEqaaSlot && used[map[sample]] ? map[sample] : fallback);
    }
    for (Raw rank = 0; rank < kept; ++rank) {
        const auto& color = classes[order[rank]];
        plane.storage[storage_base + color.assigned_slot] = color.value;
    }
    map = next;
    return true;
}

// Compact logical coverage states according to the next observed mapping.
// Multiple coverage samples may refer to the same physical slot only if
// all their resulting values agree, including untouched coverage samples.
// Retain bytes of unused slots and reject contradictions transactionally.
// mapping_observations are already applied to frame and represent explicit
// slot choices, so they take precedence over candidate raw-color retention.
inline bool CompactEqaaFrame(EqaaFrame& frame, std::span<const SampleState> logical,
                             const MergerState& state, std::span<const Raw> updated_masks = {},
                             std::span<const EqaaMapUpdate> mapping_observations = {}) {
    const auto pixels = frame.Pixels();
    if (!pixels || logical.size() != std::uint64_t{*pixels} * frame.coverage ||
        (!updated_masks.empty() && updated_masks.size() != logical.size()) || !frame.Valid(state))
        return false;
    auto next = frame;
    std::vector<std::uint16_t> mapping_mask;
    if (!mapping_observations.empty()) {
        mapping_mask.resize(*pixels);
        for (const auto& update : mapping_observations) {
            if (update.pixel >= *pixels || update.target > TargetCount)
                return false;
            mapping_mask[update.pixel] |= std::uint16_t{1} << update.target;
        }
    }
    for (Raw pixel = 0; pixel < *pixels; ++pixel) {
        std::array<std::optional<EqaaAnchor>, 16> anchors{};
        for (Raw sample = 0; sample < frame.coverage; ++sample) {
            const auto& value = logical[std::size_t{pixel} * frame.coverage + sample];
            if (!ValidSample(state, value))
                return false;
            if (next.depth.slots) {
                const Raw slot = next.depth.maps[pixel][sample];
                const EqaaAnchor anchor{value.depth, value.stencil};
                if (slot == UndefinedEqaaSlot || (anchors[slot] && *anchors[slot] != anchor))
                    return false;
                anchors[slot] = anchor;
            }
        }
        for (Raw slot = 0; slot < next.depth.slots; ++slot)
            if (anchors[slot])
                next.depth.storage[std::size_t{pixel} * next.depth.slots + slot] = *anchors[slot];
        for (Raw target = 0; target < TargetCount; ++target) {
            auto& plane = next.colors[target];
            if (!plane.slots)
                continue;
            const bool has_mapping_observation =
                !mapping_mask.empty() && (mapping_mask[pixel] & (std::uint16_t{1} << target));
            if (!CompactEqaaColorPlane(plane, next.colors[target].maps[pixel], logical,
                                       std::size_t{pixel} * frame.coverage, frame.coverage, target,
                                       updated_masks, !has_mapping_observation))
                return false;
        }
    }
    frame = std::move(next);
    return true;
}

// Execute the established ordered merger on logical coverage samples.
// Every epoch ends at an explicitly supplied mapping observation. This
// supports unequal depth/color slot counts without interpreting a coverage
// sample as a Vulkan attachment sample. A failed late epoch leaves the
// entire physical frame and all its mappings unchanged.
template <typename Merge>
EqaaReplayResult ReplayEqaa(const MergerState& state, EqaaFrame& frame,
                            std::span<const OrderedSampleEvent> events,
                            std::span<const EqaaEpoch> epochs, Merge&& merge,
                            std::uint64_t max_bytes = MaxEqaaReplayBytes) {
    const auto pixels = frame.Pixels();
    if (!pixels || !frame.Valid(state) || state.schedule != Schedule::Late)
        return {EqaaReplayStatus::InvalidFrame};
    if (!EqaaReplayFits(frame, max_bytes) || events.size() > EqaaFrame::MaxLogicalSamples ||
        epochs.size() > EqaaFrame::MaxLogicalSamples ||
        epochs.size() > MaxEqaaEpochSamples / (std::uint64_t{*pixels} * frame.coverage))
        return {EqaaReplayStatus::CapacityExceeded};
    std::size_t cursor = 0;
    std::uint64_t last = 0;
    bool first = true;
    const auto logical_count = std::uint64_t{*pixels} * frame.coverage;
    for (const auto& epoch : epochs) {
        if (epoch.first_event != cursor || epoch.event_count > events.size() - cursor ||
            (!epoch.event_count && epoch.updates.empty()) ||
            epoch.updates.size() > std::uint64_t{*pixels} * (TargetCount + 1))
            return {EqaaReplayStatus::InvalidEpoch};
        for (const auto& event : events.subspan(cursor, epoch.event_count)) {
            if ((!first && event.ordinal <= last) || event.sample >= logical_count)
                return {EqaaReplayStatus::InvalidEpoch};
            first = false;
            last = event.ordinal;
        }
        cursor += epoch.event_count;
    }
    if (cursor != events.size())
        return {EqaaReplayStatus::InvalidEpoch};
    auto next = frame;
    auto logical = next.Expand(state);
    if (!logical)
        return {EqaaReplayStatus::InvalidFrame};
    EqaaReplayResult result;
    for (const auto& epoch : epochs) {
        std::vector<Raw> updated_masks;
        if (epoch.event_count) {
            if constexpr (requires {
                              merge(state, std::span<SampleState>{*logical},
                                    events.subspan(epoch.first_event, epoch.event_count),
                                    std::span<Raw>{});
                          }) {
                updated_masks.resize(logical->size());
            }
            const auto merged = [&] {
                if constexpr (requires {
                                  merge(state, std::span<SampleState>{*logical},
                                        events.subspan(epoch.first_event, epoch.event_count),
                                        std::span<Raw>{});
                              }) {
                    return merge(state, std::span<SampleState>{*logical},
                                 events.subspan(epoch.first_event, epoch.event_count),
                                 std::span<Raw>{updated_masks});
                } else {
                    return merge(state, std::span<SampleState>{*logical},
                                 events.subspan(epoch.first_event, epoch.event_count));
                }
            }();
            if (merged.status != MergeStatus::Success || merged.passed > epoch.event_count)
                return {EqaaReplayStatus::MergeFailed};
            result.passed += merged.passed;
        }
        if (!ApplyEqaaMapUpdates(next, epoch.updates))
            return {EqaaReplayStatus::InvalidMap};
        if (!CompactEqaaFrame(next, *logical, state, updated_masks, epoch.updates))
            return {EqaaReplayStatus::ConflictingSlots};
        ++result.epochs;
        result.events += epoch.event_count;
    }
    frame = std::move(next);
    return result;
}

inline EqaaReplayResult ReplayEqaaCpu(const MergerState& state, EqaaFrame& frame,
                                      std::span<const OrderedSampleEvent> events,
                                      std::span<const EqaaEpoch> epochs) {
    return ReplayEqaa(state, frame, events, epochs,
                      [](const MergerState& state, std::span<SampleState> samples,
                         std::span<const OrderedSampleEvent> events, std::span<Raw> updates) {
                          return MergeLateBatch(state, samples, events, updates);
                      });
}

// Resolve a physical plane with coverage weights. Unreferenced fragments
// never contribute; equal fragment IDs are intentionally counted multiple
// times. Integer render targets cannot use an averaging resolve.
inline std::optional<std::vector<RawColor>> ResolveEqaaPlane(
    const EqaaFrame& frame, Raw target, ColorFormat format) {
    const auto pixels = frame.Pixels();
    if (!pixels || target >= TargetCount || format == ColorFormat::None ||
        !ValidColorFormat(format) || IntegerColor(format) ||
        !frame.PlaneValid(frame.colors[target], *pixels, true))
        return std::nullopt;
    const auto& plane = frame.colors[target];
    std::vector<RawColor> result(*pixels);
    for (Raw pixel = 0; pixel < *pixels; ++pixel) {
        if (format == ColorFormat::E5B9G9R9) {
            std::array<double, 3> total{};
            for (Raw sample = 0; sample < frame.coverage; ++sample) {
                const Raw slot = plane.maps[pixel][sample];
                if (slot == UndefinedEqaaSlot)
                    return std::nullopt;
                const auto& value = plane.storage[std::size_t{pixel} * plane.slots + slot];
                for (Raw component = 0; component < 3; ++component) {
                    const float decoded = std::bit_cast<float>(value[component]);
                    if (!std::isfinite(decoded) || decoded < 0.f)
                        return std::nullopt;
                    total[component] += decoded;
                }
            }
            const auto resolved = EncodeE5Resolve(total, frame.coverage);
            if (!resolved)
                return std::nullopt;
            result[pixel] = *resolved;
            continue;
        }
        std::array<double, 4> total{};
        for (Raw sample = 0; sample < frame.coverage; ++sample) {
            const Raw slot = plane.maps[pixel][sample];
            if (slot == UndefinedEqaaSlot)
                return std::nullopt;
            const auto& value = plane.storage[std::size_t{pixel} * plane.slots + slot];
            for (Raw component = 0; component < 4; ++component) {
                if (value[component] > ColorComponentMask(format, component))
                    return std::nullopt;
                const float decoded = DecodeColor(format, value[component], component);
                if (!std::isfinite(decoded))
                    return std::nullopt;
                total[component] += decoded;
            }
        }
        for (Raw component = 0; component < 4; ++component)
            result[pixel][component] = EncodeColor(format,
                static_cast<float>(total[component] / frame.coverage), component);
    }
    return result;
}

} // namespace Shader::Fragment
