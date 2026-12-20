// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>
#include "shader_recompiler/virtual_wave_executor.h"

namespace Shader::Fragment {

using Word = Virtual::Word;
using Mask = Virtual::Mask;

// Candidate raster coordinates: x right, y down, 8 fractional bits. The
// caller supplies sample locations and scissor explicitly. Neither the
// quantization nor the sample layout is certified PS4 behavior.
constexpr std::int64_t Subpixel = 256;
constexpr std::int64_t CoordLimit = 1ll << 27;

struct Point {
    std::int64_t x{};
    std::int64_t y{};
};

using QuadSampleMasks = std::array<Word, 4>;
inline constexpr QuadSampleMasks AllQuadSamples{0xffffu, 0xffffu, 0xffffu, 0xffffu};

constexpr std::optional<QuadSampleMasks> DecodeQuadSampleMasks(
    const std::array<std::uint16_t, 4>& packed, Word samples) {
    if (!samples || samples > 16 || (samples & (samples - 1)))
        return std::nullopt;
    const Word sample_bits = (1u << samples) - 1;
    const Word repeat = 0xffffu / sample_bits;
    QuadSampleMasks masks{};
    for (Word lane = 0; lane < masks.size(); ++lane) {
        masks[lane] = packed[lane] & sample_bits;
        if (packed[lane] != masks[lane] * repeat)
            return std::nullopt;
    }
    return masks;
}

constexpr std::optional<std::array<Point, 64>> DecodeQuadSamplePositions(
    const std::array<std::array<Word, 4>, 4>& packed, Word samples) {
    if (!samples || samples > 16 || (samples & (samples - 1)))
        return std::nullopt;
    std::array<Point, 64> positions{};
    const auto center = [](Word nibble) {
        const auto offset = static_cast<int>(nibble ^ 8u) - 8;
        return Subpixel / 2 + offset * (Subpixel / 16);
    };
    for (Word lane = 0; lane < packed.size(); ++lane) {
        for (Word i = 0; i < samples; ++i) {
            const Word shift = (i % 4) * 8;
            const Word xy = (packed[lane][i / 4] >> shift) & 255u;
            positions[lane * samples + i] = {center(xy & 15u), center(xy >> 4)};
        }
    }
    return positions;
}

inline std::span<const Point> SamplePositionsForLane(std::span<const Point> shared,
                                                     std::span<const Point> per_lane, Word lane) {
    return per_lane.empty() ? shared : per_lane.subspan(lane * shared.size(), shared.size());
}

inline bool ValidSamplePositions(std::span<const Point> shared, std::span<const Point> per_lane) {
    if (shared.empty() || shared.size() > 16 ||
        (!per_lane.empty() && per_lane.size() != shared.size() * 4))
        return false;
    return std::ranges::all_of(per_lane.empty() ? shared : per_lane, [](Point sample) {
        return sample.x >= 0 && sample.x < Subpixel && sample.y >= 0 && sample.y < Subpixel;
    });
}

// An all-one stipple pattern cannot mask a fragment. The two control bits
// below change line coverage independently of the pattern and are excluded.
constexpr bool SolidLineStipple(std::uint32_t pa_sc_line_stipple,
                                std::uint32_t pa_su_line_stipple_cntl) {
    constexpr std::uint32_t pattern_mask = 0xffffu;
    constexpr std::uint32_t coverage_modifiers = (1u << 2) | (1u << 4);
    return (pa_sc_line_stipple & 0x8f000000u) == 0 &&
           (pa_su_line_stipple_cntl & ~0x1fu) == 0 &&
           (pa_sc_line_stipple & pattern_mask) == pattern_mask &&
           (pa_su_line_stipple_cntl & coverage_modifiers) == 0;
}

struct LineStipple {
    bool enabled{};
    std::uint16_t pattern{0xffffu};
    std::uint32_t repeat_count{1};
    bool reverse_bit_order{};
};

// GFX7 register fields define the pattern, repeat count and bit order. The
// phase/reset controls have device state beyond the current primitive. The
// virtual rasterizer admits the local phase-zero model only for the public
// EACH_PRIMITIVE auto-reset value.
constexpr std::optional<LineStipple> DecodeLineStipple(std::uint32_t pa_sc_line_stipple,
                                                       std::uint32_t pa_su_line_stipple_cntl) {
    if (SolidLineStipple(pa_sc_line_stipple, pa_su_line_stipple_cntl))
        return LineStipple{};
    constexpr std::uint32_t reserved_mask = 0x8f000000u;
    constexpr std::uint32_t control_mask = 0x1fu;
    constexpr std::uint32_t pattern_mask = 0xffffu;
    constexpr std::uint32_t repeat_mask = 0xffu << 16;
    constexpr std::uint32_t order_mask = 1u << 28;
    const std::uint32_t auto_reset = (pa_sc_line_stipple >> 29) & 3u;
    if ((pa_sc_line_stipple & reserved_mask) ||
        (pa_su_line_stipple_cntl & ~control_mask) ||
        (pa_su_line_stipple_cntl != 0) || auto_reset != 1u)
        return std::nullopt;
    const auto pattern = static_cast<std::uint16_t>(pa_sc_line_stipple & pattern_mask);
    const auto repeat_count = (pa_sc_line_stipple & repeat_mask) >> 16;
    if (!repeat_count)
        return std::nullopt;
    return LineStipple{true, pattern, repeat_count, bool(pa_sc_line_stipple & order_mask)};
}

struct Vertex {
    Point position;
    double reciprocal_w = 1.0;
    double depth{};
};

// Explicit screen-space coverage, separate from the interpolation basis.
struct SampleRectangle {
    Point min, max;
    bool Contains(Point p) const {
        return p.x >= min.x && p.x < max.x && p.y >= min.y && p.y < max.y;
    }
};

struct SampleLine {
    Point first, last;
    bool include_last{};
    // Half width in fixed-point framebuffer coordinates. The default keeps
    // the existing one-pixel diamond rule unchanged.
    std::int64_t half_width = Subpixel / 2;
    LineStipple stipple{};

    bool StipplePasses(Point sample) const {
        if (!stipple.enabled)
            return true;
        if (!stipple.repeat_count || stipple.repeat_count > 0xffu)
            return false;
        const auto dx = last.x - first.x;
        const auto dy = last.y - first.y;
        const bool x_major = std::abs(dx) >= std::abs(dy);
        const auto major_delta = x_major ? dx : dy;
        const auto major_position = x_major ? sample.x - first.x : sample.y - first.y;
        const auto progress = major_delta < 0 ? -major_position : major_position;
        const auto major_steps = std::max<std::int64_t>(0, progress / Subpixel);
        const auto bit_advance = static_cast<std::uint64_t>(major_steps) / stipple.repeat_count;
        const Word phase = static_cast<Word>(bit_advance & 15u);
        const Word bit = stipple.reverse_bit_order ? 15u - phase : phase;
        return (stipple.pattern & (1u << bit)) != 0;
    }

    bool Contains(Point sample) const {
        // A pixel diamond becomes an open axis-aligned square under u=x+y,
        // v=x-y. This is the fixed-point diamond-exit rule: an interior
        // interval is covered when the segment exits before its terminal
        // endpoint. The terminal diamond is covered only when include_last
        // is set and the endpoint is strictly inside it.
        constexpr auto valid = [](Point p) {
            return p.x >= -CoordLimit && p.x <= CoordLimit && p.y >= -CoordLimit &&
                   p.y <= CoordLimit;
        };
        if (!valid(first) || !valid(last) || !valid(sample) ||
            (first.x == last.x && first.y == last.y) || half_width <= 0 ||
            half_width > CoordLimit / 2)
            return false;

        using Fraction = std::array<std::int64_t, 2>;
        const auto fraction = [](std::int64_t numerator, std::int64_t denominator) {
            if (denominator < 0) {
                numerator = -numerator;
                denominator = -denominator;
            }
            return Fraction{numerator, denominator};
        };
        const auto compare = [](Fraction a, Fraction b) {
            const std::int64_t lhs = a[0] * b[1];
            const std::int64_t rhs = b[0] * a[1];
            return lhs < rhs ? -1 : lhs > rhs ? 1 : 0;
        };
        Fraction begin{0, 1}, end{1, 1};
        const auto clip_axis = [&](std::int64_t start, std::int64_t delta) {
            const std::int64_t half = half_width;
            if (delta == 0)
                return std::abs(start) < half;
            auto low = fraction(-half - start, delta);
            auto high = fraction(half - start, delta);
            if (compare(low, high) > 0)
                std::swap(low, high);
            if (compare(low, begin) > 0)
                begin = low;
            if (compare(high, end) < 0)
                end = high;
            return compare(begin, end) <= 0;
        };
        const auto first_u = first.x + first.y - sample.x - sample.y;
        const auto first_v = first.x - first.y - sample.x + sample.y;
        const auto delta_u = last.x - first.x + last.y - first.y;
        const auto delta_v = last.x - first.x - (last.y - first.y);
        if (!clip_axis(first_u, delta_u) || !clip_axis(first_v, delta_v))
            return false;
        const auto order = compare(begin, end);
        if (order >= 0)
            return false;
        if (compare(end, Fraction{1, 1}) < 0)
            return compare(end, Fraction{0, 1}) > 0;

        const auto last_u = last.x + last.y - sample.x - sample.y;
        const auto last_v = last.x - last.y - sample.x + sample.y;
        return include_last && std::abs(last_u) < half_width && std::abs(last_v) < half_width;
    }
};

struct Scissor {
    std::int32_t left{};
    std::int32_t top{};
    std::int32_t right{};
    std::int32_t bottom{};

    bool Contains(std::int64_t x, std::int64_t y) const {
        return x >= left && x < right && y >= top && y < bottom;
    }
};

inline bool ValidPoint(Point p) {
    return p.x >= -CoordLimit && p.x <= CoordLimit && p.y >= -CoordLimit && p.y <= CoordLimit;
}

inline std::int64_t Edge(Point a, Point b, Point p) {
    // Callers validate coordinates before use. Difference products and
    // their subtraction fit in signed 64 bits at the candidate limit.
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

inline bool InclusiveEdge(Point a, Point b) {
    // Positive-area triangles in y-down coordinates: include top/left.
    return b.y < a.y || (b.y == a.y && b.x > a.x);
}

struct Triangle {
    std::array<Vertex, 3> vertices{};
    std::array<Word, 3> source_indices{};
    std::int64_t area{};
    Word provoking{};
    bool positive_winding{};
};

inline std::optional<Triangle> SetupTriangle(std::array<Vertex, 3> vertices, Word provoking) {
    if (provoking >= 3) {
        return std::nullopt;
    }
    for (const auto& vertex : vertices) {
        if (!ValidPoint(vertex.position) || !std::isfinite(vertex.reciprocal_w) ||
            !std::isfinite(vertex.depth)) {
            return std::nullopt;
        }
    }
    auto area = Edge(vertices[0].position, vertices[1].position, vertices[2].position);
    if (area == 0) {
        return std::nullopt;
    }
    Triangle triangle{vertices, {0, 1, 2}, area, provoking, area > 0};
    if (area < 0) {
        std::swap(triangle.vertices[1], triangle.vertices[2]);
        std::swap(triangle.source_indices[1], triangle.source_indices[2]);
        triangle.area = -area;
    }
    return triangle;
}

inline std::optional<std::array<double, 3>> Barycentric(const Triangle& triangle, Point p) {
    if (triangle.area <= 0 || !ValidPoint(p)) {
        return std::nullopt;
    }
    const auto& v = triangle.vertices;
    std::array<double, 3> weights{};
    for (Word i = 0; i < 3; ++i) {
        weights[triangle.source_indices[i]] =
            static_cast<double>(Edge(v[(i + 1) % 3].position, v[(i + 2) % 3].position, p)) /
            static_cast<double>(triangle.area);
    }
    return weights;
}

inline bool Covered(const Triangle& triangle, Point p) {
    if (triangle.area <= 0 || !ValidPoint(p)) {
        return false;
    }
    for (Word i = 0; i < 3; ++i) {
        const auto a = triangle.vertices[i].position;
        const auto b = triangle.vertices[(i + 1) % 3].position;
        const auto edge = Edge(a, b, p);
        if (edge < 0 || (edge == 0 && !InclusiveEdge(a, b))) {
            return false;
        }
    }
    return true;
}

enum class Interpolation : std::uint8_t {
    Flat,
    Linear,
    Perspective,
};

inline std::optional<double> Interpolate(const Triangle& triangle, Point p,
                                         const std::array<double, 3>& attributes,
                                         Interpolation mode) {
    if (mode == Interpolation::Flat) {
        return attributes[triangle.provoking];
    }
    const auto weights = Barycentric(triangle, p);
    if (!weights) {
        return std::nullopt;
    }
    double numerator = 0.0, denominator = 0.0;
    for (Word i = 0; i < 3; ++i) {
        const Word original = triangle.source_indices[i];
        const double weight =
            (*weights)[original] *
            (mode == Interpolation::Perspective ? triangle.vertices[i].reciprocal_w : 1.0);
        numerator += weight * attributes[original];
        denominator += weight;
    }
    if (mode == Interpolation::Linear) {
        return numerator;
    }
    if (mode != Interpolation::Perspective || denominator == 0.0 || !std::isfinite(denominator)) {
        return std::nullopt;
    }
    return numerator / denominator;
}

struct QuadContext {
    Word draw{};
    Word instance{};
    Word primitive{};
    Word subprimitive{};
    Word sample_group{};
    Word layer{};
    Word tile{};
    bool operator==(const QuadContext&) const = default;
};

using CentroidPriority = std::array<Word, 16>;

inline std::optional<CentroidPriority> DecodeCentroidPriority(std::uint64_t packed, Word samples) {
    if (!samples || samples > 16 || (samples & (samples - 1)))
        return std::nullopt;
    CentroidPriority result{};
    Word seen = 0;
    for (Word i = 0; i < samples; ++i) {
        const Word id = (packed >> (4 * i)) & 15u;
        if (id >= samples || (seen & (1u << id)))
            return std::nullopt;
        result[i] = id;
        seen |= 1u << id;
    }
    return result;
}

struct QuadLane {
    std::int32_t x{};
    std::int32_t y{};
    Word coverage{};
    std::array<double, 3> center_weights{};
    // 16 denotes center; absent retains the legacy synthetic test rule.
    std::optional<Word> centroid_sample{};
};

struct QuadRecord {
    QuadContext context;
    std::array<QuadLane, 4> lanes{};
    Word covered{};
    Word helpers{};
};

enum class RasterStatus : std::uint8_t {
    Success,
    Empty,
    InvalidInput,
    CapacityExceeded,
    UnverifiedTopology,
};

struct QuadResult {
    RasterStatus status = RasterStatus::InvalidInput;
    QuadRecord quad;
};

// A covered primitive creates all four lanes of its quad, including helpers
// outside the scissor. Coverage and helper availability do not imply EXEC
// or side-effect eligibility after depth tests or guest WQM transitions.
inline QuadResult RasterizeQuad(const Triangle& triangle, QuadContext context, std::int32_t x,
                                std::int32_t y, Scissor scissor, std::span<const Point> samples,
                                Word sample_mask, std::span<const Point> per_lane = {},
                                const QuadSampleMasks& lane_masks = AllQuadSamples,
                                const CentroidPriority* centroid_priority = nullptr,
                                bool centroid_before_mask = false,
                                const SampleRectangle* rectangle = nullptr,
                                const SampleLine* line = nullptr,
                                const SampleLine* stipple_line = nullptr) {
    QuadResult result;
    result.quad.context = context;
    if ((x % 2) != 0 || (y % 2) != 0 || !ValidSamplePositions(samples, per_lane) ||
        triangle.area <= 0 || scissor.left > scissor.right || scissor.top > scissor.bottom ||
        (rectangle && (!ValidPoint(rectangle->min) || !ValidPoint(rectangle->max) ||
                       rectangle->min.x >= rectangle->max.x || rectangle->min.y >= rectangle->max.y)) ||
        (line && (!ValidPoint(line->first) || !ValidPoint(line->last) ||
                  (line->first.x == line->last.x && line->first.y == line->last.y) ||
                  line->half_width <= 0 || line->half_width > CoordLimit / 2 ||
                  (line->stipple.enabled && (!line->stipple.repeat_count ||
                                             line->stipple.repeat_count > 0xffu)))) ||
        (stipple_line && (!ValidPoint(stipple_line->first) || !ValidPoint(stipple_line->last) ||
                          (stipple_line->first.x == stipple_line->last.x &&
                           stipple_line->first.y == stipple_line->last.y) ||
                          stipple_line->half_width <= 0 ||
                          stipple_line->half_width > CoordLimit / 2 ||
                          (stipple_line->stipple.enabled &&
                           (!stipple_line->stipple.repeat_count ||
                            stipple_line->stipple.repeat_count > 0xffu))))) {
        return result;
    }
    for (Word lane = 0; lane < 4; ++lane) {
        const std::int64_t px = std::int64_t{x} + (lane & 1u);
        const std::int64_t py = std::int64_t{y} + (lane >> 1);
        const Point origin{px * Subpixel, py * Subpixel};
        const Point center{origin.x + Subpixel / 2, origin.y + Subpixel / 2};
        if (!ValidPoint(origin) ||
            !ValidPoint({origin.x + Subpixel - 1, origin.y + Subpixel - 1})) {
            return result;
        }
        const auto weights = Barycentric(triangle, center);
        if (!weights) {
            return result;
        }
        auto& dest = result.quad.lanes[lane];
        dest.x = static_cast<std::int32_t>(px);
        dest.y = static_cast<std::int32_t>(py);
        dest.center_weights = *weights;
        Word geometric_coverage = 0;
        if (scissor.Contains(px, py)) {
            const auto lane_samples = SamplePositionsForLane(samples, per_lane, lane);
            const Word enabled_samples = sample_mask & lane_masks[lane];
            for (Word s = 0; s < lane_samples.size(); ++s) {
                const Point sample{origin.x + lane_samples[s].x, origin.y + lane_samples[s].y};
                const bool covered = line ? line->Contains(sample)
                                          : rectangle ? rectangle->Contains(sample)
                                                      : Covered(triangle, sample);
                const auto* phase_line = stipple_line ? stipple_line : line;
                if (covered && (!phase_line || phase_line->StipplePasses(sample))) {
                    geometric_coverage |= 1u << s;
                }
            }
            dest.coverage = geometric_coverage & enabled_samples;
        }
        if (centroid_priority) {
            const Word eligible = centroid_before_mask ? geometric_coverage : dest.coverage;
            dest.centroid_sample = 16u;
            Word seen = 0;
            for (Word i = 0; i < samples.size(); ++i) {
                const Word id = (*centroid_priority)[i];
                if (id >= samples.size() || (seen & (1u << id)))
                    return result;
                seen |= 1u << id;
                if (*dest.centroid_sample == 16u && (eligible & (1u << id)))
                    dest.centroid_sample = id;
            }
        }
        if (dest.coverage != 0) {
            result.quad.covered |= 1u << lane;
        }
    }
    if (result.quad.covered == 0) {
        result.status = RasterStatus::Empty;
        return result;
    }
    result.quad.helpers = 0xfu & ~result.quad.covered;
    result.status = RasterStatus::Success;
    return result;
}

// Candidate sample-frequency execution. A PS iteration covers a contiguous
// power-of-two group; interpolation uses that group's first sample. Centroid
// selection is retained from the original, unpartitioned pixel coverage.
inline std::optional<QuadRecord> SelectSampleGroup(const QuadRecord& input, Word group,
                                                   Word group_size = 1) {
    if (!group_size || group_size > 16 || (group_size & (group_size - 1)) ||
        group >= 16 / group_size)
        return std::nullopt;
    QuadRecord result = input;
    const Word first_sample = group * group_size;
    const Word group_mask = ((1u << group_size) - 1u) << first_sample;
    result.context.sample_group = first_sample;
    result.covered = 0;
    for (Word lane = 0; lane < 4; ++lane) {
        auto& record = result.lanes[lane];
        if (!record.centroid_sample)
            record.centroid_sample = record.coverage ?
                static_cast<Word>(std::countr_zero(record.coverage)) : 16u;
        record.coverage &= group_mask;
        if (record.coverage)
            result.covered |= 1u << lane;
    }
    if (!result.covered)
        return std::nullopt;
    result.helpers = 15u & ~result.covered;
    return result;
}

struct Derivative {
    std::array<double, 4> value{};
    Word defined{};
};

inline Derivative FineDerivative(const std::array<double, 4>& snapshot, Word defined,
                                 bool horizontal) {
    Derivative result;
    for (Word lane = 0; lane < 4; ++lane) {
        const Word a = horizontal ? lane & ~1u : lane & ~2u;
        const Word b = a | (horizontal ? 1u : 2u);
        const Word required = (1u << a) | (1u << b);
        if ((defined & required) == required) {
            result.value[lane] = snapshot[b] - snapshot[a];
            result.defined |= 1u << lane;
        }
    }
    return result;
}

struct FragmentWave {
    QuadContext context;
    Word first_quad{};
    Word quad_count{};
    Mask valid{};
    Mask coverage{};
    Mask helper{};
};

struct WavePlan {
    RasterStatus status = RasterStatus::Success;
    std::vector<FragmentWave> waves;
};

// Candidate packs whole quads in input order and flushes on any context
// change. It deliberately does not claim this is guest hardware membership.
inline WavePlan PackWaves(std::span<const QuadRecord> quads, Word max_waves, bool strict) {
    if (strict) {
        return {RasterStatus::UnverifiedTopology, {}};
    }
    WavePlan result;
    FragmentWave current;
    for (std::size_t i = 0; i < quads.size(); ++i) {
        const auto& quad = quads[i];
        if (quad.covered == 0 || (quad.covered & ~0xfu) != 0 ||
            quad.helpers != (0xfu & ~quad.covered)) {
            return {RasterStatus::InvalidInput, {}};
        }
        if (current.quad_count == 0 || current.quad_count == 16 ||
            current.context != quad.context) {
            if (current.quad_count != 0) {
                result.waves.push_back(current);
            }
            if (result.waves.size() >= max_waves || i > std::numeric_limits<Word>::max()) {
                return {RasterStatus::CapacityExceeded, {}};
            }
            current = {quad.context, static_cast<Word>(i)};
        }
        const Word shift = current.quad_count * 4;
        current.coverage |= Mask{quad.covered} << shift;
        current.helper |= Mask{quad.helpers} << shift;
        ++current.quad_count;
        current.valid = Virtual::ValidMask(current.quad_count * 4);
    }
    if (current.quad_count != 0) {
        result.waves.push_back(current);
    }
    return result;
}

} // namespace Shader::Fragment
