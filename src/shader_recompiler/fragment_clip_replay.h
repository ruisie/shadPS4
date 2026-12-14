// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader_recompiler/virtual_stage_replay.h"

namespace Shader::Replay {

// Homogeneous clipping candidate. Each generated vertex retains its basis
// in the original primitive, so flat, linear and perspective interpolation
// can be reconstructed without executing vertex shaders a second time.
struct ClipVertex {
    std::array<double, 4> position{};
    std::array<double, 3> basis{};
    std::array<double, 8> clip_distances{};
    std::array<double, 8> cull_distances{};
    std::array<double, 6> user_clip_distances{};
};

enum class ClipDepth : std::uint8_t { ZeroToOne, NegativeOneToOne };
enum class CullMode : std::uint8_t { None, Front, Back, Both };

struct ClipOptions {
    ClipDepth depth = ClipDepth::ZeroToOne;
    CullMode cull = CullMode::None;
    bool front_positive = true;
    Word user_clip_mask{};
    std::span<const std::array<double, 4>> user_clip_planes{};
};

struct ClippedTriangle {
    Fragment::Triangle raster;
    std::array<ClipVertex, 3> vertices;
    std::array<double, 3> original_w;
    Word provoking{};
    Word subprimitive{};
    std::optional<Fragment::SampleRectangle> rectangle{};
    bool point{};
};

struct ClipResult {
    Fragment::RasterStatus status = Fragment::RasterStatus::Success;
    std::vector<ClippedTriangle> triangles;
};

inline double PlaneDistance(const ClipVertex& v, Word plane, ClipDepth depth) {
    const auto& p = v.position;
    switch (plane) {
    case 0:
        return p[3] + p[0];
    case 1:
        return p[3] - p[0];
    case 2:
        return p[3] + p[1];
    case 3:
        return p[3] - p[1];
    case 4:
        return depth == ClipDepth::ZeroToOne ? p[2] : p[3] + p[2];
    case 5:
        return p[3] - p[2];
    case 14:
        return v.user_clip_distances[0];
    case 15:
        return v.user_clip_distances[1];
    case 16:
        return v.user_clip_distances[2];
    case 17:
        return v.user_clip_distances[3];
    case 18:
        return v.user_clip_distances[4];
    case 19:
        return v.user_clip_distances[5];
    default:
        return v.clip_distances[plane - 6];
    }
}

inline ClipVertex ClipIntersection(const ClipVertex& a, const ClipVertex& b, double da, double db,
                                   Word plane, ClipDepth depth) {
    const double wa = std::abs(db), wb = std::abs(da), sum = wa + wb;
    ClipVertex v;
    for (Word k = 0; k < 4; ++k)
        v.position[k] = (wa * a.position[k] + wb * b.position[k]) / sum;
    for (Word k = 0; k < 3; ++k)
        v.basis[k] = (wa * a.basis[k] + wb * b.basis[k]) / sum;
    for (Word k = 0; k < 8; ++k) {
        v.clip_distances[k] = (wa * a.clip_distances[k] + wb * b.clip_distances[k]) / sum;
        v.cull_distances[k] = (wa * a.cull_distances[k] + wb * b.cull_distances[k]) / sum;
    }
    for (Word k = 0; k < 6; ++k)
        v.user_clip_distances[k] =
            (wa * a.user_clip_distances[k] + wb * b.user_clip_distances[k]) / sum;
    // Put the intersection exactly on the clipping plane. Symmetric edge
    // evaluation avoids a different endpoint when adjacent triangles reverse
    // the direction of the same edge.
    auto& p = v.position;
    switch (plane) {
    case 0:
        p[0] = -p[3];
        break;
    case 1:
        p[0] = p[3];
        break;
    case 2:
        p[1] = -p[3];
        break;
    case 3:
        p[1] = p[3];
        break;
    case 4:
        p[2] = depth == ClipDepth::ZeroToOne ? 0.0 : -p[3];
        break;
    case 5:
        p[2] = p[3];
        break;
    }
    return v;
}

inline ClipResult ClipPrimitive(const std::array<VertexOutput, 3>& original, Word provoking,
                                const Viewport& viewport, ClipOptions options = {}) {
    using Status = Fragment::RasterStatus;
    if (provoking >= 3 || static_cast<unsigned>(options.depth) > 1 ||
        static_cast<unsigned>(options.cull) > 3 || options.user_clip_mask & ~0x3fu ||
        (options.user_clip_mask && options.user_clip_planes.size() < 6)) {
        return {Status::InvalidInput, {}};
    }
    const Word raw_clip_mask = original[0].clip_distance_mask;
    const Word raw_cull_mask = original[0].cull_distance_mask;
    if ((raw_clip_mask | raw_cull_mask) & ~0xffu || (raw_clip_mask & raw_cull_mask))
        return {Status::InvalidInput, {}};
    const Word clip_mask = raw_clip_mask;
    const Word cull_mask = raw_cull_mask;
    for (Word v = 1; v < 3; ++v) {
        if (original[v].clip_distance_mask != clip_mask ||
            original[v].cull_distance_mask != cull_mask)
            return {Status::InvalidInput, {}};
    }
    std::vector<ClipVertex> polygon(3);
    std::array<double, 3> original_w{};
    for (Word v = 0; v < 3; ++v) {
        if (original[v].patch != original[0].patch)
            return {Status::InvalidInput, {}};
        for (Word c = 0; c < 4; ++c) {
            const double f = std::bit_cast<float>(original[v].position[c]);
            if (!std::isfinite(f))
                return {Status::InvalidInput, {}};
            polygon[v].position[c] = f;
        }
        original_w[v] = polygon[v].position[3];
        polygon[v].basis[v] = 1.0;
        for (Word distance = 0; distance < 8; ++distance) {
            if (clip_mask & (1u << distance)) {
                polygon[v].clip_distances[distance] =
                    std::bit_cast<float>(original[v].clip_distances[distance]);
                if (!std::isfinite(polygon[v].clip_distances[distance]))
                    return {Status::InvalidInput, {}};
            }
            if (cull_mask & (1u << distance)) {
                polygon[v].cull_distances[distance] =
                    std::bit_cast<float>(original[v].cull_distances[distance]);
                if (!std::isfinite(polygon[v].cull_distances[distance]))
                    return {Status::InvalidInput, {}};
            }
        }
        for (Word plane = 0; plane < 6; ++plane) {
            if (!(options.user_clip_mask & (1u << plane)))
                continue;
            const auto& equation = options.user_clip_planes[plane];
            polygon[v].user_clip_distances[plane] =
                polygon[v].position[0] * equation[0] + polygon[v].position[1] * equation[1] +
                polygon[v].position[2] * equation[2] + polygon[v].position[3] * equation[3];
            if (!std::isfinite(polygon[v].user_clip_distances[plane]))
                return {Status::InvalidInput, {}};
        }
    }
    for (Word distance = 0; distance < 8; ++distance) {
        if (!(cull_mask & (1u << distance)))
            continue;
        if (std::ranges::all_of(polygon, [distance](const auto& vertex) {
                return vertex.cull_distances[distance] < 0.0;
            }))
            return {Status::Empty, {}};
    }
    for (Word plane = 0; plane < 20; ++plane) {
        if (plane >= 6 && plane < 14 && !(clip_mask & (1u << (plane - 6))))
            continue;
        if (plane >= 14 && !(options.user_clip_mask & (1u << (plane - 14))))
            continue;
        if (polygon.empty())
            return {Status::Empty, {}};
        std::vector<ClipVertex> next;
        const auto append = [&](const ClipVertex& v) {
            if (next.empty() || next.back().position != v.position || next.back().basis != v.basis)
                next.push_back(v);
        };
        ClipVertex previous = polygon.back();
        double dp = PlaneDistance(previous, plane, options.depth);
        for (const auto& current : polygon) {
            const double dc = PlaneDistance(current, plane, options.depth);
            if ((dp < 0) != (dc < 0)) {
                append(ClipIntersection(previous, current, dp, dc, plane, options.depth));
            }
            if (dc >= 0)
                append(current);
            previous = current;
            dp = dc;
        }
        if (next.size() > 1 && next.front().position == next.back().position &&
            next.front().basis == next.back().basis)
            next.pop_back();
        if (next.size() > 12)
            return {Status::CapacityExceeded, {}};
        polygon = std::move(next);
    }
    if (polygon.size() < 3 || options.cull == CullMode::Both)
        return {Status::Empty, {}};
    std::vector<Fragment::Vertex> projected;
    projected.reserve(polygon.size());
    for (const auto& v : polygon) {
        const auto& p = v.position;
        if (p[3] <= 0.0)
            return {Status::InvalidInput, {}};
        const double iw = 1.0 / p[3];
        const double sx = (p[0] * iw * viewport.scale_x + viewport.offset_x) * Fragment::Subpixel;
        const double sy = (p[1] * iw * viewport.scale_y + viewport.offset_y) * Fragment::Subpixel;
        const double sz = p[2] * iw * viewport.scale_z + viewport.offset_z;
        if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz) ||
            std::abs(sx) > Fragment::CoordLimit || std::abs(sy) > Fragment::CoordLimit) {
            return {Status::InvalidInput, {}};
        }
        projected.push_back({{std::llround(sx), std::llround(sy)}, iw, sz});
    }
    ClipResult result;
    for (Word i = 1; i + 1 < polygon.size(); ++i) {
        auto raster = Fragment::SetupTriangle({projected[0], projected[i], projected[i + 1]}, 0);
        if (!raster)
            continue;
        const bool front = raster->positive_winding == options.front_positive;
        if ((front && options.cull == CullMode::Front) ||
            (!front && options.cull == CullMode::Back))
            continue;
        result.triangles.push_back(
            {*raster, {polygon[0], polygon[i], polygon[i + 1]}, original_w, provoking, i - 1});
    }
    if (result.triangles.empty())
        result.status = Status::Empty;
    return result;
}

// RectList emits three clip-space vertices for a screen-aligned rectangle.
// The guest primitive is still represented by a triangle for interpolation,
// but coverage is taken from the integer bounding box below.  This keeps the
// rectangle path independent of host polygon edge rules and therefore works
// identically on subgroup-32 and subgroup-64 devices.
inline ClipResult SetupScreenRectangle(const std::array<VertexOutput, 3>& original,
                                       Word provoking, const Viewport& viewport,
                                       ClipOptions options = {}) {
    using Status = Fragment::RasterStatus;
    if (provoking >= 3)
        return {Status::InvalidInput, {}};
    if (static_cast<unsigned>(options.depth) > 1 ||
        static_cast<unsigned>(options.cull) > 3 || options.user_clip_mask & ~0x3fu ||
        (options.user_clip_mask && options.user_clip_planes.size() < 6))
        return {Status::InvalidInput, {}};
    const Word raw_clip_mask = original[0].clip_distance_mask;
    const Word raw_cull_mask = original[0].cull_distance_mask;
    if ((raw_clip_mask | raw_cull_mask) & ~0xffu || (raw_clip_mask & raw_cull_mask))
        return {Status::InvalidInput, {}};
    const Word clip_mask = raw_clip_mask;
    const Word cull_mask = raw_cull_mask;
    for (Word i = 1; i < 3; ++i) {
        if (original[i].clip_distance_mask != clip_mask ||
            original[i].cull_distance_mask != cull_mask)
            return {Status::InvalidInput, {}};
    }
    std::array<ClipVertex, 3> basis{};
    std::array<Fragment::Vertex, 3> projected{};
    std::array<double, 3> original_w{1.0, 1.0, 1.0};
    const double near = options.depth == ClipDepth::NegativeOneToOne ? -1.0 : 0.0;
    for (Word i = 0; i < 3; ++i) {
        if (original[i].patch != original[0].patch)
            return {Status::InvalidInput, {}};
        auto& v = basis[i];
        for (Word c = 0; c < 4; ++c)
            v.position[c] = std::bit_cast<float>(original[i].position[c]);
        if (!std::isfinite(v.position[0]) || !std::isfinite(v.position[1]) ||
            !std::isfinite(v.position[2]) || v.position[3] != 1.0 ||
            !(v.position[2] >= near && v.position[2] <= 1.0))
            return {Status::UnverifiedTopology, {}};
        for (Word distance = 0; distance < 8; ++distance) {
            if (clip_mask & (1u << distance)) {
                v.clip_distances[distance] =
                    std::bit_cast<float>(original[i].clip_distances[distance]);
                if (!std::isfinite(v.clip_distances[distance]))
                    return {Status::InvalidInput, {}};
            }
            if (cull_mask & (1u << distance)) {
                v.cull_distances[distance] =
                    std::bit_cast<float>(original[i].cull_distances[distance]);
                if (!std::isfinite(v.cull_distances[distance]))
                    return {Status::InvalidInput, {}};
            }
        }
        for (Word plane = 0; plane < 6; ++plane) {
            if (!(options.user_clip_mask & (1u << plane)))
                continue;
            const auto& equation = options.user_clip_planes[plane];
            v.user_clip_distances[plane] = v.position[0] * equation[0] +
                                           v.position[1] * equation[1] +
                                           v.position[2] * equation[2] +
                                           v.position[3] * equation[3];
            if (!std::isfinite(v.user_clip_distances[plane]))
                return {Status::InvalidInput, {}};
        }
        const double x = (v.position[0] * viewport.scale_x + viewport.offset_x) *
                         Fragment::Subpixel;
        const double y = (v.position[1] * viewport.scale_y + viewport.offset_y) *
                         Fragment::Subpixel;
        const double z = v.position[2] * viewport.scale_z + viewport.offset_z;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            std::abs(x) > Fragment::CoordLimit || std::abs(y) > Fragment::CoordLimit ||
            !(z >= 0.0 && z <= 1.0))
            return {Status::UnverifiedTopology, {}};
        projected[i] = {{std::llround(x), std::llround(y)}, 1.0, z};
        v.basis[i] = 1.0;
    }
    // A rectangle remains a rectangle when an enabled distance plane keeps
    // all of its corners.  If a plane cuts the primitive, preserving the
    // rectangle coverage would overdraw the clipped part, so fail closed.
    // A plane with all corners outside is a valid empty primitive.
    const auto check_plane = [&](auto value) -> Status {
        const auto corners = std::span{basis}.first(3);
        const bool all_negative = std::ranges::all_of(corners, [&](const auto& vertex) {
            return value(vertex) < 0.0;
        });
        if (all_negative)
            return Status::Empty;
        const bool any_negative = std::ranges::any_of(corners, [&](const auto& vertex) {
            return value(vertex) < 0.0;
        });
        return any_negative ? Status::UnverifiedTopology : Status::Success;
    };
    for (Word distance = 0; distance < 8; ++distance) {
        if (clip_mask & (1u << distance)) {
            const auto status = check_plane([&](const auto& vertex) {
                return vertex.clip_distances[distance];
            });
            if (status != Status::Success)
                return {status, {}};
        }
        if (cull_mask & (1u << distance)) {
            const auto status = check_plane([&](const auto& vertex) {
                return vertex.cull_distances[distance];
            });
            if (status == Status::Empty)
                return {Status::Empty, {}};
            if (status == Status::UnverifiedTopology)
                return {Status::UnverifiedTopology, {}};
        }
    }
    for (Word plane = 0; plane < 6; ++plane) {
        if (!(options.user_clip_mask & (1u << plane)))
            continue;
        const auto status = check_plane([&](const auto& vertex) {
            return vertex.user_clip_distances[plane];
        });
        if (status != Status::Success)
            return {status, {}};
    }
    std::optional<Word> right_angle;
    for (Word i = 0; i < 3; ++i) {
        const auto& a = projected[i].position;
        const auto& b = projected[(i + 1) % 3].position;
        const auto& c = projected[(i + 2) % 3].position;
        if ((a.x == b.x && a.y == c.y) || (a.y == b.y && a.x == c.x))
            right_angle = i;
    }
    if (!right_angle)
        return {Status::UnverifiedTopology, {}};
    auto raster = Fragment::SetupTriangle(projected, provoking);
    if (!raster)
        return {Status::Empty, {}};
    const bool front = raster->positive_winding == options.front_positive;
    if ((front && options.cull == CullMode::Front) ||
        (!front && options.cull == CullMode::Back) || options.cull == CullMode::Both)
        return {Status::Empty, {}};
    const double z = projected[0].depth + projected[1].depth + projected[2].depth -
                     2.0 * projected[*right_angle].depth;
    const double clip_z = basis[0].position[2] + basis[1].position[2] + basis[2].position[2] -
                          2.0 * basis[*right_angle].position[2];
    if (!(z >= 0.0 && z <= 1.0) || !(clip_z >= near && clip_z <= 1.0))
        return {Status::UnverifiedTopology, {}};
    Fragment::SampleRectangle rectangle{projected[0].position, projected[0].position};
    for (const auto& v : projected) {
        rectangle.min.x = std::min(rectangle.min.x, v.position.x);
        rectangle.min.y = std::min(rectangle.min.y, v.position.y);
        rectangle.max.x = std::max(rectangle.max.x, v.position.x);
        rectangle.max.y = std::max(rectangle.max.y, v.position.y);
    }
    raster->positive_winding = options.front_positive;
    return {Status::Success, {{*raster, basis, original_w, provoking, 0, rectangle, false}}};
}

// Restricted reference profile: fully inside clip volume, centered points or
// axis-aligned unit-width lines. Point size is taken from the vertex misc
// export when present. A line's final pixel is selected explicitly. The
// interpolation triangle is a mathematical basis only; its edges never
// determine point/line coverage.
inline ClipResult SetupPointOrLine(const std::array<VertexOutput, 3>& original, Word corners,
                                  Word provoking, const Viewport& viewport, ClipOptions options,
                                  bool last_pixel) {
    using Status = Fragment::RasterStatus;
    const auto centered = [](const Fragment::Point point, double x, double y) {
        return x == double(point.x) && y == double(point.y) &&
               (point.x - Fragment::Subpixel / 2) % Fragment::Subpixel == 0 &&
               (point.y - Fragment::Subpixel / 2) % Fragment::Subpixel == 0;
    };
    if (corners < 1 || corners > 2 || provoking >= corners ||
        static_cast<unsigned>(options.depth) > 1 || static_cast<unsigned>(options.cull) > 3 ||
        options.user_clip_mask & ~0x3fu ||
        (options.user_clip_mask && options.user_clip_planes.size() < 6))
        return {Status::InvalidInput, {}};
    const Word raw_clip_mask = original[0].clip_distance_mask;
    const Word raw_cull_mask = original[0].cull_distance_mask;
    if ((raw_clip_mask | raw_cull_mask) & ~0xffu || (raw_clip_mask & raw_cull_mask))
        return {Status::InvalidInput, {}};
    const Word clip_mask = raw_clip_mask;
    const Word cull_mask = raw_cull_mask;
    for (Word i = 1; i < corners; ++i) {
        if (original[i].clip_distance_mask != clip_mask ||
            original[i].cull_distance_mask != cull_mask)
            return {Status::InvalidInput, {}};
    }
    std::array<ClipVertex, 3> cv{};
    std::array<Fragment::Vertex, 3> projected{};
    // Keep the source clip W values.  The clipped endpoint has a different W,
    // but linear interpolation is reconstructed in the original primitive
    // basis and must not use that generated W as a source weight.
    std::array<double, 3> original_w{};
    for (Word i = 0; i < corners; ++i) {
        for (Word c = 0; c < 4; ++c) {
            cv[i].position[c] = std::bit_cast<float>(original[i].position[c]);
            if (!std::isfinite(cv[i].position[c]))
                return {Status::InvalidInput, {}};
        }
        cv[i].basis[i] = 1.0;
        for (Word distance = 0; distance < 8; ++distance) {
            if (clip_mask & (1u << distance)) {
                cv[i].clip_distances[distance] =
                    std::bit_cast<float>(original[i].clip_distances[distance]);
                if (!std::isfinite(cv[i].clip_distances[distance]))
                    return {Status::InvalidInput, {}};
            }
            if (cull_mask & (1u << distance)) {
                cv[i].cull_distances[distance] =
                    std::bit_cast<float>(original[i].cull_distances[distance]);
                if (!std::isfinite(cv[i].cull_distances[distance]))
                    return {Status::InvalidInput, {}};
            }
        }
        for (Word plane = 0; plane < 6; ++plane) {
            if (!(options.user_clip_mask & (1u << plane)))
                continue;
            const auto& equation = options.user_clip_planes[plane];
            cv[i].user_clip_distances[plane] =
                cv[i].position[0] * equation[0] + cv[i].position[1] * equation[1] +
                cv[i].position[2] * equation[2] + cv[i].position[3] * equation[3];
            if (!std::isfinite(cv[i].user_clip_distances[plane]))
                return {Status::InvalidInput, {}};
        }
        const auto& p = cv[i].position;
        if (p[3] <= 0.0)
            return {Status::UnverifiedTopology, {}};
        for (Word plane = 0; plane < 6; ++plane)
            if (corners == 1 && PlaneDistance(cv[i], plane, options.depth) < 0)
                return {Status::UnverifiedTopology, {}};
        for (Word plane = 0; plane < 6; ++plane)
            if (corners == 1 && (options.user_clip_mask & (1u << plane)) &&
                cv[i].user_clip_distances[plane] < 0)
                return {Status::Empty, {}};
        original_w[i] = p[3];
        const double iw = 1.0 / p[3];
        const double x = (p[0] * iw * viewport.scale_x + viewport.offset_x) * Fragment::Subpixel;
        const double y = (p[1] * iw * viewport.scale_y + viewport.offset_y) * Fragment::Subpixel;
        const double z = p[2] * iw * viewport.scale_z + viewport.offset_z;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            std::abs(x) >= Fragment::CoordLimit - Fragment::Subpixel ||
            std::abs(y) >= Fragment::CoordLimit - Fragment::Subpixel)
            return {Status::InvalidInput, {}};
        projected[i] = {{std::llround(x), std::llround(y)}, iw, z};
        if (!centered(projected[i].position, x, y))
            return {Status::UnverifiedTopology, {}};
    }
    if (corners == 2) {
        // A line is clipped as a homogeneous segment.  Reusing the polygon
        // intersection rule preserves both the original endpoint basis and
        // every enabled guest distance for later interpolation.
        for (Word plane = 0; plane < 20; ++plane) {
            if (plane >= 6 && plane < 14 && !(clip_mask & (1u << (plane - 6))))
                continue;
            if (plane >= 14 && !(options.user_clip_mask & (1u << (plane - 14))))
                continue;
            const double d0 = PlaneDistance(cv[0], plane, options.depth);
            const double d1 = PlaneDistance(cv[1], plane, options.depth);
            if (!std::isfinite(d0) || !std::isfinite(d1))
                return {Status::InvalidInput, {}};
            if (d0 < 0.0 && d1 < 0.0)
                return {Status::Empty, {}};
            if (d0 < 0.0)
                cv[0] = ClipIntersection(cv[0], cv[1], d0, d1, plane, options.depth);
            else if (d1 < 0.0)
                cv[1] = ClipIntersection(cv[1], cv[0], d1, d0, plane, options.depth);
        }
        for (Word i = 0; i < 2; ++i) {
            const auto& p = cv[i].position;
            if (p[3] <= 0.0)
                return {Status::UnverifiedTopology, {}};
            const double iw = 1.0 / p[3];
            const double x = (p[0] * iw * viewport.scale_x + viewport.offset_x) *
                             Fragment::Subpixel;
            const double y = (p[1] * iw * viewport.scale_y + viewport.offset_y) *
                             Fragment::Subpixel;
            const double z = p[2] * iw * viewport.scale_z + viewport.offset_z;
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
                std::abs(x) >= Fragment::CoordLimit - Fragment::Subpixel ||
                std::abs(y) >= Fragment::CoordLimit - Fragment::Subpixel)
                return {Status::InvalidInput, {}};
            projected[i] = {{std::llround(x), std::llround(y)}, iw, z};
            if (!centered(projected[i].position, x, y))
                return {Status::UnverifiedTopology, {}};
        }
    }
    for (Word distance = 0; distance < 8; ++distance) {
        if (cull_mask & (1u << distance) &&
            std::ranges::all_of(std::span{cv}.first(corners), [distance](const auto& vertex) {
                return vertex.cull_distances[distance] < 0.0;
            }))
            return {Status::Empty, {}};
        if (!(clip_mask & (1u << distance)))
            continue;
        const bool outside = std::ranges::any_of(
            std::span{cv}.first(corners), [distance](const auto& vertex) {
                return vertex.clip_distances[distance] < 0.0;
            });
        if (outside)
            return corners == 1 ? ClipResult{Status::Empty, {}}
                                : ClipResult{Status::UnverifiedTopology, {}};
    }
    const auto a = projected[0].position;
    double point_size = 1.0;
    if (corners == 1 && original[0].has_point_size) {
        point_size = std::bit_cast<float>(original[0].point_size);
        if (!std::isfinite(point_size) || point_size <= 0.0 || point_size > 64.0)
            return {Status::UnverifiedTopology, {}};
    }
    const auto half = static_cast<std::int64_t>(std::llround(
        point_size * Fragment::Subpixel / 2.0));
    if (half <= 0 || half > Fragment::CoordLimit / 2)
        return {Status::InvalidInput, {}};
    Fragment::SampleRectangle rect{{a.x - half, a.y - half}, {a.x + half, a.y + half}};
    projected[2] = projected[0];
    cv[2] = cv[0];
    original_w[2] = original_w[0];
    if (corners == 1) {
        projected[1] = projected[0];
        projected[1].position.x += 2 * half;
        projected[2].position.y += 2 * half;
        cv[1] = cv[0];
        original_w[1] = original_w[0];
    } else {
        const auto b = projected[1].position;
        if ((a.x == b.x) == (a.y == b.y))
            return {Status::UnverifiedTopology, {}};
        if (a.y == b.y) {
            projected[2].position.y += Fragment::Subpixel;
            rect.min.x = std::min(a.x, b.x) - half;
            rect.max.x = std::max(a.x, b.x) + half;
            if (!last_pixel) {
                if (a.x < b.x)
                    rect.max.x -= Fragment::Subpixel;
                else
                    rect.min.x += Fragment::Subpixel;
            }
        } else {
            projected[2].position.x += Fragment::Subpixel;
            rect.min.y = std::min(a.y, b.y) - half;
            rect.max.y = std::max(a.y, b.y) + half;
            if (!last_pixel) {
                if (a.y < b.y)
                    rect.max.y -= Fragment::Subpixel;
                else
                    rect.min.y += Fragment::Subpixel;
            }
        }
    }
    auto triangle = Fragment::SetupTriangle(projected, provoking);
    if (!triangle)
        return {Status::InvalidInput, {}};
    // Nonpolygon primitives use the front face, independent of cull mode.
    triangle->positive_winding = options.front_positive;
    return {Status::Success,
            {{*triangle, cv, original_w, provoking, 0, rect, corners == 1}}};
}

// Return interpolation coefficients in the original primitive (not in the
// clipped triangle). No-perspective interpolation uses the original clip W
// to convert the homogeneous edge basis into a screen-space basis.
inline std::optional<std::array<double, 3>> OriginalWeights(const ClippedTriangle& triangle,
                                                            Fragment::Point p,
                                                            Fragment::Interpolation mode) {
    std::array<double, 3> result{};
    if (triangle.provoking >= 3)
        return std::nullopt;
    if (mode == Fragment::Interpolation::Flat) {
        result[triangle.provoking] = 1.0;
        return result;
    }
    if (mode != Fragment::Interpolation::Linear && mode != Fragment::Interpolation::Perspective)
        return std::nullopt;
    const auto bary = Fragment::Barycentric(triangle.raster, p);
    if (!bary)
        return std::nullopt;
    double denominator = 0.0;
    for (Word v = 0; v < 3; ++v) {
        const auto& cv = triangle.vertices[v];
        if (cv.position[3] <= 0.0)
            return std::nullopt;
        const double factor = (*bary)[v] / cv.position[3];
        denominator += factor;
        for (Word k = 0; k < 3; ++k) {
            result[k] += factor * cv.basis[k] *
                         (mode == Fragment::Interpolation::Linear ? triangle.original_w[k] : 1.0);
        }
    }
    if (mode == Fragment::Interpolation::Perspective) {
        if (!std::isfinite(denominator) || denominator == 0.0)
            return std::nullopt;
        for (auto& value : result)
            value /= denominator;
    }
    if (!std::ranges::all_of(result, [](double v) { return std::isfinite(v); }))
        return std::nullopt;
    return result;
}

enum class SampleLocation : std::uint8_t { Center, Centroid, Sample };
struct Interpolant {
    Word vgpr{};
    Word target{};
    Word component{};
    Fragment::Interpolation mode = Fragment::Interpolation::Perspective;
    SampleLocation location = SampleLocation::Center;
    Word sample{};
};

inline std::optional<Fragment::Point> InterpolationPoint(const Fragment::QuadLane& lane,
                                                         const Interpolant& input,
                                                         std::span<const Fragment::Point> samples) {
    Fragment::Point offset{Fragment::Subpixel / 2, Fragment::Subpixel / 2};
    if (input.location == SampleLocation::Sample) {
        if (input.sample >= samples.size())
            return std::nullopt;
        offset = samples[input.sample];
    } else if (input.location == SampleLocation::Centroid) {
        // Explicit candidate centroid rule: first covered sample; uncovered
        // helper lanes use center. Real PS4 centroid priority needs evidence.
        if (lane.centroid_sample && *lane.centroid_sample != 16u) {
            if (*lane.centroid_sample >= samples.size())
                return std::nullopt;
            offset = samples[*lane.centroid_sample];
        } else if (!lane.centroid_sample && lane.coverage) {
            const auto index = static_cast<Word>(std::countr_zero(lane.coverage));
            if (index >= samples.size())
                return std::nullopt;
            offset = samples[index];
        }
    } else if (input.location != SampleLocation::Center)
        return std::nullopt;
    if (offset.x < 0 || offset.x >= Fragment::Subpixel || offset.y < 0 ||
        offset.y >= Fragment::Subpixel)
        return std::nullopt;
    return Fragment::Point{std::int64_t{lane.x} * Fragment::Subpixel + offset.x,
                           std::int64_t{lane.y} * Fragment::Subpixel + offset.y};
}

inline std::optional<Word> ReadInterpolant(const std::array<VertexOutput, 3>& original,
                                           const ClippedTriangle& triangle,
                                           const Interpolant& input, Fragment::Point p) {
    if (input.target < 32 || input.target >= 64 || input.component >= 4 || triangle.provoking >= 3)
        return std::nullopt;
    std::array<Word, 3> bits{};
    for (Word i = 0; i < 3; ++i) {
        if (input.mode == Fragment::Interpolation::Flat && i != triangle.provoking)
            continue;
        const auto found =
            std::ranges::find(original[i].parameters, input.target, &RawTarget::target);
        if (found == original[i].parameters.end() || !(found->written & (1u << input.component)))
            return std::nullopt;
        bits[i] = found->values[input.component];
    }
    if (input.mode == Fragment::Interpolation::Flat)
        return bits[triangle.provoking];
    const auto weights = OriginalWeights(triangle, p, input.mode);
    if (!weights)
        return std::nullopt;
    double value = 0.0;
    for (Word i = 0; i < 3; ++i) {
        const double f = std::bit_cast<float>(bits[i]);
        if (!std::isfinite(f))
            return std::nullopt;
        value += (*weights)[i] * f;
    }
    const float rounded = static_cast<float>(value);
    if (!std::isfinite(rounded))
        return std::nullopt;
    return std::bit_cast<Word>(rounded);
}

inline std::optional<WorkgroupState> PrepareInterpolatedFragmentWave(
    std::span<const Fragment::QuadRecord> quads, const Fragment::FragmentWave& wave,
    const FragmentInputLayout& layout, std::span<const Word> user_data,
    const std::array<VertexOutput, 3>& original, const ClippedTriangle& triangle,
    std::span<const Interpolant> inputs, std::span<const Fragment::Point> samples, bool strict) {
    auto result = PrepareFragmentWave(quads, wave, layout, user_data, strict);
    if (!result || wave.context.subprimitive != triangle.subprimitive || samples.empty() ||
        samples.size() > 16)
        return std::nullopt;
    std::array<bool, Virtual::VectorRegisters> used{};
    used[layout.x] = used[layout.y] = used[layout.coverage] = true;
    auto& state = result->Waves()[0];
    for (const auto& input : inputs) {
        if (input.vgpr >= Virtual::VectorRegisters || used[input.vgpr])
            return std::nullopt;
        used[input.vgpr] = true;
        for (Word q = 0; q < wave.quad_count; ++q) {
            const auto& quad = quads[wave.first_quad + q];
            for (Word lane = 0; lane < 4; ++lane) {
                const auto p = InterpolationPoint(quad.lanes[lane], input, samples);
                if (!p)
                    return std::nullopt;
                const auto bits = ReadInterpolant(original, triangle, input, *p);
                if (!bits)
                    return std::nullopt;
                // Inputs are initialized for helpers as well as covered lanes;
                // EXEC and side-effect eligibility remain separate.
                state.SetVector(input.vgpr, q * 4 + lane, *bits);
            }
        }
    }
    return result;
}

// Candidate VINTRP provider: guest register identities and M0 context are
// supplied explicitly, never inferred from the host GPU. Parameters retain
// the original primitive's vertex order, including after clipping.
enum class PointSpriteSource : std::uint8_t { Zero, One, S, T, Attribute };

struct PointSpriteControl {
    std::array<PointSpriteSource, 4> sources{};
    bool top_is_one{};

    static constexpr std::optional<PointSpriteControl> Decode(Word control) {
        if (!(control & 2u))
            return std::nullopt;
        PointSpriteControl result;
        for (Word c = 0; c < result.sources.size(); ++c) {
            const auto selector = static_cast<PointSpriteSource>((control >> (2u + c * 3u)) & 7u);
            if (selector > PointSpriteSource::Attribute)
                return std::nullopt;
            result.sources[c] = selector;
        }
        result.top_is_one = control & (1u << 14);
        return result;
    }
};

struct PointSpriteInputs {
    Word s{}, t{};
    bool top_is_one{};
};

inline bool BindPointSpriteInputs(Virtual::WaveState& state,
                                  std::span<const Fragment::QuadRecord> quads,
                                  const Fragment::FragmentWave& wave,
                                  const ClippedTriangle& triangle, PointSpriteInputs inputs,
                                  std::array<bool, Virtual::VectorRegisters>& used) {
    namespace F = Fragment;
    if (!triangle.point || !triangle.rectangle || inputs.s == inputs.t ||
        inputs.s >= used.size() || inputs.t >= used.size() || used[inputs.s] || used[inputs.t])
        return false;

    const auto& bounds = *triangle.rectangle;
    const auto width = bounds.max.x - bounds.min.x;
    const auto height = bounds.max.y - bounds.min.y;
    if (width <= 0 || height <= 0)
        return false;

    used[inputs.s] = used[inputs.t] = true;
    for (Word q = 0; q < wave.quad_count; ++q) {
        for (Word lane = 0; lane < 4; ++lane) {
            const auto& pixel = quads[wave.first_quad + q].lanes[lane];
            const auto x = std::int64_t{pixel.x} * F::Subpixel + F::Subpixel / 2;
            const auto y = std::int64_t{pixel.y} * F::Subpixel + F::Subpixel / 2;
            const auto sx = double(x - bounds.min.x) / double(width);
            const auto ty = double(inputs.top_is_one ? bounds.max.y - y : y - bounds.min.y) /
                            double(height);
            state.SetVector(inputs.s, q * 4 + lane, std::bit_cast<Word>(static_cast<float>(sx)));
            state.SetVector(inputs.t, q * 4 + lane, std::bit_cast<Word>(static_cast<float>(ty)));
        }
    }
    return true;
}

struct VintrpAttribute {
    Word attribute{};
    Word target{};
    bool flat{};
    std::optional<PointSpriteControl> sprite{};
};
struct BarycentricInput {
    Word i{}, j{};
    Fragment::Interpolation mode = Fragment::Interpolation::Perspective;
    SampleLocation location = SampleLocation::Center;
    Word sample{};
    std::optional<Word> reciprocal_w{};
};
inline bool BindVintrpInputs(Virtual::WaveState& state, std::span<const Fragment::QuadRecord> quads,
                             const Fragment::FragmentWave& wave,
                             const std::array<VertexOutput, 3>& original,
                             const ClippedTriangle& triangle,
                             std::span<const VintrpAttribute> attributes,
                             std::span<const BarycentricInput> coordinates,
                             std::span<const Fragment::Point> samples, Word m0_context,
                             std::array<bool, Virtual::VectorRegisters>& used,
                             std::span<const Fragment::Point> per_lane_samples = {},
                             std::optional<Word> active_sample = std::nullopt) {
    if (wave.context.subprimitive != triangle.subprimitive || samples.empty() ||
        samples.size() > 16 || triangle.provoking >= 3 ||
        (!per_lane_samples.empty() && per_lane_samples.size() != 4 * samples.size()))
        return false;
    state.interp_context_defined = true;
    state.interp_m0 = m0_context;
    Word seen = 0;
    for (const auto& attr : attributes) {
        if (attr.attribute >= 32 || attr.target < 32 || attr.target >= 64 ||
            (seen & (1u << attr.attribute)))
            return false;
        seen |= 1u << attr.attribute;
        for (Word c = 0; c < 4; ++c) {
            const Word component = attr.attribute * 4 + c;
            if (attr.sprite) {
                const auto source = attr.sprite->sources[c];
                if (source != PointSpriteSource::Attribute) {
                    if (!triangle.point || attr.flat)
                        return false;
                    constexpr auto one = std::bit_cast<Word>(1.f);
                    state.interp_values[component] = {
                        source == PointSpriteSource::One ? one : 0u,
                        source == PointSpriteSource::One || source == PointSpriteSource::S ? one : 0u,
                        source == PointSpriteSource::One || source == PointSpriteSource::T ? one : 0u};
                    state.interp_defined[component] = true;
                    continue;
                }
            }
            bool present = true;
            for (Word v = 0; v < 3; ++v) {
                const auto& out = original[attr.flat ? triangle.provoking : v];
                const auto found =
                    std::ranges::find(out.parameters, attr.target, &RawTarget::target);
                if (found == out.parameters.end() || !(found->written & (1u << c))) {
                    present = false;
                    break;
                }
                state.interp_values[component][v] = found->values[c];
            }
            state.interp_defined[component] = present;
        }
    }
    for (const auto& input : coordinates) {
        if (input.i >= Virtual::VectorRegisters || input.j >= Virtual::VectorRegisters ||
            input.i == input.j || used[input.i] || used[input.j] ||
            input.mode == Fragment::Interpolation::Flat)
            return false;
        used[input.i] = used[input.j] = true;
        for (Word q = 0; q < wave.quad_count; ++q)
            for (Word lane = 0; lane < 4; ++lane) {
                const auto& record = quads[wave.first_quad + q].lanes[lane];
                const auto p = InterpolationPoint(
                    record, {0, 0, 0, input.mode, input.location,
                             active_sample.value_or(input.sample)},
                    Fragment::SamplePositionsForLane(samples, per_lane_samples, lane));
                if (!p)
                    return false;
                const auto weights = OriginalWeights(triangle, *p, input.mode);
                if (!weights)
                    return false;
                const float i = static_cast<float>((*weights)[1]),
                            j = static_cast<float>((*weights)[2]);
                if (!std::isfinite(i) || !std::isfinite(j))
                    return false;
                state.SetVector(input.i, q * 4 + lane, std::bit_cast<Word>(i));
                state.SetVector(input.j, q * 4 + lane, std::bit_cast<Word>(j));
            }
    }
    return true;
}

inline std::optional<WorkgroupState> PrepareVintrpFragmentWave(
    std::span<const Fragment::QuadRecord> quads, const Fragment::FragmentWave& wave,
    const FragmentInputLayout& layout, std::span<const Word> user_data,
    const std::array<VertexOutput, 3>& original, const ClippedTriangle& triangle,
    std::span<const VintrpAttribute> attributes, std::span<const BarycentricInput> coordinates,
    std::span<const Fragment::Point> samples, Word m0_context, bool strict) {
    auto group = PrepareFragmentWave(quads, wave, layout, user_data, strict);
    if (!group)
        return std::nullopt;
    std::array<bool, Virtual::VectorRegisters> used{};
    used[layout.x] = used[layout.y] = used[layout.coverage] = true;
    if (!BindVintrpInputs(group->Waves()[0], quads, wave, original, triangle, attributes,
                          coordinates, samples, m0_context, used))
        return std::nullopt;
    return group;
}

} // namespace Shader::Replay
