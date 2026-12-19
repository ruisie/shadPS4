// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include "shader_recompiler/virtual_cube_texture.h"

namespace Shader::Virtual::CubeTexture {
// Candidate seamless profile: Vulkan cube face topology, with a three-face
// mean at corners. PS4 filter precision and corner reduction are uncertified.
struct TexelTap {
    Word layer{}, x{}, y{};
    constexpr bool operator==(const TexelTap&) const = default;
};
struct EdgeFootprint {
    std::array<TexelTap, 3> taps{};
    Word count{};
};
// Signed axis encodings (X=1, Y=2, Z=3). +X,-X,+Y,-Y,+Z,-Z.
constexpr std::array<int, 6> Normal{1, -1, 2, -2, 3, -3};
constexpr std::array<int, 6> AxisS{-3, 3, 1, 1, 1, -1};
constexpr std::array<int, 6> AxisT{-2, -2, 3, -3, -2, -2};

constexpr int FloorDivide(std::int64_t numerator, std::int64_t denominator) {
    const auto quotient = numerator / denominator;
    const auto remainder = numerator % denominator;
    return static_cast<int>(quotient - (remainder < 0 ? 1 : 0));
}

// Reconstruct the direction represented by the guest's face-local S/T and
// project it onto one selected face. Coordinates and the returned texel
// coordinates are Q8; the upper-left lane chooses the shared derivative face.
constexpr std::optional<std::array<int, 2>> ProjectFaceQ8(int u, int v, Word face,
                                                          Word source_face, Word size) {
    if (u < 0 || u > 256 || v < 0 || v > 256 || face >= 6 || source_face >= 6 ||
        !size || size > 16384)
        return std::nullopt;
    const int s = 2 * u - 256;
    const int t = 2 * v - 256;
    std::array<int, 3> direction{};
    switch (face) {
    case 0: direction = {256, -t, -s}; break;
    case 1: direction = {-256, -t, s}; break;
    case 2: direction = {s, 256, t}; break;
    case 3: direction = {s, -256, -t}; break;
    case 4: direction = {s, -t, 256}; break;
    case 5: direction = {-s, -t, -256}; break;
    default: return std::nullopt;
    }
    const auto component = [&](int axis) {
        const int value = direction[static_cast<Word>(axis < 0 ? -axis : axis) - 1];
        return axis < 0 ? -value : value;
    };
    const int denominator = component(Normal[source_face]);
    if (denominator <= 0)
        return std::nullopt;
    const auto project = [&](int axis) {
        const std::int64_t numerator =
            std::int64_t{component(axis) + denominator} * size * 128;
        return FloorDivide(numerator, denominator);
    };
    return std::array{project(AxisS[source_face]), project(AxisT[source_face])};
}

constexpr Word Face(int normal) {
    return static_cast<Word>(2 * ((normal < 0 ? -normal : normal) - 1) + (normal < 0));
}
constexpr Word ProjectAxis(int axis, int source_normal, int tangent, Word at, Word size) {
    if (axis == source_normal)
        return size - 1;
    if (axis == -source_normal)
        return 0;
    return axis == tangent ? at : size - 1 - at;
}
constexpr TexelTap AcrossEdge(Word layer, bool horizontal, bool high, Word at, Word size) {
    const Word face = layer % 6;
    const int normal = Normal[face];
    const int axis = horizontal ? AxisS[face] : AxisT[face];
    const int tangent = horizontal ? AxisT[face] : AxisS[face];
    const Word next = Face(high ? axis : -axis);
    return {layer - face + next, ProjectAxis(AxisS[next], normal, tangent, at, size),
            ProjectAxis(AxisT[next], normal, tangent, at, size)};
}
// The bilinear footprint can extend at most one texel beyond each edge.
constexpr EdgeFootprint ResolveTap(Word layer, int x, int y, Word size) {
    if (!size || size > 16384 || layer >= 16384 || x < -1 || y < -1 || x > static_cast<int>(size) ||
        y > static_cast<int>(size))
        return {};
    const bool ox = x < 0 || x == static_cast<int>(size);
    const bool oy = y < 0 || y == static_cast<int>(size);
    const Word sx = x < 0 ? 0 : x >= static_cast<int>(size) ? size - 1 : static_cast<Word>(x);
    const Word sy = y < 0 ? 0 : y >= static_cast<int>(size) ? size - 1 : static_cast<Word>(y);
    if (!ox && !oy)
        return {{{{layer, sx, sy}, {}, {}}}, 1};
    if (ox && !oy)
        return {{{AcrossEdge(layer, true, x >= 0, sy, size), {}, {}}}, 1};
    if (!ox && oy)
        return {{{AcrossEdge(layer, false, y >= 0, sx, size), {}, {}}}, 1};
    EdgeFootprint out{{{{layer, sx, sy},
                        AcrossEdge(layer, true, x >= 0, sy, size),
                        AcrossEdge(layer, false, y >= 0, sx, size)}},
                      3};
    // Stable ordering makes a physical corner independent of the chosen face.
    for (Word i = 0; i < 3; ++i)
        for (Word j = i + 1; j < 3; ++j) {
            if (out.taps[j].layer < out.taps[i].layer) {
                const auto tmp = out.taps[i];
                out.taps[i] = out.taps[j];
                out.taps[j] = tmp;
            }
        }
    return out;
}
// Q8 face coordinates are already normalized and scaled to the mip extent.
// Callers supply their deterministic interpolation and corner reduction.
template <typename Fetch, typename Lerp, typename Average>
std::optional<Word> SampleSeamless(Word layer, Word size, int qx, int qy, bool linear, Fetch fetch,
                                   Lerp lerp, Average average) {
    if (!size || size > 16384 || layer >= 16384 || qx < 0 || qy < 0 || qx > int(size) * 256 ||
        qy > int(size) * 256)
        return std::nullopt;
    if (!linear) {
        const Word x = qx == int(size) * 256 ? size - 1 : Word(qx / 256);
        const Word y = qy == int(size) * 256 ? size - 1 : Word(qy / 256);
        return fetch(TexelTap{layer, x, y});
    }
    const auto floor_q8 = [](int v) { return v >= 0 ? v / 256 : -((-v + 255) / 256); };
    const int ix = floor_q8(qx - 128), iy = floor_q8(qy - 128);
    const Word fx = Word(qx - 128 - ix * 256), fy = Word(qy - 128 - iy * 256);
    const auto tap = [&](int x, int y) -> std::optional<Word> {
        const auto f = ResolveTap(layer, x, y, size);
        if (f.count == 1)
            return fetch(f.taps[0]);
        if (f.count != 3)
            return std::nullopt;
        // Keep observable tap recording deterministic across C++ compilers.
        const Word a = fetch(f.taps[0]);
        const Word b = fetch(f.taps[1]);
        const Word c = fetch(f.taps[2]);
        return average(a, b, c);
    };
    const auto row = [&](int y) -> std::optional<Word> {
        auto a = tap(ix, y);
        if (!a || !fx)
            return a;
        auto b = tap(ix + 1, y);
        return b ? lerp(*a, *b, fx) : std::nullopt;
    };
    auto top = row(iy);
    if (!top || !fy)
        return top;
    auto bottom = row(iy + 1);
    return bottom ? lerp(*top, *bottom, fy) : std::nullopt;
}

// Candidate IMAGE_SAMPLE_*_O profile: signed integer texel offsets are added
// to normalized face-local Q8 coordinates. The shifted coordinate must remain
// on the selected face; filter taps may still cross an edge via ResolveTap.
template <typename Fetch, typename Lerp, typename Average>
std::optional<Word> SampleSeamlessOffset(Word layer, Word size, int qx, int qy,
                                         int offset_x_q8, int offset_y_q8, bool linear,
                                         Fetch fetch, Lerp lerp, Average average) {
    const auto x = std::int64_t{qx} + offset_x_q8;
    const auto y = std::int64_t{qy} + offset_y_q8;
    if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max() ||
        y < std::numeric_limits<int>::min() || y > std::numeric_limits<int>::max())
        return std::nullopt;
    return SampleSeamless(layer, size, static_cast<int>(x), static_cast<int>(y), linear,
                          fetch, lerp, average);
}

// Gather returns one texel from each 2x2 footprint position. An edge tap maps
// to its adjacent face; a corner tap has no unique face in this candidate and
// is rejected instead of averaging color values as ordinary filtering does.
template <typename Fetch>
std::optional<Word> GatherSeamlessOffset(Word layer, Word size, int qx, int qy,
                                         int offset_x_q8, int offset_y_q8, Word tap,
                                         Fetch fetch) {
    const auto x = std::int64_t{qx} + offset_x_q8;
    const auto y = std::int64_t{qy} + offset_y_q8;
    if (!size || size > 16384 || tap >= 4 || x < 0 || y < 0 ||
        x > std::int64_t{size} * 256 || y > std::int64_t{size} * 256)
        return std::nullopt;
    const auto floor_q8 = [](int value) {
        return value >= 0 ? value / 256 : -((-value + 255) / 256);
    };
    const int ix = floor_q8(static_cast<int>(x) - 128);
    const int iy = floor_q8(static_cast<int>(y) - 128);
    const int tx = ix + (tap == 1 || tap == 2);
    const int ty = iy + (tap < 2);
    const auto footprint = ResolveTap(layer, tx, ty, size);
    if (footprint.count != 1)
        return std::nullopt;
    return fetch(footprint.taps[0]);
}
} // namespace Shader::Virtual::CubeTexture
