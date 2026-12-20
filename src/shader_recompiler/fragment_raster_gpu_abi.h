// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include "shader_recompiler/fragment_quad.h"

namespace Shader::Fragment::Gpu {

constexpr Word AbiVersion = 2;
constexpr Word HeaderWords = 13;
constexpr Word QuadWords = 6;
constexpr Word LocalSize = 64;

enum class CoverageMode : Word {
    Triangle = 0,
    DiamondExitLine = 1,
};

struct Dispatch {
    Word version = AbiVersion;
    Word quads{};
    Word samples{};
    Word sample_mask{};
    Word coverage_mode = static_cast<Word>(CoverageMode::Triangle);
    Word reserved1{};
};
static_assert(sizeof(Dispatch) == 6 * sizeof(Word));
static_assert(static_cast<Word>(RasterStatus::Success) == 0);
static_assert(static_cast<Word>(RasterStatus::Empty) == 1);
static_assert(static_cast<Word>(RasterStatus::InvalidInput) == 2);

struct QuadOrigin {
    std::int32_t x{}, y{};
};

inline std::vector<Word> PackInput(const Triangle& triangle, Scissor scissor,
                                   std::span<const Point> samples,
                                   std::span<const QuadOrigin> quads) {
    if (triangle.area <= 0 || scissor.left > scissor.right || scissor.top > scissor.bottom ||
        samples.empty() || samples.size() > 16 || quads.empty() ||
        quads.size() > (std::numeric_limits<Word>::max() - HeaderWords - samples.size() * 2) / 2) {
        return {};
    }
    std::vector<Word> input;
    input.reserve(HeaderWords + samples.size() * 2 + quads.size() * 2);
    const auto push = [&](std::int32_t v) { input.push_back(std::bit_cast<Word>(v)); };
    for (const auto& v : triangle.vertices) {
        if (!ValidPoint(v.position)) {
            return {};
        }
        push(static_cast<std::int32_t>(v.position.x));
        push(static_cast<std::int32_t>(v.position.y));
    }
    if (Edge(triangle.vertices[0].position, triangle.vertices[1].position,
             triangle.vertices[2].position) != triangle.area) {
        return {};
    }
    push(scissor.left);
    push(scissor.top);
    push(scissor.right);
    push(scissor.bottom);
    // Reserve the line-only stipple fields in the shared triangle/line ABI.
    push(0);
    push(0);
    push(0);
    for (const auto& sample : samples) {
        if (sample.x < 0 || sample.x >= Subpixel || sample.y < 0 || sample.y >= Subpixel) {
            return {};
        }
        push(static_cast<std::int32_t>(sample.x));
        push(static_cast<std::int32_t>(sample.y));
    }
    for (const auto& quad : quads) {
        const Point origin{std::int64_t{quad.x} * Subpixel, std::int64_t{quad.y} * Subpixel};
        if (quad.x % 2 || quad.y % 2 || !ValidPoint(origin) ||
            !ValidPoint({origin.x + 2 * Subpixel - 1, origin.y + 2 * Subpixel - 1})) {
            return {};
        }
        push(quad.x);
        push(quad.y);
    }
    return input;
}

// Line input shares the triangle header and dispatch ABI. The third point
// slot stores (half-width in fixed-point units, include-last flag).
inline std::vector<Word> PackLineInput(const SampleLine& line, Scissor scissor,
                                       std::span<const Point> samples,
                                       std::span<const QuadOrigin> quads) {
    if (!ValidPoint(line.first) || !ValidPoint(line.last) ||
        (line.first.x == line.last.x && line.first.y == line.last.y) || line.half_width <= 0 ||
        line.half_width > CoordLimit / 2 ||
        (line.stipple.enabled &&
         (!line.stipple.repeat_count || line.stipple.repeat_count > 0xffu)) ||
        scissor.left > scissor.right ||
        scissor.top > scissor.bottom || samples.empty() || samples.size() > 16 || quads.empty() ||
        quads.size() > (std::numeric_limits<Word>::max() - HeaderWords - samples.size() * 2) / 2) {
        return {};
    }
    std::vector<Word> input;
    input.reserve(HeaderWords + samples.size() * 2 + quads.size() * 2);
    const auto push = [&](std::int32_t v) { input.push_back(std::bit_cast<Word>(v)); };
    push(static_cast<std::int32_t>(line.first.x));
    push(static_cast<std::int32_t>(line.first.y));
    push(static_cast<std::int32_t>(line.last.x));
    push(static_cast<std::int32_t>(line.last.y));
    push(static_cast<std::int32_t>(line.half_width));
    push(line.include_last ? 1 : 0);
    push(scissor.left);
    push(scissor.top);
    push(scissor.right);
    push(scissor.bottom);
    push(line.stipple.enabled ? line.stipple.pattern : 0xffffu);
    push(line.stipple.enabled ? line.stipple.repeat_count : 1u);
    push(line.stipple.enabled && line.stipple.reverse_bit_order ? 1u : 0u);
    for (const auto& sample : samples) {
        if (sample.x < 0 || sample.x >= Subpixel || sample.y < 0 || sample.y >= Subpixel)
            return {};
        push(static_cast<std::int32_t>(sample.x));
        push(static_cast<std::int32_t>(sample.y));
    }
    for (const auto& quad : quads) {
        const Point origin{std::int64_t{quad.x} * Subpixel, std::int64_t{quad.y} * Subpixel};
        if (quad.x % 2 || quad.y % 2 || !ValidPoint(origin) ||
            !ValidPoint({origin.x + 2 * Subpixel - 1, origin.y + 2 * Subpixel - 1})) {
            return {};
        }
        push(quad.x);
        push(quad.y);
    }
    return input;
}

// Reconstruct the interpolation records from the exact GPU coverage mask.
// Barycentric coefficients are still the CPU candidate reference here.
inline QuadResult ReadQuad(std::span<const Word> output, Word index, const Dispatch& dispatch,
                           const Triangle& triangle, QuadContext context, QuadOrigin origin) {
    QuadResult result;
    if (dispatch.version != AbiVersion || !dispatch.samples || dispatch.samples > 16 ||
        dispatch.coverage_mode > static_cast<Word>(CoverageMode::DiamondExitLine) ||
        dispatch.reserved1 || index >= dispatch.quads ||
        dispatch.quads > output.size() / QuadWords) {
        return result;
    }
    const auto words = output.subspan(std::size_t{index} * QuadWords, QuadWords);
    if (words[0] > static_cast<Word>(RasterStatus::Empty) || (words[1] & ~15u)) {
        return result;
    }
    result.quad.context = context;
    const Word allowed = dispatch.sample_mask & ((1u << dispatch.samples) - 1u);
    for (Word lane = 0; lane < 4; ++lane) {
        const std::int64_t x = std::int64_t{origin.x} + (lane & 1u);
        const std::int64_t y = std::int64_t{origin.y} + (lane >> 1);
        if (words[2 + lane] & ~allowed) {
            return {};
        }
        const auto weights =
            Barycentric(triangle, {x * Subpixel + Subpixel / 2, y * Subpixel + Subpixel / 2});
        if (!weights) {
            return {};
        }
        result.quad.lanes[lane] = {static_cast<std::int32_t>(x), static_cast<std::int32_t>(y),
                                   words[2 + lane], *weights};
        if (words[2 + lane]) {
            result.quad.covered |= 1u << lane;
        }
    }
    if (result.quad.covered != words[1] || (words[0] == 0) != (words[1] != 0)) {
        return {};
    }
    result.status = static_cast<RasterStatus>(words[0]);
    result.quad.helpers = words[1] ? 15u & ~words[1] : 0u;
    return result;
}

} // namespace Shader::Fragment::Gpu
