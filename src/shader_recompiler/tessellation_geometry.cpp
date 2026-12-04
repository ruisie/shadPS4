// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <cmath>
#include "shader_recompiler/tessellation_geometry.h"
#include "tessellator.hpp"

namespace Shader::Tessellation {

FactorPlan PrepareFactors(const TessInput& input) {
    FactorPlan plan;
    plan.input = input;
    Word outer_count = 0, inner_count = 0;
    switch (input.domain) {
    case Domain::Isoline:
        outer_count = 2;
        break;
    case Domain::Triangle:
        outer_count = 3;
        inner_count = 1;
        break;
    case Domain::Quad:
        outer_count = 4;
        inner_count = 2;
        break;
    default:
        plan.status = GeometryStatus::InvalidMode;
        return plan;
    }
    switch (input.topology) {
    case Topology::Point:
        plan.corners = 1;
        break;
    case Topology::Line:
        plan.corners = input.domain == Domain::Isoline ? 2 : 0;
        break;
    case Topology::TriangleCw:
    case Topology::TriangleCcw:
        plan.corners = input.domain == Domain::Isoline ? 0 : 3;
        break;
    }
    if (!plan.corners || (input.partition != Partition::Integer &&
                          input.partition != Partition::Pow2 &&
                          input.partition != Partition::FractionalOdd &&
                          input.partition != Partition::FractionalEven)) {
        plan.status = GeometryStatus::InvalidMode;
        return plan;
    }
    const Word outer_mask = (1u << outer_count) - 1;
    const Word inner_mask = (1u << inner_count) - 1;
    if ((input.outer_written & outer_mask) != outer_mask) {
        plan.status = GeometryStatus::UndefinedFactor;
        return plan;
    }
    // Cull before applying any positive lower bound. An explicitly discarded
    // patch does not consume its inner tessellation factors.
    for (Word i = 0; i < outer_count; ++i) {
        plan.outer[i] = std::bit_cast<float>(input.outer_bits[i]);
        if (!(plan.outer[i] > 0.f)) {
            plan.status = GeometryStatus::Culled;
            return plan;
        }
    }
    if ((input.inner_written & inner_mask) != inner_mask) {
        plan.status = GeometryStatus::UndefinedFactor;
        return plan;
    }
    if (input.clamp &&
        (!std::isfinite(input.clamp->minimum) || !std::isfinite(input.clamp->maximum) ||
         input.clamp->minimum < 1.f || input.clamp->maximum > 64.f ||
         input.clamp->minimum > input.clamp->maximum)) {
        plan.status = GeometryStatus::InvalidClamp;
        return plan;
    }
    for (Word i = 0; i < inner_count; ++i) {
        plan.inner[i] = std::bit_cast<float>(input.inner_bits[i]);
    }
    const auto process = [&](float& factor, bool density) {
        if (input.clamp) {
            factor = std::clamp(factor, input.clamp->minimum, input.clamp->maximum);
        }
        if (input.partition == Partition::Pow2 && !density) {
            // The reference hardware API treats Pow2 like integer. Apply the
            // separately versioned candidate Pow2 policy before calling it.
            factor = std::isnan(factor) ? 1.f : std::clamp(factor, 1.f, 64.f);
            factor = static_cast<float>(std::bit_ceil(static_cast<Word>(std::ceil(factor))));
            if (input.clamp &&
                (factor < input.clamp->minimum || factor > input.clamp->maximum)) {
                return false;
            }
        }
        return true;
    };
    for (Word i = 0; i < outer_count; ++i) {
        if (!process(plan.outer[i], input.domain == Domain::Isoline && i == 0)) {
            plan.status = GeometryStatus::InvalidClamp;
            return plan;
        }
    }
    for (Word i = 0; i < inner_count; ++i) {
        if (!process(plan.inner[i], false)) {
            plan.status = GeometryStatus::InvalidClamp;
            return plan;
        }
    }
    return plan;
}

DomainMesh GenerateGeometry(const FactorPlan& plan, MeshLimits limits) {
    DomainMesh result;
    result.status = plan.status;
    result.patch = plan.input.patch;
    if (plan.status != GeometryStatus::Success) {
        return result;
    }
    // Recreate the factor plan from its raw input. Reject forged or stale
    // effective data rather than passing unchecked values to the reference.
    const auto verified = PrepareFactors(plan.input);
    if (verified.status != GeometryStatus::Success || plan.corners != verified.corners) {
        result.status = GeometryStatus::InvalidReferenceOutput;
        return result;
    }
    PIPE_TESSELLATOR_PARTITIONING partition = PIPE_TESSELLATOR_PARTITIONING_INTEGER;
    switch (plan.input.partition) {
    case Partition::FractionalOdd:
        partition = PIPE_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD;
        break;
    case Partition::FractionalEven:
        partition = PIPE_TESSELLATOR_PARTITIONING_FRACTIONAL_EVEN;
        break;
    default:
        break;
    }
    PIPE_TESSELLATOR_OUTPUT_PRIMITIVE topology = PIPE_TESSELLATOR_OUTPUT_POINT;
    switch (plan.input.topology) {
    case Topology::Point:
        break;
    case Topology::Line:
        topology = PIPE_TESSELLATOR_OUTPUT_LINE;
        break;
    case Topology::TriangleCw:
        topology = PIPE_TESSELLATOR_OUTPUT_TRIANGLE_CW;
        break;
    case Topology::TriangleCcw:
        topology = PIPE_TESSELLATOR_OUTPUT_TRIANGLE_CCW;
        break;
    }
    CHWTessellator reference;
    reference.Init(partition, topology);
    const auto& o = verified.outer;
    const auto& in = verified.inner;
    switch (plan.input.domain) {
    case Domain::Isoline:
        reference.TessellateIsoLineDomain(o[0], o[1]);
        break;
    case Domain::Triangle:
        reference.TessellateTriDomain(o[0], o[1], o[2], in[0]);
        break;
    case Domain::Quad:
        reference.TessellateQuadDomain(o[0], o[1], o[2], o[3], in[0], in[1]);
        break;
    }
    const int count = reference.GetPointCount();
    const int indices = reference.GetIndexCount();
    const int corners = static_cast<int>(verified.corners);
    if (count < 0 || count > MAX_POINT_COUNT || indices < 0 || indices > MAX_INDEX_COUNT ||
        indices % corners != 0) {
        result.status = GeometryStatus::InvalidReferenceOutput;
        return result;
    }
    if (static_cast<Word>(count) > limits.points ||
        static_cast<Word>(indices / corners) > limits.primitives) {
        result.status = GeometryStatus::CapacityExceeded;
        return result;
    }
    const auto* points = reference.GetPoints();
    const auto* ids = reference.GetIndices();
    // Validate the complete output before publishing any geometry.
    for (int i = 0; i < count; ++i) {
        const float u = points[i].u, v = points[i].v;
        if (!(u >= 0.f && u <= 1.f && v >= 0.f && v <= 1.f) ||
            (plan.input.domain == Domain::Triangle && u + v > 1.f)) {
            result.status = GeometryStatus::InvalidReferenceOutput;
            return result;
        }
    }
    for (int i = 0; i < indices; ++i) {
        if (ids[i] < 0 || ids[i] >= count) {
            result.status = GeometryStatus::InvalidReferenceOutput;
            return result;
        }
    }
    result.points.reserve(count);
    for (int i = 0; i < count; ++i) {
        const float u = points[i].u, v = points[i].v;
        const float w = plan.input.domain == Domain::Triangle ? 1.f - u - v : 0.f;
        result.points.push_back(
            {{std::bit_cast<Word>(u), std::bit_cast<Word>(v), std::bit_cast<Word>(w)}});
    }
    result.primitives.reserve(indices / corners);
    for (int i = 0; i < indices; i += corners) {
        PrimitiveEvent event;
        event.ordinal = static_cast<Word>(i / corners);
        event.corners = verified.corners;
        for (int c = 0; c < corners; ++c) {
            event.points[c] = static_cast<Word>(ids[i + c]);
        }
        // Candidate provoking slot only, not a PS4 observation.
        event.provoking_slot = 0;
        result.primitives.push_back(event);
    }
    return result;
}

} // namespace Shader::Tessellation
