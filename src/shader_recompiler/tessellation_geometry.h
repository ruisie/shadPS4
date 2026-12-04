// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <optional>
#include "shader_recompiler/tessellation_replay.h"

namespace Shader::Tessellation {

enum class Domain : std::uint8_t {
    Isoline,
    Triangle,
    Quad,
};

enum class Partition : std::uint8_t {
    Integer,
    Pow2,
    FractionalOdd,
    FractionalEven,
};

enum class Topology : std::uint8_t {
    Point,
    Line,
    TriangleCw,
    TriangleCcw,
};

struct FactorClamp {
    float minimum;
    float maximum;
};

struct TessInput {
    PatchIdentity patch;
    Domain domain = Domain::Triangle;
    Partition partition = Partition::Integer;
    Topology topology = Topology::TriangleCcw;
    std::array<Word, 4> outer_bits{};
    std::array<Word, 2> inner_bits{};
    Word outer_written{};
    Word inner_written{};
    // Optional explicit candidate policy, not an inferred guest register value.
    std::optional<FactorClamp> clamp;
};

enum class GeometryStatus : std::uint8_t {
    Success,
    Culled,
    UndefinedFactor,
    InvalidMode,
    InvalidClamp,
    CapacityExceeded,
    InvalidReferenceOutput,
};

struct FactorPlan {
    GeometryStatus status = GeometryStatus::Success;
    TessInput input;
    std::array<float, 4> outer{};
    std::array<float, 2> inner{};
    Word corners{};
};

struct MeshLimits {
    Word points{};
    Word primitives{};
};

struct DomainMesh {
    GeometryStatus status = GeometryStatus::Success;
    PatchIdentity patch;
    Evidence evidence = Evidence::Candidate;
    std::vector<DomainPoint> points;
    std::vector<PrimitiveEvent> primitives;

    PatchMesh View() const {
        return {patch, points, primitives};
    }
};

// CPU reference provider. The source factors and raw export definedness are
// retained. The hardware-specific validation gate is separate.
FactorPlan PrepareFactors(const TessInput& input);
DomainMesh GenerateGeometry(const FactorPlan& plan, MeshLimits limits);

} // namespace Shader::Tessellation
