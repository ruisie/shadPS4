// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cassert>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include "shader_recompiler/tessellation_geometry.h"

using namespace Shader::Tessellation;
static constexpr MeshLimits limits{5000, 25000};

static TessInput Make(Domain domain, Partition partition, Topology topology, float factor) {
    TessInput input;
    input.domain = domain;
    input.partition = partition;
    input.topology = topology;
    input.outer_bits.fill(std::bit_cast<Word>(factor));
    input.inner_bits.fill(std::bit_cast<Word>(factor));
    input.outer_written = 15;
    input.inner_written = 3;
    return input;
}

static void CheckMesh(const DomainMesh& mesh, const TessInput& input) {
    assert(mesh.status == GeometryStatus::Success && !mesh.points.empty());
    assert(mesh.evidence == Evidence::Candidate);
    for (const auto& point : mesh.points) {
        const auto u = std::bit_cast<float>(point.coordinate_bits[0]);
        const auto v = std::bit_cast<float>(point.coordinate_bits[1]);
        const auto w = std::bit_cast<float>(point.coordinate_bits[2]);
        assert(u >= 0.f && u <= 1.f && v >= 0.f && v <= 1.f);
        if (input.domain == Domain::Triangle) {
            assert(w >= 0.f && std::abs(u + v + w - 1.f) < 1e-6f);
        }
        if (input.domain == Domain::Isoline) {
            assert(v < 1.f);
        }
    }
    for (const auto& event : mesh.primitives) {
        for (Word corner = 0; corner < event.corners; ++corner) {
            assert(event.points[corner] < mesh.points.size());
        }
    }
    auto view = mesh.View();
    const ReplayLimits replay_limits{100000, 2000, 25000, 100000};
    const auto plan = BuildReplay(std::span{&view, 1}, {}, replay_limits, false);
    assert(plan && plan.primitives.size() == mesh.primitives.size());
    assert(BuildReplay(std::span{&view, 1}, {}, replay_limits, true).status ==
           ReplayStatus::UnverifiedTopology);
}

int main() {
    std::size_t cases = 0, points = 0, primitives = 0;
    const float factors[] = {1.f, std::nextafter(1.f, 2.f), 1.5f, 2.f, 2.5f, 3.f,
                             7.25f, 15.f, 31.f, 63.f, 64.f,
                             std::numeric_limits<float>::infinity()};
    for (auto domain : {Domain::Isoline, Domain::Triangle, Domain::Quad}) {
        for (auto partition : {Partition::Integer, Partition::Pow2, Partition::FractionalOdd,
                               Partition::FractionalEven}) {
            for (float factor : factors) {
                for (auto topology : {Topology::Point, Topology::Line, Topology::TriangleCw,
                                      Topology::TriangleCcw}) {
                    auto input = Make(domain, partition, topology, factor);
                    const auto plan = PrepareFactors(input);
                    if (plan.status == GeometryStatus::InvalidMode) {
                        continue;
                    }
                    const auto mesh = GenerateGeometry(plan, limits);
                    CheckMesh(mesh, input);
                    ++cases;
                    points += mesh.points.size();
                    primitives += mesh.primitives.size();
                    // Exercise unequal edge counts and a distinct inside factor.
                    input.outer_bits[0] = std::bit_cast<Word>(3.25f);
                    input.inner_bits[0] = std::bit_cast<Word>(2.5f);
                    const auto unequal = GenerateGeometry(PrepareFactors(input), limits);
                    CheckMesh(unequal, input);
                    ++cases;
                    points += unequal.points.size();
                    primitives += unequal.primitives.size();
                }
            }
        }
    }
    auto quad = Make(Domain::Quad, Partition::Integer, Topology::TriangleCcw, 1.f);
    auto mesh = GenerateGeometry(PrepareFactors(quad), limits);
    assert(mesh.points.size() == 4 && mesh.primitives.size() == 2);
    auto tri = Make(Domain::Triangle, Partition::Integer, Topology::TriangleCw, 1.f);
    mesh = GenerateGeometry(PrepareFactors(tri), limits);
    assert(mesh.points.size() == 3 && mesh.primitives.size() == 1);
    auto line = Make(Domain::Isoline, Partition::Integer, Topology::Line, 2.f);
    mesh = GenerateGeometry(PrepareFactors(line), limits);
    assert(mesh.points.size() == 6 && mesh.primitives.size() == 4);
    quad.partition = Partition::Pow2;
    quad.outer_bits.fill(std::bit_cast<Word>(3.f));
    quad.inner_bits.fill(std::bit_cast<Word>(3.f));
    assert(PrepareFactors(quad).outer[0] == 4.f);
    quad.clamp = FactorClamp{1.f, 3.f};
    assert(PrepareFactors(quad).status == GeometryStatus::InvalidClamp);
    quad.clamp.reset();
    assert(GenerateGeometry(PrepareFactors(quad), {1, 1}).status ==
           GeometryStatus::CapacityExceeded);
    for (float bad : {0.f, -0.f, -1.f, std::numeric_limits<float>::quiet_NaN()}) {
        quad.outer_bits[0] = std::bit_cast<Word>(bad);
        assert(PrepareFactors(quad).status == GeometryStatus::Culled);
    }
    quad.outer_written = 14;
    assert(PrepareFactors(quad).status == GeometryStatus::UndefinedFactor);
    std::cout << "Tessellation geometry cases: " << cases << " points: " << points
              << " primitives: " << primitives << '\n';
}
