// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cassert>
#include <iostream>
#include <vector>
#include "shader_recompiler/tessellation_replay.h"

using namespace Shader::Tessellation;
static constexpr ReplayLimits limits{100000, 2000, 100000, 300000};

static std::vector<PrimitiveEvent> Grid(Word n) {
    std::vector<PrimitiveEvent> events;
    for (Word y = 0; y < n; ++y) {
        for (Word x = 0; x < n; ++x) {
            const Word a = y * (n + 1) + x;
            const Word b = a + 1, c = a + n + 1, d = c + 1;
            events.push_back({static_cast<Word>(events.size()), 3, {a, b, d}, 0});
            events.push_back({static_cast<Word>(events.size()), 3, {a, d, c}, 0});
        }
    }
    return events;
}

static std::size_t Verify(const ReplayPlan& plan, std::span<const PatchMesh> patches) {
    assert(plan);
    std::size_t cursor = 0;
    for (Word w = 0; w < plan.waves.size(); ++w) {
        const auto& wave = plan.waves[w];
        assert(wave.count > 0 && wave.count <= 64);
        assert(wave.first_output == cursor);
        assert(wave.valid == Shader::Virtual::ValidMask(wave.count));
        assert(wave.initial_exec == wave.valid);
        for (Word lane = 0; lane < wave.count; ++lane) {
            const auto& invocation = plan.invocations[cursor++];
            assert(invocation.wave == w && invocation.lane == lane);
            assert(invocation.patch == wave.patch);
        }
    }
    assert(cursor == plan.invocations.size());
    std::size_t primitive_index = 0, event_index = 0;
    for (const auto& patch : patches) {
        for (const auto& event : patch.primitives) {
            const auto& primitive = plan.primitives[primitive_index++];
            assert(primitive.patch == patch.identity && primitive.ordinal == event.ordinal);
            assert(primitive.corners == event.corners);
            assert(primitive.provoking_slot == event.provoking_slot);
            for (Word corner = 0; corner < primitive.corners; ++corner) {
                const auto slot = primitive.output_slots[corner];
                assert(slot < plan.invocations.size());
                const auto& invocation = plan.invocations[slot];
                assert(invocation.patch == patch.identity);
                assert(invocation.point == event.points[corner]);
                assert(invocation.coordinate_bits == patch.points[invocation.point].coordinate_bits);
                const auto& trace = plan.trace[event_index++];
                assert(trace.patch == patch.identity && trace.output == slot);
                assert(trace.point == invocation.point);
            }
        }
    }
    assert(primitive_index == plan.primitives.size() && event_index == plan.trace.size());
    return event_index;
}

int main() {
    std::size_t checked = 0;
    for (Word n : {1u, 2u, 3u, 7u, 8u, 15u, 31u, 32u, 63u, 64u}) {
        std::vector<DomainPoint> points((n + 1) * (n + 1));
        for (Word i = 0; i < points.size(); ++i) {
            points[i].coordinate_bits = {i % (n + 1), i / (n + 1), n};
        }
        const auto events = Grid(n);
        const PatchMesh patches[] = {
            {{1, 0, 0, 0, 0, 0}, points, events},
            {{1, 0, 0, 1, 0, 0}, points, events},
        };
        for (auto policy : {ReusePolicy::Fifo, ReusePolicy::Lru, ReusePolicy::Disabled}) {
            for (Word depth : {0u, 4u, 14u, 32u}) {
                ReplayProfile profile;
                profile.reuse = policy;
                profile.capacity = depth;
                const auto plan = BuildReplay(patches, profile, limits, false);
                checked += Verify(plan, patches);
                assert(BuildReplay(patches, profile, limits, true).status ==
                       ReplayStatus::UnverifiedTopology);
                if (depth == 0 || policy == ReusePolicy::Disabled) {
                    assert(plan.invocations.size() == 2 * events.size() * 3);
                }
            }
        }
    }
    const DomainPoint points[3]{};
    const PrimitiveEvent events[] = {
        {0, 1, {0}, 0}, {1, 1, {1}, 0}, {2, 1, {0}, 0}, {3, 1, {2}, 0}, {4, 1, {0}, 0},
    };
    const PatchMesh patch{{}, points, events};
    ReplayProfile profile;
    profile.capacity = 2;
    const auto fifo = BuildReplay(std::span{&patch, 1}, profile, limits, false);
    assert(fifo.invocations.size() == 4);
    assert(fifo.trace[2].hit && fifo.trace[3].evicted == 0 && !fifo.trace[4].hit);
    profile.reuse = ReusePolicy::Lru;
    const auto lru = BuildReplay(std::span{&patch, 1}, profile, limits, false);
    assert(lru.invocations.size() == 3);
    assert(lru.trace[2].hit && lru.trace[3].evicted == 1 && lru.trace[4].hit);
    const ReplayLimits small{2, 2, 10, 10};
    const auto rejected = BuildReplay(std::span{&patch, 1}, profile, small, false);
    assert(rejected.status == ReplayStatus::CapacityExceeded && rejected.invocations.empty());
    const PrimitiveEvent invalid[] = {{0, 2, {0, 3}, 0}};
    const PatchMesh bad{{}, points, invalid};
    assert(BuildReplay(std::span{&bad, 1}, profile, limits, false).status ==
           ReplayStatus::InvalidMesh);
    std::cout << "Tessellation replay corner checks: " << checked << '\n';
}
