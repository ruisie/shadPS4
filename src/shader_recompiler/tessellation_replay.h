// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
#include "shader_recompiler/virtual_wave_executor.h"

namespace Shader::Tessellation {

// Consumes ordered geometry events, independently of host GPU capabilities.
// Reference-order, per-patch reuse and dense packing are a candidate model,
// not verified PS4 tessellation hardware behavior.
using Word = Virtual::Word;
using Mask = Virtual::Mask;
constexpr Word InvalidSlot = std::numeric_limits<Word>::max();

struct PatchIdentity {
    Word draw{};
    Word subdraw{};
    Word instance{};
    Word patch{};
    Word residency_group{};
    Word resource_epoch{};
    bool operator==(const PatchIdentity&) const = default;
};

struct DomainPoint {
    std::array<Word, 3> coordinate_bits{};
};

struct PrimitiveEvent {
    Word ordinal{};
    Word corners{};
    std::array<Word, 3> points{};
    Word provoking_slot{};
};

struct PatchMesh {
    PatchIdentity identity;
    std::span<const DomainPoint> points;
    std::span<const PrimitiveEvent> primitives;
};

enum class ReusePolicy : std::uint8_t {
    Fifo,
    Lru,
    Disabled,
};

enum class Evidence : std::uint8_t {
    Candidate,
    Verified,
};

struct ReplayProfile {
    Word version = 1;
    ReusePolicy reuse = ReusePolicy::Fifo;
    Word capacity = 14;
    Evidence geometry = Evidence::Candidate;
    Evidence reuse_and_packing = Evidence::Candidate;

    bool StrictlyAdmissible() const {
        return geometry == Evidence::Verified && reuse_and_packing == Evidence::Verified;
    }
};

struct DomainInvocation {
    PatchIdentity patch;
    Word point{};
    std::array<Word, 3> coordinate_bits{};
    Word wave{};
    Word lane{};
};

struct DomainWave {
    PatchIdentity patch;
    Word first_output{};
    Word count{};
    Mask valid{};
    Mask initial_exec{};
};

struct ReplayPrimitive {
    static constexpr Word MaxCorners = 6;
    PatchIdentity patch;
    Word ordinal{};
    Word corners{};
    std::array<Word, 3> output_slots{InvalidSlot, InvalidSlot, InvalidSlot};
    // For adjacency inputs output_slots contains the primary vertices and
    // adjacency_slots contains the alternating edge vertices.  Keeping the
    // two arrays separate preserves the existing three-corner ABI for all
    // ordinary raster primitives.
    std::array<Word, 3> adjacency_slots{InvalidSlot, InvalidSlot, InvalidSlot};
    Word provoking_slot{};
    // Resolved primitive-level graphics indices survive topology expansion
    // that replaces one polygon with several line or point primitives.
    Word raster_layer_index{};
    bool has_raster_layer_index{};
    Word raster_viewport_index{};
    bool has_raster_viewport_index{};
    bool raster_front_face{};
    bool has_raster_front_face{};
    // Polygon-to-line/point expansion keeps the source vertex needed for flat
    // fragment attributes even when that vertex is not an emitted corner.
    Word flat_provoking_output{};
    bool has_flat_provoking_output{};

    Word Slot(Word corner) const {
        return corner < 3 ? output_slots[corner] : adjacency_slots[corner - 3];
    }

    void SetSlot(Word corner, Word slot) {
        if (corner < 3)
            output_slots[corner] = slot;
        else
            adjacency_slots[corner - 3] = slot;
    }
};

struct ReuseEvent {
    PatchIdentity patch;
    Word primitive{};
    Word corner{};
    Word point{};
    Word output{};
    Word evicted = InvalidSlot;
    bool hit{};
};

enum class ReplayStatus : std::uint8_t {
    Success,
    InvalidProfile,
    InvalidMesh,
    CapacityExceeded,
    UnverifiedTopology,
};

struct ReplayLimits {
    Word invocations{};
    Word waves{};
    Word primitives{};
    Word events{};
};

struct ReplayPlan {
    ReplayStatus status = ReplayStatus::Success;
    ReplayProfile profile;
    std::vector<DomainInvocation> invocations;
    std::vector<DomainWave> waves;
    std::vector<ReplayPrimitive> primitives;
    std::vector<ReuseEvent> trace;

    explicit operator bool() const {
        return status == ReplayStatus::Success;
    }
};

inline ReplayPlan BuildReplay(std::span<const PatchMesh> patches, ReplayProfile profile,
                              ReplayLimits limits, bool strict) {
    const auto fail = [&](ReplayStatus status) {
        ReplayPlan rejected;
        rejected.status = status;
        rejected.profile = profile;
        return rejected;
    };
    if (profile.version != 1 || profile.capacity > 64 ||
        (profile.reuse != ReusePolicy::Fifo && profile.reuse != ReusePolicy::Lru &&
         profile.reuse != ReusePolicy::Disabled)) {
        return fail(ReplayStatus::InvalidProfile);
    }
    if (strict && !profile.StrictlyAdmissible()) {
        return fail(ReplayStatus::UnverifiedTopology);
    }
    ReplayPlan result;
    result.profile = profile;
    struct Entry {
        Word point;
        Word output;
    };
    std::vector<Entry> cache;
    cache.reserve(profile.capacity);
    const Word capacity = profile.reuse == ReusePolicy::Disabled ? 0u : profile.capacity;
    for (const auto& patch : patches) {
        if (patch.points.size() > InvalidSlot || patch.primitives.size() > InvalidSlot) {
            return fail(ReplayStatus::CapacityExceeded);
        }
        cache.clear();
        Word pending = 0;
        Word first = static_cast<Word>(result.invocations.size());
        const auto flush = [&] {
            if (pending == 0) {
                return true;
            }
            if (result.waves.size() >= limits.waves) {
                return false;
            }
            const auto mask = Virtual::ValidMask(pending);
            result.waves.push_back({patch.identity, first, pending, mask, mask});
            first += pending;
            pending = 0;
            return true;
        };
        for (const auto& event : patch.primitives) {
            if (event.corners == 0 || event.corners > 3 || event.provoking_slot >= event.corners) {
                return fail(ReplayStatus::InvalidMesh);
            }
            if (result.primitives.size() >= limits.primitives) {
                return fail(ReplayStatus::CapacityExceeded);
            }
            ReplayPrimitive primitive{patch.identity, event.ordinal, event.corners};
            primitive.provoking_slot = event.provoking_slot;
            for (Word corner = 0; corner < event.corners; ++corner) {
                if (event.points[corner] >= patch.points.size()) {
                    return fail(ReplayStatus::InvalidMesh);
                }
                if (result.trace.size() >= limits.events) {
                    return fail(ReplayStatus::CapacityExceeded);
                }
                const Word point = event.points[corner];
                const auto it = std::ranges::find_if(
                    cache, [point](const Entry& entry) { return entry.point == point; });
                Word output;
                Word evicted = InvalidSlot;
                const bool hit = it != cache.end();
                if (hit) {
                    output = it->output;
                    if (profile.reuse == ReusePolicy::Lru) {
                        const Entry entry = *it;
                        cache.erase(it);
                        cache.push_back(entry);
                    }
                } else {
                    if (result.invocations.size() >= limits.invocations ||
                        result.waves.size() >= limits.waves) {
                        return fail(ReplayStatus::CapacityExceeded);
                    }
                    output = static_cast<Word>(result.invocations.size());
                    result.invocations.push_back({patch.identity, point,
                                                  patch.points[point].coordinate_bits,
                                                  static_cast<Word>(result.waves.size()), pending});
                    ++pending;
                    if (capacity != 0) {
                        if (cache.size() == capacity) {
                            evicted = cache.front().point;
                            cache.erase(cache.begin());
                        }
                        cache.push_back({point, output});
                    }
                    if (pending == Virtual::Width && !flush()) {
                        return fail(ReplayStatus::CapacityExceeded);
                    }
                }
                primitive.output_slots[corner] = output;
                result.trace.push_back(
                    {patch.identity, event.ordinal, corner, point, output, evicted, hit});
            }
            result.primitives.push_back(primitive);
        }
        if (!flush()) {
            return fail(ReplayStatus::CapacityExceeded);
        }
    }
    return result;
}

} // namespace Shader::Tessellation
