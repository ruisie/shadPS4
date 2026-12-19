// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <limits>
#include <optional>
#include <utility>
#include <vector>
#include "shader_recompiler/virtual_wave_executor.h"

namespace Shader::Virtual {

// The virtual resource allocation is supplied by the dispatch adapter.
// It is not inferred from the GDS byte allocation. This model deliberately
// requires explicit initialization and excludes overlapping dispatches.
enum class GwsFunction : Word {
    Init, Signal, BulkSignal, Acquire, ReleaseAll, Barrier,
};

enum class GwsResourceMode : Word { Uninitialized, Neutral, Semaphore, Barrier };
enum class GwsWaitMode : Word { None, Semaphore, Barrier, DrainedBarrier };

inline constexpr Word GwsMaxResources = 64;
inline constexpr Word GwsMaxGroups = 16384;
inline constexpr Word GwsMaxWaves = 16;
inline constexpr Word GwsMaxCounter = 65535;
// One conservative, immutable partial-dispatch cohort per full fence epoch.
// Header: group count, wave count, resource count, cohort member count,
// physical GWS base. Wait records are followed by membership and the
// bitset of GDS words restricted to the cohort until a full rendezvous.
inline constexpr Word GwsHeaderWords = 5;
inline constexpr Word GwsScopedGdsWords = 16384;
inline constexpr Word GwsScopeBitWords = GwsScopedGdsWords / 32;
inline constexpr Word GwsResourceWords = 6;
inline constexpr Word GwsWaitWords = 6;
inline constexpr Word GwsResourceBase = GwsHeaderWords;
inline constexpr Word GwsWaitBase = GwsResourceBase + GwsMaxResources * GwsResourceWords;

// Resource partition supplied by the dispatch adapter, not derived from
// GDS allocation or the shader's M0. A physical partition cannot wrap.
struct GwsPartition {
    Word base{};
    Word count = GwsMaxResources;

    constexpr bool Valid() const {
        return base < GwsMaxResources && count && count <= GwsMaxResources - base;
    }
    constexpr bool Contains(Word resource) const {
        return Valid() && resource >= base && resource - base < count;
    }
};

// Host-side lease registry for an explicitly supplied GWS allocation.
// It never infers privileged Liverpool partition registers or persists
// semaphore state across submissions. One registry belongs to one
// externally established allocation domain; callers serialize access.
class GwsPartitionAllocator {
public:
    class Lease {
    public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept
            : owner(std::exchange(other.owner, nullptr)), partition(other.partition) {}
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                Reset();
                owner = std::exchange(other.owner, nullptr);
                partition = other.partition;
            }
            return *this;
        }
        ~Lease() { Reset(); }

        explicit operator bool() const { return owner != nullptr; }
        GwsPartition Partition() const { return partition; }

        void Reset() {
            if (owner) {
                owner->occupied &= ~RangeMask(partition);
                owner = nullptr;
            }
        }

    private:
        friend class GwsPartitionAllocator;
        Lease(GwsPartitionAllocator* allocator, GwsPartition range)
            : owner(allocator), partition(range) {}
        GwsPartitionAllocator* owner{};
        GwsPartition partition{};
    };

    explicit GwsPartitionAllocator(GwsPartition available = {}) : available(available) {}
    GwsPartitionAllocator(const GwsPartitionAllocator&) = delete;
    GwsPartitionAllocator& operator=(const GwsPartitionAllocator&) = delete;

    bool Valid() const { return available.Valid(); }

    Word Remaining() const {
        return Valid() ? available.count - static_cast<Word>(std::popcount(occupied)) : 0;
    }

    std::optional<Lease> Reserve(GwsPartition partition) {
        if (!Valid() || !partition.Valid() || !available.Contains(partition.base) ||
            !available.Contains(partition.base + partition.count - 1))
            return std::nullopt;
        const auto mask = RangeMask(partition);
        if (occupied & mask)
            return std::nullopt;
        occupied |= mask;
        return Lease{this, partition};
    }

    std::optional<Lease> Allocate(Word count) {
        if (!Valid() || !count || count > Remaining())
            return std::nullopt;
        for (Word offset = 0; offset <= available.count - count; ++offset) {
            if (auto lease = Reserve({available.base + offset, count}))
                return lease;
        }
        return std::nullopt;
    }

private:
    static constexpr Mask RangeMask(GwsPartition partition) {
        return partition.count == GwsMaxResources ? ~Mask{0} :
            ((Mask{1} << partition.count) - 1) << partition.base;
    }

    GwsPartition available;
    Mask occupied{};
};

// This is the VM's candidate address contract: the six-bit relative
// selector wraps before allocation checking. PS4 allocation and
// addressing still require hardware verification.
constexpr Word GwsRelativeResource(Word m0, Word offset) {
    return ((m0 >> 16) + offset) & (GwsMaxResources - 1);
}

inline bool GwsStorageHeaderValid(std::span<const Word> storage) {
    return storage.size() >= GwsWaitBase &&
           GwsPartition{storage[4], storage[2]}.Valid() && storage[3] <= storage[0];
}

constexpr bool GwsHasValue(GwsFunction fn) {
    return fn == GwsFunction::Init || fn == GwsFunction::BulkSignal ||
           fn == GwsFunction::Barrier;
}

// These operations can leave a workgroup suspended until another guest
// participant changes the semaphore/barrier state. A host scheduler that
// serializes complete workgroups must keep them interleaved; immediate GWS
// updates can safely share a creation-order schedule with ordered GDS.
constexpr bool GwsMaySuspend(GwsFunction fn) {
    return fn == GwsFunction::Acquire || fn == GwsFunction::Barrier ||
           fn > GwsFunction::Barrier;
}

// Set only when lowering proves that every path to the synchronization
// instruction has drained LGKM. This is a VM certificate, not a guest encoding.
constexpr bool GwsCanDrain(GwsFunction fn) {
    return fn == GwsFunction::Barrier || fn == GwsFunction::Signal;
}
inline constexpr Word GwsDrainsGds = 1u << 9;
inline constexpr Word GwsControlMask = GwsDrainsGds | 0x1ffu;

constexpr GwsFunction DecodeGwsFunction(Mask control) {
    return static_cast<GwsFunction>((control >> 6) & 7u);
}

constexpr bool IsGwsMemoryBarrier(const Instruction& inst) {
    return inst.op == Op::Gws && DecodeGwsFunction(inst.imm) == GwsFunction::Barrier &&
           (inst.imm & GwsDrainsGds);
}

constexpr Word GwsControl(GwsFunction fn, Word offset, bool drains_gds = false) {
    return (Word(fn) << 6) | offset | (drains_gds ? GwsDrainsGds : 0u);
}

constexpr Word GwsMembersBase(Word groups, Word waves) {
    return GwsWaitBase + groups * waves * GwsWaitWords;
}
constexpr Word GwsScopeBitsBase(Word groups, Word waves) {
    return GwsMembersBase(groups, waves) + groups;
}

constexpr Word GwsStorageWords(Word groups, Word waves) {
    if (!groups || groups > GwsMaxGroups || !waves || waves > GwsMaxWaves)
        return 0;
    return GwsScopeBitsBase(groups, waves) + GwsScopeBitWords;
}

constexpr Word GwsPersistentStateWords = GwsMaxResources * 2;

inline std::vector<Word> MakeGwsStorage(Word groups, Word waves, GwsPartition partition) {
    const Word words = GwsStorageWords(groups, waves);
    if (!words || !partition.Valid())
        return {};
    std::vector<Word> result(words);
    result[0] = groups;
    result[1] = waves;
    result[2] = partition.count;
    result[4] = partition.base;
    return result;
}

inline std::vector<Word> MakeGwsStorage(Word groups, Word waves, Word resources) {
    return MakeGwsStorage(groups, waves, GwsPartition{0, resources});
}

struct GwsStep {
    Status status = Status::InvalidProgram;
    bool retired{};
    bool drained_dispatch{};
    bool drained_barrier{};
    Word resource{};
    Word epoch{};
    Word semaphore_producer{}; // one-based group; zero means no certified token
};

// Memory layout is shared by the scalar CPU oracle and the Vulkan VM:
// resource = {mode, counter, barrier epoch or semaphore producer, outstanding, head, tail}
// waiter = {kind, resource, epoch-or-ticket, guest instruction index,
//           eligible mask low, eligible mask high}.
// A drained barrier arrival carries its certificate in the waiter kind.
// Merely finishing a GWS operation does not order GDS accesses of waves
// that did not participate. We recognize a full-dispatch rendezvous only
// by inspecting the actual arrival records, not by trusting a counter.
inline bool GwsAllPeersDrained(std::span<const Word> storage, Word self,
                               Word resource, Word epoch) {
    const Word participants = storage[0] * storage[1];
    for (Word i = 0; i < participants; ++i) {
        if (i == self)
            continue;
        const auto waiter = storage.subspan(GwsWaitBase + i * GwsWaitWords, GwsWaitWords);
        if (waiter[0] != Word(GwsWaitMode::DrainedBarrier) ||
            waiter[1] != resource || waiter[2] != epoch)
            return false;
    }
    return true;
}

// A partial rendezvous can order accesses within a workgroup only when
// every logical wave of that group is stopped at this generation. The
// last arrival has no waiter record yet, so count it explicitly.
inline bool GwsGroupDrained(std::span<const Word> storage, Word group, Word self,
                            Word resource, Word epoch) {
    if (group >= storage[0])
        return false;
    const Word waves = storage[1];
    for (Word w = 0; w < waves; ++w) {
        const Word participant = group * waves + w;
        if (participant == self)
            continue;
        const auto waiter = storage.subspan(GwsWaitBase + participant * GwsWaitWords,
                                            GwsWaitWords);
        if (waiter[0] != Word(GwsWaitMode::DrainedBarrier) ||
            waiter[1] != resource || waiter[2] != epoch)
            return false;
    }
    return true;
}

// The three ledger planes are intra-group phase, dispatch ownership,
// and last group. A partial barrier must never discard the latter two:
// nonparticipants can still race with any of the participating groups.
// Run only at generation release, before any waiting wave can resume.
inline void GwsClearDrainedGroupPhases(std::span<const Word> storage,
                                      std::span<Word> metadata, Word self,
                                      Word resource, Word epoch) {
    if (storage[1] <= 1 || metadata.empty())
        return;
    const auto count = metadata.size() / 3;
    const auto last_groups = metadata.subspan(count * 2, count);
    for (std::size_t i = 0; i < count; ++i) {
        const Word owner = last_groups[i];
        if (metadata[i] && owner &&
            GwsGroupDrained(storage, owner - 1, self, resource, epoch))
            metadata[i] = 0;
    }
}

// The cohort is deliberately fixed until a full dispatch fence. This
// avoids forgetting an old access by a group that did not participate in
// a later barrier. A protected word may be handed off inside the cohort,
// but no outsider can access it, even when its current owner is zero.
inline bool GwsScopeAllows(std::span<const Word> storage, Word group, Word index) {
    if (group >= storage[0] || index >= GwsScopedGdsWords)
        return false;
    const Word base = GwsScopeBitsBase(storage[0], storage[1]);
    const bool protected_word = (storage[base + index / 32] & (1u << (index % 32))) != 0;
    return !protected_word ||
           (storage[3] >= 2 && storage[GwsMembersBase(storage[0], storage[1]) + group] == 1);
}

inline void GwsResetScope(std::span<Word> storage) {
    storage[3] = 0;
    std::ranges::fill(storage.subspan(GwsMembersBase(storage[0], storage[1])), 0u);
}

// Release exclusive GDS ownership only if the complete cohort has
// arrived with drain certificates. Nonmembers' words and pre-existing
// shared (ownerless) words are not admitted to the cohort. Once a word
// is protected, a later cohort barrier may also release shared reads or
// atomics, because outsiders have been excluded for its whole lifetime.
inline void GwsReleaseScopedGds(std::span<Word> storage, std::span<Word> metadata,
                                Word self, Word resource, Word epoch, Word owner_mask) {
    if (metadata.empty())
        return;
    const Word groups = storage[0], waves = storage[1];
    auto members = storage.subspan(GwsMembersBase(groups, waves), groups);
    auto bits = storage.subspan(GwsScopeBitsBase(groups, waves), GwsScopeBitWords);
    if (!storage[3]) {
        Word count = 0;
        for (Word group = 0; group < groups; ++group)
            count += GwsGroupDrained(storage, group, self, resource, epoch);
        if (count < 2)
            return;
        for (Word group = 0; group < groups; ++group)
            members[group] = GwsGroupDrained(storage, group, self, resource, epoch);
        storage[3] = count;
    } else {
        for (Word group = 0; group < groups; ++group) {
            if (members[group] && !GwsGroupDrained(storage, group, self, resource, epoch))
                return;
        }
    }
    const auto count = metadata.size() / 3;
    auto phase = metadata.first(count);
    auto owners = metadata.subspan(count, count);
    auto last = metadata.subspan(count * 2, count);
    for (Word i = 0; i < count; ++i) {
        const Word bit = 1u << (i % 32);
        const bool protected_word = (bits[i / 32] & bit) != 0;
        const Word owner = owners[i] & owner_mask;
        const bool exclusive_member = owner && owner <= groups && members[owner - 1];
        if (!protected_word && !exclusive_member)
            continue;
        bits[i / 32] |= bit;
        phase[i] = owners[i] = last[i] = 0;
    }
}

// Only one-wave workgroups and a uniquely sourced token are admitted.
// Restrict the affected words to the producer/consumer pair, and clear
// exclusively producer-owned history only. A one-way semaphore must not
// erase the consumer's own prior accesses or an unrelated cohort's history.
inline void GwsReleaseSemaphoreGds(std::span<Word> storage, std::span<Word> metadata,
                                   Word producer, Word consumer, Word owner_mask) {
    const Word groups = storage[0], waves = storage[1];
    if (metadata.empty() || waves != 1 || !producer || !consumer ||
        producer > groups || consumer > groups || producer == consumer)
        return;
    auto members = storage.subspan(GwsMembersBase(groups, waves), groups);
    if (storage[3]) {
        if (storage[3] != 2 || members[producer - 1] != 1 || members[consumer - 1] != 1)
            return;
    } else {
        storage[3] = 2;
        members[producer - 1] = members[consumer - 1] = 1;
    }
    auto bits = storage.subspan(GwsScopeBitsBase(groups, waves), GwsScopeBitWords);
    const auto count = metadata.size() / 3;
    for (Word i = 0; i < count; ++i) {
        if ((metadata[count + i] & owner_mask) != producer)
            continue;
        bits[i / 32] |= 1u << (i % 32);
        metadata[i] = metadata[count + i] = metadata[count * 2 + i] = 0;
    }
}

// A producer that touches GDS again before the token is consumed may
// have published data after the release. Do not attribute such accesses
// to the earlier signal. Invalidate only after a successful instruction.
inline void GwsInvalidateSemaphoreProducer(std::span<Word> storage, Word producer) {
    for (Word rid = storage[4]; rid < storage[4] + storage[2]; ++rid) {
        const Word at = GwsResourceBase + rid * GwsResourceWords;
        if (storage[at] == Word(GwsResourceMode::Semaphore) && storage[at + 2] == producer)
            storage[at + 2] = 0;
    }
}

// A blocked instruction is revisited without issuing it a second time.
// The monotonic epoch avoids releasing the wrong barrier generation if a
// fast wave reaches the next barrier before a slower wave resumes.
inline GwsStep ExecuteGws(std::span<Word> storage, Word group, Word wave,
                          Word wave_count, WaveState& state, const Instruction& inst) {
    if (inst.op != Op::Gws || inst.dst || inst.b || (inst.imm & ~Mask{GwsControlMask}))
        return {};
    const auto fn = DecodeGwsFunction(inst.imm);
    const bool drains_gds = (inst.imm & GwsDrainsGds) != 0;
    if (fn > GwsFunction::Barrier || (drains_gds && !GwsCanDrain(fn)))
        return {};
    if (GwsHasValue(fn) ? inst.a >= VectorRegisters : inst.a != 0)
        return {};
    if (!GwsStorageHeaderValid(storage) || storage[1] != wave_count ||
        storage.size() != GwsStorageWords(storage[0], storage[1]) ||
        group >= storage[0] || wave >= wave_count)
        return {};
    auto waiter = storage.subspan(GwsWaitBase + (group * wave_count + wave) * GwsWaitWords,
                                  GwsWaitWords);
    const auto wait_mode = static_cast<GwsWaitMode>(waiter[0]);
    if (wait_mode > GwsWaitMode::DrainedBarrier ||
        (wait_mode != GwsWaitMode::None && waiter[3] != state.pc) ||
        (wait_mode == GwsWaitMode::None &&
         std::ranges::any_of(waiter.subspan(1), [](Word value) { return value != 0; })))
        return {};
    if (!state.exec) {
        if (wait_mode != GwsWaitMode::None)
            return {};
        return {Status::Advanced, true};
    }
    const Mask eligible = state.gws_export_mask ? state.exec & state.export_lanes : state.exec;
    // Non-fragment callers retain the prior fail-closed helper-lane rule.
    if (!state.gws_export_mask && (state.exec & ~state.export_lanes))
        return {Status::UndefinedInput, false};
    if (!eligible)
        return wait_mode == GwsWaitMode::None ? GwsStep{Status::Advanced, true} : GwsStep{};
    if (!state.m0_defined ||
        (wait_mode != GwsWaitMode::None &&
         (waiter[4] != static_cast<Word>(eligible) ||
          waiter[5] != static_cast<Word>(eligible >> 32))))
        return {Status::UndefinedInput, false};
    const Word relative = GwsRelativeResource(state.m0, Word(inst.imm & 63u));
    if (relative >= storage[2])
        return {Status::MemoryFault, false};
    const Word rid = storage[4] + relative;
    auto resource = storage.subspan(GwsResourceBase + rid * GwsResourceWords, GwsResourceWords);
    auto mode = static_cast<GwsResourceMode>(resource[0]);
    Word& counter = resource[1];
    Word& epoch = resource[2];
    Word& outstanding = resource[3];
    Word& head = resource[4];
    Word& tail = resource[5];
    const Word max_waiters = storage[0] * wave_count;
    if (mode > GwsResourceMode::Barrier || counter > GwsMaxCounter ||
        outstanding > max_waiters || head > tail ||
        (mode == GwsResourceMode::Semaphore &&
         (tail - head != outstanding || (epoch && (counter != 1 || epoch > storage[0] || wave_count != 1)))))
        return {};
    Word producer = 0;
    const auto consume_token = [&] {
        if (counter == 1)
            producer = epoch;
        epoch = 0;
        --counter;
    };
    const auto retire = [&] {
        GwsStep step{Status::Advanced, true};
        step.semaphore_producer = producer;
        return step;
    };
    const auto block = [] { return GwsStep{Status::Advanced, false}; };
    if (wait_mode != GwsWaitMode::None) {
        if (waiter[1] != rid || !outstanding)
            return {};
        if (wait_mode == GwsWaitMode::Barrier || wait_mode == GwsWaitMode::DrainedBarrier) {
            if (fn != GwsFunction::Barrier || mode != GwsResourceMode::Barrier ||
                drains_gds != (wait_mode == GwsWaitMode::DrainedBarrier) || waiter[2] > epoch)
                return {};
            if (waiter[2] == epoch)
                return block();
            --outstanding;
        } else {
            if (fn != GwsFunction::Acquire || mode != GwsResourceMode::Semaphore ||
                waiter[2] < head || waiter[2] >= tail)
                return {};
            if (!counter || waiter[2] != head)
                return block();
            consume_token();
            ++head;
            --outstanding;
            if (!outstanding)
                head = tail = 0;
        }
        std::ranges::fill(waiter, 0u);
        return retire();
    }
    Word value = 0;
    if (GwsHasValue(fn)) {
        const auto lane = static_cast<Word>(std::countr_zero(eligible));
        if (!(state.vector_defined[inst.a] & LaneBit(lane)))
            return {Status::UndefinedInput, false};
        value = state.vgpr[inst.a][lane];
        // Do not truncate a counter until the PS4 counter width is known.
        if (value > GwsMaxCounter)
            return {Status::UndefinedInput, false};
    }
    if (fn == GwsFunction::Init) {
        if (outstanding)
            return {Status::BarrierMismatch, false};
        resource[0] = Word(GwsResourceMode::Neutral);
        counter = value;
        epoch = head = tail = 0;
        return retire();
    }
    if (mode == GwsResourceMode::Uninitialized)
        return {Status::UndefinedInput, false};
    if (fn == GwsFunction::Barrier) {
        if (mode != GwsResourceMode::Neutral && mode != GwsResourceMode::Barrier)
            return {Status::BarrierMismatch, false};
        if (counter == 0) {
            if (epoch == std::numeric_limits<Word>::max())
                return {};
            // All other waves must be stopped at this same resource and
            // generation with a valid drain certificate. A short barrier,
            // a semaphore, or a peer already executing a later phase
            // cannot clear dispatch ownership.
            const bool full_dispatch = drains_gds && outstanding == max_waiters - 1 &&
                GwsAllPeersDrained(storage, group * wave_count + wave, rid, epoch);
            resource[0] = Word(GwsResourceMode::Barrier);
            const Word released_epoch = epoch++;
            counter = value;
            return {Status::Advanced, true, full_dispatch, drains_gds, rid, released_epoch};
        }
        if (outstanding >= max_waiters || state.pc > std::numeric_limits<Word>::max())
            return {};
        resource[0] = Word(GwsResourceMode::Barrier);
        --counter;
        ++outstanding;
        waiter[0] = Word(drains_gds ? GwsWaitMode::DrainedBarrier : GwsWaitMode::Barrier);
        waiter[1] = rid;
        waiter[2] = epoch;
        waiter[3] = static_cast<Word>(state.pc);
        waiter[4] = static_cast<Word>(eligible);
        waiter[5] = static_cast<Word>(eligible >> 32);
        return block();
    }
    if (mode != GwsResourceMode::Neutral && mode != GwsResourceMode::Semaphore)
        return {Status::BarrierMismatch, false};
    switch (fn) {
    case GwsFunction::Signal:
    case GwsFunction::BulkSignal: {
        const Word amount = fn == GwsFunction::Signal ? 1u : value;
        if (amount > GwsMaxCounter - counter)
            return {Status::UndefinedInput, false};
        epoch = drains_gds && !counter && amount == 1 && wave_count == 1 ? group + 1 : 0;
        counter += amount;
        break;
    }
    case GwsFunction::ReleaseAll:
        if (outstanding > GwsMaxCounter)
            return {};
        if (outstanding)
            counter = outstanding;
        epoch = 0;
        break;
    case GwsFunction::Acquire:
        if (counter && !outstanding) {
            consume_token();
            break;
        }
        if (outstanding >= max_waiters || tail == std::numeric_limits<Word>::max() ||
            state.pc > std::numeric_limits<Word>::max())
            return {};
        resource[0] = Word(GwsResourceMode::Semaphore);
        waiter[0] = Word(GwsWaitMode::Semaphore);
        waiter[1] = rid;
        waiter[2] = tail++;
        waiter[3] = static_cast<Word>(state.pc);
        waiter[4] = static_cast<Word>(eligible);
        waiter[5] = static_cast<Word>(eligible >> 32);
        ++outstanding;
        return block();
    default:
        return {};
    }
    resource[0] = Word(GwsResourceMode::Semaphore);
    return retire();
}

inline bool GwsQuiescent(std::span<const Word> storage) {
    if (!GwsStorageHeaderValid(storage) ||
        storage.size() != GwsStorageWords(storage[0], storage[1]))
        return false;
    for (Word rid = 0; rid < GwsMaxResources; ++rid)
        if (storage[GwsResourceBase + rid * GwsResourceWords + 3])
            return false;
    for (Word i = GwsWaitBase; i < GwsMembersBase(storage[0], storage[1]); i += GwsWaitWords)
        if (storage[i])
            return false;
    return true;
}

inline bool ImportGwsPersistentState(std::span<const Word> state,
                                     std::span<Word> storage) {
    if (state.size() != GwsPersistentStateWords || !GwsStorageHeaderValid(storage) ||
        storage.size() != GwsStorageWords(storage[0], storage[1]))
        return false;
    for (Word rid = 0; rid < GwsMaxResources; ++rid) {
        const Word mode = state[rid * 2];
        const Word counter = state[rid * 2 + 1];
        if (mode > Word(GwsResourceMode::Semaphore) || counter > GwsMaxCounter ||
            (mode == Word(GwsResourceMode::Uninitialized) && counter))
            return false;
    }
    const Word first = storage[4];
    const Word end = first + storage[2];
    if (end > GwsMaxResources)
        return false;
    for (Word rid = first; rid < end; ++rid) {
        const Word source = rid * 2;
        const Word target = GwsResourceBase + rid * GwsResourceWords;
        storage[target] = state[source];
        storage[target + 1] = state[source + 1];
        std::ranges::fill(storage.subspan(target + 2, GwsResourceWords - 2), 0u);
    }
    return true;
}

inline bool ExportGwsPersistentState(std::span<const Word> storage,
                                     std::span<Word> state) {
    if (state.size() != GwsPersistentStateWords || !GwsQuiescent(storage))
        return false;
    const Word first = storage[4];
    const Word end = first + storage[2];
    if (end > GwsMaxResources)
        return false;
    for (Word rid = first; rid < end; ++rid) {
        const Word source = GwsResourceBase + rid * GwsResourceWords;
        const Word target = rid * 2;
        const Word mode = storage[source];
        const Word counter = storage[source + 1];
        if (mode > Word(GwsResourceMode::Barrier) || counter > GwsMaxCounter ||
            (mode == Word(GwsResourceMode::Uninitialized) && counter))
            return false;
        if (mode == Word(GwsResourceMode::Barrier)) {
            state[target] = Word(GwsResourceMode::Uninitialized);
            state[target + 1] = 0;
        } else {
            state[target] = mode;
            state[target + 1] = counter;
        }
    }
    return true;
}

} // namespace Shader::Virtual
