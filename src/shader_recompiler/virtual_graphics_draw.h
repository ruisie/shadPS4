// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <ranges>
#include <unordered_map>
#include <map>
#include <cstdint>
#include <limits>
#include <optional>
#include "shader_recompiler/virtual_image_layout.h"
#include "shader_recompiler/virtual_resource_prologue.h"
#include "shader_recompiler/virtual_workgroup_executor.h"
#include "shader_recompiler/fragment_clip_replay.h"
#include "shader_recompiler/fragment_eqaa.h"
#include "shader_recompiler/tessellation_geometry.h"

namespace Shader::Replay {

// Candidate graphics orchestration. Shader memory effects are captured in
// private storage and committed only after successful draw evaluation.
// Actual PS4 topology and cross-stage ordering remain proof gates.
enum class DrawStatus {
    Success,
    InvalidInput,
    UnsupportedStage,
    UnverifiedTopology,
    CapacityExceeded,
    ShaderFailed,
    RasterFailed,
    MergeFailed,
};
// Resource types that can participate in the same private coherence domain.
// Nonlinear image views, scalar captures and indirect/index control reads
// must not alias mutable linear buffer storage.
enum class DrawAccessKind { Isolated, LinearBuffer, ExactImage };

class DrawResourceAccesses {
public:
    struct ImageView {
        std::uint64_t backing{};
        Word mips{};
        Word layers{};
        Virtual::ImageSubresourceRange range{};
        bool coherent_raw{};

        bool Valid() const {
            return backing && range.Valid(mips, layers);
        }
        bool operator==(const ImageView& other) const {
            return backing == other.backing && mips == other.mips && layers == other.layers &&
                   range.base_mip == other.range.base_mip &&
                   range.mip_count == other.range.mip_count &&
                   range.base_layer == other.range.base_layer &&
                   range.layer_count == other.range.layer_count &&
                   coherent_raw == other.coherent_raw;
        }
    };

    bool Register(Word context, std::uint64_t address, std::uint64_t bytes, bool writes,
                  DrawAccessKind kind = DrawAccessKind::Isolated,
                  std::uint64_t identity = 0, std::optional<ImageView> view = std::nullopt) {
        if (!bytes || bytes > std::numeric_limits<std::uint64_t>::max() - address ||
            (kind == DrawAccessKind::ExactImage && !identity) ||
            (kind != DrawAccessKind::ExactImage && identity) ||
            (kind == DrawAccessKind::LinearBuffer && ((address | bytes) & 3u)) ||
            (view && (kind != DrawAccessKind::ExactImage || !view->Valid())))
            return false;
        const auto end = address + bytes;
        for (const auto& prior : ranges) {
            // An image identity is a single view, never a mutable alias
            // that merely happens to have the same descriptor hash.
            if (kind == DrawAccessKind::ExactImage && prior.kind == kind &&
                identity == prior.identity &&
                (address != prior.address || end != prior.end || view != prior.view))
                return false;
            if (view && prior.view && view->backing == prior.view->backing &&
                (address != prior.address || end != prior.end ||
                 view->mips != prior.view->mips || view->layers != prior.view->layers))
                return false;
            if (!(writes || prior.writes) || address >= prior.end || prior.address >= end)
                continue;
            if (prior.context == context && kind == prior.kind &&
                kind != DrawAccessKind::ExactImage)
                continue;
            if (kind == DrawAccessKind::LinearBuffer && prior.kind == kind)
                continue;
            if (kind == DrawAccessKind::ExactImage && prior.kind == kind) {
                if (identity == prior.identity)
                    continue;
                if (view && prior.view && view->backing == prior.view->backing) {
                    if (view->range.CanSnapshotSeparately(prior.view->range, view->mips,
                                                          view->layers, writes, prior.writes))
                        continue;
                    // Raw aliases within one stage use instruction-level
                    // propagation; aliases across stages use publication.
                    if (view->coherent_raw && prior.view->coherent_raw)
                        continue;
                }
            }
            return false;
        }
        // Coalesce duplicate accesses but retain stage and permission identity.
        for (const auto& prior : ranges) {
            if (prior.context == context && prior.writes == writes && prior.kind == kind &&
                prior.identity == identity && prior.view == view &&
                prior.address <= address && end <= prior.end)
                return true;
        }
        ranges.push_back({context, address, end, writes, kind, identity, view});
        return true;
    }

private:
    struct Range {
        Word context;
        std::uint64_t address;
        std::uint64_t end;
        bool writes;
        DrawAccessKind kind;
        std::uint64_t identity;
        std::optional<ImageView> view;
    };
    std::vector<Range> ranges;
};

// Host spans may share storage within a stage. Check that a shared host
// interval is never interpreted as two different guest resources.
inline bool DrawHostOverlap(std::span<const Word> a, std::span<const Word> b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.data());
    const auto y = reinterpret_cast<std::uintptr_t>(b.data());
    return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

// Ownership of historical accesses within a synchronized replay. A group
// cohort is kept distinct from globally shared/unknown history; a local
// fence may order its own cohort without discarding other groups' history.
struct DrawAccessOwner {
    static constexpr Word SharedGroup = 1u << 31;
    static constexpr Word FencedGroup = 1u << 30;
    static constexpr Word Flags = SharedGroup | FencedGroup;

    static Word Group(Word owner) {
        if (!owner)
            return 0;
        if (owner & Flags)
            return owner & ~Flags;
        return (owner - 1) / Virtual::GwsMaxWaves + 1;
    }

    static bool OrderedFor(Word prior, Word next) {
        return next && (prior == next ||
            ((prior & Flags) == FencedGroup && Group(prior) == Group(next)));
    }

    static Word Merge(Word prior, Word next) {
        if (prior == next)
            return prior;
        if (!prior || !next || Group(prior) != Group(next))
            return 0;
        if ((prior & Flags) == FencedGroup)
            return next;
        return SharedGroup | Group(next);
    }

    static Word Fence(Word owner, Word group) {
        return owner && Group(owner) == group ? FencedGroup | group : owner;
    }
};

// A draw-private coherence domain for stage-local ABI snapshots. All
// snapshots are registered before execution and remain address-stable.
// Propagation is by physical guest word interval, not descriptor identity,
// so different SGPR slots, strides and partially overlapping views work.
// The domain never touches guest memory or the Vulkan cache.
class DrawBufferCoherence {
public:
    using Address = std::uint64_t;
    struct Mapping {
        Address address;
        std::span<Word> words;
        bool writable;
    };

    static bool ValidInterval(Address address, std::size_t count) {
        return count && !(address % sizeof(Word)) &&
               count <= (std::numeric_limits<Address>::max() - address) / sizeof(Word);
    }
    static Address End(const Mapping& m) {
        return m.address + m.words.size_bytes();
    }

    bool Register(Address address, std::span<Word> words, bool writable) {
        if (sealed || !ValidInterval(address, words.size()))
            return false;
        const Mapping next{address, words, writable};
        for (const auto& prior : mappings) {
            if (DrawHostOverlap(prior.words, words)) {
                const auto p = reinterpret_cast<std::uintptr_t>(prior.words.data());
                const auto n = reinterpret_cast<std::uintptr_t>(words.data());
                if (p <= n ? (prior.address > address || address - prior.address != n - p)
                           : (address > prior.address || prior.address - address != p - n))
                    return false;
            }
            if (prior.address == address && prior.words.data() == words.data() &&
                prior.words.size() == words.size() && prior.writable == writable)
                return true;
            const auto begin = std::max(address, prior.address);
            const auto end = std::min(End(next), End(prior));
            if (begin < end) {
                const auto count = (end - begin) / sizeof(Word);
                const auto a = words.subspan((begin - address) / sizeof(Word), count);
                const auto b = prior.words.subspan((begin - prior.address) / sizeof(Word), count);
                if (!std::ranges::equal(a, b))
                    return false;
            }
        }
        mappings.push_back(next);
        return true;
    }

    void Seal() { sealed = true; }

    bool HasWritableAlias(Address address, std::size_t count) const {
        if (!ValidInterval(address, count))
            return false;
        const auto end = address + count * sizeof(Word);
        return std::ranges::any_of(mappings, [&](const auto& m) {
            return m.writable && address < End(m) && m.address < end;
        });
    }

    bool CanPublish(Address address, std::span<const Word> local) const {
        if (!sealed || !ValidInterval(address, local.size()))
            return false;
        return std::ranges::any_of(mappings, [&](const auto& m) {
            if (!m.writable || address < m.address ||
                address + local.size_bytes() > End(m))
                return false;
            return m.words.data() + (address - m.address) / sizeof(Word) == local.data();
        });
    }

    // Only a previously registered writable mapping may publish. Validation
    // is done before any destination changes; a distinct source scratch
    // copy is supplied by the caller so no overlapping copy is required.
    void Publish(Address address, std::span<const Word> values) const {
        const auto end = address + values.size_bytes();
        for (const auto& m : mappings) {
            const auto begin = std::max(address, m.address);
            const auto limit = std::min(end, End(m));
            if (begin >= limit)
                continue;
            const auto count = (limit - begin) / sizeof(Word);
            const auto from = values.subspan((begin - address) / sizeof(Word), count);
            auto to = m.words.subspan((begin - m.address) / sizeof(Word), count);
            if (from.data() != to.data())
                std::ranges::copy(from, to.begin());
        }
    }

    // Pack four independent byte access classes into each physical dword.
    // The snapshot/writeback unit remains a dword, but disjoint byte
    // stores do not depend on invocation ordering. Atomic certificates
    // must name an entire naturally aligned operand, never a subrange.
    static constexpr Word AccessBits = 5;
    static constexpr Word AccessMask = (1u << AccessBits) - 1;
    static_assert(Virtual::DrawTraceMaxClass <= AccessMask);

    using AccessHistory = std::unordered_map<Address, Word>;

    static constexpr Word ByteAccess(Word packed, Word byte) {
        return (packed >> (byte * AccessBits)) & AccessMask;
    }

    static constexpr Word MergeAccess(Word prior, Word next) {
        if (!prior || prior == next)
            return next;
        if (!next)
            return prior;
        return Virtual::DrawTraceExclusive;
    }

    static constexpr Word MergeWord(Word prior, Word next) {
        Word result = 0;
        for (Word byte = 0; byte < 4; ++byte)
            result |= MergeAccess(ByteAccess(prior, byte), ByteAccess(next, byte)) <<
                      (byte * AccessBits);
        return result;
    }

    static constexpr bool Compatible(Word prior, Word next) {
        for (Word byte = 0; byte < 4; ++byte) {
            const Word a = ByteAccess(prior, byte), b = ByteAccess(next, byte);
            if (a && b && (a != b || a == Virtual::DrawTraceExclusive))
                return false;
        }
        return true;
    }

    // A nonzero group identifies a resumable logical wave.
    // Group zero preserves the original independent-invocation contract.
    std::optional<AccessHistory> PrepareTrace(std::span<const Word> trace,
                                               Word group = 0) const {
        using namespace Virtual;
        if (!sealed || trace.size() != DrawTraceWords || trace[0] > DrawTraceCapacity)
            return std::nullopt;
        AccessHistory local;
        for (Word i = 0; i < trace[0]; ++i) {
            const Word at = 1 + i * DrawTraceRecordWords;
            if (IsDrawTraceImage(trace[at + 1]))
                continue;
            const Address address = trace[at] | (Address{trace[at + 1]} << 32);
            const Word bytes = trace[at + 2], access = trace[at + 3];
            if (!bytes || bytes > 64 || !access || access > DrawTraceMaxClass ||
                address >= BufferAddressLimit || bytes > BufferAddressLimit - address)
                return std::nullopt;
            if (access > DrawTraceExclusive && access != DrawTraceStore) {
                const Word atomic_bytes = access > DrawTraceExclusive + 8 ? 8u : 4u;
                if (bytes != atomic_bytes || address % atomic_bytes)
                    return std::nullopt;
            }
            const Address first = address & ~Address{3};
            const Address limit = address + bytes;
            const Address end = (limit + 3) & ~Address{3};
            if (!HasWritableAlias(first, (end - first) / sizeof(Word)))
                continue;
            for (Address word = first; word < end; word += sizeof(Word)) {
                if (!HasWritableAlias(word, 1))
                    continue;
                Word packed = 0;
                for (Word byte = 0; byte < 4; ++byte)
                    if (word + byte >= address && word + byte < limit)
                        packed |= access << (byte * AccessBits);
                auto [entry, inserted] = local.try_emplace(word, packed);
                if (!inserted)
                    entry->second = MergeWord(entry->second, packed);
            }
        }
        for (const auto& [word, access] : local) {
            const auto previous = access_history.find(word);
            if (previous == access_history.end())
                continue;
            for (Word byte = 0; byte < 4; ++byte) {
                const Word a = ByteAccess(previous->second, byte);
                const Word b = ByteAccess(access, byte);
                if (a && b && !OwnedBy(word, byte, group) &&
                    (a != b || a == Virtual::DrawTraceExclusive))
                    return std::nullopt;
            }
        }
        return local;
    }

    void CommitTrace(const AccessHistory& local, Word group = 0) const {
        for (const auto& [word, access] : local) {
            auto [entry, inserted] = access_history.try_emplace(word, 0);
            if (group || access_owners.contains(word)) {
                auto& owners = access_owners[word];
                for (Word byte = 0; byte < 4; ++byte) {
                    if (!ByteAccess(access, byte))
                        continue;
                    // Once distinct participants have touched a byte,
                    // ownership stays shared until a certified reset.
                    if (!ByteAccess(entry->second, byte))
                        owners[byte] = group;
                    else
                        owners[byte] = DrawAccessOwner::Merge(owners[byte], group);
                }
            }
            entry->second = MergeWord(entry->second, access);
        }
    }

    // Verify the claimed write footprint against the actual private
    // snapshot delta before any history or peer snapshot is updated.
    bool CoversChanges(Address address, std::span<const Word> before,
                       std::span<const Word> after, const AccessHistory& local,
                       Word group = 0) const {
        if (before.size() != after.size() || !CanPublish(address, before))
            return false;
        for (std::size_t i = 0; i < before.size(); ++i) {
            const Word changed = before[i] ^ after[i];
            if (!changed)
                continue;
            const auto found = local.find(address + i * sizeof(Word));
            if (found == local.end())
                return false;
            const auto prior = access_history.find(address + i * sizeof(Word));
            for (Word byte = 0; byte < 4; ++byte) {
                if (!(changed & (255u << (byte * 8))))
                    continue;
                const Word next = ByteAccess(found->second, byte);
                if (next <= Virtual::DrawTraceRead)
                    return false;
                // Equal final bytes are the only admitted overlapping
                // pure stores. Any read/atomic in either invocation is
                // classified exclusive or incompatible before this check.
                if (next == Virtual::DrawTraceStore && prior != access_history.end() &&
                    ByteAccess(prior->second, byte) == Virtual::DrawTraceStore &&
                    !OwnedBy(address + i * sizeof(Word), byte, group))
                    return false;
            }
        }
        return true;
    }

    // A full certified fence orders every preceding participant.
    // Preserve mappings and payload; only the unordered access epoch ends.
    void ResetAccessHistory() const {
        access_history.clear();
        access_owners.clear();
    }

    // A one-token release/acquire may order an exclusively owned byte.
    // Shared or unknown ownership is never narrowed to a single wave.
    void TransferAccessOwner(Word producer, Word consumer) const {
        if (!producer || !consumer || producer == consumer)
            return;
        for (auto& [address, owners] : access_owners)
            for (auto& owner : owners)
                if (owner == producer)
                    owner = consumer;
    }

    void FenceAccessGroup(Word group) const {
        for (auto& entry : access_owners)
            for (auto& owner : entry.second)
                owner = DrawAccessOwner::Fence(owner, group);
    }

    struct WritebackSlice {
        Address address{};
        std::span<const Word> words;
    };

    // Produce a non-overlapping set of physical writeback slices. Read-only
    // aliases never enlarge this union. Every source slice is stable until
    // the owner finishes uploading the draw; no extra copy is necessary.
    // The consistency check is deliberately repeated after execution.
    std::optional<std::vector<WritebackSlice>> PlanWriteback() const {
        if (!sealed)
            return std::nullopt;
        std::vector<const Mapping*> writers;
        for (const auto& mapping : mappings) {
            if (mapping.writable)
                writers.push_back(&mapping);
        }
        std::ranges::sort(writers, [](const Mapping* a, const Mapping* b) {
            if (a->address != b->address)
                return a->address < b->address;
            return End(*a) > End(*b);
        });
        std::vector<WritebackSlice> slices;
        Address covered = 0;
        for (const auto* writer : writers) {
            const Address end = End(*writer);
            // Verify all overlapping words, including fully contained
            // aliases. No draw is committed if a peer missed propagation.
            for (const auto& prior : slices) {
                const Address begin = std::max(prior.address, writer->address);
                const Address limit = std::min(prior.address + prior.words.size_bytes(), end);
                if (begin >= limit)
                    continue;
                const auto n = (limit - begin) / sizeof(Word);
                if (!std::ranges::equal(
                        prior.words.subspan((begin - prior.address) / sizeof(Word), n),
                        writer->words.subspan((begin - writer->address) / sizeof(Word), n)))
                    return std::nullopt;
            }
            if (end <= covered)
                continue;
            const Address start = std::max(covered, writer->address);
            const auto payload = writer->words.subspan((start - writer->address) / sizeof(Word));
            slices.push_back({start, payload});
            covered = end;
        }
        return slices;
    }

    std::size_t MappingCount() const { return mappings.size(); }

private:
    std::vector<Mapping> mappings;
    bool OwnedBy(Address word, Word byte, Word group) const {
        if (!group)
            return false;
        const auto owner = access_owners.find(word);
        return owner != access_owners.end() &&
               DrawAccessOwner::OrderedFor(owner->second[byte], group);
    }
    mutable AccessHistory access_history;
    mutable std::unordered_map<Address, std::array<Word, 4>> access_owners;
    bool sealed{};
};

// Exact-layout resources cannot be joined by byte address: image tiling
// and GDS have different address spaces and canonical snapshot layouts.
// Match the complete descriptor and require identical initial contents.
class DrawExactCoherence {
public:
    enum class Kind { Image, Gds };
    using ImageView = DrawResourceAccesses::ImageView;
    using FlatSnapshot = Virtual::FlatImageSnapshot;
    struct Key {
        Kind kind;
        std::array<Word, 8> descriptor{};
        bool operator==(const Key&) const = default;
    };
    static Key Image(const Gpu::RawBinding& low, const Gpu::RawBinding& high) {
        Key key{Kind::Image};
        std::ranges::copy(low.descriptor, key.descriptor.begin());
        std::ranges::copy(high.descriptor, key.descriptor.begin() + 4);
        return key;
    }
    static Key Gds() { return {Kind::Gds}; }

    bool Register(Key key, std::span<Word> words, bool writable, Word header,
                  std::optional<ImageView> view = std::nullopt) {
        if (sealed || words.empty() || header >= words.size() ||
            (key.kind == Kind::Gds && (header || view)) ||
            (key.kind == Kind::Image && header != 2 && header != 4))
            return false;
        std::optional<FlatSnapshot> flat;
        if (view) {
            if (!view->Valid() || !view->coherent_raw)
                return false;
            flat = FlatSnapshot::Describe(view->range, view->mips, view->layers, words);
            if (!flat || flat->layout.HeaderWords() != header)
                return false;
        }
        for (const auto& prior : mappings) {
            if (DrawHostOverlap(prior.words, words) &&
                (prior.key != key || prior.words.data() != words.data() ||
                 prior.words.size() != words.size()))
                return false;
            if (prior.key == key) {
                if (prior.header != header || prior.view != view ||
                    !std::ranges::equal(prior.words, words))
                    return false;
                if (prior.words.data() == words.data() && prior.writable == writable)
                    return true;
                continue;
            }
            if (!view || !prior.view || view->backing != prior.view->backing)
                continue;
            if (view->mips != prior.view->mips || view->layers != prior.view->layers)
                return false;
            // Compare all shared texels before admitting the new mapping.
            // A stale cache read must not be silently reconciled by a write.
            const auto transfer = Virtual::CoherentImageTransfer::Describe(
                key.descriptor[1], prior.key.descriptor[1]);
            if (!transfer || !flat->VisitOverlap(*prior.flat, [&](auto a, auto b) {
                    return transfer->Equal(words.subspan(a.first, a.count),
                                           prior.words.subspan(b.first, b.count));
                }))
                return false;
        }
        mappings.push_back({key, words, writable, header, view, flat});
        return true;
    }

    void Seal() {
        image_history.resize(mappings.size());
        sealed = true;
    }

    // Map each trace record onto writable physical views. Ordinary image
    // records cover whole texels; the admitted channel-store encoding names
    // canonical words only when the view has no physical aliases.
    struct ImageAccess {
        std::size_t mapping{};
        Word first{}, end{};
        Word access{};
    };
    using ImageAccesses = std::vector<ImageAccess>;

    std::optional<ImageAccesses> PrepareImageTrace(
        std::span<const Word> trace, std::span<const Gpu::RawBinding> bindings,
        std::span<const Word> storage, Word group = 0) const {
        using namespace Virtual;
        if (!sealed || trace.size() != DrawTraceWords || trace[0] > DrawTraceCapacity)
            return std::nullopt;
        ImageAccesses local;
        for (Word record = 0; record < trace[0]; ++record) {
            const Word at = 1 + record * DrawTraceRecordWords;
            if (!IsDrawTraceImage(trace[at + 1]))
                continue;
            const Word index = trace[at], offset = trace[at + 2];
            const Word recorded_access = trace[at + 3];
            const bool channel_store = IsDrawTraceImageChannelStore(recorded_access);
            const Word access = channel_store ? DrawTraceStore : recorded_access;
            const Word channel_mask = channel_store ?
                DrawTraceImageChannelStoreMask(recorded_access) : 0u;
            if (index >= bindings.size() || bindings.size() - index < 2 ||
                !access || (!channel_store && access > DrawTraceExclusive + 8 &&
                            access != DrawTraceStore))
                return std::nullopt;
            const auto& low = bindings[index];
            const auto& high = bindings[index + 1];
            const bool writes = access != DrawTraceRead;
            const bool whole = offset == DrawTraceWholeImage;
            const Word texels = 1 + (trace[at + 1] & DrawTraceImageRunMask);
            if ((whole || writes) && texels != 1)
                return std::nullopt;
            if (channel_store && (whole || access != DrawTraceStore || texels != 1))
                return std::nullopt;
            if ((low.kind != ResourceKind::ImageLow && low.kind != ResourceKind::ImageWriteLow) ||
                (writes && (whole || low.kind != ResourceKind::ImageWriteLow)) ||
                low.first > storage.size() || low.count > storage.size() - low.first ||
                low.first != high.first || low.count != high.count)
                return std::nullopt;
            const auto key = Image(low, high);
            std::optional<Word> component_mask;
            if (channel_store) {
                const auto codec = CoherentImageCodec::Decode(key.descriptor[1]);
                if (!writes || low.image_alias || !codec ||
                    !FlatImageSnapshot::IdentityPhysicalSelection(key.descriptor[1],
                                                                  key.descriptor[3]) ||
                    FlatImageSnapshot::CoherentComponents(key.descriptor[1]) !=
                        codec->codec.format.components ||
                    (channel_mask >> codec->codec.format.components) ||
                    channel_mask == ((1u << codec->codec.format.components) - 1u))
                    return std::nullopt;
                component_mask = channel_mask;
            }
            if (access > DrawTraceExclusive && access != DrawTraceStore &&
                !DrawImageAtomicField(key.descriptor[1], key.descriptor[3]))
                return std::nullopt;
            const auto source = std::ranges::find_if(mappings, [&](const auto& m) {
                return m.key == key && m.words.data() == storage.data() + low.first &&
                       m.words.size() == low.count && (!writes || m.writable);
            });
            // The adapter registers all raw image aliases. Converted
            // read-only samples are isolated from writers at capture.
            if (source == mappings.end()) {
                if (low.kind == ResourceKind::ImageWriteLow)
                    return std::nullopt;
                continue;
            }
            if (writes && !source->writable)
                return std::nullopt;
            if (component_mask && source->view)
                return std::nullopt;
            const Word first = whole ? source->header : offset;
            const Mask limit = whole ? low.count : Mask{offset} + Mask{texels} * 4;
            if (first < source->header || first > low.count || limit < first ||
                limit > low.count || (first - source->header) % 4)
                return std::nullopt;
            const Word end = static_cast<Word>(limit);
            for (std::size_t i = 0; i < mappings.size(); ++i) {
                const auto& target = mappings[i];
                if (!target.writable || target.key.kind != Kind::Image)
                    continue;
                if (source->key == target.key) {
                    if (component_mask) {
                        for (Word channel = 0; channel < 4; ++channel)
                            if (*component_mask & (1u << channel))
                                local.push_back({i, offset + channel, offset + channel + 1,
                                                 access});
                    } else {
                        local.push_back({i, first, end, access});
                    }
                } else if (source->view && target.view &&
                           source->view->backing == target.view->backing) {
                    if (component_mask)
                        return std::nullopt;
                    if (!source->flat->VisitOverlap(*target.flat, [&](auto a, auto b) {
                            const Word begin = std::max(first, a.first);
                            const Word limit = std::min(end, a.first + a.count);
                            if (begin < limit) {
                                // A reduction certificate describes the source
                                // operation on the complete physical R32 texel,
                                // not the target view's component representation.
                                // Registered raw overlaps preserve these bits.
                                // A packed view cannot issue a certified atomic
                                // itself (checked above), but projecting the R32
                                // operation through it must not turn two commuting
                                // R32 operations into a false ordering conflict.
                                local.push_back({i, b.first + begin - a.first,
                                                 b.first + limit - a.first, access});
                            }
                            return true;
                        }))
                        return std::nullopt;
                }
            }
        }
        // Check the entire invocation before publishing any resource.
        for (const auto& access : local) {
            const auto& intervals = image_history[access.mapping];
            auto it = intervals.lower_bound(access.first);
            if (it != intervals.begin())
                --it;
            for (; it != intervals.end() && it->first < access.end; ++it)
                if (it->second.end > access.first &&
                    !DrawAccessOwner::OrderedFor(it->second.owner, group) &&
                    (access.access == Virtual::DrawTraceExclusive || it->second.access != access.access))
                    return std::nullopt;
        }
        return local;
    }

    void CommitImageTrace(const ImageAccesses& local, Word group = 0) const {
        // Split at both endpoints before merging. A write to one texel
        // inside a sampled interval cannot poison the unrelated read
        // history on either side. Keep each interval half-open.
        for (const auto& access : local) {
            auto& intervals = image_history[access.mapping];
            const auto split = [&](Word point) {
                auto upper = intervals.upper_bound(point);
                if (upper == intervals.begin())
                    return;
                auto prior = std::prev(upper);
                if (prior->first == point || point >= prior->second.end)
                    return;
                const auto tail = prior->second;
                prior->second.end = point;
                intervals.emplace(point, tail);
            };
            split(access.first);
            split(access.end);
            Word cursor = access.first;
            auto it = intervals.lower_bound(cursor);
            while (cursor < access.end) {
                if (it == intervals.end() || it->first > cursor) {
                    const Word end = it == intervals.end() ? access.end :
                                     std::min(access.end, it->first);
                    intervals.emplace_hint(it, cursor, ImageInterval{end, access.access, group});
                    cursor = end;
                } else {
                    if (it->second.access != access.access)
                        it->second.access = Virtual::DrawTraceExclusive;
                    it->second.owner = DrawAccessOwner::Merge(it->second.owner, group);
                    cursor = it->second.end;
                    ++it;
                }
            }
            // Only coalesce equal classes, including both boundaries.
            it = intervals.lower_bound(access.first);
            if (it != intervals.begin())
                --it;
            while (it != intervals.end()) {
                auto next = std::next(it);
                if (next == intervals.end() || next->first > access.end)
                    break;
                if (it->second.end == next->first &&
                    it->second.access == next->second.access &&
                    it->second.owner == next->second.owner) {
                    it->second.end = next->second.end;
                    intervals.erase(next);
                } else {
                    it = next;
                }
            }
        }
    }

    // Image histories use canonical texel intervals. Validate every
    // unrecorded gap against the captured input. Alias projection has
    // already mapped writes onto every affected writable snapshot.
    bool CoversImageChanges(const Key& key, std::span<const Word> before,
                            std::span<const Word> after, const ImageAccesses& local,
                            Word group = 0) const {
        if (key.kind != Kind::Image || before.size() != after.size())
            return false;
        const auto source = std::ranges::find_if(mappings, [&](const auto& m) {
            return m.key == key && m.writable && m.words.data() == before.data() &&
                   m.words.size() == before.size();
        });
        if (source == mappings.end())
            return false;
        const auto index = static_cast<std::size_t>(source - mappings.begin());
        std::vector<std::pair<Word, Word>> writes;
        for (const auto& record : local) {
            if (record.mapping != index || record.access <= Virtual::DrawTraceRead)
                continue;
            writes.emplace_back(record.first, record.end);
            if (record.access != Virtual::DrawTraceStore)
                continue;
            // Raw aliases project a physical store to every writable view.
            // Require the same final canonical texel on all intersections
            // with earlier pure stores before publishing any snapshot.
            const auto& intervals = image_history[index];
            auto it = intervals.lower_bound(record.first);
            if (it != intervals.begin())
                --it;
            for (; it != intervals.end() && it->first < record.end; ++it) {
                const Word first = std::max(record.first, it->first);
                const Word end = std::min(record.end, it->second.end);
                if (first < end && it->second.access == Virtual::DrawTraceStore &&
                    !DrawAccessOwner::OrderedFor(it->second.owner, group) &&
                    !std::ranges::equal(before.subspan(first, end - first),
                                        after.subspan(first, end - first)))
                    return false;
            }
        }
        std::ranges::sort(writes);
        std::size_t cursor = 0;
        for (const auto& [first, end] : writes) {
            if (first > cursor &&
                !std::ranges::equal(before.subspan(cursor, first - cursor),
                                    after.subspan(cursor, first - cursor)))
                return false;
            cursor = std::max(cursor, std::size_t{end});
        }
        return std::ranges::equal(before.subspan(cursor), after.subspan(cursor));
    }

    void ResetAccessHistory() const {
        for (auto& intervals : image_history)
            intervals.clear();
    }

    void TransferAccessOwner(Word producer, Word consumer) const {
        if (!producer || !consumer || producer == consumer)
            return;
        for (auto& intervals : image_history)
            for (auto& [first, interval] : intervals)
                if (interval.owner == producer)
                    interval.owner = consumer;
    }

    void FenceAccessGroup(Word group) const {
        for (auto& intervals : image_history)
            for (auto& entry : intervals)
                entry.second.owner = DrawAccessOwner::Fence(entry.second.owner, group);
    }

    // A registered raw image may skip reads only when no writable view
    // of the same physical allocation overlaps its subresources.
    bool HasWritableImageAlias(const Key& key, std::span<const Word> words) const {
        const auto source = std::ranges::find_if(mappings, [&](const auto& m) {
            return m.key == key && m.words.data() == words.data() && m.words.size() == words.size();
        });
        // An absent mapping is not proof of immutability here. The adapter
        // separately certifies isolated converted read-only snapshots.
        if (!sealed || source == mappings.end() || key.kind != Kind::Image)
            return true;
        return std::ranges::any_of(mappings, [&](const auto& target) {
            return target.writable && (target.key == key ||
                (source->view && target.view && source->view->backing == target.view->backing &&
                 source->view->range.Overlaps(target.view->range)));
        });
    }

    // Every independently replayed graphics workgroup owns a distinct
    // access epoch. Scratch and canonical snapshots share this allocator.
    std::optional<Word> AllocateGdsGroup() const {
        if (!sealed || next_gds_group > Virtual::GdsDrawGroupMask)
            return std::nullopt;
        return next_gds_group++;
    }

    bool CanPublish(const Key& key, std::span<const Word> local, Word header) const {
        return sealed && std::ranges::any_of(mappings, [&](const auto& m) {
            return m.key == key && m.writable && m.header == header &&
                   m.words.data() == local.data() && m.words.size() == local.size();
        });
    }

    // Preflight every cross-format destination before any shared draw
    // storage or unrelated buffer output is changed.
    bool CanPublishPayload(const Key& key, std::span<const Word> payload, Word header) const {
        if (!sealed)
            return false;
        const auto source = std::ranges::find_if(mappings, [&](const auto& m) {
            return m.key == key && m.writable && m.header == header &&
                   m.words.size() - header == payload.size();
        });
        if (source == mappings.end())
            return false;
        for (const auto& m : mappings) {
            if (m.key == key || !source->view || !m.view ||
                source->view->backing != m.view->backing)
                continue;
            const auto transfer = Virtual::CoherentImageTransfer::Describe(
                source->key.descriptor[1], m.key.descriptor[1]);
            if (!transfer || !source->flat->VisitOverlap(*m.flat, [&](auto a, auto) {
                    return transfer->Valid(payload.subspan(a.first - header, a.count));
                }))
                return false;
        }
        return true;
    }

    void Publish(const Key& key, std::span<const Word> payload, Word header) const {
        // The caller validates the writable source and the immutable
        // headers before reaching publication. All source/target pairs
        // were checked when registering the domain.
        const auto source = std::ranges::find_if(mappings, [&](const auto& m) {
            return m.key == key && m.writable && m.header == header &&
                   m.words.size() - header == payload.size();
        });
        if (!sealed || source == mappings.end())
            return;
        for (const auto& m : mappings) {
            if (m.key == key) {
                auto target = m.words.subspan(header);
                if (target.data() != payload.data())
                    std::ranges::copy(payload, target.begin());
                continue;
            }
            if (!source->view || !m.view ||
                source->view->backing != m.view->backing)
                continue;
            const auto transfer = Virtual::CoherentImageTransfer::Describe(
                source->key.descriptor[1], m.key.descriptor[1]);
            (void)source->flat->VisitOverlap(*m.flat, [&](auto a, auto b) {
                const auto from = payload.subspan(a.first - header, a.count);
                auto to = m.words.subspan(b.first, b.count);
                transfer->CopyValidated(from, to);
                return true;
            });
        }
    }

private:
    struct Mapping {
        Key key;
        std::span<Word> words;
        bool writable;
        Word header;
        std::optional<ImageView> view;
        std::optional<FlatSnapshot> flat;
    };
    struct ImageInterval { Word end; Word access; Word owner{}; };
    std::vector<Mapping> mappings;
    mutable std::vector<std::map<Word, ImageInterval>> image_history;
    bool sealed{};
    mutable Word next_gds_group{1};
};

enum class Topology {
    TriangleList,
    TriangleStrip,
    TriangleFan,
    PointList,
    LineList,
    LineStrip,
    LineLoop,
    AdjacentLineList,
    AdjacentLineStrip,
    AdjacentTriangleList,
    AdjacentTriangleStrip,
    QuadList,
    QuadStrip,
};

constexpr Word PrimitiveCorners(Topology topology) {
    switch (topology) {
    case Topology::PointList: return 1;
    case Topology::LineList:
    case Topology::LineStrip:
    case Topology::LineLoop: return 2;
    case Topology::TriangleList:
    case Topology::TriangleStrip:
    case Topology::TriangleFan: return 3;
    case Topology::AdjacentLineList:
    case Topology::AdjacentLineStrip: return 4;
    case Topology::AdjacentTriangleList:
    case Topology::AdjacentTriangleStrip: return 6;
    case Topology::QuadList:
    case Topology::QuadStrip: return 4;
    }
    return 0;
}
struct DrawLimits {
    Word vertices = 65536;
    Word primitives = 65536;
    Word quads = 1048576;
    Word events = 4194304;
    Word samples = 4194304;
    Word instructions = 65536;
};
struct GeometryStreamOutput {
    // Index and lane identify the original primitive invocation. lane is the
    // lane within the private GS workgroup; primitive_index remains stable
    // across workgroup batching.
    std::size_t primitive_index{};
    Word primitive_ordinal{};
    Word lane{};
    Word stream{};
    Word emit_index{};
    bool cut{};
    // Raw exports in ring order, including POS, mapped special targets and
    // ordinary parameters. vertex carries the same data in stage semantics.
    std::vector<RawTarget> targets;
    VertexOutput vertex;
};
struct StreamOutRecord {
    Word stream{};
    std::vector<Word> components;
};

inline std::optional<std::vector<Word>> PackStreamOutTargets(
    std::span<const RawTarget> targets) {
    std::vector<RawTarget> ordered{targets.begin(), targets.end()};
    std::ranges::sort(ordered, {}, &RawTarget::target);
    std::vector<Word> packed;
    Word previous = std::numeric_limits<Word>::max();
    for (const auto& target : ordered) {
        if (target.target >= Virtual::ExportTargets || target.target == previous ||
            target.written & ~15u)
            return std::nullopt;
        previous = target.target;
        for (Word component = 0; component < 4; ++component)
            if (target.written & (1u << component))
                packed.push_back(target.values[component]);
    }
    return packed;
}

inline std::optional<StreamOutRecord> MakeStreamOutRecord(
    Word stream, std::span<const RawTarget> targets) {
    auto components = PackStreamOutTargets(targets);
    if (!components)
        return std::nullopt;
    return StreamOutRecord{stream, std::move(*components)};
}

inline std::optional<std::vector<Word>> PackVertexStreamOutTargets(
    const VertexOutput& vertex, const GraphicsOutputLayout& layout) {
    if (!layout.Valid() || (vertex.clip_distance_mask & ~0xffu) ||
        (vertex.cull_distance_mask & ~0xffu))
        return std::nullopt;
    std::vector<RawTarget> targets;
    targets.push_back({12, 15, vertex.position});
    const auto append_special = [&](GraphicsOutputVector semantic, Word mask,
                                    const std::array<Word, 4>& values) {
        if (!mask)
            return true;
        const auto target = layout.RawTarget(semantic);
        if (!target)
            return false;
        RawTarget* output = nullptr;
        const auto found = std::ranges::find(targets, *target, &RawTarget::target);
        if (found == targets.end()) {
            targets.push_back({*target, 0, {}});
            output = &targets.back();
        } else {
            output = &*found;
        }
        if (output->written & mask)
            return false;
        output->written |= mask;
        for (Word component = 0; component < 4; ++component)
            if (mask & (1u << component))
                output->values[component] = values[component];
        return true;
    };

    std::array<Word, 4> misc{};
    Word misc_mask = 0;
    if (vertex.has_point_size) {
        misc[0] = vertex.point_size;
        misc_mask |= 1u;
    }
    if (vertex.has_edge_flag) {
        misc[1] = vertex.edge_flag ? 1u : 0u;
        misc_mask |= 2u;
    }
    if (vertex.has_layer && vertex.has_vertex_kill_flag)
        return std::nullopt;
    if (vertex.has_layer || vertex.has_render_target_index) {
        const Word layer = vertex.has_layer ? vertex.layer : vertex.render_target_index;
        if (vertex.has_layer && vertex.has_render_target_index &&
            layer != vertex.render_target_index)
            return std::nullopt;
        misc[2] = layer;
        misc_mask |= 4u;
    } else if (vertex.has_vertex_kill_flag) {
        misc[2] = vertex.vertex_killed ? 1u : 0u;
        misc_mask |= 4u;
    }
    if (vertex.has_viewport_index) {
        misc[3] = vertex.viewport_index;
        misc_mask |= 8u;
    }
    if (!append_special(GraphicsOutputVector::Misc, misc_mask, misc))
        return std::nullopt;

    for (Word vector = 0; vector < 2; ++vector) {
        std::array<Word, 4> values{};
        Word mask = 0;
        const Word first = vector * 4;
        for (Word component = 0; component < 4; ++component) {
            const Word distance = first + component;
            const bool clip = vertex.clip_distance_mask & (1u << distance);
            const bool cull = vertex.cull_distance_mask & (1u << distance);
            if (clip && cull)
                return std::nullopt;
            if (clip || cull) {
                mask |= 1u << component;
                values[component] = clip ? vertex.clip_distances[distance]
                                         : vertex.cull_distances[distance];
            }
        }
        if (!append_special(vector == 0 ? GraphicsOutputVector::ClipCull0
                                        : GraphicsOutputVector::ClipCull1,
                            mask, values))
            return std::nullopt;
    }
    for (const auto& parameter : vertex.parameters) {
        if (parameter.target < 32 || parameter.target >= 64 || !parameter.written ||
            parameter.written & ~15u)
            return std::nullopt;
        targets.push_back(parameter);
    }
    return PackStreamOutTargets(targets);
}
struct VertexInvocation {
    Tessellation::PatchIdentity identity;
    Word vertex{}, instance{};
};
struct TriangleDrawPlan {
    DrawStatus status = DrawStatus::Success;
    std::vector<VertexInvocation> vertices;
    std::vector<Tessellation::ReplayPrimitive> primitives;
};
struct TriangleDrawInput {
    Topology topology = Topology::TriangleList;
    std::span<const Word> indices;
    Word vertex_count{};
    std::int64_t base_vertex{};
    Word instance_count = 1;
    Word base_instance{};
    std::optional<Word> restart;
    bool last_provoking{};
    Word draw{};
    bool strict = true;
};

struct IndirectDrawArguments {
    Word vertex_count;
    Word instance_count;
    Word first_index;
    Word base_vertex;
    Word base_instance;
};

constexpr std::optional<std::uint64_t> IndirectArgumentBytes(Word count, Word stride,
                                                             bool indexed) {
    const Word record_bytes = (indexed ? 5u : 4u) * sizeof(Word);
    if (stride < record_bytes || stride % sizeof(Word)) {
        return std::nullopt;
    }
    return count ? std::uint64_t{count - 1} * stride + record_bytes : 0;
}

inline std::optional<IndirectDrawArguments> DecodeIndirectDraw(std::span<const Word> words,
                                                               bool indexed) {
    if (words.size() != (indexed ? 5u : 4u))
        return std::nullopt;
    return indexed ? IndirectDrawArguments{words[0], words[1], words[2], words[3], words[4]}
                   : IndirectDrawArguments{words[0], words[1], 0, words[2], words[3]};
}

constexpr bool IndirectIndexRangeFits(const IndirectDrawArguments& args, Word max_indices) {
    return args.first_index <= max_indices && args.vertex_count <= max_indices - args.first_index;
}

inline void SetRelativeIndirectDrawIds(TriangleDrawInput& draw, const IndirectDrawArguments& args) {
    draw.vertex_count = args.vertex_count;
    draw.instance_count = args.instance_count;
    draw.base_vertex = 0;
    draw.base_instance = 0;
}

inline TriangleDrawPlan BuildTriangleDraw(const TriangleDrawInput& input, DrawLimits limits = {}) {
    if (input.strict)
        return {DrawStatus::UnverifiedTopology, {}, {}};
    const auto count = input.indices.empty() ? input.vertex_count : input.indices.size();
    if (count > std::numeric_limits<Word>::max() || !input.instance_count ||
        std::uint64_t{input.base_instance} + input.instance_count - 1 >
            std::numeric_limits<Word>::max() ||
        !PrimitiveCorners(input.topology) || (input.restart && input.indices.empty()))
        return {DrawStatus::InvalidInput, {}, {}};
    TriangleDrawPlan result;
    // Reject huge input streams before walking them, even if all vertices
    // are reused or the entire stream consists of restart markers.
    if (count && std::uint64_t{count} * input.instance_count >
                     std::uint64_t{limits.primitives} * 3 + limits.vertices)
        return {DrawStatus::CapacityExceeded, {}, {}};
    const Word corners = PrimitiveCorners(input.topology);
    const bool adjacent = input.topology == Topology::AdjacentLineList ||
                          input.topology == Topology::AdjacentLineStrip ||
                          input.topology == Topology::AdjacentTriangleList ||
                          input.topology == Topology::AdjacentTriangleStrip;
    const bool quad = input.topology == Topology::QuadList || input.topology == Topology::QuadStrip;
    for (Word instance = 0; instance < input.instance_count; ++instance) {
        const Word iid = input.base_instance + instance;
        Tessellation::PatchIdentity identity{input.draw, 0, iid, 0, 0, 0};
        std::unordered_map<Word, Word> slots;
        std::array<Word, Tessellation::ReplayPrimitive::MaxCorners> pending{};
        Word first_loop_slot = Tessellation::InvalidSlot;
        Word length = 0;
        Word parity = 0;
        for (Word index = 0; index < count; ++index) {
            const Word raw = input.indices.empty() ? index : input.indices[index];
            if (input.restart && raw == *input.restart) {
                if (input.topology == Topology::LineLoop &&
                    first_loop_slot != Tessellation::InvalidSlot && length == 1 &&
                    pending[0] != first_loop_slot) {
                    if (result.primitives.size() >= limits.primitives)
                        return {DrawStatus::CapacityExceeded, {}, {}};
                    const Word provoking = input.last_provoking ? 1u : 0u;
                    result.primitives.push_back(
                        {identity,
                         static_cast<Word>(result.primitives.size()),
                         2,
                         {pending[0], first_loop_slot, Tessellation::InvalidSlot},
                         {},
                         provoking});
                }
                length = parity = 0;
                first_loop_slot = Tessellation::InvalidSlot;
                continue;
            }
            if (input.base_vertex < -std::int64_t{raw} ||
                input.base_vertex > std::int64_t{std::numeric_limits<Word>::max()} - raw)
                return {DrawStatus::InvalidInput, {}, {}};
            const Word vertex = static_cast<Word>(std::int64_t{raw} + input.base_vertex);
            auto it = slots.find(vertex);
            if (it == slots.end()) {
                if (result.vertices.size() >= limits.vertices)
                    return {DrawStatus::CapacityExceeded, {}, {}};
                const Word slot = static_cast<Word>(result.vertices.size());
                result.vertices.push_back({identity, vertex, iid});
                it = slots.emplace(vertex, slot).first;
            }
            pending[length++] = it->second;
            if (first_loop_slot == Tessellation::InvalidSlot)
                first_loop_slot = it->second;
            if (length != corners)
                continue;
            if (result.primitives.size() >= limits.primitives)
                return {DrawStatus::CapacityExceeded, {}, {}};
            std::array<Word, 3> ordered{Tessellation::InvalidSlot,
                                        Tessellation::InvalidSlot,
                                        Tessellation::InvalidSlot};
            std::array<Word, 3> adjacency_slots{Tessellation::InvalidSlot,
                                                 Tessellation::InvalidSlot,
                                                 Tessellation::InvalidSlot};
            Word provoking = input.last_provoking ? std::min<Word>(corners - 1, 2) : 0;
            if (quad) {
                const auto emit_quad = [&](std::array<Word, 3> triangle, Word provoking_slot) {
                    if (result.primitives.size() >= limits.primitives)
                        return false;
                    result.primitives.push_back({identity,
                                                 static_cast<Word>(result.primitives.size()),
                                                 3,
                                                 triangle,
                                                 {},
                                                 provoking_slot});
                    return true;
                };
                const Word first_provoking = input.last_provoking ? 2u : 0u;
                const Word second_provoking = input.last_provoking ? 2u : 0u;
                if (!emit_quad({pending[0], pending[1], pending[2]}, first_provoking) ||
                    !emit_quad({pending[2], pending[1], pending[3]}, second_provoking))
                    return {DrawStatus::CapacityExceeded, {}, {}};
            } else if (!adjacent) {
                for (Word corner = 0; corner < corners; ++corner)
                    ordered[corner] = pending[corner];
                if (input.topology == Topology::TriangleStrip && (parity & 1)) {
                    std::swap(ordered[0], ordered[1]);
                    if (!input.last_provoking)
                        provoking = 1;
                }
            } else if (input.topology == Topology::AdjacentLineList ||
                       input.topology == Topology::AdjacentLineStrip) {
                ordered = {pending[1], pending[2], Tessellation::InvalidSlot};
                adjacency_slots = {pending[0], pending[3], Tessellation::InvalidSlot};
                if (input.last_provoking)
                    provoking = 1;
            } else {
                ordered = {pending[0], pending[2], pending[4]};
                adjacency_slots = {pending[1], pending[3], pending[5]};
                if (parity & 1) {
                    std::swap(ordered[0], ordered[2]);
                    if (!input.last_provoking)
                        provoking = 2;
                }
            }
            // Quads have already been split into two ordinary triangles
            // above.  Do not append the original four-corner primitive as
            // well: the fragment replay contract consumes only triangles
            // after vertex evaluation and would reject the duplicate.
            if (!quad) {
                result.primitives.push_back({identity,
                                             static_cast<Word>(result.primitives.size()),
                                             corners,
                                             ordered,
                                             adjacency_slots,
                                             provoking});
            }
            if (input.topology == Topology::TriangleList || input.topology == Topology::PointList ||
                input.topology == Topology::LineList || input.topology == Topology::AdjacentLineList ||
                input.topology == Topology::AdjacentTriangleList ||
                input.topology == Topology::QuadList) {
                length = 0;
            } else if (input.topology == Topology::LineStrip || input.topology == Topology::LineLoop) {
                pending[0] = pending[1];
                length = 1;
            } else if (input.topology == Topology::TriangleStrip) {
                pending[0] = pending[1];
                pending[1] = pending[2];
                length = 2;
                ++parity;
            } else if (input.topology == Topology::AdjacentLineStrip ||
                       input.topology == Topology::AdjacentTriangleStrip) {
                const Word keep = input.topology == Topology::AdjacentLineStrip ? 2u : 4u;
                for (Word corner = 0; corner < keep; ++corner)
                    pending[corner] = pending[corner + 2];
                length = keep;
                ++parity;
            } else if (input.topology == Topology::QuadStrip) {
                pending[0] = pending[2];
                pending[1] = pending[3];
                length = 2;
            } else {
                pending[1] = pending[2];
                length = 2;
            }
        }
        if (input.topology == Topology::LineLoop && first_loop_slot != Tessellation::InvalidSlot &&
            length == 1 && pending[0] != first_loop_slot) {
            if (result.primitives.size() >= limits.primitives)
                return {DrawStatus::CapacityExceeded, {}, {}};
            const Word provoking = input.last_provoking ? 1u : 0u;
            result.primitives.push_back(
                {identity,
                 static_cast<Word>(result.primitives.size()),
                 2,
                 {pending[0], first_loop_slot, Tessellation::InvalidSlot},
                 {},
                 provoking});
        }
    }
    return result;
}

inline void AppendTriangleDrawPlan(TriangleDrawPlan& batch, const TriangleDrawPlan& draw) {
    const auto first_vertex = static_cast<Word>(batch.vertices.size());
    batch.vertices.insert(batch.vertices.end(), draw.vertices.begin(), draw.vertices.end());
    for (auto primitive : draw.primitives) {
        for (Word i = 0; i < primitive.corners; ++i) {
            primitive.SetSlot(i, primitive.Slot(i) + first_vertex);
        }
        batch.primitives.push_back(primitive);
    }
}

struct PatchInvocation {
    Tessellation::PatchIdentity identity;
    std::vector<Word> vertices;
};
struct PatchDrawPlan {
    DrawStatus status = DrawStatus::Success;
    std::vector<PatchInvocation> patches;
};

// Candidate one-patch-per-residency input profile: retain repeated CPs.
inline PatchDrawPlan BuildPatchDraw(const TriangleDrawInput& input, Word control_points,
                                    DrawLimits limits = {}) {
    if (input.strict)
        return {DrawStatus::UnverifiedTopology, {}};
    const auto count = input.indices.empty() ? input.vertex_count : input.indices.size();
    if (!control_points || control_points > 32 || !count ||
        count > std::numeric_limits<Word>::max() || !input.instance_count ||
        (input.restart && input.indices.empty()) ||
        std::uint64_t{input.base_instance} + input.instance_count - 1 >
            std::numeric_limits<Word>::max())
        return {DrawStatus::InvalidInput, {}};
    if (std::uint64_t{count} * input.instance_count > limits.vertices ||
        std::uint64_t{count / control_points} * input.instance_count > limits.primitives)
        return {DrawStatus::CapacityExceeded, {}};
    PatchDrawPlan result;
    for (Word instance = 0; instance < input.instance_count; ++instance) {
        const Word iid = input.base_instance + instance;
        Word patch_index = 0;
        Word first = 0;
        for (Word cursor = 0; cursor <= count; ++cursor) {
            const bool end = cursor == count ||
                             (input.restart && input.indices[cursor] == *input.restart);
            if (!end)
                continue;
            const Word run_count = cursor - first;
            // Patch lists assemble complete fixed-size primitives; trailing
            // control points are discarded at restart and end-of-draw.
            const Word complete_count = run_count - run_count % control_points;
            const Word run_end = first + complete_count;
            for (Word patch_first = first; patch_first < run_end;
                 patch_first += control_points) {
                PatchInvocation item{{input.draw, 0, iid, patch_index++,
                                      static_cast<Word>(result.patches.size()), 0},
                                     {}};
                for (Word cp = 0; cp < control_points; ++cp) {
                    const Word index = patch_first + cp;
                    const Word raw = input.indices.empty() ? index : input.indices[index];
                    if (input.restart && raw == *input.restart)
                        return {DrawStatus::InvalidInput, {}};
                    if (input.base_vertex < -std::int64_t{raw} ||
                        input.base_vertex > std::int64_t{std::numeric_limits<Word>::max()} - raw)
                        return {DrawStatus::InvalidInput, {}};
                    item.vertices.push_back(static_cast<Word>(input.base_vertex + raw));
                }
                result.patches.push_back(std::move(item));
            }
            first = cursor + 1;
        }
    }
    return result;
}

// Guest resources remain private until the complete draw succeeds.
struct ReadOnlyBufferSet {
    std::span<const Gpu::RawBinding> bindings;
    std::span<const Word> storage;
    std::span<Word> resource_updates{};
    std::optional<Word> capture_context;
    const DrawBufferCoherence* coherence{};
    const DrawExactCoherence* exact_coherence{};
    // Synthetic stage-local scratch must allocate the same unique
    // draw group IDs, but cannot publish directly to the exact domain.
    const DrawExactCoherence* gds_group_domain{};

    static Word StorageWords(const Gpu::RawBinding& b) {
        return b.count * Virtual::GdsStorageMultiplier(b.kind);
    }

    bool HasTrackedGds() const {
        return std::ranges::any_of(bindings, [](const auto& b) {
            return b.kind == Virtual::ResourceKind::GdsDrawSnapshot;
        });
    }

    std::optional<Word> AllocateGdsGroup() const {
        if (!HasTrackedGds())
            return 0u;
        const auto* domain = gds_group_domain ? gds_group_domain : exact_coherence;
        return domain ? domain->AllocateGdsGroup() : std::nullopt;
    }

    static std::uint64_t BufferBase(const Gpu::RawBinding& binding) {
        return Virtual::Mask{binding.descriptor[0]} |
               (Virtual::Mask{binding.descriptor[1] & 255u} << 32);
    }

    static bool SameBufferMapping(const Gpu::RawBinding& a, const Gpu::RawBinding& b) {
        return a.kind == Virtual::ResourceKind::Buffer &&
               b.kind == Virtual::ResourceKind::Buffer &&
               BufferBase(a) + std::uint64_t{b.first} * sizeof(Word) ==
                   BufferBase(b) + std::uint64_t{a.first} * sizeof(Word);
    }

    // The ABI validates consecutive image halves. Compare the entire
    // descriptor, not just storage offsets or a single descriptor half.
    const Gpu::RawBinding* ImageLow(const Gpu::RawBinding& half) const {
        using Kind = Virtual::ResourceKind;
        if (half.kind == Kind::ImageLow || half.kind == Kind::ImageWriteLow)
            return &half;
        if (half.kind != Kind::ImageHigh && half.kind != Kind::ImageWriteHigh)
            return nullptr;
        const auto index = &half - bindings.data();
        return index > 0 ? &bindings[index - 1] : nullptr;
    }

    bool SameImageMapping(const Gpu::RawBinding& a, const Gpu::RawBinding& b) const {
        const auto* lo_a = ImageLow(a);
        const auto* lo_b = ImageLow(b);
        return lo_a && lo_b && lo_a->first == lo_b->first && lo_a->count == lo_b->count &&
               lo_a->descriptor == lo_b->descriptor &&
               (lo_a + 1)->descriptor == (lo_b + 1)->descriptor;
    }

    // An instruction can propagate a store to another view without granting
    // that view permission to issue stores. Verify the entire returned image
    // set before publishing anything to the draw's shared coherence domain.
    bool ValidateImageAliases(std::span<const Word> actual) const {
        using Kind = Virtual::ResourceKind;
        using Flat = Virtual::FlatImageSnapshot;
        struct Alias {
            const Gpu::RawBinding* binding;
            Flat::Descriptor backing;
            Word format_word;
            Flat view;
            bool writable;
        };
        std::vector<Alias> aliases;
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            const auto& b = bindings[i];
            if (!b.image_alias || (b.kind != Kind::ImageLow && b.kind != Kind::ImageWriteLow))
                continue;
            if (i + 1 >= bindings.size() ||
                bindings[i + 1].kind !=
                    (b.kind == Kind::ImageLow ? Kind::ImageHigh : Kind::ImageWriteHigh) ||
                bindings[i + 1].first != b.first || bindings[i + 1].count != b.count ||
                bindings[i + 1].sgpr != b.sgpr + 4)
                return false;
            const auto key = DrawExactCoherence::Image(b, bindings[i + 1]);
            const auto before = storage.subspan(b.first, b.count);
            const auto after = actual.subspan(b.first, b.count);
            const auto view = Flat::FromDescriptor(key.descriptor, before);
            if (!view || !std::ranges::equal(before.first(view->layout.HeaderWords()),
                                             after.first(view->layout.HeaderWords())))
                return false;
            const auto backing = Flat::CoherentBackingDescriptor(key.descriptor);
            const bool writable = b.kind == Kind::ImageWriteLow;
            auto found = std::ranges::find_if(aliases, [&](const auto& alias) {
                return alias.binding->first == b.first && alias.binding->count == b.count;
            });
            if (found != aliases.end()) {
                if (found->backing != backing || found->format_word != key.descriptor[1] ||
                    found->view.range.base_mip != view->range.base_mip ||
                    found->view.range.base_layer != view->range.base_layer ||
                    found->view.range.layer_count != view->range.layer_count)
                    return false;
                found->writable |= writable;
                continue;
            }
            aliases.push_back({&b, backing, key.descriptor[1], *view, writable});
        }
        for (std::size_t i = 0; i < aliases.size(); ++i) {
            const auto& a = aliases[i];
            const auto ab = actual.subspan(a.binding->first, a.binding->count);
            // A read-only view may change only at the physical texels also
            // exposed by a writable view of this exact raw backing.
            std::vector<Word> expected;
            if (!a.writable) {
                const auto original = storage.subspan(a.binding->first, a.binding->count);
                expected.assign(original.begin(), original.end());
            }
            for (std::size_t j = 0; j < aliases.size(); ++j) {
                if (i == j)
                    continue;
                const auto& b = aliases[j];
                if (a.backing != b.backing)
                    continue;
                const auto bb = actual.subspan(b.binding->first, b.binding->count);
                const auto transfer = Virtual::CoherentImageTransfer::Describe(
                    b.format_word, a.format_word);
                if (!transfer || !a.view.VisitOverlap(b.view, [&](auto lhs, auto rhs) {
                        const auto source = bb.subspan(rhs.first, rhs.count);
                        if (!transfer->Equal(source, ab.subspan(lhs.first, lhs.count)))
                            return false;
                        if (!a.writable && b.writable)
                            transfer->CopyValidated(source, std::span{expected}.subspan(lhs.first, lhs.count));
                        return true;
                    }))
                    return false;
            }
            if (!a.writable && !std::ranges::equal(expected, ab))
                return false;
        }
        return true;
    }

    bool Valid() const {
        if (bindings.empty())
            return storage.empty() && resource_updates.empty();
        if (storage.empty() || storage.size() > Gpu::MaxGraphicsSnapshotWords ||
            !Gpu::RawBindingsFit(bindings, storage.size()) ||
            (HasTrackedGds() && !gds_group_domain && !exact_coherence))
            return false;
        if (!resource_updates.empty() && resource_updates.size() != storage.size())
            return false;
        using Kind = Virtual::ResourceKind;
        for (std::size_t index = 0; index < bindings.size(); ++index) {
            const auto& b = bindings[index];
            if ((b.draw_write || b.image_alias || b.kind == Kind::ImageWriteLow ||
                 b.kind == Kind::ImageWriteHigh) &&
                resource_updates.size() != storage.size())
                return false;
            const bool low = b.kind == Kind::ImageLow || b.kind == Kind::ImageWriteLow;
            const bool high = b.kind == Kind::ImageHigh || b.kind == Kind::ImageWriteHigh;
            if (low) {
                if (index + 1 >= bindings.size() ||
                    bindings[index + 1].kind !=
                        (b.kind == Kind::ImageLow ? Kind::ImageHigh : Kind::ImageWriteHigh) ||
                    bindings[index + 1].first != b.first ||
                    bindings[index + 1].count != b.count ||
                    bindings[index + 1].sgpr != b.sgpr + 4)
                    return false;
            } else if (high) {
                if (index == 0 ||
                    bindings[index - 1].kind !=
                        (b.kind == Kind::ImageHigh ? Kind::ImageLow : Kind::ImageWriteLow) ||
                    bindings[index - 1].first != b.first ||
                    bindings[index - 1].count != b.count ||
                    bindings[index - 1].sgpr + 4 != b.sgpr)
                    return false;
            }
            if (b.kind != Kind::ImageWriteLow && b.kind != Kind::ImageWriteHigh)
                continue;
            const Word header = (storage[b.first] & Virtual::ImageSnapshotLayout::Extended) ? 4 : 2;
            if (b.count < header || (b.kind == Kind::ImageWriteHigh && b.sgpr < 4))
                return false;
            const bool write_low = b.kind == Kind::ImageWriteLow;
            const Word other_sgpr = write_low ? b.sgpr + 4 : b.sgpr - 4;
            const auto other_kind = write_low ? Kind::ImageWriteHigh : Kind::ImageWriteLow;
            if (std::ranges::none_of(bindings, [&](const auto& peer) {
                    return peer.kind == other_kind && peer.sgpr == other_sgpr &&
                           b.first == peer.first && b.count == peer.count;
                }))
                return false;
        }
        return true;
    }

    // Only explicitly private output surfaces may change. Validate every
    // interval and all immutable headers before publishing any output.
    // Output order is binding order, not storage-address order.
    bool AcceptOutput(std::span<const Word> actual, std::span<Word> output = {}) const {
        if (!Valid() || actual.size() != storage.size() || !ValidateImageAliases(actual))
            return false;
        const auto writable = [](const auto& b) {
            return b.kind == Virtual::ResourceKind::TessFactors ||
                   b.kind == Virtual::ResourceKind::GeometryStream ||
                   b.kind == Virtual::ResourceKind::PatchMemory;
        };
        const auto image = [](const auto& b) {
            return b.kind == Virtual::ResourceKind::ImageWriteLow;
        };
        const auto derived_image = [](const auto& b) {
            return b.image_alias && b.kind == Virtual::ResourceKind::ImageLow;
        };
        const auto draw_write = [&](const auto& b) {
            return b.draw_write || image(b) || derived_image(b);
        };
        const auto header = [&](const auto& b) {
            if (b.draw_write)
                return 0u;
            return (image(b) || derived_image(b)) &&
                           (storage[b.first] & Virtual::ImageSnapshotLayout::Extended) ? 4u : 2u;
        };
        std::vector<const Gpu::RawBinding*> surfaces;
        std::size_t count = 0;
        for (const auto& binding : bindings) {
            if (!writable(binding) && !draw_write(binding))
                continue;
            if ((!binding.draw_write && binding.count < 2) || count > output.size() ||
                (writable(binding) && binding.count > output.size() - count))
                return false;
            if (binding.kind == Virtual::ResourceKind::DrawBufferTrace) {
                const auto before = storage.subspan(binding.first, binding.count);
                const auto after = actual.subspan(binding.first, binding.count);
                if (before.size() != Virtual::DrawTraceWords ||
                    !std::ranges::equal(before.last(Virtual::DrawTracePolicyWords),
                                        after.last(Virtual::DrawTracePolicyWords)))
                    return false;
            }
            bool already_present = false;
            for (const auto& other : bindings) {
                if (&binding == &other || other.first >= binding.first + StorageWords(binding) ||
                    binding.first >= other.first + StorageWords(other))
                    continue;
                // A read-only alias of a writable buffer sees the same bytes,
                // but may not widen the mutable interval or authorize stores.
                // Scalar-readable snapshots have different coherence rules.
                if (binding.draw_write && SameBufferMapping(binding, other)) {
                    if (other.scalar_readable || (!other.draw_write && !other.read_only))
                        return false;
                    continue;
                }
                if ((image(binding) || derived_image(binding)) && SameImageMapping(binding, other))
                    continue;
                return false;
            }
            if (draw_write(binding)) {
                auto existing = std::ranges::find_if(surfaces, [&](const auto* surface) {
                    return surface->first == binding.first &&
                           StorageWords(*surface) == StorageWords(binding);
                });
                already_present = existing != surfaces.end();
                // A read-only SGPR alias can precede the actual writer.
                // Retain the writer as the publication source.
                if (already_present && image(binding) && derived_image(**existing))
                    *existing = &binding;
            } else {
                count += binding.count;
            }
            if (!already_present)
                surfaces.push_back(&binding);
        }
        if (count != output.size())
            return false;
        std::ranges::sort(surfaces, {}, [](const auto* b) { return b->first; });
        std::size_t cursor = 0;
        for (const auto* surface : surfaces) {
            const auto first_mutable = surface->first + header(*surface);
            if (first_mutable > cursor &&
                !std::equal(actual.begin() + cursor, actual.begin() + first_mutable,
                            storage.begin() + cursor))
                return false;
            cursor = std::max(cursor, std::size_t{surface->first} + StorageWords(*surface));
        }
        if (!std::equal(actual.begin() + cursor, actual.end(), storage.begin() + cursor))
            return false;
        std::optional<DrawBufferCoherence::AccessHistory> trace_history;
        std::optional<DrawExactCoherence::ImageAccesses> image_trace_history;
        if (coherence || exact_coherence) {
            for (const auto* surface : surfaces) {
                if (surface->kind != Virtual::ResourceKind::DrawBufferTrace)
                    continue;
                if (storage[surface->first] != 0)
                    return false;
                const auto trace = actual.subspan(surface->first, surface->count);
                if (trace[0] > Virtual::DrawTraceCapacity)
                    return false;
                for (Word i = 0; i < trace[0]; ++i) {
                    const bool image_record = Virtual::IsDrawTraceImage(
                        trace[2 + i * Virtual::DrawTraceRecordWords]);
                    if (image_record ? !exact_coherence : !coherence)
                        return false;
                }
                if (coherence) {
                    trace_history = coherence->PrepareTrace(trace);
                    if (!trace_history)
                        return false;
                }
                if (exact_coherence) {
                    image_trace_history = exact_coherence->PrepareImageTrace(trace, bindings, storage);
                    if (!image_trace_history)
                        return false;
                }
            }
        }
        if (coherence) {
            for (const auto* surface : surfaces) {
                if (surface->kind != Virtual::ResourceKind::Buffer || !surface->draw_write)
                    continue;
                const auto before = storage.subspan(surface->first, surface->count);
                if (!coherence->CanPublish(BufferBase(*surface), before) ||
                    (trace_history && !coherence->CoversChanges(BufferBase(*surface), before,
                         actual.subspan(surface->first, surface->count), *trace_history)))
                    return false;
            }
        }
        const auto exact_key = [&](const Gpu::RawBinding& b)
            -> std::optional<DrawExactCoherence::Key> {
            if (b.kind == Virtual::ResourceKind::ImageWriteLow) {
                const auto* low = ImageLow(b);
                return DrawExactCoherence::Image(*low, *(low + 1));
            }
            if (b.kind == Virtual::ResourceKind::GdsAtomicSnapshot ||
                b.kind == Virtual::ResourceKind::GdsDrawSnapshot)
                return DrawExactCoherence::Gds();
            return std::nullopt;
        };
        if (exact_coherence) {
            for (const auto* surface : surfaces) {
                const auto key = exact_key(*surface);
                if (key) {
                    const Word prefix = header(*surface);
                    const auto before = storage.subspan(surface->first, StorageWords(*surface));
                    if (!exact_coherence->CanPublish(*key, before, prefix) ||
                        (image_trace_history && key->kind == DrawExactCoherence::Kind::Image &&
                         !exact_coherence->CoversImageChanges(*key, before,
                             actual.subspan(surface->first, StorageWords(*surface)), *image_trace_history)) ||
                        !exact_coherence->CanPublishPayload(*key,
                            actual.subspan(surface->first + prefix, StorageWords(*surface) - prefix), prefix))
                        return false;
                }
            }
        }
        if (trace_history)
            coherence->CommitTrace(*trace_history);
        if (image_trace_history)
            exact_coherence->CommitImageTrace(*image_trace_history);
        for (const auto* surface : surfaces) {
            if (draw_write(*surface)) {
                const Word prefix = header(*surface);
                const auto words = actual.subspan(surface->first + prefix, StorageWords(*surface) - prefix);
                if ((coherence || exact_coherence) && surface->kind == Virtual::ResourceKind::DrawBufferTrace) {
                    // Scratch traces are copied back below; canonical
                    // traces are consumed once and cleared for the next wave.
                    std::ranges::fill(resource_updates.subspan(surface->first, Virtual::DrawTracePayloadWords), 0u);
                } else if (coherence && surface->kind == Virtual::ResourceKind::Buffer &&
                    surface->draw_write) {
                    coherence->Publish(BufferBase(*surface), words);
                } else if (exact_coherence && exact_key(*surface)) {
                    exact_coherence->Publish(*exact_key(*surface), words, prefix);
                } else {
                    std::ranges::copy(words, resource_updates.begin() + surface->first + prefix);
                }
            }
        }
        cursor = 0;
        for (const auto& binding : bindings) {
            if (!writable(binding))
                continue;
            const auto words = actual.subspan(binding.first, binding.count);
            std::copy(words.begin(), words.end(), output.begin() + cursor);
            cursor += binding.count;
        }
        return true;
    }

    bool MayWrite() const {
        return capture_context.has_value() || !resource_updates.empty();
    }

    // Geometry and tessellation append stage-local ring/LDS exchange surfaces.
    // Rebind to their scratch storage, retaining mutable guest permissions.
    // A completed invocation copies only the original guest-resource prefix
    // back; synthetic ring/factor surfaces never enter the guest writeback.
    ReadOnlyBufferSet WithScratch(std::span<const Gpu::RawBinding> scratch_bindings,
                                  std::span<Word> scratch) const {
        // Scratch is not registered in the domain; its guest prefix is
        // published only after synthetic outputs have been validated.
        return {scratch_bindings, scratch,
                resource_updates.empty() ? std::span<Word>{} : scratch, capture_context,
                nullptr, nullptr, gds_group_domain ? gds_group_domain : exact_coherence};
    }

    // Synchronized replay owns its own checkpoint/coherence journal. Keep the
    // same immutable snapshot and bindings, but do not let the ordinary draw
    // domains publish a stage slice while the shared GWS schedule is active.
    ReadOnlyBufferSet ForSynchronizedReplay() const {
        return {bindings, storage, resource_updates, {}, nullptr, nullptr, nullptr};
    }

    // Move a tracked graphics GDS surface to the synchronized batch's
    // dedicated GDS backing. Keep the same offsets for other resources so
    // their accepted writes can still be published to this snapshot.
    bool ForOrderedGdsReplay(std::vector<Gpu::RawBinding>& replay_bindings,
                            std::vector<Word>& replay_storage, std::vector<Word>& gds,
                            std::array<Word, 4>& gds_descriptor,
                            ReadOnlyBufferSet& replay) const {
        using Kind = Virtual::ResourceKind;
        if (!Valid() || std::ranges::count_if(bindings, [](const auto& binding) {
                return binding.kind == Kind::GdsDrawSnapshot;
            }) != 1)
            return false;
        const auto found = std::ranges::find(bindings, Kind::GdsDrawSnapshot, &Gpu::RawBinding::kind);
        if (!found->draw_write || found->first > storage.size() ||
            found->count > (storage.size() - found->first) / Virtual::GdsStorageMultiplier(Kind::GdsDrawSnapshot))
            return false;
        const auto gds_words = storage.subspan(found->first, found->count);
        gds.assign(gds_words.begin(), gds_words.end());
        gds_descriptor = found->descriptor;
        replay_bindings.assign(bindings.begin(), bindings.end());
        replay_bindings.erase(replay_bindings.begin() + (found - bindings.begin()));
        if (replay_bindings.empty()) {
            replay_storage.clear();
            replay = {};
            return true;
        }
        replay_storage.assign(storage.begin(), storage.end());
        replay = {replay_bindings, replay_storage, resource_updates, {}, nullptr, nullptr, nullptr};
        return replay.Valid();
    }

    // Move the ordinary GDS payload out of a synchronized stage's resource
    // table. DrawSynchronizedBatch supplies its dispatch-local ownership
    // planes and can pair them with the GWS ledger; the original snapshot
    // still owns the eventual guest writeback.
    bool ForSynchronizedGdsReplay(std::vector<Gpu::RawBinding>& replay_bindings,
                                  std::vector<Word>& replay_storage, std::vector<Word>& gds,
                                  std::array<Word, 4>& gds_descriptor,
                                  ReadOnlyBufferSet& replay) const {
        using Kind = Virtual::ResourceKind;
        if (!Valid() || std::ranges::count_if(bindings, [](const auto& binding) {
                return Virtual::IsGdsSnapshot(binding.kind);
            }) != 1)
            return false;
        const auto found = std::ranges::find_if(bindings, [](const auto& binding) {
            return Virtual::IsGdsSnapshot(binding.kind);
        });
        if ((found->kind != Kind::GdsSnapshot && found->kind != Kind::GdsAtomicSnapshot &&
             found->kind != Kind::GdsDrawSnapshot) ||
            (found->kind == Kind::GdsSnapshot && found->draw_write) ||
            (found->kind != Kind::GdsSnapshot && !found->draw_write))
            return false;
        const Word words = StorageWords(*found);
        if (!found->count || found->first > storage.size() ||
            words > storage.size() - found->first)
            return false;
        gds.assign(storage.begin() + found->first,
                   storage.begin() + found->first + found->count);
        gds_descriptor = found->descriptor;
        replay_bindings.assign(bindings.begin(), bindings.end());
        replay_bindings.erase(replay_bindings.begin() + (found - bindings.begin()));
        if (replay_bindings.empty()) {
            replay_storage.clear();
            replay = {};
            return true;
        }
        replay_storage.assign(storage.begin(), storage.end());
        replay = {replay_bindings, replay_storage, resource_updates, {}, nullptr, nullptr, nullptr};
        return replay.Valid();
    }

    bool PublishScratch(std::span<const Word> scratch) const {
        if (!Valid() || scratch.size() < storage.size())
            return false;
        // Validate the original guest prefix again before publishing. The
        // backend cannot use synthetic surfaces to bypass immutable words.
        return AcceptOutput(scratch.first(storage.size()));
    }

    bool ParallelReadOnly() const {
        return resource_updates.empty() && Valid() &&
               std::ranges::all_of(bindings, Gpu::ParallelReadOnlyBinding);
    }

    bool Contains(Word sgpr, Virtual::ResourceKind kind = Virtual::ResourceKind::Buffer) const {
        return std::ranges::any_of(bindings,
                                   [=](const auto& b) { return b.sgpr == sgpr && b.kind == kind; });
    }
};

inline bool AppendOffchip(std::vector<Gpu::RawBinding>& bindings, std::vector<Word>& storage,
                          const OffchipBinding& binding, std::span<const Word> words,
                          bool writable, bool mutable_guest_resources = false) {
    if (words.size() < 2 || !words[1] || words[1] > 262144 ||
        words.size() != 2 + 2 * std::uint64_t{words[1]} ||
        storage.size() > Gpu::MaxGraphicsSnapshotWords - words.size() ||
        binding.sgpr > Virtual::ScalarRegisters - 4 || binding.sgpr % 4)
        return false;
    const Word first = static_cast<Word>(storage.size());
    storage.insert(storage.end(), words.begin(), words.end());
    storage[first] = binding.scalar_base;
    bindings.push_back(
        {binding.descriptor, first, static_cast<Word>(words.size()), binding.sgpr,
         writable ? Virtual::ResourceKind::PatchMemory : Virtual::ResourceKind::PatchMemoryRead});
    return ReadOnlyBufferSet{bindings, storage,
                             mutable_guest_resources ? std::span<Word>{storage}
                                                     : std::span<Word>{}}.Valid();
}

struct SynchronizedStageContract;
using SynchronizedVertexContract = SynchronizedStageContract;
struct VertexStage {
    std::span<const Virtual::Instruction> code;
    std::span<const Word> user_data;
    std::span<const Word> parameters;
    Word input_vgprs{};
    Word step_rate0{}, step_rate1{};
    ReadOnlyBufferSet resources{};
    const SynchronizedVertexContract* synchronized{};
    bool read_point_size{};
    bool read_viewport_index{};
    bool read_render_target_index{};
    Word clip_distance_mask{};
    Word cull_distance_mask{};
    bool read_edge_flag{};
    bool read_vertex_kill_flag{};
    GraphicsOutputLayout output_layout = GraphicsOutputLayout::AllEnabled();
};
enum class FragmentBuiltin {
    Zero,
    PositionX,
    PositionY,
    PositionZ,
    PositionW,
    FrontFaceInteger,
    FrontFaceFloat,
    Coverage,
    Ancillary,
};
struct BuiltinInput {
    Word vgpr{};
    FragmentBuiltin kind{};
    SampleLocation location = SampleLocation::Center;
    bool upper_left{};
};
struct FragmentStage {
    std::span<const Virtual::Instruction> code;
    std::span<const Word> user_data;
    std::span<const VintrpAttribute> attributes;
    std::span<const BarycentricInput> barycentrics;
    std::span<const BuiltinInput> builtins;
    Word m0{};
    FragmentExportLayout exports{};
    ReadOnlyBufferSet resources{};
    Word lds_bytes{};
    std::optional<PointSpriteInputs> sprite{};
    const SynchronizedStageContract* synchronized{};
};

inline bool RedirectPointSpriteInterpolants(std::span<Virtual::Instruction> code, Word attributes,
                                            const PointSpriteControl& control,
                                            std::span<const BarycentricInput> barycentrics,
                                            PointSpriteInputs inputs) {
    using Virtual::Op;
    if (inputs.s >= Virtual::VectorRegisters || inputs.t >= Virtual::VectorRegisters ||
        inputs.t <= inputs.s)
        return false;
    std::vector<std::size_t> pairs;
    std::array<bool, Virtual::VectorRegisters> changed{};
    bool unknown_vector_write = false;
    for (std::size_t i = 0; i < code.size(); ++i) {
        const auto& p1 = code[i];
        if (p1.op == Op::VImm) {
            if (p1.dst >= inputs.s)
                return false;
            changed[p1.dst] = true;
            continue;
        }
        if (p1.op != Op::Interpolate) {
            unknown_vector_write |= !Virtual::HasBranchTarget(p1.op) &&
                                    !Virtual::ExecutesUniformPrologueInstruction(p1);
            continue;
        }
        if (p1.dst >= inputs.s)
            return false;
        const Word component = p1.imm & 127u;
        if (!(attributes & (1u << (component / 4))) ||
            control.sources[component % 4] == PointSpriteSource::Attribute) {
            changed[p1.dst] = true;
            continue;
        }
        if (((p1.imm >> 7) & 3u) != 0 || i + 1 >= code.size() || unknown_vector_write)
            return false;
        const auto& p2 = code[i + 1];
        if (p2.op != Op::Interpolate || p2.dst != p1.dst || p2.imm != (p1.imm | (1u << 7)) ||
            p1.a >= inputs.s || p2.a >= inputs.s || p2.a == p1.dst || changed[p1.a] ||
            changed[p2.a] ||
            !std::ranges::any_of(barycentrics, [&](const auto& pair) {
                return p1.a == pair.i && p2.a == pair.j && !pair.reciprocal_w;
            }))
            return false;
        pairs.push_back(i++);
        changed[p1.dst] = true;
    }
    if (pairs.empty() || std::ranges::any_of(code, [&](const auto& inst) {
            return Virtual::HasDynamicBranch(inst.op) ||
                   (Virtual::HasBranchTarget(inst.op) && inst.imm <= pairs.back() + 1);
        }))
        return false;
    for (const auto index : pairs) {
        code[index].a = inputs.s;
        code[index + 1].a = inputs.t;
    }
    return true;
}

// Bounded polygon offset profile for the virtual rasterizer. The renderer
// currently admits only the slope term with Float32 depth; constant units
// remain available to reference callers but are not guessed for UNORM depth.
struct PolygonDepthBias {
    bool front_enabled{};
    bool back_enabled{};
    double front_slope{};
    double back_slope{};
    double front_units{};
    double back_units{};
    double clamp{};
};

inline std::optional<double> PolygonDepthBiasOffset(const Fragment::Triangle& triangle,
                                                    bool front,
                                                    const PolygonDepthBias& bias) {
    const bool enabled = front ? bias.front_enabled : bias.back_enabled;
    if (!enabled)
        return 0.0;
    if (!std::isfinite(bias.clamp) || bias.clamp < 0.0)
        return std::nullopt;
    const double factor = front ? bias.front_slope : bias.back_slope;
    const double units = front ? bias.front_units : bias.back_units;
    if (!std::isfinite(factor) || !std::isfinite(units))
        return std::nullopt;
    const auto& a = triangle.vertices[0];
    const auto& b = triangle.vertices[1];
    const auto& c = triangle.vertices[2];
    const double dx1 = static_cast<double>(b.position.x) - a.position.x;
    const double dy1 = static_cast<double>(b.position.y) - a.position.y;
    const double dx2 = static_cast<double>(c.position.x) - a.position.x;
    const double dy2 = static_cast<double>(c.position.y) - a.position.y;
    const double dz1 = b.depth - a.depth;
    const double dz2 = c.depth - a.depth;
    const double determinant = dx1 * dy2 - dx2 * dy1;
    if (!std::isfinite(determinant) || determinant == 0.0 ||
        !std::isfinite(dz1) || !std::isfinite(dz2))
        return std::nullopt;
    const double dzdx = ((dz1 * dy2 - dz2 * dy1) / determinant) * Fragment::Subpixel;
    const double dzdy = ((dx1 * dz2 - dx2 * dz1) / determinant) * Fragment::Subpixel;
    const double slope = std::max(std::abs(dzdx), std::abs(dzdy));
    double offset = factor * slope + units;
    if (!std::isfinite(slope) || !std::isfinite(offset))
        return std::nullopt;
    if (bias.clamp > 0.0)
        offset = std::clamp(offset, -bias.clamp, bias.clamp);
    return offset;
}

struct DrawRasterState {
    Viewport viewport;
    ClipOptions clip;
    Fragment::Scissor scissor;
    std::span<const Fragment::Point> samples;
    Word sample_mask{};
    Word width{}, height{};
    std::span<const Fragment::Point> per_lane_samples{};
    Fragment::QuadSampleMasks per_lane_masks = Fragment::AllQuadSamples;
    std::optional<Fragment::CentroidPriority> centroid_priority{};
    bool centroid_before_mask{};
    bool sample_rate{};
    Fragment::AlphaCoverageState alpha_coverage{};
    bool unit_point_line{};
    bool line_last_pixel{};
    Word origin_x{}, origin_y{};
    bool attachmentless{};
    bool screen_rectangles{};
    std::span<const Viewport> viewports{};
    bool viewport_indexed{};
    Word layers{1};
    PointSizeRange point_size_range{};
    bool edge_flag_lines{};
    // Number of fragment shader iterations per pixel. Zero preserves the
    // legacy sample_rate-derived behavior for existing reference callers.
    Word sample_iterations{};
    bool vertex_kill{};
    // Candidate fixed-function line width in pixels. Points continue to use
    // point_size_range and are unaffected by this value.
    double line_width = 1.0;
    PolygonDepthBias depth_bias{};
    // Face-selected polygon-mode candidate. When both line flags are false,
    // edge_flag_lines retains its legacy all-triangle expansion behavior.
    bool polygon_line_front{};
    bool polygon_line_back{};
    bool polygon_point_front{};
    bool polygon_point_back{};
    // Guest execution overrides can require a shader invocation even when
    // the depth proof rejects every covered sample.
    bool allow_depth_failure_skip = true;
    Fragment::LineStipple line_stipple{};
    bool streamout_enabled{};

    constexpr bool PolygonModeReplay() const {
        return edge_flag_lines || polygon_line_front || polygon_line_back ||
               polygon_point_front || polygon_point_back;
    }

    Word SampleIterations() const {
        return sample_iterations ? sample_iterations
                                 : sample_rate ? static_cast<Word>(samples.size()) : 1u;
    }
};
struct DrawResult {
    DrawStatus status = DrawStatus::Success;
    Word vertex_waves{}, fragment_waves{};
    std::uint64_t sample_events{}, passed{};
    // Complete GS stream output, independent of which stream was rasterized.
    // Entries are ordered by input primitive, lane, stream ID, then emit index.
    std::vector<GeometryStreamOutput> geometry_stream_outputs;
    // Stream IDs emitted by the final pre-raster stage. VS/TES without a GS
    // emit stream zero once per completed output invocation.
    std::vector<Word> streamout_streams;
    std::vector<StreamOutRecord> streamout_records;
};

inline bool CaptureGeometryStreamIds(DrawResult& result,
                                     std::span<const GeometryStreamOutput> outputs) {
    result.streamout_streams.clear();
    result.streamout_records.clear();
    result.streamout_streams.reserve(outputs.size());
    result.streamout_records.reserve(outputs.size());
    for (const auto& output : outputs) {
        result.streamout_streams.push_back(output.stream);
        auto record = MakeStreamOutRecord(output.stream, output.targets);
        if (!record)
            return false;
        result.streamout_records.push_back(std::move(*record));
    }
    return true;
}

inline bool CaptureSingleStreamIds(DrawResult& result,
                                   std::span<const VertexOutput> outputs,
                                   const GraphicsOutputLayout& layout) {
    result.streamout_streams.clear();
    result.streamout_records.clear();
    result.streamout_streams.reserve(outputs.size());
    result.streamout_records.reserve(outputs.size());
    for (const auto& output : outputs) {
        auto components = PackVertexStreamOutTargets(output, layout);
        if (!components)
            return false;
        result.streamout_streams.push_back(0);
        result.streamout_records.push_back({0, std::move(*components)});
    }
    return true;
}

enum class LocalMemoryAccess { None, Read, ReadWrite, LanePrivate };

inline LocalMemoryAccess FragmentLocalMemory(const FragmentStage& stage) {
    return stage.lds_bytes ? LocalMemoryAccess::LanePrivate : LocalMemoryAccess::None;
}

// Several graphics stages may share GDS only when their visible effects
// are invariant under interleaving. Different integer reductions generally
// do not commute (e.g. MIN followed by ADD), so all participating stages
// must use the same width-qualified reduction family. Add and Sub share
// the modular translation family. No result may feed shader control
// flow or addressing, and no ordinary GDS read may observe intermediate data.
class DrawGdsReduction {
public:
    bool Observe(const Virtual::Instruction& inst) {
        using namespace Virtual;
        if (!IsGdsAccess(inst.op))
            return inst.op != Op::Gws;
        const Word next = GdsReductionClass(inst);
        if (!next || (reduction && reduction != next))
            return false;
        reduction = next;
        return true;
    }

    bool Observe(std::span<const Virtual::Instruction> code) {
        // Admission is transactional: a rejected stage must not change the
        // reduction signature established by previously admitted stages.
        auto candidate = *this;
        for (const auto& inst : code)
            if (!candidate.Observe(inst))
                return false;
        *this = candidate;
        return true;
    }

private:
    Word reduction{};
};

inline bool ReplayShaderAdmissible(std::span<const Virtual::Instruction> code, bool fragment,
                                   FragmentExportLayout exports = {}, bool allow_reads = false,
                                   LocalMemoryAccess local = LocalMemoryAccess::None,
                                   bool factor_export = false, bool geometry = false,
                                   bool allow_resource_writes = false,
                                   bool synchronized = false) {
    if (code.empty())
        return false;
    for (const auto& inst : code) {
        using Virtual::Op;
        switch (inst.op) {
        case Op::GeometryRead:
        case Op::GeometryEmit:
            if (!geometry || fragment)
                return false;
            break;
        case Op::PatchMemoryTransfer:
            if (fragment || local == LocalMemoryAccess::None ||
                (local == LocalMemoryAccess::Read && (inst.imm & 16384u)))
                return false;
            break;
        case Op::TessFactorStore:
            if (!factor_export)
                return false;
            break;
        case Op::ImageLoad2D:
            if (!allow_reads)
                return false;
            break;
        case Op::Gws:
            // Only a stage with a certified participant/allocation
            // contract may select the shared synchronization scheduler.
            // Lane-private fragment LDS is checkpointed with each participant
            // and does not alias the dispatch-wide GWS backing.
            if (!synchronized)
                return false;
            break;
        case Op::GdsAccess32:
        case Op::GdsAccess64:
            if (!allow_reads || ((inst.imm & Virtual::GdsWrite) && !allow_resource_writes))
                return false;
            break;
        case Op::BufferRead32:
        case Op::FormattedBufferRead:
        case Op::ScalarBufferRead:
        case Op::ScalarMemoryRead:
        case Op::BufferTransfer:
            if (!allow_reads || (((inst.op == Op::BufferTransfer || inst.op == Op::FormattedBufferRead) &&
                                  (inst.imm & Virtual::BufferTransferStore)) &&
                                 !allow_resource_writes))
                return false;
            break;
        case Op::ImageStore2D:
        case Op::ImageAtomic2D:
        case Op::BufferWrite32:
        case Op::BufferAtomic32:
        case Op::BufferAtomic64:
            if (!allow_resource_writes)
                return false;
            break;
        case Op::LdsRead32:
            if (local == LocalMemoryAccess::None)
                return false;
            break;
        case Op::LdsWideAccess:
            if (local == LocalMemoryAccess::None ||
                (local == LocalMemoryAccess::LanePrivate && !Virtual::IsLanePrivateLdsAccess(inst)) ||
                (local == LocalMemoryAccess::Read && ((inst.imm >> 17) & 3u)))
                return false;
            break;
        case Op::LdsTransfer:
            if (local == LocalMemoryAccess::None ||
                (local == LocalMemoryAccess::Read && (inst.imm & (1u << 18))))
                return false;
            break;
        case Op::LdsSource2:
            if (local != LocalMemoryAccess::ReadWrite)
                return false;
            break;
        case Op::LdsWrite32:
            if (local != LocalMemoryAccess::ReadWrite && local != LocalMemoryAccess::LanePrivate)
                return false;
            break;
        case Op::LdsAtomicAdd32:
            if (local != LocalMemoryAccess::ReadWrite && local != LocalMemoryAccess::LanePrivate)
                return false;
            break;
        case Op::Barrier:
            if (local != LocalMemoryAccess::ReadWrite)
                return false;
            break;
        case Op::Interpolate:
            if (!fragment)
                return false;
            break;
        case Op::Export:
            if (fragment) {
                if (inst.dst >= Fragment::TargetCount &&
                    !(inst.dst == 9 && inst.a == 0 && (inst.b & Virtual::ExportDoneBit)) &&
                    (inst.dst != 8 || (inst.a & ~exports.Components())))
                    return false;
                if (inst.dst < Fragment::TargetCount &&
                    (exports.PackedTargets() & (1u << inst.dst)) && (inst.a & ~5u))
                    return false;
            } else if (inst.dst != 12 && (inst.dst < 13 || inst.dst > 15) &&
                       (inst.dst < 32 || inst.dst >= 64)) {
                return false;
            }
            break;
        default:
            break;
        }
    }
    return true;
}

inline bool ReadOnlyBuffersAdmissible(std::span<const Virtual::Instruction> code,
                                      const ReadOnlyBufferSet& resources,
                                      bool deferred_offchip = false,
                                      bool synchronized_gds = false) {
    if (!resources.Valid())
        return false;
    for (const auto& inst : code) {
        using Virtual::Op;
        if (!resources.capture_context && inst.op == Op::ScalarMemoryRead &&
            std::ranges::none_of(resources.bindings, [](const auto& binding) {
                return binding.kind == Virtual::ResourceKind::ScalarMemory ||
                       binding.scalar_readable;
            }))
            return false;
        if (inst.op == Op::GeometryRead &&
            !resources.Contains(inst.b, Virtual::ResourceKind::GeometryInput))
            return false;
        if (inst.op == Op::GeometryEmit &&
            !resources.Contains(inst.b, Virtual::ResourceKind::GeometryStream))
            return false;
        if (inst.op == Op::PatchMemoryTransfer &&
            !resources.Contains(inst.b, Virtual::ResourceKind::PatchMemory) &&
            ((inst.imm & 16384u) ||
             (!deferred_offchip &&
              !resources.Contains(inst.b, Virtual::ResourceKind::PatchMemoryRead))))
            return false;
        if (inst.op == Op::TessFactorStore &&
            !resources.Contains(inst.b, Virtual::ResourceKind::TessFactors))
            return false;
        if (!resources.capture_context &&
            (inst.op == Op::ImageLoad2D || inst.op == Op::ImageStore2D ||
             inst.op == Op::ImageAtomic2D)) {
            using Kind = Virtual::ResourceKind;
            const bool writable = resources.Contains(inst.b, Kind::ImageWriteLow) &&
                                  resources.Contains(inst.b + 4, Kind::ImageWriteHigh);
            const bool readable = resources.Contains(inst.b, Kind::ImageLow) &&
                                  resources.Contains(inst.b + 4, Kind::ImageHigh);
            if (!writable && (inst.op != Op::ImageLoad2D || !readable))
                return false;
        }
        if (Virtual::IsGdsAccess(inst.op) && !synchronized_gds) {
            using Kind = Virtual::ResourceKind;
            if (resources.Contains(0, Kind::GdsDrawSnapshot)) {
                if (!resources.MayWrite())
                    return false;
            } else if (inst.imm & Virtual::GdsWrite) {
                if (!(inst.imm & Virtual::GdsAtomic) ||
                    !resources.Contains(0, Kind::GdsAtomicSnapshot) || !resources.MayWrite())
                    return false;
            } else if (!resources.Contains(0, Kind::GdsSnapshot)) {
                return false;
            }
        }
        const bool buffer_write =
            inst.op == Op::BufferWrite32 || inst.op == Op::BufferAtomic32 ||
            inst.op == Op::BufferAtomic64 ||
            ((inst.op == Op::BufferTransfer || inst.op == Op::FormattedBufferRead) &&
             (inst.imm & Virtual::BufferTransferStore));
        if (!resources.capture_context) {
            if ((buffer_write || inst.op == Op::BufferRead32 ||
                 inst.op == Op::ScalarBufferRead || inst.op == Op::BufferTransfer ||
                 inst.op == Op::FormattedBufferRead) && !resources.Contains(inst.b))
                return false;
            if (buffer_write && std::ranges::none_of(resources.bindings, [&](const auto& b) {
                    return b.kind == Virtual::ResourceKind::Buffer && b.sgpr == inst.b &&
                           b.draw_write && !b.read_only && !b.scalar_readable;
                }))
                return false;
        }
    }
    return true;
}

inline std::span<const VertexInvocation> NextVertexWave(std::span<const VertexInvocation> input) {
    const auto window = input.first(std::min<std::size_t>(input.size(), Virtual::Width));
    const auto end = std::ranges::find_if(window, [&](const auto& invocation) {
        return invocation.identity != window.front().identity;
    });
    return window.first(end - window.begin());
}

inline std::optional<WorkgroupState> PrepareVertexWave(
    std::span<const VertexInvocation> invocations, const VertexStage& stage) {
    if (invocations.empty() || invocations.size() > Virtual::Width || stage.user_data.size() > 16 ||
        stage.input_vgprs > 3)
        return std::nullopt;
    WorkgroupState group(static_cast<Word>(invocations.size()), 0);
    auto& wave = group.Waves()[0];
    for (Word s = 0; s < stage.user_data.size(); ++s)
        wave.SetScalar(s, stage.user_data[s]);
    for (Word lane = 0; lane < invocations.size(); ++lane) {
        const auto& input = invocations[lane];
        if (input.identity != invocations[0].identity)
            return std::nullopt;
        wave.SetVector(0, lane, input.vertex);
        if (stage.input_vgprs >= 1)
            wave.SetVector(1, lane, stage.step_rate0 ? input.instance / stage.step_rate0 : 0);
        if (stage.input_vgprs >= 2)
            wave.SetVector(2, lane, stage.step_rate1 ? input.instance / stage.step_rate1 : 0);
        if (stage.input_vgprs >= 3)
            wave.SetVector(3, lane, input.instance);
    }
    return group;
}

inline std::optional<Fragment::Point> CenterPoint(const Fragment::QuadLane& lane) {
    const Fragment::Point p{std::int64_t{lane.x} * Fragment::Subpixel + Fragment::Subpixel / 2,
                            std::int64_t{lane.y} * Fragment::Subpixel + Fragment::Subpixel / 2};
    if (!Fragment::ValidPoint(p))
        return std::nullopt;
    return p;
}

inline std::optional<Word> BuiltinValue(FragmentBuiltin kind, const Fragment::QuadLane& lane,
                                        const ClippedTriangle& tri, bool front,
                                        Word layer, Word sample_id,
                                        std::optional<Fragment::Point> position = std::nullopt) {
    if (kind == FragmentBuiltin::Zero)
        return 0;
    if (kind == FragmentBuiltin::Coverage)
        return lane.coverage;
    if (kind == FragmentBuiltin::FrontFaceInteger)
        return Word{front};
    if (kind == FragmentBuiltin::FrontFaceFloat)
        return std::bit_cast<Word>(front ? 1.f : -1.f);
    if (kind == FragmentBuiltin::Ancillary) {
        // LowerPackedAncillary extracts the Liverpool sample ID from bits
        // 8..11 and the layer index from bits 16..26. Keep the untouched
        // fields zero, as the native Layer/SampleId built-ins do.
        if (layer > 0x7ffu || sample_id > 0xfu)
            return std::nullopt;
        return (layer << 16u) | (sample_id << 8u);
    }
    double value{};
    if (kind == FragmentBuiltin::PositionX)
        value = position ? double(position->x) / Fragment::Subpixel : lane.x + 0.5;
    else if (kind == FragmentBuiltin::PositionY)
        value = position ? double(position->y) / Fragment::Subpixel : lane.y + 0.5;
    else if (kind == FragmentBuiltin::PositionZ || kind == FragmentBuiltin::PositionW) {
        auto weights = position ? Fragment::Barycentric(tri.raster, *position)
                                : std::optional{lane.center_weights};
        if (!weights)
            return std::nullopt;
        for (Word i = 0; i < 3; ++i) {
            const auto source = tri.raster.source_indices[i];
            const auto& vertex = tri.raster.vertices[i];
            value += (*weights)[source] *
                     (kind == FragmentBuiltin::PositionZ ? vertex.depth : vertex.reciprocal_w);
        }
        if (kind == FragmentBuiltin::PositionW) {
            if (value == 0)
                return std::nullopt;
            value = 1.0 / value;
        }
    } else {
        return std::nullopt;
    }
    const float rounded = static_cast<float>(value);
    if (!std::isfinite(rounded))
        return std::nullopt;
    return std::bit_cast<Word>(rounded);
}

inline std::optional<WorkgroupState> PrepareDrawFragment(
    std::span<const Fragment::QuadRecord> quads, const Fragment::FragmentWave& wave,
    const std::array<VertexOutput, 3>& vertices, const ClippedTriangle& triangle,
    const FragmentStage& stage, const DrawRasterState& raster, bool front_face,
    const VertexOutput* flat_override) {
    auto group = PrepareFragmentState(quads, wave, stage.user_data, false, stage.lds_bytes);
    if (!group)
        return std::nullopt;
    auto& state = group->Waves()[0];
    std::array<bool, Virtual::VectorRegisters> used{};
    for (const auto& input : stage.builtins) {
        if (input.vgpr >= Virtual::VectorRegisters || used[input.vgpr])
            return std::nullopt;
        used[input.vgpr] = true;
        for (Word q = 0; q < wave.quad_count; ++q) {
            for (Word lane = 0; lane < 4; ++lane) {
                const auto& record = quads[wave.first_quad + q].lanes[lane];
                std::optional<Fragment::Point> position;
                if (input.kind >= FragmentBuiltin::PositionX &&
                    input.kind <= FragmentBuiltin::PositionW) {
                    if (input.upper_left) {
                        position = Fragment::Point{
                            std::int64_t{record.x} * Fragment::Subpixel,
                            std::int64_t{record.y} * Fragment::Subpixel};
                    } else if (input.location != SampleLocation::Center) {
                        position = InterpolationPoint(
                            record, {0, 0, 0, Fragment::Interpolation::Linear, input.location,
                                     raster.SampleIterations() > 1 ? wave.context.sample_group : 0u},
                            Fragment::SamplePositionsForLane(raster.samples,
                                                            raster.per_lane_samples, lane));
                        if (!position)
                            return std::nullopt;
                    }
                }
                const auto value = BuiltinValue(
                    input.kind, record, triangle, front_face, wave.context.layer,
                    wave.context.sample_group, position);
                if (!value)
                    return std::nullopt;
                state.SetVector(input.vgpr, q * 4 + lane, *value);
            }
        }
    }
    if (!BindVintrpInputs(state, quads, wave, vertices, triangle, stage.attributes,
                          stage.barycentrics, raster.samples, stage.m0, used,
                          raster.per_lane_samples,
                          raster.SampleIterations() > 1
                              ? std::optional<Word>{wave.context.sample_group}
                              : std::nullopt,
                          flat_override))
        return std::nullopt;
    if (stage.sprite &&
        !BindPointSpriteInputs(state, quads, wave, triangle, *stage.sprite, used,
                               raster.samples, raster.per_lane_samples,
                               raster.SampleIterations() > 1
                                   ? std::optional<Word>{wave.context.sample_group}
                                   : std::nullopt))
        return std::nullopt;
    return group;
}

// A host-side scheduler for resumable graphics invocations. A slice
// always retains the exact wave PC, LDS, register and private resource
// state. It does not imply any guest ordering or visibility guarantee.
// Those remain the responsibility of the resource domain and the caller
// that establishes a complete synchronization participant set.
class DrawWaveSchedule {
public:
    static constexpr Word DefaultSlice = 4096;
    static constexpr Word MaxGroups = 65536;

    struct Slice {
        Word group{};
        Word budget{};
    };

    static std::optional<DrawWaveSchedule> Create(Word groups, Word budget,
                                                  Word quantum = DefaultSlice,
                                                  bool ordered_groups = false) {
        if (!groups || groups > MaxGroups || !budget || !quantum)
            return std::nullopt;
        DrawWaveSchedule schedule;
        schedule.quantum = quantum;
        schedule.ordered_groups = ordered_groups;
        schedule.remaining = groups;
        schedule.groups.resize(groups, Group{budget, Virtual::Status::Advanced});
        return schedule;
    }

    bool Done() const { return remaining == 0 && !failed; }
    Virtual::Status Result() const {
        if (failed)
            return failure;
        return Done() ? Virtual::Status::Halted : Virtual::Status::Advanced;
    }

    // One slice outstanding at a time. The callback may dispatch Vulkan,
    // or run a CPU group; either way no other invocation is issued until
    // its result and shared snapshot have been observed.
    std::optional<Slice> Next() {
        if (failed || Done() || pending)
            return std::nullopt;
        if (ordered_groups) {
            while (groups[cursor].status == Virtual::Status::Halted)
                cursor = (cursor + 1) % static_cast<Word>(groups.size());
            auto& group = groups[cursor];
            if (!group.budget) {
                Fail(Virtual::Status::BudgetExhausted);
                return std::nullopt;
            }
            pending = Slice{cursor, std::min(quantum, group.budget)};
            return pending;
        }
        for (Word i = 0; i < groups.size(); ++i) {
            const Word index = cursor;
            cursor = (cursor + 1) % static_cast<Word>(groups.size());
            auto& group = groups[index];
            if (group.status == Virtual::Status::Halted)
                continue;
            if (!group.budget) {
                Fail(Virtual::Status::BudgetExhausted);
                return std::nullopt;
            }
            pending = Slice{index, std::min(quantum, group.budget)};
            return pending;
        }
        Fail(Virtual::Status::InvalidProgram);
        return std::nullopt;
    }

    bool Observe(Slice slice, Virtual::Status status) {
        if (failed || !pending || pending->group != slice.group ||
            pending->budget != slice.budget)
            return false;
        pending.reset();
        auto& group = groups[slice.group];
        group.budget -= slice.budget;
        group.status = status;
        if (status == Virtual::Status::Halted) {
            --remaining;
            if (ordered_groups)
                cursor = (cursor + 1) % static_cast<Word>(groups.size());
        } else if (status != Virtual::Status::BudgetExhausted || !group.budget) {
            Fail(status == Virtual::Status::Advanced ? Virtual::Status::InvalidProgram : status);
        }
        return true;
    }

    template <typename ExecuteSlice>
    Virtual::Status Run(ExecuteSlice&& execute) {
        while (const auto slice = Next()) {
            if (!Observe(*slice, execute(*slice))) {
                Fail(Virtual::Status::InvalidProgram);
                break;
            }
        }
        return pending ? Virtual::Status::InvalidProgram : Result();
    }

private:
    struct Group {
        Word budget{};
        Virtual::Status status{};
    };
    void Fail(Virtual::Status status) {
        failed = true;
        failure = status;
    }
    std::vector<Group> groups;
    std::optional<Slice> pending;
    Word quantum{}, cursor{}, remaining{};
    bool ordered_groups{}, failed{};
    Virtual::Status failure = Virtual::Status::InvalidProgram;
};

// Explicit synchronized participant set. Unlike ordinary graphics
// replay, these groups share one dispatch-style GWS/GDS backing and
// cannot publish independently. This is a private execution primitive;
// the renderer must establish the PS4 participant/allocation contract
// before selecting it for a real graphics stage.
class DrawSynchronizedBatch {
public:
    static constexpr std::uint64_t MaxCheckpointBytes = 256ull * 1024 * 1024;
    // This opt-in supplies a serial memory schedule certified by the
    // caller. GWS alone does not prove arbitrary VMEM ordering.
    enum class SharedMemoryOrder { ReadOnly, CallerCertified, ProveIndependent };
    // These are adapter-supplied VMEM visibility certificates, not
    // conclusions drawn from LGKM draining or the GWS opcode alone.
    enum class FenceKind { Workgroup, Dispatch, Release, Acquire };
    struct MemoryFence {
        Word group{}, pc{};
        FenceKind kind{};
    };
    struct Output {
        std::vector<std::vector<Word>> groups;
        std::vector<Word> gds;
        std::vector<std::vector<Word>> stage_outputs;
        std::vector<Word> shared_resources;
        std::vector<Word> gws_state;
    };

    static std::optional<DrawSynchronizedBatch> Create(
        std::span<const WorkgroupState> participants, Virtual::GwsPartition partition,
        std::span<const Word> gds = {}, std::uint64_t checkpoint_limit = MaxCheckpointBytes,
        ReadOnlyBufferSet immutable = {}, std::span<const ReadOnlyBufferSet> stage_scratch = {},
        SharedMemoryOrder order = SharedMemoryOrder::ReadOnly,
        std::span<const Word> gws_initial = {}, bool ordered_participants = false,
        std::array<Word, 4> gds_descriptor = {}) {
        using namespace Virtual;
        if (participants.empty() || participants.size() > GwsMaxGroups ||
            gds.size() > MaxGdsWords || !partition.Valid() ||
            !ValidGdsRangeDescriptor(gds_descriptor, static_cast<Word>(gds.size())) ||
            (!stage_scratch.empty() && stage_scratch.size() != participants.size()) ||
            !ValidateSharedResources(immutable, order))
            return std::nullopt;
        DrawSynchronizedBatch batch;
        batch.shared_order = order;
        batch.ordered_participants = ordered_participants;
        batch.shared_bindings.assign(immutable.bindings.begin(), immutable.bindings.end());
        const bool shared_trace = std::ranges::any_of(immutable.bindings, [](const auto& binding) {
            return binding.kind == Virtual::ResourceKind::DrawBufferTrace;
        });
        const Word waves = static_cast<Word>(participants.front().Waves().size());
        const Word count = static_cast<Word>(participants.size());
        auto sync = MakeGwsStorage(count, waves, partition);
        if (sync.empty() || (!gws_initial.empty() &&
                             !ImportGwsPersistentState(gws_initial, sync)))
            return std::nullopt;
        // The backing is stored only once, not duplicated into each
        // checkpoint. Its synchronization metadata is never returned
        // to the guest or included in the GDS writeback.
        const auto bytes = (std::uint64_t{sync.size()} + gds.size() * 4ull +
                            immutable.storage.size() +
                            (order == SharedMemoryOrder::ProveIndependent && !shared_trace
                                 ? DrawTraceWords : 0u)) *
                           sizeof(Word);
        if (bytes > checkpoint_limit)
            return std::nullopt;
        checkpoint_limit -= bytes;
        batch.gds_words = static_cast<Word>(gds.size());
        if (!gds.empty()) {
            batch.storage.resize(gds.size() * 4);
            std::ranges::copy(gds, batch.storage.begin());
            batch.bindings.push_back({gds_descriptor, 0, batch.gds_words, 0,
                                      ResourceKind::GdsDispatchSnapshot});
        }
        batch.immutable_first = static_cast<Word>(batch.storage.size());
        batch.immutable_words = static_cast<Word>(immutable.storage.size());
        for (auto binding : immutable.bindings) {
            binding.first += batch.immutable_first;
            batch.bindings.push_back(binding);
        }
        batch.storage.insert(batch.storage.end(), immutable.storage.begin(), immutable.storage.end());
        batch.sync_first = static_cast<Word>(batch.storage.size());
        batch.bindings.push_back({{}, batch.sync_first, static_cast<Word>(sync.size()), 0,
                                  ResourceKind::GwsSnapshot});
        batch.storage.insert(batch.storage.end(), sync.begin(), sync.end());
        if (!Gpu::RawBindingsFit(batch.bindings, batch.storage.size()))
            return std::nullopt;
        for (std::size_t i = 0; i < participants.size(); ++i) {
            const auto& group = participants[i];
            if (!group.IsValid() || group.Waves().size() != waves)
                return std::nullopt;
            const Word n = group.InvocationCount();
            const Word lds = static_cast<Word>(group.LdsWords());
            const Word words = Gpu::GroupWords(n, lds);
            if (!words || std::uint64_t{words} * sizeof(Word) > checkpoint_limit)
                return std::nullopt;
            checkpoint_limit -= std::uint64_t{words} * sizeof(Word);
            auto packed = Gpu::PackWorkgroup(n, group, Status::Advanced);
            if (packed.size() != words)
                return std::nullopt;
            Group checkpoint{n, lds, std::move(packed)};
            if (!stage_scratch.empty() &&
                !batch.CaptureScratch(checkpoint, stage_scratch[i], checkpoint_limit))
                return std::nullopt;
            const auto slice_bindings = batch.SliceBindings(checkpoint);
            if (!Gpu::RawBindingsFit(slice_bindings, batch.SliceStorageWords(checkpoint)))
                return std::nullopt;
            const auto header_bytes = std::uint64_t{slice_bindings.size()} *
                                      Gpu::RawBufferHeader * sizeof(Word);
            if (header_bytes > checkpoint_limit)
                return std::nullopt;
            checkpoint_limit -= header_bytes;
            batch.groups.push_back(std::move(checkpoint));
        }
        return batch;
    }

    template <typename ExecuteSlice>
    std::optional<Output> Execute(std::span<const Virtual::Instruction> code, Word budget,
                                  Word quantum, ExecuteSlice&& execute,
                                  std::span<const MemoryFence> fences = {}) {
        return ExecutePrograms(std::span{&code, 1}, budget, quantum, execute, fences);
    }

    // Different shader stages need not have identical instruction
    // streams. A certified participant set can share synchronization
    // state while retaining an independent program and PC per group.
    // A single code span broadcasts the same program to every group.
    template <typename ExecuteSlice>
    std::optional<Output> ExecutePrograms(
        std::span<const std::span<const Virtual::Instruction>> codes, Word budget,
        Word quantum, ExecuteSlice&& execute, std::span<const MemoryFence> fences = {}) {
        using namespace Virtual;
        if (started || (codes.size() != 1 && codes.size() != groups.size()) ||
            (!fences.empty() && !Proving()) || !ValidateFencePlan(codes, fences))
            return std::nullopt;
        started = true;
        std::vector<std::vector<Word>> programs;
        programs.reserve(codes.size());
        std::uint64_t program_bytes = 0;
        for (const auto code : codes) {
            if (code.empty() || code.size() > std::numeric_limits<Word>::max() ||
                code.size() > (MaxCheckpointBytes - program_bytes) /
                                  (Gpu::InstructionWords * sizeof(Word)))
                return std::nullopt;
            auto packed = Gpu::PackProgram(code);
            if (packed.empty())
                return std::nullopt;
            program_bytes += std::uint64_t{packed.size()} * sizeof(Word);
            programs.push_back(std::move(packed));
        }
        // Observe each instruction in proof mode. This makes an
        // intermediate store observable to the ownership validator and
        // avoids unbounded trace accumulation across a polling slice.
        auto schedule = DrawWaveSchedule::Create(static_cast<Word>(groups.size()), budget,
                                                 Proving() && quantum ? 1u : quantum,
                                                 ordered_participants);
        if (!schedule)
            return std::nullopt;
        DrawBufferCoherence buffer_domain;
        DrawExactCoherence image_domain;
        if (Proving() && !RegisterSharedDomains(buffer_domain, image_domain))
            return std::nullopt;
        std::array<Word, GwsMaxResources> tokens{};
        const auto status = schedule->Run([&](auto slice) {
            auto& group = groups[slice.group];
            const std::size_t code_index = codes.size() == 1 ? 0 : slice.group;
            const auto code = codes[code_index];
            const auto& program = programs[code_index];
            const auto owner = Proving() ? SliceOwner(group, slice.group) : std::optional<Word>{0};
            if (!owner)
                return Status::InvalidProgram;
            auto packed = group.words;
            const std::size_t group_words = packed.size();
            const auto slice_bindings = SliceBindings(group);
            auto slice_storage = storage;
            slice_storage.insert(slice_storage.end(), group.scratch.begin(), group.scratch.end());
            if (Proving() && !HasSharedTrace())
                slice_storage.resize(slice_storage.size() + DrawTraceWords, 0);
            if (!Gpu::AppendRawBuffers(packed, slice_bindings, slice_storage))
                return Status::InvalidProgram;
            const Gpu::Dispatch dispatch{Gpu::AbiVersion, 1, group.invocations, group.lds_words,
                static_cast<Word>(code.size()), slice.budget, static_cast<Word>(slice_storage.size()),
                0, static_cast<Word>(slice_bindings.size()), slice.group + 1};
            const auto headers = std::vector<Word>(packed.begin() + group_words,
                packed.begin() + group_words + slice_bindings.size() * Gpu::RawBufferHeader);
            if (!execute(dispatch, std::span<const Word>{program}, std::span<Word>{packed}) ||
                packed[0] > static_cast<Word>(Status::ResourceUnavailable) ||
                !std::ranges::equal(headers, std::span{packed}.subspan(group_words, headers.size())))
                return Status::InvalidProgram;
            const auto data = std::span{packed}.last(slice_storage.size());
            const auto shared = data.first(storage.size());
            const auto resources = shared.subspan(immutable_first, immutable_words);
            const auto before = std::span{storage}.subspan(immutable_first, immutable_words);
            if (shared_order == SharedMemoryOrder::ReadOnly) {
                if (!std::ranges::equal(resources, before))
                    return Status::InvalidProgram;
            } else {
                // Validate against a private copy. AcceptOutput must never
                // mutate the live domain, including on an invalid slice.
                std::vector<Word> checked(before.begin(), before.end());
                if (!ReadOnlyBufferSet{shared_bindings, checked, checked}.AcceptOutput(resources) ||
                    !std::ranges::equal(checked, resources))
                    return Status::InvalidProgram;
            }
            const auto result = static_cast<Status>(packed[0]);
            if (result == Status::Halted || result == Status::BudgetExhausted) {
                const auto scratch = data.subspan(storage.size(), group.scratch.size());
                if (!ReadOnlyBufferSet{group.scratch_bindings, group.scratch}
                         .AcceptOutput(scratch, group.output))
                    return Status::InvalidProgram;
                if (Proving()) {
                    const auto trace_binding = SharedTraceBinding();
                    std::size_t trace_first = 0;
                    std::span<const Word> trace;
                    if (trace_binding) {
                        trace_first = std::size_t{immutable_first} + trace_binding->first;
                        if (trace_first > shared.size() ||
                            DrawTraceWords > shared.size() - trace_first)
                            return Status::InvalidProgram;
                        trace = shared.subspan(trace_first, DrawTraceWords);
                    } else {
                        trace = data.last(DrawTraceWords);
                    }
                    if (!ValidateIndependentSlice(buffer_domain, image_domain,
                            slice_bindings, shared, trace, *owner))
                        return Status::ConflictingWrites;
                    if (!fences.empty()) {
                        if (trace[0])
                            InvalidateTokens(tokens, *owner);
                        ObserveMemoryFence(buffer_domain, image_domain, tokens, codes, fences,
                                           slice.group, *owner, packed, shared);
                    }
                    if (trace_binding)
                        std::ranges::fill(shared.subspan(trace_first, DrawTracePayloadWords), 0u);
                }
                std::ranges::copy(std::span{packed}.first(group_words), group.words.begin());
                std::ranges::copy(shared, storage.begin());
                std::ranges::copy(scratch, group.scratch.begin());
            }
            return result;
        });
        if (status != Status::Halted ||
            !GwsQuiescent(std::span{storage}.subspan(sync_first)))
            return std::nullopt;
        Output output;
        output.groups.reserve(groups.size());
        output.stage_outputs.reserve(groups.size());
        for (auto& group : groups) {
            output.groups.push_back(std::move(group.words));
            output.stage_outputs.push_back(std::move(group.output));
        }
        output.gds.assign(storage.begin(), storage.begin() + gds_words);
        const auto resources = std::span{storage}.subspan(immutable_first, immutable_words);
        output.shared_resources.assign(resources.begin(), resources.end());
        if (!gws_initial.empty()) {
            output.gws_state.assign(gws_initial.begin(), gws_initial.end());
            if (!ExportGwsPersistentState(std::span{storage}.subspan(sync_first),
                                          output.gws_state))
                return std::nullopt;
        }
        return output;
    }

    // Reference execution uses the same checkpoint protocol and private
    // resource layout. Validate that the supplied CPU participants match
    // the captured initial state before any slice is issued.
    std::optional<Output> ExecuteReference(
        std::span<const WorkgroupState> participants, std::span<const Virtual::Instruction> code,
        Word budget, Word quantum, std::span<const MemoryFence> fences = {}) {
        return ExecuteReferencePrograms(participants, std::span{&code, 1}, budget, quantum, fences);
    }

    std::optional<Output> ExecuteReferencePrograms(
        std::span<const WorkgroupState> participants,
        std::span<const std::span<const Virtual::Instruction>> codes, Word budget, Word quantum,
        std::span<const MemoryFence> fences = {}) {
        using namespace Virtual;
        if (started || participants.size() != groups.size() ||
            (codes.size() != 1 && codes.size() != groups.size()))
            return std::nullopt;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (Gpu::PackWorkgroup(groups[i].invocations, participants[i], Status::Advanced) !=
                groups[i].words)
                return std::nullopt;
        }
        std::vector<WorkgroupState> states(participants.begin(), participants.end());
        return ExecutePrograms(codes, budget, quantum, [&](const Gpu::Dispatch& dispatch,
                                                 std::span<const Word>, std::span<Word> packed) {
            const Word index = dispatch.gds_group - 1;
            auto& state = states[index];
            const auto group_words = groups[index].words.size();
            const auto& group = groups[index];
            const auto data = packed.last(SliceStorageWords(group));
            std::vector<RawBufferView> views;
            for (const auto& binding : SliceBindings(group)) {
                views.push_back({binding.descriptor,
                    data.subspan(binding.first, ReadOnlyBufferSet::StorageWords(binding)),
                    binding.sgpr, binding.kind, binding.scalar_readable, dispatch.gds_group,
                    binding.read_only, binding.image_alias});
            }
            const auto status = state.Run(codes[codes.size() == 1 ? 0 : index], dispatch.budget, views);
            const auto result = Gpu::PackWorkgroup(dispatch.invocations, state, status);
            if (result.size() != group_words)
                return false;
            std::ranges::copy(result, packed.begin());
            return true;
        }, fences);
    }

private:
    using FenceTokens = std::array<Word, Virtual::GwsMaxResources>;

    static bool FenceInstruction(const Virtual::Instruction& inst, FenceKind kind) {
        using namespace Virtual;
        switch (kind) {
        case FenceKind::Workgroup:
            return inst.op == Op::Barrier;
        case FenceKind::Dispatch:
            return IsGwsMemoryBarrier(inst);
        case FenceKind::Release:
            return inst.op == Op::Gws && DecodeGwsFunction(inst.imm) == GwsFunction::Signal &&
                   (inst.imm & GwsDrainsGds);
        case FenceKind::Acquire:
            return inst.op == Op::Gws && DecodeGwsFunction(inst.imm) == GwsFunction::Acquire;
        }
        return false;
    }

    bool ValidateFencePlan(std::span<const std::span<const Virtual::Instruction>> codes,
                           std::span<const MemoryFence> fences) const {
        if (fences.size() > 65536)
            return false;
        std::optional<std::pair<Word, Word>> previous;
        for (const auto& fence : fences) {
            if (fence.group >= groups.size())
                return false;
            const auto code = codes[codes.size() == 1 ? 0 : fence.group];
            const auto key = std::pair{fence.group, fence.pc};
            if (fence.pc >= code.size() || !FenceInstruction(code[fence.pc], fence.kind) ||
                (previous && *previous >= key))
                return false;
            previous = key;
        }
        return true;
    }

    static bool HasFence(std::span<const MemoryFence> fences, Word group, Word pc, FenceKind kind) {
        const auto key = std::pair{group, pc};
        const auto found = std::ranges::lower_bound(fences, key, {},
            [](const MemoryFence& f) { return std::pair{f.group, f.pc}; });
        return found != fences.end() && found->group == group && found->pc == pc &&
               found->kind == kind;
    }

    static void InvalidateTokens(FenceTokens& tokens, Word owner) {
        for (auto& token : tokens)
            if (token == owner)
                token = 0;
    }

    void ObserveMemoryFence(const DrawBufferCoherence& buffers, const DrawExactCoherence& images,
                            FenceTokens& tokens,
                            std::span<const std::span<const Virtual::Instruction>> codes,
                            std::span<const MemoryFence> fences, Word index, Word owner,
                            std::span<const Word> packed, std::span<const Word> shared) const {
        using namespace Virtual;
        const auto& group = groups[index];
        const Word wave = (owner - 1) % GwsMaxWaves;
        const Word base = Gpu::HeaderWords + wave * Gpu::WaveWords;
        const Word pc = group.words[base + Gpu::Pc];
        const auto code = codes[codes.size() == 1 ? 0 : index];
        if (pc >= code.size())
            return;
        const auto& inst = code[pc];
        const auto reset = [&] {
            buffers.ResetAccessHistory();
            images.ResetAccessHistory();
            tokens.fill(0);
        };
        // A local barrier orders only its actual workgroup cohort.
        // Other groups retain their complete unordered history.
        if (inst.op == Op::Barrier &&
            HasFence(fences, index, pc, FenceKind::Workgroup) &&
            packed[2] != group.words[2]) {
            const Word waves = Gpu::WaveCount(group.invocations);
            for (Word w = 0; w < waves; ++w) {
                const Word at = Gpu::HeaderWords + w * Gpu::WaveWords;
                if (group.words[at + Gpu::Halted] || group.words[at + Gpu::Pc] != pc ||
                    (w != wave && !group.words[at + Gpu::Waiting]) ||
                    packed[at + Gpu::Pc] != pc + 1 || packed[at + Gpu::Waiting])
                    return;
            }
            if (groups.size() == 1) {
                reset();
            } else {
                buffers.FenceAccessGroup(index + 1);
                images.FenceAccessGroup(index + 1);
                for (Word w = 0; w < waves; ++w)
                    InvalidateTokens(tokens, index * GwsMaxWaves + w + 1);
            }
            return;
        }
        if (inst.op != Op::Gws || !group.words[base + Gpu::M0Defined] ||
            !(group.words[base + Gpu::Exec] | group.words[base + Gpu::Exec + 1]))
            return;
        const auto before = std::span{storage}.subspan(sync_first);
        const auto after = shared.subspan(sync_first);
        const Word relative = GwsRelativeResource(group.words[base + Gpu::M0], Word(inst.imm & 63u));
        if (!GwsStorageHeaderValid(before) || !GwsStorageHeaderValid(after) ||
            relative >= before[2] || !GwsPartition{before[4], before[2]}.Contains(before[4] + relative))
            return;
        const Word rid = before[4] + relative;
        const auto old = before.subspan(GwsResourceBase + rid * GwsResourceWords, GwsResourceWords);
        const auto next = after.subspan(GwsResourceBase + rid * GwsResourceWords, GwsResourceWords);
        const Word waves = before[1];
        const Word self = index * waves + wave;
        const bool retired = packed[base + Gpu::Pc] == pc + 1;
        const auto fn = DecodeGwsFunction(inst.imm);
        if (fn == GwsFunction::Barrier) {
            tokens[rid] = 0;
            // Check the actual release, not a nominal barrier count.
            // Every other wave must be parked in this exact generation,
            // and its own program PC must carry a VMEM certificate.
            if (!retired || !(inst.imm & GwsDrainsGds) ||
                !HasFence(fences, index, pc, FenceKind::Dispatch) ||
                old[2] == std::numeric_limits<Word>::max() || next[2] != old[2] + 1 ||
                old[3] != before[0] * waves - 1 ||
                !GwsAllPeersDrained(before, self, rid, old[2]))
                return;
            for (Word peer = 0; peer < before[0] * waves; ++peer) {
                if (peer == self)
                    continue;
                const auto waiter = before.subspan(GwsWaitBase + peer * GwsWaitWords, GwsWaitWords);
                if (!HasFence(fences, peer / waves, waiter[3], FenceKind::Dispatch))
                    return;
            }
            reset();
            return;
        }
        if (fn == GwsFunction::Acquire) {
            if (!retired)
                return;
            const Word producer = tokens[rid];
            tokens[rid] = 0;
            if (waves != 1 || !producer || producer == owner ||
                !HasFence(fences, index, pc, FenceKind::Acquire) ||
                old[0] != Word(GwsResourceMode::Semaphore) || old[1] != 1 ||
                old[2] != (producer - 1) / GwsMaxWaves + 1 || next[1] || next[2])
                return;
            // Do not order any shared/unknown owner, or any producer
            // whose accesses advanced after its release. Invalidate its
            // other tokens and the receiver's earlier release tokens.
            InvalidateTokens(tokens, producer);
            InvalidateTokens(tokens, owner);
            buffers.TransferAccessOwner(producer, owner);
            images.TransferAccessOwner(producer, owner);
            return;
        }
        // INIT, bulk signal, release-all, and ambiguous token producers
        // must not leave a stale release certificate behind.
        tokens[rid] = 0;
        if (fn == GwsFunction::Signal && retired && waves == 1 && !old[1] &&
            next[0] == Word(GwsResourceMode::Semaphore) && next[1] == 1 &&
            next[2] == index + 1 && HasFence(fences, index, pc, FenceKind::Release))
            tokens[rid] = owner;
    }

    static bool ValidateSharedResources(ReadOnlyBufferSet resources, SharedMemoryOrder order) {
        using Kind = Virtual::ResourceKind;
        if (!resources.Valid() || resources.capture_context || resources.coherence ||
            resources.exact_coherence || resources.gds_group_domain)
            return false;
        if (order == SharedMemoryOrder::ReadOnly) {
            return resources.ParallelReadOnly() &&
                   std::ranges::none_of(resources.bindings, [](const auto& binding) {
                       return Virtual::IsGdsSnapshot(binding.kind) ||
                              binding.kind == Kind::GwsSnapshot;
                   });
        }
        if (order != SharedMemoryOrder::CallerCertified &&
            order != SharedMemoryOrder::ProveIndependent)
            return false;
        // Shared VMEM storage must already be a canonical snapshot.
        // Do not silently synthesize coherence for separate physical
        // allocations or for scalar/typed aliases we cannot prove.
        bool buffer_write = false, image_write = false, scalar = false;
        bool buffer = false, image = false;
        std::vector<const Gpu::RawBinding*> buffers;
        using Flat = Virtual::FlatImageSnapshot;
        struct Image {
            Flat::Descriptor descriptor, backing;
            const Gpu::RawBinding* binding;
        };
        std::vector<Image> images;
        for (std::size_t i = 0; i < resources.bindings.size(); ++i) {
            const auto& binding = resources.bindings[i];
            switch (binding.kind) {
            case Kind::Buffer: {
                if (!binding.draw_write && !Gpu::ParallelReadOnlyBinding(binding))
                    return false;
                buffer = true;
                buffer_write |= binding.draw_write;
                scalar |= binding.scalar_readable;
                const auto base = ReadOnlyBufferSet::BufferBase(binding);
                const auto end = base + std::uint64_t{binding.count} * sizeof(Word);
                if (end > Virtual::BufferAddressLimit)
                    return false;
                for (const auto* other : buffers) {
                    const auto other_base = ReadOnlyBufferSet::BufferBase(*other);
                    const auto other_end = other_base +
                                           std::uint64_t{other->count} * sizeof(Word);
                    if (base < other_end && other_base < end &&
                        (binding.draw_write || other->draw_write) &&
                        !ReadOnlyBufferSet::SameBufferMapping(binding, *other))
                        return false;
                }
                buffers.push_back(&binding);
                break;
            }
            case Kind::ImageLow:
            case Kind::ImageWriteLow: {
                image = true;
                image_write |= binding.kind == Kind::ImageWriteLow;
                const auto descriptor = DrawExactCoherence::Image(binding, resources.bindings[++i])
                                            .descriptor;
                images.push_back({descriptor, Flat::CoherentBackingDescriptor(descriptor), &binding});
                break;
            }
            case Kind::ScalarMemory:
                scalar = true;
                break;
            case Kind::DrawBufferTrace:
                if (order != SharedMemoryOrder::ProveIndependent || !binding.draw_write ||
                    binding.count != Virtual::DrawTraceWords)
                    return false;
                break;
            default:
                return false;
            }
        }
        if ((buffer_write && (image || scalar)) || (image_write && (buffer || scalar)))
            return false;
        if (image_write) {
            for (std::size_t i = 0; i < images.size(); ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    const auto& a = images[i];
                    const auto& b = images[j];
                    // Without physical allocation ranges, distinct raw
                    // backing descriptors are not certified disjoint.
                    if (a.backing != b.backing)
                        return false;
                    if (a.descriptor == b.descriptor &&
                        a.binding->first == b.binding->first &&
                        a.binding->count == b.binding->count)
                        continue;
                    // Identical descriptors must share one physical
                    // snapshot, including read-only aliases. Distinct
                    // backing ranges cannot be silently reconciled.
                    if (a.descriptor == b.descriptor)
                        return false;
                    if (!a.binding->image_alias || !b.binding->image_alias)
                        return false;
                }
            }
        }
        std::vector<Word> checked(resources.storage.begin(), resources.storage.end());
        return ReadOnlyBufferSet{resources.bindings, checked, checked}.AcceptOutput(resources.storage);
    }

    struct Group {
        Word invocations{}, lds_words{};
        std::vector<Word> words;
        std::vector<Gpu::RawBinding> scratch_bindings;
        std::vector<Word> scratch, output;
    };
    bool Proving() const { return shared_order == SharedMemoryOrder::ProveIndependent; }
    const Gpu::RawBinding* SharedTraceBinding() const {
        const auto found = std::ranges::find(shared_bindings, Virtual::ResourceKind::DrawBufferTrace,
                                              &Gpu::RawBinding::kind);
        return found == shared_bindings.end() ? nullptr : &*found;
    }
    bool HasSharedTrace() const { return SharedTraceBinding() != nullptr; }

    // The VM executes exactly one runnable logical wave per proof slice.
    // Derive its identity from the pre-slice scheduler checkpoint. The
    // cursor and S_BARRIER wait flags are part of the existing word ABI.
    // Do not equate a logical wave with a Vulkan subgroup.
    static std::optional<Word> SliceOwner(const Group& group, Word index) {
        using namespace Virtual;
        const Word count = Gpu::WaveCount(group.invocations);
        if (!count || count > GwsMaxWaves || index >= GwsMaxGroups ||
            group.words.size() < Gpu::HeaderWords + count * Gpu::WaveWords ||
            group.words[1] >= count)
            return std::nullopt;
        const Word cursor = group.words[1];
        for (Word i = 0; i < count; ++i) {
            const Word wave = (cursor + i) % count;
            const auto base = Gpu::HeaderWords + wave * Gpu::WaveWords;
            const Word halted = group.words[base + Gpu::Halted];
            const Word waiting = group.words[base + Gpu::Waiting];
            if (halted > 1 || waiting > 1 || (halted && waiting))
                return std::nullopt;
            if (!halted && !waiting)
                return index * GwsMaxWaves + wave + 1;
        }
        // A valid VM checkpoint resolves a fully arrived S_BARRIER
        // before yielding. If no runnable wave remains, do not guess
        // which instruction a malformed checkpoint will execute.
        return std::nullopt;
    }

    std::size_t SliceStorageWords(const Group& group) const {
        return storage.size() + group.scratch.size() +
               (Proving() && !HasSharedTrace() ? Virtual::DrawTraceWords : 0u);
    }

    bool RegisterSharedDomains(DrawBufferCoherence& buffers, DrawExactCoherence& images) {
        using namespace Virtual;
        using Flat = FlatImageSnapshot;
        for (std::size_t i = 0; i < shared_bindings.size(); ++i) {
            const auto& binding = shared_bindings[i];
            auto words = std::span{storage}.subspan(immutable_first + binding.first, binding.count);
            if (binding.kind == ResourceKind::Buffer) {
                if (!buffers.Register(ReadOnlyBufferSet::BufferBase(binding), words, binding.draw_write))
                    return false;
            } else if (binding.kind == ResourceKind::ImageLow ||
                       binding.kind == ResourceKind::ImageWriteLow) {
                const auto key = DrawExactCoherence::Image(binding, shared_bindings[++i]);
                const bool writable = binding.kind == ResourceKind::ImageWriteLow;
                const Word header = (words.front() & ImageSnapshotLayout::Extended) ? 4u : 2u;
                std::optional<DrawResourceAccesses::ImageView> view;
                if (binding.image_alias) {
                    const auto flat = Flat::FromDescriptor(key.descriptor, words);
                    if (!flat)
                        return false;
                    const Word mips = ((key.descriptor[3] >> 16) & 15u) + 1;
                    Word layers = (key.descriptor[4] & 8191u) + 1;
                    if (key.descriptor[3] & (1u << 25))
                        layers = std::bit_ceil(layers);
                    // ValidateSharedResources admits one physical image
                    // backing when a writer exists. Read-only images need
                    // no common physical identity or write history.
                    if (std::ranges::any_of(shared_bindings, [](const auto& b) {
                            return b.kind == ResourceKind::ImageWriteLow;
                        }))
                        view = DrawResourceAccesses::ImageView{1, mips, layers, flat->range, true};
                }
                if (!images.Register(key, words, writable, header, view))
                    return false;
            }
        }
        buffers.Seal();
        images.Seal();
        return true;
    }

    bool ValidateIndependentSlice(const DrawBufferCoherence& buffers,
                                  const DrawExactCoherence& images,
                                  std::span<const Gpu::RawBinding> slice_bindings,
                                  std::span<const Word> after, std::span<const Word> trace,
                                  Word participant) const {
        using namespace Virtual;
        if (trace.size() != DrawTraceWords ||
            !std::ranges::all_of(trace.last(DrawTracePolicyWords), [](Word word) {
                return word == 0;
            }))
            return false;
        const auto buffer_access = buffers.PrepareTrace(trace, participant);
        const auto image_access = images.PrepareImageTrace(trace, slice_bindings, storage, participant);
        if (!buffer_access || !image_access)
            return false;
        for (std::size_t i = 0; i < shared_bindings.size(); ++i) {
            const auto& binding = shared_bindings[i];
            const auto first = immutable_first + binding.first;
            const auto before = std::span{storage}.subspan(first, binding.count);
            const auto next = after.subspan(first, binding.count);
            if (binding.kind == ResourceKind::Buffer && binding.draw_write &&
                !buffers.CoversChanges(ReadOnlyBufferSet::BufferBase(binding), before, next,
                                       *buffer_access, participant))
                return false;
            if (binding.kind == ResourceKind::ImageWriteLow &&
                !images.CoversImageChanges(DrawExactCoherence::Image(binding, shared_bindings[i + 1]),
                                           before, next, *image_access, participant))
                return false;
        }
        buffers.CommitTrace(*buffer_access, participant);
        images.CommitImageTrace(*image_access, participant);
        return true;
    }

    std::vector<Gpu::RawBinding> SliceBindings(const Group& group) const {
        auto result = bindings;
        for (auto binding : group.scratch_bindings) {
            binding.first += static_cast<Word>(storage.size());
            result.push_back(binding);
        }
        if (Proving() && !HasSharedTrace())
            result.push_back({{}, static_cast<Word>(storage.size() + group.scratch.size()),
                              Virtual::DrawTraceWords, 0, Virtual::ResourceKind::DrawBufferTrace,
                              false, true});
        return result;
    }

    bool CaptureScratch(Group& group, ReadOnlyBufferSet scratch, std::uint64_t& limit) const {
        using Kind = Virtual::ResourceKind;
        if (!scratch.Valid() || scratch.MayWrite() || scratch.coherence ||
            scratch.exact_coherence || scratch.gds_group_domain ||
            scratch.storage.size() + storage.size() > Gpu::MaxGraphicsSnapshotWords)
            return false;
        std::size_t output_words = 0;
        for (const auto& binding : scratch.bindings) {
            switch (binding.kind) {
            case Kind::TessFactors:
            case Kind::GeometryStream:
            case Kind::PatchMemory:
                output_words += binding.count;
                break;
            case Kind::GeometryInput:
            case Kind::PatchMemoryRead:
                break;
            default:
                return false;
            }
        }
        const auto bytes = (std::uint64_t{scratch.storage.size()} + output_words) * sizeof(Word);
        if (bytes > limit)
            return false;
        limit -= bytes;
        group.scratch_bindings.assign(scratch.bindings.begin(), scratch.bindings.end());
        group.scratch.assign(scratch.storage.begin(), scratch.storage.end());
        group.output.resize(output_words);
        return scratch.AcceptOutput(group.scratch, group.output) &&
               Gpu::RawBindingsFit(SliceBindings(group), SliceStorageWords(group));
    }
    std::vector<Group> groups;
    std::vector<Gpu::RawBinding> bindings, shared_bindings;
    std::vector<Word> storage;
    Word sync_first{}, gds_words{}, immutable_first{}, immutable_words{};
    SharedMemoryOrder shared_order = SharedMemoryOrder::ReadOnly;
    bool ordered_participants{}, started{};
};

// Explicit, complete vertex participant set. The caller owns the
// draw-private backing and supplies the allocation/visibility contract.
// No topology is inferred from host subgroup count or raster order.
struct SynchronizedStageContract {
    Virtual::GwsPartition partition;
    std::span<const Word> wave_lanes;
    std::span<Word> gds;
    std::span<const DrawSynchronizedBatch::MemoryFence> fences{};
    Word quantum = 256;
    // Optional renderer-owned allocation domain. An omitted allocator
    // retains the isolated, dispatch-private experimental allocation.
    Virtual::GwsPartitionAllocator* allocator{};
    bool deferred_participants{};
    std::span<const Word> gws_initial{};
    std::span<Word> gws_final{};
    std::array<Word, 4> gds_descriptor{};
    // The software profile for DS_ORDERED_COUNT completes each participant
    // in creation order before advancing to the next one.
    bool ordered_gds{};
    // Ordered GDS may share that schedule with immediate GWS state updates.
    // GWS acquire/barrier operations can suspend and need peers to progress.
    bool gws_may_suspend{};

    bool Valid(ReadOnlyBufferSet resources) const {
        return partition.Valid() && quantum && (deferred_participants || !wave_lanes.empty()) &&
               wave_lanes.size() <= Virtual::GwsMaxGroups &&
               gds.size() <= Virtual::MaxGdsWords &&
               Virtual::ValidGdsRangeDescriptor(gds_descriptor,
                                                static_cast<Word>(gds.size())) &&
               (!ordered_gds || (!gds.empty() &&
                                  (gws_initial.empty() || !gws_may_suspend))) &&
               (gws_initial.empty() == gws_final.empty()) &&
               (gws_initial.empty() ||
                (gws_initial.size() == Virtual::GwsPersistentStateWords &&
                 gws_final.size() == Virtual::GwsPersistentStateWords)) &&
               (gds.empty() || resources.storage.empty() || !DrawHostOverlap(gds, resources.storage)) &&
               (gws_final.empty() || resources.storage.empty() ||
                !DrawHostOverlap(gws_final, resources.storage)) &&
               (gds.empty() || gws_final.empty() || !DrawHostOverlap(gds, gws_final)) &&
               resources.Valid() && !resources.capture_context && !resources.coherence &&
               !resources.exact_coherence && !resources.gds_group_domain;
    }

    bool Matches(std::span<const WorkgroupState> groups) const {
        if (groups.size() > Virtual::GwsMaxGroups ||
            (!deferred_participants && groups.size() != wave_lanes.size()))
            return false;
        for (std::size_t i = 0; i < groups.size(); ++i)
            if (!groups[i].InvocationCount() || groups[i].InvocationCount() > Virtual::Width ||
                (!deferred_participants &&
                 (!wave_lanes[i] || groups[i].InvocationCount() != wave_lanes[i])))
                return false;
        return true;
    }

    DrawSynchronizedBatch::SharedMemoryOrder Order(ReadOnlyBufferSet resources) const {
        using Order = DrawSynchronizedBatch::SharedMemoryOrder;
        return resources.ParallelReadOnly() && fences.empty() ? Order::ReadOnly : Order::ProveIndependent;
    }

    bool Publish(ReadOnlyBufferSet resources, const DrawSynchronizedBatch::Output& output) const {
        if (output.gds.size() != gds.size() ||
            output.shared_resources.size() != resources.storage.size() ||
            (gws_final.empty() ? !output.gws_state.empty()
                               : output.gws_state.size() != gws_final.size()) ||
            !resources.AcceptOutput(output.shared_resources))
            return false;
        std::ranges::copy(output.gds, gds.begin());
        if (!gws_final.empty())
            std::ranges::copy(output.gws_state, gws_final.begin());
        return true;
    }
};

// The renderer's draw snapshots are private until the final GPU/cache
// writeback. Keep those snapshots address-stable (their descriptor
// tables and stage views can refer to the same host allocation), but
// journal the mutable words until the entire certified draw succeeds.
// A failed late stage or output merger restores the entry snapshots.
// Never use this journal for live guest memory or an external coherence
// domain: its histories cannot be rolled back by copying payload words.
class CertifiedDrawTransaction {
public:
    CertifiedDrawTransaction() = default;
    CertifiedDrawTransaction(const CertifiedDrawTransaction&) = delete;
    CertifiedDrawTransaction& operator=(const CertifiedDrawTransaction&) = delete;
    ~CertifiedDrawTransaction() {
        if (!committed)
            for (const auto& entry : journal)
                std::ranges::copy(entry.before, entry.destination.begin());
    }

    bool Register(ReadOnlyBufferSet resources, const SynchronizedStageContract* contract) {
        using Kind = Virtual::ResourceKind;
        if (committed || !resources.Valid() || resources.capture_context || resources.coherence ||
            resources.exact_coherence || resources.gds_group_domain ||
            (contract ? !contract->Valid(resources) : !resources.ParallelReadOnly()))
            return false;
        if (contract && !RegisterGds(contract->gds))
            return false;
        if (contract && !contract->gws_final.empty() && !Save(contract->gws_final))
            return false;
        if (resources.storage.empty())
            return true;
        for (const auto& gds : gds_ranges)
            if (Overlap(gds, resources.storage))
                return false;
        for (const auto& previous : tables) {
            if (SameSpan(previous.storage, resources.storage) &&
                previous.bindings.data() == resources.bindings.data() &&
                previous.bindings.size() == resources.bindings.size() &&
                SameSpan(previous.resource_updates, resources.resource_updates))
                return true;
            // Partially overlapping stage allocations require an explicit
            // allocation registry. Exact shared allocations retain their
            // identity; separate ones must not alias mutable guest bytes.
            if (Overlap(previous.storage, resources.storage) &&
                !SameSpan(previous.storage, resources.storage) &&
                (previous.MayWrite() || resources.MayWrite()))
                return false;
        }
        std::vector<Mapping> mappings;
        mappings.reserve(resources.bindings.size());
        for (std::size_t i = 0; i < resources.bindings.size(); ++i) {
            const auto& binding = resources.bindings[i];
            const auto words = resources.storage.subspan(binding.first, binding.count);
            switch (binding.kind) {
            case Kind::Buffer: {
                const auto base = ReadOnlyBufferSet::BufferBase(binding);
                if (base >= Virtual::BufferAddressLimit ||
                    words.size_bytes() > Virtual::BufferAddressLimit - base)
                    return false;
                mappings.push_back({MappingKind::Buffer, words, base, {}, binding.draw_write});
                break;
            }
            case Kind::ScalarMemory: {
                const auto base = Virtual::Mask{binding.descriptor[0]} |
                                  (Virtual::Mask{binding.descriptor[1]} << 32);
                mappings.push_back({MappingKind::Scalar, words, base});
                break;
            }
            case Kind::ImageLow:
            case Kind::ImageWriteLow: {
                if (i + 1 >= resources.bindings.size())
                    return false;
                const auto key = DrawExactCoherence::Image(binding, resources.bindings[++i]);
                mappings.push_back({MappingKind::Image, words, 0, key.descriptor,
                    binding.kind == Kind::ImageWriteLow || binding.image_alias});
                break;
            }
            default:
                // Stage-private rings and GWS/GDS ledgers are managed
                // by their own checkpoint protocols, not by VMEM views.
                return false;
            }
        }
        for (const auto& mapping : mappings)
            for (const auto& previous : accesses)
                if (!Compatible(previous, mapping))
                    return false;
        if (!resources.resource_updates.empty() && !Save(resources.resource_updates))
            return false;
        accesses.insert(accesses.end(), mappings.begin(), mappings.end());
        tables.push_back(resources);
        return true;
    }

    template <typename Stage>
    bool Register(const Stage& stage) {
        return Register(stage.resources, stage.synchronized);
    }

    template <typename Stage>
    bool RegisterIfSynchronized(const Stage& stage) {
        return !stage.synchronized || Register(stage);
    }

    bool RegisterIfSynchronized(ReadOnlyBufferSet resources,
                                const SynchronizedStageContract* contract) {
        return !contract || Register(resources, contract);
    }

    void Commit() { committed = true; }

private:
    enum class MappingKind { Buffer, Scalar, Image };
    struct Mapping {
        MappingKind kind;
        std::span<const Word> words;
        std::uint64_t address{};
        Virtual::FlatImageSnapshot::Descriptor image{};
        bool writes{};
    };
    struct Entry {
        std::span<Word> destination;
        std::vector<Word> before;
    };

    static bool SameSpan(std::span<const Word> a, std::span<const Word> b) {
        return a.data() == b.data() && a.size() == b.size();
    }

    static bool Overlap(std::span<const Word> a, std::span<const Word> b) {
        return !a.empty() && !b.empty() && DrawHostOverlap(a, b);
    }

    static bool SameLinearMapping(const Mapping& a, const Mapping& b) {
        const auto x = reinterpret_cast<std::uintptr_t>(a.words.data());
        const auto y = reinterpret_cast<std::uintptr_t>(b.words.data());
        return x <= y ? a.address <= b.address && b.address - a.address == y - x :
                        b.address <= a.address && a.address - b.address == x - y;
    }

    static bool Compatible(const Mapping& a, const Mapping& b) {
        if (!a.writes && !b.writes)
            return true;
        const bool host_overlap = Overlap(a.words, b.words);
        if (a.kind == MappingKind::Image || b.kind == MappingKind::Image) {
            // Until the adapter supplies physical image allocation
            // ranges, only an identical canonical view can cross a
            // stage boundary involving a writer.
            return a.kind == MappingKind::Image && b.kind == MappingKind::Image &&
                   a.image == b.image && SameSpan(a.words, b.words);
        }
        const bool guest_overlap = a.address < b.address + b.words.size_bytes() &&
                                   b.address < a.address + a.words.size_bytes();
        if (!host_overlap && !guest_overlap)
            return true;
        return a.kind == MappingKind::Buffer && b.kind == MappingKind::Buffer &&
               host_overlap && guest_overlap && SameLinearMapping(a, b);
    }

    bool RegisterGds(std::span<Word> words) {
        if (words.empty())
            return true;
        for (const auto& table : tables)
            if (Overlap(table.storage, words))
                return false;
        for (const auto& previous : gds_ranges) {
            if (SameSpan(previous, words))
                return true;
            if (Overlap(previous, words))
                return false;
        }
        if (!Save(words))
            return false;
        gds_ranges.push_back(words);
        return true;
    }

    bool Save(std::span<Word> words) {
        for (const auto& entry : journal) {
            if (SameSpan(entry.destination, words))
                return true;
            if (Overlap(entry.destination, words))
                return false;
        }
        if (words.size_bytes() > DrawSynchronizedBatch::MaxCheckpointBytes - journal_bytes)
            return false;
        journal_bytes += words.size_bytes();
        journal.push_back({words, {words.begin(), words.end()}});
        return true;
    }

    std::vector<Entry> journal;
    std::vector<ReadOnlyBufferSet> tables;
    std::vector<std::span<const Word>> gds_ranges;
    std::vector<Mapping> accesses;
    std::uint64_t journal_bytes{};
    bool committed{};
};

template <typename Backend>
std::optional<DrawSynchronizedBatch::Output> ExecuteCertifiedStage(
    const SynchronizedStageContract& contract, std::span<const WorkgroupState> groups,
    std::span<const Virtual::Instruction> code, Word budget, ReadOnlyBufferSet resources,
    Backend& backend, std::span<const ReadOnlyBufferSet> scratch = {}) {
    if (!contract.Valid(resources) || !contract.Matches(groups) ||
        (!scratch.empty() && scratch.size() != groups.size()))
        return std::nullopt;
    const Word quantum = contract.quantum;
    Virtual::GwsPartitionAllocator isolated;
    auto& allocation = contract.allocator ? *contract.allocator : isolated;
    auto lease = allocation.Reserve(contract.partition);
    if (!lease)
        return std::nullopt;
    // Keep the range reserved through all checkpoint slices, including
    // resource faults and budget failures. Lease destruction releases
    // it on every exit without leaking a failed stage's allocation.
    if constexpr (requires {
                      backend.ExecuteSynchronizedBatch(groups, code, budget, contract.partition,
                          contract.gds, resources, quantum, scratch,
                          contract.Order(resources), contract.fences, contract.gws_initial,
                          contract.ordered_gds, contract.gds_descriptor);
                  }) {
        auto result = backend.ExecuteSynchronizedBatch(groups, code, budget, contract.partition,
            contract.gds, resources, quantum, scratch, contract.Order(resources),
            contract.fences, contract.gws_initial, contract.ordered_gds,
            contract.gds_descriptor);
        if (!result || result->groups.size() != groups.size() ||
            result->stage_outputs.size() != groups.size() || result->gds.size() != contract.gds.size() ||
            result->shared_resources.size() != resources.storage.size() ||
            (contract.gws_initial.empty() ? !result->gws_state.empty()
                                          : result->gws_state.size() !=
                                                contract.gws_initial.size()))
            return std::nullopt;
        return result;
    } else if constexpr (requires {
                             backend.ExecuteSynchronizedBatch(groups, code, budget,
                                 contract.partition, contract.gds, resources, quantum,
                                 scratch, contract.Order(resources), contract.fences,
                                 contract.ordered_gds, contract.gds_descriptor);
                         }) {
        if (!contract.gws_initial.empty())
            return std::nullopt;
        auto result = backend.ExecuteSynchronizedBatch(groups, code, budget, contract.partition,
            contract.gds, resources, quantum, scratch, contract.Order(resources),
            contract.fences, contract.ordered_gds, contract.gds_descriptor);
        if (!result || result->groups.size() != groups.size() ||
            result->stage_outputs.size() != groups.size() || result->gds.size() != contract.gds.size() ||
            result->shared_resources.size() != resources.storage.size() || !result->gws_state.empty())
            return std::nullopt;
        return result;
    }
    return std::nullopt;
}

struct DrawPrivateStageGroup {
    const WorkgroupState* state{};
    ReadOnlyBufferSet resources{};
    std::span<Word> output{};
    std::vector<Word>* checkpoint{};

    bool Valid() const {
        return state && state->IsValid() && resources.Valid() && resources.resource_updates.empty() &&
               std::ranges::all_of(resources.bindings, [](const auto& binding) {
                   using Kind = Virtual::ResourceKind;
                   return Gpu::ParallelReadOnlyBinding(binding) ||
                          binding.kind == Kind::GeometryInput ||
                          binding.kind == Kind::GeometryStream || binding.kind == Kind::TessFactors ||
                          binding.kind == Kind::PatchMemory;
               });
    }
};

// Common packed execution protocol for Vulkan and differential tests.
// The callbacks only submit a slice and report a resource fault. All
// checkpoint validation, aggregate bounds and publication are shared.
template <typename ExecuteSlice, typename CaptureFault>
bool ExecutePackedPrivateStageBatch(
    std::span<const DrawPrivateStageGroup> groups,
    std::span<const Virtual::Instruction> code, Word budget,
    std::uint64_t max_slice_bytes, std::uint64_t max_checkpoint_bytes,
    ExecuteSlice&& execute, CaptureFault&& capture_fault,
    Word quantum = DrawWaveSchedule::DefaultSlice) {
    using namespace Virtual;
    if (groups.empty() || groups.size() > DrawWaveSchedule::MaxGroups ||
        code.empty() || code.size() > std::numeric_limits<Word>::max())
        return false;
    auto schedule = DrawWaveSchedule::Create(static_cast<Word>(groups.size()), budget, quantum);
    const auto program = Gpu::PackProgram(code);
    if (!schedule || program.empty())
        return false;
    struct Checkpoint {
        Word invocations{}, lds_words{};
        std::size_t group_words{};
        std::vector<Word> state;
    };
    std::vector<Checkpoint> checkpoints;
    checkpoints.reserve(groups.size());
    for (const auto& group : groups) {
        if (!group.Valid())
            return false;
        const auto& resources = group.resources;
        const Word invocations = group.state->InvocationCount();
        const Word lds_words = static_cast<Word>(group.state->LdsWords());
        const Word group_words = Gpu::GroupWords(invocations, lds_words);
        const auto words = std::uint64_t{group_words} + resources.storage.size() +
                           resources.bindings.size() * Gpu::RawBufferHeader;
        const auto bytes = words * sizeof(Word);
        const auto output_bytes = std::uint64_t{group.output.size()} * sizeof(Word);
        if (!group_words || bytes > max_slice_bytes || bytes > max_checkpoint_bytes ||
            output_bytes > max_checkpoint_bytes - bytes)
            return false;
        max_checkpoint_bytes -= bytes + output_bytes;
        auto state = Gpu::PackWorkgroup(invocations, *group.state, Status::Advanced);
        if (state.size() != group_words ||
            (!resources.bindings.empty() &&
             !Gpu::AppendRawBuffers(state, resources.bindings, resources.storage)))
            return false;
        checkpoints.push_back({invocations, lds_words, group_words, std::move(state)});
    }
    const auto result = schedule->Run([&](auto slice) {
        auto& checkpoint = checkpoints[slice.group];
        const auto& resources = groups[slice.group].resources;
        const Gpu::Dispatch dispatch{
            Gpu::AbiVersion, 1, checkpoint.invocations, checkpoint.lds_words,
            static_cast<Word>(code.size()), slice.budget,
            static_cast<Word>(resources.storage.size()), 0,
            static_cast<Word>(resources.bindings.size()), 0,
            resources.capture_context.has_value()};
        const auto headers = std::span{checkpoint.state}.subspan(
            checkpoint.group_words, resources.bindings.size() * Gpu::RawBufferHeader);
        const std::vector<Word> expected_headers(headers.begin(), headers.end());
        if (!execute(dispatch, std::span<const Word>{program}, std::span<Word>{checkpoint.state}) ||
            checkpoint.state[0] > static_cast<Word>(Status::ResourceUnavailable) ||
            !std::ranges::equal(headers, expected_headers))
            return Status::InvalidProgram;
        const auto status = static_cast<Status>(checkpoint.state[0]);
        if (status == Status::ResourceUnavailable && resources.capture_context) {
            const auto packed = std::span{checkpoint.state}.first(checkpoint.group_words);
            capture_fault(*resources.capture_context, code,
                          Gpu::ResourceFaultWave(packed, checkpoint.invocations));
        }
        return status;
    });
    if (result != Status::Halted)
        return false;
    std::vector<std::vector<Word>> outputs;
    outputs.reserve(groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& resources = groups[i].resources;
        outputs.emplace_back(groups[i].output.size());
        if (!resources.AcceptOutput(std::span{checkpoints[i].state}.last(resources.storage.size()),
                                    outputs.back()))
            return false;
    }
    // No external output or checkpoint is changed until every group
    // and every private backing has passed validation.
    for (std::size_t i = 0; i < groups.size(); ++i) {
        std::ranges::copy(outputs[i], groups[i].output.begin());
        if (groups[i].checkpoint) {
            auto& checkpoint = checkpoints[i];
            checkpoint.state.resize(checkpoint.group_words);
            *groups[i].checkpoint = std::move(checkpoint.state);
        }
    }
    return true;
}

struct CpuDrawBackend {
    std::optional<DrawSynchronizedBatch::Output> ExecuteSynchronizedBatch(
        std::span<const WorkgroupState> groups,
        std::span<const Virtual::Instruction> code, Word budget,
        Virtual::GwsPartition partition, std::span<const Word> gds,
        ReadOnlyBufferSet resources = {}, Word quantum = 256,
        std::span<const ReadOnlyBufferSet> scratch = {},
        DrawSynchronizedBatch::SharedMemoryOrder order =
            DrawSynchronizedBatch::SharedMemoryOrder::ReadOnly,
        std::span<const DrawSynchronizedBatch::MemoryFence> fences = {},
        bool ordered_participants = false, std::array<Word, 4> gds_descriptor = {}) {
        auto batch = DrawSynchronizedBatch::Create(
            groups, partition, gds, DrawSynchronizedBatch::MaxCheckpointBytes, resources,
            scratch, order, {}, ordered_participants, gds_descriptor);
        return batch ? batch->ExecuteReference(groups, code, budget, quantum, fences) : std::nullopt;
    }

    std::optional<std::vector<Word>> Execute(WorkgroupState& state,
                                             std::span<const Virtual::Instruction> code,
                                             Word budget, ReadOnlyBufferSet resources = {},
                                             std::span<Word> factors = {}) {
        if (!resources.Valid())
            return std::nullopt;
        const auto gds_group = resources.AllocateGdsGroup();
        if (!gds_group)
            return std::nullopt;
        std::vector<Word> storage(resources.storage.begin(), resources.storage.end());
        std::vector<Virtual::RawBufferView> views;
        for (const auto& b : resources.bindings)
            views.push_back({b.descriptor, std::span{storage}.subspan(b.first, resources.StorageWords(b)),
                             b.sgpr, b.kind, b.scalar_readable, *gds_group, b.read_only, b.image_alias});
        auto schedule = DrawWaveSchedule::Create(1, budget);
        if (!schedule)
            return std::nullopt;
        const auto status = schedule->Run([&](auto slice) {
            return state.Run(code, slice.budget, std::span{views});
        });
        if (status != Virtual::Status::Halted || !resources.AcceptOutput(storage, factors))
            return std::nullopt;
        const Word n = state.InvocationCount();
        return Gpu::PackWorkgroup(n, state, status);
    }
    std::optional<std::vector<std::vector<Word>>> ExecuteReadOnlyBatch(
        std::span<WorkgroupState> groups, std::span<const Virtual::Instruction> code,
        Word budget, ReadOnlyBufferSet resources) {
        if (groups.empty() || !resources.ParallelReadOnly())
            return std::nullopt;
        std::vector<std::vector<Word>> results;
        results.reserve(groups.size());
        for (auto& group : groups) {
            auto packed = Execute(group, code, budget, resources);
            if (!packed)
                return std::nullopt;
            results.push_back(std::move(*packed));
        }
        return results;
    }

    bool ExecutePrivateStageBatch(
        std::span<const DrawPrivateStageGroup> groups,
        std::span<const Virtual::Instruction> code, Word budget) {
        using namespace Virtual;
        auto schedule = DrawWaveSchedule::Create(static_cast<Word>(groups.size()), budget);
        if (!schedule)
            return false;
        struct PrivateResources {
            WorkgroupState state;
            std::vector<Word> storage;
            std::vector<RawBufferView> views;
        };
        std::vector<PrivateResources> snapshots;
        snapshots.reserve(groups.size());
        for (const auto& group : groups) {
            if (!group.Valid())
                return false;
            auto& snapshot = snapshots.emplace_back(PrivateResources{*group.state, {}, {}});
            snapshot.storage.assign(group.resources.storage.begin(), group.resources.storage.end());
            for (const auto& b : group.resources.bindings) {
                auto data = std::span{snapshot.storage}.subspan(
                    b.first, ReadOnlyBufferSet::StorageWords(b));
                snapshot.views.push_back({b.descriptor, data, b.sgpr, b.kind, b.scalar_readable,
                                          0, b.read_only, b.image_alias});
            }
        }
        if (schedule->Run([&](auto slice) {
                auto& snapshot = snapshots[slice.group];
                return snapshot.state.Run(code, slice.budget, snapshot.views);
            }) != Status::Halted)
            return false;
        std::vector<std::vector<Word>> outputs;
        outputs.reserve(groups.size());
        std::vector<std::vector<Word>> checkpoints(groups.size());
        for (std::size_t i = 0; i < groups.size(); ++i) {
            outputs.emplace_back(groups[i].output.size());
            if (!groups[i].resources.AcceptOutput(snapshots[i].storage, outputs.back()))
                return false;
            if (groups[i].checkpoint) {
                const auto& state = snapshots[i].state;
                checkpoints[i] = Gpu::PackWorkgroup(state.InvocationCount(), state, Status::Halted);
                if (checkpoints[i].empty())
                    return false;
            }
        }
        for (std::size_t i = 0; i < groups.size(); ++i) {
            std::ranges::copy(outputs[i], groups[i].output.begin());
            if (groups[i].checkpoint)
                *groups[i].checkpoint = std::move(checkpoints[i]);
        }
        return true;
    }

    Fragment::BatchResult Merge(const Fragment::MergerState& merger,
                                std::span<Fragment::SampleState> framebuffer,
                                std::span<const Fragment::OrderedSampleEvent> events) {
        return Fragment::MergeLateBatch(merger, framebuffer, events);
    }

    Fragment::BatchResult Merge(const Fragment::MergerState& merger,
                                std::span<Fragment::SampleState> framebuffer,
                                std::span<const Fragment::OrderedSampleEvent> events,
                                std::span<Fragment::Raw> target_updates) {
        return Fragment::MergeLateBatch(merger, framebuffer, events, target_updates);
    }
};

template <typename Backend>
std::optional<std::vector<std::vector<Word>>> ExecuteStageGroups(
    Backend& backend, std::span<WorkgroupState> groups,
    std::span<const Virtual::Instruction> code, Word budget, ReadOnlyBufferSet resources) {
    if (groups.empty())
        return std::nullopt;
    if constexpr (requires { backend.ExecuteReadOnlyBatch(groups, code, budget, resources); }) {
        if (groups.size() > 1 && resources.ParallelReadOnly())
            return backend.ExecuteReadOnlyBatch(groups, code, budget, resources);
    }
    std::vector<std::vector<Word>> results;
    results.reserve(groups.size());
    for (auto& group : groups) {
        auto packed = backend.Execute(group, code, budget, resources);
        if (!packed)
            return std::nullopt;
        results.push_back(std::move(*packed));
    }
    return results;
}

template <typename Backend>
DrawResult CollectTriangleFragments(std::span<const VertexOutput> outputs,
                                    std::span<const Tessellation::ReplayPrimitive> primitives,
                                    const FragmentStage& fs, const DrawRasterState& raster,
                                    const Fragment::MergerState& merger,
                                    std::size_t framebuffer_size, Backend& backend,
                                    std::vector<Fragment::OrderedSampleEvent>& events,
                                    Word& quad_count, DrawLimits limits,
                                    std::span<const Fragment::SampleState> framebuffer = {}) {
    using Op = Virtual::Op;
    const auto depth_failure_skip_safe = [&] {
        if (framebuffer.empty() || framebuffer.size() != framebuffer_size ||
            raster.attachmentless || !merger.depth_test ||
            merger.depth_write || merger.depth_format == Fragment::DepthFormat::None ||
            merger.color_on_depth_fail || raster.alpha_coverage.enabled ||
            !raster.allow_depth_failure_skip ||
            fs.exports.depth || fs.exports.sample_mask || fs.exports.stencil_test_ref ||
            fs.exports.stencil_op_ref || fs.exports.valid_mask_required || fs.exports.dual_source ||
            fs.synchronized || fs.resources.MayWrite() || fs.code.empty() ||
            fs.code.back().op != Op::Halt)
            return false;
        for (std::size_t i = 0; i < fs.code.size(); ++i) {
            const auto& inst = fs.code[i];
            switch (inst.op) {
            case Op::Nop:
            case Op::SImm:
            case Op::VImm:
            case Op::FloatAlu:
            case Op::Float64Alu:
            case Op::ScalarAlu:
            case Op::VectorAlu:
            case Op::ScalarCompare:
            case Op::VectorCompare:
            case Op::FloatCompare:
            case Op::Float64Compare:
                break;
            case Op::Export:
                if (inst.dst >= Fragment::TargetCount || inst.dst >= 8 || inst.a > 15 ||
                    (inst.b & ~Virtual::ExportDoneBit))
                    return false;
                break;
            case Op::Halt:
                if (i + 1 != fs.code.size())
                    return false;
                break;
            default:
                // No memory access, kill, divergent control flow or hidden
                // stage effect may be skipped by the depth proof.
                return false;
            }
        }
        return true;
    };
    const bool can_skip_depth_failed_wave = depth_failure_skip_safe();
    // This profile forbids both shader depth exports and fixed-function depth
    // writes. Completed waves can update color or stencil, but cannot change
    // the depth snapshot used to prove later waves fail.
    const bool resource_writes =
        fs.resources.MayWrite() || (fs.synchronized && !fs.synchronized->gds.empty());
    if (fs.synchronized && !fs.synchronized->Valid(fs.resources))
        return {DrawStatus::InvalidInput};
    if (!ReplayShaderAdmissible(fs.code, true, fs.exports, true, FragmentLocalMemory(fs), false,
                                false, resource_writes, fs.synchronized != nullptr) ||
        !ReadOnlyBuffersAdmissible(fs.code, fs.resources, false,
                                   fs.synchronized && !fs.synchronized->gds.empty()) ||
        fs.code.size() > limits.instructions ||
        merger.schedule != Fragment::Schedule::Late)
        return {DrawStatus::UnsupportedStage};
    const auto samples = raster.samples.size();
    const std::uint64_t right_edge = std::uint64_t{raster.origin_x} + raster.width;
    const std::uint64_t bottom_edge = std::uint64_t{raster.origin_y} + raster.height;
    const std::uint64_t pixels = std::uint64_t{raster.width} * raster.height;
    const std::uint64_t sample_slots = pixels * raster.layers * samples;
    if (!raster.width || !raster.height || !raster.layers ||
        !Fragment::ValidSamplePositions(raster.samples, raster.per_lane_samples) ||
        right_edge > Fragment::CoordLimit / Fragment::Subpixel ||
        bottom_edge > Fragment::CoordLimit / Fragment::Subpixel ||
        (raster.sample_mask & ~((1u << samples) - 1)) ||
        (raster.attachmentless ? framebuffer_size != 0 : sample_slots != framebuffer_size) ||
        sample_slots > limits.samples || !Fragment::ValidState(merger) ||
        raster.scissor.left > raster.scissor.right || raster.scissor.top > raster.scissor.bottom)
        return {DrawStatus::InvalidInput};
    if (raster.attachmentless &&
        (merger.depth_test || merger.stencil_test || merger.depth_bounds ||
         raster.alpha_coverage.enabled || fs.exports.Components() ||
         std::ranges::any_of(merger.targets, [](const auto& target) {
             return target.format != Fragment::ColorFormat::None;
         })))
        return {DrawStatus::InvalidInput};
    if ((raster.sample_rate && samples == 1) ||
        (raster.alpha_coverage.enabled && samples == 1))
        return {DrawStatus::InvalidInput};
    const Word sample_iterations = raster.SampleIterations();
    if (!sample_iterations || sample_iterations > samples ||
        (sample_iterations & (sample_iterations - 1)) || samples % sample_iterations ||
        (raster.sample_rate != (sample_iterations > 1) && raster.sample_iterations))
        return {DrawStatus::InvalidInput};
    if (outputs.size() > limits.vertices || primitives.size() > limits.primitives)
        return {DrawStatus::CapacityExceeded};
    const Fragment::Scissor scissor{
        std::max(static_cast<int>(raster.origin_x), raster.scissor.left),
        std::max(static_cast<int>(raster.origin_y), raster.scissor.top),
        std::min(static_cast<int>(right_edge), raster.scissor.right),
        std::min(static_cast<int>(bottom_edge), raster.scissor.bottom)};
    if (scissor.left >= scissor.right || scissor.top >= scissor.bottom)
        return fs.synchronized && !fs.synchronized->deferred_participants
                   ? DrawResult{DrawStatus::InvalidInput}
                   : DrawResult{};
    DrawResult result;
    struct DeferredFragment {
        Fragment::FragmentWave wave;
        std::vector<Fragment::QuadRecord> quads;
        ClippedTriangle triangle;
        Word layer{};
        bool front_face{};
    };
    std::vector<DeferredFragment> deferred;
    std::vector<WorkgroupState> participants;
    std::uint64_t retained_bytes = 0;
    if (fs.synchronized) {
        deferred.reserve(fs.synchronized->wave_lanes.size());
        participants.reserve(fs.synchronized->wave_lanes.size());
    }
    // The same export and coverage validation is used for ordinary
    // replay and the complete synchronized participant set.
    const auto consume = [&](const Fragment::FragmentWave& wave,
                             std::span<const Fragment::QuadRecord> active_quads,
                             const ClippedTriangle& triangle,
                             Word layer,
                             bool front_face,
                             double depth_bias,
                             const WorkgroupState& group,
                             std::span<const Word> checkpoint) -> DrawResult {
        const auto* state = &group;
        const auto* packed = &checkpoint;
        ++result.fragment_waves;
        if (raster.attachmentless) {
            // There are no framebuffer events, but the wave must still finish
            // its fragment export protocol before its image writes can commit.
            const Word lane = std::countr_zero(wave.coverage);
            if (!ReadFragmentColor(*packed, wave.quad_count * 4, lane, fs.exports, 0,
                                   static_cast<Word>(state->LdsWords())))
                return {DrawStatus::ShaderFailed};
            return {};
        }
        for (Word lane = 0; lane < wave.quad_count * 4; ++lane) {
            if (!(wave.coverage & Virtual::LaneBit(lane)))
                continue;
            const auto& pixel = active_quads[wave.first_quad + lane / 4].lanes[lane % 4];
            const auto positions = Fragment::SamplePositionsForLane(
                raster.samples, raster.per_lane_samples, lane % 4);
            if (!scissor.Contains(pixel.x, pixel.y))
                return {DrawStatus::RasterFailed};
            for (Word sample = 0; sample < samples; ++sample) {
                if (!(pixel.coverage & (1u << sample)))
                    continue;
                auto shader =
                    ReadFragmentColor(*packed, wave.quad_count * 4, lane, fs.exports,
                                      sample, static_cast<Word>(state->LdsWords()));
                if (!shader || (samples > 1 && shader->depth &&
                                (*shader->depth < 0.0f || *shader->depth > 1.0f)))
                    return {DrawStatus::ShaderFailed};
                if (raster.alpha_coverage.enabled && !shader->killed &&
                    shader->sample_enabled) {
                    if ((shader->integer_targets & 1u) || !(shader->written[0] & 8u))
                        return {DrawStatus::ShaderFailed};
                    const auto alpha_mask = Fragment::AlphaCoverageMask(
                        raster.alpha_coverage, static_cast<Word>(samples),
                        lane % 4, shader->colors[0][3]);
                    if (!alpha_mask)
                        return {DrawStatus::UnsupportedStage};
                    shader->sample_enabled = (*alpha_mask & (1u << sample)) != 0;
                }
                if (events.size() >= limits.events)
                    return {DrawStatus::CapacityExceeded};
                const Fragment::Point p{
                    std::int64_t{pixel.x} * Fragment::Subpixel + positions[sample].x,
                    std::int64_t{pixel.y} * Fragment::Subpixel + positions[sample].y};
                std::array<double, 3> depth{};
                for (Word i = 0; i < 3; ++i)
                    depth[triangle.raster.source_indices[i]] =
                        triangle.raster.vertices[i].depth;
                const auto z = Fragment::Interpolate(triangle.raster, p, depth,
                                                     Fragment::Interpolation::Linear);
                const double biased_z = z ? *z + depth_bias
                                          : std::numeric_limits<double>::quiet_NaN();
                if (!z || !std::isfinite(biased_z) || biased_z < 0.0 || biased_z > 1.0)
                    return {DrawStatus::RasterFailed};
                const Word index = static_cast<Word>(
                    (std::uint64_t{static_cast<Word>(pixel.y) - raster.origin_y} *
                         raster.width +
                     (static_cast<Word>(pixel.x) - raster.origin_x)) *
                        samples +
                    sample + layer * pixels * samples);
                events.push_back(
                    {events.size(),
                     index,
                     {static_cast<float>(biased_z), true, front_face},
                     *shader});
            }
        }
        return {};
    };
    const auto try_skip_depth_failed_wave = [&](
        const Fragment::FragmentWave& wave, std::span<const Fragment::QuadRecord> active_quads,
        const ClippedTriangle& triangle, Word layer, bool front_face, double depth_bias,
        bool& skipped) -> DrawResult {
        skipped = false;
        if (!can_skip_depth_failed_wave)
            return {};
        std::vector<Fragment::OrderedSampleEvent> rejected;
        for (Word lane = 0; lane < wave.quad_count * 4; ++lane) {
            if (!(wave.coverage & Virtual::LaneBit(lane)))
                continue;
            const std::size_t quad_index = std::size_t{wave.first_quad} + lane / 4;
            if (quad_index >= active_quads.size())
                return {DrawStatus::InvalidInput};
            const auto& pixel = active_quads[quad_index].lanes[lane % 4];
            const auto positions = Fragment::SamplePositionsForLane(
                raster.samples, raster.per_lane_samples, lane % 4);
            if (!scissor.Contains(pixel.x, pixel.y))
                return {DrawStatus::RasterFailed};
            for (Word sample = 0; sample < samples; ++sample) {
                if (!(pixel.coverage & (1u << sample)))
                    continue;
                const Fragment::Point point{
                    std::int64_t{pixel.x} * Fragment::Subpixel + positions[sample].x,
                    std::int64_t{pixel.y} * Fragment::Subpixel + positions[sample].y};
                std::array<double, 3> depth{};
                for (Word i = 0; i < 3; ++i)
                    depth[triangle.raster.source_indices[i]] =
                        triangle.raster.vertices[i].depth;
                const auto z = Fragment::Interpolate(triangle.raster, point, depth,
                                                     Fragment::Interpolation::Linear);
                const double biased_z = z ? *z + depth_bias
                                          : std::numeric_limits<double>::quiet_NaN();
                if (!z || !std::isfinite(biased_z) || biased_z < 0.0 || biased_z > 1.0)
                    return {DrawStatus::RasterFailed};
                const std::size_t index =
                    (std::uint64_t{static_cast<Word>(pixel.y) - raster.origin_y} * raster.width +
                     (static_cast<Word>(pixel.x) - raster.origin_x)) *
                        samples +
                    sample + std::uint64_t{layer} * pixels * samples;
                if (index >= framebuffer.size() ||
                    !Fragment::ProvesEarlyDepthFailure(
                        merger, static_cast<float>(biased_z), framebuffer[index].depth,
                        Fragment::ShaderDepthRelation::ExactInput))
                    return {};
                rejected.push_back(
                    {events.size() + rejected.size(), static_cast<Word>(index),
                     {static_cast<float>(biased_z), true,
                      front_face},
                     {}});
            }
        }
        if (rejected.empty())
            return {};
        if (events.size() > limits.events || rejected.size() > limits.events - events.size())
            return {DrawStatus::CapacityExceeded};
        events.insert(events.end(), rejected.begin(), rejected.end());
        skipped = true;
        return {};
    };
    for (const auto& primitive : primitives) {
        std::array<VertexOutput, 3> original;
        if (!primitive.corners || primitive.corners > 3 ||
            primitive.provoking_slot >= primitive.corners)
            return {DrawStatus::InvalidInput};
        if (raster.screen_rectangles && primitive.corners != 3)
            return {DrawStatus::UnsupportedStage};
        if (primitive.corners != 3 && !raster.unit_point_line)
            return {DrawStatus::UnsupportedStage};
        for (Word c = 0; c < primitive.corners; ++c) {
            const Word slot = primitive.output_slots[c];
            if (slot >= outputs.size() || outputs[slot].patch != primitive.patch)
                return {DrawStatus::InvalidInput};
            original[c] = outputs[slot];
        }
        for (Word c = primitive.corners; c < 3; ++c)
            original[c] = original[0];
        const VertexOutput* flat_override = nullptr;
        if (primitive.has_flat_provoking_output) {
            if (primitive.flat_provoking_output >= outputs.size() ||
                outputs[primitive.flat_provoking_output].patch != primitive.patch)
                return {DrawStatus::InvalidInput};
            flat_override = &outputs[primitive.flat_provoking_output];
        }
        const auto layer_of = [](const VertexOutput& vertex) -> std::optional<Word> {
            if (vertex.has_layer && vertex.has_render_target_index &&
                vertex.layer != vertex.render_target_index)
                return std::nullopt;
            if (vertex.has_layer)
                return vertex.layer;
            if (vertex.has_render_target_index)
                return vertex.render_target_index;
            return std::nullopt;
        };
        const bool layer_indexed = std::ranges::any_of(
            std::span{original}.first(primitive.corners),
            [](const auto& vertex) { return vertex.has_layer || vertex.has_render_target_index; }) ||
                                 primitive.has_raster_layer_index;
        Word layer = 0;
        if (layer_indexed) {
            const auto index = primitive.has_raster_layer_index
                                   ? std::optional{primitive.raster_layer_index}
                                   : layer_of(original[primitive.provoking_slot]);
            if (!index || *index >= raster.layers)
                return {DrawStatus::UnsupportedStage};
            layer = *index;
        }
        Viewport viewport = raster.viewport;
        if (raster.viewport_indexed) {
            const auto index = primitive.has_raster_viewport_index
                                   ? std::optional{primitive.raster_viewport_index}
                                   : original[primitive.provoking_slot].has_viewport_index
                                         ? std::optional{original[primitive.provoking_slot]
                                                             .viewport_index}
                                         : std::nullopt;
            if (!index || *index >= raster.viewports.size())
                return {DrawStatus::UnsupportedStage};
            viewport = raster.viewports[*index];
        }
        const auto clipped = raster.screen_rectangles
            ? SetupScreenRectangle(original, primitive.provoking_slot, viewport, raster.clip)
            : primitive.corners == 3
                  ? ClipPrimitive(original, primitive.provoking_slot, viewport, raster.clip)
                  : SetupPointOrLine(original, primitive.corners, primitive.provoking_slot,
                                     viewport, raster.clip, raster.line_last_pixel,
                                     raster.point_size_range, raster.line_width);
        if (clipped.status == Fragment::RasterStatus::Empty)
            continue;
        if (clipped.status != Fragment::RasterStatus::Success)
            return {DrawStatus::RasterFailed};
        for (const auto& triangle : clipped.triangles) {
            const bool front_face = primitive.has_raster_front_face
                                        ? primitive.raster_front_face
                                        : triangle.raster.positive_winding ==
                                              raster.clip.front_positive;
            const auto depth_bias = PolygonDepthBiasOffset(
                triangle.raster, front_face, raster.depth_bias);
            if (!depth_bias)
                return {DrawStatus::RasterFailed};
            auto minx = triangle.raster.vertices[0].position.x, maxx = minx;
            auto miny = triangle.raster.vertices[0].position.y, maxy = miny;
            for (const auto& v : triangle.raster.vertices) {
                minx = std::min(minx, v.position.x);
                maxx = std::max(maxx, v.position.x);
                miny = std::min(miny, v.position.y);
                maxy = std::max(maxy, v.position.y);
            }
            if (triangle.rectangle) {
                minx = triangle.rectangle->min.x;
                miny = triangle.rectangle->min.y;
                maxx = triangle.rectangle->max.x - 1;
                maxy = triangle.rectangle->max.y - 1;
            }
            const auto floor_pixel = [](std::int64_t x) {
                return static_cast<int>(std::floor(double(x) / Fragment::Subpixel));
            };
            const int left = std::max(scissor.left, floor_pixel(minx));
            const int top = std::max(scissor.top, floor_pixel(miny));
            const int right = std::min(scissor.right, floor_pixel(maxx) + 1);
            const int bottom = std::min(scissor.bottom, floor_pixel(maxy) + 1);
            if (left >= right || top >= bottom)
                continue;
            const Fragment::QuadContext context{primitive.patch.draw,
                                                primitive.patch.instance,
                                                primitive.ordinal,
                                                triangle.subprimitive,
                                                0,
                                                layer,
                                                0};
            auto coverage_line = triangle.line;
            auto stipple_line = triangle.stipple_line;
            if (stipple_line)
                stipple_line->stipple = raster.line_stipple;
            std::vector<Fragment::QuadRecord> quads;
            for (int y = top & ~1; y < bottom; y += 2) {
                for (int x = left & ~1; x < right; x += 2) {
                    if (quad_count == limits.quads)
                        return {DrawStatus::CapacityExceeded};
                    ++quad_count;
                    auto q = Fragment::RasterizeQuad(
                        triangle.raster, context, x, y, scissor, raster.samples, raster.sample_mask,
                        raster.per_lane_samples, raster.per_lane_masks,
                        raster.centroid_priority ? &*raster.centroid_priority : nullptr,
                        raster.centroid_before_mask,
                        triangle.rectangle ? &*triangle.rectangle : nullptr,
                        coverage_line ? &*coverage_line : nullptr,
                        stipple_line ? &*stipple_line : nullptr);
                    if (q.status == Fragment::RasterStatus::Success &&
                        triangle.screen_space_basis) {
                        q.quad.covered = 0;
                        for (Word lane = 0; lane < 4; ++lane) {
                            auto& record = q.quad.lanes[lane];
                            const auto positions = Fragment::SamplePositionsForLane(
                                raster.samples, raster.per_lane_samples, lane);
                            for (Word sample = 0; sample < positions.size(); ++sample) {
                                if (!(record.coverage & (1u << sample)))
                                    continue;
                                const Fragment::Point point{
                                    std::int64_t{record.x} * Fragment::Subpixel + positions[sample].x,
                                    std::int64_t{record.y} * Fragment::Subpixel + positions[sample].y};
                                if (!OriginalWeights(triangle, point,
                                                     Fragment::Interpolation::Perspective))
                                    record.coverage &= ~(1u << sample);
                            }
                            if (record.coverage)
                                q.quad.covered |= 1u << lane;
                            if (record.centroid_sample && *record.centroid_sample != 16u &&
                                !(record.coverage & (1u << *record.centroid_sample))) {
                                Word selected = 16u;
                                if (raster.centroid_priority) {
                                    for (Word sample = 0; sample < raster.samples.size(); ++sample) {
                                        const Word candidate = (*raster.centroid_priority)[sample];
                                        if (record.coverage & (1u << candidate)) {
                                            selected = candidate;
                                            break;
                                        }
                                    }
                                } else if (record.coverage) {
                                    selected = static_cast<Word>(std::countr_zero(record.coverage));
                                }
                                record.centroid_sample = selected;
                            }
                        }
                        q.quad.helpers = 0xfu & ~q.quad.covered;
                    }
                    if (q.status == Fragment::RasterStatus::Success) {
                        if (q.quad.covered)
                            quads.push_back(q.quad);
                    } else if (q.status != Fragment::RasterStatus::Empty) {
                        return {DrawStatus::RasterFailed};
                    }
                }
            }
            const Word group_size = static_cast<Word>(samples) / sample_iterations;
            for (Word iteration = 0; iteration < sample_iterations; ++iteration) {
                std::vector<Fragment::QuadRecord> sample_quads;
                std::span<const Fragment::QuadRecord> active_quads = quads;
                if (raster.sample_rate) {
                    for (const auto& quad : quads) {
                        if (auto selected = Fragment::SelectSampleGroup(quad, iteration,
                                                                        group_size)) {
                            if (iteration != 0) {
                                if (quad_count == limits.quads)
                                    return {DrawStatus::CapacityExceeded};
                                ++quad_count;
                            }
                            sample_quads.push_back(*selected);
                        }
                    }
                    active_quads = sample_quads;
                }
                const auto waves = Fragment::PackWaves(active_quads, limits.quads, false);
                if (waves.status != Fragment::RasterStatus::Success)
                    return {DrawStatus::RasterFailed};
                // Fragment results are consumed in raster order even when independent
                // shader waves execute concurrently. Never batch mutable resources.
                for (std::size_t first = 0; first < waves.waves.size();) {
                    const auto& initial = waves.waves[first];
                    if (can_skip_depth_failed_wave) {
                        bool skipped = false;
                        const auto skip = try_skip_depth_failed_wave(
                            initial, active_quads, triangle, layer, front_face, *depth_bias,
                            skipped);
                        if (skip.status != DrawStatus::Success)
                            return skip;
                        if (skipped) {
                            ++first;
                            continue;
                        }
                    }
                    std::vector<Virtual::WorkgroupState> states;
                    const auto batch_limit = fs.resources.ParallelReadOnly() ? 16u : 1u;
                    for (std::size_t j = first; j < waves.waves.size() &&
                                                states.size() < batch_limit; ++j) {
                        const auto& candidate = waves.waves[j];
                        if (candidate.quad_count != initial.quad_count)
                            break;
                        auto state = PrepareDrawFragment(active_quads, candidate, original,
                                                         triangle, fs, raster, front_face,
                                                         flat_override);
                        if (!state)
                            return {DrawStatus::ShaderFailed};
                        states.push_back(std::move(*state));
                    }
                    if (fs.synchronized) {
                        for (std::size_t j = 0; j < states.size(); ++j) {
                            const auto& wave = waves.waves[first + j];
                            const auto index = participants.size();
                            if (index >= Virtual::GwsMaxGroups ||
                                (!fs.synchronized->deferred_participants &&
                                 (index >= fs.synchronized->wave_lanes.size() ||
                                  fs.synchronized->wave_lanes[index] !=
                                      states[j].InvocationCount())))
                                return {DrawStatus::InvalidInput};
                            const auto words = Gpu::GroupWords(states[j].InvocationCount(), 0);
                            retained_bytes += std::uint64_t{words} * sizeof(Word) +
                                std::uint64_t{wave.quad_count} * sizeof(Fragment::QuadRecord) +
                                sizeof(DeferredFragment);
                            if (retained_bytes > DrawSynchronizedBatch::MaxCheckpointBytes)
                                return {DrawStatus::CapacityExceeded};
                            const auto records = active_quads.subspan(wave.first_quad, wave.quad_count);
                            deferred.push_back({wave, {records.begin(), records.end()}, triangle,
                                                 layer, front_face});
                            deferred.back().wave.first_quad = 0;
                            participants.push_back(std::move(states[j]));
                        }
                    } else {
                        auto batch = ExecuteStageGroups(backend, states, fs.code, limits.instructions,
                                                        fs.resources);
                        if (!batch || batch->size() != states.size())
                            return {DrawStatus::ShaderFailed};
                        for (std::size_t j = 0; j < states.size(); ++j) {
                            const auto consumed = consume(waves.waves[first + j], active_quads,
                                                          triangle, layer, front_face, *depth_bias,
                                                          states[j], (*batch)[j]);
                            if (consumed.status != DrawStatus::Success)
                                return consumed;
                        }
                    }
                    first += states.size();
                }
            }
        }
    }
    if (fs.synchronized) {
        if (participants.empty())
            return result;
        if (!fs.synchronized->Matches(participants))
            return {DrawStatus::InvalidInput};
        auto batch = ExecuteCertifiedStage(*fs.synchronized, participants, fs.code,
                                           limits.instructions, fs.resources, backend);
        if (!batch)
            return {DrawStatus::ShaderFailed};
        const auto initial_events = events.size();
        for (std::size_t i = 0; i < deferred.size(); ++i) {
            const auto& job = deferred[i];
            const bool front_face = job.front_face;
            const auto depth_bias = PolygonDepthBiasOffset(
                job.triangle.raster, front_face, raster.depth_bias);
            if (!depth_bias)
                return {DrawStatus::RasterFailed};
            const auto consumed = consume(job.wave, job.quads, job.triangle, job.layer,
                                          front_face, *depth_bias,
                                          participants[i], batch->groups[i]);
            if (consumed.status != DrawStatus::Success) {
                events.resize(initial_events);
                return consumed;
            }
        }
        if (!fs.synchronized->Publish(fs.resources, *batch)) {
            events.resize(initial_events);
            return {DrawStatus::ShaderFailed};
        }
    }
    return result;
}

template <typename Backend>
DrawResult CommitTriangleFragments(const Fragment::MergerState& merger,
                                   std::span<Fragment::SampleState> framebuffer, Backend& backend,
                                   std::span<const Fragment::OrderedSampleEvent> events,
                                   DrawResult result) {
    if (result.status != DrawStatus::Success || events.empty())
        return result;
    // Backend may fail after inspecting data: protect original attachments
    // even if its implementation does not offer a transactional commit.
    std::vector<Fragment::SampleState> next(framebuffer.begin(), framebuffer.end());
    const auto merged = backend.Merge(merger, next, events);
    if (merged.status != Fragment::MergeStatus::Success)
        return {DrawStatus::MergeFailed};
    std::copy(next.begin(), next.end(), framebuffer.begin());
    result.sample_events = events.size();
    result.passed = merged.passed;
    return result;
}

template <typename Backend>
DrawResult ExecuteTriangleFragments(std::span<const VertexOutput> outputs,
                                    std::span<const Tessellation::ReplayPrimitive> primitives,
                                    const FragmentStage& fs, const DrawRasterState& raster,
                                    const Fragment::MergerState& merger,
                                    std::span<Fragment::SampleState> framebuffer, Backend& backend,
                                    DrawLimits limits = {}) {
    CertifiedDrawTransaction transaction;
    if (fs.synchronized && (!transaction.Register(fs)))
        return {DrawStatus::InvalidInput};
    Word quad_count = 0;
    std::vector<Fragment::OrderedSampleEvent> events;
    const auto collected =
        CollectTriangleFragments(outputs, primitives, fs, raster, merger, framebuffer.size(),
                                 backend, events, quad_count, limits, framebuffer);
    const auto result = CommitTriangleFragments(merger, framebuffer, backend, events, collected);
    if (result.status == DrawStatus::Success)
        transaction.Commit();
    return result;
}

// Replay an explicitly supplied EQAA mapping capture. Rasterization and
// shader execution still operate on logical coverage IDs. The physical
// planes are published only after all ordered mapping epochs validate.
template <typename Backend>
DrawResult ExecuteEqaaTriangleFragments(
    std::span<const VertexOutput> outputs,
    std::span<const Tessellation::ReplayPrimitive> primitives,
    const FragmentStage& fs, const DrawRasterState& raster,
    const Fragment::MergerState& merger, Fragment::EqaaFrame& framebuffer,
    std::span<const Fragment::EqaaEpoch> epochs, Backend& backend,
    DrawLimits limits = {}) {
    const auto pixels = framebuffer.Pixels();
    if (!pixels || raster.attachmentless || framebuffer.width != raster.width ||
        framebuffer.height != raster.height || framebuffer.coverage != raster.samples.size() ||
        !framebuffer.Valid(merger) || !Fragment::EqaaReplayFits(framebuffer) ||
        std::uint64_t{*pixels} * framebuffer.coverage > limits.samples)
        return {DrawStatus::InvalidInput};
    // The map describes attachment residency, not pixel-shader execution
    // rate or sample-mask translation. Only already supported logical
    // shader invocation rates and coverage masks enter this adapter.
    if (fs.resources.MayWrite())
        return {DrawStatus::UnsupportedStage};

    CertifiedDrawTransaction transaction;
    if (fs.synchronized && (!transaction.Register(fs)))
        return {DrawStatus::InvalidInput};
    Word quads = 0;
    std::vector<Fragment::OrderedSampleEvent> events;
    auto result = CollectTriangleFragments(outputs, primitives, fs, raster, merger,
        std::size_t{*pixels} * framebuffer.coverage, backend, events, quads, limits);
    if (result.status != DrawStatus::Success)
        return result;
    const auto merged = Fragment::ReplayEqaa(merger, framebuffer, events, epochs,
        [&](const auto& state, auto samples, auto ordered, auto updates) {
            return backend.Merge(state, samples, ordered, updates);
        });
    if (merged.status != Fragment::EqaaReplayStatus::Success)
        return {merged.status == Fragment::EqaaReplayStatus::CapacityExceeded ?
                    DrawStatus::CapacityExceeded : DrawStatus::MergeFailed};
    result.sample_events = merged.events;
    result.passed = merged.passed;
    if (result.status == DrawStatus::Success)
        transaction.Commit();
    return result;
}

struct VertexEvaluation {
    DrawStatus status = DrawStatus::Success;
    std::vector<VertexOutput> outputs;
    Word waves{};
};

// This path consumes the entire declared participant set before
// publishing any vertex exports or mutable stage backing. It deliberately
// cannot fall back to independent waves on synchronization failure.
template <typename Backend>
VertexEvaluation EvaluateSynchronizedVertexStage(const TriangleDrawPlan& plan,
                                                 const VertexStage& vs,
                                                 Backend& backend, DrawLimits limits) {
    const auto fail = [](DrawStatus status) { return VertexEvaluation{status, {}, 0}; };
    const auto& contract = *vs.synchronized;
    if (!contract.Valid(vs.resources))
        return fail(DrawStatus::InvalidInput);
    if (!ReplayShaderAdmissible(vs.code, false, {}, true, LocalMemoryAccess::None, false,
                                false, vs.resources.MayWrite() || !contract.gds.empty(), true) ||
        !ReadOnlyBuffersAdmissible(vs.code, vs.resources, false, !contract.gds.empty()) ||
        vs.code.size() > limits.instructions || vs.parameters.size() > 32)
        return fail(DrawStatus::UnsupportedStage);
    if (plan.vertices.size() > limits.vertices || plan.primitives.size() > limits.primitives)
        return fail(DrawStatus::CapacityExceeded);
    Word seen = 0;
    for (Word target : vs.parameters) {
        if (target < 32 || target >= 64 || (seen & (1u << (target - 32))))
            return fail(DrawStatus::InvalidInput);
        seen |= 1u << (target - 32);
    }
    std::vector<WorkgroupState> groups;
    std::vector<std::span<const VertexInvocation>> inputs;
    groups.reserve(contract.wave_lanes.size());
    inputs.reserve(contract.wave_lanes.size());
    auto remaining = std::span{plan.vertices};
    for (Word lanes : contract.wave_lanes) {
        if (!lanes || lanes > Virtual::Width || lanes > remaining.size())
            return fail(DrawStatus::InvalidInput);
        const auto next = NextVertexWave(remaining);
        if (next.size() != lanes)
            return fail(DrawStatus::InvalidInput);
        auto state = PrepareVertexWave(next, vs);
        if (!state)
            return fail(DrawStatus::InvalidInput);
        groups.push_back(std::move(*state));
        inputs.push_back(next);
        remaining = remaining.subspan(lanes);
    }
    if (!remaining.empty())
        return fail(DrawStatus::InvalidInput);
    const auto result = ExecuteCertifiedStage(contract, groups, vs.code, limits.instructions,
                                              vs.resources, backend);
    if (!result)
        return fail(DrawStatus::ShaderFailed);
    std::vector<VertexOutput> outputs;
    outputs.reserve(plan.vertices.size());
    for (std::size_t g = 0; g < inputs.size(); ++g) {
        const Word lanes = static_cast<Word>(inputs[g].size());
        for (Word lane = 0; lane < lanes; ++lane) {
            const auto pos = ReadTarget(result->groups[g], lanes, lane, 12);
            if (!pos || pos->written != 15)
                return fail(DrawStatus::ShaderFailed);
            VertexOutput out{inputs[g][lane].identity, pos->values, {}};
            if (!ReadVertexDistances(result->groups[g], lanes, lane, vs.clip_distance_mask,
                                     vs.cull_distance_mask, out, 0, vs.output_layout))
                return fail(DrawStatus::ShaderFailed);
            if (vs.read_point_size) {
                const auto point_size =
                    ReadPointSize(result->groups[g], lanes, lane, 0, vs.output_layout);
                if (!point_size)
                    return fail(DrawStatus::ShaderFailed);
                out.point_size = *point_size;
                out.has_point_size = true;
            }
            if (vs.read_viewport_index) {
                const auto viewport =
                    ReadViewportIndex(result->groups[g], lanes, lane, 0, vs.output_layout);
                if (!viewport)
                    return fail(DrawStatus::ShaderFailed);
                out.viewport_index = *viewport;
                out.has_viewport_index = true;
            }
            if (vs.read_render_target_index) {
                const auto target = ReadLayer(result->groups[g], lanes, lane, 0, vs.output_layout);
                if (!target)
                    return fail(DrawStatus::ShaderFailed);
                out.layer = *target;
                out.has_layer = true;
                out.render_target_index = *target;
                out.has_render_target_index = true;
            }
            if (vs.read_edge_flag) {
                const auto edge_flag =
                    ReadEdgeFlag(result->groups[g], lanes, lane, 0, vs.output_layout);
                if (!edge_flag)
                    return fail(DrawStatus::ShaderFailed);
                out.edge_flag = *edge_flag;
                out.has_edge_flag = true;
            }
            if (vs.read_vertex_kill_flag) {
                const auto kill =
                    ReadVertexKillFlag(result->groups[g], lanes, lane, 0, vs.output_layout);
                if (!kill)
                    return fail(DrawStatus::ShaderFailed);
                out.vertex_killed = *kill;
                out.has_vertex_kill_flag = true;
            }
            for (Word target : vs.parameters) {
                const auto p = ReadTarget(result->groups[g], lanes, lane, target);
                if (!p)
                    return fail(DrawStatus::ShaderFailed);
                out.parameters.push_back(*p);
            }
            outputs.push_back(std::move(out));
        }
    }
    if (!contract.Publish(vs.resources, *result))
        return fail(DrawStatus::ShaderFailed);
    return {DrawStatus::Success, std::move(outputs), static_cast<Word>(groups.size())};
}

template <typename Backend>
VertexEvaluation EvaluateVertexStage(const TriangleDrawPlan& plan, const VertexStage& vs,
                                     Backend& backend, DrawLimits limits = {}) {
    const auto fail = [](DrawStatus status) { return VertexEvaluation{status, {}, 0}; };
    if (plan.status != DrawStatus::Success)
        return fail(plan.status);
    if (!vs.output_layout.Valid())
        return fail(DrawStatus::InvalidInput);
    // MISC.z is decoded as the layer selector for this output contract and as
    // the vertex-kill boolean for the older kill contract. A single export
    // component cannot satisfy both interpretations in the same stage.
    if (vs.read_render_target_index && vs.read_vertex_kill_flag)
        return fail(DrawStatus::UnsupportedStage);
    if (vs.synchronized)
        return EvaluateSynchronizedVertexStage(plan, vs, backend, limits);
    const bool resource_writes =
        vs.resources.capture_context || !vs.resources.resource_updates.empty();
    if (!ReplayShaderAdmissible(vs.code, false, {}, true, LocalMemoryAccess::None, false,
                                false, resource_writes) ||
        !ReadOnlyBuffersAdmissible(vs.code, vs.resources) || vs.code.size() > limits.instructions ||
        vs.parameters.size() > 32)
        return fail(DrawStatus::UnsupportedStage);
    if (plan.vertices.size() > limits.vertices || plan.primitives.size() > limits.primitives)
        return fail(DrawStatus::CapacityExceeded);
    Word seen = 0;
    for (Word target : vs.parameters) {
        if (target < 32 || target >= 64 || (seen & (1u << (target - 32))))
            return fail(DrawStatus::InvalidInput);
        seen |= 1u << (target - 32);
    }
    std::vector<VertexOutput> outputs;
    outputs.reserve(plan.vertices.size());
    Word waves = 0;
    // Vertex waves have disjoint exports. Mutable guest resources require serial replay.
    // Preserve the exact guest wave boundaries and output order. A backend
    // supporting batched dispatch can process equal-size waves in parallel.
    constexpr std::size_t max_batch_waves = 16;
    while (outputs.size() < plan.vertices.size()) {
        const auto remaining = std::span{plan.vertices}.subspan(outputs.size());
        const auto first = NextVertexWave(remaining);
        if (first.empty())
            return fail(DrawStatus::InvalidInput);
        const Word count = static_cast<Word>(first.size());
        std::vector<WorkgroupState> groups;
        std::vector<std::span<const VertexInvocation>> inputs;
        std::size_t consumed = 0;
        const bool batchable = vs.resources.ParallelReadOnly();
        do {
            const auto next = NextVertexWave(remaining.subspan(consumed));
            if (next.size() != count)
                break;
            auto group = PrepareVertexWave(next, vs);
            if (!group)
                return fail(DrawStatus::ShaderFailed);
            groups.push_back(std::move(*group));
            inputs.push_back(next);
            consumed += next.size();
        } while (batchable && consumed < remaining.size() && groups.size() < max_batch_waves);

        auto packed = ExecuteStageGroups(backend, groups, vs.code, limits.instructions, vs.resources);
        if (!packed || packed->size() != inputs.size())
            return fail(DrawStatus::ShaderFailed);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            for (Word lane = 0; lane < count; ++lane) {
                const auto pos = ReadTarget((*packed)[i], count, lane, 12);
                if (!pos || pos->written != 15)
                    return fail(DrawStatus::ShaderFailed);
                VertexOutput out{inputs[i][lane].identity, pos->values, {}};
                if (!ReadVertexDistances((*packed)[i], count, lane, vs.clip_distance_mask,
                                         vs.cull_distance_mask, out, 0, vs.output_layout))
                    return fail(DrawStatus::ShaderFailed);
                if (vs.read_point_size) {
                    const auto point_size =
                        ReadPointSize((*packed)[i], count, lane, 0, vs.output_layout);
                    if (!point_size)
                        return fail(DrawStatus::ShaderFailed);
                    out.point_size = *point_size;
                    out.has_point_size = true;
                }
                if (vs.read_viewport_index) {
                    const auto viewport =
                        ReadViewportIndex((*packed)[i], count, lane, 0, vs.output_layout);
                    if (!viewport)
                        return fail(DrawStatus::ShaderFailed);
                    out.viewport_index = *viewport;
                    out.has_viewport_index = true;
                }
                if (vs.read_render_target_index) {
                    const auto target =
                        ReadLayer((*packed)[i], count, lane, 0, vs.output_layout);
                    if (!target)
                        return fail(DrawStatus::ShaderFailed);
                    out.layer = *target;
                    out.has_layer = true;
                    out.render_target_index = *target;
                    out.has_render_target_index = true;
                }
                if (vs.read_edge_flag) {
                    const auto edge_flag =
                        ReadEdgeFlag((*packed)[i], count, lane, 0, vs.output_layout);
                    if (!edge_flag)
                        return fail(DrawStatus::ShaderFailed);
                    out.edge_flag = *edge_flag;
                    out.has_edge_flag = true;
                }
                if (vs.read_vertex_kill_flag) {
                    const auto kill =
                        ReadVertexKillFlag((*packed)[i], count, lane, 0, vs.output_layout);
                    if (!kill)
                        return fail(DrawStatus::ShaderFailed);
                    out.vertex_killed = *kill;
                    out.has_vertex_kill_flag = true;
                }
                for (Word target : vs.parameters) {
                    const auto p = ReadTarget((*packed)[i], count, lane, target);
                    if (!p)
                        return fail(DrawStatus::ShaderFailed);
                    out.parameters.push_back(*p);
                }
                outputs.push_back(std::move(out));
            }
            ++waves;
        }
    }
    return {DrawStatus::Success, std::move(outputs), waves};
}

template <typename Backend>
DrawResult ExecuteEqaaTriangleDraw(
    const TriangleDrawPlan& plan, const VertexStage& vs, const FragmentStage& fs,
    const DrawRasterState& raster, const Fragment::MergerState& merger,
    Fragment::EqaaFrame& framebuffer, std::span<const Fragment::EqaaEpoch> epochs,
    Backend& backend, DrawLimits limits = {}) {
    if (vs.resources.MayWrite() || fs.resources.MayWrite())
        return {DrawStatus::UnsupportedStage};

    CertifiedDrawTransaction transaction;
    if ((vs.synchronized || fs.synchronized) &&
        (!transaction.RegisterIfSynchronized(vs) || !transaction.RegisterIfSynchronized(fs)))
        return {DrawStatus::InvalidInput};
    auto evaluated = EvaluateVertexStage(plan, vs, backend, limits);
    if (evaluated.status != DrawStatus::Success)
        return {evaluated.status};
    DrawResult streamout_capture;
    if (raster.streamout_enabled &&
        !CaptureSingleStreamIds(streamout_capture, evaluated.outputs, vs.output_layout))
        return {DrawStatus::UnsupportedStage};
    auto result = ExecuteEqaaTriangleFragments(evaluated.outputs, plan.primitives,
        fs, raster, merger, framebuffer, epochs, backend, limits);
    result.vertex_waves = evaluated.waves;
    if (result.status == DrawStatus::Success) {
        result.streamout_streams = std::move(streamout_capture.streamout_streams);
        result.streamout_records = std::move(streamout_capture.streamout_records);
        transaction.Commit();
    }
    return result;
}

struct PrimitiveReplayPlan {
    DrawStatus status = DrawStatus::Success;
    std::vector<Tessellation::ReplayPrimitive> primitives;
    std::vector<VertexOutput> generated_vertices;
};

inline std::optional<VertexOutput> MaterializeClippedVertex(
    const std::array<VertexOutput, 3>& original, const ClipVertex& clipped) {
    VertexOutput output = original[0];
    for (Word component = 0; component < 4; ++component) {
        const float value = static_cast<float>(clipped.position[component]);
        if (!std::isfinite(clipped.position[component]) || !std::isfinite(value))
            return std::nullopt;
        output.position[component] = std::bit_cast<Word>(value);
    }
    for (Word distance = 0; distance < 8; ++distance) {
        if (original[0].clip_distance_mask & (1u << distance)) {
            const float value = static_cast<float>(clipped.clip_distances[distance]);
            if (!std::isfinite(value))
                return std::nullopt;
            output.clip_distances[distance] = std::bit_cast<Word>(value);
        }
        if (original[0].cull_distance_mask & (1u << distance)) {
            const float value = static_cast<float>(clipped.cull_distances[distance]);
            if (!std::isfinite(value))
                return std::nullopt;
            output.cull_distances[distance] = std::bit_cast<Word>(value);
        }
    }
    const bool any_point_size =
        std::ranges::any_of(original, [](const auto& vertex) { return vertex.has_point_size; });
    if (any_point_size) {
        if (!std::ranges::all_of(original,
                                 [](const auto& vertex) { return vertex.has_point_size; }))
            return std::nullopt;
        double size = 0.0;
        for (Word corner = 0; corner < 3; ++corner) {
            const float value = std::bit_cast<float>(original[corner].point_size);
            if (!std::isfinite(value))
                return std::nullopt;
            size += clipped.basis[corner] * value;
        }
        const float value = static_cast<float>(size);
        if (!std::isfinite(value))
            return std::nullopt;
        output.point_size = std::bit_cast<Word>(value);
    }
    output.parameters.clear();
    for (const auto& first : original[0].parameters) {
        std::array<const RawTarget*, 3> targets{&first, nullptr, nullptr};
        Word written = first.written;
        for (Word corner = 1; corner < 3; ++corner) {
            const auto found = std::ranges::find(original[corner].parameters, first.target,
                                                 &RawTarget::target);
            if (found == original[corner].parameters.end()) {
                written = 0;
                break;
            }
            targets[corner] = &*found;
            written &= found->written;
        }
        if (!written)
            continue;
        RawTarget target{first.target, written, {}};
        for (Word component = 0; component < 4; ++component) {
            if (!(written & (1u << component)))
                continue;
            double value = 0.0;
            for (Word corner = 0; corner < 3; ++corner) {
                const float source = std::bit_cast<float>(targets[corner]->values[component]);
                if (!std::isfinite(source))
                    return std::nullopt;
                value += clipped.basis[corner] * source;
            }
            const float interpolated = static_cast<float>(value);
            if (!std::isfinite(interpolated))
                return std::nullopt;
            target.values[component] = std::bit_cast<Word>(interpolated);
        }
        output.parameters.push_back(target);
    }
    return output;
}

inline PrimitiveReplayPlan PrepareReplayPrimitives(
    std::span<const VertexOutput> outputs,
    std::span<const Tessellation::ReplayPrimitive> source_primitives, const VertexStage& vs,
    const FragmentStage& fs, const DrawRasterState& raster, DrawLimits limits = {}) {
    std::vector<Tessellation::ReplayPrimitive> visible;
    auto primitives = source_primitives;
    if (raster.vertex_kill) {
        if (!vs.read_vertex_kill_flag)
            return {DrawStatus::UnsupportedStage, {}};
        visible.reserve(source_primitives.size());
        for (const auto& primitive : source_primitives) {
            if (!primitive.corners || primitive.corners > 3)
                return {DrawStatus::InvalidInput, {}};
            bool killed = false;
            for (Word corner = 0; corner < primitive.corners; ++corner) {
                const Word slot = primitive.output_slots[corner];
                if (slot >= outputs.size() || !outputs[slot].has_vertex_kill_flag)
                    return {DrawStatus::InvalidInput, {}};
                killed |= outputs[slot].vertex_killed;
            }
            if (!killed)
                visible.push_back(primitive);
        }
        primitives = visible;
    }
    if (!raster.PolygonModeReplay())
        return {DrawStatus::Success,
                std::vector<Tessellation::ReplayPrimitive>(primitives.begin(),
                                                           primitives.end())};
    if (!raster.unit_point_line)
        return {DrawStatus::UnsupportedStage, {}};
    std::vector<Tessellation::ReplayPrimitive> lines;
    std::vector<VertexOutput> generated_vertices;
    lines.reserve(std::min<std::size_t>(primitives.size(), limits.primitives));
    const bool face_selected = raster.polygon_line_front || raster.polygon_line_back ||
                               raster.polygon_point_front || raster.polygon_point_back;
    for (const auto& primitive : primitives) {
        if (!primitive.corners || primitive.corners > 3 ||
            primitive.provoking_slot >= primitive.corners)
            return {DrawStatus::UnsupportedStage, {}};
        // Polygon mode transforms polygon primitives. Tessellation and
        // geometry output may also contain line/point primitives, which keep
        // their topology and pass through the existing raster coverage path.
        if (primitive.corners != 3) {
            if (!raster.unit_point_line)
                return {DrawStatus::UnsupportedStage, {}};
            if (lines.size() >= limits.primitives)
                return {DrawStatus::CapacityExceeded, {}};
            lines.push_back(primitive);
            continue;
        }
        std::array<VertexOutput, 3> original{};
        for (Word corner = 0; corner < 3; ++corner) {
            const Word slot = primitive.output_slots[corner];
            if (slot >= outputs.size())
                return {DrawStatus::InvalidInput, {}};
            original[corner] = outputs[slot];
        }
        const auto layer_of = [](const VertexOutput& vertex) -> std::optional<Word> {
            if (vertex.has_layer && vertex.has_render_target_index &&
                vertex.layer != vertex.render_target_index)
                return std::nullopt;
            if (vertex.has_layer)
                return vertex.layer;
            if (vertex.has_render_target_index)
                return vertex.render_target_index;
            return std::nullopt;
        };
        const bool layer_indexed = std::ranges::any_of(
            original, [](const auto& vertex) {
                return vertex.has_layer || vertex.has_render_target_index;
            });
        auto replay_primitive = primitive;
        replay_primitive.flat_provoking_output =
            primitive.output_slots[primitive.provoking_slot];
        replay_primitive.has_flat_provoking_output = true;
        if (layer_indexed) {
            for (const auto& vertex : original) {
                if (vertex.has_layer && vertex.has_render_target_index &&
                    vertex.layer != vertex.render_target_index)
                    return {DrawStatus::UnsupportedStage, {}};
            }
            const auto index = layer_of(original[primitive.provoking_slot]);
            if (!index || *index >= raster.layers)
                return {DrawStatus::UnsupportedStage, {}};
            replay_primitive.raster_layer_index = *index;
            replay_primitive.has_raster_layer_index = true;
        }
        Viewport primitive_viewport = raster.viewport;
        if (raster.viewport_indexed) {
            const auto& provoking = original[primitive.provoking_slot];
            if (!provoking.has_viewport_index ||
                provoking.viewport_index >= raster.viewports.size())
                return {DrawStatus::UnsupportedStage, {}};
            replay_primitive.raster_viewport_index = provoking.viewport_index;
            replay_primitive.has_raster_viewport_index = true;
            primitive_viewport = raster.viewports[provoking.viewport_index];
        }
        bool expand_edges = raster.edge_flag_lines;
        bool expand_points = false;
        std::optional<ClipResult> clipped;
        const bool front_face_input = std::ranges::any_of(
            fs.builtins, [](const auto& input) {
                return input.kind == FragmentBuiltin::FrontFaceInteger ||
                       input.kind == FragmentBuiltin::FrontFaceFloat;
            });
        if (face_selected || raster.clip.cull != CullMode::None || front_face_input) {
            clipped = ClipPrimitive(original, primitive.provoking_slot, primitive_viewport,
                                    raster.clip);
            if (clipped->status == Fragment::RasterStatus::Empty)
                continue;
            if (clipped->status != Fragment::RasterStatus::Success ||
                clipped->triangles.empty())
                return {DrawStatus::RasterFailed, {}};
            replay_primitive.raster_front_face =
                clipped->triangles.front().raster.positive_winding == raster.clip.front_positive;
            replay_primitive.has_raster_front_face = true;
        }
        if (face_selected) {
            if (clipped->boundary.size() < 3)
                return {DrawStatus::RasterFailed, {}};
            const bool front = replay_primitive.raster_front_face;
            expand_edges = front ? raster.polygon_line_front : raster.polygon_line_back;
            expand_points = front ? raster.polygon_point_front : raster.polygon_point_back;
            if (!expand_edges && !expand_points) {
                if (lines.size() >= limits.primitives)
                    return {DrawStatus::CapacityExceeded, {}};
                lines.push_back(replay_primitive);
                continue;
            }
            const auto original_slot = [&](const ClipVertex& vertex) -> std::optional<Word> {
                for (Word corner = 0; corner < 3; ++corner) {
                    bool matches = vertex.basis[corner] == 1.0;
                    for (Word other = 0; other < 3; ++other)
                        if (other != corner && vertex.basis[other] != 0.0)
                            matches = false;
                    if (matches)
                        return primitive.output_slots[corner];
                }
                return std::nullopt;
            };
            const bool clipped_boundary = std::ranges::any_of(
                clipped->boundary, [&](const auto& vertex) { return !original_slot(vertex); });
            if (clipped_boundary && (expand_edges || expand_points)) {
                if (expand_edges && vs.read_edge_flag) {
                    for (Word edge = 0; edge < 3; ++edge) {
                        const Word slot = primitive.output_slots[edge];
                        if (slot >= outputs.size() || !outputs[slot].has_edge_flag)
                            return {DrawStatus::InvalidInput, {}};
                    }
                }
                std::vector<Word> boundary_slots;
                boundary_slots.reserve(clipped->boundary.size());
                for (const auto& vertex : clipped->boundary) {
                    if (const auto slot = original_slot(vertex)) {
                        boundary_slots.push_back(*slot);
                        continue;
                    }
                    if (outputs.size() > limits.vertices ||
                        generated_vertices.size() >= limits.vertices - outputs.size() ||
                        outputs.size() + generated_vertices.size() >=
                            std::numeric_limits<Word>::max())
                        return {DrawStatus::CapacityExceeded, {}};
                    const auto generated = MaterializeClippedVertex(original, vertex);
                    if (!generated)
                        return {DrawStatus::ShaderFailed, {}};
                    boundary_slots.push_back(
                        static_cast<Word>(outputs.size() + generated_vertices.size()));
                    generated_vertices.push_back(*generated);
                }
                if (expand_points) {
                    for (const Word slot : boundary_slots) {
                        if (lines.size() >= limits.primitives)
                            return {DrawStatus::CapacityExceeded, {}};
                        auto point = replay_primitive;
                        point.corners = 1;
                        point.output_slots = {slot, Tessellation::InvalidSlot,
                                              Tessellation::InvalidSlot};
                        point.adjacency_slots.fill(Tessellation::InvalidSlot);
                        point.provoking_slot = 0;
                        lines.push_back(point);
                    }
                    continue;
                }
                for (std::size_t edge = 0; edge < boundary_slots.size(); ++edge) {
                    if (vs.read_edge_flag) {
                        const auto& first = clipped->boundary[edge];
                        const auto& second = clipped->boundary[(edge + 1) %
                                                               clipped->boundary.size()];
                        std::optional<Word> source_edge;
                        for (Word candidate = 0; candidate < 3; ++candidate) {
                            const Word opposite = (candidate + 2) % 3;
                            if (first.basis[opposite] == 0.0 &&
                                second.basis[opposite] == 0.0) {
                                source_edge = candidate;
                                break;
                            }
                        }
                        // A segment created by clipping lies on a clip plane,
                        // not on an original polygon edge, and has no GS edge flag.
                        if (!source_edge ||
                            !outputs[primitive.output_slots[*source_edge]].edge_flag)
                            continue;
                    }
                    if (lines.size() >= limits.primitives)
                        return {DrawStatus::CapacityExceeded, {}};
                    auto line = replay_primitive;
                    line.corners = 2;
                    line.output_slots = {boundary_slots[edge],
                                         boundary_slots[(edge + 1) % boundary_slots.size()],
                                         Tessellation::InvalidSlot};
                    line.adjacency_slots.fill(Tessellation::InvalidSlot);
                    line.provoking_slot = 0;
                    lines.push_back(line);
                }
                continue;
            }
        }
        if (expand_points) {
            for (Word corner = 0; corner < 3; ++corner) {
                if (lines.size() >= limits.primitives)
                    return {DrawStatus::CapacityExceeded, {}};
                const Word slot = primitive.output_slots[corner];
                if (slot >= outputs.size())
                    return {DrawStatus::InvalidInput, {}};
                auto point = replay_primitive;
                point.corners = 1;
                point.output_slots = {slot, Tessellation::InvalidSlot,
                                      Tessellation::InvalidSlot};
                point.adjacency_slots.fill(Tessellation::InvalidSlot);
                point.provoking_slot = 0;
                lines.push_back(point);
            }
            continue;
        }
        for (Word edge = 0; edge < 3; ++edge) {
            const Word first = primitive.output_slots[edge];
            const Word second = primitive.output_slots[(edge + 1) % 3];
            if (first >= outputs.size() || second >= outputs.size())
                return {DrawStatus::InvalidInput, {}};
            if (vs.read_edge_flag &&
                (!outputs[first].has_edge_flag || !outputs[second].has_edge_flag))
                return {DrawStatus::InvalidInput, {}};
            if (vs.read_edge_flag && !outputs[first].edge_flag)
                continue;
            if (lines.size() >= limits.primitives)
                return {DrawStatus::CapacityExceeded, {}};
            auto line = replay_primitive;
            line.corners = 2;
            line.output_slots = {first, second, Tessellation::InvalidSlot};
            line.adjacency_slots.fill(Tessellation::InvalidSlot);
            line.provoking_slot = 0;
            lines.push_back(line);
        }
    }
    return {DrawStatus::Success, std::move(lines), std::move(generated_vertices)};
}

template <typename Backend>
DrawResult ExecuteTriangleDraw(const TriangleDrawPlan& plan, const VertexStage& vs,
                               const FragmentStage& fs, const DrawRasterState& raster,
                               const Fragment::MergerState& merger,
                               std::span<Fragment::SampleState> framebuffer, Backend& backend,
                               DrawLimits limits = {}) {
    if ((raster.vertex_kill || raster.PolygonModeReplay()) &&
        (vs.synchronized || fs.synchronized))
        return {DrawStatus::UnsupportedStage};

    CertifiedDrawTransaction transaction;
    if ((vs.synchronized || fs.synchronized) &&
        (!transaction.RegisterIfSynchronized(vs) || !transaction.RegisterIfSynchronized(fs)))
        return {DrawStatus::InvalidInput};
    auto evaluated = EvaluateVertexStage(plan, vs, backend, limits);
    if (evaluated.status != DrawStatus::Success)
        return {evaluated.status};
    std::vector<Tessellation::ReplayPrimitive> replay_primitives;
    std::vector<VertexOutput> replay_outputs;
    std::span<const VertexOutput> draw_outputs = evaluated.outputs;
    auto primitives = std::span<const Tessellation::ReplayPrimitive>{plan.primitives};
    if (raster.vertex_kill || raster.PolygonModeReplay()) {
        auto replay = PrepareReplayPrimitives(evaluated.outputs, primitives, vs, fs, raster,
                                             limits);
        if (replay.status != DrawStatus::Success)
            return {replay.status};
        replay_primitives = std::move(replay.primitives);
        if (!replay.generated_vertices.empty()) {
            replay_outputs = evaluated.outputs;
            replay_outputs.insert(replay_outputs.end(), replay.generated_vertices.begin(),
                                  replay.generated_vertices.end());
            draw_outputs = replay_outputs;
        }
        primitives = replay_primitives;
    }
    DrawResult streamout_capture;
    if (raster.streamout_enabled &&
        !CaptureSingleStreamIds(streamout_capture, evaluated.outputs, vs.output_layout))
        return {DrawStatus::UnsupportedStage};
    auto result = ExecuteTriangleFragments(draw_outputs, primitives, fs, raster, merger,
                                           framebuffer, backend, limits);
    result.vertex_waves = evaluated.waves;
    if (result.status == DrawStatus::Success) {
        result.streamout_streams = std::move(streamout_capture.streamout_streams);
        result.streamout_records = std::move(streamout_capture.streamout_records);
        transaction.Commit();
    }
    return result;
}

struct TriangleDrawSubmission {
    const TriangleDrawPlan& plan;
    VertexStage vertex;
};

// Explicit normalized geometry stage. Triangle strips are expanded in invocation
// and emission order; Cut resets parity without joining adjacent strips.
struct GeometryStage {
    std::span<const Virtual::Instruction> code;
    std::span<const Word> user_data;
    Word input_targets{};
    Word input_corners = 3;
    Word output_targets{};
    Word input_special_targets{};
    Word output_special_targets{};
    Word input_special_components{};
    Word output_special_components{};
    Word input_slot{};
    Word output_slot{};
    Word max_vertices{};
    // GCN stream 0 can emit points, lines or triangle strips.  The replay
    // rasterizer already consumes 1/2/3-corner primitives; keep the GS
    // topology explicit instead of manufacturing degenerate triangles.
    Word output_corners = 3;
    ReadOnlyBufferSet resources{};
    bool last_provoking = true;
    const SynchronizedStageContract* synchronized{};
    Word clip_distance_mask{};
    Word cull_distance_mask{};
    bool read_point_size{};
    bool read_viewport_index{};
    bool read_render_target_index{};
    bool read_gs_cut_flag{};
    bool read_edge_flag{};
    bool input_edge_flag{};
    bool read_vertex_kill_flag{};
    GraphicsOutputLayout output_layout = GraphicsOutputLayout::AllEnabled();
    // S_SENDMSG's stream selector is independent of the rasterization stream
    // configured by the draw registers. Capture every stream in the private
    // ring, then feed only this selected stream to primitive assembly.
    Word raster_stream{};
    Word output_stream_mask = 1;
};
struct GeometryResult {
    DrawStatus status = DrawStatus::Success;
    std::vector<VertexOutput> vertices;
    std::vector<Tessellation::ReplayPrimitive> primitives;
    std::vector<GeometryStreamOutput> stream_outputs;
};

template <typename Backend>
GeometryResult ExecuteGeometryStage(std::span<const VertexOutput> vertices,
                                    std::span<const Tessellation::ReplayPrimitive> primitives,
                                    const GeometryStage& gs, Backend& backend, bool strict,
                                    DrawLimits limits = {}) {
    const auto fail = [](DrawStatus status) { return GeometryResult{status, {}, {}}; };
    if (strict)
        return fail(DrawStatus::UnverifiedTopology);
    if (!gs.max_vertices || gs.max_vertices > 256 || gs.raster_stream > 3 ||
        !gs.output_stream_mask || (gs.output_stream_mask & ~15u) ||
        gs.output_corners < 1 ||
        gs.output_corners > 3 || !gs.input_corners ||
        gs.input_corners == 5 || gs.input_corners > Tessellation::ReplayPrimitive::MaxCorners ||
        gs.input_slot == gs.output_slot ||
        gs.input_slot > Virtual::ScalarRegisters - 4 || gs.input_slot % 4 ||
        gs.output_slot > Virtual::ScalarRegisters - 4 || gs.output_slot % 4 ||
        gs.user_data.size() > Virtual::ScalarRegisters || !gs.resources.Valid() ||
        gs.code.size() > limits.instructions || primitives.size() > limits.primitives ||
        !ReplayShaderAdmissible(gs.code, false, {}, true, LocalMemoryAccess::None, false, true,
                                gs.resources.MayWrite() ||
                                    (gs.synchronized && !gs.synchronized->gds.empty()),
                                gs.synchronized != nullptr))
        return fail(DrawStatus::UnsupportedStage);
    if ((gs.clip_distance_mask & ~0xffu) || (gs.cull_distance_mask & ~0xffu) ||
        (gs.clip_distance_mask & gs.cull_distance_mask) || !gs.output_layout.Valid())
        return fail(DrawStatus::InvalidInput);
    for (Word vector = 0; vector < 2; ++vector) {
        const auto kind = vector == 0 ? GraphicsOutputVector::ClipCull0
                                      : GraphicsOutputVector::ClipCull1;
        const Word first = vector * 4;
        const Word enabled = ((gs.clip_distance_mask | gs.cull_distance_mask) >> first) & 15u;
        const Word special = vector == 0 ? Virtual::GeometrySpecialClipCull0
                                         : Virtual::GeometrySpecialClipCull1;
        const bool exported = (gs.output_special_targets & special) != 0;
        if (bool(enabled) != exported || (exported && !gs.output_layout.RawTarget(kind)))
            return fail(DrawStatus::UnsupportedStage);
    }
    if ((gs.output_special_targets & Virtual::GeometrySpecialMisc) &&
        !gs.output_layout.RawTarget(GraphicsOutputVector::Misc))
        return fail(DrawStatus::UnsupportedStage);
    if (gs.synchronized && !gs.synchronized->Valid(gs.resources))
        return fail(DrawStatus::InvalidInput);
    GeometryResult result;
    const auto valid_special_targets = [](Word targets) {
        return !(targets & ~(Virtual::GeometrySpecialMisc |
                             Virtual::GeometrySpecialClipCull0 |
                             Virtual::GeometrySpecialClipCull1));
    };
    if (!valid_special_targets(gs.input_special_targets) ||
        !valid_special_targets(gs.output_special_targets))
        return fail(DrawStatus::InvalidInput);
    if ((gs.input_special_components & ~0xfffu) ||
        (gs.output_special_components & ~0xfffu))
        return fail(DrawStatus::InvalidInput);
    const Word required_output_misc = (gs.read_point_size ? 1u : 0u) |
                                      ((gs.read_edge_flag || gs.read_gs_cut_flag) ? 2u : 0u) |
                                      ((gs.read_render_target_index || gs.read_vertex_kill_flag)
                                           ? 4u
                                           : 0u) |
                                      (gs.read_viewport_index ? 8u : 0u);
    if ((gs.output_special_components & required_output_misc) != required_output_misc)
        return fail(DrawStatus::UnsupportedStage);
    if ((gs.input_edge_flag &&
         (!(gs.input_special_targets & Virtual::GeometrySpecialMisc) ||
          !(gs.input_special_components & 2u))) ||
        (gs.read_edge_flag &&
         (!(gs.output_special_targets & Virtual::GeometrySpecialMisc) ||
          !(gs.output_special_components & 2u))) ||
        (gs.read_vertex_kill_flag &&
         (!(gs.output_special_targets & Virtual::GeometrySpecialMisc) ||
          !(gs.output_special_components & 4u) || gs.read_render_target_index)) ||
        (gs.read_gs_cut_flag && (gs.read_edge_flag || gs.input_edge_flag)))
        return fail(DrawStatus::UnsupportedStage);
    const Word inputs = 4 * (1 + std::popcount(gs.input_targets) +
                             std::popcount(gs.input_special_targets));
    const Word stride = 1 + 4 * (1 + std::popcount(gs.output_targets) +
                                 std::popcount(gs.output_special_targets));
    const Word output_stream_count = std::popcount(gs.output_stream_mask);
    const auto output_stream_index = [&](Word stream) -> std::optional<Word> {
        if (stream >= 4 || !(gs.output_stream_mask & (1u << stream)))
            return std::nullopt;
        return static_cast<Word>(std::popcount(gs.output_stream_mask & ((1u << stream) - 1u)));
    };
    Word emitted_stream_mask = 0;
    for (const auto& inst : gs.code) {
        if (inst.op != Virtual::Op::GeometryEmit)
            continue;
        const Word stream = static_cast<Word>(
            (inst.imm & Virtual::GeometryEmitStreamMask) >> Virtual::GeometryEmitStreamShift);
        if (!output_stream_index(stream))
            return fail(DrawStatus::UnsupportedStage);
        emitted_stream_mask |= 1u << stream;
    }
    if (gs.output_stream_mask != (emitted_stream_mask ? emitted_stream_mask : 1u))
        return fail(DrawStatus::InvalidInput);
    struct GeometryWorkgroup {
        std::size_t first;
        WorkgroupState state;
        std::vector<Gpu::RawBinding> bindings;
        std::vector<Word> storage;
        std::vector<Word> stream;
    };
    constexpr bool supports_private_batch =
        requires(std::span<const DrawPrivateStageGroup> groups) {
            backend.ExecutePrivateStageBatch(groups, gs.code, limits.instructions);
        };
    const Word batch_limit = gs.synchronized
                                 ? gs.synchronized->deferred_participants
                                       ? Virtual::GwsMaxGroups
                                       : static_cast<Word>(gs.synchronized->wave_lanes.size())
                                 : supports_private_batch && gs.resources.ParallelReadOnly() ? 16u : 1u;
    if (gs.synchronized && primitives.empty() &&
        !gs.synchronized->deferred_participants)
        return fail(DrawStatus::InvalidInput);
    if (primitives.empty())
        return result;
    for (std::size_t first = 0; first < primitives.size();) {
        std::vector<GeometryWorkgroup> jobs;
        std::uint64_t snapshot_words = 0;
        while (first < primitives.size() && jobs.size() < batch_limit) {
            Word lanes = 1;
            while (lanes < Virtual::Width && first + lanes < primitives.size() &&
                   primitives[first + lanes].patch == primitives[first].patch)
                ++lanes;
            // A batch cannot exceed the private-resource memory budget.
            while (lanes > 1 && std::uint64_t{lanes} * output_stream_count *
                                    gs.max_vertices * stride > 500000)
                --lanes;
            const auto input_ring_words =
                4 + std::uint64_t{lanes} * gs.input_corners * inputs;
            const auto output_ring_words =
                6 + std::uint64_t{lanes} * output_stream_count +
                std::uint64_t{lanes} * output_stream_count * gs.max_vertices * stride;
            const auto required = input_ring_words + output_ring_words;
            const auto words = required + gs.resources.storage.size();
            if (words > Gpu::MaxGraphicsSnapshotWords)
                return fail(DrawStatus::CapacityExceeded);
            if (gs.synchronized) {
                if (!gs.synchronized->deferred_participants &&
                    gs.synchronized->wave_lanes[jobs.size()] != lanes)
                    return fail(DrawStatus::InvalidInput);
                const auto retained = required + Gpu::GroupWords(lanes, 0) + output_ring_words;
                if (retained > DrawSynchronizedBatch::MaxCheckpointBytes / sizeof(Word) - snapshot_words)
                    return fail(DrawStatus::CapacityExceeded);
                snapshot_words += retained;
            } else {
                if (!jobs.empty() && words > Gpu::MaxGraphicsSnapshotWords - snapshot_words)
                    break;
                snapshot_words += words;
            }
            // Synchronized execution stores the shared resource table
            // once, so the per-wave GS ring contains synthetic data only.
            std::vector<Word> storage;
            std::vector<Gpu::RawBinding> bindings;
            if (!gs.synchronized) {
                storage.assign(gs.resources.storage.begin(), gs.resources.storage.end());
                bindings.assign(gs.resources.bindings.begin(), gs.resources.bindings.end());
            }
            const Word input_start = static_cast<Word>(storage.size());
            storage.push_back(gs.input_corners);
            storage.push_back(gs.input_targets);
            storage.push_back(gs.input_special_targets);
            storage.push_back(gs.input_special_components);
            WorkgroupState group(lanes, 0);
            auto& wave = group.Waves()[0];
            for (Word s = 0; s < gs.user_data.size(); ++s)
                wave.SetScalar(s, gs.user_data[s]);
            for (Word lane = 0; lane < lanes; ++lane) {
                const auto& primitive = primitives[first + lane];
                if (primitive.corners != gs.input_corners)
                    return fail(DrawStatus::UnsupportedStage);
                wave.SetVector(2, lane, primitive.ordinal);
                for (Word corner = 0; corner < gs.input_corners; ++corner) {
                    const Word address_reg = corner < 2 ? corner : corner + 1;
                    wave.SetVector(address_reg, lane, 4 * corner);
                }
                for (Word corner = 0; corner < gs.input_corners; ++corner) {
                    const Word slot = primitive.Slot(corner);
                    if (slot >= vertices.size() || vertices[slot].patch != primitive.patch)
                        return fail(DrawStatus::InvalidInput);
                    const auto& vertex = vertices[slot];
                    storage.insert(storage.end(), vertex.position.begin(), vertex.position.end());
                    const auto append_special = [&](Word t) {
                        const Word component_mask = t == 13
                                                        ? gs.input_special_components & 0xfu
                                                        : t == 14
                                                              ? (gs.input_special_components >> 4) & 0xfu
                                                              : (gs.input_special_components >> 8) & 0xfu;
                        if (t == 14 || t == 15) {
                            const Word first = (t - 14) * 4;
                            const Word mask = ((gs.clip_distance_mask | gs.cull_distance_mask) >> first) & 15u;
                            if (component_mask != mask)
                                return false;
                            for (Word component = 0; component < 4; ++component) {
                                const Word index = first + component;
                                storage.push_back(!(component_mask & (1u << component)) ? 0
                                      : gs.clip_distance_mask & (1u << index)
                                                      ? vertex.clip_distances[index]
                                                      : vertex.cull_distances[index]);
                            }
                            return true;
                        }
                        if (t == 13) {
                            const Word required = (gs.read_point_size ? 1u : 0u) |
                                                  (gs.input_edge_flag ? 2u : 0u) |
                                                  (gs.read_render_target_index ? 4u : 0u) |
                                                  (gs.read_viewport_index ? 8u : 0u);
                            if (component_mask &&
                                (gs.read_gs_cut_flag || component_mask != required))
                                return false;
                            if (!component_mask) {
                                storage.insert(storage.end(), 4, 0);
                                return true;
                            }
                            if (gs.read_point_size) {
                                if (!vertex.has_point_size)
                                    return false;
                                storage.push_back(vertex.point_size);
                            } else {
                                storage.push_back(0);
                            }
                            if (gs.input_edge_flag) {
                                if (!vertex.has_edge_flag)
                                    return false;
                                storage.push_back(vertex.edge_flag ? 0x3f800000u : 0u);
                            } else {
                                storage.push_back(0);
                            }
                            if (gs.read_render_target_index) {
                                if (!vertex.has_render_target_index)
                                    return false;
                                if (vertex.has_layer &&
                                    vertex.layer != vertex.render_target_index)
                                    return false;
                                storage.push_back(vertex.has_layer ? vertex.layer
                                                                   : vertex.render_target_index);
                            } else {
                                storage.push_back(0);
                            }
                            if (gs.read_viewport_index) {
                                if (!vertex.has_viewport_index)
                                    return false;
                                storage.push_back(vertex.viewport_index);
                            } else {
                                storage.push_back(0);
                            }
                            return true;
                        }
                        return false;
                    };
                    if (gs.input_special_targets & Virtual::GeometrySpecialMisc &&
                        !append_special(13))
                        return fail(DrawStatus::UnsupportedStage);
                    if (gs.input_special_targets & Virtual::GeometrySpecialClipCull0 &&
                        !append_special(14))
                        return fail(DrawStatus::UnsupportedStage);
                    if (gs.input_special_targets & Virtual::GeometrySpecialClipCull1 &&
                        !append_special(15))
                        return fail(DrawStatus::UnsupportedStage);
                    for (Word t = 0; t < 32; ++t) {
                        if (!(gs.input_targets & (1u << t)))
                            continue;
                        const auto p = std::ranges::find_if(
                            vertex.parameters, [=](const auto& x) { return x.target == t + 32; });
                        if (p == vertex.parameters.end() || p->written != 15)
                            return fail(DrawStatus::InvalidInput);
                        storage.insert(storage.end(), p->values.begin(), p->values.end());
                    }
                }
            }
            bindings.push_back({{},
                                input_start,
                                4 + lanes * gs.input_corners * inputs,
                                gs.input_slot,
                                Virtual::ResourceKind::GeometryInput});
            const Word output_start = static_cast<Word>(storage.size());
            const Word output_words = static_cast<Word>(
                6 + std::uint64_t{lanes} * output_stream_count +
                std::uint64_t{lanes} * output_stream_count * gs.max_vertices * stride);
            storage.resize(output_start + output_words);
            storage[output_start] = gs.max_vertices;
            storage[output_start + 1] = gs.output_targets;
            storage[output_start + 2] = gs.output_special_targets;
            storage[output_start + 3] = gs.output_special_components;
            storage[output_start + 4] = gs.output_layout.Encode();
            storage[output_start + 5] = gs.output_stream_mask;
            bindings.push_back({{},
                                output_start,
                                output_words,
                                gs.output_slot,
                                Virtual::ResourceKind::GeometryStream});
            if (gs.synchronized) {
                auto combined = std::vector<Gpu::RawBinding>(gs.resources.bindings.begin(),
                                                             gs.resources.bindings.end());
                auto combined_words = std::vector<Word>(gs.resources.storage.begin(),
                                                         gs.resources.storage.end());
                const Word prefix = static_cast<Word>(combined_words.size());
                for (auto binding : bindings) {
                    binding.first += prefix;
                    combined.push_back(binding);
                }
                combined_words.insert(combined_words.end(), storage.begin(), storage.end());
                if (!ReadOnlyBuffersAdmissible(gs.code,
                        gs.resources.WithScratch(combined, combined_words), false,
                        !gs.synchronized->gds.empty()))
                    return fail(DrawStatus::UnsupportedStage);
            } else if (!ReadOnlyBuffersAdmissible(gs.code, gs.resources.WithScratch(bindings, storage))) {
                return fail(DrawStatus::UnsupportedStage);
            }
            jobs.push_back({first, std::move(group), std::move(bindings), std::move(storage),
                            std::vector<Word>(output_words)});
            first += lanes;
        }
        std::optional<DrawSynchronizedBatch::Output> synchronized;
        if (gs.synchronized) {
            // Never split a certified synchronization participant set.
            if (first != primitives.size() || jobs.empty() ||
                (!gs.synchronized->deferred_participants && jobs.size() != batch_limit))
                return fail(DrawStatus::InvalidInput);
            std::vector<WorkgroupState> groups;
            std::vector<ReadOnlyBufferSet> scratch;
            groups.reserve(jobs.size());
            scratch.reserve(jobs.size());
            for (auto& job : jobs) {
                groups.push_back(std::move(job.state));
                scratch.push_back({job.bindings, job.storage});
            }
            synchronized = ExecuteCertifiedStage(*gs.synchronized, groups, gs.code,
                                                  limits.instructions, gs.resources, backend, scratch);
            if (!synchronized)
                return fail(DrawStatus::ShaderFailed);
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                if (synchronized->stage_outputs[i].size() != jobs[i].stream.size())
                    return fail(DrawStatus::ShaderFailed);
                jobs[i].stream = std::move(synchronized->stage_outputs[i]);
                jobs[i].state = std::move(groups[i]);
            }
        } else if constexpr (supports_private_batch) {
            if (jobs.size() > 1) {
                std::vector<DrawPrivateStageGroup> groups;
                groups.reserve(jobs.size());
                for (auto& job : jobs) {
                    groups.push_back({&job.state, gs.resources.WithScratch(job.bindings, job.storage),
                                      job.stream});
                }
                if (!backend.ExecutePrivateStageBatch(groups, gs.code, limits.instructions))
                    return fail(DrawStatus::ShaderFailed);
            }
        }
        for (auto& job : jobs) {
            if (!gs.synchronized) {
                if (jobs.size() == 1 &&
                    !backend.Execute(job.state, gs.code, limits.instructions,
                                     gs.resources.WithScratch(job.bindings, job.storage), job.stream))
                    return fail(DrawStatus::ShaderFailed);
                if (!gs.resources.PublishScratch(job.storage))
                    return fail(DrawStatus::ShaderFailed);
            }
            const Word lanes = job.state.InvocationCount();
            const auto& stream = job.stream;
            const std::uint64_t max_stream_records =
                std::uint64_t{limits.vertices} * output_stream_count;
            for (Word lane = 0; lane < lanes; ++lane) {
                const auto& input_primitive = primitives[job.first + lane];
                for (Word output_stream = 0; output_stream < 4; ++output_stream) {
                    const auto stream_index = output_stream_index(output_stream);
                    if (!stream_index)
                        continue;
                    const Word count =
                        stream[6 + lane * output_stream_count + *stream_index];
                    if (count > gs.max_vertices ||
                        std::uint64_t{result.stream_outputs.size()} + count > max_stream_records)
                        return fail(DrawStatus::CapacityExceeded);
                    const bool rasterize_stream = output_stream == gs.raster_stream;
                    if (rasterize_stream &&
                        count > limits.vertices - result.vertices.size())
                        return fail(DrawStatus::CapacityExceeded);
                    Word length = 0;
                    std::array<Word, 3> pending{};
                    for (Word i = 0; i < count; ++i) {
                        Word src = static_cast<Word>(
                            6 + std::uint64_t{lanes} * output_stream_count +
                            (std::uint64_t{*stream_index} * lanes + lane) *
                                gs.max_vertices * stride +
                            std::uint64_t{i} * stride);
                        bool cut = stream[src++] != 0;
                        if (stream[src - 1] > 1)
                            return fail(DrawStatus::ShaderFailed);
                        VertexOutput vertex{input_primitive.patch, {}, {}};
                        std::vector<RawTarget> targets;
                        targets.reserve(2 + std::popcount(gs.output_special_targets) +
                                        std::popcount(gs.output_targets));
                        for (Word& component : vertex.position)
                            component = stream[src++];
                        targets.push_back({12, 15, vertex.position});
                        bool invalid_output = false;
                        const auto read_special = [&](GraphicsOutputVector vector,
                                                      Word target_id) {
                            const Word component_mask =
                                vector == GraphicsOutputVector::Misc
                                    ? gs.output_special_components & 0xfu
                                    : vector == GraphicsOutputVector::ClipCull0
                                          ? (gs.output_special_components >> 4) & 0xfu
                                          : (gs.output_special_components >> 8) & 0xfu;
                            if (!component_mask) {
                                invalid_output = true;
                                return;
                            }
                            RawTarget target{target_id, component_mask, {}};
                            for (Word& component : target.values)
                                component = stream[src++];
                            targets.push_back(target);
                            if (vector == GraphicsOutputVector::ClipCull0 ||
                                vector == GraphicsOutputVector::ClipCull1) {
                                const Word first =
                                    vector == GraphicsOutputVector::ClipCull0 ? 0u : 4u;
                                const Word mask =
                                    ((gs.clip_distance_mask | gs.cull_distance_mask) >> first) & 15u;
                                if (!mask || (component_mask & mask) != mask) {
                                    invalid_output = true;
                                    return;
                                }
                                for (Word component = 0; component < 4; ++component) {
                                    const Word index = first + component;
                                    if (gs.clip_distance_mask & (1u << index))
                                        vertex.clip_distances[index] = target.values[component];
                                    else
                                        vertex.cull_distances[index] = target.values[component];
                                }
                                if (gs.clip_distance_mask & (0xfu << first))
                                    vertex.clip_distance_mask |=
                                        gs.clip_distance_mask & (0xfu << first);
                                if (gs.cull_distance_mask & (0xfu << first))
                                    vertex.cull_distance_mask |=
                                        gs.cull_distance_mask & (0xfu << first);
                            } else if (vector == GraphicsOutputVector::Misc) {
                                if (gs.read_gs_cut_flag)
                                    cut = cut || target.values[1] != 0;
                                if (gs.read_vertex_kill_flag) {
                                    if (target.values[2] != 0 &&
                                        target.values[2] != 0x3f800000u) {
                                        invalid_output = true;
                                    } else {
                                        vertex.vertex_killed = target.values[2] != 0;
                                        vertex.has_vertex_kill_flag = true;
                                    }
                                }
                                if (gs.read_edge_flag) {
                                    if (target.values[1] != 0 &&
                                        target.values[1] != 0x3f800000u) {
                                        invalid_output = true;
                                    } else {
                                        vertex.edge_flag = target.values[1] != 0;
                                        vertex.has_edge_flag = true;
                                    }
                                }
                                if (gs.read_point_size) {
                                    vertex.point_size = target.values[0];
                                    vertex.has_point_size = true;
                                }
                                if (gs.read_viewport_index) {
                                    vertex.viewport_index = target.values[3];
                                    vertex.has_viewport_index = true;
                                }
                                if (gs.read_render_target_index) {
                                    vertex.layer = target.values[2];
                                    vertex.has_layer = true;
                                    vertex.render_target_index = target.values[2];
                                    vertex.has_render_target_index = true;
                                }
                            }
                        };
                        for (Word target = GraphicsOutputLayout::FirstSpecialTarget;
                             target < GraphicsOutputLayout::FirstSpecialTarget +
                                          gs.output_layout.count;
                             ++target) {
                            const auto vector = gs.output_layout.VectorForPackedTarget(target);
                            if (!vector)
                                return fail(DrawStatus::InvalidInput);
                            const Word bit = *vector == GraphicsOutputVector::Misc
                                                 ? Virtual::GeometrySpecialMisc
                                             : *vector == GraphicsOutputVector::ClipCull0
                                                 ? Virtual::GeometrySpecialClipCull0
                                                 : Virtual::GeometrySpecialClipCull1;
                            if (gs.output_special_targets & bit)
                                read_special(*vector, target);
                        }
                        for (Word target = 0; target < 32; ++target) {
                            if (!(gs.output_targets & (1u << target)))
                                continue;
                            RawTarget parameter{target + 32, 15, {}};
                            for (Word& component : parameter.values)
                                component = stream[src++];
                            vertex.parameters.push_back(parameter);
                            targets.push_back(parameter);
                        }
                        if (invalid_output)
                            return fail(DrawStatus::InvalidInput);
                        result.stream_outputs.push_back(
                            {job.first + lane, input_primitive.ordinal, lane, output_stream, i,
                             cut, std::move(targets), std::move(vertex)});
                        if (!rasterize_stream)
                            continue;
                        const VertexOutput& raster_vertex = result.stream_outputs.back().vertex;
                        const Word slot = static_cast<Word>(result.vertices.size());
                        result.vertices.push_back(raster_vertex);
                        if (gs.output_corners == 1) {
                            if (result.primitives.size() >= limits.primitives)
                                return fail(DrawStatus::CapacityExceeded);
                            result.primitives.push_back(
                                {input_primitive.patch,
                                 static_cast<Word>(result.primitives.size()), 1,
                                 {slot, Tessellation::InvalidSlot, Tessellation::InvalidSlot}, {}, 0});
                        } else if (gs.output_corners == 2) {
                            if (length) {
                                if (result.primitives.size() >= limits.primitives)
                                    return fail(DrawStatus::CapacityExceeded);
                                const Word provoking = gs.last_provoking ? 1u : 0u;
                                result.primitives.push_back(
                                    {input_primitive.patch,
                                     static_cast<Word>(result.primitives.size()), 2,
                                     {pending[0], slot, Tessellation::InvalidSlot}, {}, provoking});
                            }
                            pending[0] = slot;
                            length = 1;
                        } else {
                            pending[length % 3] = slot;
                            ++length;
                        }
                        if (gs.output_corners == 3 && length >= 3) {
                            if (result.primitives.size() >= limits.primitives)
                                return fail(DrawStatus::CapacityExceeded);
                            std::array<Word, 3> tri{pending[(length - 3) % 3],
                                                    pending[(length - 2) % 3],
                                                    pending[(length - 1) % 3]};
                            Word provoking = gs.last_provoking ? 2 : 0;
                            if ((length - 3) & 1u) {
                                std::swap(tri[0], tri[1]);
                                if (!gs.last_provoking)
                                    provoking = 1;
                            }
                            result.primitives.push_back(
                                {input_primitive.patch,
                                 static_cast<Word>(result.primitives.size()), 3, tri, {}, provoking});
                        }
                        if (cut)
                            length = 0;
                    }
                }
            }
        }
        // Validate every emitted vertex and primitive before publication.
        if (synchronized && !gs.synchronized->Publish(gs.resources, *synchronized))
            return fail(DrawStatus::ShaderFailed);
    }
    return result;
}

template <typename Backend>
DrawResult ExecuteGeometryTriangleDraw(std::span<const VertexOutput> vertices,
                                       std::span<const Tessellation::ReplayPrimitive> primitives,
                                       const GeometryStage& gs, const FragmentStage& fs,
                                       const DrawRasterState& raster,
                                       const Fragment::MergerState& merger,
                                       std::span<Fragment::SampleState> framebuffer,
                                       Backend& backend, bool strict, DrawLimits limits = {}) {
    if ((raster.vertex_kill || raster.PolygonModeReplay()) &&
        (gs.synchronized || fs.synchronized))
        return {DrawStatus::UnsupportedStage};

    CertifiedDrawTransaction transaction;
    if (!strict && (gs.synchronized || fs.synchronized) &&
        (!transaction.RegisterIfSynchronized(gs) || !transaction.RegisterIfSynchronized(fs)))
        return {DrawStatus::InvalidInput};
    auto geometry = ExecuteGeometryStage(vertices, primitives, gs, backend, strict, limits);
    if (geometry.status != DrawStatus::Success)
        return {geometry.status};
    std::vector<Tessellation::ReplayPrimitive> replay_primitives;
    std::vector<VertexOutput> replay_outputs;
    std::span<const VertexOutput> draw_outputs = geometry.vertices;
    auto replay = std::span<const Tessellation::ReplayPrimitive>{geometry.primitives};
    if (raster.vertex_kill || raster.PolygonModeReplay()) {
        VertexStage edge_reader{};
        edge_reader.read_edge_flag = gs.read_edge_flag;
        edge_reader.read_vertex_kill_flag = gs.read_vertex_kill_flag;
        auto prepared = PrepareReplayPrimitives(geometry.vertices, replay, edge_reader, fs,
                                                raster, limits);
        if (prepared.status != DrawStatus::Success)
            return {prepared.status};
        replay_primitives = std::move(prepared.primitives);
        if (!prepared.generated_vertices.empty()) {
            replay_outputs = geometry.vertices;
            replay_outputs.insert(replay_outputs.end(), prepared.generated_vertices.begin(),
                                  prepared.generated_vertices.end());
            draw_outputs = replay_outputs;
        }
        replay = replay_primitives;
    }
    DrawResult streamout_capture;
    if (raster.streamout_enabled &&
        !CaptureGeometryStreamIds(streamout_capture, geometry.stream_outputs))
        return {DrawStatus::UnsupportedStage};
    auto result = ExecuteTriangleFragments(draw_outputs, replay, fs, raster, merger,
                                           framebuffer, backend, limits);
    if (result.status == DrawStatus::Success) {
        result.geometry_stream_outputs = std::move(geometry.stream_outputs);
        result.streamout_streams = std::move(streamout_capture.streamout_streams);
        result.streamout_records = std::move(streamout_capture.streamout_records);
        transaction.Commit();
    }
    return result;
}

template <typename Backend>
DrawResult ExecuteVertexGeometryDraw(const TriangleDrawPlan& plan, const VertexStage& vs,
                                     const GeometryStage& gs, const FragmentStage& fs,
                                     const DrawRasterState& raster,
                                     const Fragment::MergerState& merger,
                                     std::span<Fragment::SampleState> framebuffer, Backend& backend,
                                     DrawLimits limits = {}) {
    if ((raster.vertex_kill || raster.PolygonModeReplay()) &&
        (vs.synchronized || gs.synchronized || fs.synchronized))
        return {DrawStatus::UnsupportedStage};

    CertifiedDrawTransaction transaction;
    if ((vs.synchronized || gs.synchronized || fs.synchronized) &&
        (!transaction.RegisterIfSynchronized(vs) || !transaction.RegisterIfSynchronized(gs) ||
         !transaction.RegisterIfSynchronized(fs)))
        return {DrawStatus::InvalidInput};
    auto evaluated = EvaluateVertexStage(plan, vs, backend, limits);
    if (evaluated.status != DrawStatus::Success)
        return {evaluated.status};
    auto result = ExecuteGeometryTriangleDraw(evaluated.outputs, plan.primitives, gs, fs, raster,
                                              merger, framebuffer, backend, false, limits);
    result.vertex_waves = evaluated.waves;
    if (result.status == DrawStatus::Success)
        transaction.Commit();
    return result;
}

template <typename Backend>
DrawResult ExecuteTriangleDrawBatch(std::span<const TriangleDrawSubmission> draws,
                                    const FragmentStage& fs, const DrawRasterState& raster,
                                    const Fragment::MergerState& merger,
                                    std::span<Fragment::SampleState> framebuffer, Backend& backend,
                                    DrawLimits limits = {}, const GeometryStage* gs = nullptr) {
    const bool certified = fs.synchronized || (gs && gs->synchronized) ||
        std::ranges::any_of(draws, [](const auto& draw) { return draw.vertex.synchronized; });
    if (certified && (raster.vertex_kill || raster.PolygonModeReplay()))
        return {DrawStatus::UnsupportedStage};
    if (certified && draws.size() != 1)
        return {DrawStatus::UnsupportedStage};
    CertifiedDrawTransaction transaction;
    if (certified &&
        (!transaction.RegisterIfSynchronized(draws.front().vertex) ||
         !transaction.RegisterIfSynchronized(fs) ||
         (gs && !transaction.RegisterIfSynchronized(*gs))))
        return {DrawStatus::InvalidInput};
    Word quad_count = 0;
    DrawResult result;
    std::vector<GeometryStreamOutput> geometry_stream_outputs;
    std::vector<StreamOutRecord> streamout_records;
    std::vector<Word> streamout_streams;
    std::vector<Fragment::OrderedSampleEvent> events;
    auto geometry_limits = limits;
    for (const auto& [plan, vertex] : draws) {
        const auto evaluated = EvaluateVertexStage(plan, vertex, backend, limits);
        if (evaluated.status != DrawStatus::Success)
            return {evaluated.status};
        auto vertices = std::span<const VertexOutput>{evaluated.outputs};
        auto primitives = std::span<const Tessellation::ReplayPrimitive>{plan.primitives};
        std::vector<VertexOutput> replay_vertices;
        Word replay_generated_count = 0;
        const bool prepared_primitives =
            !gs && (raster.vertex_kill || raster.PolygonModeReplay());
        std::vector<Tessellation::ReplayPrimitive> replay_primitives;
        if (prepared_primitives) {
            auto replay = PrepareReplayPrimitives(vertices, primitives, vertex, fs, raster,
                                                 limits);
            if (replay.status != DrawStatus::Success)
                return {replay.status};
            replay_generated_count = static_cast<Word>(replay.generated_vertices.size());
            replay_primitives = std::move(replay.primitives);
            if (replay_generated_count) {
                replay_vertices.assign(vertices.begin(), vertices.end());
                replay_vertices.insert(replay_vertices.end(), replay.generated_vertices.begin(),
                                       replay.generated_vertices.end());
                vertices = replay_vertices;
            }
            primitives = replay_primitives;
        }
        GeometryResult geometry;
        if (gs) {
            geometry = ExecuteGeometryStage(vertices, primitives, *gs, backend, false,
                                            geometry_limits);
            if (geometry.status != DrawStatus::Success)
                return {geometry.status};
            vertices = geometry.vertices;
            primitives = geometry.primitives;
            if (raster.vertex_kill || raster.PolygonModeReplay()) {
                VertexStage edge_reader{};
                edge_reader.read_edge_flag = gs->read_edge_flag;
                edge_reader.read_vertex_kill_flag = gs->read_vertex_kill_flag;
                auto replay = PrepareReplayPrimitives(vertices, primitives, edge_reader, fs,
                                                     raster, geometry_limits);
                if (replay.status != DrawStatus::Success)
                    return {replay.status};
                replay_generated_count = static_cast<Word>(replay.generated_vertices.size());
                replay_primitives = std::move(replay.primitives);
                if (replay_generated_count) {
                    replay_vertices.assign(vertices.begin(), vertices.end());
                    replay_vertices.insert(replay_vertices.end(), replay.generated_vertices.begin(),
                                           replay.generated_vertices.end());
                    vertices = replay_vertices;
                }
                primitives = replay_primitives;
            }
        }
        if (raster.streamout_enabled) {
            DrawResult capture;
            const bool captured = gs
                ? CaptureGeometryStreamIds(capture, geometry.stream_outputs)
                : CaptureSingleStreamIds(capture, evaluated.outputs, vertex.output_layout);
            if (!captured)
                return {DrawStatus::UnsupportedStage};
            streamout_streams.insert(streamout_streams.end(), capture.streamout_streams.begin(),
                                     capture.streamout_streams.end());
            streamout_records.insert(streamout_records.end(),
                                     std::make_move_iterator(capture.streamout_records.begin()),
                                     std::make_move_iterator(capture.streamout_records.end()));
        }
        const auto draw = CollectTriangleFragments(vertices, primitives, fs, raster, merger,
                                                   framebuffer.size(), backend, events, quad_count,
                                                   gs ? geometry_limits : limits, framebuffer);
        if (gs) {
            geometry_limits.vertices -= vertices.size();
            geometry_limits.primitives -= primitives.size();
        }
        if (draw.status != DrawStatus::Success)
            return draw;
        if (gs) {
            geometry_stream_outputs.insert(geometry_stream_outputs.end(),
                                           std::make_move_iterator(geometry.stream_outputs.begin()),
                                           std::make_move_iterator(geometry.stream_outputs.end()));
        }
        result.vertex_waves += evaluated.waves;
        result.fragment_waves += draw.fragment_waves;
        limits.vertices -= plan.vertices.size();
        if (!gs)
            limits.vertices -= replay_generated_count;
        limits.primitives -= prepared_primitives ? replay_primitives.size()
                                                  : plan.primitives.size();
    }
    result = CommitTriangleFragments(merger, framebuffer, backend, events, result);
    if (result.status == DrawStatus::Success) {
        result.geometry_stream_outputs = std::move(geometry_stream_outputs);
        result.streamout_streams = std::move(streamout_streams);
        result.streamout_records = std::move(streamout_records);
        transaction.Commit();
    }
    return result;
}

// Execute a prepared tessellation invocation plan with explicit guest TES
// inputs, then use the same clipping, interpolation and transactional output
// merger as ordinary triangle draws. Patch LDS is supplied explicitly;
// externally visible shader memory writes are not admitted.
struct TessellationStage {
    std::span<const Virtual::Instruction> code;
    std::span<const Word> parameters;
    std::span<const TesContext> wave_contexts;
    ReadOnlyBufferSet resources{};
    const SynchronizedStageContract* synchronized{};
    Word clip_distance_mask{};
    Word cull_distance_mask{};
    bool read_point_size{};
    bool read_viewport_index{};
    bool read_render_target_index{};
    bool read_edge_flag{};
    bool read_vertex_kill_flag{};
    GraphicsOutputLayout output_layout = GraphicsOutputLayout::AllEnabled();
};

// TES groups preserve their individual patch LDS and offchip views.
// Shared VMEM/GDS are carried once, rather than copied into each patch's
// private scratch. The contract describes the complete TES residency.
template <typename Backend>
VertexEvaluation EvaluateSynchronizedTesStage(const Tessellation::ReplayPlan& plan,
                                              const TessellationStage& tes,
                                              Backend& backend, DrawLimits limits) {
    const auto fail = [](DrawStatus status) { return VertexEvaluation{status, {}, 0}; };
    const auto& contract = *tes.synchronized;
    if (contract.deferred_participants && plan.waves.empty())
        return {DrawStatus::Success, {}, 0};
    if (!contract.Valid(tes.resources) ||
        (!contract.deferred_participants && contract.wave_lanes.size() != plan.waves.size()))
        return fail(DrawStatus::InvalidInput);
    struct PrivatePatch {
        std::vector<Gpu::RawBinding> bindings;
        std::vector<Word> words;
    };
    std::vector<PrivatePatch> patches(plan.waves.size());
    std::vector<ReadOnlyBufferSet> scratch;
    std::vector<WorkgroupState> groups;
    scratch.reserve(plan.waves.size());
    groups.reserve(plan.waves.size());
    std::uint64_t retained = 0;
    for (Word w = 0; w < plan.waves.size(); ++w) {
        const auto& context = tes.wave_contexts[w];
        if (!contract.deferred_participants &&
            contract.wave_lanes[w] != plan.waves[w].count)
            return fail(DrawStatus::InvalidInput);
        // Check aggregate storage before allocating a private copy.
        retained += std::uint64_t{context.lds.size()} * 2 * sizeof(Word);
        if (context.offchip)
            retained += std::uint64_t{context.offchip->words.size()} * sizeof(Word);
        retained += std::uint64_t{Gpu::GroupWords(plan.waves[w].count, 0)} * sizeof(Word);
        if (retained > DrawSynchronizedBatch::MaxCheckpointBytes)
            return fail(DrawStatus::CapacityExceeded);
        auto state = PrepareTesWave(plan, w, context, false);
        if (!state)
            return fail(DrawStatus::InvalidInput);
        groups.push_back(std::move(*state));
        auto& patch = patches[w];
        if (context.offchip &&
            !AppendOffchip(patch.bindings, patch.words, context.offchip->binding,
                           context.offchip->words, false, false))
            return fail(DrawStatus::InvalidInput);
        scratch.push_back({patch.bindings, patch.words});
        // Validate the actual descriptor table for every patch, including
        // synthetic private surfaces. No private VMEM aliases are inferred.
        if (context.offchip) {
            auto combined = std::vector<Gpu::RawBinding>(tes.resources.bindings.begin(),
                                                         tes.resources.bindings.end());
            auto words = std::vector<Word>(tes.resources.storage.begin(), tes.resources.storage.end());
            const auto offset = static_cast<Word>(words.size());
            for (auto binding : patch.bindings) {
                binding.first += offset;
                combined.push_back(binding);
            }
            words.insert(words.end(), patch.words.begin(), patch.words.end());
            const auto resources = tes.resources.WithScratch(combined, words);
            if (!ReadOnlyBuffersAdmissible(tes.code, resources, false, !contract.gds.empty()))
                return fail(DrawStatus::UnsupportedStage);
        } else if (!ReadOnlyBuffersAdmissible(tes.code, tes.resources, false, !contract.gds.empty())) {
            return fail(DrawStatus::UnsupportedStage);
        }
    }
    const auto result = ExecuteCertifiedStage(contract, groups, tes.code, limits.instructions,
                                               tes.resources, backend, scratch);
    if (!result)
        return fail(DrawStatus::ShaderFailed);
    std::vector<VertexOutput> outputs;
    outputs.reserve(plan.invocations.size());
    for (Word w = 0; w < groups.size(); ++w) {
        const auto& wave = plan.waves[w];
        const auto lds = static_cast<Word>(groups[w].LdsWords());
        if (!result->stage_outputs[w].empty())
            return fail(DrawStatus::ShaderFailed);
        for (Word lane = 0; lane < wave.count; ++lane) {
            const auto pos = ReadTarget(result->groups[w], wave.count, lane, 12, lds);
            if (!pos || pos->written != 15)
                return fail(DrawStatus::ShaderFailed);
            VertexOutput output{wave.patch, pos->values, {}};
            if (!ReadVertexDistances(result->groups[w], wave.count, lane,
                                     tes.clip_distance_mask, tes.cull_distance_mask, output, lds,
                                     tes.output_layout))
                return fail(DrawStatus::ShaderFailed);
            if (tes.read_point_size) {
                const auto point_size = ReadPointSize(result->groups[w], wave.count, lane, lds,
                                                      tes.output_layout);
                if (!point_size)
                    return fail(DrawStatus::ShaderFailed);
                output.point_size = *point_size;
                output.has_point_size = true;
            }
            if (tes.read_viewport_index) {
                const auto viewport = ReadViewportIndex(result->groups[w], wave.count, lane, lds,
                                                        tes.output_layout);
                if (!viewport)
                    return fail(DrawStatus::ShaderFailed);
                output.viewport_index = *viewport;
                output.has_viewport_index = true;
            }
            if (tes.read_render_target_index) {
                const auto target = ReadLayer(result->groups[w], wave.count, lane, lds,
                                              tes.output_layout);
                if (!target)
                    return fail(DrawStatus::ShaderFailed);
                output.layer = *target;
                output.has_layer = true;
                output.render_target_index = *target;
                output.has_render_target_index = true;
            }
            if (tes.read_edge_flag) {
                const auto edge_flag = ReadEdgeFlag(result->groups[w], wave.count, lane, lds,
                                                    tes.output_layout);
                if (!edge_flag)
                    return fail(DrawStatus::ShaderFailed);
                output.edge_flag = *edge_flag;
                output.has_edge_flag = true;
            }
            if (tes.read_vertex_kill_flag) {
                const auto killed = ReadVertexKillFlag(result->groups[w], wave.count, lane, lds,
                                                       tes.output_layout);
                if (!killed)
                    return fail(DrawStatus::ShaderFailed);
                output.vertex_killed = *killed;
                output.has_vertex_kill_flag = true;
            }
            for (Word target : tes.parameters) {
                const auto parameter = ReadTarget(result->groups[w], wave.count, lane, target, lds);
                if (!parameter)
                    return fail(DrawStatus::ShaderFailed);
                output.parameters.push_back(*parameter);
            }
            outputs.push_back(std::move(output));
        }
    }
    if (!contract.Publish(tes.resources, *result))
        return fail(DrawStatus::ShaderFailed);
    return {DrawStatus::Success, std::move(outputs), static_cast<Word>(groups.size())};
}

template <typename Backend>
DrawResult ExecuteTessellatedTriangleDraw(const Tessellation::ReplayPlan& plan,
                                          const TessellationStage& tes, const FragmentStage& fs,
                                          const DrawRasterState& raster,
                                          const Fragment::MergerState& merger,
                                          std::span<Fragment::SampleState> framebuffer,
                                          Backend& backend, bool strict, DrawLimits limits = {},
                                          const GeometryStage* geometry = nullptr) {
    // Fragment wave packing is still a candidate profile, even when the
    // tessellation plan has separately been certified.
    if (strict)
        return {DrawStatus::UnverifiedTopology};
    if (!tes.output_layout.Valid() || !plan ||
        tes.wave_contexts.size() != plan.waves.size() || tes.parameters.size() > 32)
        return {DrawStatus::InvalidInput};
    if ((raster.vertex_kill || raster.PolygonModeReplay()) &&
        (tes.synchronized || fs.synchronized || (geometry && geometry->synchronized)))
        return {DrawStatus::UnsupportedStage};

    CertifiedDrawTransaction transaction;
    if ((tes.synchronized || fs.synchronized || (geometry && geometry->synchronized)) &&
        (!transaction.RegisterIfSynchronized(tes) || !transaction.RegisterIfSynchronized(fs) ||
         (geometry && !transaction.RegisterIfSynchronized(*geometry))))
        return {DrawStatus::InvalidInput};
    if (!ReplayShaderAdmissible(tes.code, false, {}, true, LocalMemoryAccess::Read, false,
                                false, tes.resources.MayWrite() ||
                                    (tes.synchronized && !tes.synchronized->gds.empty()),
                                tes.synchronized != nullptr) ||
        !ReadOnlyBuffersAdmissible(tes.code, tes.resources, true,
                                   tes.synchronized && !tes.synchronized->gds.empty()) ||
        !ReplayShaderAdmissible(fs.code, true, fs.exports, true, FragmentLocalMemory(fs), false,
                                false, fs.resources.MayWrite() ||
                                    (fs.synchronized && !fs.synchronized->gds.empty()),
                                fs.synchronized != nullptr) ||
        !ReadOnlyBuffersAdmissible(fs.code, fs.resources, false,
                                   fs.synchronized && !fs.synchronized->gds.empty()) ||
        tes.code.size() > limits.instructions || fs.code.size() > limits.instructions)
        return {DrawStatus::UnsupportedStage};
    if (plan.invocations.size() > limits.vertices || plan.waves.size() > limits.vertices ||
        plan.primitives.size() > limits.primitives)
        return {DrawStatus::CapacityExceeded};

    Word seen = 0;
    for (Word target : tes.parameters) {
        if (target < 32 || target >= 64 || (seen & (1u << (target - 32))))
            return {DrawStatus::InvalidInput};
        seen |= 1u << (target - 32);
    }
    std::size_t cursor = 0;
    for (Word w = 0; w < plan.waves.size(); ++w) {
        const auto& wave = plan.waves[w];
        const auto& context = tes.wave_contexts[w];
        if (wave.first_output != cursor || wave.count == 0 || wave.count > Virtual::Width ||
            wave.count > plan.invocations.size() - cursor || context.patch != wave.patch ||
            context.user_data.size() > Virtual::ScalarRegisters ||
            wave.valid != Virtual::ValidMask(wave.count) || (wave.initial_exec & ~wave.valid))
            return {DrawStatus::InvalidInput};
        for (Word lane = 0; lane < wave.count; ++lane) {
            const auto& invocation = plan.invocations[cursor + lane];
            if (invocation.patch != wave.patch || invocation.wave != w || invocation.lane != lane)
                return {DrawStatus::InvalidInput};
        }
        cursor += wave.count;
    }
    if (cursor != plan.invocations.size())
        return {DrawStatus::InvalidInput};
    for (const auto& primitive : plan.primitives) {
        if (!primitive.corners || primitive.corners > 3 ||
            primitive.provoking_slot >= primitive.corners ||
            (primitive.corners != 3 && !geometry && !raster.unit_point_line))
            return {DrawStatus::UnsupportedStage};
        for (Word corner = 0; corner < primitive.corners; ++corner) {
            const Word slot = primitive.Slot(corner);
            if (slot >= plan.invocations.size() || plan.invocations[slot].patch != primitive.patch)
                return {DrawStatus::InvalidInput};
        }
    }

    if (tes.synchronized) {
        auto evaluated = EvaluateSynchronizedTesStage(plan, tes, backend, limits);
        if (evaluated.status != DrawStatus::Success)
            return {evaluated.status};
        DrawResult streamout_capture;
        if (raster.streamout_enabled && !geometry &&
            !CaptureSingleStreamIds(streamout_capture, evaluated.outputs, tes.output_layout))
            return {DrawStatus::UnsupportedStage};
        auto result = geometry ?
            ExecuteGeometryTriangleDraw(evaluated.outputs, plan.primitives, *geometry, fs, raster,
                                        merger, framebuffer, backend, false, limits) :
            ExecuteTriangleFragments(evaluated.outputs, plan.primitives, fs, raster,
                                     merger, framebuffer, backend, limits);
        result.vertex_waves = evaluated.waves;
        if (result.status == DrawStatus::Success) {
            if (!geometry) {
                result.streamout_streams = std::move(streamout_capture.streamout_streams);
                result.streamout_records = std::move(streamout_capture.streamout_records);
            }
            transaction.Commit();
        }
        return result;
    }

    const auto same_offchip = [](const auto& a, const auto& b) {
        if (!a || !b)
            return a.has_value() == b.has_value();
        return a->binding == b->binding && a->words.data() == b->words.data() &&
               a->words.size() == b->words.size();
    };
    std::vector<VertexOutput> outputs;
    outputs.reserve(plan.invocations.size());
    for (Word first = 0; first < plan.waves.size();) {
        const auto& context = tes.wave_contexts[first];
        const Word lanes = plan.waves[first].count;
        auto resources = tes.resources;
        std::vector<Gpu::RawBinding> bindings;
        std::vector<Word> storage;
        if (context.offchip) {
            bindings.assign(resources.bindings.begin(), resources.bindings.end());
            storage.assign(resources.storage.begin(), resources.storage.end());
            if (!AppendOffchip(bindings, storage, context.offchip->binding, context.offchip->words,
                               false, !resources.resource_updates.empty()))
                return {DrawStatus::InvalidInput};
            resources = tes.resources.WithScratch(bindings, storage);
        }
        if (!ReadOnlyBuffersAdmissible(tes.code, resources))
            return {DrawStatus::UnsupportedStage};
        const Word batch_limit = resources.ParallelReadOnly() ? 16u : 1u;
        std::vector<WorkgroupState> groups;
        for (Word w = first; w < plan.waves.size() && groups.size() < batch_limit; ++w) {
            const auto& peer = tes.wave_contexts[w];
            if (plan.waves[w].count != lanes || peer.lds.size() != context.lds.size() ||
                !same_offchip(peer.offchip, context.offchip))
                break;
            auto group = PrepareTesWave(plan, w, peer, false);
            if (!group)
                return {DrawStatus::InvalidInput};
            groups.push_back(std::move(*group));
        }
        const auto packed = ExecuteStageGroups(backend, groups, tes.code, limits.instructions,
                                               resources);
        if (!packed || packed->size() != groups.size() ||
            (!storage.empty() && !tes.resources.PublishScratch(storage)))
            return {DrawStatus::ShaderFailed};
        for (Word g = 0; g < groups.size(); ++g) {
            const auto& wave = plan.waves[first + g];
            const Word lds_words = static_cast<Word>(groups[g].LdsWords());
            for (Word lane = 0; lane < lanes; ++lane) {
                const auto pos = ReadTarget((*packed)[g], lanes, lane, 12, lds_words);
                if (!pos || pos->written != 15)
                    return {DrawStatus::ShaderFailed};
                VertexOutput out{wave.patch, pos->values, {}};
                if (!ReadVertexDistances((*packed)[g], lanes, lane, tes.clip_distance_mask,
                                         tes.cull_distance_mask, out, lds_words,
                                         tes.output_layout))
                    return {DrawStatus::ShaderFailed};
                if (tes.read_point_size) {
                    const auto point_size = ReadPointSize((*packed)[g], lanes, lane, lds_words,
                                                          tes.output_layout);
                    if (!point_size)
                        return {DrawStatus::ShaderFailed};
                    out.point_size = *point_size;
                    out.has_point_size = true;
                }
                if (tes.read_viewport_index) {
                    const auto viewport = ReadViewportIndex((*packed)[g], lanes, lane, lds_words,
                                                            tes.output_layout);
                    if (!viewport)
                        return {DrawStatus::ShaderFailed};
                    out.viewport_index = *viewport;
                    out.has_viewport_index = true;
                }
                if (tes.read_render_target_index) {
                    const auto target = ReadLayer((*packed)[g], lanes, lane, lds_words,
                                                  tes.output_layout);
                    if (!target)
                        return {DrawStatus::ShaderFailed};
                    out.layer = *target;
                    out.has_layer = true;
                    out.render_target_index = *target;
                    out.has_render_target_index = true;
                }
                if (tes.read_edge_flag) {
                    const auto edge_flag = ReadEdgeFlag((*packed)[g], lanes, lane, lds_words,
                                                        tes.output_layout);
                    if (!edge_flag)
                        return {DrawStatus::ShaderFailed};
                    out.edge_flag = *edge_flag;
                    out.has_edge_flag = true;
                }
                if (tes.read_vertex_kill_flag) {
                    const auto killed = ReadVertexKillFlag((*packed)[g], lanes, lane, lds_words,
                                                           tes.output_layout);
                    if (!killed)
                        return {DrawStatus::ShaderFailed};
                    out.vertex_killed = *killed;
                    out.has_vertex_kill_flag = true;
                }
                for (Word target : tes.parameters) {
                    const auto p = ReadTarget((*packed)[g], lanes, lane, target, lds_words);
                    if (!p)
                        return {DrawStatus::ShaderFailed};
                    out.parameters.push_back(*p);
                }
                outputs.push_back(std::move(out));
            }
        }
        first += static_cast<Word>(groups.size());
    }
    DrawResult streamout_capture;
    if (raster.streamout_enabled && !geometry &&
        !CaptureSingleStreamIds(streamout_capture, outputs, tes.output_layout))
        return {DrawStatus::UnsupportedStage};
    std::vector<Tessellation::ReplayPrimitive> replay_primitives;
    std::vector<VertexOutput> replay_outputs;
    DrawResult result;
    if (geometry) {
        result = ExecuteGeometryTriangleDraw(outputs, plan.primitives, *geometry, fs, raster,
                                            merger, framebuffer, backend, false, limits);
    } else if (raster.vertex_kill || raster.PolygonModeReplay()) {
        VertexStage edge_reader{};
        edge_reader.read_edge_flag = tes.read_edge_flag;
        edge_reader.read_vertex_kill_flag = tes.read_vertex_kill_flag;
        auto prepared = PrepareReplayPrimitives(outputs, plan.primitives, edge_reader, fs,
                                                raster, limits);
        if (prepared.status != DrawStatus::Success)
            return {prepared.status};
        std::span<const VertexOutput> draw_outputs = outputs;
        if (!prepared.generated_vertices.empty()) {
            replay_outputs = outputs;
            replay_outputs.insert(replay_outputs.end(), prepared.generated_vertices.begin(),
                                  prepared.generated_vertices.end());
            draw_outputs = replay_outputs;
        }
        replay_primitives = std::move(prepared.primitives);
        result = ExecuteTriangleFragments(draw_outputs, replay_primitives, fs, raster, merger,
                                          framebuffer, backend, limits);
    } else {
        result = ExecuteTriangleFragments(outputs, plan.primitives, fs, raster, merger,
                                          framebuffer, backend, limits);
    }
    result.vertex_waves = static_cast<Word>(plan.waves.size());
    if (result.status == DrawStatus::Success) {
        if (!geometry) {
            result.streamout_streams = std::move(streamout_capture.streamout_streams);
            result.streamout_records = std::move(streamout_capture.streamout_records);
        }
        transaction.Commit();
    }
    return result;
}

// Explicit per-wave scalar and per-invocation vector entry registers.
// No hardware allocation rule is inferred from a shader's CP count.
struct PatchRegister {
    Word invocation{};
    Word reg{};
    Word value{};
    bool scalar{};
};
struct PatchStage {
    std::span<const Virtual::Instruction> code;
    Word invocations{};
    std::span<const PatchRegister> inputs;
    ReadOnlyBufferSet resources{};
};

inline std::optional<std::vector<PatchRegister>> BuildLocalInputs(const PatchInvocation& patch,
                                                                  std::span<const Word> user_data,
                                                                  Word input_vgprs,
                                                                  Word relative_patch = 0) {
    if (relative_patch > 127 || patch.vertices.empty() || patch.vertices.size() > 32 ||
        input_vgprs > 3 || user_data.size() > Virtual::ScalarRegisters)
        return std::nullopt;
    std::vector<PatchRegister> inputs;
    for (Word reg = 0; reg < user_data.size(); ++reg)
        inputs.push_back({0, reg, user_data[reg], true});
    for (Word cp = 0; cp < patch.vertices.size(); ++cp) {
        inputs.push_back({cp, 0, patch.vertices[cp], false});
        if (input_vgprs > 0)
            inputs.push_back({cp, 1, relative_patch, false});
        // v2 is not documented by the existing translator.
        if (input_vgprs > 2)
            inputs.push_back({cp, 3, patch.identity.instance, false});
    }
    return inputs;
}
inline std::optional<std::vector<PatchRegister>> BuildHullInputs(const PatchInvocation& patch,
                                                                 std::span<const Word> user_data,
                                                                 Word threads, Word factor_offset,
                                                                 Word relative_patch = 0) {
    if (relative_patch > 127 || !threads || threads > 16 ||
        user_data.size() >= Virtual::ScalarRegisters)
        return std::nullopt;
    std::vector<PatchRegister> inputs;
    for (Word reg = 0; reg < user_data.size(); ++reg)
        inputs.push_back({0, reg, user_data[reg], true});
    inputs.push_back({0, static_cast<Word>(user_data.size()), factor_offset, true});
    for (Word cp = 0; cp < threads; ++cp) {
        inputs.push_back({cp, 0, patch.identity.patch, false});
        inputs.push_back({cp, 1, (cp << 8) | relative_patch, false});
    }
    return inputs;
}

struct FactorSurface {
    std::array<Word, 4> descriptor;
    Word sgpr{};
    Word scalar_offset{};
    Word count{};
};

struct OffchipSurface {
    Word words{};
    std::optional<OffchipBinding> local, hull, tes;
    bool operator==(const OffchipSurface&) const = default;
};

struct PatchWork {
    Tessellation::TessInput mode;
    PatchStage local;
    PatchStage hull;
    Word lds_words{};
    std::span<const Gpu::LdsWord> initial_lds{};
    std::array<Word, 4> outer_address{~Word{0}, ~Word{0}, ~Word{0}, ~Word{0}};
    std::array<Word, 2> inner_address{~Word{0}, ~Word{0}};
    Word relative_patch{};
    std::span<const Word> tes_user_data{};
    std::optional<FactorSurface> factor_surface{};
    std::optional<OffchipSurface> offchip{};
};

inline std::optional<WorkgroupState> PreparePatchGroup(const PatchStage& stage, Word lds_words,
                                                       std::span<const Gpu::LdsWord> initial) {
    if (!stage.invocations || stage.invocations > Virtual::WorkgroupState::MaxInvocations ||
        lds_words > Virtual::WorkgroupState::MaxLdsBytes / sizeof(Word) ||
        (!initial.empty() && initial.size() != lds_words))
        return std::nullopt;
    WorkgroupState group(stage.invocations, lds_words * sizeof(Word));
    for (Word i = 0; i < initial.size(); ++i) {
        if (!group.InitializeLds(i * sizeof(Word), initial[i].value, initial[i].defined_bytes))
            return std::nullopt;
    }
    for (const auto& entry : stage.inputs) {
        if (entry.scalar) {
            if (entry.invocation >= group.Waves().size() || entry.reg >= Virtual::ScalarRegisters)
                return std::nullopt;
            auto& wave = group.Waves()[entry.invocation];
            if (wave.scalar_defined[entry.reg])
                return std::nullopt;
            wave.SetScalar(entry.reg, entry.value);
        } else {
            if (entry.invocation >= stage.invocations || entry.reg >= Virtual::VectorRegisters)
                return std::nullopt;
            auto& wave = group.Waves()[entry.invocation / Virtual::Width];
            const Word lane = entry.invocation % Virtual::Width;
            if (wave.vector_defined[entry.reg] & Virtual::LaneBit(lane))
                return std::nullopt;
            wave.SetVector(entry.reg, lane, entry.value);
        }
    }
    return group;
}

inline std::optional<std::vector<Gpu::LdsWord>> ReadPatchLds(std::span<const Word> packed,
                                                             Word invocations, Word lds_words) {
    if (packed.empty() || packed.size() != Gpu::GroupWords(invocations, lds_words) ||
        packed[0] != static_cast<Word>(Virtual::Status::Halted))
        return std::nullopt;
    for (Word w = 0; w < Gpu::WaveCount(invocations); ++w) {
        if (!packed[Gpu::HeaderWords + w * Gpu::WaveWords + Gpu::Halted])
            return std::nullopt;
    }
    const auto base = Gpu::HeaderWords + Gpu::WaveCount(invocations) * Gpu::WaveWords;
    std::vector<Gpu::LdsWord> out(lds_words);
    for (Word i = 0; i < lds_words; ++i) {
        const Word defined = packed[base + lds_words + i];
        if (defined > 15)
            return std::nullopt;
        out[i] = {packed[base + i], defined};
    }
    return out;
}

struct PatchEvaluation {
    DrawStatus status = DrawStatus::Success;
    Tessellation::TessInput factors;
    std::vector<Gpu::LdsWord> lds;
    std::vector<Word> factor_words;
    std::vector<Word> offchip_words;
};

inline bool ExtractPatchFactors(const PatchWork& patch, PatchEvaluation& result,
                                std::span<const Word> factor_output, Word first_factor = 0) {
    result.factors = patch.mode;
    result.factors.outer_bits = {};
    result.factors.inner_bits = {};
    result.factors.outer_written = result.factors.inner_written = 0;
    const auto factors = [&](const auto& addresses, auto& bits, Word& defined) {
        for (Word i = 0; i < addresses.size(); ++i) {
            const Word addr = addresses[i];
            if (addr == ~Word{0})
                continue;
            if (addr % sizeof(Word))
                return false;
            const Word index = addr / sizeof(Word);
            if (patch.factor_surface) {
                if (factor_output.size() < 2 || index >= patch.factor_surface->count ||
                    first_factor > factor_output[1] || index >= factor_output[1] - first_factor)
                    return false;
                const Word slot = first_factor + index;
                if (2 + 2 * std::uint64_t{slot} + 1 >= factor_output.size() ||
                    factor_output[3 + slot * 2] > 1)
                    return false;
                if (factor_output[3 + slot * 2]) {
                    bits[i] = factor_output[2 + slot * 2];
                    defined |= 1u << i;
                }
            } else {
                if (index >= result.lds.size())
                    return false;
                const auto& entry = result.lds[index];
                if (entry.defined_bytes == 15) {
                    bits[i] = entry.value;
                    defined |= 1u << i;
                }
            }
        }
        return true;
    };
    return factors(patch.outer_address, result.factors.outer_bits, result.factors.outer_written) &&
           factors(patch.inner_address, result.factors.inner_bits, result.factors.inner_written);
}

// Keep the LS and HS preparation and publication rules identical for
// single-residency and batched replay. Each job owns its private scratch;
// LDS and offchip data pass from LS to HS only after LS has completed.
struct PatchExecution {
    const PatchWork& patch;
    std::optional<WorkgroupState> local, hull;
    ReadOnlyBufferSet local_resources{}, hull_resources{};
    std::vector<Gpu::RawBinding> local_bindings, hull_bindings;
    std::vector<Word> local_storage, hull_storage, offchip_words;
    std::vector<Word> local_output, hull_output, factor_output;
    std::vector<Word> ls, hs;

    static bool Admissible(const PatchStage& stage, ReadOnlyBufferSet resources,
                           Word budget, bool factors,
                           const SynchronizedStageContract* contract = nullptr) {
        return stage.code.size() <= budget &&
               ReplayShaderAdmissible(stage.code, false, {}, true, LocalMemoryAccess::ReadWrite,
                                      factors, false, resources.MayWrite() ||
                                          (contract && !contract->gds.empty()), contract != nullptr) &&
               ReadOnlyBuffersAdmissible(stage.code, resources, false,
                                         contract && !contract->gds.empty()) &&
               std::ranges::none_of(stage.code, [](const auto& inst) {
                   return inst.op == Virtual::Op::Export;
               });
    }

    DrawStatus PrepareLocal(Word budget, const SynchronizedStageContract* contract = nullptr) {
        hull_resources = patch.hull.resources;
        if (patch.factor_surface) {
            const auto& surface = *patch.factor_surface;
            if (!surface.count || surface.count > 128 * 6 ||
                surface.sgpr > Virtual::ScalarRegisters - 4 || surface.sgpr % 4 ||
                !hull_resources.Valid() ||
                hull_resources.storage.size() > Gpu::MaxGraphicsSnapshotWords - (2 + 2 * surface.count))
                return DrawStatus::InvalidInput;
            hull_bindings.assign(hull_resources.bindings.begin(), hull_resources.bindings.end());
            hull_storage.assign(hull_resources.storage.begin(), hull_resources.storage.end());
            const Word first = static_cast<Word>(hull_storage.size());
            const Word count = 2 + 2 * surface.count;
            hull_storage.resize(first + count);
            hull_storage[first] = surface.scalar_offset;
            hull_storage[first + 1] = surface.count;
            hull_bindings.push_back(
                {surface.descriptor, first, count, surface.sgpr, Virtual::ResourceKind::TessFactors});
            factor_output.resize(count);
            hull_resources = patch.hull.resources.WithScratch(hull_bindings, hull_storage);
        }
        local_resources = patch.local.resources;
        if (patch.offchip) {
            if (!patch.offchip->words || patch.offchip->words > 262144)
                return DrawStatus::InvalidInput;
            offchip_words.resize(2 + 2 * patch.offchip->words);
            offchip_words[1] = patch.offchip->words;
            if (patch.offchip->local) {
                local_bindings.assign(local_resources.bindings.begin(), local_resources.bindings.end());
                local_storage.assign(local_resources.storage.begin(), local_resources.storage.end());
                if (!AppendOffchip(local_bindings, local_storage, *patch.offchip->local, offchip_words,
                                   true, !local_resources.resource_updates.empty()))
                    return DrawStatus::InvalidInput;
                local_output.resize(offchip_words.size());
                local_resources = patch.local.resources.WithScratch(local_bindings, local_storage);
            }
        }
        if (!Admissible(patch.local, local_resources, budget, false, contract))
            return DrawStatus::UnsupportedStage;
        local = PreparePatchGroup(patch.local, patch.lds_words, patch.initial_lds);
        return local ? DrawStatus::Success : DrawStatus::InvalidInput;
    }

    DrawPrivateStageGroup LocalJob() {
        return {&*local, local_resources, local_output, &ls};
    }

    DrawStatus PrepareHull(Word budget, const SynchronizedStageContract* contract = nullptr) {
        if (ls.empty() || (!local_storage.empty() &&
                           !patch.local.resources.PublishScratch(local_storage)))
            return DrawStatus::ShaderFailed;
        if (!local_output.empty())
            offchip_words = std::move(local_output);
        hull_output.resize(factor_output.size());
        if (patch.offchip && patch.offchip->hull) {
            if (!patch.factor_surface) {
                hull_bindings.assign(hull_resources.bindings.begin(), hull_resources.bindings.end());
                hull_storage.assign(hull_resources.storage.begin(), hull_resources.storage.end());
            }
            if (!AppendOffchip(hull_bindings, hull_storage, *patch.offchip->hull, offchip_words, true,
                               !patch.hull.resources.resource_updates.empty()))
                return DrawStatus::InvalidInput;
            hull_output.resize(factor_output.size() + offchip_words.size());
            hull_resources = patch.hull.resources.WithScratch(hull_bindings, hull_storage);
        }
        // The local shader may have updated a coherent guest resource.
        // Refresh only the original prefix, not stage-private exchange data.
        if (!hull_storage.empty()) {
            const auto prefix = patch.hull.resources.storage;
            if (prefix.size() > hull_storage.size())
                return DrawStatus::InvalidInput;
            std::ranges::copy(prefix, hull_storage.begin());
        }
        if (!Admissible(patch.hull, hull_resources, budget, patch.factor_surface.has_value(), contract))
            return DrawStatus::UnsupportedStage;
        const auto payload = ReadPatchLds(ls, patch.local.invocations, patch.lds_words);
        if (!payload)
            return DrawStatus::ShaderFailed;
        hull = PreparePatchGroup(patch.hull, patch.lds_words, *payload);
        return hull ? DrawStatus::Success : DrawStatus::InvalidInput;
    }

    DrawPrivateStageGroup HullJob() {
        return {&*hull, hull_resources, hull_output, &hs};
    }

    PatchEvaluation Finish() {
        if (hs.empty() || (!hull_storage.empty() &&
                           !patch.hull.resources.PublishScratch(hull_storage)))
            return Failure(DrawStatus::ShaderFailed);
        auto lds = ReadPatchLds(hs, patch.hull.invocations, patch.lds_words);
        if (!lds)
            return Failure(DrawStatus::ShaderFailed);
        const auto factor_count = factor_output.size();
        std::copy_n(hull_output.begin(), factor_count, factor_output.begin());
        if (patch.offchip && patch.offchip->hull)
            offchip_words.assign(hull_output.begin() + factor_count, hull_output.end());
        PatchEvaluation result;
        result.lds = std::move(*lds);
        result.offchip_words = std::move(offchip_words);
        if (!ExtractPatchFactors(patch, result, factor_output))
            return Failure(DrawStatus::InvalidInput);
        result.factor_words = std::move(factor_output);
        return result;
    }

    static PatchEvaluation Failure(DrawStatus status) {
        PatchEvaluation result;
        result.status = status;
        return result;
    }
};

template <typename Backend>
PatchEvaluation EvaluatePatch(const PatchWork& patch, Backend& backend, Word budget) {
    PatchExecution job{patch};
    if (const auto status = job.PrepareLocal(budget); status != DrawStatus::Success)
        return PatchExecution::Failure(status);
    auto ls = backend.Execute(*job.local, patch.local.code, budget, job.local_resources,
                              job.local_output);
    if (!ls)
        return PatchExecution::Failure(DrawStatus::ShaderFailed);
    job.ls = std::move(*ls);
    if (const auto status = job.PrepareHull(budget); status != DrawStatus::Success)
        return PatchExecution::Failure(status);
    auto hs = backend.Execute(*job.hull, patch.hull.code, budget, job.hull_resources,
                              job.hull_output);
    if (!hs)
        return PatchExecution::Failure(DrawStatus::ShaderFailed);
    job.hs = std::move(*hs);
    return job.Finish();
}

// Only independent residencies with immutable guest resources may run
// in a stage-major batch. The guest's shared-residency packing and
// relative patch numbering are intentionally not changed.
inline bool IndependentPatchBatchable(const PatchWork& patch, const PatchWork& first) {
    const auto same_code = [](const PatchStage& a, const PatchStage& b) {
        return a.code.data() == b.code.data() && a.code.size() == b.code.size();
    };
    return patch.local.resources.ParallelReadOnly() && patch.hull.resources.ParallelReadOnly() &&
           same_code(patch.local, first.local) && same_code(patch.hull, first.hull) &&
           patch.relative_patch == 0;
}

template <typename Backend>
std::optional<std::vector<PatchEvaluation>> EvaluateIndependentPatches(
    std::span<const PatchWork> patches, Backend& backend, Word budget) {
    if (patches.empty() || patches.size() > 16)
        return std::nullopt;
    if constexpr (requires(std::span<const DrawPrivateStageGroup> groups) {
                      backend.ExecutePrivateStageBatch(groups, patches.front().local.code, budget);
                  }) {
        if (patches.size() > 1) {
            std::vector<PatchExecution> jobs;
            jobs.reserve(patches.size());
            std::vector<DrawPrivateStageGroup> groups;
            groups.reserve(patches.size());
            for (const auto& patch : patches) {
                if (!IndependentPatchBatchable(patch, patches.front()))
                    return std::nullopt;
                auto& job = jobs.emplace_back(PatchExecution{patch});
                if (job.PrepareLocal(budget) != DrawStatus::Success)
                    return std::nullopt;
                groups.push_back(job.LocalJob());
            }
            if (!backend.ExecutePrivateStageBatch(groups, patches.front().local.code, budget))
                return std::nullopt;
            groups.clear();
            for (auto& job : jobs) {
                if (job.PrepareHull(budget) != DrawStatus::Success)
                    return std::nullopt;
                groups.push_back(job.HullJob());
            }
            if (!backend.ExecutePrivateStageBatch(groups, patches.front().hull.code, budget))
                return std::nullopt;
            std::vector<PatchEvaluation> result;
            result.reserve(jobs.size());
            for (auto& job : jobs) {
                auto evaluation = job.Finish();
                if (evaluation.status != DrawStatus::Success)
                    return std::nullopt;
                result.push_back(std::move(evaluation));
            }
            return result;
        }
    }
    std::vector<PatchEvaluation> result;
    result.reserve(patches.size());
    for (const auto& patch : patches) {
        auto evaluation = EvaluatePatch(patch, backend, budget);
        if (evaluation.status != DrawStatus::Success)
            return std::nullopt;
        result.push_back(std::move(evaluation));
    }
    return result;
}

// LS and HS use separate certified participant sets. The stage boundary
// transfers completed LDS/offchip snapshots and the explicitly persisted
// GWS mode/counter state. Canonical VMEM and GDS remain journaled until
// both phases and factors validate.
struct SynchronizedPatchStages {
    const SynchronizedStageContract* local{};
    const SynchronizedStageContract* hull{};
    const SynchronizedStageContract* tes{};
};

template <typename Backend>
std::optional<std::vector<PatchEvaluation>> EvaluateCertifiedPatches(
    std::span<const PatchWork> patches, const SynchronizedPatchStages& contract,
    Backend& backend, Word budget) {
    if (patches.empty() || !contract.local || !contract.hull ||
        contract.local->wave_lanes.size() != patches.size() ||
        contract.hull->wave_lanes.size() != patches.size())
        return std::nullopt;
    const auto& first = patches.front();
    CertifiedDrawTransaction transaction;
    if (!transaction.Register(first.local.resources, contract.local) ||
        !transaction.Register(first.hull.resources, contract.hull))
        return std::nullopt;
    const auto& ls_contract = *contract.local;
    const auto& hs_contract = *contract.hull;
    const auto same_stage = [](const PatchStage& a, const PatchStage& b) {
        return a.code.data() == b.code.data() && a.code.size() == b.code.size() &&
               a.resources.Valid() &&
               a.resources.bindings.data() == b.resources.bindings.data() &&
               a.resources.bindings.size() == b.resources.bindings.size() &&
               a.resources.storage.data() == b.resources.storage.data() &&
               a.resources.storage.size() == b.resources.storage.size() &&
               a.resources.resource_updates.data() == b.resources.resource_updates.data() &&
               a.resources.resource_updates.size() == b.resources.resource_updates.size() &&
               !a.resources.capture_context && !a.resources.coherence &&
               !a.resources.exact_coherence && !a.resources.gds_group_domain;
    };
    std::vector<PatchExecution> jobs;
    jobs.reserve(patches.size());
    std::uint64_t retained = 0;
    for (std::size_t i = 0; i < patches.size(); ++i) {
        const auto& patch = patches[i];
        // Relative patch numbers are already materialized in each group's
        // SGPR inputs. They may differ while the code and resource ABI stay
        // identical, so they do not make the synchronized cohort ambiguous.
        if (!same_stage(patch.local, first.local) ||
            !same_stage(patch.hull, first.hull) ||
            patch.local.invocations != ls_contract.wave_lanes[i] ||
            patch.hull.invocations != hs_contract.wave_lanes[i])
            return std::nullopt;
        const auto local_words = Gpu::GroupWords(patch.local.invocations, patch.lds_words);
        const auto hull_words = Gpu::GroupWords(patch.hull.invocations, patch.lds_words);
        if (!local_words || !hull_words)
            return std::nullopt;
        retained += std::uint64_t{local_words} + hull_words +
                    patch.local.resources.storage.size() + patch.hull.resources.storage.size() +
                    (patch.offchip ? 12ull * patch.offchip->words + 12 : 0) +
                    (patch.factor_surface ? 6ull * patch.factor_surface->count + 6 : 0);
        if (retained > DrawSynchronizedBatch::MaxCheckpointBytes / sizeof(Word))
            return std::nullopt;
        auto& job = jobs.emplace_back(PatchExecution{patch});
        if (job.PrepareLocal(budget, &ls_contract) != DrawStatus::Success)
            return std::nullopt;
    }

    const auto execute = [&](bool hull, const SynchronizedStageContract& stage_contract,
                             const PatchStage& stage) -> bool {
        struct Scratch {
            std::vector<Gpu::RawBinding> bindings;
            std::span<const Word> words;
        };
        std::vector<Scratch> private_surfaces(jobs.size());
        std::vector<ReadOnlyBufferSet> scratch;
        std::vector<WorkgroupState> groups;
        scratch.reserve(jobs.size());
        groups.reserve(jobs.size());
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            auto& job = jobs[i];
            const auto resources = hull ? job.hull_resources : job.local_resources;
            auto& surface = private_surfaces[i];
            const auto prefix = stage.resources.storage.size();
            const auto binding_count = stage.resources.bindings.size();
            if (resources.storage.size() < prefix || resources.bindings.size() < binding_count)
                return false;
            // PatchExecution's ordinary path appends synthetic bindings.
            // Rebase only those bindings into the group-private backing.
            for (auto binding : resources.bindings.subspan(binding_count)) {
                if (binding.first < prefix)
                    return false;
                binding.first -= static_cast<Word>(prefix);
                surface.bindings.push_back(binding);
            }
            surface.words = resources.storage.subspan(prefix);
            scratch.push_back({surface.bindings, surface.words});
            groups.push_back(hull ? *job.hull : *job.local);
        }
        auto result = ExecuteCertifiedStage(stage_contract, groups, stage.code, budget,
                                            stage.resources, backend, scratch);
        if (!result)
            return false;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            auto& job = jobs[i];
            auto& output = hull ? job.hull_output : job.local_output;
            if (output.size() != result->stage_outputs[i].size())
                return false;
            output = std::move(result->stage_outputs[i]);
            (hull ? job.hs : job.ls) = std::move(result->groups[i]);
        }
        if (!stage_contract.Publish(stage.resources, *result))
            return false;
        // The private factor/offchip surface remains independent of
        // shared VMEM. Refresh each original prefix after publication so
        // PrepareHull/Finish cannot republish a stale pre-stage snapshot.
        for (auto& job : jobs) {
            auto& storage = hull ? job.hull_storage : job.local_storage;
            if (!storage.empty()) {
                if (storage.size() < stage.resources.storage.size())
                    return false;
                std::ranges::copy(stage.resources.storage, storage.begin());
            }
        }
        return true;
    };
    if (!execute(false, ls_contract, first.local))
        return std::nullopt;
    for (auto& job : jobs)
        if (job.PrepareHull(budget, &hs_contract) != DrawStatus::Success)
            return std::nullopt;
    if (!execute(true, hs_contract, first.hull))
        return std::nullopt;
    std::vector<PatchEvaluation> results;
    results.reserve(jobs.size());
    for (auto& job : jobs) {
        auto result = job.Finish();
        if (result.status != DrawStatus::Success)
            return std::nullopt;
        results.push_back(std::move(result));
    }
    transaction.Commit();
    return results;
}

// Pack several patches into one logical LS/HS residency. Every scalar
// register is replicated per wave; relative patch and CP registers are
// supplied explicitly by the caller. Identical shader/resources are
// required, and there is a single shared, definedness-tracked LDS image.
template <typename Backend>
std::optional<std::vector<PatchEvaluation>> EvaluatePatchResidency(
    std::span<const PatchWork> patches, Backend& backend, Word budget) {
    if (patches.empty() || patches.size() > 128)
        return std::nullopt;
    if (patches.size() == 1) {
        auto result = EvaluatePatch(patches.front(), backend, budget);
        return std::vector<PatchEvaluation>{std::move(result)};
    }
    const auto& first = patches.front();
    if (!first.factor_surface || !first.factor_surface->count || first.factor_surface->count > 6 ||
        !first.initial_lds.empty())
        return std::nullopt;
    const auto same_stage = [](const PatchStage& a, const PatchStage& b) {
        return a.code.data() == b.code.data() && a.code.size() == b.code.size() &&
               a.resources.bindings.data() == b.resources.bindings.data() &&
               a.resources.bindings.size() == b.resources.bindings.size() &&
               a.resources.storage.data() == b.resources.storage.data() &&
               a.resources.storage.size() == b.resources.storage.size();
    };
    std::vector<PatchRegister> ls_inputs, hs_inputs;
    Word ls_count = 0, hs_count = 0;
    std::array<std::optional<Word>, Virtual::ScalarRegisters> ls_scalar{}, hs_scalar{};
    const auto append = [](const PatchStage& stage, Word& count, auto& scalar, auto& inputs,
                           bool initial) {
        if (!stage.invocations || stage.invocations > Virtual::Width ||
            count > Virtual::WorkgroupState::MaxInvocations - stage.invocations)
            return false;
        std::array<std::optional<Word>, Virtual::ScalarRegisters> current{};
        for (const auto& entry : stage.inputs) {
            if (entry.scalar) {
                if (entry.invocation || entry.reg >= current.size() || current[entry.reg])
                    return false;
                current[entry.reg] = entry.value;
            } else {
                if (entry.invocation >= stage.invocations || entry.reg >= Virtual::VectorRegisters)
                    return false;
                auto input = entry;
                input.invocation += count;
                inputs.push_back(input);
            }
        }
        if (initial)
            scalar = current;
        else if (scalar != current)
            return false;
        count += stage.invocations;
        return true;
    };
    for (Word i = 0; i < patches.size(); ++i) {
        const auto& patch = patches[i];
        if (patch.relative_patch != i || patch.mode.patch.instance != first.mode.patch.instance ||
            !patch.factor_surface ||
            patch.factor_surface->descriptor != first.factor_surface->descriptor ||
            patch.factor_surface->sgpr != first.factor_surface->sgpr ||
            patch.factor_surface->scalar_offset != first.factor_surface->scalar_offset ||
            patch.factor_surface->count != first.factor_surface->count ||
            patch.lds_words != first.lds_words || patch.offchip != first.offchip ||
            !patch.initial_lds.empty() || !same_stage(first.local, patch.local) ||
            !same_stage(first.hull, patch.hull) ||
            !append(patch.local, ls_count, ls_scalar, ls_inputs, i == 0) ||
            !append(patch.hull, hs_count, hs_scalar, hs_inputs, i == 0))
            return std::nullopt;
    }
    const auto replicate = [](Word count, const auto& scalar, auto& inputs) {
        for (Word w = 0; w < Gpu::WaveCount(count); ++w)
            for (Word reg = 0; reg < scalar.size(); ++reg)
                if (scalar[reg])
                    inputs.push_back({w, reg, *scalar[reg], true});
    };
    replicate(ls_count, ls_scalar, ls_inputs);
    replicate(hs_count, hs_scalar, hs_inputs);
    auto work = first;
    work.local = {first.local.code, ls_count, ls_inputs, first.local.resources};
    work.hull = {first.hull.code, hs_count, hs_inputs, first.hull.resources};
    work.factor_surface->count *= static_cast<Word>(patches.size());
    auto shared = EvaluatePatch(work, backend, budget);
    if (shared.status != DrawStatus::Success)
        return std::nullopt;
    if (shared.factor_words.size() != 2 + 2 * work.factor_surface->count ||
        shared.factor_words[1] != work.factor_surface->count)
        return std::nullopt;
    std::vector<PatchEvaluation> result;
    result.reserve(patches.size());
    for (Word i = 0; i < patches.size(); ++i) {
        PatchEvaluation entry;
        entry.lds = shared.lds;
        entry.offchip_words = shared.offchip_words;
        if (!ExtractPatchFactors(patches[i], entry, shared.factor_words,
                                 i * first.factor_surface->count))
            return std::nullopt;
        result.push_back(std::move(entry));
    }
    return result;
}

// Entire candidate LS -> HS -> tessellator -> TES -> FS transaction.
// Bounds apply to aggregate mesh, retained LDS and replay allocation.
template <typename Backend>
DrawResult ExecutePatchTriangleDraw(
    std::span<const PatchWork> patches, std::span<const Virtual::Instruction> tes_code,
    std::span<const Word> parameters, ReadOnlyBufferSet tes_resources,
    const FragmentStage& fragment, const DrawRasterState& raster,
    const Fragment::MergerState& merger, std::span<Fragment::SampleState> framebuffer,
    Backend& backend, bool strict, DrawLimits limits = {}, const GeometryStage* geometry = nullptr,
    Word patches_per_residency = 1, const SynchronizedPatchStages* synchronized = nullptr,
    Word clip_distance_mask = 0, Word cull_distance_mask = 0,
    bool read_point_size = false, bool read_viewport_index = false,
    bool read_render_target_index = false,
    GraphicsOutputLayout tes_output_layout = GraphicsOutputLayout::AllEnabled(),
    bool read_edge_flag = false, bool read_vertex_kill_flag = false) {
    if (strict)
        return {DrawStatus::UnverifiedTopology};
    if (patches.empty()) {
        const auto fixed = [](const SynchronizedStageContract* stage) {
            return stage && !stage->deferred_participants;
        };
        if ((synchronized && (fixed(synchronized->local) || fixed(synchronized->hull) ||
                              fixed(synchronized->tes))) ||
            fixed(fragment.synchronized) || (geometry && fixed(geometry->synchronized)))
            return {DrawStatus::InvalidInput};
        return {};
    }
    if (patches.size() > limits.primitives || !patches_per_residency ||
        patches_per_residency > 128 || !tes_output_layout.Valid() ||
        (synchronized && (bool(synchronized->local) != bool(synchronized->hull) ||
                          (synchronized->local && patches_per_residency != 1))))
        return {DrawStatus::InvalidInput};
    const auto* tes_contract = synchronized ? synchronized->tes : nullptr;
    CertifiedDrawTransaction transaction;
    if (synchronized || fragment.synchronized || (geometry && geometry->synchronized)) {
        if (!transaction.RegisterIfSynchronized(tes_resources, tes_contract) ||
            !transaction.RegisterIfSynchronized(fragment) ||
            (geometry && !transaction.RegisterIfSynchronized(*geometry)))
            return {DrawStatus::InvalidInput};
        for (const auto& patch : patches)
            if (!transaction.RegisterIfSynchronized(
                    patch.local.resources, synchronized ? synchronized->local : nullptr) ||
                !transaction.RegisterIfSynchronized(
                    patch.hull.resources, synchronized ? synchronized->hull : nullptr))
                return {DrawStatus::InvalidInput};
    }
    if (!ReplayShaderAdmissible(tes_code, false, {}, true, LocalMemoryAccess::Read, false,
                                false, tes_resources.MayWrite() ||
                                    (tes_contract && !tes_contract->gds.empty()), tes_contract != nullptr) ||
        !ReadOnlyBuffersAdmissible(tes_code, tes_resources, true,
                                   tes_contract && !tes_contract->gds.empty()) ||
        tes_code.size() > limits.instructions)
        return {DrawStatus::UnsupportedStage};
    std::vector<PatchEvaluation> evaluations;
    std::vector<Tessellation::DomainMesh> meshes;
    evaluations.reserve(patches.size());
    meshes.reserve(patches.size());
    Word remaining_points = limits.vertices, remaining_primitives = limits.primitives;
    std::uint64_t retained_lds = 0;
    // Account for all retained LDS snapshots before allocating a residency.
    for (const auto& patch : patches) {
        retained_lds += std::uint64_t{patch.lds_words} * sizeof(Gpu::LdsWord);
        if (patch.offchip)
            retained_lds += (2 + 2 * std::uint64_t{patch.offchip->words}) * sizeof(Word);
        if (retained_lds > 64 * 1024 * 1024)
            return {DrawStatus::CapacityExceeded};
    }
    for (std::size_t first = 0; first < patches.size();) {
        Word count = 1;
        while (count < patches_per_residency && first + count < patches.size()) {
            const auto& next = patches[first + count].mode.patch;
            const auto& start = patches[first].mode.patch;
            if (next.draw != start.draw || next.subdraw != start.subdraw ||
                next.instance != start.instance || next.resource_epoch != start.resource_epoch) {
                break;
            }
            ++count;
        }
        const bool independent = patches_per_residency == 1;
        const bool certified = synchronized && synchronized->local;
        if (certified)
            count = static_cast<Word>(patches.size());
        if constexpr (requires(std::span<const DrawPrivateStageGroup> groups) {
                          backend.ExecutePrivateStageBatch(groups, patches[first].local.code,
                                                           limits.instructions);
                      }) {
            if (!certified && independent && IndependentPatchBatchable(patches[first], patches[first])) {
                // Bound aggregate snapshots, including offchip and the
                // packed register/LDS checkpoints retained by the backend.
                constexpr std::uint64_t max_words = Gpu::MaxGraphicsSnapshotWords;
                const auto estimate = [](const PatchWork& patch) {
                    const auto stage = [&](const PatchStage& s) -> std::uint64_t {
                        return Gpu::GroupWords(s.invocations, patch.lds_words) +
                               std::uint64_t{s.resources.storage.size()};
                    };
                    return stage(patch.local) + stage(patch.hull) +
                           (patch.offchip ? 8ull * patch.offchip->words + 8 : 0) +
                           (patch.factor_surface ? 4ull * patch.factor_surface->count + 4 : 0);
                };
                auto words = estimate(patches[first]);
                while (count < 16 && first + count < patches.size()) {
                    const auto& peer = patches[first + count];
                    const auto extra = estimate(peer);
                    if (!IndependentPatchBatchable(peer, patches[first]) ||
                        words > max_words || extra > max_words - words)
                        break;
                    words += extra;
                    ++count;
                }
            }
        }
        auto residency = certified ?
            EvaluateCertifiedPatches(patches.subspan(first, count), *synchronized, backend,
                                     limits.instructions) :
            independent && count > 1 ?
            EvaluateIndependentPatches(patches.subspan(first, count), backend, limits.instructions) :
            EvaluatePatchResidency(patches.subspan(first, count), backend, limits.instructions);
        if (!residency || residency->size() != count)
            return {DrawStatus::ShaderFailed};
        for (auto& evaluation : *residency) {
            const auto& patch = patches[first++];
            if (std::ranges::any_of(evaluations, [&](const auto& p) {
                    return p.factors.patch == patch.mode.patch;
                }))
                return {DrawStatus::InvalidInput};
            if (evaluation.status != DrawStatus::Success)
                return {evaluation.status};
            const auto factors = Tessellation::PrepareFactors(evaluation.factors);
            if (factors.status == Tessellation::GeometryStatus::Culled) {
                evaluations.push_back(std::move(evaluation));
                meshes.emplace_back();
                continue;
            }
            if (factors.status != Tessellation::GeometryStatus::Success)
                return {DrawStatus::ShaderFailed};
            auto mesh =
                Tessellation::GenerateGeometry(factors, {remaining_points, remaining_primitives});
            if (mesh.status != Tessellation::GeometryStatus::Success)
                return {mesh.status == Tessellation::GeometryStatus::CapacityExceeded
                            ? DrawStatus::CapacityExceeded
                            : DrawStatus::ShaderFailed};
            if (mesh.points.size() > remaining_points ||
                mesh.primitives.size() > remaining_primitives)
                return {DrawStatus::CapacityExceeded};
            remaining_points -= static_cast<Word>(mesh.points.size());
            remaining_primitives -= static_cast<Word>(mesh.primitives.size());
            evaluations.push_back(std::move(evaluation));
            meshes.push_back(std::move(mesh));
        }
    }
    std::vector<Tessellation::PatchMesh> views;
    for (const auto& mesh : meshes) {
        if (!mesh.primitives.empty())
            views.push_back(mesh.View());
    }
    if (views.empty()) {
        const auto has_fixed_participants = [](const SynchronizedStageContract* stage) {
            return stage && !stage->deferred_participants;
        };
        if (has_fixed_participants(tes_contract) ||
            (fragment.synchronized && !fragment.synchronized->deferred_participants) ||
            (geometry && geometry->synchronized &&
             !geometry->synchronized->deferred_participants))
            return {DrawStatus::InvalidInput};
        transaction.Commit();
        return {};
    }
    const auto replay = Tessellation::BuildReplay(
        views, {}, {limits.vertices, limits.vertices, limits.primitives, limits.events}, false);
    if (!replay)
        return {DrawStatus::CapacityExceeded};
    std::vector<TesContext> contexts;
    for (const auto& wave : replay.waves) {
        const auto found = std::ranges::find_if(
            patches, [&](const auto& patch) { return patch.mode.patch == wave.patch; });
        if (found == patches.end())
            return {DrawStatus::InvalidInput};
        const auto index = static_cast<std::size_t>(found - patches.begin());
        TesContext context{wave.patch, found->relative_patch, found->tes_user_data,
                           evaluations[index].lds};
        if (found->offchip && found->offchip->tes)
            context.offchip =
                OffchipContext{*found->offchip->tes, evaluations[index].offchip_words};
        contexts.push_back(context);
    }
    const TessellationStage stage{tes_code,
                                  parameters,
                                  contexts,
                                  tes_resources,
                                  tes_contract,
                                  clip_distance_mask,
                                  cull_distance_mask,
                                  read_point_size,
                                  read_viewport_index,
                                  read_render_target_index,
                                  read_edge_flag,
                                  read_vertex_kill_flag,
                                  tes_output_layout};
    const auto result = ExecuteTessellatedTriangleDraw(replay, stage, fragment, raster, merger, framebuffer,
                                                      backend, false, limits, geometry);
    if (result.status == DrawStatus::Success)
        transaction.Commit();
    return result;
}

} // namespace Shader::Replay
