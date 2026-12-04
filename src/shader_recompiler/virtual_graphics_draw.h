// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <unordered_map>
#include "shader_recompiler/fragment_clip_replay.h"

namespace Shader::Replay {

// Candidate graphics orchestration. No shader memory effects are admitted,
// so failure can discard all private state and attachments without replaying
// externally visible operations. Actual PS4 topology remains a proof gate.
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
enum class Topology { TriangleList, TriangleStrip, TriangleFan };
struct DrawLimits {
    Word vertices = 65536;
    Word primitives = 65536;
    Word quads = 1048576;
    Word events = 4194304;
    Word samples = 4194304;
    Word instructions = 65536;
};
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
inline TriangleDrawPlan BuildTriangleDraw(const TriangleDrawInput& input, DrawLimits limits = {}) {
    if (input.strict)
        return {DrawStatus::UnverifiedTopology, {}, {}};
    const auto count = input.indices.empty() ? input.vertex_count : input.indices.size();
    if (count > std::numeric_limits<Word>::max() || !input.instance_count ||
        std::uint64_t{input.base_instance} + input.instance_count - 1 >
            std::numeric_limits<Word>::max() ||
        static_cast<unsigned>(input.topology) > 2 || (input.indices.empty() && input.restart))
        return {DrawStatus::InvalidInput, {}, {}};
    TriangleDrawPlan result;
    // Reject huge input streams before walking them, even if all vertices
    // are reused or the entire stream consists of restart markers.
    if (count && std::uint64_t{count} * input.instance_count >
                     std::uint64_t{limits.primitives} * 3 + limits.vertices)
        return {DrawStatus::CapacityExceeded, {}, {}};
    for (Word instance = 0; instance < input.instance_count; ++instance) {
        const Word iid = input.base_instance + instance;
        Tessellation::PatchIdentity identity{input.draw, 0, iid, 0, 0, 0};
        std::unordered_map<Word, Word> slots;
        std::array<Word, 3> pending{};
        Word length = 0;
        Word parity = 0;
        for (Word index = 0; index < count; ++index) {
            const Word raw = input.indices.empty() ? index : input.indices[index];
            if (input.restart && raw == *input.restart) {
                length = parity = 0;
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
            if (length != 3)
                continue;
            if (result.primitives.size() >= limits.primitives)
                return {DrawStatus::CapacityExceeded, {}, {}};
            auto ordered = pending;
            Word provoking = input.last_provoking ? 2 : 0;
            if (input.topology == Topology::TriangleStrip && (parity & 1)) {
                std::swap(ordered[0], ordered[1]);
                if (!input.last_provoking)
                    provoking = 1;
            }
            result.primitives.push_back(
                {identity, static_cast<Word>(result.primitives.size()), 3, ordered, provoking});
            if (input.topology == Topology::TriangleList) {
                length = 0;
            } else if (input.topology == Topology::TriangleStrip) {
                pending[0] = pending[1];
                pending[1] = pending[2];
                length = 2;
                ++parity;
            } else {
                pending[1] = pending[2];
                length = 2;
            }
        }
    }
    return result;
}

// Each stage owns a bounded, immutable GPU-visible resource snapshot.
struct ReadOnlyBufferSet {
    std::span<const Gpu::RawBinding> bindings;
    std::span<const Word> storage;

    bool Valid() const {
        if (bindings.empty())
            return storage.empty();
        if (storage.empty() || bindings.size() > Gpu::MaxRawBuffers || storage.size() > 1024 * 1024)
            return false;
        Word seen = 0;
        for (const auto& b : bindings) {
            if (b.kind > Virtual::ResourceKind::ImageHigh ||
                b.sgpr > Virtual::ScalarRegisters - 4 || b.sgpr % 4 ||
                (seen & (1u << (b.sgpr / 4))) || b.first > storage.size() || !b.count ||
                b.count > storage.size() - b.first)
                return false;
            seen |= 1u << (b.sgpr / 4);
        }
        return true;
    }

    bool Contains(Word sgpr, Virtual::ResourceKind kind = Virtual::ResourceKind::Buffer) const {
        return std::ranges::any_of(bindings,
                                   [=](const auto& b) { return b.sgpr == sgpr && b.kind == kind; });
    }
};

struct VertexStage {
    std::span<const Virtual::Instruction> code;
    std::span<const Word> user_data;
    std::span<const Word> parameters;
    Word input_vgprs{};
    Word step_rate0{}, step_rate1{};
    ReadOnlyBufferSet resources{};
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
};
struct BuiltinInput {
    Word vgpr{};
    FragmentBuiltin kind{};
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
};
struct DrawRasterState {
    Viewport viewport;
    ClipOptions clip;
    Fragment::Scissor scissor;
    std::span<const Fragment::Point> samples;
    Word sample_mask{};
    Word width{}, height{};
};
struct DrawResult {
    DrawStatus status = DrawStatus::Success;
    Word vertex_waves{}, fragment_waves{};
    std::uint64_t sample_events{}, passed{};
};

inline bool ReplayShaderAdmissible(std::span<const Virtual::Instruction> code, bool fragment,
                                   FragmentExportLayout exports = {}, bool allow_reads = false) {
    if (code.empty())
        return false;
    for (const auto& inst : code) {
        using Virtual::Op;
        switch (inst.op) {
        case Op::ImageLoad2D:
            if (!allow_reads)
                return false;
            break;
        case Op::BufferRead32:
        case Op::ScalarBufferRead:
        case Op::BufferTransfer:
            if (!allow_reads || (inst.op == Op::BufferTransfer && (inst.imm & 32768u)))
                return false;
            break;
        case Op::BufferWrite32:
        case Op::BufferAtomic32:
        case Op::LdsRead32:
        case Op::LdsWrite32:
        case Op::LdsAtomicAdd32:
        case Op::LdsWideAccess:
        case Op::LdsTransfer:
        case Op::Barrier:
            return false;
        case Op::Interpolate:
            if (!fragment)
                return false;
            break;
        case Op::Export:
            if (fragment) {
                if (inst.dst >= Fragment::TargetCount &&
                    (inst.dst != 8 || (inst.a & ~exports.Components())))
                    return false;
                if (inst.dst < Fragment::TargetCount &&
                    (exports.packed_fp16_targets & (1u << inst.dst)) && (inst.a & ~5u))
                    return false;
            } else if (inst.dst != 12 && (inst.dst < 32 || inst.dst >= 64)) {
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
                                      const ReadOnlyBufferSet& resources) {
    if (!resources.Valid())
        return false;
    for (const auto& inst : code) {
        using Virtual::Op;
        if (inst.op == Op::ImageLoad2D &&
            (!resources.Contains(inst.b, Virtual::ResourceKind::ImageLow) ||
             !resources.Contains(inst.b + 4, Virtual::ResourceKind::ImageHigh)))
            return false;
        if ((inst.op == Op::BufferRead32 || inst.op == Op::ScalarBufferRead ||
             inst.op == Op::BufferTransfer) &&
            !resources.Contains(inst.b))
            return false;
    }
    return true;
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
                                        const ClippedTriangle& tri, bool front) {
    if (kind == FragmentBuiltin::Zero)
        return 0;
    if (kind == FragmentBuiltin::Coverage)
        return lane.coverage;
    if (kind == FragmentBuiltin::FrontFaceInteger)
        return Word{front};
    if (kind == FragmentBuiltin::FrontFaceFloat)
        return std::bit_cast<Word>(front ? 1.f : -1.f);
    double value{};
    if (kind == FragmentBuiltin::PositionX)
        value = lane.x + 0.5;
    else if (kind == FragmentBuiltin::PositionY)
        value = lane.y + 0.5;
    else if (kind == FragmentBuiltin::PositionZ || kind == FragmentBuiltin::PositionW) {
        for (Word i = 0; i < 3; ++i) {
            const auto source = tri.raster.source_indices[i];
            const auto& vertex = tri.raster.vertices[i];
            value += lane.center_weights[source] *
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
    const FragmentStage& stage, const DrawRasterState& raster) {
    auto group = PrepareFragmentState(quads, wave, stage.user_data, false);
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
                const auto value =
                    BuiltinValue(input.kind, record, triangle,
                                 triangle.raster.positive_winding == raster.clip.front_positive);
                if (!value)
                    return std::nullopt;
                state.SetVector(input.vgpr, q * 4 + lane, *value);
            }
        }
    }
    if (!BindVintrpInputs(state, quads, wave, vertices, triangle, stage.attributes,
                          stage.barycentrics, raster.samples, stage.m0, used))
        return std::nullopt;
    return group;
}

struct CpuDrawBackend {
    std::optional<std::vector<Word>> Execute(WorkgroupState& state,
                                             std::span<const Virtual::Instruction> code,
                                             Word budget, ReadOnlyBufferSet resources = {}) {
        if (!resources.Valid())
            return std::nullopt;
        std::vector<Word> storage(resources.storage.begin(), resources.storage.end());
        std::vector<Virtual::RawBufferView> views;
        for (const auto& b : resources.bindings)
            views.push_back(
                {b.descriptor, std::span{storage}.subspan(b.first, b.count), b.sgpr, b.kind});
        const auto status = state.Run(code, budget, std::span{views});
        if (!std::equal(storage.begin(), storage.end(), resources.storage.begin()))
            return std::nullopt;
        if (status != Virtual::Status::Halted)
            return std::nullopt;
        const Word n = static_cast<Word>(std::popcount(state.Waves()[0].valid));
        return Gpu::PackWorkgroup(n, state, status);
    }
    Fragment::BatchResult Merge(const Fragment::MergerState& merger,
                                std::span<Fragment::SampleState> framebuffer,
                                std::span<const Fragment::OrderedSampleEvent> events) {
        return Fragment::MergeLateBatch(merger, framebuffer, events);
    }
};

template <typename Backend>
DrawResult ExecuteTriangleFragments(std::span<const VertexOutput> outputs,
                                    std::span<const Tessellation::ReplayPrimitive> primitives,
                                    const FragmentStage& fs, const DrawRasterState& raster,
                                    const Fragment::MergerState& merger,
                                    std::span<Fragment::SampleState> framebuffer, Backend& backend,
                                    DrawLimits limits = {}) {
    if (!ReplayShaderAdmissible(fs.code, true, fs.exports, true) ||
        !ReadOnlyBuffersAdmissible(fs.code, fs.resources) || fs.code.size() > limits.instructions ||
        merger.schedule != Fragment::Schedule::Late)
        return {DrawStatus::UnsupportedStage};
    const auto samples = raster.samples.size();
    if (!raster.width || !raster.height || samples == 0 || samples > 16 ||
        raster.width > Fragment::CoordLimit / Fragment::Subpixel ||
        raster.height > Fragment::CoordLimit / Fragment::Subpixel ||
        (raster.sample_mask & ~((1u << samples) - 1)) ||
        std::uint64_t{raster.width} * raster.height * samples != framebuffer.size() ||
        framebuffer.size() > limits.samples || !Fragment::ValidState(merger) ||
        raster.scissor.left > raster.scissor.right || raster.scissor.top > raster.scissor.bottom)
        return {DrawStatus::InvalidInput};
    for (const auto& p : raster.samples)
        if (p.x < 0 || p.y < 0 || p.x >= Fragment::Subpixel || p.y >= Fragment::Subpixel)
            return {DrawStatus::InvalidInput};
    if (outputs.size() > limits.vertices || primitives.size() > limits.primitives)
        return {DrawStatus::CapacityExceeded};
    const Fragment::Scissor scissor{
        std::max(0, raster.scissor.left), std::max(0, raster.scissor.top),
        std::min(static_cast<int>(raster.width), raster.scissor.right),
        std::min(static_cast<int>(raster.height), raster.scissor.bottom)};
    if (scissor.left >= scissor.right || scissor.top >= scissor.bottom)
        return {};
    DrawResult result;
    Word quad_count = 0;
    std::vector<Fragment::OrderedSampleEvent> events;
    for (const auto& primitive : primitives) {
        std::array<VertexOutput, 3> original;
        if (primitive.corners != 3 || primitive.provoking_slot >= 3)
            return {DrawStatus::InvalidInput};
        for (Word c = 0; c < 3; ++c) {
            const Word slot = primitive.output_slots[c];
            if (slot >= outputs.size() || outputs[slot].patch != primitive.patch)
                return {DrawStatus::InvalidInput};
            original[c] = outputs[slot];
        }
        const auto clipped =
            ClipPrimitive(original, primitive.provoking_slot, raster.viewport, raster.clip);
        if (clipped.status == Fragment::RasterStatus::Empty)
            continue;
        if (clipped.status != Fragment::RasterStatus::Success)
            return {DrawStatus::RasterFailed};
        for (const auto& triangle : clipped.triangles) {
            auto minx = triangle.raster.vertices[0].position.x, maxx = minx;
            auto miny = triangle.raster.vertices[0].position.y, maxy = miny;
            for (const auto& v : triangle.raster.vertices) {
                minx = std::min(minx, v.position.x);
                maxx = std::max(maxx, v.position.x);
                miny = std::min(miny, v.position.y);
                maxy = std::max(maxy, v.position.y);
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
                                                0,
                                                0};
            std::vector<Fragment::QuadRecord> quads;
            for (int y = top & ~1; y < bottom; y += 2) {
                for (int x = left & ~1; x < right; x += 2) {
                    if (quad_count == limits.quads)
                        return {DrawStatus::CapacityExceeded};
                    ++quad_count;
                    const auto q = Fragment::RasterizeQuad(triangle.raster, context, x, y, scissor,
                                                           raster.samples, raster.sample_mask);
                    if (q.status == Fragment::RasterStatus::Success)
                        quads.push_back(q.quad);
                    else if (q.status != Fragment::RasterStatus::Empty)
                        return {DrawStatus::RasterFailed};
                }
            }
            const auto waves = Fragment::PackWaves(quads, limits.quads, false);
            if (waves.status != Fragment::RasterStatus::Success)
                return {DrawStatus::RasterFailed};
            for (const auto& wave : waves.waves) {
                auto state = PrepareDrawFragment(quads, wave, original, triangle, fs, raster);
                if (!state)
                    return {DrawStatus::ShaderFailed};
                const auto packed =
                    backend.Execute(*state, fs.code, limits.instructions, fs.resources);
                if (!packed)
                    return {DrawStatus::ShaderFailed};
                ++result.fragment_waves;
                for (Word lane = 0; lane < wave.quad_count * 4; ++lane) {
                    if (!(wave.coverage & Virtual::LaneBit(lane)))
                        continue;
                    const auto& pixel = quads[wave.first_quad + lane / 4].lanes[lane % 4];
                    if (!scissor.Contains(pixel.x, pixel.y))
                        return {DrawStatus::RasterFailed};
                    for (Word sample = 0; sample < samples; ++sample) {
                        if (!(pixel.coverage & (1u << sample)))
                            continue;
                        const auto shader = ReadFragmentColor(*packed, wave.quad_count * 4, lane,
                                                              fs.exports, sample);
                        if (!shader)
                            return {DrawStatus::ShaderFailed};
                        if (events.size() >= limits.events)
                            return {DrawStatus::CapacityExceeded};
                        const Fragment::Point p{
                            std::int64_t{pixel.x} * Fragment::Subpixel + raster.samples[sample].x,
                            std::int64_t{pixel.y} * Fragment::Subpixel + raster.samples[sample].y};
                        std::array<double, 3> depth{};
                        for (Word i = 0; i < 3; ++i)
                            depth[triangle.raster.source_indices[i]] =
                                triangle.raster.vertices[i].depth;
                        const auto z = Fragment::Interpolate(triangle.raster, p, depth,
                                                             Fragment::Interpolation::Linear);
                        if (!z || !std::isfinite(static_cast<float>(*z)))
                            return {DrawStatus::RasterFailed};
                        const Word index = static_cast<Word>(
                            (std::uint64_t{static_cast<Word>(pixel.y)} * raster.width +
                             static_cast<Word>(pixel.x)) *
                                samples +
                            sample);
                        events.push_back(
                            {events.size(),
                             index,
                             {static_cast<float>(*z), true,
                              triangle.raster.positive_winding == raster.clip.front_positive},
                             *shader});
                    }
                }
            }
        }
    }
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
DrawResult ExecuteTriangleDraw(const TriangleDrawPlan& plan, const VertexStage& vs,
                               const FragmentStage& fs, const DrawRasterState& raster,
                               const Fragment::MergerState& merger,
                               std::span<Fragment::SampleState> framebuffer, Backend& backend,
                               DrawLimits limits = {}) {
    if (plan.status != DrawStatus::Success)
        return {plan.status};
    if (!ReplayShaderAdmissible(vs.code, false, {}, true) ||
        !ReadOnlyBuffersAdmissible(vs.code, vs.resources) || vs.code.size() > limits.instructions ||
        vs.parameters.size() > 32)
        return {DrawStatus::UnsupportedStage};
    if (plan.vertices.size() > limits.vertices || plan.primitives.size() > limits.primitives)
        return {DrawStatus::CapacityExceeded};
    Word seen = 0;
    for (Word target : vs.parameters) {
        if (target < 32 || target >= 64 || (seen & (1u << (target - 32))))
            return {DrawStatus::InvalidInput};
        seen |= 1u << (target - 32);
    }
    std::vector<VertexOutput> outputs;
    outputs.reserve(plan.vertices.size());
    Word waves = 0;
    while (outputs.size() < plan.vertices.size()) {
        const auto first = outputs.size();
        Word count = 1;
        while (count < Virtual::Width && first + count < plan.vertices.size() &&
               plan.vertices[first + count].identity == plan.vertices[first].identity)
            ++count;
        const auto invocations = std::span{plan.vertices}.subspan(first, count);
        auto group = PrepareVertexWave(invocations, vs);
        if (!group)
            return {DrawStatus::ShaderFailed};
        const auto packed = backend.Execute(*group, vs.code, limits.instructions, vs.resources);
        if (!packed)
            return {DrawStatus::ShaderFailed};
        for (Word lane = 0; lane < count; ++lane) {
            const auto pos = ReadTarget(*packed, count, lane, 12);
            if (!pos || pos->written != 15)
                return {DrawStatus::ShaderFailed};
            VertexOutput out{invocations[lane].identity, pos->values, {}};
            for (Word target : vs.parameters) {
                const auto p = ReadTarget(*packed, count, lane, target);
                if (!p)
                    return {DrawStatus::ShaderFailed};
                out.parameters.push_back(*p);
            }
            outputs.push_back(std::move(out));
        }
        ++waves;
    }
    auto result = ExecuteTriangleFragments(outputs, plan.primitives, fs, raster, merger,
                                           framebuffer, backend, limits);
    result.vertex_waves = waves;
    return result;
}

// Execute a prepared tessellation invocation plan with explicit guest TES
// inputs, then use the same clipping, interpolation and transactional output
// merger as ordinary triangle draws. No guest LS/HS or memory effects are
// inferred by this candidate path.
struct TessellationStage {
    std::span<const Virtual::Instruction> code;
    std::span<const Word> parameters;
    std::span<const TesContext> wave_contexts;
    ReadOnlyBufferSet resources{};
};

template <typename Backend>
DrawResult ExecuteTessellatedTriangleDraw(const Tessellation::ReplayPlan& plan,
                                          const TessellationStage& tes, const FragmentStage& fs,
                                          const DrawRasterState& raster,
                                          const Fragment::MergerState& merger,
                                          std::span<Fragment::SampleState> framebuffer,
                                          Backend& backend, bool strict, DrawLimits limits = {}) {
    // Fragment wave packing is still a candidate profile, even when the
    // tessellation plan has separately been certified.
    if (strict)
        return {DrawStatus::UnverifiedTopology};
    if (!plan || tes.wave_contexts.size() != plan.waves.size() || tes.parameters.size() > 32)
        return {DrawStatus::InvalidInput};
    if (!ReplayShaderAdmissible(tes.code, false, {}, true) ||
        !ReadOnlyBuffersAdmissible(tes.code, tes.resources) ||
        !ReplayShaderAdmissible(fs.code, true, fs.exports, true) ||
        !ReadOnlyBuffersAdmissible(fs.code, fs.resources) ||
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
        if (primitive.corners != 3 || primitive.provoking_slot >= 3)
            return {DrawStatus::UnsupportedStage};
        for (Word slot : primitive.output_slots) {
            if (slot >= plan.invocations.size() || plan.invocations[slot].patch != primitive.patch)
                return {DrawStatus::InvalidInput};
        }
    }

    // Consume one packed wave at a time; keep only the exported vertices,
    // not all VGPR/SGPR snapshots of the entire draw.
    std::vector<VertexOutput> outputs;
    outputs.reserve(plan.invocations.size());
    for (Word w = 0; w < plan.waves.size(); ++w) {
        const auto& wave = plan.waves[w];
        auto group = PrepareTesWave(plan, w, tes.wave_contexts[w], false);
        if (!group)
            return {DrawStatus::InvalidInput};
        const auto packed = backend.Execute(*group, tes.code, limits.instructions, tes.resources);
        if (!packed)
            return {DrawStatus::ShaderFailed};
        for (Word lane = 0; lane < wave.count; ++lane) {
            const auto pos = ReadTarget(*packed, wave.count, lane, 12);
            if (!pos || pos->written != 15)
                return {DrawStatus::ShaderFailed};
            VertexOutput out{wave.patch, pos->values, {}};
            for (Word target : tes.parameters) {
                const auto p = ReadTarget(*packed, wave.count, lane, target);
                if (!p)
                    return {DrawStatus::ShaderFailed};
                out.parameters.push_back(*p);
            }
            outputs.push_back(std::move(out));
        }
    }
    auto result = ExecuteTriangleFragments(outputs, plan.primitives, fs, raster, merger,
                                           framebuffer, backend, limits);
    result.vertex_waves = static_cast<Word>(plan.waves.size());
    return result;
}

} // namespace Shader::Replay
