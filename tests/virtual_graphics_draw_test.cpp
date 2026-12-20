// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <cmath>
#include <iostream>
#include "shader_recompiler/virtual_graphics_draw.h"
#include "shader_recompiler/virtual_resource_prologue.h"
#include "shader_recompiler/virtual_texture_decode.h"
#include "shader_recompiler/graphics_output_layout.h"
#include "video_core/amdgpu/regs_depth.h"

namespace R = Shader::Replay;
namespace F = Shader::Fragment;
namespace T = Shader::Tessellation;
using namespace Shader::Virtual;

static void CheckDrawWaveSchedule() {
    using Schedule = R::DrawWaveSchedule;
    assert(!Schedule::Create(0, 5));
    assert(!Schedule::Create(1, 0));
    assert(!Schedule::Create(1, 5, 0));
    assert(!Schedule::Create(Schedule::MaxGroups + 1, 5));
    auto schedule = Schedule::Create(3, 5, 2);
    assert(schedule);
    std::vector<Word> issued;
    std::array<Word, 3> spent{};
    const auto result = schedule->Run([&](Schedule::Slice slice) {
        issued.push_back(slice.group);
        spent[slice.group] += slice.budget;
        if (slice.group == 0 || spent[slice.group] == 5 ||
            (slice.group == 1 && spent[slice.group] == 4))
            return Status::Halted;
        return Status::BudgetExhausted;
    });
    assert(result == Status::Halted && schedule->Done());
    assert((issued == std::vector<Word>{0, 1, 2, 1, 2, 2}));
    assert((spent == std::array<Word, 3>{2, 4, 5}));
    assert(!schedule->Next());

    auto exhausted = Schedule::Create(2, 3, 2);
    assert(exhausted);
    assert(exhausted->Run([](auto) { return Status::BudgetExhausted; }) ==
           Status::BudgetExhausted);
    assert(!exhausted->Done() && !exhausted->Next());
    auto fault = Schedule::Create(2, 3, 2);
    assert(fault);
    assert(fault->Run([](auto) { return Status::ResourceUnavailable; }) ==
           Status::ResourceUnavailable);
    auto malformed = Schedule::Create(1, 3, 2);
    assert(malformed);
    auto pending = malformed->Next();
    assert(pending && !malformed->Next());
    assert(!malformed->Observe({1, pending->budget}, Status::Halted));
    assert(!malformed->Observe({0, pending->budget + 1}, Status::Halted));
    assert(malformed->Observe(*pending, Status::Halted) && malformed->Done());
}

static void CheckPostShaderDepthOrderAdmission() {
    using AmdGpu::SupportsPostShaderDepthTestCandidate;
    using AmdGpu::ZOrder;
    assert(SupportsPostShaderDepthTestCandidate(ZOrder::LateZ));
    assert(!SupportsPostShaderDepthTestCandidate(ZOrder::EarlyZLateZ));
    assert(SupportsPostShaderDepthTestCandidate(ZOrder::ReZ));
    assert(!SupportsPostShaderDepthTestCandidate(ZOrder::EarlyZReZ));
}

static void CheckPrimitiveLayerAndViewport() {
    const T::PatchIdentity patch{};
    const auto bits = [](float value) { return std::bit_cast<Word>(value); };
    std::array<R::VertexOutput, 3> outputs{
        R::VertexOutput{patch, {bits(-0.75f), bits(-0.75f), bits(0.5f), bits(1.f)}, {}},
        R::VertexOutput{patch, {bits(0.75f), bits(-0.75f), bits(0.5f), bits(1.f)}, {}},
        R::VertexOutput{patch, {bits(-0.75f), bits(0.75f), bits(0.5f), bits(1.f)}, {}},
    };
    const std::array<Word, 3> layers{1, 1, 1};
    const std::array<Word, 3> viewports{1, 1, 1};
    for (Word i = 0; i < outputs.size(); ++i) {
        outputs[i].has_layer = true;
        outputs[i].layer = layers[i];
        outputs[i].has_viewport_index = true;
        outputs[i].viewport_index = viewports[i];
    }
    const std::array<T::ReplayPrimitive, 1> primitives{{{patch, 0, 3, {0, 1, 2}, 1}}};
    const std::array<Instruction, 1> fs_code{{{Op::Halt}}};
    const R::FragmentStage fs{fs_code};
    const std::array<F::Point, 1> samples{{{128, 128}}};
    const std::array<R::Viewport, 2> viewports_state{{
        {1, 1, 1, 100, 100, 0},
        {4, 4, 1, 4, 4, 0},
    }};
    R::DrawRasterState raster{};
    raster.scissor = {0, 0, 8, 8};
    raster.samples = samples;
    raster.sample_mask = 1;
    raster.width = 8;
    raster.height = 8;
    raster.viewports = viewports_state;
    raster.viewport_indexed = true;
    raster.layers = 3;
    std::vector<F::OrderedSampleEvent> events;
    Word quads = 0;
    R::CpuDrawBackend backend;
    const F::MergerState merger;
    const auto collected = R::CollectTriangleFragments(
        outputs, primitives, fs, raster, merger, 8 * 8 * 3, backend, events, quads, {});
    assert(collected.status == R::DrawStatus::Success && !events.empty());
    for (const auto& event : events)
        assert(event.sample >= 8 * 8 && event.sample < 2 * 8 * 8);

    auto mixed_layer = outputs;
    mixed_layer[0].layer = 0;
    std::vector<F::OrderedSampleEvent> selected_events;
    Word selected_quads = 0;
    const auto selected_layer = R::CollectTriangleFragments(
        mixed_layer, primitives, fs, raster, merger, 8 * 8 * 3, backend,
        selected_events, selected_quads, {});
    assert(selected_layer.status == R::DrawStatus::Success && !selected_events.empty());
    for (const auto& event : selected_events)
        assert(event.sample >= 8 * 8 && event.sample < 2 * 8 * 8);

    auto mixed_viewport = outputs;
    mixed_viewport[0].viewport_index = 0;
    selected_events.clear();
    selected_quads = 0;
    const auto selected_viewport = R::CollectTriangleFragments(
        mixed_viewport, primitives, fs, raster, merger, 8 * 8 * 3, backend,
        selected_events, selected_quads, {});
    assert(selected_viewport.status == R::DrawStatus::Success && !selected_events.empty());
    for (const auto& event : selected_events)
        assert(event.sample >= 8 * 8 && event.sample < 2 * 8 * 8);

    auto invalid_provoking_layer = outputs;
    invalid_provoking_layer[1].layer = raster.layers;
    selected_events.clear();
    selected_quads = 0;
    const auto rejected_layer = R::CollectTriangleFragments(
        invalid_provoking_layer, primitives, fs, raster, merger, 8 * 8 * 3, backend,
        selected_events, selected_quads, {});
    assert(rejected_layer.status == R::DrawStatus::UnsupportedStage && selected_events.empty());

    auto missing_provoking_viewport = outputs;
    missing_provoking_viewport[1].has_viewport_index = false;
    const auto rejected_viewport = R::CollectTriangleFragments(
        missing_provoking_viewport, primitives, fs, raster, merger, 8 * 8 * 3, backend,
        selected_events, selected_quads, {});
    assert(rejected_viewport.status == R::DrawStatus::UnsupportedStage && selected_events.empty());
}

static void CheckDrawWaveSlicePublication() {
    using K = ResourceKind;
    constexpr Word count = 4;
    std::vector<Word> storage(count + DrawTraceWords);
    const std::array<Gpu::RawBinding, 2> bindings{{
        {{0x1000, 0, count * 4, 0}, 0, count, 0, K::Buffer, false, true},
        {{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true},
    }};
    R::DrawBufferCoherence domain;
    assert(domain.Register(0x1000, std::span{storage}.first(count), true));
    domain.Seal();
    R::ReadOnlyBufferSet resources{bindings, storage, storage, {}, &domain};
    std::vector<Instruction> code{{Op::BufferWrite32, 1, 0, 0, BufferAddress::NoVector}};
    // One store occurs before the first checkpoint; another follows it.
    for (Word i = 0; i < R::DrawWaveSchedule::DefaultSlice; ++i)
        code.push_back({Op::VImm, 2, 0, 0, i});
    code.push_back({Op::BufferWrite32, 1, 0, 0, BufferAddress::NoVector | 4u});
    code.push_back({Op::Halt});
    const auto make = [&] {
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word i = 0; i < 4; ++i)
            wave.SetScalar(i, bindings[0].descriptor[i]);
        wave.SetVector(1, 0, 17);
        return group;
    };
    R::CpuDrawBackend backend;
    auto fail = make();
    const auto original = storage;
    assert(!backend.Execute(fail, code, R::DrawWaveSchedule::DefaultSlice, resources));
    assert(storage == original);
    auto pass = make();
    auto output = backend.Execute(pass, code, static_cast<Word>(code.size()), resources);
    assert(output && (*output)[0] == Word(Status::Halted));
    assert(storage[0] == 17 && storage[1] == 17 && storage[count] == 0);
}

static void CheckIndirectDrawArguments() {
    const Word non_indexed[] = {3, 2, 37, 11};
    const auto direct_vertex_args = R::DecodeIndirectDraw(non_indexed, false);
    assert(direct_vertex_args && direct_vertex_args->first_index == 0 &&
           direct_vertex_args->base_vertex == 37 && direct_vertex_args->base_instance == 11);
    assert(!R::DecodeIndirectDraw(non_indexed, true));

    const Word indexed[] = {3, 2, 15, 0xfffffffdu, 11};
    const auto indexed_args = R::DecodeIndirectDraw(indexed, true);
    assert(indexed_args && indexed_args->first_index == 15 &&
           indexed_args->base_vertex == 0xfffffffdu && indexed_args->base_instance == 11);
    assert(!R::DecodeIndirectDraw(indexed, false));
    assert(R::IndirectArgumentBytes(0, 24, true) == 0);
    assert(R::IndirectArgumentBytes(1, 24, true) == 20);
    assert(R::IndirectArgumentBytes(3, 24, true) == 68);
    assert(R::IndirectArgumentBytes(2, 16, false) == 32);
    assert(!R::IndirectArgumentBytes(2, 16, true));
    assert(!R::IndirectArgumentBytes(2, 21, true));
    assert(R::IndirectArgumentBytes(0xffffffffu, 0xfffffffcu, true) > 0xffffffffu);
    assert(R::IndirectIndexRangeFits(*indexed_args, 18));
    assert(!R::IndirectIndexRangeFits(*indexed_args, 17));
    auto wrapping = *indexed_args;
    wrapping.first_index = 0xffffffffu;
    assert(!R::IndirectIndexRangeFits(wrapping, 0xffffffffu));

    R::TriangleDrawInput input;
    input.strict = false;
    input.base_vertex = 10;
    input.base_instance = 10;
    R::SetRelativeIndirectDrawIds(input, *direct_vertex_args);
    const auto relative_plan = R::BuildTriangleDraw(input);
    assert(relative_plan.status == R::DrawStatus::Success && relative_plan.vertices.size() == 6);
    assert(relative_plan.vertices[0].vertex == 0 && relative_plan.vertices[0].instance == 0);
    assert(relative_plan.vertices[5].vertex == 2 && relative_plan.vertices[5].instance == 1);

    const Word fetched_indices[] = {4, 0, 2};
    input.indices = fetched_indices;
    R::SetRelativeIndirectDrawIds(input, *indexed_args);
    const auto indexed_plan = R::BuildTriangleDraw(input);
    assert(indexed_plan.status == R::DrawStatus::Success && indexed_plan.vertices.size() == 6);
    assert(indexed_plan.vertices[0].vertex == 4 && indexed_plan.vertices[0].instance == 0);
    assert(indexed_plan.vertices[5].vertex == 2 && indexed_plan.vertices[5].instance == 1);

    input.draw = 3;
    auto batch = relative_plan;
    R::AppendTriangleDrawPlan(batch, R::BuildTriangleDraw(input));
    assert(batch.vertices.size() == 12 && batch.primitives.size() == 4);
    assert(batch.primitives[2].patch.draw == 3 && batch.primitives[2].ordinal == 0);
    assert(batch.primitives[3].patch.draw == 3 && batch.primitives[3].ordinal == 1);
    assert(batch.primitives[2].output_slots == (std::array<Word, 3>{6, 7, 8}));
    assert(batch.primitives[3].output_slots == (std::array<Word, 3>{9, 10, 11}));
}

static void CheckPointLineReplay() {
    const Word indices[] = {0,1,2,0xffffffffu,3,4};
    R::TriangleDrawInput input;
    input.strict = false;
    input.indices = indices;
    input.restart = 0xffffffffu;
    input.topology = R::Topology::LineStrip;
    input.last_provoking = true;
    const auto lines = R::BuildTriangleDraw(input);
    assert(lines.status == R::DrawStatus::Success && lines.primitives.size() == 3);
    assert(lines.primitives[0].corners == 2 && lines.primitives[0].provoking_slot == 1);
    assert(lines.primitives[1].output_slots[0] == lines.primitives[0].output_slots[1]);
    assert(lines.primitives[2].output_slots[0] == 3);
    input.topology = R::Topology::PointList;
    const auto points = R::BuildTriangleDraw(input);
    assert(points.status == R::DrawStatus::Success && points.primitives.size() == 5);
    input.topology = R::Topology::LineList;
    const auto pairs = R::BuildTriangleDraw(input);
    assert(pairs.status == R::DrawStatus::Success && pairs.primitives.size() == 2);
    const Word loops[] = {0, 1, 0xffffffffu, 2, 3};
    input.topology = R::Topology::LineLoop;
    input.indices = loops;
    const auto restarted_loops = R::BuildTriangleDraw(input);
    assert(restarted_loops.status == R::DrawStatus::Success &&
           restarted_loops.primitives.size() == 4);
    assert(restarted_loops.primitives[1].output_slots[0] == 1 &&
           restarted_loops.primitives[1].output_slots[1] == 0);
    assert(restarted_loops.primitives[3].output_slots[0] == 3 &&
           restarted_loops.primitives[3].output_slots[1] == 2);
    R::TriangleDrawInput non_indexed_restart;
    non_indexed_restart.strict = false;
    non_indexed_restart.vertex_count = 4;
    non_indexed_restart.restart = 3;
    non_indexed_restart.topology = R::Topology::LineStrip;
    assert(R::BuildTriangleDraw(non_indexed_restart).status == R::DrawStatus::InvalidInput);

    const auto bits = [](float v) { return std::bit_cast<Word>(v); };
    std::vector<R::VertexOutput> vertices(2);
    vertices[0].position = {bits(-0.625f),bits(-0.625f),bits(0.25f),bits(1.f)};
    vertices[1].position = {bits(0.375f),bits(-0.625f),bits(0.75f),bits(1.f)};
    const Shader::Tessellation::ReplayPrimitive line{{},0,2,{0,1,0},1};
    const Shader::Tessellation::ReplayPrimitive point{{},0,1,{0,0,0},0};
    const Instruction fs[] = {{Op::VImm,0,0,0,bits(1.f)},
        {Op::Export,0,15,1,0},{Op::Halt}};
    const R::FragmentStage fragment{fs,{},{},{},{},0};
    const F::Point center[] = {{128,128}};
    const F::SampleLine thin_line{{0,128},{1024,128},false};
    const F::SampleLine thick_line{{0,128},{1024,128},false,3 * F::Subpixel / 2};
    assert(!thin_line.Contains({512,378}));
    assert(thick_line.Contains({512,378}));
    assert(!thick_line.Contains({512,600}));
    R::DrawRasterState raster{{4,4,1,4,4,0},{},{0,0,8,8},center,1,8,8};
    raster.unit_point_line = true;
    F::MergerState merger;
    merger.targets[0].format = F::ColorFormat::Unorm8;
    merger.depth_format = F::DepthFormat::Float32;
    merger.depth_test = merger.depth_write = true;
    R::CpuDrawBackend backend;
    std::vector<F::SampleState> frame(64);
    const auto result = R::ExecuteTriangleFragments(vertices,std::span{&line,1},fragment,
        raster,merger,frame,backend);
    assert(result.status == R::DrawStatus::Success && result.passed == 4);
    for (Word i=0;i<64;++i) {
        const Word x = i%8, y=i/8;
        if (y==1 && x>=1 && x<=4) {
            assert(frame[i].colors[0] == (F::RawColor{255,255,255,255}));
            assert(frame[i].depth == bits(0.25f+float(x-1)*0.125f));
        } else {
            assert(frame[i].colors[0] == F::RawColor{});
        }
    }
    // The candidate wide-line profile expands the transverse coverage while
    // preserving the existing half-open endpoint rule and interpolation.
    raster.line_width = 3.0;
    frame.assign(64,{});
    const auto wide_line = R::ExecuteTriangleFragments(vertices,std::span{&line,1},fragment,
        raster,merger,frame,backend);
    assert(wide_line.status == R::DrawStatus::Success && wide_line.passed > result.passed);
    for (Word y=0;y<8;++y) {
        for (Word x=0;x<8;++x) {
            const bool expected = x <= 4 && (y == 1 || ((y == 0 || y == 2) && x >= 1));
            assert((frame[y*8+x].colors[0] != F::RawColor{}) == expected);
        }
    }
    raster.line_width = 1.0;

    // A complete pure fragment wave whose exact incoming depths all fail
    // may skip shader execution, while the ordered merger still applies the
    // depth-fail stencil operation.
    F::MergerState depth_reject_merger = merger;
    depth_reject_merger.depth_compare = F::Compare::Greater;
    depth_reject_merger.stencil_test = true;
    depth_reject_merger.front.depth_fail = F::StencilOp::AddWrap;
    frame.assign(64, {});
    for (auto& sample : frame) {
        sample.depth = bits(1.f);
        sample.stencil = 3;
    }
    const auto depth_rejected = R::ExecuteTriangleFragments(
        vertices, std::span{&line,1}, fragment, raster, depth_reject_merger, frame, backend);
    assert(depth_rejected.status == R::DrawStatus::Success && depth_rejected.passed == 0 &&
           depth_rejected.sample_events != 0 && depth_rejected.fragment_waves == 0);
    for (Word i=0;i<64;++i) {
        const bool covered = i/8==1 && i%8>=1 && i%8<=4;
        assert(frame[i].stencil == (covered ? 4 : 3));
        assert(frame[i].depth == bits(1.f));
        assert(frame[i].colors[0] == F::RawColor{});
    }

    // One potentially passing sample keeps the entire first wave on the
    // shader path; other samples still receive their depth-fail effects.
    frame.assign(64, {});
    for (auto& sample : frame) {
        sample.depth = bits(1.f);
        sample.stencil = 3;
    }
    frame[1*8+1].depth = bits(0.1f);
    const auto partially_passing = R::ExecuteTriangleFragments(
        vertices, std::span{&line,1}, fragment, raster, depth_reject_merger, frame, backend);
    assert(partially_passing.status == R::DrawStatus::Success &&
           partially_passing.passed == 1 && partially_passing.fragment_waves != 0);
    assert(frame[1*8+1].colors[0] == (F::RawColor{255,255,255,255}));
    assert(frame[1*8+1].stencil == 3);
    assert(frame[1*8+2].stencil == 4 && frame[1*8+2].colors[0] == F::RawColor{});

    frame.assign(64,{});
    const auto point_result = R::ExecuteTriangleFragments(vertices,std::span{&point,1},
        fragment,raster,merger,frame,backend);
    assert(point_result.status == R::DrawStatus::Success && point_result.passed == 1);
    assert(frame[9].depth == bits(0.25f));
    auto saved = frame;
    vertices[1].position[1] = bits(0.375f);
    assert(R::ExecuteTriangleFragments(vertices,std::span{&line,1},fragment,
        raster,merger,frame,backend).status == R::DrawStatus::RasterFailed);
    for (Word i=0;i<64;++i)
        assert(frame[i].colors == saved[i].colors && frame[i].depth == saved[i].depth);

    const std::array<R::VertexOutput, 3> point_line_vertices{vertices[0], vertices[1],
                                                              vertices[0]};
    auto invalid_options = R::ClipOptions{};
    invalid_options.depth = static_cast<R::ClipDepth>(2);
    assert(R::SetupPointOrLine(point_line_vertices, 1, 0, raster.viewport, invalid_options, false).status ==
           F::RasterStatus::InvalidInput);
    invalid_options = {};
    invalid_options.cull = static_cast<R::CullMode>(4);
    assert(R::SetupPointOrLine(point_line_vertices, 1, 0, raster.viewport, invalid_options, false).status ==
           F::RasterStatus::InvalidInput);
    auto overlapping = point_line_vertices;
    overlapping[0].clip_distance_mask = overlapping[0].cull_distance_mask = 1;
    assert(R::SetupPointOrLine(overlapping, 1, 0, raster.viewport, {}, false).status ==
           F::RasterStatus::InvalidInput);
}

static void CheckPolygonDepthBias() {
    const std::array<F::Vertex, 3> slope_triangle{{
        {{0, 0}, 1.0, 0.2},
        {{10 * F::Subpixel, 0}, 1.0, 0.6},
        {{0, 10 * F::Subpixel}, 1.0, 0.2},
    }};
    const auto triangle = F::SetupTriangle(slope_triangle, 0);
    assert(triangle);
    R::PolygonDepthBias bias{true, false, 2.0, 0.0, 0.0, 0.0, 0.0};
    const auto offset = R::PolygonDepthBiasOffset(*triangle, true, bias);
    assert(offset && std::abs(*offset - 0.08) < 1e-12);
    assert(R::PolygonDepthBiasOffset(*triangle, false, bias) == 0.0);
    bias.clamp = 0.05;
    const auto clamped = R::PolygonDepthBiasOffset(*triangle, true, bias);
    assert(clamped && std::abs(*clamped - 0.05) < 1e-12);
    bias.clamp = -1.0;
    assert(!R::PolygonDepthBiasOffset(*triangle, true, bias));

    const auto bits = [](float value) { return std::bit_cast<Word>(value); };
    const T::PatchIdentity patch{};
    std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {bits(-1.f), bits(-1.f), bits(0.2f), bits(1.f)}, {}},
        R::VertexOutput{patch, {bits(1.f), bits(-1.f), bits(0.6f), bits(1.f)}, {}},
        R::VertexOutput{patch, {bits(-1.f), bits(1.f), bits(0.2f), bits(1.f)}, {}},
    };
    const T::ReplayPrimitive primitive{patch, 0, 3, {0, 1, 2}, 0};
    const std::array<Instruction, 4> fragment_code{{
        {Op::VImm, 2, 0, 0, bits(0.f)},
        {Op::VImm, 3, 0, 0, bits(1.f)},
        {Op::Export, 0, 15, 1, 0x03020100u},
        {Op::Halt},
    }};
    const R::FragmentStage fragment{fragment_code};
    const std::array<F::Point, 1> samples{{{128, 128}}};
    R::DrawRasterState raster{{4, 4, 1, 4, 4, 0}, {}, {0, 0, 8, 8}, samples, 1, 8, 8};
    F::MergerState merger;
    merger.depth_format = F::DepthFormat::Float32;
    merger.depth_test = true;
    merger.depth_compare = F::Compare::Greater;
    std::vector<F::SampleState> frame(64);
    for (auto& sample : frame)
        sample.depth = bits(1.f);
    frame[0].depth = bits(0.3f);
    R::CpuDrawBackend backend;
    raster.depth_bias = bias;
    raster.depth_bias.clamp = 0.0;
    const auto replay = R::ExecuteTriangleFragments(vertices, std::span{&primitive, 1}, fragment,
                                                     raster, merger, frame, backend);
    assert(replay.status == R::DrawStatus::Success && replay.passed == 1);
}

static void CheckFaceSelectedPolygonMode() {
    const T::PatchIdentity patch{};
    const auto bits = [](float value) { return std::bit_cast<Word>(value); };
    const R::VertexOutput a{patch, {bits(-0.5f), bits(-0.5f), bits(0.5f), bits(1.f)}, {}};
    const R::VertexOutput b{patch, {bits(0.5f), bits(-0.5f), bits(0.5f), bits(1.f)}, {}};
    const R::VertexOutput c{patch, {bits(-0.5f), bits(0.5f), bits(0.5f), bits(1.f)}, {}};
    const std::array<R::VertexOutput, 6> vertices{a, b, c, a, c, b};
    const std::array<T::ReplayPrimitive, 2> primitives{{
        {patch, 0, 3, {0, 1, 2}, {}, 0},
        {patch, 1, 3, {3, 4, 5}, {}, 0},
    }};
    const std::array<Instruction, 1> fragment_code{{{Op::Halt}}};
    const R::FragmentStage fragment{fragment_code};
    const R::VertexStage vertex{};
    R::DrawRasterState raster{};
    raster.viewport = {4, 4, 1, 4, 4, 0};
    raster.edge_flag_lines = true;
    raster.unit_point_line = true;
    raster.polygon_line_front = true;

    const auto front_lines = R::PrepareReplayPrimitives(vertices, primitives, vertex,
                                                       fragment, raster);
    assert(front_lines.status == R::DrawStatus::Success && front_lines.primitives.size() == 4);
    Word front_segments = 0;
    Word back_fills = 0;
    for (const auto& primitive : front_lines.primitives) {
        if (primitive.corners == 2) {
            ++front_segments;
            assert(primitive.output_slots[0] < 3 && primitive.output_slots[1] < 3);
        } else {
            ++back_fills;
            assert(primitive.corners == 3 && primitive.output_slots[0] >= 3);
        }
    }
    assert(front_segments == 3 && back_fills == 1);

    raster.polygon_line_front = false;
    raster.polygon_line_back = true;
    const auto back_lines = R::PrepareReplayPrimitives(vertices, primitives, vertex,
                                                      fragment, raster);
    assert(back_lines.status == R::DrawStatus::Success && back_lines.primitives.size() == 4);
    Word back_segments = 0;
    Word front_fills = 0;
    for (const auto& primitive : back_lines.primitives) {
        if (primitive.corners == 2) {
            ++back_segments;
            assert(primitive.output_slots[0] >= 3 && primitive.output_slots[1] >= 3);
        } else {
            ++front_fills;
            assert(primitive.corners == 3 && primitive.output_slots[0] < 3);
        }
    }
    assert(back_segments == 3 && front_fills == 1);

    raster.edge_flag_lines = false;
    raster.polygon_line_back = false;
    raster.polygon_point_front = true;
    const auto front_points = R::PrepareReplayPrimitives(vertices, primitives, vertex,
                                                        fragment, raster);
    assert(front_points.status == R::DrawStatus::Success && front_points.primitives.size() == 4);
    Word front_vertices = 0;
    Word back_triangles = 0;
    for (const auto& primitive : front_points.primitives) {
        if (primitive.corners == 1) {
            ++front_vertices;
            assert(primitive.output_slots[0] < 3);
        } else {
            ++back_triangles;
            assert(primitive.corners == 3 && primitive.output_slots[0] >= 3);
        }
    }
    assert(front_vertices == 3 && back_triangles == 1);

    raster.polygon_point_front = false;
    raster.polygon_point_back = true;
    const auto back_points = R::PrepareReplayPrimitives(vertices, primitives, vertex,
                                                       fragment, raster);
    assert(back_points.status == R::DrawStatus::Success && back_points.primitives.size() == 4);
    Word back_vertices = 0;
    Word front_triangles = 0;
    for (const auto& primitive : back_points.primitives) {
        if (primitive.corners == 1) {
            ++back_vertices;
            assert(primitive.output_slots[0] >= 3);
        } else {
            ++front_triangles;
            assert(primitive.corners == 3 && primitive.output_slots[0] < 3);
        }
    }
    assert(back_vertices == 3 && front_triangles == 1);

    raster.polygon_point_front = true;
    raster.polygon_point_back = false;
    raster.polygon_line_back = true;
    raster.edge_flag_lines = true;
    const auto mixed_modes = R::PrepareReplayPrimitives(vertices, primitives, vertex,
                                                        fragment, raster);
    assert(mixed_modes.status == R::DrawStatus::Success && mixed_modes.primitives.size() == 6);
    Word points = 0;
    Word segments = 0;
    for (const auto& primitive : mixed_modes.primitives) {
        if (primitive.corners == 1) {
            ++points;
            assert(primitive.output_slots[0] < 3);
        } else {
            ++segments;
            assert(primitive.corners == 2 && primitive.output_slots[0] >= 3 &&
                   primitive.output_slots[1] >= 3);
        }
    }
    assert(points == 3 && segments == 3);

    auto clipped_vertices = vertices;
    clipped_vertices[1].position[0] = bits(1.5f);
    for (Word vertex_index = 0; vertex_index < 3; ++vertex_index) {
        clipped_vertices[vertex_index].parameters.push_back(
            {32, 15, {bits(static_cast<float>(vertex_index)), bits(1.f), bits(2.f), bits(3.f)}});
    }
    raster.edge_flag_lines = false;
    raster.polygon_point_front = false;
    raster.polygon_line_front = true;
    raster.polygon_line_back = false;
    const auto clipped_outline = R::PrepareReplayPrimitives(
        clipped_vertices, std::span{primitives}.first(1), vertex, fragment, raster);
    assert(clipped_outline.status == R::DrawStatus::Success &&
           clipped_outline.primitives.size() == 4 &&
           clipped_outline.generated_vertices.size() == 2);
    for (std::size_t i = 0; i < clipped_outline.generated_vertices.size(); ++i) {
        const auto& generated = clipped_outline.generated_vertices[i];
        assert(generated.parameters.size() == 1 && generated.parameters[0].written == 15);
        for (const Word component : generated.parameters[0].values)
            assert(std::isfinite(std::bit_cast<float>(component)));
        assert(generated.parameters[0].values[0] == bits(i == 0 ? 0.75f : 1.25f));
    }
    for (const auto& edge : clipped_outline.primitives)
        assert(edge.corners == 2);

    auto flagged_clip_vertices = clipped_vertices;
    flagged_clip_vertices[0].has_edge_flag = true;
    flagged_clip_vertices[0].edge_flag = true;
    flagged_clip_vertices[1].has_edge_flag = true;
    flagged_clip_vertices[1].edge_flag = false;
    flagged_clip_vertices[2].has_edge_flag = true;
    flagged_clip_vertices[2].edge_flag = true;
    auto edge_reader = vertex;
    edge_reader.read_edge_flag = true;
    const auto clipped_flagged_edges = R::PrepareReplayPrimitives(
        flagged_clip_vertices, std::span{primitives}.first(1), edge_reader, fragment, raster);
    assert(clipped_flagged_edges.status == R::DrawStatus::Success &&
           clipped_flagged_edges.primitives.size() == 2 &&
           clipped_flagged_edges.generated_vertices.size() == 2);
    for (const auto& edge : clipped_flagged_edges.primitives)
        assert(edge.corners == 2);
    for (const auto& vertex_output : flagged_clip_vertices)
        vertex_output.has_edge_flag = false;
    const auto missing_clip_edge_flag = R::PrepareReplayPrimitives(
        flagged_clip_vertices, std::span{primitives}.first(1), edge_reader, fragment, raster);
    assert(missing_clip_edge_flag.status == R::DrawStatus::InvalidInput &&
           missing_clip_edge_flag.primitives.empty());

    raster.polygon_line_front = false;
    raster.polygon_point_front = true;
    const auto clipped_points = R::PrepareReplayPrimitives(
        clipped_vertices, std::span{primitives}.first(1), vertex, fragment, raster);
    assert(clipped_points.status == R::DrawStatus::Success &&
           clipped_points.primitives.size() == 4 &&
           clipped_points.generated_vertices.size() == 2);
    for (const auto& point : clipped_points.primitives)
        assert(point.corners == 1);

    auto indexed_vertices = vertices;
    for (auto& output : indexed_vertices) {
        output.has_viewport_index = true;
        output.viewport_index = 1;
    }
    const std::array<R::Viewport, 2> indexed_viewports{{
        {4, 4, 1, 4, 4, 0}, {-4, 4, 1, 4, 4, 0}}};
    raster.viewport_indexed = true;
    raster.viewports = indexed_viewports;
    raster.polygon_point_front = false;
    raster.polygon_line_front = true;
    raster.polygon_line_back = false;
    const auto indexed_back_fill = R::PrepareReplayPrimitives(
        indexed_vertices, std::span{primitives}.first(1), vertex, fragment, raster);
    assert(indexed_back_fill.status == R::DrawStatus::Success &&
           indexed_back_fill.primitives.size() == 1 &&
           indexed_back_fill.primitives[0].corners == 3);
    raster.polygon_line_front = false;
    raster.polygon_line_back = true;
    const auto indexed_back_lines = R::PrepareReplayPrimitives(
        indexed_vertices, std::span{primitives}.first(1), vertex, fragment, raster);
    assert(indexed_back_lines.status == R::DrawStatus::Success &&
           indexed_back_lines.primitives.size() == 3);
    auto mixed_viewports = indexed_vertices;
    mixed_viewports[0].viewport_index = 0;
    auto provoking_one = std::array{primitives[0]};
    provoking_one[0].provoking_slot = 1;
    const auto mixed_indexed = R::PrepareReplayPrimitives(
        mixed_viewports, provoking_one, vertex, fragment, raster);
    assert(mixed_indexed.status == R::DrawStatus::Success &&
           mixed_indexed.primitives.size() == 3);
    for (const auto& line : mixed_indexed.primitives) {
        assert(line.has_raster_viewport_index && line.raster_viewport_index == 1);
    }

    auto missing_provoking_viewport = indexed_vertices;
    missing_provoking_viewport[1].has_viewport_index = false;
    const auto missing_index = R::PrepareReplayPrimitives(
        missing_provoking_viewport, provoking_one, vertex, fragment, raster);
    assert(missing_index.status == R::DrawStatus::UnsupportedStage &&
           missing_index.primitives.empty());
    auto out_of_range_viewport = indexed_vertices;
    out_of_range_viewport[1].viewport_index = static_cast<Word>(indexed_viewports.size());
    const auto invalid_index = R::PrepareReplayPrimitives(
        out_of_range_viewport, provoking_one, vertex, fragment, raster);
    assert(invalid_index.status == R::DrawStatus::UnsupportedStage &&
           invalid_index.primitives.empty());
}

static void CheckStencilExportsAndDepthBounds() {
    constexpr Word half=0x3f000000u, quarter=0x3e800000u, three_quarters=0x3f400000u;
    // Verify all combinations of the MRTZ channels. A stencil export uses
    // raw integer bits, not the numerical float value of its VGPR.
    for(Word flags=0;flags<16;++flags) {
        R::FragmentExportLayout layout;
        layout.depth=(flags&1u)!=0;
        layout.stencil_test_ref=(flags&2u)!=0;
        layout.stencil_op_ref=(flags&4u)!=0;
        layout.sample_mask=(flags&8u)!=0;
        layout.mask_log2_samples=2;
        const Word mask=layout.Components();
        for(Word reference:{0u,1u,127u,255u,256u,0x3f800000u}) {
            WorkgroupState group(65,0);
            for(auto& wave:group.Waves()) {
                for(Word lane=0;lane<64;++lane) {
                    if(!(wave.valid&LaneBit(lane)))continue;
                    wave.SetVector(0,lane,half);
                    wave.SetVector(1,lane,reference);
                    wave.SetVector(2,lane,5u);
                }
            }
            const Instruction program[]={{Op::Export,8,mask,ExportDoneBit,0x00020100u},
                                         {Op::Halt}};
            assert(group.Run(program,8)==Status::Halted);
            const auto packed=Gpu::PackWorkgroup(65,group,Status::Halted);
            for(Word lane:{0u,31u,32u,63u,64u}) {
                for(Word sample=0;sample<4;++sample) {
                    const auto shader=R::ReadFragmentColor(packed,65,lane,layout,sample);
                    if((layout.stencil_test_ref||layout.stencil_op_ref)&&reference>255) {
                        assert(!shader);
                        continue;
                    }
                    assert(shader);
                    assert(shader->depth.has_value()==layout.depth);
                    if(layout.depth)assert(*shader->depth==0.5f);
                    assert(shader->stencil_test_ref.has_value()==layout.stencil_test_ref);
                    assert(shader->stencil_op_ref.has_value()==layout.stencil_op_ref);
                    if(layout.stencil_test_ref)assert(*shader->stencil_test_ref==reference);
                    if(layout.stencil_op_ref)assert(*shader->stencil_op_ref==reference);
                    assert(shader->sample_enabled==(!layout.sample_mask||!(sample&1u)));
                }
            }
        }
    }
    for(bool stored:{false,true}) {
        F::MergerState merger;
        merger.depth_format=F::DepthFormat::Float32;
        merger.depth_test=merger.depth_write=true;
        merger.depth_compare=F::Compare::Always;
        merger.depth_bounds=true;
        merger.depth_bounds_stored=stored;
        merger.min_depth=0.375f;
        merger.max_depth=0.625f;
        merger.stencil_test=true;
        merger.front.compare=F::Compare::Equal;
        merger.front.test_ref=4;
        merger.front.op_ref=5;
        merger.front.fail=F::StencilOp::Zero;
        merger.front.depth_fail=F::StencilOp::ReplaceOp;
        merger.front.pass=F::StencilOp::ReplaceTest;
        merger.targets[0].format=F::ColorFormat::Unorm8;
        for(Word old_depth:{quarter,half,three_quarters}) {
            for(Word exported_depth:{quarter,half,three_quarters}) {
                F::SampleState sample;
                sample.depth=old_depth;
                sample.stencil=7;
                F::ShaderResult shader;
                shader.depth=std::bit_cast<float>(exported_depth);
                shader.stencil_test_ref=7;
                shader.stencil_op_ref=23;
                shader.colors[0]={1.f,0.f,0.f,1.f};
                shader.written[0]=15;
                const F::SampleInput input{0.5f,true,true};
                const bool pass=(stored?old_depth:exported_depth)==half;
                const auto result=F::Finish(merger,input,F::Admit(merger,input,sample),shader,sample);
                assert(result.status==F::MergeStatus::Success&&result.query_pass==pass);
                assert(sample.depth==(pass?exported_depth:old_depth));
                assert(sample.stencil==(pass?7:23));
                assert((sample.colors[0]==(pass?F::RawColor{255,0,0,255}:F::RawColor{})));
            }
        }
    }
}

static void CheckDrawResourceAccesses() {
    // Different contexts may share immutable ranges, but never share an
    // independently snapshotted write. Adjacent byte ranges are distinct.
    R::DrawResourceAccesses access;
    assert(access.Register(0, 0x1000, 64, false));
    assert(access.Register(1, 0x1010, 16, false));
    assert(access.Register(0, 0x1040, 16, true));
    assert(!access.Register(1, 0x103f, 2, false));
    assert(!access.Register(1, 0x1000, 4, true));
    assert(!access.Register(2, 0x1040, 16, true));
    assert(access.Register(1, 0x1050, 16, true));
    assert(access.Register(0, 0x1044, 4, true));
    assert(!access.Register(2, 0x105f, 2, false));
    assert(access.Register(2, 0x1060, 4, false));
    assert(!access.Register(2, 0x2000, 0, false));
    assert(!access.Register(2, std::numeric_limits<std::uint64_t>::max() - 1, 2, false));
    // Failed registrations leave the ledger unchanged.
    assert(access.Register(0, 0x1000, 4, true));
    assert(!access.Register(1, 0x1000, 4, false));
    R::DrawResourceAccesses inverse;
    assert(inverse.Register(2, 0x3000, 32, true));
    assert(!inverse.Register(0, 0x3004, 4, false));
    assert(inverse.Register(2, 0x3004, 4, false));
    assert(inverse.Register(0, 0x3020, 4, false));
}

static void CheckMutableScratchResources() {
    using K = ResourceKind;
    const std::array<Word,4> descriptor{0x1000, 0, 16, 0};
    std::array<Word,4> guest{11, 22, 33, 44};
    const Gpu::RawBinding binding{descriptor, 0, 4, 0, K::Buffer, false, true};
    R::ReadOnlyBufferSet parent{std::span{&binding,1}, guest, guest};
    assert(parent.Valid() && parent.MayWrite() && !parent.ParallelReadOnly());
    std::vector<Gpu::RawBinding> bindings{binding};
    std::vector<Word> scratch(guest.begin(), guest.end());
    // A synthetic geometry output follows the guest prefix; it is returned
    // to the geometry adapter, not uploaded to the emulated address space.
    const Gpu::RawBinding stream{{}, 4, 4, 4, K::GeometryStream};
    bindings.push_back(stream);
    scratch.insert(scratch.end(), {1, 2, 0, 0});
    auto view = parent.WithScratch(bindings, scratch);
    assert(view.Valid());
    assert(view.resource_updates.data() == scratch.data());
    std::vector<Word> actual(scratch);
    actual[1] = 99;
    actual[6] = 1;
    actual[7] = 123;
    std::array<Word,4> output{};
    auto malformed = actual;
    malformed[4] = 17;
    assert(!view.AcceptOutput(malformed, output));
    assert(guest[1] == 22 && scratch[1] == 22);
    assert(view.AcceptOutput(actual, output));
    assert(guest[1] == 22 && scratch[1] == 99);
    assert((output == std::array<Word,4>{1,2,1,123}));
    assert(parent.PublishScratch(scratch));
    assert((guest == std::array<Word,4>{11,99,33,44}));
    assert(!parent.PublishScratch(std::span{scratch}.first(3)));
    const Gpu::RawBinding readonly{descriptor, 0, 4, 0, K::Buffer, false, false, true};
    const R::ReadOnlyBufferSet immutable{std::span{&readonly,1}, guest};
    auto changed = guest;
    changed[0] = 0;
    assert(!immutable.PublishScratch(changed));
    assert(immutable.PublishScratch(guest));
    assert(!immutable.WithScratch(bindings, scratch).Valid());
}

static void CheckVertexStorageEffects() {
    using K = ResourceKind;
    const std::array<Word,4> descriptor{0x1000, 0, 16, 0};
    std::array<Word,4> guest{10, 20, 30, 40};
    const Gpu::RawBinding write{descriptor, 0, 4, 0, K::Buffer, false, true};
    const Gpu::RawBinding readonly{descriptor, 0, 4, 0, K::Buffer, false, false, true};
    const Instruction code[] = {
        {Op::VImm, 4, 0, 0, 1},
        {Op::BufferAtomic32, 4, 0, 0,
         BufferAddress::NoVector | (static_cast<Word>(AtomicFunction::Add) << 13)},
        {Op::VImm, 5, 0, 0, 0},
        {Op::VImm, 6, 0, 0, 0},
        {Op::VImm, 7, 0, 0, 0},
        {Op::VImm, 8, 0, 0, std::bit_cast<Word>(1.f)},
        {Op::Export, 12, 15, 1, 0x08070605},
        {Op::Halt}
    };
    R::TriangleDrawPlan plan;
    // Two complete Wave64 invocations and one partial wave. All update the
    // same private counter; serial execution must observe the prior wave.
    for (Word i = 0; i < 129; ++i)
        plan.vertices.push_back({{}, i, 0});
    R::VertexStage stage{code, descriptor, {}, 0, 0, 0,
                         {std::span{&write,1}, guest, guest}};
    R::CpuDrawBackend backend;
    assert(!R::ReplayShaderAdmissible(code, false, {}, true));
    assert(R::ReplayShaderAdmissible(code, false, {}, true, R::LocalMemoryAccess::None,
                                     false, false, true));
    assert(R::ReadOnlyBuffersAdmissible(code, stage.resources));
    const auto success = R::EvaluateVertexStage(plan, stage, backend);
    assert(success.status == R::DrawStatus::Success);
    assert(success.waves == 3 && success.outputs.size() == 129);
    assert((guest == std::array<Word,4>{139,20,30,40}));
    stage.resources = {std::span{&readonly,1}, guest};
    assert(!R::ReadOnlyBuffersAdmissible(code, stage.resources));
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::UnsupportedStage);
    stage.resources = {std::span{&write,1}, guest};
    assert(!stage.resources.Valid());
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::UnsupportedStage);
    assert((guest == std::array<Word,4>{139,20,30,40}));
}

static void CheckGwsPartitionLeases() {
    GwsPartitionAllocator pool({8, 8});
    assert(pool.Valid() && pool.Remaining() == 8);
    assert(!pool.Reserve({7, 1}) && !pool.Reserve({15, 2}));
    assert(!pool.Allocate(0) && !pool.Allocate(9));
    auto a = pool.Reserve({10, 2});
    auto b = pool.Allocate(2);
    assert(a && b && a->Partition().base == 10 && b->Partition().base == 8);
    assert(pool.Remaining() == 4 && !pool.Reserve({9, 2}));
    auto c = pool.Reserve({13, 1});
    assert(c && pool.Remaining() == 3 && !pool.Allocate(3));
    auto moved = std::move(*a);
    assert(moved && !static_cast<bool>(*a));
    a.reset(); // moved-from lease cannot release the live range
    assert(!pool.Reserve({10, 2}));
    moved.Reset();
    auto reused = pool.Reserve({10, 2});
    assert(reused && pool.Remaining() == 3);
    c.reset();
    auto tail = pool.Allocate(4);
    assert(tail && tail->Partition().base == 12 && pool.Remaining() == 0);
    b.reset();
    reused.reset();
    tail.reset();
    assert(pool.Remaining() == 8);

    GwsPartitionAllocator full;
    auto entire = full.Allocate(GwsMaxResources);
    assert(entire && full.Remaining() == 0 && !full.Allocate(1));
    entire.reset();
    assert(full.Remaining() == GwsMaxResources);
    GwsPartitionAllocator invalid({63, 2});
    assert(!invalid.Valid() && !invalid.Allocate(1));
}

static void CheckCertifiedDrawTransaction() {
    using Kind = ResourceKind;
    const std::array<Word, 4> descriptor{0x1000, 0, 16, 0};
    const Gpu::RawBinding writer{descriptor, 0, 4, 0, Kind::Buffer, false, true};
    const Gpu::RawBinding reader{descriptor, 0, 4, 4, Kind::Buffer, false, false, true};
    std::array<Word, 4> words{10, 20, 30, 40}, other = words;
    std::array<Word, 2> gds{8, 9};
    const auto initial = words;
    const auto initial_gds = gds;
    const Word lanes[] = {64};
    const R::SynchronizedStageContract contract{{0, 1}, lanes, gds};
    const R::ReadOnlyBufferSet writable{std::span{&writer, 1}, words, words};
    const R::ReadOnlyBufferSet readonly{std::span{&reader, 1}, words};
    const R::ReadOnlyBufferSet stale{std::span{&reader, 1}, other};
    {
        R::CertifiedDrawTransaction transaction;
        assert(transaction.Register(writable, &contract));
        assert(transaction.Register(readonly, nullptr));
        assert(!transaction.Register(stale, nullptr));
        words[0] = 101;
        gds[1] = 102;
        // A nested successful stage is still covered by the outer draw.
        {
            R::CertifiedDrawTransaction stage;
            assert(stage.Register(writable, &contract));
            words[1] = 201;
            gds[0] = 202;
            stage.Commit();
        }
        assert(words[1] == 201 && gds[0] == 202);
    }
    assert(words == initial && gds == initial_gds);
    {
        R::CertifiedDrawTransaction transaction;
        assert(transaction.Register(readonly, nullptr));
        assert(transaction.Register(writable, &contract));
        assert(transaction.Register(writable, &contract));
        words[2] = 301;
        gds[0] = 302;
        transaction.Commit();
    }
    assert(words[2] == 301 && gds[0] == 302);
    {
        R::CertifiedDrawTransaction transaction;
        auto aliased = contract;
        aliased.gds = std::span{words}.first(2);
        assert(!transaction.Register(writable, &aliased));
    }
    {
        R::CertifiedDrawTransaction transaction;
        assert(transaction.Register(writable, &contract));
        auto overlapping = contract;
        overlapping.gds = std::span{gds}.subspan(1);
        assert(!transaction.Register({}, &overlapping));
    }
}

static void CheckCertifiedVertexSynchronization() {
    using Batch = R::DrawSynchronizedBatch;
    const std::array<Word, 4> descriptor{0x1000, 0, 16, 0};
    std::array<Word, 4> guest{10, 20, 30, 40};
    const Gpu::RawBinding binding{descriptor, 0, 4, 0, ResourceKind::Buffer, false, true};
    // The first logical wave initializes the GWS counter and produces
    // a value. The second wave follows the same program but skips the
    // initialization and store, then both rendezvous before exporting.
    const Instruction code[] = {
        {Op::SpecialMove, 132, 0, 0, 0},
        {Op::VImm, 4, 0, 0, 0},
        {Op::VImm, 5, 0, 0, 1},
        {Op::VCmpEq, 0, 0, 4},
        {Op::BranchVccZero, 0, 0, 0, 8},
        {Op::Gws, 0, 5, 0, GwsControl(GwsFunction::Init, 0)},
        {Op::VImm, 6, 0, 0, 71},
        {Op::BufferWrite32, 6, 0, 0, BufferAddress::NoVector},
        {Op::Gws, 0, 5, 0, GwsControl(GwsFunction::Barrier, 0, true)},
        {Op::BufferRead32, 6, 0, 0, BufferAddress::NoVector},
        {Op::VImm, 7, 0, 0, 0},
        {Op::VImm, 8, 0, 0, 0},
        {Op::VImm, 9, 0, 0, std::bit_cast<Word>(1.f)},
        {Op::Export, 12, 15, 1, 0x09080706u},
        {Op::Halt},
    };
    R::TriangleDrawPlan plan;
    for (Word i = 0; i < 128; ++i)
        plan.vertices.push_back({{}, i, 0});
    const Word lanes[] = {64, 64};
    const Batch::MemoryFence fences[] = {
        {0, 8, Batch::FenceKind::Dispatch}, {1, 8, Batch::FenceKind::Dispatch}};
    const R::SynchronizedVertexContract contract{{0, 1}, lanes, {}, fences, 8};
    R::VertexStage stage{code, descriptor, {}, 0, 0, 0,
                         {std::span{&binding, 1}, guest, guest}};
    R::CpuDrawBackend backend;
    const auto initial = guest;
    // Ordinary draw replay must not guess the allocation contract.
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::UnsupportedStage);
    stage.synchronized = &contract;
    auto result = R::EvaluateVertexStage(plan, stage, backend);
    assert(result.status == R::DrawStatus::Success && result.waves == 2 &&
           result.outputs.size() == 128 && guest[0] == 71);
    for (const auto& out : result.outputs)
        assert(out.position[0] == 71);
    guest = initial;
    GwsPartitionAllocator pool({0, 2});
    auto allocated = contract;
    allocated.allocator = &pool;
    stage.synchronized = &allocated;
    {
        auto busy = pool.Reserve({0, 1});
        assert(busy);
        const auto rejected = R::EvaluateVertexStage(plan, stage, backend);
        assert(rejected.status == R::DrawStatus::ShaderFailed && guest == initial);
    }
    assert(pool.Remaining() == 2);
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::Success);
    assert(pool.Remaining() == 2 && guest[0] == 71);
    guest = initial;
    stage.synchronized = &contract;
    // The vertex stage succeeds and publishes privately, but the late
    // fragment validation fails. The complete draw must undo its VMEM.
    const Instruction fs_code[] = {{Op::Halt}};
    const R::FragmentStage fs{fs_code};
    const R::DrawRasterState invalid_raster{};
    const Shader::Fragment::MergerState merger{};
    std::span<Shader::Fragment::SampleState> framebuffer;
    const auto rejected = R::ExecuteTriangleDraw(plan, stage, fs, invalid_raster, merger,
                                                  framebuffer, backend);
    assert(rejected.status != R::DrawStatus::Success && guest == initial);
    auto invalid = contract;
    invalid.wave_lanes = std::span{lanes}.first(1);
    stage.synchronized = &invalid;
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::InvalidInput);
    assert(guest == initial);
    invalid = contract;
    invalid.fences = {};
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::ShaderFailed);
    assert(guest == initial);
    auto incomplete = std::to_array(code);
    incomplete[13].a = 7;
    stage.code = incomplete;
    stage.synchronized = &contract;
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::ShaderFailed);
    assert(guest == initial);
}

static void CheckSharedBufferWritePermissions() {
    using K = ResourceKind;
    const std::array<Word,4> a{0x1000,0,16,0};
    const std::array<Word,4> b{0x1008,0,16,0};
    const std::array<Word,4> c{0x1010,0,8,0};
    std::array<Word,6> initial{1,2,3,4,5,6};
    auto storage = initial;
    std::array<Gpu::RawBinding,3> bindings{{
        {a,0,4,0,K::Buffer,false,true},
        {b,2,4,4,K::Buffer,false,false,true},
        {c,4,2,8,K::Buffer,false,false,true}
    }};
    R::ReadOnlyBufferSet view{bindings,storage,storage};
    assert(view.Valid() && !view.ParallelReadOnly());
    auto actual = initial;
    actual[2] = 100;
    actual[3] = 200;
    assert(view.AcceptOutput(actual));
    assert(storage == actual);
    auto invalid = actual;
    invalid[4] = 300; // belongs only to the read-only aliases
    assert(!view.AcceptOutput(invalid));
    assert(storage == actual);
    // A failed prefix publication is also transactional.
    assert(!view.PublishScratch(invalid));
    assert(storage == actual);
    // A later wave sees the modified shared word through its read-only SHARP.
    const Instruction code[] = {
        {Op::BufferRead32,4,0,4,BufferAddress::NoVector},
        {Op::Halt}
    };
    WorkgroupState group(1,0);
    for (Word i = 0; i < 4; ++i)
        group.Waves()[0].SetScalar(i+4,b[i]);
    R::CpuDrawBackend backend;
    const auto packed = backend.Execute(group,code,16,view);
    assert(packed && group.Waves()[0].vgpr[4][0] == 100);
    const Instruction store[] = {
        {Op::VImm,4,0,0,999},
        {Op::BufferWrite32,4,0,4,BufferAddress::NoVector},
        {Op::Halt}
    };
    assert(!R::ReadOnlyBuffersAdmissible(store,view));
    WorkgroupState denied(1,0);
    for (Word i = 0; i < 4; ++i)
        denied.Waves()[0].SetScalar(i+4,b[i]);
    assert(!backend.Execute(denied,store,16,view));
    assert(storage == actual);
    // Incorrect guest address mapping must not be accepted just because the
    // descriptor shares an offset in private storage.
    bindings[1].descriptor[0] += 4;
    assert(!view.AcceptOutput(actual));
    bindings[1].descriptor = b;
    bindings[1].read_only = false;
    assert(!view.AcceptOutput(actual));
    bindings[1].read_only = true;
    bindings[1].scalar_readable = true;
    assert(!view.AcceptOutput(actual));
    bindings[1].scalar_readable = false;
    assert(view.AcceptOutput(actual));
    // Disjoint update buffers cannot impersonate the original storage.
    auto unrelated = storage;
    R::ReadOnlyBufferSet invalid_target{bindings,storage,unrelated};
    assert(!invalid_target.Valid());
}

static void CheckImageAliasPublication() {
    using K = ResourceKind;
    std::array<Word,6> storage{1,1,11,22,33,44};
    const auto before = storage;
    std::array<Gpu::RawBinding,4> bindings{{
        {{1,2,3,4},0,6,0,K::ImageWriteLow},
        {{5,6,7,8},0,6,4,K::ImageWriteHigh},
        {{1,2,3,4},0,6,8,K::ImageLow},
        {{5,6,7,8},0,6,12,K::ImageHigh}
    }};
    R::ReadOnlyBufferSet view{bindings,storage,storage};
    assert(view.Valid());
    auto actual = storage;
    actual[2] = 55;
    auto invalid = actual;
    invalid[0] = 2;
    assert(!view.AcceptOutput(invalid));
    assert(storage == before);
    bindings[3].descriptor[3] ^= 1;
    assert(!view.AcceptOutput(actual));
    assert(storage == before);
    bindings[3].descriptor[3] ^= 1;
    assert(view.AcceptOutput(actual));
    assert(storage == actual);
}

static void CheckRecordSnapshotIdentity() {
    ResourcePrologue a{}, b{};
    assert(a.CaptureBuffer({0,{0x1000,0,16,0},true}));
    assert(a.CaptureBuffer({4,{0x2000,0,16,0},false}));
    assert(a.CaptureImage({8,{1,2,3,4,5,6,7,8},true,true},true));
    a.memory = {{0x3000,{1,2,3,4}}};
    b=a;
    std::ranges::reverse(b.buffers);
    b.sgpr[100]=42;
    b.defined[100]=true;
    b.reached_end=true;
    assert(a.SameResourceSnapshot(b));
    b.buffers[0].written=true;
    assert(!a.SameResourceSnapshot(b));
    b=a;
    b.buffers[0].descriptor[0]+=16;
    assert(!a.SameResourceSnapshot(b));
    b=a;
    b.images[0].atomic=false;
    assert(!a.SameResourceSnapshot(b));
    b=a;
    b.images[0].written=false;
    assert(!a.SameResourceSnapshot(b));
    b=a;
    b.images[0].descriptor[6]++;
    assert(!a.SameResourceSnapshot(b));
    b=a;
    b.memory[0].words[2]++;
    assert(!a.SameResourceSnapshot(b));
    b=a;
    b.memory[0].address+=4;
    assert(!a.SameResourceSnapshot(b));
    b=a;
    assert(b.CaptureBuffer({12,{0x4000,0,16,0},false}));
    assert(!a.SameResourceSnapshot(b));
    ResourcePrologue empty{};
    assert(empty.SameResourceSnapshot(ResourcePrologue{}));
    assert(!empty.SameResourceSnapshot(a));
}

static void CheckCrossStageAccessDomains() {
    using K=R::DrawAccessKind;
    R::DrawResourceAccesses accesses;
    assert(accesses.Register(0,0x1000,64,true,K::LinearBuffer));
    assert(accesses.Register(1,0x1020,64,false,K::LinearBuffer));
    assert(accesses.Register(2,0x1040,64,true,K::LinearBuffer));
    assert(!accesses.Register(3,0x1002,4,false,K::LinearBuffer));
    assert(!accesses.Register(3,0x1000,3,false,K::LinearBuffer));
    assert(!accesses.Register(3,0x1010,4,false));
    assert(!accesses.Register(0,0x1010,4,false));
    assert(!accesses.Register(1,0x1020,16,true,K::ExactImage,1));
    assert(accesses.Register(1,0x2000,64,false,K::ExactImage,7));
    assert(accesses.Register(2,0x2000,64,true,K::ExactImage,7));
    assert(!accesses.Register(3,0x2000,64,true,K::ExactImage,8));
    assert(!accesses.Register(2,0x2000,64,true,K::ExactImage,8));
    assert(!accesses.Register(3,0x2000,32,false,K::ExactImage,7));
    assert(!accesses.Register(3,0x2000,64,false,K::LinearBuffer));
    assert(!accesses.Register(3,0x2000,64,false,K::ExactImage));
    assert(!accesses.Register(3,0x3000,64,false,K::LinearBuffer,7));
    assert(accesses.Register(4,0x2040,64,true,K::ExactImage,9));
}

static void CheckCrossStageImageSubresources() {
    using K = R::DrawAccessKind;
    using View = R::DrawResourceAccesses::ImageView;
    constexpr std::uint64_t address = 0x8000, bytes = 0x4000;
    const View first{1, 4, 8, {0, 4, 0, 3}};
    const View second{1, 4, 8, {0, 4, 3, 5}};
    const View overlap{1, 4, 8, {0, 4, 2, 2}};
    const View other_backing{2, 4, 8, {0, 4, 3, 5}};
    const View wrong_extent{1, 4, 9, {0, 4, 3, 5}};
    const View invalid{1, 4, 8, {0, 4, 7, 2}};

    for (bool reverse : {false, true}) {
        for (bool read_only : {false, true}) {
            R::DrawResourceAccesses accesses;
            if (reverse) {
                assert(accesses.Register(2, address, bytes, !read_only, K::ExactImage, 2, second));
                assert(accesses.Register(0, address, bytes, true, K::ExactImage, 1, first));
            } else {
                assert(accesses.Register(0, address, bytes, true, K::ExactImage, 1, first));
                assert(accesses.Register(2, address, bytes, !read_only, K::ExactImage, 2, second));
            }
            // The same raw snapshot may be shared across stages.
            assert(accesses.Register(3, address, bytes, false, K::ExactImage, 1, first));
            assert(accesses.Register(3, address, bytes, true, K::ExactImage, 1, first));
            // A different descriptor must not observe stale mutable texels.
            assert(!accesses.Register(4, address, bytes, false, K::ExactImage, 3, overlap));
            assert(!accesses.Register(4, address, bytes, true, K::ExactImage, 3, overlap));
            assert(!accesses.Register(4, address, bytes, false, K::ExactImage, 3, other_backing));
            assert(!accesses.Register(4, address, bytes, false, K::ExactImage, 3, wrong_extent));
            assert(!accesses.Register(4, address, bytes, false, K::ExactImage, 3, invalid));
            assert(!accesses.Register(4, address, bytes, false, K::ExactImage, 1, second));
            assert(!accesses.Register(4, address, bytes, false, K::ExactImage, 1));
            assert(!accesses.Register(4, address + 4, bytes, false, K::ExactImage, 1, first));
            assert(!accesses.Register(4, address + 4, bytes, false, K::ExactImage, 3, second));
            assert(!accesses.Register(4, address, bytes, false, K::LinearBuffer));
            assert(!accesses.Register(4, address, bytes, false, K::Isolated));
            assert(!accesses.Register(4, address, bytes, false, K::Isolated, 0, first));
            // Failed registrations cannot poison a later valid registration.
            assert(accesses.Register(4, address, bytes, false, K::ExactImage, 2, second));
        }
    }
    // Independent overlapping read-only views remain admissible, but no
    // later writer can use a separate copy of their common subresources.
    R::DrawResourceAccesses immutable;
    assert(immutable.Register(0, address, bytes, false, K::ExactImage, 1, first));
    assert(immutable.Register(1, address, bytes, false, K::ExactImage, 2, overlap));
    assert(!immutable.Register(0, address, bytes, true, K::ExactImage, 1, first));
    assert(!immutable.Register(1, address, bytes, true, K::ExactImage, 2, overlap));
    const View adjacent{3, 1, 1, {0, 1, 0, 1}};
    assert(immutable.Register(2, address + bytes, bytes, true, K::ExactImage, 3, adjacent));

    // Physical mip separation is equally valid when the complete backing
    // and the layer interval match.
    R::DrawResourceAccesses mips;
    const View top{4, 4, 8, {0, 2, 0, 8}};
    const View bottom{4, 4, 8, {2, 2, 0, 8}};
    assert(mips.Register(0, address, bytes, true, K::ExactImage, 1, top));
    assert(mips.Register(1, address, bytes, true, K::ExactImage, 2, bottom));
    assert(!mips.Register(2, address, bytes, false, K::ExactImage, 3,
                          View{4, 4, 8, {1, 2, 0, 8}}));
}

static void CheckOverlappingImagePublication() {
    using K = ResourceKind;
    using A = R::DrawAccessKind;
    using View = R::DrawResourceAccesses::ImageView;
    using Layout = ImageSnapshotLayout;
    constexpr std::uint64_t base = 0x4000, bytes = 0x8000;
    const View full{1, 4, 6, {0, 4, 0, 4}, true};
    const View part{1, 4, 6, {1, 3, 2, 4}, true};
    const View disjoint{1, 4, 6, {0, 4, 4, 2}, true};
    for (bool reverse : {false, true}) {
        R::DrawResourceAccesses access;
        const auto a = [&] { return access.Register(0, base, bytes, true, A::ExactImage, 1, full); };
        const auto b = [&] { return access.Register(1, base, bytes, true, A::ExactImage, 2, part); };
        if (reverse) {
            assert(b() && a());
        } else {
            assert(a() && b());
        }
        // Both instruction-level and cross-stage raw aliases are now admitted.
        assert(access.Register(0, base, bytes, false, A::ExactImage, 2, part));
        auto sampled = part;
        sampled.coherent_raw = false;
        assert(!access.Register(2, base, bytes, false, A::ExactImage, 3, sampled));
        assert(access.Register(2, base, bytes, false, A::ExactImage, 4, disjoint));
    }
    for (bool one_d : {false, true}) {
        const auto kind = one_d ? Layout::Kind::Array1D : Layout::Kind::Array2D;
        const auto make = [&](const View& view) {
            const auto& r = view.range;
            auto layout = Layout::Create(8u >> r.base_mip,
                one_d ? 1u : std::max(1u, 4u >> r.base_mip), r.layer_count, kind, r.mip_count);
            assert(layout);
            std::vector<Word> pixels(layout->words);
            const auto header = layout->Header();
            std::ranges::copy(header, pixels.begin());
            for (Word m=0; m<layout->levels; ++m)
                for (Word l=0; l<layout->slices; ++l)
                    for (Word y=0; y<layout->Height(m); ++y)
                        for (Word x=0; x<layout->Width(m); ++x) {
                            const Word at=*layout->Texel(m,x,y,l);
                            for (Word c=0;c<4;++c)
                                pixels[at+c] = 100000u*(m+r.base_mip) +
                                    10000u*(l+r.base_layer)+1000u*y+10u*x+c;
                        }
            return pixels;
        };
        auto a=make(full), b=make(part), c=make(disjoint), alias=make(part);
        const auto original_a=a, original_b=b, original_c=c;
        const auto bindings = [](Word id, Word count, bool writable) {
            return std::array<Gpu::RawBinding,2>{{
                {{id,2,3,4},0,count,0,writable?K::ImageWriteLow:K::ImageLow},
                {{5,6,7,8},0,count,4,writable?K::ImageWriteHigh:K::ImageHigh}
            }};
        };
        const auto ab=bindings(1,Word(a.size()),true), bb=bindings(2,Word(b.size()),true);
        const auto cb=bindings(3,Word(c.size()),false), rb=bindings(2,Word(alias.size()),false);
        const auto ak=R::DrawExactCoherence::Image(ab[0],ab[1]);
        const auto bk=R::DrawExactCoherence::Image(bb[0],bb[1]);
        const auto ck=R::DrawExactCoherence::Image(cb[0],cb[1]);
        R::DrawExactCoherence domain;
        assert(domain.Register(ak,a,true,4,full));
        auto corrupt=b; corrupt[4]++;
        assert(!domain.Register(bk,corrupt,true,4,part));
        auto converted=b; converted[0]|=Layout::FixedBorder;
        assert(!domain.Register(bk,converted,true,4,part));
        assert(domain.Register(bk,b,true,4,part));
        assert(domain.Register(bk,alias,false,4,part));
        assert(domain.Register(ck,c,false,4,disjoint));
        domain.Seal();
        assert(!domain.Register(ck,c,false,4,disjoint));
        assert(!domain.CanPublish(ck,c,4));
        assert(domain.HasWritableImageAlias(ak, a));
        assert(domain.HasWritableImageAlias(bk, alias));
        assert(domain.HasWritableImageAlias(ck, c)); // part overlaps layer 4
        R::ReadOnlyBufferSet av{ab,a,a,0,nullptr,&domain};
        R::ReadOnlyBufferSet bv{bb,b,b,1,nullptr,&domain};
        auto output=a;
        for (Word k=4;k<output.size();++k) output[k]^=0xdead0000u;
        auto malformed=output; malformed[0]^=1u;
        assert(!av.AcceptOutput(malformed));
        assert(a==original_a && b==original_b && c==original_c && alias==original_b);
        assert(av.AcceptOutput(output));
        assert(a==output && b==alias && c==original_c);
        const auto af=FlatImageSnapshot::Describe(full.range,full.mips,full.layers,a);
        const auto bf=FlatImageSnapshot::Describe(part.range,part.mips,part.layers,b);
        const auto cf=FlatImageSnapshot::Describe(disjoint.range,disjoint.mips,disjoint.layers,c);
        assert(af && bf && cf);
        assert(af->VisitOverlap(*bf,[&](auto lhs,auto rhs){
            return std::ranges::equal(std::span{a}.subspan(lhs.first,lhs.count),
                                      std::span{b}.subspan(rhs.first,rhs.count));
        }));
        auto next_b=b;
        for (Word k=4;k<next_b.size();++k) next_b[k]^=0xbeef0000u;
        auto expected_a=a, expected_c=c;
        const auto propagate = [&](const auto& target, auto& destination) {
            return bf->VisitOverlap(target,[&](auto lhs,auto rhs){
                std::ranges::copy(std::span{next_b}.subspan(lhs.first,lhs.count),
                                  destination.begin()+rhs.first);
                return true;
            });
        };
        assert(propagate(*af,expected_a) && propagate(*cf,expected_c));
        assert(bv.AcceptOutput(next_b));
        assert(a==expected_a && c==expected_c && b==next_b && alias==next_b);
        assert(std::ranges::equal(std::span{a}.first(4),std::span{original_a}.first(4)));
        assert(std::ranges::equal(std::span{b}.first(4),std::span{original_b}.first(4)));
        assert(std::ranges::equal(std::span{c}.first(4),std::span{original_c}.first(4)));
    }
}

static void CheckImageOrderingTrace() {
    using K = ResourceKind;
    using View = R::DrawResourceAccesses::ImageView;
    using Layout = ImageSnapshotLayout;
    const View full{1, 3, 4, {0, 3, 0, 3}, true};
    const View part{1, 3, 4, {1, 2, 1, 3}, true};
    const View separate{1, 3, 4, {0, 3, 3, 1}, true};
    const auto make = [](const View& view) {
        const auto& r = view.range;
        const auto layout = Layout::Create(4u >> r.base_mip, 4u >> r.base_mip,
                                          r.layer_count, Layout::Kind::Array2D, r.mip_count);
        assert(layout);
        std::vector<Word> pixels(layout->words + DrawTraceWords);
        const auto header = layout->Header();
        std::ranges::copy(header, pixels.begin());
        return std::pair{*layout, std::move(pixels)};
    };
    const auto make_bindings = [](Word id, Word count, bool write) {
        return std::array<Gpu::RawBinding, 3>{{
            {{id, 2, 3, 4}, 0, count, 0, write ? K::ImageWriteLow : K::ImageLow},
            {{5, 6, 7, 8}, 0, count, 4, write ? K::ImageWriteHigh : K::ImageHigh},
            {{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true},
        }};
    };
    const auto record = [](std::span<Word> trace, Word offset, bool writes) {
        trace[0] = 1;
        trace[1] = 0;
        trace[2] = DrawTraceImageTag;
        trace[3] = offset;
        trace[4] = writes ? DrawTraceExclusive : DrawTraceRead;
    };
    for (bool initial_write : {false, true}) {
        auto [al, a] = make(full);
        auto [bl, b] = make(part);
        auto [cl, c] = make(separate);
        const auto ab = make_bindings(1, al.words, true);
        const auto bb = make_bindings(2, bl.words, true);
        const auto cb = make_bindings(3, cl.words, false);
        R::DrawExactCoherence domain;
        assert(domain.Register(R::DrawExactCoherence::Image(ab[0], ab[1]),
                               std::span{a}.first(al.words), true, 4, full));
        assert(domain.Register(R::DrawExactCoherence::Image(bb[0], bb[1]),
                               std::span{b}.first(bl.words), true, 4, part));
        assert(domain.Register(R::DrawExactCoherence::Image(cb[0], cb[1]),
                               std::span{c}.first(cl.words), false, 4, separate));
        domain.Seal();
        R::ReadOnlyBufferSet av{ab, a, a, {}, nullptr, &domain};
        R::ReadOnlyBufferSet bv{bb, b, b, {}, nullptr, &domain};
        R::ReadOnlyBufferSet cv{cb, c, c, {}, nullptr, &domain};
        const Word aa = *al.Texel(1, 0, 0, 1);
        const Word ba = *bl.Texel(0, 0, 0, 0);
        auto output = a;
        if (initial_write) output[aa] = 123;
        record(std::span{output}.subspan(al.words), aa, initial_write);
        assert(av.AcceptOutput(output));
        assert(a[al.words] == 0 && b[ba] == (initial_write ? 123u : 0u));
        const auto before_a = a, before_b = b;
        auto peer = b;
        peer[ba] = 456;
        record(std::span{peer}.subspan(bl.words), ba, true);
        assert(!bv.AcceptOutput(peer));
        assert(a == before_a && b == before_b);
        peer = b;
        record(std::span{peer}.subspan(bl.words), DrawTraceWholeImage, false);
        assert(bv.AcceptOutput(peer) == !initial_write);
        auto nonoverlap = c;
        record(std::span{nonoverlap}.subspan(cl.words), DrawTraceWholeImage, false);
        assert(cv.AcceptOutput(nonoverlap));
        if (initial_write) {
            // A distinct texel in the same physical mip/layer is writable.
            const Word next = *bl.Texel(0, 1, 0, 0);
            peer = b;
            peer[next] = 999;
            record(std::span{peer}.subspan(bl.words), next, true);
            assert(bv.AcceptOutput(peer));
            assert(a[*al.Texel(1, 1, 0, 1)] == 999);
        }
        auto invalid = b;
        record(std::span{invalid}.subspan(bl.words), 0, true);
        assert(!bv.AcceptOutput(invalid));
    }
}

static void CheckImmutableTracePolicy() {
    using K = ResourceKind;
    constexpr Word count = 16;
    std::vector<Word> storage(count + DrawTraceWords);
    auto policy = std::span{storage}.subspan(count);
    assert(SetDrawTraceSkipRead(policy, 0));
    assert(SetDrawTraceSkipRead(policy, 127));
    assert(!SetDrawTraceSkipRead(policy, 128));
    assert(DrawTraceSkipRead(policy, 0) && DrawTraceSkipRead(policy, 127));
    assert(!DrawTraceSkipRead(policy, 1));
    const std::array<Gpu::RawBinding, 2> bindings{{
        {{0x1000, 0, count * 4, 0}, 0, count, 0, K::Buffer, false, false, true},
        {{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true},
    }};
    R::DrawBufferCoherence domain;
    assert(domain.Register(0x1000, std::span{storage}.first(count), false));
    domain.Seal();
    R::ReadOnlyBufferSet view{bindings, storage, storage, {}, &domain};
    const auto initial = storage;
    auto malformed = storage;
    malformed[count + DrawTracePayloadWords] ^= 1;
    assert(!view.AcceptOutput(malformed));
    assert(storage == initial);
    auto output = storage;
    output[count] = 1;
    output[count + 1] = 0x1000;
    output[count + 3] = 4;
    output[count + 4] = DrawTraceRead;
    assert(view.AcceptOutput(output));
    assert(storage == initial); // records cleared, policy preserved
    auto scratch = storage;
    const auto scratch_view = view.WithScratch(bindings, scratch);
    assert(!scratch_view.AcceptOutput(malformed));
    assert(view.PublishScratch(scratch));
    assert(storage == initial);
}

static void CheckImageAtomicReductionTrace() {
    using K = ResourceKind;
    using View = R::DrawResourceAccesses::ImageView;
    constexpr Word count = 18;
    constexpr Word r32u = (4u << 20) | (4u << 26);
    constexpr Word r32s = (4u << 20) | (5u << 26);
    constexpr Word rgba8u = (10u << 20) | (4u << 26);
    const Word add = DrawImageAtomicAccess(AtomicFunction::Add, false, r32u, 4);
    assert(add > DrawTraceExclusive);
    assert(add == DrawImageAtomicAccess(AtomicFunction::Sub, false, r32s, 4));
    assert(DrawImageAtomicAccess(AtomicFunction::Add, true, r32u, 4) == DrawTraceExclusive);
    assert(DrawImageAtomicAccess(AtomicFunction::Swap, false, r32u, 4) == DrawTraceStore);
    assert(DrawImageAtomicAccess(AtomicFunction::Swap, true, r32u, 4) == DrawTraceExclusive);
    assert(DrawImageAtomicAccess(AtomicFunction::Swap, false, rgba8u, 4) == DrawTraceExclusive);
    assert(DrawImageAtomicAccess(AtomicFunction::Add, false, rgba8u, 4) == DrawTraceExclusive);
    assert(DrawImageAtomicAccess(AtomicFunction::Add, false, r32u, 5) == DrawTraceExclusive);
    for (bool raw_peer : {false, true}) {
        std::vector<Word> a(count + DrawTraceWords), b(count + DrawTraceWords);
        a[0] = a[1] = b[0] = b[1] = 2;
        const auto bind = [](Word format, Word selection) {
            return std::array<Gpu::RawBinding, 3>{{
                {{1, format, 3, selection}, 0, count, 0, K::ImageWriteLow},
                {{5, 6, 7, 8}, 0, count, 4, K::ImageWriteHigh},
                {{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true},
            }};
        };
        const auto ab = bind(r32u, 4);
        const auto bb = bind(raw_peer ? r32s : rgba8u, raw_peer ? 4u : 0xfacu);
        const View view{1, 1, 1, {0, 1, 0, 1}, true};
        const auto ak = R::DrawExactCoherence::Image(ab[0], ab[1]);
        const auto bk = R::DrawExactCoherence::Image(bb[0], bb[1]);
        // Raw R32 snapshots use canonical missing components; initialize
        // those to the same values used by the physical conversion.
        for (Word at = 2; at < count; at += 4) {
            a[at + 3] = 1;
            if (raw_peer) b[at + 3] = 1;
        }
        R::DrawExactCoherence domain;
        assert(domain.Register(ak, std::span{a}.first(count), true, 2, view));
        assert(domain.Register(bk, std::span{b}.first(count), true, 2, view));
        domain.Seal();
        const auto trace = [&](Word access) {
            std::vector<Word> words(DrawTraceWords);
            words[0] = 1;
            words[2] = DrawTraceImageTag;
            words[3] = 2;
            words[4] = access;
            return words;
        };
        const auto first = domain.PrepareImageTrace(trace(add), ab, a);
        assert(first);
        domain.CommitImageTrace(*first);
        // A packed alias of the same physical R32 texel must not
        // invalidate a reduction performed through the original view.
        const auto repeated = domain.PrepareImageTrace(trace(add), ab, a);
        assert(repeated);
        domain.CommitImageTrace(*repeated);
        // Only the certified source view may issue a reduction. Reads
        // and noncommuting writes still conflict through every alias.
        assert(bool(domain.PrepareImageTrace(trace(add), bb, b)) == raw_peer);
        assert(!domain.PrepareImageTrace(trace(DrawTraceRead), ab, a));
        assert(!domain.PrepareImageTrace(trace(DrawTraceExclusive), ab, a));
        assert(!domain.PrepareImageTrace(trace(DrawTraceExclusive), bb, b));
        assert(!domain.PrepareImageTrace(trace(DrawTraceRead), bb, b));
        const Word min = DrawImageAtomicAccess(AtomicFunction::MinU, false, r32u, 4);
        assert(!domain.PrepareImageTrace(trace(min), ab, a));

        // Exercise the common CPU/Vulkan output acceptance path as well
        // as the trace classifier. Each invocation consumes the last
        // committed snapshot and publishes to the peer in its own format.
        const R::ReadOnlyBufferSet writer{ab, a, a, {}, nullptr, &domain};
        const R::ReadOnlyBufferSet peer{bb, b, b, {}, nullptr, &domain};
        assert(writer.Valid() && peer.Valid());
        const auto transfer = CoherentImageTransfer::Describe(r32u, bb[0].descriptor[1]);
        assert(transfer);
        for (Word value : {0x01020304u, 0x02030405u}) {
            auto output = a;
            output[2] = value;
            std::ranges::copy(trace(add), output.begin() + count);
            assert(writer.AcceptOutput(output));
            assert(a[2] == value && a[count] == 0 && b[count] == 0);
            const auto converted = transfer->Texel(std::array<Word, 4>{value, 0, 0, 1});
            assert(converted);
            assert(std::ranges::equal(*converted, std::span{b}.subspan(2, 4)));
        }
        const auto saved_a = a, saved_b = b;
        auto rejected = b;
        const auto changed = transfer->Texel(std::array<Word, 4>{0x03040506u, 0, 0, 1});
        assert(changed);
        std::ranges::copy(*changed, rejected.begin() + 2);
        std::ranges::copy(trace(DrawTraceExclusive), rejected.begin() + count);
        assert(!peer.AcceptOutput(rejected));
        assert(a == saved_a && b == saved_b);
    }
}

static void CheckIdenticalImageStores() {
    using K = ResourceKind;
    using View = R::DrawResourceAccesses::ImageView;
    constexpr Word count = 2 + 4 * 4;
    constexpr Word r32 = (4u << 20) | (4u << 26);
    constexpr Word rgba8 = (10u << 20) | (4u << 26);
    const auto bind = [](Word format) {
        return std::array<Gpu::RawBinding, 3>{{
            {{0x100, format, 1u | (1u << 14), (9u << 28) | 0xfacu},
             0, count, 0, K::ImageWriteLow},
            {{0, 0, 0, 0}, 0, count, 4, K::ImageWriteHigh},
            {{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true},
        }};
    };
    const auto ab = bind(r32), bb = bind(rgba8);
    const auto ak = R::DrawExactCoherence::Image(ab[0], ab[1]);
    const auto bk = R::DrawExactCoherence::Image(bb[0], bb[1]);
    const View view{1, 1, 1, {0, 1, 0, 1}, true};
    for (bool reverse : {false, true}) {
        std::vector<Word> a(count + DrawTraceWords), b(count + DrawTraceWords);
        a[0] = a[1] = b[0] = b[1] = 2;
        for (Word at = 2; at < count; at += 4)
            a[at + 3] = 1;
        R::DrawExactCoherence domain;
        const auto register_a = [&] {
            return domain.Register(ak, std::span{a}.first(count), true, 2, view);
        };
        const auto register_b = [&] {
            return domain.Register(bk, std::span{b}.first(count), true, 2, view);
        };
        if (reverse) { assert(register_b()); assert(register_a()); }
        else { assert(register_a()); assert(register_b()); }
        domain.Seal();
        R::ReadOnlyBufferSet av{ab, a, a, {}, nullptr, &domain};
        R::ReadOnlyBufferSet bv{bb, b, b, {}, nullptr, &domain};
        R::CpuDrawBackend backend;
        const auto store = [&](const auto& bindings, const auto& set, Word x, Word value) {
            WorkgroupState group(1, 0);
            auto& wave = group.Waves()[0];
            for (Word k = 0; k < 4; ++k) {
                wave.SetScalar(k, bindings[0].descriptor[k]);
                wave.SetScalar(k + 4, bindings[1].descriptor[k]);
            }
            wave.SetVector(0, 0, x);
            wave.SetVector(1, 0, 0);
            wave.SetVector(8, 0, value);
            const Instruction code[] = {
                {Op::ImageStore2D, 8, 0, 0, ImagePacked | 1u}, {Op::Halt},
            };
            return bool(backend.Execute(group, code, 8, set));
        };
        assert(store(ab, av, 0, 0x01020304u));
        assert(a[2] == 0x01020304u);
        assert(b[2] == 4 && b[3] == 3 && b[4] == 2 && b[5] == 1);
        assert(store(bb, bv, 0, 0x01020304u));
        const auto saved_a = a, saved_b = b;
        assert(!store(bb, bv, 0, 0x01020305u));
        assert(a == saved_a && b == saved_b);
        assert(store(bb, bv, 1, 0x05060708u));
        assert(a[6] == 0x05060708u && b[6] == 8);
        assert(store(ab, av, 1, 0x05060708u));

        // Even an unchanged exclusive operation or read is still
        // order dependent; only the pure full-store class may overlap.
        for (Word access : {DrawTraceRead, DrawTraceExclusive}) {
            auto output = a;
            output[count] = 1;
            output[count + 1] = 0;
            output[count + 2] = DrawTraceImageTag;
            output[count + 3] = 2;
            output[count + 4] = access;
            const auto before_a = a, before_b = b;
            assert(!av.AcceptOutput(output));
            assert(a == before_a && b == before_b);
        }
    }
}

static void CheckPreciseImageIntervalHistory() {
    using K = ResourceKind;
    constexpr Word count = 2 + 16 * 4;
    constexpr Word texels = 16;
    const std::array<Gpu::RawBinding, 2> bindings{{
        {{1, 2, 3, 4}, 0, count, 0, K::ImageWriteLow},
        {{5, 6, 7, 8}, 0, count, 4, K::ImageWriteHigh},
    }};
    for (bool reverse : {false, true}) {
        std::vector<Word> pixels(count);
        pixels[0] = pixels[1] = 4;
        R::DrawExactCoherence domain;
        assert(domain.Register(R::DrawExactCoherence::Image(bindings[0], bindings[1]),
                               pixels, true, 2));
        domain.Seal();
        std::vector<Word> trace(DrawTraceWords);
        const auto record = [&](Word index, Word texel, Word length, Word access) {
            const Word at = 1 + index * DrawTraceRecordWords;
            trace[at] = 0;
            trace[at + 1] = DrawTraceImageTag | (length - 1);
            trace[at + 2] = 2 + texel * 4;
            trace[at + 3] = access;
        };
        // Sample an entire middle range, then write two disjoint texels
        // inside it during the same invocation. Reversing record order
        // must produce identical access classes.
        trace[0] = 3;
        record(reverse ? 2u : 0u, 2, 12, DrawTraceRead);
        record(1, 5, 1, DrawTraceExclusive);
        record(reverse ? 0u : 2u, 10, 1, DrawTraceExclusive);
        const auto first = domain.PrepareImageTrace(trace, bindings, pixels);
        assert(first);
        domain.CommitImageTrace(*first);
        for (Word i = 0; i < texels; ++i) {
            trace[0] = 1;
            record(0, i, 1, DrawTraceRead);
            const bool read_ok = i != 5 && i != 10;
            assert(bool(domain.PrepareImageTrace(trace, bindings, pixels)) == read_ok);
            record(0, i, 1, DrawTraceExclusive);
            assert(bool(domain.PrepareImageTrace(trace, bindings, pixels)) == (i < 2 || i >= 14));
        }
        // Extend both ends with compatible reads and check that gaps
        // are filled without erasing the two exclusive interior texels.
        for (const Word offset : {0u, 12u}) {
            trace[0] = 1;
            record(0, offset, 4, DrawTraceRead);
            const auto next = domain.PrepareImageTrace(trace, bindings, pixels);
            assert(next);
            domain.CommitImageTrace(*next);
        }
        for (Word i = 0; i < texels; ++i) {
            trace[0] = 1;
            record(0, i, 1, DrawTraceRead);
            assert(bool(domain.PrepareImageTrace(trace, bindings, pixels)) == (i != 5 && i != 10));
            record(0, i, 1, DrawTraceExclusive);
            assert(!domain.PrepareImageTrace(trace, bindings, pixels));
        }
    }
}

static void CheckCompressedImageTrace() {
    using K = ResourceKind;
    constexpr Word count = 2 + 16 * 4;
    std::vector<Word> a(count + DrawTraceWords), b(count + DrawTraceWords);
    a[0] = a[1] = b[0] = b[1] = 4;
    const std::array<Gpu::RawBinding, 3> bindings{{
        {{1, 2, 3, 4}, 0, count, 0, K::ImageWriteLow},
        {{5, 6, 7, 8}, 0, count, 4, K::ImageWriteHigh},
        {{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true},
    }};
    R::DrawExactCoherence domain;
    const auto key = R::DrawExactCoherence::Image(bindings[0], bindings[1]);
    assert(domain.Register(key, std::span{a}.first(count), true, 2));
    assert(domain.Register(key, std::span{b}.first(count), true, 2));
    domain.Seal();
    R::ReadOnlyBufferSet av{bindings, a, a, {}, nullptr, &domain};
    R::ReadOnlyBufferSet bv{bindings, b, b, {}, nullptr, &domain};
    const auto record = [&](std::vector<Word>& output, Word offset, Word run, Word access) {
        output[count] = 1;
        output[count + 1] = 0;
        output[count + 2] = DrawTraceImageTag | (run - 1);
        output[count + 3] = offset;
        output[count + 4] = access;
    };
    auto output = a;
    record(output, 6, 3, DrawTraceRead);
    assert(av.AcceptOutput(output)); // texels 1, 2, 3
    for (Word texel = 0; texel < 16; ++texel) {
        auto peer = b;
        peer[2 + texel * 4] = 77 + texel;
        record(peer, 2 + texel * 4, 1, DrawTraceExclusive);
        const bool admitted = texel < 1 || texel > 3;
        assert(bv.AcceptOutput(peer) == admitted);
        assert(a[2 + texel * 4] == (admitted ? 77 + texel : 0));
    }
    for (Word offset : {0u, count - 4, DrawTraceWholeImage}) {
        auto malformed = a;
        record(malformed, offset, 2, DrawTraceRead);
        assert(!av.AcceptOutput(malformed));
    }
    auto malformed = a;
    record(malformed, 2, 2, DrawTraceExclusive);
    assert(!av.AcceptOutput(malformed));
}

static void CheckConvertedCrossStageImages() {
    using K=ResourceKind;
    using View=R::DrawResourceAccesses::ImageView;
    using Flat=FlatImageSnapshot;
    using Layout=ImageSnapshotLayout;
    constexpr Word uint32_format=(4u<<20u)|(4u<<26u);
    constexpr Word rgba8_format=(10u<<20u)|(4u<<26u);
    const View full{1,3,3,{0,3,0,2},true};
    const View partial{1,3,3,{1,2,1,2},true};
    const auto al=Layout::Create(4,4,2,Layout::Kind::Array2D,3);
    const auto bl=Layout::Create(2,2,2,Layout::Kind::Array2D,2);
    assert(al&&bl);
    const auto descriptor=[](Word format,const View& view) {
        return Flat::Descriptor{0x100u,format,3u|(3u<<14u),
            (13u<<28u)|(2u<<16u)|(view.range.base_mip<<12u),2u,
            view.range.base_layer|((view.range.base_layer+view.range.layer_count-1u)<<13u),0,0};
    };
    const auto da=descriptor(uint32_format,full);
    const auto dc=descriptor(rgba8_format,partial);
    const auto pair=[](const Flat::Descriptor& d,Word first,Word count,Word sgpr,bool write) {
        std::array<Word,4> low{},high{};
        std::copy_n(d.begin(),4,low.begin());std::copy_n(d.begin()+4,4,high.begin());
        return std::array<Gpu::RawBinding,2>{{
            {low,first,count,sgpr,write?K::ImageWriteLow:K::ImageLow},
            {high,first,count,sgpr+4,write?K::ImageWriteHigh:K::ImageHigh},
        }};
    };
    const auto ab=pair(da,0,al->words,0,true);
    const auto cb=pair(dc,0,bl->words,0,false);
    const auto ak=R::DrawExactCoherence::Image(ab[0],ab[1]);
    const auto ck=R::DrawExactCoherence::Image(cb[0],cb[1]);
    for(Word format:{10u<<20u,10u<<20u|1u<<26u,5u<<20u|7u<<26u,6u<<20u|7u<<26u}) {
        const auto db=descriptor(format,partial);
        const auto bb=pair(db,0,bl->words,0,true);
        const auto bk=R::DrawExactCoherence::Image(bb[0],bb[1]);
        const auto to_b=CoherentImageTransfer::Describe(uint32_format,format);
        const auto from_b=CoherentImageTransfer::Describe(format,uint32_format);
        const auto to_c=CoherentImageTransfer::Describe(uint32_format,rgba8_format);
        assert(to_b&&from_b&&to_c);
        const auto fill=[&](const Layout& layout,Word word1) {
            const auto transfer=CoherentImageTransfer::Describe(uint32_format,word1);
            assert(transfer);
            std::vector<Word> words(layout.words);
            const auto header=layout.Header();
            std::ranges::copy(std::span{header}.first(layout.HeaderWords()),words.begin());
            // 0x3c003c00 represents two finite halves, four finite
            // normalized bytes and one ordinary raw 32-bit integer.
            const std::array<Word,4> raw{0x3c003c00u,0,0,1};
            const auto value=transfer->Texel(raw);
            assert(value);
            for(Word i=layout.HeaderWords();i<layout.words;i+=4)
                std::ranges::copy(*value,words.begin()+i);
            return words;
        };
        for(bool reverse:{false,true}) {
            auto a=fill(*al,uint32_format),b=fill(*bl,format),c=fill(*bl,rgba8_format);
            const auto orig_a=a,orig_b=b,orig_c=c;
            R::DrawExactCoherence domain;
            if(reverse) {
                assert(domain.Register(bk,b,true,4,partial));
                assert(domain.Register(ck,c,false,4,partial));
                assert(domain.Register(ak,a,true,4,full));
            } else {
                assert(domain.Register(ak,a,true,4,full));
                assert(domain.Register(bk,b,true,4,partial));
                assert(domain.Register(ck,c,false,4,partial));
            }
            domain.Seal();
            R::ReadOnlyBufferSet set_a{ab,a,a,0,nullptr,&domain};
            R::ReadOnlyBufferSet set_b{bb,b,b,1,nullptr,&domain};
            R::ReadOnlyBufferSet set_c{cb,c,{},2,nullptr,&domain};
            assert(set_a.Valid()&&set_b.Valid()&&set_c.Valid());
            const Word shared_a=*al->Texel(1,1,0,1);
            const Word shared_b=*bl->Texel(0,1,0,0);
            const Word only_b=*bl->Texel(0,1,0,1);
            const std::array<Word,4> valid_bits{0x40004000u,0,0,1};
            const auto bv=to_b->Texel(valid_bits);
            const auto cv=to_c->Texel(valid_bits);
            assert(bv&&cv);
            auto update=a;
            std::ranges::copy(valid_bits,update.begin()+shared_a);
            // Include an earlier valid store and then an invalid
            // converted texel in the same stage result.
            if((format>>26u)==1u || (format>>26u)==7u) {
                const Word invalid_bits=(format>>26u)==1u?0x00000080u:
                    ((format>>20u)&63u)==6u?0x000007c0u:0x00007c00u;
                auto invalid=update;
                invalid[*al->Texel(2,0,0,1)]=invalid_bits;
                assert(!set_a.AcceptOutput(invalid));
                assert(a==orig_a&&b==orig_b&&c==orig_c);
            }
            assert(set_a.AcceptOutput(update));
            assert(a==update);
            assert(std::ranges::equal(*bv,std::span{b}.subspan(shared_b,4)));
            assert(std::ranges::equal(*cv,std::span{c}.subspan(shared_b,4)));
            assert(std::ranges::equal(std::span{orig_b}.subspan(only_b,4),
                                      std::span{b}.subspan(only_b,4)));
            auto unauthorized=c;
            unauthorized[shared_b]^=1u;
            assert(!set_c.AcceptOutput(unauthorized));
            auto b_update=b;
            const std::array<Word,4> next_bits{0x00003c00u,0,0,1};
            const auto next_b=to_b->Texel(next_bits);
            const auto next_c=to_c->Texel(next_bits);
            assert(next_b&&next_c);
            std::ranges::copy(*next_b,b_update.begin()+shared_b);
            std::ranges::copy(*next_b,b_update.begin()+only_b);
            assert(set_b.AcceptOutput(b_update));
            assert(std::ranges::equal(next_bits,std::span{a}.subspan(shared_a,4)));
            assert(std::ranges::equal(*next_c,std::span{c}.subspan(shared_b,4)));
            assert(std::ranges::equal(*next_c,std::span{c}.subspan(only_b,4)));
            assert(b==b_update);
        }
        // Within a single stage, a derived read-only image must reflect
        // the writer's *physical* result, not its canonical float words.
        std::vector<Word> storage=fill(*al,uint32_format);
        const auto tail=fill(*bl,format);
        const Word split=Word(storage.size());
        storage.insert(storage.end(),tail.begin(),tail.end());
        auto write_bindings=ab;
        auto read_bindings=pair(db,split,bl->words,8,false);
        std::vector<Gpu::RawBinding> all{write_bindings[0],write_bindings[1],
                                        read_bindings[0],read_bindings[1]};
        for(auto& binding:all)binding.image_alias=true;
        R::ReadOnlyBufferSet set{all,storage,storage};
        assert(set.Valid());
        auto initial=storage;
        auto output=storage;
        const Word ai=*al->Texel(1,0,0,1);
        const Word bi=split+*bl->Texel(0,0,0,0);
        const Word disjoint=split+*bl->Texel(0,0,0,1);
        const std::array<Word,4> bits{0x40004000u,0,0,1};
        const auto converted=to_b->Texel(bits);
        assert(converted);
        std::ranges::copy(bits,output.begin()+ai);
        std::ranges::copy(*converted,output.begin()+bi);
        auto stale=output;
        stale[bi]^=1u;
        assert(!set.AcceptOutput(stale)&&storage==initial);
        auto widened=output;
        std::ranges::copy(*converted,widened.begin()+disjoint);
        assert(!set.AcceptOutput(widened)&&storage==initial);
        assert(set.AcceptOutput(output)&&storage==output);
    }
}

static void CheckInstructionImageAliasOutput() {
    using K = ResourceKind;
    using Flat = FlatImageSnapshot;
    using Layout = ImageSnapshotLayout;
    constexpr Flat::Descriptor a{0x100,0,3u|(3u<<14u),(13u<<28u)|(2u<<16u),3,2u<<13u,0,0};
    constexpr Flat::Descriptor b{0x100,0,3u|(3u<<14u),(13u<<28u)|(2u<<16u)|(1u<<12u),
                                 3,1u|(3u<<13u),0,0};
    const auto al=Layout::Create(4,4,3,Layout::Kind::Array2D,3);
    const auto bl=Layout::Create(2,2,3,Layout::Kind::Array2D,2);
    assert(al && bl);
    const Word split=al->words;
    const auto make = [&] {
        std::vector<Word> storage(split+bl->words);
        const auto ah=al->Header(), bh=bl->Header();
        std::ranges::copy(ah,storage.begin());
        std::ranges::copy(bh,storage.begin()+split);
        for (Word i=4;i<split;++i) storage[i]=1;
        for (Word i=split+4;i<storage.size();++i) storage[i]=1;
        return storage;
    };
    const auto original=make();
    const auto av=Flat::FromDescriptor(a,std::span{original}.first(split));
    const auto bv=Flat::FromDescriptor(b,std::span{original}.subspan(split));
    assert(av && bv);
    for (bool reverse:{false,true}) for (bool peer_writable:{false,true}) {
        auto storage=original;
        std::vector<Gpu::RawBinding> bindings;
        const auto bind=[&](const Flat::Descriptor& descriptor,Word first,Word count,
                            Word sgpr,bool writable) {
            std::array<Word,4> lo{},hi{};
            std::copy_n(descriptor.begin(),4,lo.begin());
            std::copy_n(descriptor.begin()+4,4,hi.begin());
            bindings.push_back({lo,first,count,sgpr,writable?K::ImageWriteLow:K::ImageLow});
            bindings.back().image_alias=true;
            bindings.push_back({hi,first,count,sgpr+4,writable?K::ImageWriteHigh:K::ImageHigh});
            bindings.back().image_alias=true;
        };
        if (reverse) {
            bind(b,split,bl->words,8,peer_writable);
            bind(a,0,al->words,0,false);
            bind(a,0,al->words,16,true);
        } else {
            bind(a,0,al->words,16,true);
            bind(a,0,al->words,0,false);
            bind(b,split,bl->words,8,peer_writable);
        }
        R::ReadOnlyBufferSet set{bindings,storage,storage};
        assert(set.Valid());
        auto valid=original;
        // The two different descriptors address one physical texel.
        const Word lhs=*al->Texel(1,0,0,1);
        const Word rhs=split+*bl->Texel(0,0,0,0);
        const Word only_b=split+*bl->Texel(0,0,0,2);
        valid[lhs]=1234;
        valid[rhs]=1234;
        if (peer_writable)
            valid[only_b]=5678;
        auto inconsistent=valid;
        inconsistent[rhs]^=1u;
        assert(!set.AcceptOutput(inconsistent));
        assert(storage==original);
        auto header=valid;
        header[split+1]^=1u;
        assert(!set.AcceptOutput(header));
        assert(storage==original);
        if (!peer_writable) {
            auto widened=valid;
            widened[only_b]=5678;
            assert(!set.AcceptOutput(widened));
            assert(storage==original);
        }
        assert(set.AcceptOutput(valid));
        assert(storage==valid);
        // Scratch publication must retain the original guest permissions.
        auto scratch=storage;
        auto scratch_set=set.WithScratch(bindings,scratch);
        auto next=scratch;
        next[lhs]=8888;
        next[rhs]=8888;
        assert(scratch_set.AcceptOutput(next));
        assert(storage==valid);
        assert(set.PublishScratch(scratch));
        assert(storage==next);
        // A read-only descriptor cannot become a store instruction merely
        // because its snapshot has a derived update interval.
        WorkgroupState group(64,0);
        auto& wave=group.Waves()[0];
        wave.exec=LaneBit(32);
        for(Word k=0;k<8;++k) wave.SetScalar(k,a[k]);
        for(Word k=0;k<4;++k) wave.SetVector(k,32,0);
        wave.SetVector(8,32,0xdeadbeefu);
        const Instruction code[]={{Op::ImageStore2D,8,0,0,ImageArrayView|1u},{Op::Halt}};
        R::CpuDrawBackend backend;
        assert(!backend.Execute(group,code,8,set));
        assert(storage==next);
    }
}

static void CheckCrossStageBufferCoherence() {
    using K=ResourceKind;
    for(Word offset=0;offset<4;++offset) {
        std::array<Word,8> a{10,11,12,13,14,15,16,17};
        std::array<Word,8> b{};
        std::array<Word,8> c{};
        for(Word i=0;i<8;++i){b[i]=10+i+offset;c[i]=10+i+2*offset;}
        const auto initial_a=a,initial_b=b,initial_c=c;
        R::DrawBufferCoherence domain;
        assert(domain.Register(0x1000,a,true));
        assert(domain.Register(0x1000,a,true));
        assert(domain.MappingCount()==1);
        assert(domain.Register(0x1000+4*offset,b,false));
        assert(domain.Register(0x1000+8*offset,c,true));
        assert(!domain.Register(0x3000,std::span{a}.subspan(1),true));
        assert(domain.Register(0x1004,std::span{a}.subspan(1),false));
        auto bad=b;
        bad[0]^=1;
        assert(!domain.Register(0x1000+4*offset,bad,true));
        assert(!domain.Register(0x1001,b,true));
        assert(!domain.Register(0x1000,{},true));
        assert(!domain.CanPublish(0x1000,a));
        domain.Seal();
        assert(!domain.Register(0x4000,bad,true));
        assert(domain.CanPublish(0x1000,a));
        assert(!domain.CanPublish(0x1000+4*offset,b));
        assert(!domain.CanPublish(0x1004,a));
        assert(domain.HasWritableAlias(0x1000+4*offset,b.size()));
        assert(!domain.HasWritableAlias(0x3000,b.size()));
        const Gpu::RawBinding wa{{0x1000,0,32,0},0,8,0,K::Buffer,false,true};
        const Gpu::RawBinding rb{{0x1000+4*offset,0,32,0},0,8,4,K::Buffer,false,false,true};
        const Gpu::RawBinding wc{{0x1000+8*offset,0,32,0},0,8,8,K::Buffer,false,true};
        R::ReadOnlyBufferSet av{std::span{&wa,1},a,a,0,&domain};
        R::ReadOnlyBufferSet bv{std::span{&rb,1},b,{},1,&domain};
        R::ReadOnlyBufferSet cv{std::span{&wc,1},c,c,2,&domain};
        assert(av.Valid()&&bv.Valid()&&cv.Valid());
        assert(bv.ParallelReadOnly());
        auto actual=a;
        for(Word i=0;i<8;++i)actual[i]=100+i;
        assert(av.AcceptOutput(actual));
        assert(a==actual);
        for(Word i=0;i<8;++i) {
            assert(b[i]==(i+offset<8?actual[i+offset]:initial_b[i]));
            assert(c[i]==(i+2*offset<8?actual[i+2*offset]:initial_c[i]));
        }
        auto unauthorized=b;
        unauthorized[0]=999;
        assert(!bv.AcceptOutput(unauthorized));
        auto updated=c;
        for(Word i=0;i<8;++i)updated[i]=200+i;
        assert(cv.AcceptOutput(updated));
        assert(c==updated);
        for(Word i=0;i<8;++i) {
            const Word physical=i+offset;
            const Word expected=physical>=2*offset?updated[physical-2*offset]:
                                physical<8?actual[physical]:initial_b[i];
            assert(b[i]==expected);
            assert(a[i]==(i>=2*offset?updated[i-2*offset]:actual[i]));
        }
        // The backend observes a previous stage's writes in a different
        // descriptor/SGPR slot, and cannot promote its read-only binding.
        R::CpuDrawBackend backend;
        WorkgroupState reader(1,0);
        for(Word k=0;k<4;++k)reader.Waves()[0].SetScalar(k+4,rb.descriptor[k]);
        const Instruction read[]={{Op::BufferRead32,20,0,4,BufferAddress::NoVector},{Op::Halt}};
        assert(backend.Execute(reader,read,4,bv));
        assert(reader.Waves()[0].vgpr[20][0]==b[0]);
        WorkgroupState denied(1,0);
        for(Word k=0;k<4;++k)denied.Waves()[0].SetScalar(k+4,rb.descriptor[k]);
        denied.Waves()[0].SetVector(20,0,0xffffffffu);
        const Instruction write[]={{Op::BufferWrite32,20,0,4,BufferAddress::NoVector},{Op::Halt}};
        const auto before_a=a,before_b=b,before_c=c;
        assert(!backend.Execute(denied,write,4,bv));
        assert(a==before_a&&b==before_b&&c==before_c);
        // Scratch publication occurs after the synthetic stream header
        // validation; rejected outputs must not reach peer snapshots.
        std::vector<Gpu::RawBinding> scratch_bindings{wa,{{},8,4,12,K::GeometryStream}};
        std::vector<Word> scratch(a.begin(),a.end());
        scratch.insert(scratch.end(),{1,2,0,0});
        auto view=av.WithScratch(scratch_bindings,scratch);
        auto scratch_result=scratch;
        scratch_result[offset]=777;
        scratch_result[10]=42;
        auto invalid=scratch_result;
        invalid[8]^=1;
        std::array<Word,4> stream{};
        assert(!view.AcceptOutput(invalid,stream));
        assert(a==before_a&&b==before_b&&c==before_c);
        assert(view.AcceptOutput(scratch_result,stream));
        assert(a==before_a&&b==before_b&&c==before_c);
        assert(av.PublishScratch(scratch));
        assert(a[offset]==777&&b[0]==777);
        if(offset==0)assert(c[0]==777);
    }
}

static void CheckTraceWriteCoverage() {
    using K = ResourceKind;
    constexpr Word count = 18;
    constexpr Mask address = 0x4000;
    for (bool image : {false, true}) {
        std::vector<Word> storage(count + DrawTraceWords), peer(count);
        std::vector<Gpu::RawBinding> bindings;
        R::DrawBufferCoherence buffers;
        R::DrawExactCoherence images;
        if (image) {
            storage[0] = storage[1] = peer[0] = peer[1] = 2;
            bindings.push_back({{1, 2, 3, 4}, 0, count, 0, K::ImageWriteLow});
            bindings.push_back({{5, 6, 7, 8}, 0, count, 4, K::ImageWriteHigh});
            const auto key = R::DrawExactCoherence::Image(bindings[0], bindings[1]);
            assert(images.Register(key, std::span{storage}.first(count), true, 2));
            assert(images.Register(key, peer, true, 2));
        } else {
            bindings.push_back({{Word(address), 0, count * 4, 0}, 0, count, 0,
                                K::Buffer, false, true});
            assert(buffers.Register(address, std::span{storage}.first(count), true));
            assert(buffers.Register(address, peer, true));
        }
        bindings.push_back({{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true});
        buffers.Seal();
        images.Seal();
        R::ReadOnlyBufferSet view{bindings, storage, storage, {},
                                  image ? nullptr : &buffers, image ? &images : nullptr};
        const auto original = storage, original_peer = peer;
        const auto record = [&](std::vector<Word>& actual, Word access) {
            actual[count] = 1;
            actual[count + 1] = image ? 0u : Word(address);
            actual[count + 2] = image ? DrawTraceImageTag : 0u;
            actual[count + 3] = image ? 2u : 1u;
            actual[count + 4] = access;
        };
        const Word first = image ? 2u : 0u;
        auto output = storage;
        output[first] = 7;
        assert(!view.AcceptOutput(output)); // omitted trace
        record(output, DrawTraceRead);
        assert(!view.AcceptOutput(output)); // read cannot authorize write
        record(output, DrawTraceExclusive);
        output[image ? 6u : first] ^= image ? 1u : 0x100u;
        assert(!view.AcceptOutput(output)); // adjacent texel/byte is not covered
        assert(storage == original && peer == original_peer);
        output = storage;
        output[first] = 7;
        record(output, DrawTraceExclusive);
        assert(view.AcceptOutput(output));
        assert(storage[first] == 7 && peer[first] == 7);
        assert(storage[count] == 0);
    }
}

static void CheckDrawBufferOrderingTrace() {
    using K = ResourceKind;
    constexpr Word count = 8;
    const auto make_trace = [](Mask address, Word bytes, Word access) {
        std::vector<Word> trace(DrawTraceWords);
        trace[0] = 1;
        trace[1] = static_cast<Word>(address);
        trace[2] = static_cast<Word>(address >> 32);
        trace[3] = bytes;
        trace[4] = access;
        return trace;
    };
    constexpr Mask base = 0x100001000ull;
    const Word add = DrawTraceAtomicClass(AtomicFunction::Add, 1, false);
    const Word sub = DrawTraceAtomicClass(AtomicFunction::Sub, 1, false);
    const Word wide = DrawTraceAtomicClass(AtomicFunction::Add, 2, false);
    assert(add == sub && add != wide);
    for (Word first_access : {DrawTraceRead, DrawTraceExclusive, add, wide}) {
        std::array<Word, count> words{};
        R::DrawBufferCoherence domain;
        assert(domain.Register(base, words, true));
        domain.Seal();
        const Word first_bytes = first_access == wide ? 8u : 4u;
        auto first = domain.PrepareTrace(make_trace(base + 8, first_bytes, first_access));
        assert(first);
        domain.CommitTrace(*first);
        for (Word next_access : {DrawTraceRead, DrawTraceExclusive, add, wide}) {
            const Word next_bytes = next_access == wide ? 8u : 4u;
            const auto overlap = domain.PrepareTrace(make_trace(base + 8, next_bytes, next_access));
            assert(bool(overlap) == (first_access == next_access &&
                                      next_access != DrawTraceExclusive));
            assert(domain.PrepareTrace(make_trace(base + 16, next_bytes, next_access)));
        }
        // A non-writable region does not create an ordering obligation.
        const auto outside = domain.PrepareTrace(make_trace(base + 4096, 4, DrawTraceExclusive));
        assert(outside && outside->empty());
        auto malformed = make_trace(base, 4, 1);
        malformed[0] = DrawTraceCapacity + 1;
        assert(!domain.PrepareTrace(malformed));
        malformed = make_trace(BufferAddressLimit - 1, 4, 1);
        assert(!domain.PrepareTrace(malformed));
        assert(!domain.PrepareTrace(make_trace(base + 1, 4, add)));
        assert(!domain.PrepareTrace(make_trace(base, 1, add)));
        assert(!domain.PrepareTrace(make_trace(base + 4, 8, wide)));
    }

    // Different bytes in one dword can be independently accessed.
    // A prior read of byte zero must not prohibit a store to byte one.
    {
        std::array<Word, count> words{};
        R::DrawBufferCoherence domain;
        assert(domain.Register(base, words, true));
        domain.Seal();
        auto first = domain.PrepareTrace(make_trace(base, 1, DrawTraceRead));
        assert(first);
        domain.CommitTrace(*first);
        auto second = domain.PrepareTrace(make_trace(base + 1, 1, DrawTraceExclusive));
        assert(second);
        domain.CommitTrace(*second);
        auto third = domain.PrepareTrace(make_trace(base + 2, 2, DrawTraceExclusive));
        assert(third);
        domain.CommitTrace(*third);
        assert(domain.PrepareTrace(make_trace(base, 1, DrawTraceRead)));
        assert(!domain.PrepareTrace(make_trace(base, 2, DrawTraceRead)));
        assert(!domain.PrepareTrace(make_trace(base, 4, add)));
        assert(!domain.PrepareTrace(make_trace(base + 2, 1, DrawTraceExclusive)));
    }

    std::vector<Word> a(count + DrawTraceWords), b(count + DrawTraceWords);
    const Gpu::RawBinding write{{Word(base), Word(base >> 32), count * 4, 0},
                                0, count, 0, K::Buffer, false, true};
    const Gpu::RawBinding read{{Word(base + 4), Word(base >> 32), count * 4, 0},
                               0, count, 4, K::Buffer, false, false, true};
    const Gpu::RawBinding trace{{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true};
    const std::array wa{write, trace}, rb{read, trace};
    assert(Gpu::RawBindingsFit(wa, a.size()));
    auto bad_trace = trace;
    bad_trace.first = count - 1;
    assert(!Gpu::RawBindingsFit(std::array{write, bad_trace}, a.size()));
    R::DrawBufferCoherence domain;
    assert(domain.Register(base, std::span{a}.first(count), true));
    assert(domain.Register(base + 4, std::span{b}.first(count), false));
    domain.Seal();
    R::ReadOnlyBufferSet av{wa, a, a, {}, &domain}, bv{rb, b, b, {}, &domain};
    assert(av.Valid() && bv.Valid() && !bv.ParallelReadOnly());
    R::CpuDrawBackend backend;
    const auto execute = [&](const auto& binding, const auto& resources, Op op,
                             Word offset, Word value) {
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word i = 0; i < 4; ++i)
            wave.SetScalar(binding.sgpr + i, binding.descriptor[i]);
        wave.SetVector(20, 0, value);
        const Instruction code[] = {
            {op, 20, 0, binding.sgpr, BufferAddress::NoVector | offset}, {Op::Halt},
        };
        return bool(backend.Execute(group, code, 4, resources));
    };
    assert(execute(read, bv, Op::BufferRead32, 0, 0));
    const auto before_a = a, before_b = b;
    assert(!execute(write, av, Op::BufferWrite32, 4, 42));
    assert(a == before_a && b == before_b);
    assert(execute(write, av, Op::BufferWrite32, 8, 77));
    assert(a[2] == 77 && b[1] == 77);
    assert(a[count] == 0 && b[count] == 0);
    assert(!execute(read, bv, Op::BufferRead32, 4, 0));

    // The synthetic stream output cannot publish an unsafe guest prefix.
    auto scratch = a;
    const auto scratch_view = av.WithScratch(wa, scratch);
    assert(execute(write, scratch_view, Op::BufferWrite32, 4, 99));
    const auto saved_a = a, saved_b = b;
    assert(!av.PublishScratch(scratch));
    assert(a == saved_a && b == saved_b);
}

static void CheckIdenticalBufferStores() {
    using K = ResourceKind;
    constexpr Word base = 0x2000, count = 4;
    const Gpu::RawBinding write{{base, 0, count * 4, 0},
                               0, count, 0, K::Buffer, false, true};
    const Gpu::RawBinding peer_write{{base + 4, 0, count * 4, 0},
                                    0, count, 0, K::Buffer, false, true};
    const Gpu::RawBinding trace{{}, count, DrawTraceWords, 0, K::DrawBufferTrace, false, true};
    const std::array wa{write, trace}, wb{peer_write, trace};
    std::vector<Word> a(count + DrawTraceWords), b(count + DrawTraceWords);
    R::DrawBufferCoherence domain;
    assert(domain.Register(base, std::span{a}.first(count), true));
    assert(domain.Register(base + 4, std::span{b}.first(count), true));
    domain.Seal();
    R::ReadOnlyBufferSet av{wa, a, a, {}, &domain}, bv{wb, b, b, {}, &domain};
    R::CpuDrawBackend backend;
    const auto run = [&](const auto& binding, const auto& resources, Op op,
                         Word offset, Word value) {
        WorkgroupState group(1, 0);
        auto& wave = group.Waves()[0];
        for (Word i = 0; i < 4; ++i)
            wave.SetScalar(i, binding.descriptor[i]);
        wave.SetVector(20, 0, value);
        const Instruction code[] = {
            {op, 20, 0, 0, BufferAddress::NoVector | offset}, {Op::Halt},
        };
        return bool(backend.Execute(group, code, 4, resources));
    };
    assert(run(write, av, Op::BufferWrite32, 4, 0x11223344u));
    assert(a[1] == 0x11223344u && b[0] == a[1]);
    assert(run(peer_write, bv, Op::BufferWrite32, 0, 0x11223344u));
    // Non-returning exchange has the same overwrite semantics. A
    // returning exchange cannot use the equal-value certificate.
    assert(DrawTraceAtomicClass(AtomicFunction::Swap, 1, false) == DrawTraceStore);
    assert(DrawTraceAtomicClass(AtomicFunction::Swap, 2, false) == DrawTraceStore);
    assert(DrawTraceAtomicClass(AtomicFunction::Swap, 1, true) == DrawTraceExclusive);
    assert(run(peer_write, bv, Op::BufferAtomic32, 0, 0x11223344u));
    const auto saved_a = a, saved_b = b;
    assert(!run(peer_write, bv, Op::BufferAtomic32, 0, 0x11223345u));
    assert(!run(peer_write, bv, Op::BufferAtomic32, 1u << 17, 0x11223344u));
    assert(!run(peer_write, bv, Op::BufferWrite32, 0, 0x11223345u));
    assert(!run(peer_write, bv, Op::BufferRead32, 0, 0));
    assert(a == saved_a && b == saved_b);

    // A partially overlapping store is admissible only if its old
    // covered bytes agree; previously untouched bytes may change.
    const auto publish_byte_range = [&](Word offset, Word bytes, Word value) {
        auto output = b;
        output[0] = value;
        output[count] = 1;
        output[count + 1] = base + 4 + offset;
        output[count + 2] = 0;
        output[count + 3] = bytes;
        output[count + 4] = DrawTraceStore;
        return bv.AcceptOutput(output);
    };
    assert(publish_byte_range(1, 2, 0x11223344u));
    assert(!publish_byte_range(1, 2, 0x11223444u));
    assert(a == saved_a && b == saved_b);

    // Distinct byte lanes in a previously untouched dword can be
    // updated separately, including a second partially overlapping store.
    const auto partial = [&](Word offset, Word bytes, Word value) {
        auto output = b;
        output[1] = value;
        output[count] = 1;
        output[count + 1] = base + 8 + offset;
        output[count + 2] = 0;
        output[count + 3] = bytes;
        output[count + 4] = DrawTraceStore;
        return bv.AcceptOutput(output);
    };
    assert(partial(0, 2, 0x00003344u));
    assert(partial(1, 2, 0x00223344u));
    assert(a[2] == 0x00223344u && b[1] == a[2]);
    assert(!partial(1, 2, 0x00223444u));
    assert(a[2] == 0x00223344u && b[1] == a[2]);

    // A store followed by a read in the same wave cannot earn the
    // pure-store certificate even if the final bytes are unchanged.
    auto mixed = b;
    mixed[count] = 2;
    for (Word i = 0; i < 2; ++i) {
        const Word at = count + 1 + i * DrawTraceRecordWords;
        mixed[at] = base + 4;
        mixed[at + 2] = 4;
        mixed[at + 3] = i ? DrawTraceRead : DrawTraceStore;
    }
    assert(!bv.AcceptOutput(mixed));
    assert(b[count] == 0);
}

static void CheckExactResourceCoherence() {
    using K=ResourceKind;
    for(bool extended:{false,true}) {
        std::vector<Word> a=extended?std::vector<Word>{0x80000001u,1,1,1,10,20,30,40}:
                                     std::vector<Word>{1,1,10,20,30,40};
        auto b=a,c=a;
        const Word header=extended?4:2,count=Word(a.size());
        const Gpu::RawBinding write[]={
            {{1,2,3,4},0,count,0,K::ImageWriteLow},
            {{5,6,7,8},0,count,4,K::ImageWriteHigh}};
        const Gpu::RawBinding read[]={
            {{1,2,3,4},0,count,8,K::ImageLow},
            {{5,6,7,8},0,count,12,K::ImageHigh}};
        const auto key=R::DrawExactCoherence::Image(write[0],write[1]);
        R::DrawExactCoherence domain;
        assert(domain.Register(key,a,true,header));
        assert(domain.Register(key,b,false,header));
        assert(domain.Register(key,c,true,header));
        assert(!domain.Register(key,std::span{b}.subspan(1),false,header));
        auto other=key;other.descriptor[7]++;
        assert(!domain.Register(other,b,false,header));
        assert(!domain.Register(key,b,false,0));
        auto mismatch=b;mismatch.back()++;
        assert(!domain.Register(key,mismatch,true,header));
        domain.Seal();
        assert(!domain.Register(key,mismatch,false,header));
        R::ReadOnlyBufferSet writer{write,a,a,0,nullptr,&domain};
        R::ReadOnlyBufferSet reader{read,b,{},1,nullptr,&domain};
        R::ReadOnlyBufferSet writer2{write,c,c,2,nullptr,&domain};
        assert(writer.Valid()&&reader.Valid()&&writer2.Valid());
        auto actual=a;actual[header]=99;actual.back()=88;
        auto invalid=actual;invalid[0]++;
        const auto initial=a;
        assert(!writer.AcceptOutput(invalid));
        assert(a==initial&&b==initial&&c==initial);
        assert(writer.AcceptOutput(actual));
        assert(a==actual&&b==actual&&c==actual);
        auto unauthorized=b;unauthorized[header]=200;
        assert(!reader.AcceptOutput(unauthorized));
        assert(writer2.AcceptOutput(unauthorized));
        assert(a==unauthorized&&b==unauthorized&&c==unauthorized);
    }
    std::array<Word,4> a{1,2,3,4},b=a,c=a;
    const Gpu::RawBinding write{{},0,4,0,K::GdsAtomicSnapshot,false,true};
    const Gpu::RawBinding read{{},0,4,0,K::GdsSnapshot};
    const auto key=R::DrawExactCoherence::Gds();
    R::DrawExactCoherence domain;
    assert(domain.Register(key,a,true,0));
    assert(domain.Register(key,b,false,0));
    assert(domain.Register(key,c,true,0));
    domain.Seal();
    R::ReadOnlyBufferSet writer{std::span{&write,1},a,a,0,nullptr,&domain};
    R::ReadOnlyBufferSet reader{std::span{&read,1},b,{},1,nullptr,&domain};
    R::ReadOnlyBufferSet writer2{std::span{&write,1},c,c,2,nullptr,&domain};
    auto actual=a;actual[0]=99;actual[3]=88;
    assert(writer.AcceptOutput(actual));
    assert(a==actual&&b==actual&&c==actual);
    actual[1]=55;
    assert(!reader.AcceptOutput(actual));
    assert(writer2.AcceptOutput(actual));
    assert(a==actual&&b==actual&&c==actual);
}

struct StageSchedulerProbe : R::CpuDrawBackend {
    Word gs{}, tes{};

    bool ExecutePrivateStageBatch(std::span<const R::DrawPrivateStageGroup> groups,
                                  std::span<const Instruction> code, Word budget) {
        gs += static_cast<Word>(groups.size());
        return CpuDrawBackend::ExecutePrivateStageBatch(groups, code, budget);
    }
    auto ExecuteReadOnlyBatch(std::span<WorkgroupState> groups,
                              std::span<const Instruction> code, Word budget,
                              R::ReadOnlyBufferSet resources) {
        tes += static_cast<Word>(groups.size());
        return CpuDrawBackend::ExecuteReadOnlyBatch(groups, code, budget, resources);
    }
};

static void CheckScheduledGeometry() {
    constexpr Word primitive_count = 129;
    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {101, 102, 103, 104}, {}},
        R::VertexOutput{patch, {201, 202, 203, 204}, {}},
        R::VertexOutput{patch, {301, 302, 303, 304}, {}},
    };
    std::vector<T::ReplayPrimitive> primitives;
    for (Word i = 0; i < primitive_count; ++i)
        primitives.push_back({patch, i, 3, {0, 1, 2}, 2});
    std::vector<Instruction> code(R::DrawWaveSchedule::DefaultSlice + 1, {Op::Nop});
    for (Word corner = 0; corner < 3; ++corner) {
        const Word addr = corner == 2 ? 3 : corner;
        for (Word c = 0; c < 4; ++c)
            code.push_back({Op::GeometryRead, 4 + c, addr, 4, c});
        code.push_back({Op::Export, 12, 15, 0, 0x07060504u});
        code.push_back({Op::GeometryEmit, 0, 0, 8, corner == 2 ? 3u : 2u});
    }
    code.push_back({Op::Halt});
    const R::GeometryStage stage{.code = code,
                                 .input_corners = 3,
                                 .input_slot = 4,
                                 .output_slot = 8,
                                 .max_vertices = 3};
    StageSchedulerProbe probe;
    const auto draw = R::ExecuteGeometryStage(vertices, primitives, stage, probe, false);
    assert(draw.status == R::DrawStatus::Success && probe.gs == 3);
    assert(draw.primitives.size() == primitive_count && draw.vertices.size() == primitive_count * 3);
    for (Word output = 0; output < draw.vertices.size(); ++output)
        assert(draw.vertices[output].position == vertices[output % 3].position);
    for (Word i = 0; i < primitive_count; ++i)
        for (Word corner = 0; corner < 3; ++corner)
            assert(draw.primitives[i].output_slots[corner] == i * 3 + corner);
}

static void CheckGeometryMiscCutFlag() {
    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {0, 0, 0, 0}, {}},
        R::VertexOutput{patch, {1, 0, 0, 1}, {}},
        R::VertexOutput{patch, {0, 1, 0, 1}, {}},
    };
    const std::array<T::ReplayPrimitive, 1> primitives{{{patch, 0, 3, {0, 1, 2}, 2}}};
    std::vector<Instruction> code{
        {Op::VImm, 0, 0, 0, 0}, {Op::VImm, 1, 0, 0, 0},
        {Op::VImm, 2, 0, 0, 0}, {Op::VImm, 3, 0, 0, 0x3f800000u},
        {Op::VImm, 4, 0, 0, 0},
        {Op::Export, 12, 15, 0, 0x03020100u},
        {Op::Export, 13, 2, 0, 4u << 8},
        {Op::GeometryEmit, 0, 0, 8, 2},
        {Op::VImm, 0, 0, 0, 0}, {Op::VImm, 1, 0, 0, 0},
        {Op::VImm, 2, 0, 0, 0}, {Op::VImm, 3, 0, 0, 0x3f800000u},
        {Op::Export, 12, 15, 0, 0x03020100u},
        {Op::Export, 13, 2, 0, 4u << 8},
        {Op::GeometryEmit, 0, 0, 8, 2},
        {Op::VImm, 4, 0, 0, 1},
        {Op::Export, 12, 15, 0, 0x03020100u},
        {Op::Export, 13, 2, 0, 4u << 8},
        {Op::GeometryEmit, 0, 0, 8, 2},
        {Op::Halt},
    };
    const R::GeometryStage stage{.code = code,
                                 .input_corners = 3,
                                 .output_special_targets = GeometrySpecialMisc,
                                 .output_special_components = 2,
                                 .input_slot = 4,
                                 .output_slot = 8,
                                 .max_vertices = 3,
                                 .read_gs_cut_flag = true};
    R::CpuDrawBackend backend;
    const auto draw = R::ExecuteGeometryStage(vertices, primitives, stage, backend, false);
    assert(draw.status == R::DrawStatus::Success);
    assert(draw.vertices.size() == 3 && draw.primitives.size() == 1);
}

static void CheckGeometrySpecialInput() {
    const T::PatchIdentity patch{};
    std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {0, 0, 0, 0}, {}},
        R::VertexOutput{patch, {1, 0, 0, 1}, {}},
        R::VertexOutput{patch, {0, 1, 0, 1}, {}},
    };
    for (Word i = 0; i < vertices.size(); ++i) {
        vertices[i].has_viewport_index = true;
        vertices[i].viewport_index = 3 + i;
        vertices[i].has_render_target_index = true;
        vertices[i].render_target_index = 2 + i;
        vertices[i].has_layer = true;
        vertices[i].layer = 2 + i;
        vertices[i].clip_distance_mask = 1;
        vertices[i].clip_distances[0] = 0x100 + i;
        vertices[i].parameters.push_back({32, 15, {0x200 + i, 0x300 + i, 0x400 + i,
                                                   0x500 + i}});
    }
    const std::array<T::ReplayPrimitive, 1> primitives{{{patch, 0, 3, {0, 1, 2}, 2}}};
    std::vector<Instruction> code;
    for (Word corner = 0; corner < 3; ++corner) {
        code.push_back({Op::VImm, 0, 0, 0, corner * 4});
        code.insert(code.end(), {
            {Op::GeometryRead, 4, 0, 4, 0},
            {Op::GeometryRead, 5, 0, 4, 1},
            {Op::GeometryRead, 6, 0, 4, 2},
            {Op::GeometryRead, 7, 0, 4, 3},
            {Op::GeometryRead, 8, 0, 4, 6},  // MISC.z: layer
            {Op::GeometryRead, 9, 0, 4, 7},  // MISC.w: viewport index
            {Op::GeometryRead, 10, 0, 4, 8}, // CCDIST0.x
            {Op::GeometryRead, 11, 0, 4, 12}, // ordinary parameter x
            {Op::GeometryRead, 12, 0, 4, 13},
            {Op::GeometryRead, 13, 0, 4, 14},
            {Op::GeometryRead, 14, 0, 4, 15},
            {Op::Export, 12, 15, 0, 0x07060504u},
            {Op::Export, 13, 12, 0, 0x09080000u},
            {Op::Export, 14, 1, 0, 0x0000000au},
            {Op::Export, 32, 15, 0, 0x0e0d0c0bu},
            {Op::GeometryEmit, 0, 0, 8, 2},
        });
    }
    code.push_back({Op::Halt});
    const R::GeometryStage stage{
        .code = code,
        .input_targets = 1,
        .input_corners = 3,
        .output_targets = 1,
        .input_special_targets = GeometrySpecialMisc | GeometrySpecialClipCull0,
        .output_special_targets = GeometrySpecialMisc | GeometrySpecialClipCull0,
        .input_special_components = 12 | (1u << 4),
        .output_special_components = 12 | (1u << 4),
        .input_slot = 4,
        .output_slot = 8,
        .max_vertices = 3,
        .clip_distance_mask = 1,
        .read_viewport_index = true,
        .read_render_target_index = true,
    };
    R::CpuDrawBackend backend;
    const auto draw = R::ExecuteGeometryStage(vertices, primitives, stage, backend, false);
    assert(draw.status == R::DrawStatus::Success);
    assert(draw.vertices.size() == 3 && draw.primitives.size() == 1);
    for (Word i = 0; i < draw.vertices.size(); ++i) {
        const auto& output = draw.vertices[i];
        assert(output.position == vertices[i].position);
        assert(output.render_target_index == vertices[i].render_target_index);
        assert(output.has_layer && output.layer == vertices[i].layer);
        assert(output.viewport_index == vertices[i].viewport_index);
        assert(output.clip_distance_mask == 1);
        assert(output.clip_distances[0] == vertices[i].clip_distances[0]);
        assert(output.parameters.size() == 1 && output.parameters[0].target == 32);
        assert(output.parameters[0].values == vertices[i].parameters[0].values);
    }
    const std::array<Instruction, 2> read_clip_after_empty_misc{{
        {Op::GeometryRead, 4, 0, 4, 8}, // POS0, empty MISC, then CCDIST0.x.
        {Op::Halt},
    }};
    auto empty_misc_stage = stage;
    empty_misc_stage.code = read_clip_after_empty_misc;
    empty_misc_stage.input_special_targets = GeometrySpecialMisc | GeometrySpecialClipCull0;
    empty_misc_stage.input_special_components = 1u << 4;
    assert(R::ExecuteGeometryStage(vertices, primitives, empty_misc_stage, backend, false).status ==
           R::DrawStatus::Success);

    auto inconsistent = vertices;
    inconsistent[1].layer++;
    const auto rejected = R::ExecuteGeometryStage(inconsistent, primitives, stage, backend, false);
    assert(rejected.status == R::DrawStatus::UnsupportedStage);

    const std::array<Instruction, 2> undefined_input_code{{
        {Op::GeometryRead, 4, 0, 4, 4}, // MISC.x is absent from the input component mask.
        {Op::Halt},
    }};
    auto undefined_input_stage = stage;
    undefined_input_stage.code = undefined_input_code;
    const auto undefined_input =
        R::ExecuteGeometryStage(vertices, primitives, undefined_input_stage, backend, false);
    assert(undefined_input.status == R::DrawStatus::ShaderFailed);
}

static void AppendGraphicsOutputExports(
    std::vector<Instruction>& code, Shader::GraphicsOutputLayout layout, Word clip_mask,
    Word cull_mask, Word misc_components, Word ccdist0_written = 0xffffffffu,
    Word ccdist1_written = 0xffffffffu) {
    const std::array values{
        std::bit_cast<Word>(0.f), std::bit_cast<Word>(0.f), std::bit_cast<Word>(0.f),
        std::bit_cast<Word>(1.f), std::bit_cast<Word>(0.25f), std::bit_cast<Word>(0.5f),
        std::bit_cast<Word>(0.75f), std::bit_cast<Word>(1.f), std::bit_cast<Word>(0.75f),
        std::bit_cast<Word>(0.5f), std::bit_cast<Word>(0.25f), std::bit_cast<Word>(1.f), 7u};
    for (Word reg = 0; reg < values.size(); ++reg)
        code.push_back({Op::VImm, reg, 0, 0, values[reg]});

    struct Export {
        Word target;
        Word components;
        Word registers;
    };
    std::vector<Export> exports{{12, 15, 0x03020100u}};
    if (misc_components) {
        const auto target = layout.RawTarget(Shader::GraphicsOutputVector::Misc);
        assert(target);
        exports.push_back({*target, misc_components, 12u << 16});
    }
    const Word enabled = (clip_mask | cull_mask) & 0xffu;
    const Word ccdist0 = enabled & 15u;
    const Word ccdist1 = (enabled >> 4) & 15u;
    if (ccdist0) {
        const auto target = layout.RawTarget(Shader::GraphicsOutputVector::ClipCull0);
        assert(target);
        exports.push_back({*target, ccdist0 & ccdist0_written, 0x07060504u});
    }
    if (ccdist1) {
        const auto target = layout.RawTarget(Shader::GraphicsOutputVector::ClipCull1);
        assert(target);
        exports.push_back({*target, ccdist1 & ccdist1_written, 0x0b0a0908u});
    }
    for (std::size_t i = 0; i < exports.size(); ++i) {
        const auto& output = exports[i];
        code.push_back({Op::Export, output.target, output.components,
                        i + 1 == exports.size() ? ExportDoneBit : 0u, output.registers});
    }
}

static std::vector<Instruction> GraphicsOutputProgram(
    Shader::GraphicsOutputLayout layout, Word clip_mask, Word cull_mask,
    Word misc_components, Word ccdist0_written = 0xffffffffu,
    Word ccdist1_written = 0xffffffffu) {
    std::vector<Instruction> code;
    AppendGraphicsOutputExports(code, layout, clip_mask, cull_mask, misc_components,
                                ccdist0_written, ccdist1_written);
    code.push_back({Op::Halt});
    return code;
}

struct OutputLayoutFixture {
    Shader::GraphicsOutputLayout layout;
    Word clip_mask;
    Word cull_mask;
    Word misc_components;
};

static constexpr std::array OutputLayoutFixtures{
    OutputLayoutFixture{Shader::GraphicsOutputLayout::Create(false, false, false), 0, 0, 0},
    OutputLayoutFixture{Shader::GraphicsOutputLayout::Create(false, true, false), 1, 0, 0},
    OutputLayoutFixture{Shader::GraphicsOutputLayout::Create(false, false, true), 0, 1u << 4, 0},
    OutputLayoutFixture{Shader::GraphicsOutputLayout::Create(false, true, true), 1, 1u << 4, 0},
    OutputLayoutFixture{Shader::GraphicsOutputLayout::Create(true, true, true), 1, 1u << 4, 4},
};

static void CheckVertexAndTesOutputSlotLayouts() {
    using Vector = Shader::GraphicsOutputVector;
    const auto& no_misc = OutputLayoutFixtures[0].layout;
    assert(no_misc.count == 0 && !no_misc.RawTarget(Vector::Misc));
    assert(OutputLayoutFixtures[1].layout.RawTarget(Vector::ClipCull0) == 14);
    assert(OutputLayoutFixtures[2].layout.RawTarget(Vector::ClipCull1) == 15);
    assert(OutputLayoutFixtures[3].layout.RawTarget(Vector::ClipCull0) == 14);
    assert(OutputLayoutFixtures[3].layout.RawTarget(Vector::ClipCull1) == 15);
    assert(OutputLayoutFixtures[1].layout.PackedTarget(Vector::ClipCull0) == 13);
    assert(OutputLayoutFixtures[2].layout.PackedTarget(Vector::ClipCull1) == 13);
    assert(no_misc.OutputMapExtent() == 0);
    assert(OutputLayoutFixtures[1].layout.OutputMapExtent() == 2);
    assert(OutputLayoutFixtures[2].layout.OutputMapExtent() == 3);
    const auto with_misc = OutputLayoutFixtures[4].layout;
    assert(with_misc.RawTarget(Vector::Misc) == 13);
    assert(with_misc.RawTarget(Vector::ClipCull0) == 14);
    assert(with_misc.RawTarget(Vector::ClipCull1) == 15);
    assert(with_misc.PackedTarget(Vector::ClipCull0) == 14);
    assert(with_misc.PackedTarget(Vector::ClipCull1) == 15);
    for (const auto& fixture : OutputLayoutFixtures)
        assert(Shader::GraphicsOutputLayout::Decode(fixture.layout.Encode()) == fixture.layout);

    R::TriangleDrawInput input;
    input.vertex_count = 3;
    input.strict = false;
    const auto vertex_plan = R::BuildTriangleDraw(input);
    assert(vertex_plan.status == R::DrawStatus::Success);

    const T::PatchIdentity patch{};
    const std::array<T::DomainPoint, 3> points{};
    const std::array<T::PrimitiveEvent, 1> events{{{0, 3, {0, 1, 2}, 2}}};
    const T::PatchMesh mesh{patch, points, events};
    T::ReplayProfile profile;
    profile.reuse = T::ReusePolicy::Disabled;
    profile.capacity = 0;
    const auto tes_plan = T::BuildReplay(std::span{&mesh, 1}, profile, {3, 1, 1, 3}, false);
    assert(tes_plan && tes_plan.waves.size() == 1);

    R::CpuDrawBackend backend;
    for (const auto& fixture : OutputLayoutFixtures) {
        const auto code = GraphicsOutputProgram(fixture.layout, fixture.clip_mask,
                                                fixture.cull_mask, fixture.misc_components);
        R::VertexStage vertex{};
        vertex.code = code;
        vertex.clip_distance_mask = fixture.clip_mask;
        vertex.cull_distance_mask = fixture.cull_mask;
        vertex.read_render_target_index = (fixture.misc_components & 4u) != 0;
        vertex.output_layout = fixture.layout;
        const auto evaluated = R::EvaluateVertexStage(vertex_plan, vertex, backend);
        assert(evaluated.status == R::DrawStatus::Success && evaluated.outputs.size() == 3);

        std::vector<std::vector<Word>> states;
        for (const auto& wave : tes_plan.waves) {
            WorkgroupState group(wave.count, 0);
            assert(group.Run(code, static_cast<Word>(code.size() + 1)) == Status::Halted);
            states.push_back(R::Gpu::PackWorkgroup(wave.count, group, Status::Halted));
        }
        const auto tessellated = R::GatherTesOutputs(tes_plan, states, {}, fixture.clip_mask,
                                                     fixture.cull_mask, fixture.layout);
        assert(tessellated && tessellated->size() == 3);
        for (const auto& output : evaluated.outputs) {
            assert(output.clip_distance_mask == fixture.clip_mask);
            assert(output.cull_distance_mask == fixture.cull_mask);
            if (fixture.clip_mask & 1u)
                assert(output.clip_distances[0] == std::bit_cast<Word>(0.25f));
            if (fixture.cull_mask & (1u << 4))
                assert(output.cull_distances[4] == std::bit_cast<Word>(0.75f));
            assert(output.has_layer == bool(fixture.misc_components & 4u));
            if (output.has_layer)
                assert(output.layer == 7);
        }
        for (const auto& output : *tessellated) {
            assert(output.clip_distance_mask == fixture.clip_mask);
            assert(output.cull_distance_mask == fixture.cull_mask);
            if (fixture.clip_mask & 1u)
                assert(output.clip_distances[0] == std::bit_cast<Word>(0.25f));
            if (fixture.cull_mask & (1u << 4))
                assert(output.cull_distances[4] == std::bit_cast<Word>(0.75f));
            assert(output.has_layer == bool(fixture.misc_components & 4u));
            if (output.has_layer)
                assert(output.layer == 7);
        }
    }

    const auto partial = GraphicsOutputProgram(OutputLayoutFixtures[1].layout, 3, 0, 0, 1);
    WorkgroupState partial_group(1, 0);
    assert(partial_group.Run(partial, static_cast<Word>(partial.size() + 1)) == Status::Halted);
    const auto packed = R::Gpu::PackWorkgroup(1, partial_group, Status::Halted);
    R::VertexOutput output{patch, {}, {}};
    assert(!R::ReadVertexDistances(packed, 1, 0, 3, 0, output, 0,
                                   OutputLayoutFixtures[1].layout));
}

static void CheckGeometryOutputSlotLayouts() {
    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 3> inputs{
        R::VertexOutput{patch, {0, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0x3f800000u, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0, 0x3f800000u, 0, 0x3f800000u}, {}},
    };
    const std::array<T::ReplayPrimitive, 1> primitives{{{patch, 0, 3, {0, 1, 2}, 2}}};
    R::CpuDrawBackend backend;
    for (const auto& fixture : OutputLayoutFixtures) {
        const Word distance0 = (fixture.clip_mask | fixture.cull_mask) & 15u;
        const Word distance1 = ((fixture.clip_mask | fixture.cull_mask) >> 4) & 15u;
        Word special_targets = fixture.misc_components ? GeometrySpecialMisc : 0u;
        special_targets |= distance0 ? GeometrySpecialClipCull0 : 0u;
        special_targets |= distance1 ? GeometrySpecialClipCull1 : 0u;
        const Word special_components = fixture.misc_components | (distance0 << 4) |
                                        (distance1 << 8);
        std::vector<Instruction> code;
        for (Word vertex = 0; vertex < 3; ++vertex) {
            AppendGraphicsOutputExports(code, fixture.layout, fixture.clip_mask,
                                        fixture.cull_mask, fixture.misc_components);
            code.push_back({Op::GeometryEmit, 0, 0, 8, 2});
        }
        code.push_back({Op::Halt});
        R::GeometryStage stage{};
        stage.code = code;
        stage.input_corners = 3;
        stage.output_special_targets = special_targets;
        stage.output_special_components = special_components;
        stage.input_slot = 4;
        stage.output_slot = 8;
        stage.max_vertices = 3;
        stage.clip_distance_mask = fixture.clip_mask;
        stage.cull_distance_mask = fixture.cull_mask;
        stage.read_render_target_index = (fixture.misc_components & 4u) != 0;
        stage.output_layout = fixture.layout;
        const auto result = R::ExecuteGeometryStage(inputs, primitives, stage, backend, false);
        assert(result.status == R::DrawStatus::Success && result.vertices.size() == 3);
        for (const auto& output : result.vertices) {
            assert(output.clip_distance_mask == fixture.clip_mask);
            assert(output.cull_distance_mask == fixture.cull_mask);
            if (fixture.clip_mask & 1u)
                assert(output.clip_distances[0] == std::bit_cast<Word>(0.25f));
            if (fixture.cull_mask & (1u << 4))
                assert(output.cull_distances[4] == std::bit_cast<Word>(0.75f));
            assert(output.has_layer == bool(fixture.misc_components & 4u));
            if (output.has_layer)
                assert(output.layer == 7);
        }
    }

    const auto& fixture = OutputLayoutFixtures[1];
    std::vector<Instruction> incomplete;
    AppendGraphicsOutputExports(incomplete, fixture.layout, 3, 0, 0, 1);
    for (Word vertex = 0; vertex < 3; ++vertex)
        incomplete.push_back({Op::GeometryEmit, 0, 0, 8, 2});
    incomplete.push_back({Op::Halt});
    R::GeometryStage stage{};
    stage.code = incomplete;
    stage.input_corners = 3;
    stage.output_special_targets = GeometrySpecialClipCull0;
    stage.output_special_components = 3u << 4;
    stage.input_slot = 4;
    stage.output_slot = 8;
    stage.max_vertices = 3;
    stage.clip_distance_mask = 3;
    stage.output_layout = fixture.layout;
    assert(R::ExecuteGeometryStage(inputs, primitives, stage, backend, false).status ==
           R::DrawStatus::ShaderFailed);
}

static void CheckGeometryOutputTopology() {
    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {0, 0, 0, 1}, {}},
        R::VertexOutput{patch, {1, 0, 0, 1}, {}},
        R::VertexOutput{patch, {0, 1, 0, 1}, {}},
    };
    const std::array<T::ReplayPrimitive, 1> primitives{{{patch, 0, 3, {0, 1, 2}, 2}}};
    const std::vector<Instruction> code{
        {Op::VImm, 0, 0, 0, 0}, {Op::VImm, 1, 0, 0, 0},
        {Op::VImm, 2, 0, 0, 0}, {Op::VImm, 3, 0, 0, 0x3f800000u},
        {Op::Export, 12, 15, 0, 0x03020100u}, {Op::GeometryEmit, 0, 0, 8, 2},
        {Op::VImm, 0, 0, 0, 0}, {Op::VImm, 1, 0, 0, 0},
        {Op::VImm, 2, 0, 0, 0}, {Op::VImm, 3, 0, 0, 0x3f800000u},
        {Op::Export, 12, 15, 0, 0x03020100u}, {Op::GeometryEmit, 0, 0, 8, 2},
        {Op::VImm, 0, 0, 0, 0}, {Op::VImm, 1, 0, 0, 0},
        {Op::VImm, 2, 0, 0, 0}, {Op::VImm, 3, 0, 0, 0x3f800000u},
        {Op::Export, 12, 15, 0, 0x03020100u}, {Op::GeometryEmit, 0, 0, 8, 2},
        {Op::Halt},
    };
    R::CpuDrawBackend backend;
    for (Word corners : {1u, 2u}) {
        const R::GeometryStage stage{.code = code,
                                     .input_corners = 3,
                                     .input_slot = 4,
                                     .output_slot = 8,
                                     .max_vertices = 3,
                                     .output_corners = corners};
        const auto draw = R::ExecuteGeometryStage(vertices, primitives, stage, backend, false);
        assert(draw.status == R::DrawStatus::Success && draw.vertices.size() == 3);
        assert(draw.primitives.size() == (corners == 1 ? 3u : 2u));
        for (const auto& primitive : draw.primitives)
            assert(primitive.corners == corners);
    }
}

static void CheckGeometryRasterStreamSelection() {
    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {0, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {1, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0, 1, 0, 0x3f800000u}, {}},
    };
    const std::array<T::ReplayPrimitive, 1> primitives{{{patch, 0, 3, {0, 1, 2}, 2}}};
    constexpr Word stream_mask = (1u << 1) | (1u << 2) | (1u << 3);
    std::vector<Instruction> code;
    for (Word vertex = 0; vertex < 4; ++vertex) {
        for (Word stream = 1; stream <= 3; ++stream) {
            const Word base = stream * 100;
            code.push_back({Op::VImm, 0, 0, 0, base + vertex});
            code.push_back({Op::VImm, 1, 0, 0, 0});
            code.push_back({Op::VImm, 2, 0, 0, 0});
            code.push_back({Op::VImm, 3, 0, 0, 0x3f800000u});
            code.push_back({Op::Export, 12, 15, 0, 0x03020100u});
            const Word mode = 2u | (vertex % 2 == 1 ? 1u : 0u);
            code.push_back({Op::GeometryEmit, 0, 0, 8,
                            mode | GeometryEmitStream(stream)});
        }
    }
    code.push_back({Op::Halt});

    R::CpuDrawBackend backend;
    for (Word selected_stream = 1; selected_stream <= 3; ++selected_stream) {
        const R::GeometryStage stage{.code = code,
                                     .input_corners = 3,
                                     .input_slot = 4,
                                     .output_slot = 8,
                                     .max_vertices = 4,
                                     .output_corners = 2,
                                     .raster_stream = selected_stream,
                                     .output_stream_mask = stream_mask};
        const auto draw = R::ExecuteGeometryStage(vertices, primitives, stage, backend, false);
        assert(draw.status == R::DrawStatus::Success);
        assert(draw.vertices.size() == 4 && draw.primitives.size() == 2);
        for (Word i = 0; i < draw.vertices.size(); ++i) {
            assert(draw.vertices[i].position[0] == selected_stream * 100 + i);
            assert(draw.vertices[i].position[3] == 0x3f800000u);
        }
        for (Word i = 0; i < draw.primitives.size(); ++i) {
            assert(draw.primitives[i].corners == 2);
            assert(draw.primitives[i].output_slots[0] == i * 2);
            assert(draw.primitives[i].output_slots[1] == i * 2 + 1);
        }
    }

    const R::GeometryStage unselected{.code = code,
                                      .input_corners = 3,
                                      .input_slot = 4,
                                      .output_slot = 8,
                                      .max_vertices = 4,
                                      .output_corners = 2,
                                      .raster_stream = 0,
                                      .output_stream_mask = stream_mask};
    const auto no_selected_stream =
        R::ExecuteGeometryStage(vertices, primitives, unselected, backend, false);
    assert(no_selected_stream.status == R::DrawStatus::Success);
    assert(no_selected_stream.vertices.empty() && no_selected_stream.primitives.empty());

    auto unselected_emit = code;
    bool replaced_stream = false;
    for (auto& inst : unselected_emit) {
        if (inst.op == Op::GeometryEmit) {
            inst.imm = (inst.imm & ~GeometryEmitStreamMask) | GeometryEmitStream(0);
            replaced_stream = true;
            break;
        }
    }
    assert(replaced_stream);
    auto rejected = unselected;
    rejected.code = unselected_emit;
    assert(R::ExecuteGeometryStage(vertices, primitives, rejected, backend, false).status ==
           R::DrawStatus::UnsupportedStage);

    const std::array<Instruction, 1> no_emit{{{Op::Halt}}};
    auto empty = unselected;
    empty.code = no_emit;
    empty.output_stream_mask = 1;
    const auto no_output = R::ExecuteGeometryStage(vertices, primitives, empty, backend, false);
    assert(no_output.status == R::DrawStatus::Success);
    assert(no_output.vertices.empty() && no_output.primitives.empty());
}

static void CheckGeometryStreamOutputExtraction() {
    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 6> inputs{
        R::VertexOutput{patch, {0x101u, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0x102u, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0x103u, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0x202u, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0x203u, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0x204u, 0, 0, 0x3f800000u}, {}},
    };
    const std::array<T::ReplayPrimitive, 2> primitives{{
        {patch, 13, 3, {0, 1, 2}, 2},
        {patch, 29, 3, {3, 4, 5}, 2},
    }};
    std::vector<Instruction> code{
        {Op::GeometryRead, 4, 0, 4, 0},
        {Op::VImm, 5, 0, 0, 0},
        {Op::VImm, 6, 0, 0, 0},
        {Op::VImm, 7, 0, 0, 0x3f800000u},
        {Op::VImm, 9, 0, 0, 0},
        {Op::VImm, 10, 0, 0, 0},
        {Op::VImm, 11, 0, 0, 0},
    };
    const auto append_emit = [&](Word stream, Word parameter, Word misc, Word mode) {
        code.push_back({Op::VImm, 8, 0, 0, parameter});
        code.push_back({Op::VImm, 9, 0, 0, parameter + 1});
        code.push_back({Op::VImm, 10, 0, 0, parameter + 2});
        code.push_back({Op::VImm, 11, 0, 0, parameter + 3});
        code.push_back({Op::VImm, 12, 0, 0, misc});
        code.push_back({Op::Export, 12, 15, 0, 0x07060504u});
        code.push_back({Op::Export, 13, 2, 0, 12u << 8});
        code.push_back({Op::Export, 32, 15, 0, 0x0b0a0908u});
        code.push_back({Op::GeometryEmit, 0, 0, 8, mode | GeometryEmitStream(stream)});
    };
    // The shader instruction order interleaves streams 2, 1, 2, 1. The
    // returned records retain each stream's emit order and sort streams by ID.
    append_emit(2, 210, 0, 2);
    append_emit(1, 110, 0, 2);
    append_emit(2, 211, 0, 3); // The GeometryEmit cut bit marks stream 2 emit 1.
    append_emit(1, 111, 1, 2); // MISC.y independently marks stream 1 emit 1.
    code.push_back({Op::Halt});

    constexpr Word stream_mask = (1u << 1) | (1u << 2);
    const R::GeometryStage stage{.code = code,
                                 .input_corners = 3,
                                 .output_targets = 1,
                                 .output_special_targets = GeometrySpecialMisc,
                                 .output_special_components = 2,
                                 .input_slot = 4,
                                 .output_slot = 8,
                                 .max_vertices = 2,
                                 .read_gs_cut_flag = true,
                                 .raster_stream = 0,
                                 .output_stream_mask = stream_mask};
    R::CpuDrawBackend backend;
    const auto result = R::ExecuteGeometryStage(inputs, primitives, stage, backend, false);
    assert(result.status == R::DrawStatus::Success);
    assert(result.vertices.empty() && result.primitives.empty());
    assert(result.stream_outputs.size() == 8);

    constexpr std::array expected_streams{1u, 1u, 2u, 2u};
    constexpr std::array expected_emits{0u, 1u, 0u, 1u};
    constexpr std::array expected_parameters{110u, 111u, 210u, 211u};
    for (Word record = 0; record < result.stream_outputs.size(); ++record) {
        const auto& output = result.stream_outputs[record];
        const Word primitive = record / 4;
        const Word within_primitive = record % 4;
        assert(output.primitive_index == primitive);
        assert(output.primitive_ordinal == (primitive == 0 ? 13u : 29u));
        assert(output.lane == primitive);
        assert(output.stream == expected_streams[within_primitive]);
        assert(output.emit_index == expected_emits[within_primitive]);
        assert(output.vertex.position[0] == (primitive == 0 ? 0x101u : 0x202u));
        assert(output.targets.size() == 3);
        assert(output.targets[0].target == 12 && output.targets[0].written == 15);
        assert(output.targets[0].values[0] == output.vertex.position[0]);
        assert(output.targets[1].target == 13 && output.targets[1].written == 2);
        assert(output.targets[2].target == 32 && output.targets[2].written == 15);
        assert(output.targets[2].values[0] == expected_parameters[within_primitive]);
        assert(output.vertex.parameters.size() == 1);
        assert(output.vertex.parameters[0].target == 32);
        assert(output.vertex.parameters[0].values[0] == expected_parameters[within_primitive]);
        const bool expected_cut = within_primitive == 1;
        assert(output.cut == expected_cut);
    }
}

static void CheckFinalPreRasterStreamIds() {
    R::DrawResult vertex_result;
    const std::array<R::VertexOutput, 3> vertices{};
    assert(R::CaptureSingleStreamIds(vertex_result, vertices, R::GraphicsOutputLayout::AllEnabled()));
    assert((vertex_result.streamout_streams == std::vector<Word>{0, 0, 0}));
    assert(vertex_result.streamout_records.size() == 3);
    assert(vertex_result.streamout_records[0].components.size() == 4);

    const std::array geometry_outputs{
        R::GeometryStreamOutput{.stream = 2, .emit_index = 0},
        R::GeometryStreamOutput{.stream = 1, .emit_index = 0,
                                .targets = {{32, 5, {0x11, 0, 0x33, 0}}}},
        R::GeometryStreamOutput{.stream = 2, .emit_index = 1},
    };
    R::DrawResult geometry_result;
    assert(R::CaptureGeometryStreamIds(geometry_result, geometry_outputs));
    assert((geometry_result.streamout_streams == std::vector<Word>{2, 1, 2}));
    assert(geometry_result.streamout_records.size() == 3);
    assert((geometry_result.streamout_records[1].components == std::vector<Word>{0x11, 0x33}));
}

static void CheckVertexStreamOutExportPacking() {
    R::VertexOutput vertex{};
    vertex.position = {1, 2, 3, 4};
    vertex.has_point_size = true;
    vertex.point_size = 5;
    vertex.has_edge_flag = true;
    vertex.edge_flag = true;
    vertex.has_layer = true;
    vertex.layer = 7;
    vertex.has_viewport_index = true;
    vertex.viewport_index = 9;
    vertex.clip_distance_mask = (1u << 0) | (1u << 3);
    vertex.clip_distances[0] = 10;
    vertex.clip_distances[3] = 13;
    vertex.parameters.push_back({32, 9, {20, 0, 22, 0}});
    const auto packed = R::PackVertexStreamOutTargets(
        vertex, R::GraphicsOutputLayout::AllEnabled());
    assert(packed && packed->size() == 12);
    assert((*packed)[0] == 1 && (*packed)[3] == 4);
    assert((*packed)[4] == 5 && (*packed)[5] == 1 && (*packed)[6] == 7 &&
           (*packed)[7] == 9);
    assert((*packed)[8] == 10 && (*packed)[9] == 13);
    assert((*packed)[10] == 20 && (*packed)[11] == 22);

    vertex.cull_distance_mask = 1;
    assert(!R::PackVertexStreamOutTargets(vertex, R::GraphicsOutputLayout::AllEnabled()));
    vertex.cull_distance_mask = 0;
    assert(!R::PackVertexStreamOutTargets(vertex, R::GraphicsOutputLayout::Create(false, false, false)));
}

static void CheckRectangleDistanceAdmission() {
    const auto bits = [](float value) { return std::bit_cast<Word>(value); };
    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {bits(0.f), bits(0.f), bits(0.f), bits(1.f)}, {}},
        R::VertexOutput{patch, {bits(1.f), bits(0.f), bits(0.f), bits(1.f)}, {}},
        R::VertexOutput{patch, {bits(0.f), bits(1.f), bits(0.f), bits(1.f)}, {}},
    };
    const R::Viewport viewport{1, 1, 1, 0, 0, 0};
    const auto accepted = R::SetupScreenRectangle(vertices, 2, viewport);
    assert(accepted.status == F::RasterStatus::Success);

    auto with_clip = vertices;
    for (auto& vertex : with_clip) {
        vertex.clip_distance_mask = 1;
        vertex.clip_distances[0] = bits(1.f);
    }
    assert(R::SetupScreenRectangle(with_clip, 2, viewport).status == F::RasterStatus::Success);
    with_clip[1].clip_distances[0] = bits(-1.f);
    const auto clipped_distance = R::SetupScreenRectangle(with_clip, 2, viewport);
    assert(clipped_distance.status == F::RasterStatus::Success &&
           !clipped_distance.triangles.empty());

    auto with_cull = vertices;
    for (auto& vertex : with_cull) {
        vertex.cull_distance_mask = 1;
        vertex.cull_distances[0] = bits(-1.f);
    }
    assert(R::SetupScreenRectangle(with_cull, 2, viewport).status == F::RasterStatus::Empty);

    std::array<std::array<double, 4>, 6> planes{};
    planes[0] = {1, 0, 0, 1};
    auto with_user_clip = vertices;
    R::ClipOptions options;
    options.user_clip_mask = 1;
    options.user_clip_planes = planes;
    assert(R::SetupScreenRectangle(with_user_clip, 2, viewport, options).status ==
           F::RasterStatus::Success);
    planes[0] = {1, 0, 0, -0.5};
    const auto clipped_user_plane = R::SetupScreenRectangle(with_user_clip, 2, viewport, options);
    assert(clipped_user_plane.status == F::RasterStatus::Success &&
           !clipped_user_plane.triangles.empty());

    auto overlapping = vertices;
    overlapping[0].clip_distance_mask = overlapping[0].cull_distance_mask = 1;
    assert(R::SetupScreenRectangle(overlapping, 2, viewport).status ==
           F::RasterStatus::InvalidInput);
    overlapping = vertices;
    overlapping[0].clip_distance_mask = 1u << 8;
    assert(R::SetupScreenRectangle(overlapping, 2, viewport).status ==
           F::RasterStatus::InvalidInput);
}

static void CheckVertexLayerKillConflict() {
    R::TriangleDrawPlan plan;
    R::VertexStage stage{};
    stage.read_render_target_index = true;
    stage.read_vertex_kill_flag = true;
    R::CpuDrawBackend backend;
    assert(R::EvaluateVertexStage(plan, stage, backend).status == R::DrawStatus::UnsupportedStage);

    const T::PatchIdentity patch{};
    const std::array<R::VertexOutput, 3> vertices{
        R::VertexOutput{patch, {0, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0x3f800000u, 0, 0, 0x3f800000u}, {}},
        R::VertexOutput{patch, {0, 0x3f800000u, 0, 0x3f800000u}, {}},
    };
    const std::array<T::ReplayPrimitive, 1> primitives{{{patch, 0, 3, {0, 1, 2}, 2}}};
    const std::vector<Instruction> code{{Op::Halt}};
    R::GeometryStage geometry{
        .code = code,
        .input_corners = 3,
        .input_special_targets = GeometrySpecialMisc,
        .output_special_targets = GeometrySpecialMisc,
        .input_special_components = 4,
        .output_special_components = 4,
        .input_slot = 4,
        .output_slot = 8,
        .max_vertices = 3,
        .read_render_target_index = true,
        .read_vertex_kill_flag = true,
    };
    assert(R::ExecuteGeometryStage(vertices, primitives, geometry, backend, false).status ==
           R::DrawStatus::UnsupportedStage);
}

static void CheckScheduledTessellation() {
    T::ReplayPlan plan;
    const T::PatchIdentity patch{};
    std::vector<R::TesContext> contexts;
    const std::array<Word, 4> first_payload{0, 1, 9, 1};
    const std::array<Word, 4> distinct_payload{0, 1, 10, 1};
    const R::OffchipBinding binding{{1, 0, 0, 0}, 4, 0};
    for (Word i = 0; i < 3; ++i) {
        plan.waves.push_back({patch, i * 2, 2, 3, 3});
        for (Word lane = 0; lane < 2; ++lane)
            plan.invocations.push_back({patch, i * 2 + lane, {}, i, lane});
        const auto payload = i == 2 ? std::span<const Word>{distinct_payload} :
                                     std::span<const Word>{first_payload};
        contexts.push_back({patch, i, {}, {}, R::OffchipContext{binding, payload}});
    }
    const Instruction code[]{
        {Op::VImm, 4, 0, 0, 0x3f800000},
        {Op::Export, 12, 15, 1, 0x04040100},
        {Op::Halt},
    };
    const R::TessellationStage stage{code, {}, contexts};
    const Instruction fs_code[]{{Op::Halt}};
    const R::FragmentStage fragment{fs_code};
    const F::Point center[]{{128, 128}};
    const R::DrawRasterState raster{{1, 1, 1, 0, 0, 0}, {}, {0, 0, 1, 1}, center, 1, 1, 1};
    const F::MergerState merger;
    std::array<F::SampleState, 1> framebuffer{};
    StageSchedulerProbe probe;
    const auto draw = R::ExecuteTessellatedTriangleDraw(plan, stage, fragment, raster, merger,
                                                       framebuffer, probe, false);
    assert(draw.status == R::DrawStatus::Success && draw.vertex_waves == 3 && probe.tes == 2);
}

static void CheckPrivateStageRollback() {
    std::vector<Instruction> code(R::DrawWaveSchedule::DefaultSlice + 1, {Op::Nop});
    code.push_back({Op::VMove, 1, 0, 0, 0});
    code.push_back({Op::Halt});
    std::array states{WorkgroupState{1, 0}, WorkgroupState{1, 0}};
    states[0].Waves()[0].SetVector(0, 0, 9);
    std::array checkpoints{std::vector<Word>{1}, std::vector<Word>{2}};
    const auto initial = checkpoints;
    const std::array groups{
        R::DrawPrivateStageGroup{&states[0], {}, {}, &checkpoints[0]},
        R::DrawPrivateStageGroup{&states[1], {}, {}, &checkpoints[1]},
    };
    R::CpuDrawBackend backend;
    assert(!backend.ExecutePrivateStageBatch(groups, code, static_cast<Word>(code.size())));
    assert(checkpoints == initial && !states[0].Waves()[0].vector_defined[1]);
    states[1].Waves()[0].SetVector(0, 0, 5);
    assert(backend.ExecutePrivateStageBatch(groups, code, static_cast<Word>(code.size())));
    for (std::size_t i = 0; i < states.size(); ++i) {
        assert(checkpoints[i].size() == Gpu::GroupWords(1, 0));
        assert(checkpoints[i][0] == static_cast<Word>(Status::Halted));
        assert(!states[i].Waves()[0].vector_defined[1]);
    }
}

int main() {
    CheckScheduledGeometry();
    CheckGeometryMiscCutFlag();
    CheckGeometrySpecialInput();
    CheckVertexAndTesOutputSlotLayouts();
    CheckGeometryOutputSlotLayouts();
    CheckGeometryOutputTopology();
    CheckGeometryRasterStreamSelection();
    CheckGeometryStreamOutputExtraction();
    CheckFinalPreRasterStreamIds();
    CheckVertexStreamOutExportPacking();
    CheckRectangleDistanceAdmission();
    CheckVertexLayerKillConflict();
    CheckScheduledTessellation();
    CheckPrivateStageRollback();
    CheckCrossStageAccessDomains();
    CheckCrossStageImageSubresources();
    CheckOverlappingImagePublication();
    CheckImageOrderingTrace();
    CheckCompressedImageTrace();
    CheckPreciseImageIntervalHistory();
    CheckImageAtomicReductionTrace();
    CheckIdenticalImageStores();
    CheckImmutableTracePolicy();
    CheckInstructionImageAliasOutput();
    CheckConvertedCrossStageImages();
    CheckCrossStageBufferCoherence();
    CheckDrawBufferOrderingTrace();
    CheckIdenticalBufferStores();
    CheckTraceWriteCoverage();
    CheckExactResourceCoherence();
    CheckRecordSnapshotIdentity();
    CheckSharedBufferWritePermissions();
    CheckImageAliasPublication();
    CheckDrawResourceAccesses();
    CheckMutableScratchResources();
    CheckVertexStorageEffects();
    CheckStencilExportsAndDepthBounds();
    CheckDrawWaveSchedule();
    CheckPostShaderDepthOrderAdmission();
    CheckPrimitiveLayerAndViewport();
    CheckDrawWaveSlicePublication();
    CheckCertifiedVertexSynchronization();
    CheckCertifiedDrawTransaction();
    CheckGwsPartitionLeases();
    CheckIndirectDrawArguments();
    CheckPointLineReplay();
    CheckPolygonDepthBias();
    CheckFaceSelectedPolygonMode();
    namespace Tex = Shader::Virtual::Texture;
    Tex::Block decoded{};
    // Red endpoint, green endpoint, and all four color selectors.
    const std::uint8_t bc1[] = {0x00,0xf8,0xe0,0x07,0xe4,0xe4,0xe4,0xe4};
    assert(Tex::DecodeBlock(Tex::BlockFormat::BC1Rgba,bc1,decoded));
    assert(decoded[0] == (Tex::Texel{1.f,0.f,0.f,1.f}));
    assert(decoded[1] == (Tex::Texel{0.f,1.f,0.f,1.f}));
    assert(decoded[2][0] == 2.f/3.f && decoded[3][1] == 2.f/3.f);
    const std::uint8_t transparent[] = {0,0,0xff,0xff,0xff,0xff,0xff,0xff};
    assert(Tex::DecodeBlock(Tex::BlockFormat::BC1Rgba,transparent,decoded));
    assert(decoded[0][3] == 0.f);
    assert(Tex::DecodeBlock(Tex::BlockFormat::BC1Rgb,transparent,decoded));
    assert(decoded[0][3] == 1.f);
    const std::uint8_t bc4[] = {128,127,0,0,0,0,0,0};
    assert(Tex::DecodeBlock(Tex::BlockFormat::BC4S,bc4,decoded));
    assert(decoded[0] == (Tex::Texel{-1.f,0.f,0.f,1.f}));
    std::array<std::uint32_t,3*2*4> edge{};
    assert(Tex::DecodeImage(Tex::BlockFormat::BC1Rgba,3,2,bc1,edge));
    assert(edge[0] == std::bit_cast<std::uint32_t>(1.f));
    assert(edge[4] == 0 && edge[5] == std::bit_cast<std::uint32_t>(1.f));
    assert(!Tex::DecodeImage(Tex::BlockFormat::BC1Rgba,5,2,bc1,edge));
    const Word indices[] = {0,1,2,3,0xffffffffu,0,1,2};
    R::TriangleDrawInput input;
    input.topology=R::Topology::TriangleStrip;input.indices=indices;
    input.restart=0xffffffffu;input.instance_count=2;input.base_instance=3;
    assert(R::BuildTriangleDraw(input).status==R::DrawStatus::UnverifiedTopology);
    input.strict=false;
    auto plan=R::BuildTriangleDraw(input);
    assert(plan.status==R::DrawStatus::Success&&plan.vertices.size()==8&&plan.primitives.size()==6);
    assert(plan.primitives[1].output_slots==(std::array<Word,3>{2,1,3}));
    assert(plan.primitives[1].provoking_slot==1);
    assert(plan.primitives[3].patch.instance==4);
    const Word fan[]={0,1,2,3};
    input.indices=fan;input.restart.reset();input.instance_count=1;
    input.topology=R::Topology::TriangleFan;
    auto fan_plan=R::BuildTriangleDraw(input);
    assert(fan_plan.primitives[1].output_slots==(std::array<Word,3>{0,2,3}));
    input.topology=R::Topology::TriangleStrip;
    plan=R::BuildTriangleDraw(input);
    const auto bits=[](float f){return std::bit_cast<Word>(f);};
    constexpr auto iv=OperandKind::Immediate,vv=OperandKind::Vector;
    const Instruction vs[]={
        {Op::VectorAlu,1,0,1,AluControl(AluFunction::And,vv,iv)},
        {Op::VectorCompare,0,1,0,CompareControl(5,false,false,vv,iv)},
        {Op::VectorAlu,4,bits(-1.f),bits(1.f),AluControl(AluFunction::Select,iv,iv)},
        {Op::VectorAlu,1,0,2,AluControl(AluFunction::And,vv,iv)},
        {Op::VectorCompare,0,1,0,CompareControl(5,false,false,vv,iv)},
        {Op::VectorAlu,5,bits(-1.f),bits(1.f),AluControl(AluFunction::Select,iv,iv)},
        {Op::VImm,6,0,0,bits(0.5f)},{Op::VImm,7,0,0,bits(1.f)},
        {Op::Export,12,15,0,0x07060504},
        {Op::VImm,8,0,0,bits(0.25f)},{Op::VImm,9,0,0,bits(0.75f)},
        {Op::Export,32,15,1,0x07060908},{Op::Halt}};
    const Instruction fs[]={
        {Op::SpecialMove,132,7,0},
        {Op::Interpolate,2,0,0,12u<<9},{Op::Interpolate,2,1,0,(12u<<9)|(1u<<7)},
        {Op::Interpolate,3,0,0,(12u<<9)|1u},{Op::Interpolate,3,1,0,(12u<<9)|(1u<<7)|1u},
        {Op::Interpolate,4,0,0,(12u<<9)|2u},{Op::Interpolate,4,1,0,(12u<<9)|(1u<<7)|2u},
        {Op::Interpolate,5,2,0,(12u<<9)|(2u<<7)|3u},
        {Op::Export,0,15,1,0x05040302},{Op::Halt}};
    const Word parameters[]={32};
    const R::VintrpAttribute attributes[]={{0,32,false}};
    const R::BarycentricInput bary[]={{0,1}};
    const R::BuiltinInput builtins[]={{6,R::FragmentBuiltin::PositionX},{7,R::FragmentBuiltin::Coverage}};
    const F::Point samples[]={{64,64},{192,64},{64,192},{192,192}};
    R::DrawRasterState raster{{4,4,1,4,4,0},{},{0,0,8,8},samples,15,8,8};
    F::MergerState merger;merger.targets[0].format=F::ColorFormat::Unorm8;
    merger.depth_format=F::DepthFormat::Float32;merger.depth_test=merger.depth_write=true;
    merger.depth_compare=F::Compare::Less;
    std::vector<F::SampleState> framebuffer(8*8*4);
    for(auto& pixel:framebuffer)pixel.depth=bits(1.f);
    R::CpuDrawBackend backend;
    const R::VertexStage vertex{vs,{},parameters,3,1,2};
    const R::FragmentStage fragment{fs,{},attributes,bary,builtins,7};
    const auto result=R::ExecuteTriangleDraw(plan,vertex,fragment,raster,merger,framebuffer,backend);
    assert(result.status==R::DrawStatus::Success&&result.vertex_waves==1);
    assert(result.sample_events==256&&result.passed==256);
    const F::RawColor expected{64,191,128,255};
    for(const auto& pixel:framebuffer)assert(pixel.colors[0]==expected&&pixel.depth==bits(0.5f));
    // Same raster and fragment program, but physical depth and color
    // surfaces have fewer slots than the logical coverage count. The
    // explicit profile captures complete coverage-to-slot assignments.
    for(Word color_slots:{1u,2u,4u})for(Word anchor_slots:{1u,2u,4u}) {
        F::EqaaFrame eqaa;
        eqaa.width=8;eqaa.height=8;eqaa.coverage=4;
        F::EqaaMap colors,anchors;
        colors.fill(F::UndefinedEqaaSlot);
        anchors.fill(F::UndefinedEqaaSlot);
        for(Word c=0;c<4;++c) {
            colors[c]=c%color_slots;
            anchors[c]=c%anchor_slots;
        }
        eqaa.colors[0]={color_slots,std::vector<F::EqaaMap>(64,colors),
                      std::vector<F::RawColor>(64*color_slots)};
        eqaa.depth={anchor_slots,std::vector<F::EqaaMap>(64,anchors),
                    std::vector<F::EqaaAnchor>(64*anchor_slots,{bits(1.f),0})};
        const auto initial=eqaa;
        const F::EqaaEpoch epoch{0,result.sample_events,{}};
        const auto draw=R::ExecuteEqaaTriangleDraw(plan,vertex,fragment,raster,merger,
            eqaa,std::span{&epoch,1},backend);
        assert(draw.status==R::DrawStatus::Success&&draw.passed==result.passed);
        assert(draw.sample_events==result.sample_events&&draw.vertex_waves==result.vertex_waves);
        for(const auto& color:eqaa.colors[0].storage)assert(color==expected);
        for(const auto& depth:eqaa.depth.storage)assert(depth.depth==bits(0.5f));
        const auto expanded=eqaa.Expand(merger);
        assert(expanded&&expanded->size()==framebuffer.size());
        for(Word i=0;i<expanded->size();++i) {
            assert((*expanded)[i].colors==framebuffer[i].colors);
            assert((*expanded)[i].depth==framebuffer[i].depth);
        }
        const auto resolved=F::ResolveEqaaPlane(eqaa,0,F::ColorFormat::Unorm8);
        assert(resolved&&resolved->size()==64);
        for(const auto& color:*resolved)assert(color==expected);
        eqaa=initial;
        auto invalid=epoch;
        invalid.event_count--;
        assert(R::ExecuteEqaaTriangleDraw(plan,vertex,fragment,raster,merger,
            eqaa,std::span{&invalid,1},backend).status==R::DrawStatus::MergeFailed);
        assert(eqaa==initial);
        auto invalid_raster=raster;
        invalid_raster.width++;
        assert(R::ExecuteEqaaTriangleDraw(plan,vertex,fragment,invalid_raster,merger,
            eqaa,std::span{&epoch,1},backend).status==R::DrawStatus::InvalidInput);
        assert(eqaa==initial);
    }
    // Compare full sample-rate replay with independently dispatched pixel-rate
    // draws that evaluate interpolation at each fixed sample position.
    const Instruction sample_fs[] = {
        {Op::VImm, 2, 0, 0, bits(0.f)}, {Op::VImm, 3, 0, 0, bits(1.f)},
        {Op::Export, 0, 15, 1, 0x03020100u}, {Op::Halt}};
    R::BarycentricInput sample_bary[] = {
        {0, 1, F::Interpolation::Linear, R::SampleLocation::Sample, 0}};
    const R::FragmentStage sample_fragment{sample_fs, {}, {}, sample_bary, {}, 0};
    auto sample_merger = merger;
    sample_merger.depth_test = sample_merger.depth_write = false;
    sample_merger.targets[0].format = F::ColorFormat::Float32;
    auto sample_raster = raster;
    sample_raster.sample_rate = true;
    std::vector<F::SampleState> sample_frame(8 * 8 * 4);
    const auto sample_result = R::ExecuteTriangleDraw(plan, vertex, sample_fragment,
        sample_raster, sample_merger, sample_frame, backend);
    assert(sample_result.status == R::DrawStatus::Success && sample_result.passed == 256);
    assert(sample_result.fragment_waves > result.fragment_waves);
    bool distinct = false;
    for (Word s = 0; s < 4; ++s) {
        sample_bary[0].sample = s;
        std::vector<F::SampleState> reference(8 * 8 * 4);
        const auto fixed = R::ExecuteTriangleDraw(plan, vertex, sample_fragment, raster,
            sample_merger, reference, backend);
        assert(fixed.status == R::DrawStatus::Success && fixed.passed == 256);
        for (std::size_t i = s; i < reference.size(); i += 4) {
            assert(sample_frame[i].colors == reference[i].colors);
            distinct |= sample_frame[i].colors != sample_frame[i - s].colors;
        }
    }
    assert(distinct);
    auto before_sample_failure = sample_frame;
    R::DrawLimits sample_limits;
    sample_limits.quads = 1;
    assert(R::ExecuteTriangleDraw(plan, vertex, sample_fragment, sample_raster, sample_merger,
        sample_frame, backend, sample_limits).status == R::DrawStatus::CapacityExceeded);
    for (std::size_t i = 0; i < sample_frame.size(); ++i)
        assert(sample_frame[i].colors == before_sample_failure[i].colors);

    const R::BuiltinInput sample_position[] = {
        {0, R::FragmentBuiltin::PositionX, R::SampleLocation::Sample},
        {1, R::FragmentBuiltin::PositionY, R::SampleLocation::Sample}};
    const R::FragmentStage position_fragment{sample_fs, {}, {}, {}, sample_position, 0};
    std::vector<F::SampleState> position_frame(8 * 8 * 4);
    const auto position_result = R::ExecuteTriangleDraw(plan, vertex, position_fragment,
        sample_raster, sample_merger, position_frame, backend);
    assert(position_result.status == R::DrawStatus::Success && position_result.passed == 256);
    for (Word y = 0; y < 8; ++y) {
        for (Word x = 0; x < 8; ++x) {
            for (Word s = 0; s < 4; ++s) {
                const auto& c = position_frame[(y * 8 + x) * 4 + s].colors[0];
                assert(c[0] == bits(float(x) + float(samples[s].x) / F::Subpixel));
                assert(c[1] == bits(float(y) + float(samples[s].y) / F::Subpixel));
            }
        }
    }
    const R::BuiltinInput ulc_position[] = {
        {0, R::FragmentBuiltin::PositionX, R::SampleLocation::Center, true},
        {1, R::FragmentBuiltin::PositionY, R::SampleLocation::Center, true}};
    auto ulc_fragment = position_fragment;
    ulc_fragment.builtins = ulc_position;
    const auto ulc_result = R::ExecuteTriangleDraw(plan, vertex, ulc_fragment, raster,
        sample_merger, position_frame, backend);
    assert(ulc_result.status == R::DrawStatus::Success && ulc_result.passed == 256);
    for (Word i = 0; i < position_frame.size(); ++i) {
        assert(position_frame[i].colors[0][0] == bits(float((i / 4) % 8)));
        assert(position_frame[i].colors[0][1] == bits(float(i / 32)));
    }

    // Alpha coverage masks must gate depth/stencil as well as color writes.
    auto alpha_raster = raster;
    alpha_raster.alpha_coverage.enabled = true;
    const Instruction alpha_fs[] = {
        {Op::VImm, 0, 0, 0, bits(1.f)}, {Op::VImm, 1, 0, 0, bits(0.f)},
        {Op::Export, 0, 15, 1, 0x01000000u}, {Op::Halt}};
    auto alpha_code = std::to_array(alpha_fs);
    const R::FragmentStage alpha_fragment{alpha_code, {}, {}, {}, {}, 0};
    auto alpha_frame = framebuffer;
    for (auto& sample : alpha_frame)
        sample.depth = bits(1.f);
    const auto alpha_zero = R::ExecuteTriangleDraw(plan, vertex, alpha_fragment, alpha_raster,
        merger, alpha_frame, backend);
    assert(alpha_zero.status == R::DrawStatus::Success && alpha_zero.passed == 0);
    for (const auto& sample : alpha_frame)
        assert(sample.depth == bits(1.f) && sample.colors[0] == expected);
    alpha_code[1].imm = bits(0.5f);
    const auto alpha_unknown = R::ExecuteTriangleDraw(plan, vertex, alpha_fragment, alpha_raster,
        merger, alpha_frame, backend);
    assert(alpha_unknown.status == R::DrawStatus::UnsupportedStage);
    for (const auto& sample : alpha_frame)
        assert(sample.depth == bits(1.f) && sample.colors[0] == expected);
    F::AlphaCoverageProfile alpha_profile;
    alpha_profile.samples = 4;
    for (auto& thresholds : alpha_profile.threshold)
        thresholds = {0.25f, 0.75f, 0.25f, 0.75f};
    alpha_raster.alpha_coverage.profile = &alpha_profile;
    const auto alpha_half = R::ExecuteTriangleDraw(plan, vertex, alpha_fragment, alpha_raster,
        merger, alpha_frame, backend);
    assert(alpha_half.status == R::DrawStatus::Success && alpha_half.passed == 128);
    for (Word i = 0; i < alpha_frame.size(); ++i) {
        assert(alpha_frame[i].depth == bits(i % 2 ? 1.f : 0.5f));
        assert(alpha_frame[i].colors[0] ==
               (i % 2 ? expected : F::RawColor{255, 255, 255, 128}));
    }
    auto sample_alpha_raster = alpha_raster;
    sample_alpha_raster.sample_rate = true;
    sample_alpha_raster.sample_iterations = 4;
    auto sample_alpha_frame = framebuffer;
    for (auto& sample : sample_alpha_frame)
        sample.depth = bits(1.f);
    const auto sample_alpha = R::ExecuteTriangleDraw(
        plan, vertex, alpha_fragment, sample_alpha_raster, merger, sample_alpha_frame, backend);
    assert(sample_alpha.status == R::DrawStatus::Success && sample_alpha.passed == 128);
    for (Word i = 0; i < sample_alpha_frame.size(); ++i) {
        const bool covered = (i % 4) % 2 == 0;
        assert(sample_alpha_frame[i].depth == bits(covered ? 0.5f : 1.f));
        assert(sample_alpha_frame[i].colors[0] ==
               (covered ? F::RawColor{255, 255, 255, 128} : expected));
    }

    auto next_vs = std::to_array(vs);
    next_vs[9] = {Op::VMove, 8, 0, 1};
    const Word next_user[] = {bits(1.f)};
    const R::VertexStage next_vertex{next_vs, next_user, parameters, 3, 1, 2};
    const R::TriangleDrawSubmission draws[] = {{plan, vertex}, {plan, next_vertex}};
    auto batch_frame = framebuffer;
    for (auto& sample : batch_frame)
        sample.depth = bits(1.f);
    auto batch_merger = merger;
    batch_merger.depth_compare = F::Compare::LessEqual;
    const auto batch = R::ExecuteTriangleDrawBatch(draws, fragment, raster, batch_merger,
                                                  batch_frame, backend);
    assert(batch.status == R::DrawStatus::Success && batch.vertex_waves == 2 &&
           batch.sample_events == 512 && batch.passed == 512);
    for (const auto& sample : batch_frame)
        assert(sample.colors[0] == (F::RawColor{255, 191, 128, 255}));

    // Records sharing a canonical mutable resource must observe the prior
    // record's writes even though descriptor-fault contexts are independent.
    const std::array<Word,4> counter_descriptor{0x1000,0,16,0};
    std::array<Word,4> counter{11,22,33,44};
    const Gpu::RawBinding counter_binding{counter_descriptor,0,4,0,
        ResourceKind::Buffer,false,true};
    std::vector<Instruction> counter_vs{
        {Op::VImm,20,0,0,1},
        {Op::BufferAtomic32,20,0,0,BufferAddress::NoVector|
            (Word(AtomicFunction::Add)<<13)}
    };
    counter_vs.insert(counter_vs.end(),std::begin(vs),std::end(vs));
    R::VertexStage record_a{counter_vs,counter_descriptor,parameters,3,1,2,
        {std::span{&counter_binding,1},counter,counter,100u}};
    auto record_b=record_a;
    record_b.resources.capture_context=108u;
    const R::TriangleDrawSubmission counter_draws[]={{plan,record_a},{plan,record_b}};
    auto counter_frame=framebuffer;
    for(auto& sample:counter_frame)sample.depth=bits(1.f);
    const auto counter_result=R::ExecuteTriangleDrawBatch(
        counter_draws,fragment,raster,batch_merger,counter_frame,backend);
    assert(counter_result.status==R::DrawStatus::Success);
    assert(counter[0]==11+2*plan.vertices.size());
    assert(counter[1]==22&&counter[2]==33&&counter[3]==44);
    const auto before_failure = batch_frame;
    auto undefined_vertex = next_vertex;
    undefined_vertex.user_data = {};
    const R::TriangleDrawSubmission invalid_draws[] = {{plan, vertex}, {plan, undefined_vertex}};
    assert(R::ExecuteTriangleDrawBatch(invalid_draws, fragment, raster, batch_merger,
                                      batch_frame, backend)
               .status == R::DrawStatus::ShaderFailed);
    R::DrawLimits batch_limits;
    batch_limits.events = 511;
    assert(R::ExecuteTriangleDrawBatch(draws, fragment, raster, batch_merger,
                                      batch_frame, backend, batch_limits)
               .status == R::DrawStatus::CapacityExceeded);
    batch_limits.events = 512;
    batch_limits.vertices = plan.vertices.size() * 2 - 1;
    assert(R::ExecuteTriangleDrawBatch(draws, fragment, raster, batch_merger,
                                      batch_frame, backend, batch_limits)
               .status == R::DrawStatus::CapacityExceeded);
    for (std::size_t i = 0; i < batch_frame.size(); ++i) {
        assert(batch_frame[i].colors == before_failure[i].colors);
        assert(batch_frame[i].depth == before_failure[i].depth);
        assert(batch_frame[i].stencil == before_failure[i].stencil);
    }

    // Explicit MRTZ depth and sample mask: only samples 0 and 2 may write.
    const Instruction fs_mrtz[] = {
        {Op::VImm, 0, 0, 0, bits(0.125f)},
        {Op::VImm, 1, 0, 0, 5},
        {Op::Export, 8, 5, 0, 0x00010000u},
        {Op::VImm, 2, 0, 0, bits(1.f)},
        {Op::Export, 0, 15, 1, 0x02020202u},
        {Op::Halt},
    };
    const R::FragmentStage mrtz{fs_mrtz, {}, {}, {}, {}, 0, {true, true, 2}};
    auto masked = framebuffer;
    const auto masked_draw = R::ExecuteTriangleDraw(plan, vertex, mrtz, raster, merger, masked,
                                                    backend);
    assert(masked_draw.status == R::DrawStatus::Success && masked_draw.passed == 128);
    for (Word i = 0; i < masked.size(); ++i) {
        if ((i % 4) == 0 || (i % 4) == 2) {
            assert(masked[i].depth == bits(0.125f));
            assert(masked[i].colors[0] == (F::RawColor{255, 255, 255, 255}));
        } else {
            assert(masked[i].depth == bits(0.5f) && masked[i].colors[0] == expected);
        }
    }
    const R::FragmentStage invalid_mrtz{fs_mrtz, {}, {}, {}, {}, 0, {true, false, 0}};
    assert(R::ExecuteTriangleDraw(plan, vertex, invalid_mrtz, raster, merger, masked, backend)
               .status == R::DrawStatus::UnsupportedStage);
    // Read-only scalar buffer exports are accepted, stores are not.
    const std::array<Word,4> descriptor{0,0,16,0};
    const Word colors[] = {bits(0.25f),bits(0.75f),bits(0.5f),bits(1.f)};
    const Gpu::RawBinding binding{descriptor,0,4,0};
    const Instruction read_fs[] = {
        {Op::ScalarBufferRead,4,0,0,4},
        {Op::VMove,0,4,1},{Op::VMove,1,5,1},{Op::VMove,2,6,1},{Op::VMove,3,7,1},
        {Op::Export,0,15,1,0x03020100u},{Op::Halt}};
    const R::FragmentStage read_stage{read_fs,descriptor,{},{},{},0,{},
                                      {std::span{&binding,1},colors}};
    auto read_frame = framebuffer;
    for (auto& sample : read_frame)
        sample.depth = bits(1.f);
    assert(R::ExecuteTriangleDraw(plan,vertex,read_stage,raster,merger,read_frame,backend)
               .status == R::DrawStatus::Success);
    for (const auto& sample : read_frame)
        assert(sample.colors[0] == expected);
    auto missing = read_stage;
    missing.resources = {};
    assert(R::ExecuteTriangleDraw(plan,vertex,missing,raster,merger,read_frame,backend)
               .status == R::DrawStatus::UnsupportedStage);
    const Instruction store[] = {{Op::BufferTransfer,0,0,0,32768u},{Op::Halt}};
    assert(!R::ReplayShaderAdmissible(store,true,{},true));
    // Mixed-format MRTs and a depth-only draw share one ordered sample transaction.
    const Instruction multi_fs[] = {
        {Op::VImm,0,0,0,bits(0.25f)}, {Op::VImm,1,0,0,bits(0.5f)},
        {Op::VImm,2,0,0,bits(0.75f)}, {Op::VImm,3,0,0,bits(1.f)},
        {Op::Export,0,15,0,0x03020100u}, {Op::Export,1,15,1,0x03020100u},
        {Op::Halt}};
    const R::FragmentStage multi_stage{multi_fs,{},{},{},{},0};
    auto mixed_merger = merger;
    mixed_merger.targets[1].format = F::ColorFormat::Float32;
    mixed_merger.targets[0].write_mask = 5;
    auto mixed_frame = framebuffer;
    for (auto& sample : mixed_frame)
        sample.depth = bits(1.f);
    assert(R::ExecuteTriangleDraw(plan,vertex,multi_stage,raster,mixed_merger,mixed_frame,backend)
               .status == R::DrawStatus::Success);
    for (const auto& sample : mixed_frame) {
        assert(sample.colors[0] == (F::RawColor{64,191,191,255}));
        assert(sample.colors[1] == (F::RawColor{bits(0.25f),bits(0.5f),bits(0.75f),bits(1.f)}));
        assert(sample.depth == bits(0.5f));
    }
    mixed_merger.targets = {};
    mixed_merger.depth_format = F::DepthFormat::Unorm16;
    for (auto& sample : mixed_frame)
        sample.depth = 65535;
    assert(R::ExecuteTriangleDraw(plan,vertex,multi_stage,raster,mixed_merger,mixed_frame,backend)
               .status == R::DrawStatus::Success);
    for (const auto& sample : mixed_frame)
        assert(sample.depth == 32768);
    static_assert(R::ExpandHalf(0x0001u) == 0x33800000u);
    static_assert(R::ExpandHalf(0x8000u) == 0x80000000u);
    static_assert(R::ExpandHalf(0x7c00u) == 0x7f800000u);
    static_assert(R::ExpandHalf(0x3c00u) == 0x3f800000u);
    const Instruction packed_fs[] = {
        {Op::VImm,0,0,0,0x3a003400u}, {Op::VImm,1,0,0,0x3c003800u},
        {Op::Export,0,5,1,0x00010000u}, {Op::Halt}};
    const R::FragmentStage packed_stage{packed_fs,{},{},{},{},0,{false,false,0,1}};
    auto packed_frame = framebuffer;
    for (auto& sample : packed_frame)
        sample.depth = bits(1.f);
    assert(R::ExecuteTriangleDraw(plan,vertex,packed_stage,raster,merger,packed_frame,backend)
               .status == R::DrawStatus::Success);
    for (const auto& sample : packed_frame)
        assert(sample.colors[0] == expected);
    const Instruction normalized_fs[] = {
        {Op::VImm,0,0,0,0x80004000u}, {Op::VImm,1,0,0,0xffffc000u},
        {Op::Export,0,5,1,0x00010000u}, {Op::Halt}};
    auto normalized_stage = packed_stage;
    normalized_stage.code = normalized_fs;
    normalized_stage.exports.packed_fp16_targets = 0;
    normalized_stage.exports.packed_unorm16_targets = 1;
    auto normalized_merge = merger;
    normalized_merge.targets[0].format = F::ColorFormat::Unorm16;
    normalized_merge.depth_test = normalized_merge.depth_write = false;
    assert(R::ExecuteTriangleDraw(plan,vertex,normalized_stage,raster,normalized_merge,
                                  packed_frame,backend).status == R::DrawStatus::Success);
    for (const auto& sample : packed_frame)
        assert(sample.colors[0] == (F::RawColor{0x4000,0x8000,0xc000,0xffff}));
    normalized_stage.exports.packed_unorm16_targets = 0;
    normalized_stage.exports.packed_snorm16_targets = 1;
    normalized_merge.targets[0].format = F::ColorFormat::Snorm16;
    assert(R::ExecuteTriangleDraw(plan,vertex,normalized_stage,raster,normalized_merge,
                                  packed_frame,backend).status == R::DrawStatus::Success);
    for (const auto& sample : packed_frame)
        assert(sample.colors[0] == (F::RawColor{0x4000,0x8001,0xc000,0xffff}));

    const Instruction dual_fs[] = {
        {Op::VImm,0,0,0,bits(1.f)}, {Op::VImm,1,0,0,bits(0.25f)},
        {Op::Export,0,15,0,0}, {Op::Export,1,15,1,0x01010101u}, {Op::Halt}};
    const R::FragmentStage dual_stage{dual_fs,{},{},{},{},0,{false,false,0,0,true}};
    auto dual_merge = normalized_merge;
    dual_merge.targets[0].format = F::ColorFormat::Float32;
    dual_merge.targets[0].blend = true;
    dual_merge.targets[0].rgb = {F::BlendFactor::Src1Alpha,F::BlendFactor::Zero,F::BlendOp::Add};
    assert(R::ExecuteTriangleDraw(plan,vertex,dual_stage,raster,dual_merge,
                                  packed_frame,backend).status == R::DrawStatus::Success);
    for (const auto& sample : packed_frame) {
        assert(sample.colors[0] == (F::RawColor{bits(0.25f),bits(0.25f),bits(0.25f),bits(0.25f)}));
        assert(sample.colors[1] == F::RawColor{});
    }
    auto missing_dual = dual_stage;
    missing_dual.code = std::span{dual_fs}.first(3);
    const auto saved_dual = packed_frame;
    assert(R::ExecuteTriangleDraw(plan,vertex,missing_dual,raster,dual_merge,
                                  packed_frame,backend).status != R::DrawStatus::Success);
    for (std::size_t i=0; i<packed_frame.size(); ++i)
        assert(packed_frame[i].colors == saved_dual[i].colors);
    // Distinct stencil test and replacement references must not collapse
    // to Vulkan's single dynamic reference value.
    auto stencil_merger = merger;
    stencil_merger.stencil_test = true;
    stencil_merger.front.compare = F::Compare::Equal;
    stencil_merger.front.test_ref = 3;
    stencil_merger.front.op_ref = 12;
    stencil_merger.front.pass = F::StencilOp::ReplaceOp;
    stencil_merger.front.fail = F::StencilOp::Invert;
    auto stencil_frame = framebuffer;
    for (Word i = 0; i < stencil_frame.size(); ++i) {
        stencil_frame[i].depth = bits(1.f);
        stencil_frame[i].stencil = i % 2 == 0 ? 3 : 5;
    }
    assert(R::ExecuteTriangleDraw(plan,vertex,multi_stage,raster,stencil_merger,stencil_frame,
                                  backend).status == R::DrawStatus::Success);
    for (Word i = 0; i < stencil_frame.size(); ++i) {
        assert(stencil_frame[i].stencil == (i % 2 == 0 ? 12 : 250));
    }
    const Word patch_indices[] = {5,5,7,8,9,10};
    R::TriangleDrawInput patch_input;
    patch_input.strict = false;
    patch_input.indices = patch_indices;
    patch_input.base_vertex = -1;
    patch_input.instance_count = 2;
    const auto patch_plan = R::BuildPatchDraw(patch_input,3);
    assert(patch_plan.status == R::DrawStatus::Success && patch_plan.patches.size() == 4);
    assert(patch_plan.patches[0].vertices == (std::vector<Word>{4,4,6}));
    assert(patch_plan.patches[3].identity.instance == 1 && patch_plan.patches[3].identity.patch == 1);
    const auto ls_inputs = R::BuildLocalInputs(patch_plan.patches[3],{},3);
    const auto hs_inputs = R::BuildHullInputs(patch_plan.patches[3],{},3,128);
    assert(ls_inputs && hs_inputs && ls_inputs->size() == 9 && hs_inputs->size() == 7);
    const auto ls_group = R::PreparePatchGroup({{},3,*ls_inputs},0,{});
    const auto hs_group = R::PreparePatchGroup({{},3,*hs_inputs},0,{});
    assert(ls_group && hs_group && ls_group->Waves()[0].vgpr[3][0] == 1 &&
           !ls_group->Waves()[0].vector_defined[2] && hs_group->Waves()[0].vgpr[1][2] == 512);
    auto original=framebuffer;
    R::DrawLimits limits;limits.events=3;
    assert(R::ExecuteTriangleDraw(plan,vertex,fragment,raster,merger,framebuffer,backend,limits).status==
           R::DrawStatus::CapacityExceeded);
    for(Word i=0;i<framebuffer.size();++i)
        assert(framebuffer[i].colors==original[i].colors&&framebuffer[i].depth==original[i].depth);
    std::cout<<"Virtual indexed/instanced graphics draw: "<<result.sample_events
             <<" multisample events verified\n";
}
