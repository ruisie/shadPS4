// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/fragment_quad.h"

using namespace Shader::Fragment;
static Vertex V(int x, int y, double rw = 1.0) {
    return {{x * Subpixel, y * Subpixel}, rw, 0.5};
}

int main() {
    std::size_t checks = 0;
    assert(SolidLineStipple(0x5a03ffffu, 0));
    assert(SolidLineStipple(0x1000ffffu, 1u << 3));
    assert(!SolidLineStipple(0x5a03fffeu, 0));
    assert(!SolidLineStipple(0x0000ffffu, 1u << 2));
    assert(!SolidLineStipple(0x0000ffffu, 1u << 4));
    assert(!SolidLineStipple(0x1000ffffu | (1u << 24), 0));
    assert(!SolidLineStipple(0x0000ffffu, 1u << 5));
    const SampleLine endpoint_line{{128, 128}, {4 * Subpixel + 128, 128}, false};
    assert(endpoint_line.Contains({128, 128}));
    assert(endpoint_line.Contains({3 * Subpixel + 128, 128}));
    assert(!endpoint_line.Contains({4 * Subpixel + 128, 128}));
    auto patterned_line = endpoint_line;
    patterned_line.stipple = {true, 0x0005u, 1, false};
    assert(patterned_line.StipplePasses({128, 128}));
    assert(!patterned_line.StipplePasses({Subpixel + 128, 128}));
    assert(patterned_line.StipplePasses({2 * Subpixel + 128, 128}));
    assert(!patterned_line.StipplePasses({3 * Subpixel + 128, 128}));
    patterned_line.stipple = {true, 0x0001u, 2, false};
    assert(patterned_line.StipplePasses({Subpixel + 128, 128}));
    assert(!patterned_line.StipplePasses({2 * Subpixel + 128, 128}));
    patterned_line.stipple = {true, 0x8001u, 1, true};
    assert(patterned_line.StipplePasses({128, 128}));
    assert(!patterned_line.StipplePasses({Subpixel + 128, 128}));
    assert(!patterned_line.StipplePasses({2 * Subpixel + 128, 128}));
    assert(!patterned_line.StipplePasses({3 * Subpixel + 128, 128}));
    auto inclusive_endpoint = endpoint_line;
    inclusive_endpoint.include_last = true;
    assert(inclusive_endpoint.Contains({4 * Subpixel + 128, 128}));
    auto reversed_endpoint_line = endpoint_line;
    std::swap(reversed_endpoint_line.first, reversed_endpoint_line.last);
    assert(reversed_endpoint_line.Contains({4 * Subpixel + 128, 128}));
    assert(!reversed_endpoint_line.Contains({128, 128}));

    // The transformed diamond is open: exact side and corner tangencies do
    // not create a sample, even when the endpoint flag is enabled.
    const SampleLine side_tangent{{0, Subpixel}, {6 * Subpixel, Subpixel}, true};
    assert(!side_tangent.Contains({Subpixel / 2, Subpixel / 2}));
    const SampleLine endpoint_tangent{{0, Subpixel / 2}, {Subpixel, Subpixel / 2}, true};
    assert(!endpoint_tangent.Contains({3 * Subpixel / 2, Subpixel / 2}));
    const SampleLine zero_length{{0, 0}, {0, 0}, true};
    const SampleLine zero_width{{0, 0}, {Subpixel, 0}, false, 0};
    assert(!zero_length.Contains({128, 128}));
    assert(!zero_width.Contains({128, 128}));
    std::array<std::array<Word, 4>, 4> packed{};
    for (auto& pixel : packed)
        pixel[0] = 0x7f0834f1u;
    packed[1][0] = 0x0000008fu;
    packed[2][1] = 0x00004321u;
    packed[3][0] ^= 1u << 16;
    const auto msaa = DecodeQuadSamplePositions(packed, 4);
    assert(msaa);
    const Point expected_positions[] = {{144, 112}, {192, 176}, {0, 128}, {112, 240}};
    for (Word i = 0; i < 4; ++i) {
        assert((*msaa)[i].x == expected_positions[i].x);
        assert((*msaa)[i].y == expected_positions[i].y);
        ++checks;
    }
    assert((*msaa)[4].x == 112 && (*msaa)[4].y == 0);
    assert((*msaa)[8].x == 144 && (*msaa)[8].y == 112);
    assert((*msaa)[14].x == 16 && (*msaa)[14].y == 128);
    const auto eight = DecodeQuadSamplePositions(packed, 8);
    assert(eight && (*eight)[20].x == 144 && (*eight)[20].y == 160);
    assert(DecodeQuadSamplePositions(packed, 2));
    assert(!DecodeQuadSamplePositions(packed, 3));
    assert(!DecodeQuadSamplePositions(packed, 0));
    assert(!DecodeQuadSamplePositions(packed, 32));

    assert(DecodeQuadSampleMasks({0xaaaa, 0x5555, 0, 0xffff}, 2) ==
           (QuadSampleMasks{2, 1, 0, 3}));
    assert(DecodeQuadSampleMasks({0x8080, 0x0303, 0x1111, 0}, 8) ==
           (QuadSampleMasks{0x80, 0x03, 0x11, 0}));
    assert(!DecodeQuadSampleMasks({0x8080, 0x0303, 0x0011, 0}, 8));
    assert(!DecodeQuadSampleMasks({0xffff, 0xffff, 0xffff, 0xffff}, 3));

    const Point samples[] = {{128, 128}, {64, 64}, {192, 64}, {64, 192}, {192, 192}};
    for (int size = 2; size <= 32; size += 2) {
        for (int offset : {-4, 0, 4}) {
            const auto a = SetupTriangle({V(offset, offset), V(offset + size, offset),
                                          V(offset + size, offset + size)}, 0);
            const auto b = SetupTriangle({V(offset, offset), V(offset + size, offset + size),
                                          V(offset, offset + size)}, 2);
            assert(a && b);
            const Scissor clip{offset, offset, offset + size, offset + size};
            for (int y = offset; y < offset + size; y += 2) {
                for (int x = offset; x < offset + size; x += 2) {
                    const auto qa = RasterizeQuad(*a, {}, x, y, clip, samples, 31);
                    const auto qb = RasterizeQuad(*b, {}, x, y, clip, samples, 31);
                    assert(qa.status != RasterStatus::InvalidInput);
                    assert(qb.status != RasterStatus::InvalidInput);
                    for (Word l = 0; l < 4; ++l) {
                        const auto ca = qa.quad.lanes[l].coverage;
                        const auto cb = qb.quad.lanes[l].coverage;
                        assert((ca & cb) == 0 && (ca | cb) == 31);
                        checks += 5;
                    }
                }
            }
        }
    }
    const auto tri = SetupTriangle({V(0, 0, 1), V(2, 0, 0.5), V(0, 2, 0.25)}, 2);
    assert(tri);
    const auto invalid_line = RasterizeQuad(*tri, {}, 0, 0, {0, 0, 2, 2}, samples, 1,
        {}, AllQuadSamples, nullptr, false, nullptr, &zero_width);
    assert(invalid_line.status == RasterStatus::InvalidInput);
    const Point p{128, 128};
    const std::array<double, 3> attrs{2, 4, 8};
    assert(*Interpolate(*tri, p, attrs, Interpolation::Flat) == 8);
    assert(*Interpolate(*tri, p, attrs, Interpolation::Linear) == 4);
    assert(std::abs(*Interpolate(*tri, p, attrs, Interpolation::Perspective) - 2.0 / 0.6875) <
           1e-12);
    const auto reversed = SetupTriangle({V(0, 0, 1), V(0, 2, 0.25), V(2, 0, 0.5)}, 1);
    assert(reversed && !reversed->positive_winding);
    assert(*Interpolate(*reversed, p, {2, 8, 4}, Interpolation::Linear) == 4);
    assert(*Interpolate(*reversed, p, {2, 8, 4}, Interpolation::Flat) == 8);
    const auto quad = RasterizeQuad(*tri, {}, 0, 0, {0, 0, 1, 1}, samples, 1);
    assert(quad.status == RasterStatus::Success && quad.quad.covered == 1);
    assert(quad.quad.helpers == 14);
    assert(quad.quad.lanes[3].center_weights[0] < 0);
    const std::array<Point, 8> by_lane{{{64, 64}, {192, 192}, {64, 64}, {192, 192},
                                        {192, 192}, {64, 64}, {64, 64}, {192, 192}}};
    const auto patterned = RasterizeQuad(*tri, {}, 0, 0, {0, 0, 2, 2},
                                         std::span{by_lane}.first(2), 3, by_lane);
    assert(patterned.status == RasterStatus::Success && patterned.quad.covered == 7);
    const std::array<Word, 4> parity_coverage{3, 1, 2, 0};
    for (Word lane = 0; lane < 4; ++lane) {
        assert(patterned.quad.lanes[lane].coverage == parity_coverage[lane]);
        checks += 2;
    }
    assert(RasterizeQuad(*tri, {}, 0, 0, {0, 0, 2, 2}, std::span{by_lane}.first(2), 3,
                         std::span{by_lane}.first(7)).status == RasterStatus::InvalidInput);
    const auto priority = DecodeCentroidPriority(0x01010101u, 2);
    assert(priority && (*priority)[0] == 1 && (*priority)[1] == 0);
    assert(!DecodeCentroidPriority(0x11, 2));
    assert(!DecodeCentroidPriority(0x20, 2));
    assert(!DecodeCentroidPriority(0, 3));
    const auto centroid_after = RasterizeQuad(*tri, {}, 0, 0, {0, 0, 2, 2},
        std::span{by_lane}.first(2), 1, by_lane, AllQuadSamples, &*priority, true);
    const auto centroid_before = RasterizeQuad(*tri, {}, 0, 0, {0, 0, 2, 2},
        std::span{by_lane}.first(2), 1, by_lane, AllQuadSamples, &*priority, false);
    assert(centroid_after.status == RasterStatus::Success);
    assert(centroid_before.status == RasterStatus::Success);
    assert(centroid_after.quad.lanes[0].coverage == 1);
    assert(centroid_after.quad.lanes[0].centroid_sample == 1);
    assert(centroid_before.quad.lanes[0].centroid_sample == 0);
    assert(centroid_before.quad.lanes[3].centroid_sample == 16);
    const auto group0 = SelectSampleGroup(patterned.quad, 0);
    const auto group1 = SelectSampleGroup(patterned.quad, 1);
    assert(group0 && group1 && group0->covered == 3 && group1->covered == 5);
    assert(group0->helpers == 12 && group1->helpers == 10);
    assert(group1->context.sample_group == 1 && group1->lanes[0].centroid_sample == 0);
    assert(!SelectSampleGroup(patterned.quad, 2));
    assert(!SelectSampleGroup(patterned.quad, 16));
    for (Word mask = 0; mask < 16; ++mask) {
        const std::array<double, 4> values{2, 5, 7, 12};
        const auto dx = FineDerivative(values, mask, true);
        const auto dy = FineDerivative(values, mask, false);
        assert(dx.defined == (((mask & 3) == 3 ? 3u : 0u) | ((mask & 12) == 12 ? 12u : 0u)));
        assert(dy.defined == (((mask & 5) == 5 ? 5u : 0u) | ((mask & 10) == 10 ? 10u : 0u)));
        for (Word lane = 0; lane < 4; ++lane) {
            if (dx.defined & (1u << lane)) {
                assert(dx.value[lane] == (lane < 2 ? 3 : 5));
            }
            if (dy.defined & (1u << lane)) {
                assert(dy.value[lane] == ((lane & 1) ? 7 : 5));
            }
        }
    }
    std::vector<QuadRecord> quads(33, quad.quad);
    quads[32].context.primitive = 1;
    const auto plan = PackWaves(quads, 3, false);
    assert(plan.status == RasterStatus::Success && plan.waves.size() == 3);
    assert(plan.waves[0].valid == ~Mask{0});
    assert(plan.waves[0].coverage == 0x1111111111111111ull);
    assert(plan.waves[0].helper == 0xeeeeeeeeeeeeeeeeull);
    assert(plan.waves[1].first_quad == 16 && plan.waves[2].first_quad == 32);
    assert(plan.waves[2].valid == 15 && plan.waves[2].coverage == 1);
    assert(PackWaves(quads, 2, false).status == RasterStatus::CapacityExceeded);
    assert(PackWaves(quads, 3, true).status == RasterStatus::UnverifiedTopology);
    assert(!SetupTriangle({V(0, 0), V(1, 1), V(2, 2)}, 0));
    assert(RasterizeQuad(*tri, {}, 1, 0, {0, 0, 4, 4}, samples, 31).status ==
           RasterStatus::InvalidInput);
    std::cout << "Fragment coverage sample checks: " << checks << '\n';
}
