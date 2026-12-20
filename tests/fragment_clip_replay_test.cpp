// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <numbers>
#include <iostream>
#include "shader_recompiler/fragment_clip_replay.h"

namespace R=Shader::Replay;
namespace F=Shader::Fragment;
using R::Word;
static R::VertexOutput V(float x,float y,float z,float w,Word tag) {
    R::VertexOutput v;
    v.position={std::bit_cast<Word>(x),std::bit_cast<Word>(y),
                std::bit_cast<Word>(z),std::bit_cast<Word>(w)};
    v.parameters.push_back({32,3,{std::bit_cast<Word>(x/w),tag,0,0}});
    return v;
}

int main() {
    const R::Viewport vp{4,4,1,4,4,0};
    const std::array<R::VertexOutput,3> line{
        V(-0.625f,-0.625f,0.25f,1,17),
        V(0.375f,-0.625f,0.75f,1,29),
        V(-0.625f,-0.625f,0.25f,1,17)};
    const F::Point mid_sample[] = {{128,128}};
    for (bool last : {false, true}) {
        const auto setup = R::SetupPointOrLine(line, 2, 1, vp, {}, last);
        assert(setup.status == F::RasterStatus::Success && setup.triangles.size() == 1);
        const auto& tri = setup.triangles[0];
        assert(tri.rectangle);
        Word hits = 0;
        for (int y=0;y<8;y+=2) for(int x=0;x<8;x+=2) {
            const auto q = F::RasterizeQuad(tri.raster, {}, x, y, {0,0,8,8}, mid_sample,
                1, {}, F::AllQuadSamples, nullptr, false, &*tri.rectangle,
                tri.coverage_line ? &*tri.coverage_line : nullptr);
            assert(q.status != F::RasterStatus::InvalidInput);
            for (const auto& lane : q.quad.lanes) {
                if (!lane.coverage) continue;
                assert(lane.y == 1 && lane.x >= 1 && lane.x <= (last ? 5 : 4));
                const F::Point p{lane.x*256+128,lane.y*256+128};
                const auto weights = R::OriginalWeights(tri, p, F::Interpolation::Linear);
                assert(weights && (*weights)[1] == double(lane.x - 1)/4);
                assert(R::ReadInterpolant(line,tri,{0,32,1,F::Interpolation::Flat},p)==29);
                ++hits;
            }
        }
        assert(hits == (last ? 5u : 4u));
    }
    auto boundary_line = line;
    boundary_line[0] = V(-0.625f, -0.5f, 0.25f, 1, 17);
    boundary_line[1] = V(0.375f, -0.5f, 0.75f, 1, 29);
    boundary_line[2] = boundary_line[0];
    const auto boundary_setup = R::SetupPointOrLine(boundary_line, 2, 1, vp, {}, true);
    assert(boundary_setup.status == F::RasterStatus::Success &&
           boundary_setup.triangles[0].coverage_line);
    for (int y = 0; y < 8; y += 2) for (int x = 0; x < 8; x += 2) {
        const auto q = F::RasterizeQuad(boundary_setup.triangles[0].raster, {}, x, y,
            {0,0,8,8}, mid_sample, 1, {}, F::AllQuadSamples, nullptr, false,
            &*boundary_setup.triangles[0].rectangle,
            &*boundary_setup.triangles[0].coverage_line);
        assert(q.status == F::RasterStatus::Empty && q.quad.covered == 0);
    }
    auto reverse = line;
    std::swap(reverse[0], reverse[1]);
    reverse[2] = reverse[0];
    const auto rev = R::SetupPointOrLine(reverse, 2, 0, vp, {}, false);
    assert(rev.status == F::RasterStatus::Success);
    assert(rev.triangles[0].rectangle->min.x == 2 * 256);
    const auto point = R::SetupPointOrLine(line, 1, 0, vp, {}, false);
    assert(point.status == F::RasterStatus::Success);
    assert(point.triangles[0].rectangle->Contains({384,384}));
    assert(!point.triangles[0].rectangle->Contains({640,384}));
    auto diagonal = line;
    diagonal[1] = V(0.375f,0.375f,0.75f,1,29);
    assert(R::SetupPointOrLine(diagonal, 2, 0, vp, {}, false).status ==
           F::RasterStatus::UnverifiedTopology);
    // Both source endpoints are pixel centered, but clipping the first one
    // against z=0 produces a fractional screen coordinate. The axis-aligned
    // rectangle replay cannot represent that endpoint exactly.
    auto fractional_clipped = line;
    fractional_clipped[0] = V(-0.625f, -0.625f, -0.3f, 1, 17);
    fractional_clipped[1] = V(0.375f, -0.625f, 0.7f, 1, 29);
    assert(R::SetupPointOrLine(fractional_clipped, 2, 0, vp, {}, false).status ==
           F::RasterStatus::UnverifiedTopology);
    // The generated z=0 endpoint has W=1.5, while the source endpoint W values
    // are 1 and 2.  Non-perspective interpolation must retain those source W
    // values for reconstruction rather than replacing them with the cut W.
    std::array<R::VertexOutput, 3> nonuniform_line{
        V(-0.625f, -0.625f, -0.5f, 1.0f, 17),
        V(0.25f, -1.25f, 0.5f, 2.0f, 29),
        V(-0.625f, -0.625f, -0.5f, 1.0f, 17),
    };
    const auto clipped_line = R::SetupPointOrLine(nonuniform_line, 2, 0, vp, {}, false);
    assert(clipped_line.status == F::RasterStatus::Success && clipped_line.triangles.size() == 1);
    const auto& clipped_line_triangle = clipped_line.triangles[0];
    assert(clipped_line_triangle.original_w[0] == 1.0);
    assert(clipped_line_triangle.original_w[1] == 2.0);
    assert(clipped_line_triangle.vertices[0].position[3] !=
           clipped_line_triangle.original_w[0]);
    const auto a=V(-1,-1,0.5f,1,17),b=V(2,-1,0.5f,1,29);
    const auto c=V(2,1,0.5f,1,43),d=V(-1,1,0.5f,1,59);
    const std::array<R::VertexOutput,3> originals[]={{a,b,c},{a,c,d}};
    const F::Point samples[]={{128,128},{64,64},{192,192}};
    std::array<Word,64*3> coverage{};
    std::size_t checks=0;
    for(const auto& orig:originals) {
        auto clipped=R::ClipPrimitive(orig,1,vp);
        assert(clipped.status==F::RasterStatus::Success);
        for(const auto& tri:clipped.triangles) {
            for(int y=0;y<8;y+=2)for(int x=0;x<8;x+=2) {
                auto q=F::RasterizeQuad(tri.raster,{1,0,0,tri.subprimitive},x,y,{0,0,8,8},samples,7);
                assert(q.status!=F::RasterStatus::InvalidInput);
                for(const auto& lane:q.quad.lanes) {
                    for(Word s=0;s<3;++s) {
                        if(!(lane.coverage&(1u<<s)))continue;
                        ++coverage[(lane.y*8+lane.x)*3+s];
                        const F::Point p{lane.x*256+samples[s].x,lane.y*256+samples[s].y};
                        const R::Interpolant varying{3,32,0,F::Interpolation::Linear};
                        const auto value=R::ReadInterpolant(orig,tri,varying,p);
                        const float expected=static_cast<float>((p.x/256.0-4)/4);
                        assert(value&&std::abs(std::bit_cast<float>(*value)-expected)<1e-6f);
                        const auto flat=R::ReadInterpolant(orig,tri,{4,32,1,F::Interpolation::Flat},p);
                        assert(flat==orig[1].parameters[0].values[1]);
                        ++checks;
                    }
                }
            }
        }
    }
    for(Word n:coverage)assert(n==1);
    // Nonuniform W: the same clipped point has distinct linear/perspective
    // coefficients. Flat data preserves the original provoking vertex even
    // when that vertex itself is clipped away.
    const std::array<R::VertexOutput,3> orig{V(0,0,0.5f,1,1),V(4,0,1,2,2),V(0,2,0.5f,1,3)};
    const auto clipped=R::ClipPrimitive(orig,1,vp);
    assert(clipped.status==F::RasterStatus::Success);
    bool different=false;
    for(const auto& tri:clipped.triangles) {
        const F::Point p{5*256,5*256};
        auto linear=R::OriginalWeights(tri,p,F::Interpolation::Linear);
        auto perspective=R::OriginalWeights(tri,p,F::Interpolation::Perspective);
        assert(linear&&perspective);
        double l=0,per=0;
        for(Word k=0;k<3;++k){l+=(*linear)[k];per+=(*perspective)[k];}
        assert(std::abs(l-1)<1e-12&&std::abs(per-1)<1e-12);
        different|=std::abs((*linear)[1]-(*perspective)[1])>1e-4;
        assert(R::ReadInterpolant(orig,tri,{3,32,1,F::Interpolation::Flat},p)==2);
    }
    assert(different);
    auto out=orig;
    for(auto& v:out)v.position[2]=std::bit_cast<Word>(-2.f);
    assert(R::ClipPrimitive(out,0,vp).status==F::RasterStatus::Empty);
    for(auto& v:out)v.position[2]=std::bit_cast<Word>(-0.25f);
    assert(R::ClipPrimitive(out,0,vp).status==F::RasterStatus::Empty);
    assert(R::ClipPrimitive(out,0,vp,{R::ClipDepth::NegativeOneToOne}).status==
           F::RasterStatus::Success);

    // Six fixed planes plus 14 enabled guest/user planes can produce a
    // convex polygon with more than 12 vertices. Every guest plane here is
    // one side of the same regular 14-gon, fully inside the clip frustum.
    constexpr double radius = 0.75;
    std::array<R::VertexOutput,3> many_planes{
        V(-2,-2,0.5f,1,1), V(8,-2,0.5f,1,2), V(-2,8,0.5f,1,3)};
    R::ClipOptions many_options;
    many_options.user_clip_mask = 0x3fu;
    for (Word vertex = 0; vertex < many_planes.size(); ++vertex) {
        many_planes[vertex].clip_distance_mask = 0xffu;
        const double x = std::bit_cast<float>(many_planes[vertex].position[0]);
        const double y = std::bit_cast<float>(many_planes[vertex].position[1]);
        for (Word plane = 0; plane < 8; ++plane) {
            const double angle = 2.0 * std::numbers::pi * plane / 14.0;
            many_planes[vertex].clip_distances[plane] = std::bit_cast<Word>(static_cast<float>(
                radius - x * std::cos(angle) - y * std::sin(angle)));
        }
    }
    for (Word plane = 0; plane < 6; ++plane) {
        const double angle = 2.0 * std::numbers::pi * (8 + plane) / 14.0;
        many_options.user_clip_planes[plane] =
            {-std::cos(angle), -std::sin(angle), 0.0, radius};
    }
    const auto many_clipped = R::ClipPrimitive(many_planes, 1, vp, many_options);
    assert(many_clipped.status == F::RasterStatus::Success);
    assert(many_clipped.triangles.size() == 12);

    std::cout<<"Clipped primitive coverage/interpolation checks: "<<checks<<'\n';
}
