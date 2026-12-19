// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/fragment_merger.h"
#include "shader_recompiler/fragment_eqaa.h"

using namespace Shader::Fragment;

static void TestEqaaMapping() {
    const auto layout = DecodeEqaaLayout(3,2,2,3,0,3,3);
    assert(layout && layout->coverage == 8 && layout->anchors == 4 &&
           layout->fragments == 4 && layout->iterations == 1);
    assert(!DecodeEqaaLayout(1,2,1,1,0,1,1));
    assert(!DecodeEqaaLayout(5,2,2,2,0,2,2));
    const auto colors = DecodeEqaaMap(0xa500u, 8, 4, 2);
    const auto depth = DecodeEqaaMap(0xe4e4u, 8, 4, 2);
    assert(colors && depth);
    assert(!DecodeEqaaMap(0xa500u, 8, 4, 1));
    assert(!DecodeEqaaMap(0x4u, 1, 4, 3));
    const auto undefined = DecodeEqaaMap(0x7u, 1, 4, 3, 7u);
    assert(undefined && (*undefined)[0] == UndefinedEqaaSlot);
    const std::array<Point, 8> positions{{
        {16, 16}, {240, 16}, {16, 240}, {240, 240},
        {128, 128}, {20, 128}, {236, 128}, {128, 20},
    }};
    const auto candidate_anchors = CandidateDepthAnchorMap(positions, 4);
    assert(candidate_anchors && (*candidate_anchors)[0] == 0 && (*candidate_anchors)[1] == 1 &&
           (*candidate_anchors)[2] == 2 && (*candidate_anchors)[3] == 3 &&
           (*candidate_anchors)[4] == 0); // Equal-distance ties choose the lowest anchor ID.
    const auto one_anchor = CandidateDepthAnchorMap(positions, 1);
    assert(one_anchor && std::ranges::all_of(*one_anchor, [](Raw id) { return id == 0; }));
    assert(!CandidateDepthAnchorMap(positions, 3));
    auto invalid_positions = positions;
    invalid_positions[0].x = Subpixel;
    assert(!CandidateDepthAnchorMap(invalid_positions, 4));
    const std::array<Point, 16> phase_positions{{
        {16, 16},   {240, 16},  {16, 16},   {240, 16},
        {240, 16},  {16, 16},   {16, 16},   {240, 16},
        {16, 240},  {240, 240}, {16, 240},  {240, 240},
        {240, 240}, {16, 240},  {16, 240},  {240, 240},
    }};
    const auto layer_maps = CandidateDepthAnchorMaps(phase_positions, 4, 2, 0, 0, 2, 1, 2);
    assert(layer_maps && layer_maps->size() == 4);
    assert((*layer_maps)[0][2] == 0 && (*layer_maps)[1][2] == 1);
    assert((*layer_maps)[2] == (*layer_maps)[0] && (*layer_maps)[3] == (*layer_maps)[1]);
    assert(!CandidateDepthAnchorMaps(phase_positions, 4, 2, 0, 0, 2, 1, 0));
    EqaaPixel pixel;
    pixel.layout = *layout;
    pixel.color_map = *colors;
    pixel.depth_map = *depth;
    pixel.fragments[0] = {0,0,0,255};
    pixel.fragments[1] = {64,64,64,255};
    pixel.fragments[2] = {128,128,128,255};
    pixel.fragments[3] = {23,23,23,255};
    pixel.anchors[0] = {1,2};
    pixel.anchors[1] = {3,4};
    assert(pixel.Valid());
    assert(pixel.ColorAt(0) == pixel.ColorAt(3));
    assert(pixel.DepthAt(0) == pixel.DepthAt(4));
    assert(pixel.DepthAt(0) != pixel.DepthAt(1));
    assert(pixel.Resolve(ColorFormat::Unorm8) == (RawColor{48,48,48,255}));
    auto next_color = *colors;
    next_color[0] = 3;
    std::array<std::optional<RawColor>,16> color_writes{};
    std::array<std::optional<EqaaAnchor>,16> depth_writes{};
    color_writes[0] = RawColor{255,255,255,255};
    const auto saved = pixel;
    assert(!pixel.Commit(*colors,*depth,color_writes,depth_writes));
    assert(pixel.fragments == saved.fragments && pixel.color_map == saved.color_map);
    depth_writes[0] = EqaaAnchor{9,7};
    assert(!pixel.Commit(next_color,*depth,color_writes,depth_writes));
    assert(pixel.fragments == saved.fragments && pixel.color_map == saved.color_map &&
           pixel.anchors == saved.anchors && pixel.depth_map == saved.depth_map);
    depth_writes[4] = depth_writes[0];
    assert(pixel.Commit(next_color,*depth,color_writes,depth_writes));
    assert(pixel.ColorAt(0) == (RawColor{255,255,255,255}));
    assert(pixel.ColorAt(1) == saved.ColorAt(1));
    assert(pixel.DepthAt(0) == (EqaaAnchor{9,7}) && pixel.DepthAt(4) == pixel.DepthAt(0));
    assert(pixel.Resolve(ColorFormat::Unorm8) == (RawColor{80,80,80,255}));
    auto invalid = pixel;
    invalid.color_map[7] = UndefinedEqaaSlot;
    assert(invalid.Valid() && !invalid.ColorAt(7) && !invalid.Resolve(ColorFormat::Unorm8));
}

static void TestSharedDepthAnchorOrder() {
    MergerState state;
    state.schedule = Schedule::Late;
    state.depth_format = DepthFormat::Unorm16;
    state.depth_test = true;
    state.depth_write = true;
    state.depth_compare = Compare::Less;
    SampleState samples[2]{};
    const Raw initial = EncodeDepth(state.depth_format, 0.8f);
    samples[0].depth = initial;
    samples[1].depth = initial;
    ShaderResult shader;
    SampleInput input{0.6f, true, true};
    auto first = MergeLateSample(state, input, shader, samples[0]);
    assert(first.status == MergeStatus::Success && first.query_pass);
    samples[1].depth = samples[0].depth;

    input.depth = 0.7f;
    auto second = MergeLateSample(state, input, shader, samples[1]);
    assert(second.status == MergeStatus::Success && !second.query_pass);
    samples[0].depth = samples[1].depth;
    assert(samples[0].depth == EncodeDepth(state.depth_format, 0.6f) &&
           samples[1].depth == samples[0].depth);
}

static void TestEarlyDepthFailureProof() {
    const auto prove = [](DepthFormat format, Compare compare, float input_depth, Raw stored_depth,
                          ShaderDepthRelation relation, bool bounds = false) {
        MergerState state;
        state.depth_format = format;
        state.depth_test = true;
        state.depth_compare = compare;
        state.depth_bounds = bounds;
        state.min_depth = 0.75f;
        state.max_depth = 1.f;
        return ProvesEarlyDepthFailure(state, input_depth, stored_depth, relation);
    };
    constexpr std::array compares{Compare::Never, Compare::Less, Compare::Equal,
                                  Compare::LessEqual, Compare::Greater, Compare::NotEqual,
                                  Compare::GreaterEqual, Compare::Always};
    constexpr std::array le_at_equality{true, false, false, false, true, false, false, false};
    constexpr std::array ge_at_equality{true, true, false, false, false, false, false, false};

    // No export means the test uses exactly the incoming depth. Exercise each
    // comparison operator against the merger's encoded depth value.
    MergerState exact_state;
    exact_state.depth_format = DepthFormat::Float32;
    exact_state.depth_test = true;
    const float input = 0.25f;
    const Raw stored = EncodeDepth(DepthFormat::Float32, 0.5f);
    for (const auto compare : compares) {
        exact_state.depth_compare = compare;
        assert(ProvesEarlyDepthFailure(exact_state, input, stored,
                                      ShaderDepthRelation::ExactInput) ==
               !Test(compare, input, DecodeDepth(DepthFormat::Float32, stored)));
    }

    // At equality, strict comparisons fail for the entire conservative
    // interval; inclusive comparisons still admit the equal endpoint.
    const Raw float_half = EncodeDepth(DepthFormat::Float32, 0.5f);
    for (std::size_t i = 0; i < compares.size(); ++i) {
        assert(prove(DepthFormat::Float32, compares[i], 0.5f, float_half,
                     ShaderDepthRelation::LessEqualInput) == le_at_equality[i]);
        assert(prove(DepthFormat::Float32, compares[i], 0.5f, float_half,
                     ShaderDepthRelation::GreaterEqualInput) == ge_at_equality[i]);
    }
    // Moving the stored value across the bound makes Equal impossible and
    // distinguishes strict from inclusive operators on either side.
    assert(prove(DepthFormat::Float32, Compare::Equal, 0.5f,
                 EncodeDepth(DepthFormat::Float32, 0.5001f),
                 ShaderDepthRelation::LessEqualInput));
    assert(prove(DepthFormat::Float32, Compare::GreaterEqual, 0.5f,
                 EncodeDepth(DepthFormat::Float32, 0.5001f),
                 ShaderDepthRelation::LessEqualInput));
    assert(!prove(DepthFormat::Float32, Compare::GreaterEqual, 0.5f, float_half,
                  ShaderDepthRelation::LessEqualInput));
    assert(prove(DepthFormat::Float32, Compare::Equal, 0.5f,
                 EncodeDepth(DepthFormat::Float32, 0.4999f),
                 ShaderDepthRelation::GreaterEqualInput));
    assert(prove(DepthFormat::Float32, Compare::LessEqual, 0.5f,
                 EncodeDepth(DepthFormat::Float32, 0.4999f),
                 ShaderDepthRelation::GreaterEqualInput));
    assert(!prove(DepthFormat::Float32, Compare::LessEqual, 0.5f, float_half,
                  ShaderDepthRelation::GreaterEqualInput));

    // Unconstrained exports admit both sides of an interior depth, so only
    // Never proves failure there. UNORM endpoints additionally have a single
    // clamped candidate for the corresponding one-sided conservative relation.
    for (const auto compare : compares) {
        assert(prove(DepthFormat::Float32, compare, 0.5f, float_half,
                     ShaderDepthRelation::Unconstrained) == (compare == Compare::Never));
    }
    for (const auto format : {DepthFormat::Unorm16, DepthFormat::Unorm24}) {
        const Raw half = EncodeDepth(format, 0.5f);
        const Raw max = format == DepthFormat::Unorm16 ? 0xffffu : 0xffffffu;
        const float same_depth = DecodeDepth(format, half);
        assert(prove(format, Compare::Greater, same_depth, half,
                     ShaderDepthRelation::LessEqualInput));
        assert(!prove(format, Compare::GreaterEqual, same_depth, half,
                      ShaderDepthRelation::LessEqualInput));
        assert(prove(format, Compare::Less, same_depth, half,
                     ShaderDepthRelation::GreaterEqualInput));
        assert(!prove(format, Compare::LessEqual, same_depth, half,
                      ShaderDepthRelation::GreaterEqualInput));
        assert(prove(format, Compare::Equal, same_depth, half + 1,
                     ShaderDepthRelation::LessEqualInput));
        assert(prove(format, Compare::Equal, same_depth, half - 1,
                     ShaderDepthRelation::GreaterEqualInput));
        assert(prove(format, Compare::NotEqual, -1.f, 0,
                     ShaderDepthRelation::LessEqualInput));
        assert(prove(format, Compare::NotEqual, 2.f, max,
                     ShaderDepthRelation::GreaterEqualInput));
        assert(!prove(format, Compare::NotEqual, same_depth, half,
                      ShaderDepthRelation::LessEqualInput));
    }

    // Depth bounds are not used to shrink the proof interval: equality remains
    // a possible passing export even if these bounds would reject it.
    assert(!prove(DepthFormat::Float32, Compare::GreaterEqual, 0.5f, float_half,
                  ShaderDepthRelation::LessEqualInput, true));

    MergerState invalid = exact_state;
    invalid.depth_test = false;
    assert(!ProvesEarlyDepthFailure(invalid, input, stored, ShaderDepthRelation::ExactInput));
    invalid = exact_state;
    invalid.depth_compare = static_cast<Compare>(0xff);
    assert(!ProvesEarlyDepthFailure(invalid, input, stored, ShaderDepthRelation::ExactInput));
    invalid = exact_state;
    invalid.depth_format = DepthFormat::Unorm16;
    assert(!ProvesEarlyDepthFailure(invalid, input, 0x10000u,
                                    ShaderDepthRelation::ExactInput));
    invalid = exact_state;
    assert(!ProvesEarlyDepthFailure(invalid, std::numeric_limits<float>::quiet_NaN(), stored,
                                    ShaderDepthRelation::ExactInput));
    invalid = exact_state;
    assert(!ProvesEarlyDepthFailure(invalid, input,
                                    EncodeDepth(DepthFormat::Float32,
                                                std::numeric_limits<float>::infinity()),
                                    ShaderDepthRelation::ExactInput));
    assert(!ProvesEarlyDepthFailure(exact_state, input, stored,
                                    static_cast<ShaderDepthRelation>(0xff)));
}

static void TestDepthAnchorPropagation() {
    EqaaMap map;
    map.fill(UndefinedEqaaSlot);
    map[0] = map[1] = 0;
    map[2] = map[3] = 1;
    const std::array maps{map};
    std::array<SampleState, 4> logical{};
    logical[0].colors[0][0] = 11;
    logical[1].depth = 77;
    logical[1].stencil = 9;
    assert(PropagateEqaaDepthAnchor(logical, maps, 4, 1));
    assert(logical[0].depth == 77 && logical[1].depth == 77 &&
           logical[0].stencil == 9 && logical[1].stencil == 9);
    assert(logical[0].colors[0][0] == 11 && logical[1].colors[0][0] == 0 &&
           logical[2].depth == 0 && logical[3].depth == 0);

    const auto saved_depth = logical[2].depth;
    map[2] = UndefinedEqaaSlot;
    const std::array invalid_maps{map};
    assert(!PropagateEqaaDepthAnchor(logical, invalid_maps, 4, 2));
    assert(logical[2].depth == saved_depth);
    assert(!PropagateEqaaDepthAnchor(logical, maps, 3, 0));
}

static void TestColorAttachmentLayouts() {
    using F = ColorFormat;
    constexpr std::array formats{F::Unorm8, F::Srgb8, F::Snorm8, F::Unorm16,
                                 F::Snorm16, F::Float16, F::Float32, F::Unorm1010102};
    for (auto format : formats) {
        for (Raw channels : {1u, 2u, 4u}) {
            const auto layout = ColorAttachmentLayout::Describe(format, channels);
            if (format == F::Unorm1010102 && channels != 4) {
                assert(!layout);
                continue;
            }
            assert(layout && layout->Valid());
            assert(layout->PresentMask() == (1u << channels) - 1);
            std::array<std::uint8_t, 16> bytes{};
            const auto region = std::span(bytes).first(layout->bytes_per_pixel);
            const auto initial = layout->Decode(region);
            assert(initial);
            for (Raw c = 0; c < channels; ++c)
                assert((*initial)[c] == 0);
            if (channels < 4) {
                assert((*initial)[2] == 0);
                assert(DecodeColor(format, (*initial)[3], 3) == 1.f);
            }
            // Exercise every physical bit independently. Missing channels may
            // never appear in the serialized texel.
            for (Raw bit = 0; bit < 8 * layout->bytes_per_pixel; ++bit) {
                bytes.fill(0);
                bytes[bit / 8] = static_cast<std::uint8_t>(1u << (bit % 8));
                const auto decoded = layout->Decode(region);
                assert(decoded);
                std::array<std::uint8_t, 16> encoded;
                encoded.fill(0xa5);
                assert(layout->Encode(*decoded, std::span(encoded).first(region.size())));
                assert(std::equal(region.begin(), region.end(), encoded.begin()));
                for (std::size_t i = region.size(); i < encoded.size(); ++i)
                    assert(encoded[i] == 0xa5);
            }
            RawColor maximum{};
            for (Raw c = 0; c < channels; ++c)
                maximum[c] = ColorComponentMask(format, c);
            assert(layout->Encode(maximum, region));
            for (auto byte : region) assert(byte == 255);
            const auto saved = bytes;
            assert(!layout->Encode(maximum, region.first(region.size() - 1)));
            assert(bytes == saved);
            assert(!layout->Decode(region.first(region.size() - 1)));
            if (format != F::Float32) {
                maximum[channels - 1]++;
                assert(!layout->Encode(maximum, region));
                assert(bytes == saved);
            }
        }
    }
    assert(!ColorAttachmentLayout::Describe(F::None, 4));
    assert(!ColorAttachmentLayout::Describe(F::Unorm8, 0));
    assert(!ColorAttachmentLayout::Describe(F::Unorm8, 3));
    assert(!ColorAttachmentLayout::Describe(F::Unorm8, 5));
    const ColorAttachmentLayout malformed{F::Unorm8, 1, 4};
    assert(!malformed.Valid());
    assert(malformed.PresentMask() == 0);
    const auto packed = ColorAttachmentLayout::Describe(F::Unorm1010102, 4);
    std::array<std::uint8_t, 4> packed_bytes{};
    assert(packed->Encode(RawColor{1, 2, 3, 2}, packed_bytes));
    assert((packed_bytes == std::array<std::uint8_t, 4>{1, 8, 48, 128}));
    assert(packed->Decode(packed_bytes) == (RawColor{1, 2, 3, 2}));

    // A narrow attachment still provides the conventional missing alpha
    // of one to the blending unit, without writing a nonexistent channel.
    const auto rg = ColorAttachmentLayout::Describe(F::Unorm8, 2);
    std::array<std::uint8_t, 2> rg_bytes{32, 64};
    MergerState state;
    state.targets[0].format = F::Unorm8;
    state.targets[0].write_mask = rg->PresentMask();
    state.targets[0].blend = true;
    state.targets[0].rgb = {BlendFactor::DstAlpha, BlendFactor::Zero, BlendOp::Add};
    SampleState sample;
    sample.colors[0] = *rg->Decode(rg_bytes);
    ShaderResult shader;
    shader.colors[0] = {1.f, 0.5f, 0.25f, 0.f};
    shader.written[0] = 15;
    const SampleInput input{0.5f, true, true};
    const auto admission = Admit(state, input, sample);
    assert(Finish(state, input, admission, shader, sample).status == MergeStatus::Success);
    assert(sample.colors[0][2] == 0 && sample.colors[0][3] == 255);
    assert(rg->Encode(sample.colors[0], rg_bytes));
    assert((rg_bytes == std::array<std::uint8_t, 2>{255, 128}));
}

static void TestIntegerAttachments() {
    using F = ColorFormat;
    constexpr std::array formats{F::Uint8,F::Sint8,F::Uint16,F::Sint16,F::Uint32,F::Sint32};
    for (auto format : formats) {
        const Raw mask = ColorComponentMask(format,0);
        for (Raw channels : {1u,2u,4u}) {
            const auto layout = ColorAttachmentLayout::Describe(format,channels);
            assert(layout && layout->Valid());
            std::array<std::uint8_t,16> bytes{};
            auto region = std::span(bytes).first(layout->bytes_per_pixel);
            assert(layout->Decode(region));
            if (channels < 4)
                assert((*layout->Decode(region))[3] == 1);
            for (Raw bit=0;bit<layout->bytes_per_pixel*8;++bit) {
                bytes.fill(0);
                bytes[bit/8]=static_cast<std::uint8_t>(1u<<(bit%8));
                auto raw=layout->Decode(region);
                assert(raw);
                std::array<std::uint8_t,16> copy{};
                assert(layout->Encode(*raw,std::span(copy).first(region.size())));
                assert(std::equal(region.begin(),region.end(),copy.begin()));
            }
        }
        assert(EncodeIntegerColor(format,0,0)==0);
        if (SignedColor(format) && mask != 0xffffffffu) {
            const Raw sign=(mask+1)>>1;
            assert(EncodeIntegerColor(format,sign-1,0)==sign-1);
            assert(EncodeIntegerColor(format,0u-sign,0)==sign);
            assert(EncodeIntegerColor(format,0xffffffffu,0)==mask);
            assert(!EncodeIntegerColor(format,sign,0));
            assert(!EncodeIntegerColor(format,0u-sign-1,0));
        } else if (mask != 0xffffffffu) {
            assert(EncodeIntegerColor(format,mask,0)==mask);
            assert(!EncodeIntegerColor(format,mask+1,0));
        } else {
            assert(EncodeIntegerColor(format,0x7fc00001u,0)==0x7fc00001u);
            assert(EncodeIntegerColor(format,0xffffffffu,0)==0xffffffffu);
        }

        MergerState state;
        state.targets[0].format=format;
        state.targets[0].write_mask=5;
        SampleState sample;
        sample.colors[0]={0,1,2,3};
        ShaderResult shader;
        shader.integer_targets=1;
        shader.integer_colors[0]={1,2,3,4};
        shader.written[0]=15;
        const SampleInput input{0.5f,true,true};
        assert(Finish(state,input,Admit(state,input,sample),shader,sample).status==
               MergeStatus::Success);
        assert((sample.colors[0]==RawColor{1,1,3,3}));
        const auto saved=sample;
        shader.integer_targets=0;
        assert(Finish(state,input,Admit(state,input,sample),shader,sample).status==
               MergeStatus::InvalidExport);
        assert(sample.colors==saved.colors);
        shader.integer_targets=1;
        if (mask!=0xffffffffu) {
            shader.integer_colors[0][2]=mask+1;
            assert(Finish(state,input,Admit(state,input,sample),shader,sample).status==
                   MergeStatus::InvalidExport);
            assert(sample.colors==saved.colors);
        }
    }
    MergerState state;
    state.targets[0].format=F::Uint32;
    state.targets[0].write_mask=15;
    state.targets[1].format=F::Sint8;
    state.targets[1].write_mask=15;
    SampleState sample;
    ShaderResult shader;
    shader.integer_targets=3;
    shader.written[0]=shader.written[1]=15;
    shader.integer_colors[0]={0x7fc00001u,0xffffffffu,0x80000000u,0x01000001u};
    shader.integer_colors[1]={0,127,0xffffff80u,128};
    const SampleInput input{0.5f,true,true};
    assert(Finish(state,input,Admit(state,input,sample),shader,sample).status==
           MergeStatus::InvalidExport);
    assert(sample.colors[0]==RawColor{});
    shader.integer_colors[1][3]=0xffffffffu;
    assert(Finish(state,input,Admit(state,input,sample),shader,sample).status==
           MergeStatus::Success);
    assert(sample.colors[0]==shader.integer_colors[0]);
    assert((sample.colors[1]==RawColor{0,127,128,255}));
}

static EqaaMap MakeEqaaMap(std::initializer_list<Raw> ids) {
    EqaaMap result;
    result.fill(UndefinedEqaaSlot);
    std::ranges::copy(ids,result.begin());
    return result;
}

static void TestEqaaMapTransport() {
    for(Raw coverage:{1u,2u,4u,8u,16u}) {
        for(Raw slots=1;slots<=coverage;slots*=2) {
            for(Raw bits=1;bits<=4;++bits) {
                if(slots>(1u<<bits))continue;
                const EqaaMapEncoding encoding{coverage,slots,bits,{}};
                assert(encoding.Valid());
                for(Raw width:{1u,3u,7u})for(Raw height:{1u,2u,5u}) {
                    const auto pitch=std::size_t{width}*encoding.Bytes()+3;
                    auto bytes=encoding.RequiredBytes(width,height,pitch);
                    assert(bytes&&*bytes==(height-1)*pitch+width*encoding.Bytes());
                    std::vector<EqaaMap> maps(width*height);
                    for(Raw pixel=0;pixel<maps.size();++pixel) {
                        maps[pixel].fill(UndefinedEqaaSlot);
                        for(Raw c=0;c<coverage;++c)
                            maps[pixel][c]=(pixel+c*3)%slots;
                    }
                    std::vector<std::uint8_t> storage(height*pitch+7,0xa5);
                    assert(encoding.EncodeRows(maps,storage,width,height,pitch));
                    assert(encoding.DecodeRows(storage,width,height,pitch)==maps);
                    for(Raw y=0;y<height;++y) {
                        for(std::size_t k=width*encoding.Bytes();k<pitch;++k)
                            assert(storage[y*pitch+k]==0xa5);
                        if((coverage*bits)&7u) {
                            const Raw mask=255u<<((coverage*bits)&7u);
                            for(Raw x=0;x<width;++x)
                                assert((storage[y*pitch+(x+1)*encoding.Bytes()-1]&mask)==(0xa5u&mask));
                        }
                    }
                    for(std::size_t k=height*pitch;k<storage.size();++k)
                        assert(storage[k]==0xa5);
                    const auto before=storage;
                    maps.back()[coverage-1]=UndefinedEqaaSlot;
                    assert(!encoding.EncodeRows(maps,storage,width,height,pitch));
                    assert(storage==before);
                    assert(!encoding.DecodeRows(std::span{storage}.first(*bytes-1),width,height,pitch));
                    assert(!encoding.EncodeRows(maps,storage,width,height,1)&&storage==before);
                }
                if(slots<(1u<<bits)) {
                    EqaaMapEncoding with_undefined{coverage,slots,bits,slots};
                    EqaaMap map;
                    map.fill(UndefinedEqaaSlot);
                    for(Raw c=0;c<coverage;c+=2)map[c]=c%slots;
                    const auto packed=EncodeEqaaMap(map,coverage,slots,bits,slots);
                    assert(packed&&DecodeEqaaMap(*packed,coverage,slots,bits,slots)==map);
                    assert(!EncodeEqaaMap(map,coverage,slots,bits));
                }
            }
        }
    }
    const EqaaMapEncoding encoding{16,16,4,{}};
    assert(!encoding.RequiredBytes(1,2,std::numeric_limits<std::size_t>::max()));
    assert(!encoding.RequiredBytes(0,1,8));
    assert(!encoding.RequiredBytes(1,1,7));
}

static void TestEqaaPlaneTransfer() {
    constexpr Raw sentinel=0xfeedfaceu;
    const auto bits=[](float f){return std::bit_cast<Raw>(f);};
    for(Raw width:{1u,3u,5u})for(Raw height:{1u,2u,4u}) {
        for(Raw slots:{1u,2u,4u,8u,16u}) {
            for(Raw components:{2u,4u}) {
                const std::size_t slot_stride=components+2;
                const std::size_t pixel_stride=slots*slot_stride+1;
                const std::size_t row_pitch=width*pixel_stride+3;
                const EqaaPlaneTransfer transfer{width,height,slots,components,
                                                  row_pitch,pixel_stride,slot_stride};
                const auto required=transfer.RequiredWords();
                assert(required&&*required==transfer.Offset(width-1,height-1,slots-1)+components);
                std::vector<Raw> words(height*row_pitch+7,sentinel);
                std::vector<bool> touched(words.size());
                for(Raw y=0;y<height;++y)for(Raw x=0;x<width;++x)
                    for(Raw slot=0;slot<slots;++slot)
                        for(Raw c=0;c<components;++c)
                            touched[transfer.Offset(x,y,slot)+c]=true;
                if(components==4) {
                    std::vector<RawColor> values(transfer.SlotCount());
                    for(Raw k=0;k<values.size();++k)
                        values[k]={k&255u,(k+1)&255u,(k+2)&255u,255};
                    assert(ExportEqaaColor(transfer,values,words,ColorFormat::Unorm8));
                    assert(ImportEqaaColor(transfer,words,ColorFormat::Unorm8)==values);
                    const auto original=words;
                    values.back()[3]=256;
                    assert(!ExportEqaaColor(transfer,values,words,ColorFormat::Unorm8));
                    assert(words==original);
                    assert(!ImportEqaaDepth(transfer,words,DepthFormat::Float32));
                    assert(!ImportEqaaColor(transfer,std::span{words}.first(*required-1),
                                            ColorFormat::Unorm8));
                    auto invalid=words;
                    invalid[*required-1]=256;
                    assert(!ImportEqaaColor(transfer,invalid,ColorFormat::Unorm8));
                } else {
                    std::vector<EqaaAnchor> values(transfer.SlotCount());
                    for(Raw k=0;k<values.size();++k)
                        values[k]={bits(float(k)/float(values.size())),std::uint8_t(k)};
                    assert(ExportEqaaDepth(transfer,values,words,DepthFormat::Float32));
                    assert(ImportEqaaDepth(transfer,words,DepthFormat::Float32)==values);
                    const auto original=words;
                    values.back().depth=0x7fc00000u;
                    assert(!ExportEqaaDepth(transfer,values,words,DepthFormat::Float32));
                    assert(words==original);
                    assert(!ImportEqaaColor(transfer,words,ColorFormat::Float32));
                    auto invalid=words;
                    invalid[*required-1]=256;
                    assert(!ImportEqaaDepth(transfer,invalid,DepthFormat::Float32));
                }
                for(std::size_t k=0;k<words.size();++k)
                    if(!touched[k])assert(words[k]==sentinel);
                auto invalid=transfer;
                invalid.slot_stride=components-1;assert(!invalid.RequiredWords());
                invalid=transfer;invalid.pixel_stride=1;assert(!invalid.RequiredWords());
                invalid=transfer;invalid.row_pitch=1;assert(!invalid.RequiredWords());
                invalid=transfer;invalid.slots=3;assert(!invalid.RequiredWords());
            }
        }
    }
    const EqaaPlaneTransfer huge{1,2,1,4,std::numeric_limits<std::size_t>::max(),4,4};
    assert(!huge.RequiredWords());
    const EqaaPlaneTransfer color{1,1,1,4,4,4,4};
    const std::array<RawColor,1> packed{{{1023,1023,1023,3}}};
    std::array<Raw,4> words{};
    assert(ExportEqaaColor(color,packed,words,ColorFormat::Unorm1010102));
    assert(ImportEqaaColor(color,words,ColorFormat::Unorm1010102));
    words[3]=4;
    assert(!ImportEqaaColor(color,words,ColorFormat::Unorm1010102));
    const EqaaPlaneTransfer depth{1,1,1,2,2,2,2};
    const std::array<EqaaAnchor,1> anchors{{{65536,1}}};
    assert(!ExportEqaaDepth(depth,anchors,words,DepthFormat::Unorm16));
    words[0]=65535;words[1]=255;
    assert(ImportEqaaDepth(depth,words,DepthFormat::Unorm16));
    words[0]=65536;
    assert(!ImportEqaaDepth(depth,words,DepthFormat::Unorm16));
}

static void TestEqaaPhysicalReplay() {
    const auto bits=[](float f){return std::bit_cast<Raw>(f);};
    MergerState state;
    state.depth_format=DepthFormat::Float32;
    state.depth_test=state.depth_write=true;
    state.depth_compare=Compare::Less;
    state.stencil_test=true;
    state.front.pass=StencilOp::ReplaceOp;
    state.front.op_ref=19;
    state.targets[0].format=ColorFormat::Unorm8;
    state.targets[1].format=ColorFormat::Unorm8;
    EqaaFrame frame;
    frame.width=2;frame.height=1;frame.coverage=4;
    const auto all=MakeEqaaMap({0,0,0,0});
    const auto pairs=MakeEqaaMap({0,0,1,1});
    const auto alternating=MakeEqaaMap({0,1,0,1});
    const auto identity=MakeEqaaMap({0,1,2,3});
    const RawColor black{0,0,0,255},green{0,255,0,255},red{255,0,0,255};
    frame.colors[0]={2,{all,pairs},{black,green,black,green}};
    frame.colors[1]={4,{identity,identity},{black,black,black,black,green,green,green,green}};
    frame.depth={2,{all,alternating},{{bits(1.f),0},{bits(0.9f),11},{bits(1.f),0},{bits(0.5f),7}}};
    assert(frame.Valid(state)&&EqaaReplayFits(frame));
    assert(!EqaaReplayFits(frame,1));
    auto initial=frame;
    const auto logical=frame.Expand(state);
    assert(logical&&logical->size()==8);
    assert((*logical)[0].colors[0]==black&&(*logical)[3].colors[0]==black);
    assert((*logical)[4].depth==bits(1.f)&&(*logical)[5].depth==bits(0.5f));
    // All aliases at pixel zero initially share one color and depth slot.
    // A captured reassignment separates the two passing coverage samples.
    ShaderResult shader;
    shader.colors[0]={1.f,0.f,0.f,1.f};
    shader.colors[1]={1.f,1.f,1.f,1.f};
    shader.written[0]=shader.written[1]=15;
    const OrderedSampleEvent events[]={
        {0,0,{0.25f,true,true},shader},{1,1,{0.25f,true,true},shader},
        {2,4,{0.75f,true,true},shader},{3,6,{0.75f,true,true},shader}
    };
    const EqaaMapUpdate first_updates[]={{0,0,pairs},{0,TargetCount,pairs}};
    const EqaaMapUpdate second_updates[]={{1,0,alternating}};
    const EqaaEpoch epochs[]={{0,2,first_updates},{2,2,second_updates}};
    // Pixel 1's old color map is pairs. Reassigning its untouched samples
    // to one slot would conflict (their prior values differ); change the
    // input to the uniform color profile for this explicit observation.
    frame.colors[0].storage[3]=black;
    initial=frame;
    auto reference=frame.Expand(state);
    assert(reference&&MergeLateBatch(state,*reference,events).status==MergeStatus::Success);
    const auto result=ReplayEqaaCpu(state,frame,events,epochs);
    assert(result.status==EqaaReplayStatus::Success&&result.passed==4);
    assert(result.epochs==2&&result.events==4);
    auto expanded=frame.Expand(state);
    assert(expanded&&expanded->size()==reference->size());
    for(std::size_t k=0;k<expanded->size();++k) {
        assert((*expanded)[k].depth==(*reference)[k].depth);
        assert((*expanded)[k].stencil==(*reference)[k].stencil);
        assert((*expanded)[k].colors==(*reference)[k].colors);
    }
    assert(frame.colors[0].storage[0]==red&&frame.colors[0].storage[1]==black);
    assert(frame.colors[0].storage[2]==red&&frame.colors[0].storage[3]==black);
    assert(frame.depth.storage[0]==(EqaaAnchor{bits(0.25f),19}));
    assert(frame.depth.storage[1]==(EqaaAnchor{bits(1.f),0}));
    const auto resolved=ResolveEqaaPlane(frame,0,ColorFormat::Unorm8);
    assert(resolved&&resolved->size()==2);
    for(const auto& p:*resolved)assert((p==RawColor{128,0,0,255}));
    assert(!ResolveEqaaPlane(frame,0,ColorFormat::Uint8));
    assert(!ResolveEqaaPlane(frame,TargetCount,ColorFormat::Unorm8));
    // Every failure, including a failure after an earlier valid epoch,
    // leaves all physical samples and mappings unchanged.
    for(Raw failure=0;failure<9;++failure) {
        auto test=initial;
        auto batch=std::vector<OrderedSampleEvent>(std::begin(events),std::end(events));
        auto schedule=std::array{epochs[0],epochs[1]};
        auto bad_updates=std::vector<EqaaMapUpdate>(std::begin(second_updates),std::end(second_updates));
        if(failure==0)schedule[1].first_event=1;
        if(failure==1)schedule[1].event_count=3;
        if(failure==2)batch[3].ordinal=batch[2].ordinal;
        if(failure==3)batch[3].sample=8;
        if(failure==4)bad_updates[0].pixel=2;
        if(failure==5)bad_updates.push_back(bad_updates[0]);
        if(failure==6)bad_updates[0].next[3]=2;
        if(failure==7)bad_updates[0].next=pairs; // red/black slot collision
        if(failure==8)batch[3].shader.colors[0][0]=std::numeric_limits<float>::quiet_NaN();
        schedule[1].updates=bad_updates;
        const auto rejected=ReplayEqaaCpu(state,test,batch,schedule);
        assert(rejected.status!=EqaaReplayStatus::Success);
        assert(test==initial);
    }
    // An arbitrary backend is not allowed to publish its partial failure.
    auto failed=initial;
    unsigned calls=0;
    const auto rejected=ReplayEqaa(state,failed,events,epochs,
        [&](const auto& st,auto samples,auto batch) {
            if(++calls==2) {
                samples[0].depth=bits(0.f);
                return BatchResult{MergeStatus::InvalidExport};
            }
            return MergeLateBatch(st,samples,batch);
        });
    assert(rejected.status==EqaaReplayStatus::MergeFailed&&failed==initial);
    // A map-only epoch can rotate physical slot IDs without changing any
    // logical value or overwriting unreferenced storage.
    EqaaFrame rotate=frame;
    const EqaaMapUpdate map_only[]={{0,0,MakeEqaaMap({1,1,0,0})}};
    const EqaaEpoch rotate_epoch{0,0,map_only};
    const auto rotated=ReplayEqaaCpu(state,rotate,{},std::span{&rotate_epoch,1});
    assert(rotated.status==EqaaReplayStatus::Success&&rotated.passed==0);
    assert(rotate.colors[0].storage[0]==black&&rotate.colors[0].storage[1]==red);
    auto rotated_logical=rotate.Expand(state);
    for(std::size_t k=0;k<expanded->size();++k)
        assert((*rotated_logical)[k].colors==(*expanded)[k].colors);
    auto undefined=initial;
    undefined.colors[0].maps[0][0]=UndefinedEqaaSlot;
    assert(undefined.Valid(state)&&!undefined.Expand(state));
    auto invalid=initial;
    invalid.colors[0].storage.pop_back();
    assert(!invalid.Valid(state)&&!invalid.Expand(state));
}

static void TestEqaaOverflowRetention() {
    using namespace Shader::Fragment;
    const RawColor ten{10, 0, 0, 255};
    const RawColor twenty{20, 0, 0, 255};
    const RawColor thirty{30, 0, 0, 255};
    {
        EqaaColorPlane plane{2, {}, {ten, twenty}};
        EqaaMap map = MakeEqaaMap({0, 0, 1, 1});
        std::array<SampleState, 4> logical{};
        for (auto& sample : logical)
            sample.colors[0] = twenty;
        const std::array<Raw, 4> updated{1, 1, 1, 1};
        assert(CompactEqaaColorPlane(plane, map, logical, 0, 4, 0, updated));
        assert(map == MakeEqaaMap({1, 1, 1, 1}));
        assert((plane.storage == std::vector<RawColor>{ten, twenty}));
    }
    {
        EqaaColorPlane plane{2, {}, {ten, twenty}};
        EqaaMap map = MakeEqaaMap({0, 1, 1, 0});
        std::array<SampleState, 4> logical{};
        logical[0].colors[0] = ten;
        logical[1].colors[0] = thirty;
        logical[2].colors[0] = twenty;
        logical[3].colors[0] = ten;
        const std::array<Raw, 4> updated{0, 1, 0, 0};
        assert(CompactEqaaColorPlane(plane, map, logical, 0, 4, 0, updated));
        // Unupdated classes 10 and 20 survive. The overflowing 30 class
        // reuses its still-retained source slot and therefore resolves to 20.
        assert(map == MakeEqaaMap({0, 1, 1, 0}));
        assert((plane.storage == std::vector<RawColor>{ten, twenty}));
    }
    {
        EqaaColorPlane plane{2, {}, {ten}};
        EqaaMap map = MakeEqaaMap({0, 0, 0, 0});
        const auto original_map = map;
        const auto original_storage = plane.storage;
        std::array<SampleState, 4> logical{};
        for (auto& sample : logical)
            sample.colors[0] = ten;
        assert(!CompactEqaaColorPlane(plane, map, logical, 0, 4, 0));
        assert(map == original_map && plane.storage == original_storage);
    }
}

int main() {
    TestEqaaMapTransport();
    TestEqaaPhysicalReplay();
    TestEqaaOverflowRetention();
    TestEqaaPlaneTransfer();
    TestIntegerAttachments();
    TestColorAttachmentLayouts();
    TestEqaaMapping();
    TestSharedDepthAnchorOrder();
    TestEarlyDepthFailureProof();
    TestDepthAnchorPropagation();
    AlphaCoverageProfile profile;
    profile.samples = 4;
    profile.dither = {0, 2, 4, 6};
    for (Raw lane = 0; lane < 4; ++lane) {
        for (Raw s = 0; s < 4; ++s)
            profile.threshold[lane][s] = float((s + lane) % 4 + 1) / 5.f;
        profile.inclusive[lane] = 15;
    }
    assert(profile.Valid());
    AlphaCoverageState alpha_coverage{true, profile.dither, &profile};
    assert(AlphaCoverageMask(alpha_coverage, 4, 0, 0.f) == 0u);
    assert(AlphaCoverageMask(alpha_coverage, 4, 0, 1.f) == 15u);
    assert(AlphaCoverageMask(alpha_coverage, 4, 0, 0.4f) == 3u);
    assert(AlphaCoverageMask(alpha_coverage, 4, 1, 0.4f) == 9u);
    profile.inclusive[0] = 0;
    assert(AlphaCoverageMask(alpha_coverage, 4, 0, 0.4f) == 1u);
    assert(!AlphaCoverageMask(alpha_coverage, 8, 0, 0.4f));
    alpha_coverage.profile = nullptr;
    assert(!AlphaCoverageMask(alpha_coverage, 4, 0, 0.4f));
    assert(AlphaCoverageMask(alpha_coverage, 4, 3, 1.f) == 15u);
    assert(!AlphaCoverageMask(alpha_coverage, 4, 4, 1.f));
    assert(!AlphaCoverageMask(alpha_coverage, 4, 0, std::numeric_limits<float>::quiet_NaN()));

    std::uint64_t checks = 0;
    // Check sparse guest factor mapping without relying on enum ordinal equality.
    for (Raw code = 0; code < 32; ++code) {
        const auto factor = DecodeSingleSourceBlendFactor(code);
        assert(factor.has_value() ==
               (code <= 10 || code == 13 || code == 14 || code == 19 || code == 20));
        ++checks;
    }
    assert(DecodeSingleSourceBlendFactor(13) == BlendFactor::ConstantColor);
    assert(DecodeSingleSourceBlendFactor(14) == BlendFactor::OneMinusConstantColor);
    assert(DecodeSingleSourceBlendFactor(19) == BlendFactor::ConstantAlpha);
    assert(DecodeSingleSourceBlendFactor(20) == BlendFactor::OneMinusConstantAlpha);
    const auto rgb = DecodeSingleSourceBlendEquation(4, 5, 0);
    const auto alpha = DecodeSingleSourceBlendEquation(1, 0, 4);
    assert(rgb && rgb->src == BlendFactor::SrcAlpha && rgb->dst == BlendFactor::OneMinusSrcAlpha);
    assert(alpha && alpha->op == BlendOp::ReverseSubtract);
    assert(!DecodeSingleSourceBlendEquation(15, 1, 0));
    assert(!DecodeSingleSourceBlendEquation(1, 0, 5));
    for (Raw op = 0; op < 256; ++op) {
        assert(SupportsGuestColorLogic(op, ColorFormat::Unorm8, false, false) == (op % 17 == 0));
        ++checks;
    }
    assert(!SupportsGuestColorLogic(0x66, ColorFormat::Unorm8, true, false));
    assert(!SupportsGuestColorLogic(0x66, ColorFormat::Unorm8, false, true));
    assert(!SupportsGuestColorLogic(0x66, ColorFormat::Srgb8, false, false));
    assert(!SupportsGuestColorLogic(0x66, ColorFormat::Float32, false, false));
    assert(!SupportsGuestColorLogic(0x111, ColorFormat::Unorm8, false, false));
    assert(SupportsGuestColorLogic(0xcc, ColorFormat::Float32, true, true));
    // Exhaust every ROP3 truth table over all binary input combinations.
    for (Raw op = 0; op < 256; ++op) {
        for (Raw b = 0; b < 2; ++b) {
            for (Raw s = 0; s < 2; ++s) {
                for (Raw d = 0; d < 2; ++d) {
                    const Raw expected = (op >> (b * 4 + s * 2 + d)) & 1;
                    assert((Logic(static_cast<std::uint8_t>(op), s, d, b) & 1) == expected);
                    ++checks;
                }
            }
        }
    }
    StencilFace face;
    face.test_ref = 0x96;
    face.op_ref = 0x53;
    for (Raw old = 0; old < 256; ++old) {
        const Raw expected[] = {old, 0, 255, 0x96, 0x53, std::min(old + 1, 255u),
            old == 0 ? 0 : old - 1, ~old, old + 1, old - 1, old & 0x53, old | 0x53,
            old ^ 0x53, ~(old & 0x53), ~(old | 0x53), ~(old ^ 0x53)};
        for (Raw op = 0; op < 16; ++op) {
            for (Raw mask : {0u, 0x0fu, 0xaau, 255u}) {
                face.write_mask = static_cast<std::uint8_t>(mask);
                assert(ApplyStencil(static_cast<StencilOp>(op), static_cast<std::uint8_t>(old), face) ==
                       ((old & ~mask) | (expected[op] & mask)));
                ++checks;
            }
        }
    }
    for (Raw v = 0; v < 256; ++v) {
        for (unsigned c = 0; c < 4; ++c) {
            for (auto f : {ColorFormat::Unorm8, ColorFormat::Srgb8}) {
                assert(EncodeColor(f, DecodeColor(f, v, c), c) == v);
                ++checks;
            }
        }
    }
    for (Raw raw = 0; raw < 65536; ++raw) {
        assert(EncodeColor(ColorFormat::Unorm16, DecodeColor(ColorFormat::Unorm16, raw, 0), 0) == raw);
        const Raw snorm = raw == 0x8000u ? 0x8001u : raw;
        assert(EncodeColor(ColorFormat::Snorm16, DecodeColor(ColorFormat::Snorm16, raw, 0), 0) == snorm);
        if ((raw & 0x7c00u) != 0x7c00u)
            assert(EncodeHalf(DecodeHalf(raw)) == raw);
        ++checks;
    }
    for (Raw raw = 0; raw < 256; ++raw)
        assert(EncodeColor(ColorFormat::Snorm8, DecodeColor(ColorFormat::Snorm8, raw, 0), 0) ==
               (raw == 128 ? 129u : raw));
    for (Raw c = 0; c < 4; ++c)
        for (Raw raw = 0; raw <= ColorComponentMask(ColorFormat::Unorm1010102,c); ++raw)
            assert(EncodeColor(ColorFormat::Unorm1010102,
                       DecodeColor(ColorFormat::Unorm1010102,raw,c),c) == raw);
    assert(EncodeHalf(1.f + 1.f/2048) == 0x3c00);
    assert(EncodeHalf(1.f + 3.f/2048) == 0x3c02);
    assert(EncodeHalf(std::ldexp(1.f,-25)) == 0);
    assert(EncodeHalf(std::ldexp(3.f,-25)) == 2);
    assert(EncodeHalf(65520.f) == 0x7c00);
    assert(EncodeHalf(-0.f) == 0x8000);
    for (Raw code = 15; code <= 18; ++code) {
        assert(!DecodeGuestBlendFactor(code,false));
        assert(DecodeGuestBlendFactor(code,true) == static_cast<BlendFactor>(code-2));
    }
    for (Raw z = 0; z < 65536; ++z) {
        assert(EncodeDepth(DepthFormat::Unorm16, DecodeDepth(DepthFormat::Unorm16, z)) == z);
        ++checks;
    }

    MergerState state;
    state.depth_format = DepthFormat::Float32;
    state.depth_test = state.depth_write = true;
    state.depth_compare = Compare::Less;
    state.stencil_test = true;
    state.front.pass = StencilOp::AddClamp;
    state.front.depth_fail = StencilOp::ReplaceOp;
    state.front.op_ref = 7;
    state.targets[0].format = ColorFormat::Unorm8;
    state.targets[1].format = ColorFormat::Float32;
    state.targets[0].blend = true;
    state.targets[0].rgb = {BlendFactor::SrcAlpha, BlendFactor::OneMinusSrcAlpha, BlendOp::Add};
    state.targets[0].separate_alpha = true;
    SampleState sample;
    sample.depth = std::bit_cast<Raw>(1.f);
    ShaderResult shader;
    shader.colors[0] = {1.f, 0.f, 0.f, 0.5f};
    shader.colors[1] = {2.f, -1.f, 0.f, 1.f};
    shader.written[0] = 15;
    shader.written[1] = 3;
    SampleInput input{0.5f, true, true};
    auto admission = Admit(state, input, sample);
    assert(admission.invoke && !admission.early_committed);
    assert(DecodeDepth(state.depth_format, sample.depth) == 1.f);
    auto result = Finish(state, input, admission, shader, sample);
    assert(result.status == MergeStatus::Success && result.query_pass && result.targets_written == 3);
    assert(sample.stencil == 1 && DecodeDepth(state.depth_format, sample.depth) == 0.5f);
    assert(sample.colors[0][0] == 128 && sample.colors[0][3] == 128);
    assert(std::bit_cast<float>(sample.colors[1][0]) == 2.f);
    assert(std::bit_cast<float>(sample.colors[1][1]) == -1.f);
    auto first = sample;
    input.depth = 0.75f;
    admission = Admit(state, input, sample);
    assert(admission.invoke);
    result = Finish(state, input, admission, shader, sample);
    assert(!result.query_pass && sample.stencil == 7 && sample.colors == first.colors);
    shader.killed = true;
    input.depth = 0.25f;
    first = sample;
    admission = Admit(state, input, sample);
    result = Finish(state, input, admission, shader, sample);
    assert(!result.query_pass && sample.depth == first.depth && sample.stencil == first.stencil);

    state.schedule = Schedule::EarlyCommit;
    admission = Admit(state, input, sample);
    assert(admission.invoke && admission.early_committed);
    assert(DecodeDepth(state.depth_format, sample.depth) == 0.25f && sample.stencil == 8);
    first = sample;
    result = Finish(state, input, admission, shader, sample);
    assert(result.query_pass && sample.depth == first.depth && sample.colors == first.colors);
    shader.depth = 0.1f;
    assert(Finish(state, input, admission, shader, sample).status == MergeStatus::UnsupportedSchedule);
    shader.depth.reset();
    shader.killed = false;

    state.schedule = Schedule::EarlyTestLateCommit;
    input.depth = 0.75f;
    shader.depth = 0.125f;
    admission = Admit(state, input, sample);
    assert(admission.invoke && !admission.early.depth_pass && !admission.early_committed);
    result = Finish(state, input, admission, shader, sample);
    assert(result.query_pass && DecodeDepth(state.depth_format, sample.depth) == 0.125f);
    shader.depth.reset();

    // ReZ is admitted through the same post-shader test used by the virtual
    // merger: an input depth that fails may still pass with exported depth.
    state.schedule = Schedule::Late;
    sample.depth = std::bit_cast<Raw>(0.5f);
    input.depth = 0.7f;
    shader.depth = 0.3f;
    admission = Admit(state, input, sample);
    assert(admission.invoke && !admission.early_committed);
    result = Finish(state, input, admission, shader, sample);
    assert(result.query_pass && sample.depth == std::bit_cast<Raw>(0.3f));
    shader.depth.reset();

    // Ordered blending; missing dual-source input is a transactional failure.
    state.depth_test = state.depth_write = state.stencil_test = false;
    state.targets[0].rgb = {BlendFactor::SrcAlpha, BlendFactor::OneMinusSrcAlpha, BlendOp::Add};
    SampleState samples[1]{};
    OrderedSampleEvent events[] = {{1, 0, input, shader}, {2, 0, input, shader}};
    events[1].shader.colors[0] = {0.f, 0.f, 1.f, 0.5f};
    assert(MergeLateBatch(state, samples, events).passed == 2);
    assert(samples[0].colors[0][0] == 64 && samples[0].colors[0][2] == 128);
    first = samples[0];
    events[1].ordinal = 1;
    assert(MergeLateBatch(state, samples, events).status == MergeStatus::InvalidOrder);
    assert(samples[0].colors == first.colors);
    events[1].ordinal = 2;
    state.targets[0].rgb.src = BlendFactor::Src1Alpha;
    events[0].shader.source1 = Color{0, 0, 0, 0.25f};
    assert(MergeLateBatch(state, samples, events).status == MergeStatus::InvalidExport);
    assert(samples[0].colors == first.colors);
    events[1].shader.source1 = Color{0, 0, 0, 0.5f};
    assert(MergeLateBatch(state, samples, events).status == MergeStatus::Success);
    std::cout << "Fragment merger numeric checks: " << checks << '\n';
}
