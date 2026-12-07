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

int main() {
    TestIntegerAttachments();
    TestColorAttachmentLayouts();
    TestEqaaMapping();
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

    // Ordered blending; missing dual-source input is a transactional failure.
    state.schedule = Schedule::Late;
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
