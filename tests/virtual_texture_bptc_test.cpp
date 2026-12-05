// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader_recompiler/virtual_texture_decode.h"
#include "shader_recompiler/virtual_texture_srgb.h"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <cmath>

#define CHECK(x) do { if (!(x)) { std::cerr << "FAIL line " << __LINE__ << ": " << #x << '\n'; std::abort(); } } while (false)
using namespace Shader::Virtual::Texture;
using Word = std::uint32_t;
using Encoded = std::array<std::uint8_t, 16>;

Encoded RandomBlock(Word& state) {
    Encoded b{};
    for (auto& x : b) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        x = static_cast<std::uint8_t>(state);
    }
    return b;
}
// Recover binary16 without rounding: BC6H produces exactly representable half values.
unsigned ExactHalf(float f) {
    const Word u = std::bit_cast<Word>(f);
    const unsigned sign = (u >> 16) & 0x8000u;
    const unsigned exp = (u >> 23) & 255u, mant = u & 0x7fffffu;
    if (exp == 0) { CHECK(mant == 0); return sign; }
    if (exp == 255) { CHECK(mant % 8192 == 0); return sign | 0x7c00 | (mant >> 13); }
    if (exp >= 113) {
        CHECK(exp <= 142 && mant % 8192 == 0);
        return sign | ((exp - 112) << 10) | (mant >> 13);
    }
    CHECK(exp >= 103);
    const unsigned shift = 126 - exp;
    CHECK(((mant | 0x800000u) & ((1u << shift) - 1)) == 0);
    return sign | ((mant | 0x800000u) >> shift);
}
void TestBC6() {
    // Reference hashes generated from the upstream bcdec endpoint extraction
    // and unquantization algorithm, using 512 deterministic blocks per mode.
    // Not a hardware/PS4 precision oracle.
    constexpr Word expected[2][14]{
        {0x7137df8c,0x6c352970,0x58b0a1b6,0xf30645da,0xb451ed5c,0x1aa36182,0xa9d97310,0x39adfdd0,0x87128e41,0x26307532,0x35416933,0xb015a1b0,0x3ad413e6,0xdde68703},
        {0x6a9d341c,0xfe430cd5,0xdc6ce942,0x21767c94,0x5a4056fe,0x61cfe94b,0xac471926,0x6f2c992c,0x36bb3278,0xd8f0e010,0x98945526,0x8df07ae4,0x99b43627,0xdd5f7e5a},
    };
    for (unsigned signed_format = 0; signed_format < 2; ++signed_format) {
        for (unsigned m = 0; m < Bptc::ModeCode.size(); ++m) {
            Word rng = 0x274bc601, hash = 2166136261u;
            const unsigned mode = Bptc::ModeCode[m];
            for (unsigned i = 0; i < 512; ++i) {
                auto b = RandomBlock(rng);
                b[0] = (b[0] & ~(mode < 2 ? 3u : 31u)) | mode;
                Block out{};
                CHECK(DecodeBlock(signed_format ? BlockFormat::BC6S : BlockFormat::BC6U, b, out));
                for (const auto& pixel : out) {
                    CHECK(pixel[3] == 1.f);
                    for (float f : pixel) hash = (hash ^ ExactHalf(f)) * 16777619u;
                }
            }
            if (hash != expected[signed_format][m]) {
                std::cerr << "BC6 mode " << m << " signed " << signed_format << " hash " << std::hex << hash << '\n';
                std::abort();
            }
        }
        for (unsigned code : {19u,23u,27u,31u}) {
            Encoded b{}; b[0] = static_cast<std::uint8_t>(code);
            Block out{};
            CHECK(DecodeBlock(signed_format ? BlockFormat::BC6S : BlockFormat::BC6U, b, out));
            for (auto pixel : out) CHECK((pixel == Texel{0,0,0,1}));
        }
    }
}
void TestBC7() {
    // Reference hashes from the independent Pillow DDS decoder (valid BC7 modes).
    constexpr Word expected[8]{0xb0936cab,0xc30ac1ba,0x2ffd2d6b,0xaa7a401e,0xd2aa6c52,0x2a148b17,0xe9444f58,0xd7a46095};
    for (unsigned m = 0; m < 8; ++m) {
        Word rng = 0x274bc701, hash = 2166136261u;
        for (unsigned i = 0; i < 512; ++i) {
            auto b = RandomBlock(rng);
            b[0] = (b[0] & ~((1u << (m + 1)) - 1)) | (1u << m);
            Block out{};
            CHECK(DecodeBlock(BlockFormat::BC7, b, out));
            for (const auto& pixel : out)
                for (float f : pixel) {
                    CHECK(f >= 0.f && f <= 1.f);
                    hash = (hash ^ static_cast<unsigned>(std::lround(f * 255.f))) * 16777619u;
                }
        }
        CHECK(hash == expected[m]);
    }
    Block zero{};
    zero.fill({1,1,1,1});
    CHECK(DecodeBlock(BlockFormat::BC7, Encoded{}, zero));
    for (auto pixel : zero) CHECK((pixel == Texel{0,0,0,0}));
}
void TestImages() {
    Word rng = 0x274bc601;
    for (const auto format : {BlockFormat::BC6U, BlockFormat::BC6S, BlockFormat::BC7}) {
        std::array<std::uint8_t, 64> bytes{};
        std::array<Block,4> blocks{};
        for (unsigned i=0;i<4;++i) {
            auto b = RandomBlock(rng);
            if (format==BlockFormat::BC7) b[0] |= 1u;
            else b[0] &= ~3u;
            std::copy(b.begin(), b.end(), bytes.begin()+i*16);
            CHECK(DecodeBlock(format,b,blocks[i]));
        }
        std::array<Word,5*7*4> image{};
        CHECK(DecodeImage(format,5,7,bytes,image));
        for (unsigned y=0;y<7;++y) for(unsigned x=0;x<5;++x) for(unsigned c=0;c<4;++c)
            CHECK(image[(y*5+x)*4+c] == std::bit_cast<Word>(blocks[y/4*2+x/4][y%4*4+x%4][c]));
        if(format==BlockFormat::BC7) {
            auto linear=image;
            CHECK(LinearizeSrgbImage(linear));
            for(unsigned i=0;i<5*7;++i) CHECK(linear[i*4+3]==image[i*4+3]);
        }
        const auto original=image;
        CHECK(!DecodeImage(format,5,7,std::span{bytes}.first(63),image));
        CHECK(image==original);
        CHECK(!DecodeImage(format,0,7,bytes,image));
        CHECK(!DecodeImage(format,5,7,bytes,std::span{image}.first(image.size()-1)));
        Block out{}; CHECK(!DecodeBlock(format,std::span{bytes}.first(15),out));
        CHECK(!DecodeBlock(format,std::span{bytes}.first(17),out));
    }
}
int main() {
    // Validate conversion for every binary16 encoding, including signed zeros,
    // infinities and NaN payloads (the decoder's format conversion is bitwise).
    for (unsigned h=0;h<65536;++h) CHECK(ExactHalf(Bptc::HalfToFloat(h))==h);
    TestBC6(); TestBC7(); TestImages();
    std::cout << "PASS: BC6H 14 modes x 2 x 512; BC7 8 modes x 512; 65536 binary16 patterns; reserved modes; image bounds and sRGB\n";
}
