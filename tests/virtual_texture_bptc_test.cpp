// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader_recompiler/virtual_texture_decode.h"
#include "shader_recompiler/virtual_texture_srgb.h"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <cmath>
#include <vector>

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
// Independent byte encoders and expected values for the uncompressed
// snapshot path. Test every normalized/half input value rather than only
// the endpoints, and test each packed field in isolation.
using Encoding = ComponentEncoding;

Word FloatBits(float value) {
    return std::bit_cast<Word>(value);
}

void StoreLittle(std::span<std::uint8_t> bytes, Word value) {
    CHECK(bytes.size() <= sizeof(Word));
    for (unsigned i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::uint8_t>(value >> (8 * i));
}

std::array<Word, 4> DecodeSingle(const LinearFormat& format, Word packed) {
    std::array<std::uint8_t, 4> bytes{};
    CHECK(format.bytes <= bytes.size());
    StoreLittle(std::span{bytes}.first(format.bytes), packed);
    std::array<Word, 4> result{};
    CHECK(DecodeLinearImage(format, 1, 1, std::span{bytes}.first(format.bytes), result));
    return result;
}

void TestNormalizedLinear() {
    for (const unsigned bits : {8u, 16u}) {
        const auto unorm = PlainFormat(Encoding::Unorm, bits, 1);
        const auto snorm = PlainFormat(Encoding::Snorm, bits, 1);
        const unsigned count = 1u << bits;
        const int sign = static_cast<int>(count / 2);
        for (unsigned raw = 0; raw < count; ++raw) {
            auto u = DecodeSingle(unorm, raw);
            auto s = DecodeSingle(snorm, raw);
            const float expected_u =
                static_cast<float>(static_cast<double>(raw) / (count - 1));
            const int signed_raw = raw < static_cast<unsigned>(sign)
                                       ? static_cast<int>(raw)
                                       : static_cast<int>(raw) - static_cast<int>(count);
            const float expected_s = static_cast<float>(
                std::max(-1.0, static_cast<double>(signed_raw) / (sign - 1)));
            CHECK((u == std::array<Word, 4>{FloatBits(expected_u), 0, 0, FloatBits(1.f)}));
            CHECK((s == std::array<Word, 4>{FloatBits(expected_s), 0, 0, FloatBits(1.f)}));
        }
    }
    const auto rg = PlainFormat(Encoding::Unorm, 8, 2);
    const std::array<std::uint8_t, 8> texels{0, 255, 255, 0, 64, 128, 192, 16};
    std::array<Word, 16> image{};
    CHECK(DecodeLinearImage(rg, 2, 2, texels, image));
    for (unsigned pixel = 0; pixel < 4; ++pixel) {
        CHECK(image[pixel * 4] == FloatBits(float(texels[pixel * 2]) / 255.f));
        CHECK(image[pixel * 4 + 1] == FloatBits(float(texels[pixel * 2 + 1]) / 255.f));
        CHECK(image[pixel * 4 + 2] == 0);
        CHECK(image[pixel * 4 + 3] == FloatBits(1.f));
    }
    auto swizzled = image;
    CHECK(SwizzleRgba32f(swizzled, 0x1545u));
    for (unsigned pixel = 0; pixel < 4; ++pixel) {
        CHECK(swizzled[pixel * 4] == image[pixel * 4 + 1]);
        CHECK(swizzled[pixel * 4 + 1] == image[pixel * 4]);
        CHECK(swizzled[pixel * 4 + 2] == image[pixel * 4 + 1]);
        CHECK(swizzled[pixel * 4 + 3] == FloatBits(1.f));
    }
}

void TestFloatLinear() {
    const auto half = PlainFormat(Encoding::Float16, 16, 1);
    for (unsigned raw = 0; raw < 65536; ++raw) {
        const auto result = DecodeSingle(half, raw);
        CHECK(ExactHalf(std::bit_cast<float>(result[0])) == raw);
        CHECK(result[1] == 0 && result[2] == 0 && result[3] == FloatBits(1.f));
    }
    const auto rgba = PlainFormat(Encoding::Float32, 32, 4);
    constexpr std::array<Word, 8> expected{
        0x80000000u, 0x7fc12345u, 0x00000001u, 0x7f800000u,
        0xff800000u, 0x7f812345u, 0x3f800000u, 0xbf800000u};
    std::array<std::uint8_t, 32> bytes{};
    for (unsigned i = 0; i < expected.size(); ++i)
        StoreLittle(std::span{bytes}.subspan(i * 4, 4), expected[i]);
    std::array<Word, 8> result{};
    CHECK(DecodeLinearImage(rgba, 2, 1, bytes, result));
    CHECK(result == expected);
}

void TestPackedNormalizedLinear() {
    // Explicit expected channel positions; do not derive the test from the
    // production field descriptors.
    struct PackedCase {
        LinearFormat format;
        std::array<unsigned, 4> shifts;
        std::array<unsigned, 4> widths;
        bool snorm;
    };
    constexpr std::array<PackedCase, 6> cases{{
        {R5G6B5Unorm, {11, 5, 0, 0}, {5, 6, 5, 0}, false},
        {A1R5G5B5Unorm, {10, 5, 0, 15}, {5, 5, 5, 1}, false},
        {R5G5B5A1Unorm, {11, 6, 1, 0}, {5, 5, 5, 1}, false},
        {B4G4R4A4Unorm, {4, 8, 12, 0}, {4, 4, 4, 4}, false},
        {A2B10G10R10Unorm, {0, 10, 20, 30}, {10, 10, 10, 2}, false},
        {A2B10G10R10Snorm, {0, 10, 20, 30}, {10, 10, 10, 2}, true},
    }};
    for (const auto& entry : cases) {
        CHECK(entry.format.Valid());
        for (unsigned channel = 0; channel < 4; ++channel) {
            if (!entry.widths[channel])
                continue;
            const unsigned count = 1u << entry.widths[channel];
            const int sign = static_cast<int>(count / 2);
            for (unsigned raw = 0; raw < count; ++raw) {
                const auto result = DecodeSingle(entry.format, raw << entry.shifts[channel]);
                for (unsigned c = 0; c < 4; ++c) {
                    float expected = !entry.widths[c] && c == 3 ? 1.f : 0.f;
                    if (c == channel) {
                        const int signed_raw = raw < static_cast<unsigned>(sign)
                                                   ? static_cast<int>(raw)
                                                   : static_cast<int>(raw) - int(count);
                        expected = entry.snorm
                                       ? float(std::max(-1.0, double(signed_raw) / (sign - 1)))
                                       : float(double(raw) / (count - 1));
                    }
                    CHECK(result[c] == FloatBits(expected));
                }
            }
        }
    }
}

void TestPackedFloatLinear() {
    for (unsigned channel = 0; channel < 3; ++channel) {
        const unsigned bits = channel == 2 ? 10 : 11;
        const unsigned shift = channel == 2 ? 22 : channel * 11;
        const unsigned fraction_bits = bits - 5;
        for (unsigned raw = 0; raw < (1u << bits); ++raw) {
            const auto result = DecodeSingle(B10G11R11Float, raw << shift);
            const unsigned exponent = raw >> fraction_bits;
            const unsigned mantissa = raw & ((1u << fraction_bits) - 1);
            const unsigned expected_half = (exponent << 10) |
                                           (mantissa << (10 - fraction_bits));
            CHECK(ExactHalf(std::bit_cast<float>(result[channel])) == expected_half);
            for (unsigned c = 0; c < 4; ++c)
                if (c != channel)
                    CHECK(result[c] == (c == 3 ? FloatBits(1.f) : 0u));
        }
    }
    for (unsigned exponent = 0; exponent < 32; ++exponent) {
        for (unsigned mantissa = 0; mantissa < 512; ++mantissa) {
            const Word encoded = (exponent << 27) | (mantissa << 18) |
                                 ((511 - mantissa) << 9) | mantissa;
            const auto result = DecodeSingle(E5B9G9R9Float, encoded);
            const double scale = std::ldexp(1.0, int(exponent) - 24);
            CHECK(result[0] == FloatBits(float(mantissa * scale)));
            CHECK(result[1] == FloatBits(float((511 - mantissa) * scale)));
            CHECK(result[2] == result[0]);
            CHECK(result[3] == FloatBits(1.f));
        }
    }
}

void TestLinearRejection() {
    auto format = PlainFormat(Encoding::Unorm, 8, 4);
    const std::array<std::uint8_t, 4> bytes{1, 2, 3, 4};
    std::array<Word, 4> output{7, 8, 9, 10};
    const auto before = output;
    CHECK(!DecodeLinearImage(format, 1, 1, std::span{bytes}.first(3), output));
    CHECK(!DecodeLinearImage(format, 1, 1, bytes, std::span{output}.first(3)));
    CHECK(!DecodeLinearImage(format, 0, 1, bytes, output));
    CHECK(!DecodeLinearImage(format, 16385, 1, bytes, output));
    format.fields[1].offset = 7;
    CHECK(!DecodeLinearImage(format, 1, 1, bytes, output));
    format.fields[1].offset = 32;
    CHECK(!DecodeLinearImage(format, 1, 1, bytes, output));
    format = PlainFormat(Encoding::Float32, 16, 2);
    CHECK(!DecodeLinearImage(format, 1, 1, bytes, output));
    format = E5B9G9R9Float;
    format.fields[2].encoding = Encoding::Unorm;
    CHECK(!DecodeLinearImage(format, 1, 1, bytes, output));
    CHECK(output == before);
    CHECK(!PlainFormat(Encoding::Unorm, 8, 5).Valid());
    CHECK(!PlainFormat(Encoding::Float32, 32, 3).Valid());
}

void TestIntegerScalarLinear() {
    for (const auto encoding : {Encoding::Uint, Encoding::Sint}) {
        for (const unsigned bits : {8u, 16u}) {
            const auto format = PlainFormat(encoding, bits, 1);
            CHECK(format.Valid() && format.Integer() && format.Components() == 1);
            const Word count = 1u << bits;
            for (Word raw = 0; raw < count; ++raw) {
                std::array<std::uint8_t, 2> original{};
                auto bytes = std::span{original}.first(format.bytes);
                StoreLittle(bytes, raw);
                std::array<Word, 4> value{};
                CHECK(DecodeLinearImage(format, 1, 1, bytes, value));
                const Word expected = encoding == Encoding::Sint && raw >= count / 2
                                          ? raw - count : raw;
                CHECK((value == std::array<Word, 4>{expected, 0, 0, 1}));
                std::array<std::uint8_t, 2> encoded{0x55, 0xaa};
                auto destination = std::span{encoded}.first(format.bytes);
                CHECK(EncodeLinearIntegerImage(format, 1, 1, value, destination));
                CHECK(std::ranges::equal(destination, bytes));
            }
        }
        const auto format = PlainFormat(encoding, 32, 1);
        for (const Word raw : {0u, 1u, 0x7fffffffu, 0x80000000u, 0xffffffffu,
                               0x7f800000u, 0x7fc12345u}) {
            std::array<std::uint8_t, 4> bytes{};
            StoreLittle(bytes, raw);
            std::array<Word, 4> value{};
            CHECK(DecodeLinearImage(format, 1, 1, bytes, value));
            CHECK((value == std::array<Word, 4>{raw, 0, 0, 1}));
            std::array<std::uint8_t, 4> encoded{};
            CHECK(EncodeLinearIntegerImage(format, 1, 1, value, encoded));
            CHECK(encoded == bytes);
        }
    }
}

void TestIntegerPackedLinear() {
    for (const bool signed_format : {false, true}) {
        const auto& format = signed_format ? A2B10G10R10Sint : A2B10G10R10Uint;
        CHECK(format.Valid() && format.Integer() && format.Components() == 4);
        constexpr std::array<unsigned, 4> shifts{0, 10, 20, 30};
        constexpr std::array<unsigned, 4> widths{10, 10, 10, 2};
        // Exhaust every component code while the other components contain
        // distinct values. This detects fields crossing byte boundaries
        // and inadvertent modification of neighboring components.
        for (unsigned channel = 0; channel < 4; ++channel) {
            const Word count = 1u << widths[channel];
            for (Word value = 0; value < count; ++value) {
                std::array<Word, 4> raw{0x155, 0x2aa, 0x3ff, 2};
                raw[channel] = value;
                Word packed = 0;
                for (unsigned c = 0; c < 4; ++c)
                    packed |= raw[c] << shifts[c];
                const auto decoded = DecodeSingle(format, packed);
                std::array<Word, 4> expected{};
                for (unsigned c = 0; c < 4; ++c) {
                    const Word limit = 1u << widths[c];
                    expected[c] = signed_format && raw[c] >= limit / 2
                                      ? raw[c] - limit : raw[c];
                }
                CHECK(decoded == expected);
                std::array<std::uint8_t, 4> encoded{};
                CHECK(EncodeLinearIntegerImage(format, 1, 1, expected, encoded));
                CHECK(ReadLittle(encoded) == packed);
            }
        }
    }
}

void TestIntegerMultichannelLinear() {
    // Use independently encoded byte patterns for the formats that have
    // 1, 2 or 4 components. Distinct values on every pixel and channel
    // expose accidental widening, swizzle or texel-stride errors.
    Word rng = 0x274bc801;
    constexpr unsigned width = 7, height = 3, pixels = width * height;
    for (const auto encoding : {Encoding::Uint, Encoding::Sint}) {
        for (const unsigned bits : {8u, 16u, 32u}) {
            for (const unsigned channels : {1u, 2u, 4u}) {
                const auto format = PlainFormat(encoding, bits, channels);
                CHECK(format.Valid() && format.Integer() && format.Components() == channels);
                const Word mask = bits == 32 ? ~Word{0} : (1u << bits) - 1;
                std::vector<std::uint8_t> bytes(pixels * format.bytes);
                std::array<Word, pixels * 4> expected{};
                for (unsigned pixel = 0; pixel < pixels; ++pixel) {
                    expected[pixel * 4 + 3] = 1;
                    for (unsigned channel = 0; channel < channels; ++channel) {
                        rng ^= rng << 13;
                        rng ^= rng >> 17;
                        rng ^= rng << 5;
                        const Word raw = rng & mask;
                        const Word sign = 1u << (bits - 1);
                        const Word canonical =
                            encoding == Encoding::Sint && (raw & sign) ? raw | ~mask : raw;
                        expected[pixel * 4 + channel] = canonical;
                        StoreLittle(std::span{bytes}.subspan(
                                        pixel * format.bytes + channel * (bits / 8), bits / 8),
                                    raw);
                    }
                }
                std::array<Word, pixels * 4> actual{};
                CHECK(DecodeLinearImage(format, width, height, bytes, actual));
                CHECK(actual == expected);
                std::vector<std::uint8_t> encoded(bytes.size(), 0xff);
                CHECK(EncodeLinearIntegerImage(format, width, height, actual, encoded));
                CHECK(encoded == bytes);
                const auto preserved = actual;
                // Select blue, red, one, zero. Missing channels have
                // already been supplied by canonical decoding.
                CHECK(SwizzleRgba32f(actual, 0x0146, true));
                for (unsigned pixel = 0; pixel < pixels; ++pixel) {
                    CHECK(actual[pixel * 4] == preserved[pixel * 4 + 2]);
                    CHECK(actual[pixel * 4 + 1] == preserved[pixel * 4]);
                    CHECK(actual[pixel * 4 + 2] == 1u);
                    CHECK(actual[pixel * 4 + 3] == 0u);
                }
            }
        }
    }
}

void TestIntegerEncodingRejection() {
    // Reject both positive overflow and negative values in unsigned
    // formats; signed formats accept only correctly sign-extended values.
    for (const auto encoding : {Encoding::Uint, Encoding::Sint}) {
        for (const unsigned bits : {8u, 16u}) {
            const auto format = PlainFormat(encoding, bits, 2);
            const Word sign = 1u << (bits - 1);
            const Word max = encoding == Encoding::Sint ? sign - 1 : sign * 2 - 1;
            const Word min = encoding == Encoding::Sint ? Word{0} - sign : 0;
            std::array<Word, 8> values{max, min, 0, 1, min, max, 0, 1};
            std::vector<std::uint8_t> bytes(2 * format.bytes, 0x55);
            CHECK(EncodeLinearIntegerImage(format, 2, 1, values, bytes));
            std::array<Word, 8> decoded{};
            CHECK(DecodeLinearImage(format, 2, 1, bytes, decoded));
            CHECK(decoded == values);

            // Corrupt the last component, not the first. An encoder
            // which checks while writing would mutate the first pixel.
            const auto original = bytes;
            values[5] = max + 1;
            CHECK(!EncodeLinearIntegerImage(format, 2, 1, values, bytes));
            CHECK(bytes == original);
            values[5] = min - 1;
            CHECK(!EncodeLinearIntegerImage(format, 2, 1, values, bytes));
            CHECK(bytes == original);
            values[5] = max;
            CHECK(!EncodeLinearIntegerImage(format, 0, 1, values, bytes));
            CHECK(!EncodeLinearIntegerImage(format, 2, 1,
                                            std::span{values}.first(7), bytes));
            CHECK(!EncodeLinearIntegerImage(format, 2, 1, values,
                                            std::span{bytes}.first(bytes.size() - 1)));
            CHECK(bytes == original);
        }
    }
    for (const auto& format : {A2B10G10R10Uint, A2B10G10R10Sint}) {
        std::array<Word, 4> value{0, 0, 0, 4};
        std::array<std::uint8_t, 4> bytes{11, 22, 33, 44};
        const auto original = bytes;
        CHECK(!EncodeLinearIntegerImage(format, 1, 1, value, bytes));
        CHECK(bytes == original);
        value[3] = 0;
        value[2] = 1024;
        CHECK(!EncodeLinearIntegerImage(format, 1, 1, value, bytes));
        CHECK(bytes == original);
    }
    auto mixed = PlainFormat(Encoding::Uint, 8, 4);
    mixed.fields[2].encoding = Encoding::Unorm;
    CHECK(!mixed.Valid());
    std::array<Word, 4> source{1, 2, 3, 4};
    std::array<std::uint8_t, 4> dest{5, 6, 7, 8};
    const auto before = dest;
    CHECK(!EncodeLinearIntegerImage(mixed, 1, 1, source, dest));
    CHECK(!EncodeLinearIntegerImage(PlainFormat(Encoding::Unorm, 8, 4),
                                    1, 1, source, dest));
    CHECK(dest == before);
}

int main() {
    // Validate conversion for every binary16 encoding, including signed zeros,
    // infinities and NaN payloads (the decoder's format conversion is bitwise).
    for (unsigned h=0;h<65536;++h) CHECK(ExactHalf(Bptc::HalfToFloat(h))==h);
    TestBC6(); TestBC7(); TestImages();
    TestNormalizedLinear();
    TestFloatLinear();
    TestPackedNormalizedLinear();
    TestPackedFloatLinear();
    TestLinearRejection();
    TestIntegerScalarLinear();
    TestIntegerPackedLinear();
    TestIntegerMultichannelLinear();
    TestIntegerEncodingRejection();
    std::cout << "PASS: BC6H 14 modes x 2 x 512; BC7 8 modes x 512; 65536 binary16 patterns; reserved modes; image bounds and sRGB\n";
}
