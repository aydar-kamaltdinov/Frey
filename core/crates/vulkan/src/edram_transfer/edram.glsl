// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// EDRAM addresses of a surface's samples and the bits of a sample in each render target format:
// the GPU side of frey_gpu::edram (addresses) and frey_gpu::edram::format (bits), which say
// where each fact comes from. Kept in step with them by the tests in edram_transfer.rs, which
// compare this code's results with theirs.

const uint TILES = 2048u;
const uint TILE_WORDS = 1280u;
const uint TILE_ROWS = 16u;
// The planes of a word (frey_gpu::edram::tiles::Planes): bits 31-8 (a depth buffer's depth)
// and 7-0 (its stencil)
const uint PLANE_HIGH24 = 1u;
const uint PLANE_LOW8 = 2u;
const uint HIGH24_BITS = 0xFFFFFF00u;
const uint LOW8_BITS = 0xFFu;

// The bits of a word `planes` covers
uint plane_bits(uint planes) {
    return ((planes & PLANE_HIGH24) != 0u ? HIGH24_BITS : 0u)
        | ((planes & PLANE_LOW8) != 0u ? LOW8_BITS : 0u);
}

// RB_COLOR_INFO COLOR_FORMAT (Xenos numbering)
const uint UNORM8 = 0u;
const uint UNORM8_GAMMA = 1u;
const uint UNORM10 = 2u;
const uint FLOAT10 = 3u;
const uint FIXED16X2 = 4u;
const uint FIXED16X4 = 5u;
const uint FLOAT16X2 = 6u;
const uint FLOAT16X4 = 7u;
const uint UNORM10_AS_16 = 10u;
const uint FLOAT10_AS_16 = 12u;
const uint FLOAT32 = 14u;
const uint FLOAT32X2 = 15u;

// 16-bit fixed formats: steps of 1/1024
const float FIXED16_STEPS_PER_UNIT = 1024.0;
// 7e3: largest value
const float FLOAT7E3_MAX = 31.875;

// The surface's layout, as push constants give it (edram::Surface)
struct Surface {
    uint base;
    uint pitch;
    // Samples a pixel is across and down (1x: 1, 1; 2x: 1, 2; 4x: 2, 2)
    uint across;
    uint down;
    // 32-bit words a sample (1 or 2)
    uint words;
    // Depth: each tile's halves swapped against colour
    bool depth;
};

// Samples across a tile
uint tile_width(Surface s) {
    return TILE_WORDS / TILE_ROWS / s.words;
}

// Tiles in a row of tiles (edram::Surface::tiles_across)
uint tiles_across(Surface s) {
    uint width = tile_width(s);
    return (s.pitch * s.across + width - 1u) / width;
}

// edram::Surface::word: the first word of sample `sample_index` of `pixel`
uint surface_word(Surface s, uvec2 pixel, uint sample_index) {
    uint width = tile_width(s);
    uint sample_x = pixel.x * s.across + sample_index % s.across;
    uint sample_y = pixel.y * s.down + sample_index / s.across;
    uint inside_x = sample_x % width;
    if (s.depth) {
        inside_x = (inside_x + width / 2u) % width;
    }
    uint inside_y = sample_y % TILE_ROWS;
    uint tile = (s.base + (sample_y / TILE_ROWS) * tiles_across(s) + sample_x / width) % TILES;
    return tile * TILE_WORDS + (inside_y * width + inside_x) * s.words;
}

// The other way: the pixel of `s` a sample of which holds EDRAM word `word` (xy), and which
// word of that sample it is (z). edram::Surface::pixel_of
uvec3 surface_pixel(Surface s, uint word) {
    uint width = tile_width(s);
    uint inside = word % TILE_WORDS;
    uint inside_sample = inside / s.words;
    uint inside_x = inside_sample % width;
    if (s.depth) {
        // The halves swap back the way they were swapped (the width is even)
        inside_x = (inside_x + width / 2u) % width;
    }
    uint inside_y = inside_sample / width;
    uint tile = (word / TILE_WORDS + TILES - s.base % TILES) % TILES;
    uint across = tiles_across(s);
    uint sample_x = (tile % across) * width + inside_x;
    uint sample_y = (tile / across) * TILE_ROWS + inside_y;
    return uvec3(sample_x / s.across, sample_y / s.down, inside % s.words);
}

// 2^exponent, exactly (a GPU's built-in power of two need not be exact): its binary32 bits
// (normal exponents)
float pow2(int exponent) {
    return uintBitsToFloat(uint(exponent + 127) << 23);
}

// Rounding half away from zero, as Rust's f32::round
float round_away(float value) {
    return sign(value) * floor(abs(value) + 0.5);
}

uint unorm(float value, uint bits) {
    float most = float((1u << bits) - 1u);
    return value > 0.0 ? uint(round_away(min(value, 1.0) * most)) : 0u;
}

float from_unorm(uint word, uint shift, uint bits) {
    uint mask = (1u << bits) - 1u;
    return float((word >> shift) & mask) / float(mask);
}

uint fixed16(float value) {
    float stored = isnan(value) ? 0.0
        : clamp(round_away(value * FIXED16_STEPS_PER_UNIT), -32768.0, 32767.0);
    return uint(int(stored)) & 0xFFFFu;
}

float from_fixed16(uint bits) {
    return float(int(bits << 16) >> 16) / FIXED16_STEPS_PER_UNIT;
}

uint float7e3(float value) {
    if (!(value > 0.0)) {
        return 0u;
    }
    value = min(value, FLOAT7E3_MAX);
    if (value < 0.25) {
        return uint(roundEven(value * 512.0));
    }
    int exponent = int((floatBitsToUint(value) >> 23) & 0xFFu) - 127;
    // Scaled by a power of two (exact; a division need not be)
    uint mantissa = uint(roundEven((value * pow2(-exponent) - 1.0) * 128.0));
    // A mantissa rounding up to 128 carries into the exponent
    return (uint(exponent + 3) << 7) + mantissa;
}

float from_float7e3(uint bits) {
    uint exponent = (bits >> 7) & 7u;
    uint mantissa = bits & 0x7Fu;
    if (exponent == 0u) {
        return float(mantissa) / 512.0;
    }
    return float(128u + mantissa) * pow2(int(exponent) - 10);
}

uint float24(float value) {
    if (!(value > 0.0)) {
        return 0u;
    }
    value = min(value, 1.0);
    if (value < pow2(-14)) {
        return uint(roundEven(value * pow2(34)));
    }
    uint bits = floatBitsToUint(value);
    uint rounded = bits + 3u + ((bits >> 3) & 1u);
    return (rounded - (112u << 23)) >> 3;
}

float from_float24(uint bits) {
    uint exponent = bits >> 20;
    uint mantissa = bits & 0xFFFFFu;
    if (exponent == 0u) {
        return float(mantissa) * pow2(-34);
    }
    return min(uintBitsToFloat(((exponent + 112u) << 23) | (mantissa << 3)), 1.0);
}

// Single-sample D32 stores the lowest float rounding to this E4M20 code
// (depth_color::attachment_depth). The smallest normal follows a subnormal,
// so its lower midpoint still uses half the fixed step. Ties go to even.
float float24_lower_bound(uint bits) {
    uint code = min(bits, 0xF00000u);
    if (code == 0u) {
        return 0.0;
    }
    uint midpoint = code <= 0x100000u
        ? floatBitsToUint((float(code) - 0.5) * pow2(-34))
        : ((code + (112u << 20)) << 3) - 4u;
    return uintBitsToFloat(midpoint + (code & 1u));
}

// edram::format::ColorFormat::encode
uvec2 encode_colour(uint format, vec4 value) {
    switch (format) {
    case UNORM8:
    case UNORM8_GAMMA:
        return uvec2(unorm(value.a, 8u) << 24 | unorm(value.b, 8u) << 16
            | unorm(value.g, 8u) << 8 | unorm(value.r, 8u), 0u);
    case UNORM10:
    case UNORM10_AS_16:
        return uvec2(unorm(value.a, 2u) << 30 | unorm(value.b, 10u) << 20
            | unorm(value.g, 10u) << 10 | unorm(value.r, 10u), 0u);
    case FLOAT10:
    case FLOAT10_AS_16:
        return uvec2(unorm(value.a, 2u) << 30 | float7e3(value.b) << 20
            | float7e3(value.g) << 10 | float7e3(value.r), 0u);
    case FIXED16X2:
        return uvec2(fixed16(value.g) << 16 | fixed16(value.r), 0u);
    case FIXED16X4:
        return uvec2(fixed16(value.g) << 16 | fixed16(value.r),
            fixed16(value.a) << 16 | fixed16(value.b));
    case FLOAT16X2:
        return uvec2(packHalf2x16(value.rg), 0u);
    case FLOAT16X4:
        return uvec2(packHalf2x16(value.rg), packHalf2x16(value.ba));
    case FLOAT32:
        return uvec2(floatBitsToUint(value.r), 0u);
    default: // FLOAT32X2
        return floatBitsToUint(value.rg);
    }
}

// edram::format::ColorFormat::decode
vec4 decode_colour(uint format, uvec2 words) {
    uint low = words.x;
    uint high = words.y;
    switch (format) {
    case UNORM8:
    case UNORM8_GAMMA:
        return vec4(from_unorm(low, 0u, 8u), from_unorm(low, 8u, 8u),
            from_unorm(low, 16u, 8u), from_unorm(low, 24u, 8u));
    case UNORM10:
    case UNORM10_AS_16:
        return vec4(from_unorm(low, 0u, 10u), from_unorm(low, 10u, 10u),
            from_unorm(low, 20u, 10u), from_unorm(low, 30u, 2u));
    case FLOAT10:
    case FLOAT10_AS_16:
        return vec4(from_float7e3(low & 0x3FFu), from_float7e3((low >> 10) & 0x3FFu),
            from_float7e3((low >> 20) & 0x3FFu), from_unorm(low, 30u, 2u));
    case FIXED16X2:
        return vec4(from_fixed16(low), from_fixed16(low >> 16), 0.0, 1.0);
    case FIXED16X4:
        return vec4(from_fixed16(low), from_fixed16(low >> 16),
            from_fixed16(high), from_fixed16(high >> 16));
    case FLOAT16X2:
        return vec4(unpackHalf2x16(low), 0.0, 1.0);
    case FLOAT16X4:
        return vec4(unpackHalf2x16(low), unpackHalf2x16(high));
    case FLOAT32:
        return vec4(uintBitsToFloat(low), 0.0, 0.0, 1.0);
    default: // FLOAT32X2
        return vec4(uintBitsToFloat(low), uintBitsToFloat(high), 0.0, 1.0);
    }
}

// Unsigned normalized 24-bit depth, rounded to nearest: value × (2^24 - 1) does not fit binary32
// exactly, so it is taken as value × 2^24 (exact) less value, whole part and rest apart
uint unorm24(float value) {
    if (!(value > 0.0)) {
        return 0u;
    }
    value = min(value, 1.0);
    float scaled = value * 16777216.0;
    float whole = floor(scaled);
    float rest = (scaled - whole) - value;
    return uint(whole) + (rest >= 0.5 ? 1u : 0u) - (rest < -0.5 ? 1u : 0u);
}

// The next float above a positive finite `value` (nextafter toward +infinity; GLSL has none).
// Positive floats sort like their bit patterns, so adding 1 to the bits steps to the next one.
float next_up(float value) {
    return uintBitsToFloat(floatBitsToUint(value) + 1u);
}

// bits / (2^24 - 1), correctly rounded, without a division (GPU division is not exact).
// The exact quotient is bits * 2^-24 plus a tail that always rounds up, so it equals the next
// float above bits * 2^-24. edram::format's tests check this for all 2^24 values.
float from_unorm24(uint bits) {
    return bits == 0u ? 0.0 : next_up(float(bits) * pow2(-24));
}

// edram::format::DepthFormat::encode (`floating`: RB_DEPTH_INFO DEPTH_FORMAT 1)
uint encode_depth(bool floating, float depth, uint stencil) {
    uint bits = floating ? float24(depth) : unorm24(depth);
    return bits << 8 | (stencil & 0xFFu);
}

float attachment_depth(bool floating, uint word) {
    uint bits = word >> 8;
    return floating ? float24_lower_bound(bits) : from_unorm24(bits);
}
