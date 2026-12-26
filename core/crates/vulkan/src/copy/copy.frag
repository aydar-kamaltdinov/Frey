// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// Image copy by drawing (crates/vulkan/src/copy.rs): each destination pixel takes the source
// at its own position moved by `delta` (source origin minus destination origin, in pixels) and
// scales its colour by `scale` (a resolve's exponent bias). `gather` (copy.rs `Gather`): 0 one
// texel; otherwise the source is a 4x MSAA surface drawn at its samples (2×2 a pixel, the wide
// image), and the pixel takes one sample (1-4: samples 0-3), the mean of a pair (5: 0 and 1,
// 6: 2 and 3) or the mean of all four (7). Bits 9-11 of `gather`: the result clamped to 0..1
// (1) or -1..1 (2), as a resolve into a fixed-point format stores it, (3) RGB as 7e3 bits, or
// (4) clamped to the 7e3 range (RGB 0..31.875, alpha 0..1), as a 7e3 surface holds it, or (5)
// as the unsigned 16-bit integers a resolve stores (0..65535, rounded), over 65535: the
// fraction a 16-bit image reads, or (6, 7) the 8:8:8:8 word read as 2:10:10:10, (7) with red
// and blue swapped in memory. Bits 12-15 select biased RGBA channels.
#version 450

layout(set = 0, binding = 0) uniform sampler2D source;
layout(push_constant) uniform Push {
    ivec2 delta;
    float scale;
    uint gather;
} push;
layout(location = 0) out vec4 color;

// Sample n of the pixel whose block starts at `block` (copy.rs `SAMPLE_PLACES`)
vec4 sample_at(ivec2 block, uint n) {
    return texelFetch(source, block + ivec2(int(n & 1u), int(n >> 1u)), 0);
}

// The 7e3 float (3-bit exponent biased by 3, 7-bit mantissa, no sign; 0 to 31.875) nearest to
// `value` as its 10 bits over 1023 (the 2:10:10:10 reading of those bits)
float float7e3_bits(float value) {
    float v = clamp(value, 0.0, 31.875);
    float exponent;
    float mantissa;
    if (v < 0.25) {
        exponent = 0.0;
        mantissa = round(v * 512.0);
    } else {
        exponent = floor(log2(v)) + 3.0;
        mantissa = round((v / exp2(exponent - 3.0) - 1.0) * 128.0);
    }
    if (mantissa >= 128.0) {
        exponent += 1.0;
        mantissa = 0.0;
    }
    if (exponent > 7.0) {
        exponent = 7.0;
        mantissa = 127.0;
    }
    return (exponent * 128.0 + mantissa) / 1023.0;
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy) + push.delta;
    vec4 texel;
    uint gather = push.gather & 0xFFu;
    if (gather == 0u) {
        texel = texelFetch(source, at, 0);
    } else {
        ivec2 block = at * 2;
        if (gather <= 4u) {
            texel = sample_at(block, gather - 1u);
        } else if (gather <= 6u) {
            uint first = (gather - 5u) * 2u;
            texel = (sample_at(block, first) + sample_at(block, first + 1u)) * 0.5;
        } else {
            texel = (sample_at(block, 0u) + sample_at(block, 1u) + sample_at(block, 2u)
                + sample_at(block, 3u)) * 0.25;
        }
    }
    color = vec4(texel.rgb * push.scale, texel.a);
    // Bits 9-11: 1 clamps to 0..1, 2 to -1..1 (a resolve into a fixed-point format), 3 gives
    // the 7e3 float bits of RGB as 10-bit unsigned values (a 7e3 surface resolved as 2:10:10:10
    // keeps its bits; read as that texture, a shader decodes them itself), 4 clamps to the 7e3
    // range (blending into a 7e3 surface saturates there)
    uint range = (push.gather >> 9) & 7u;
    uint biased = push.gather >> 12;
    if (biased != 0u) {
        bvec4 selected = notEqual(uvec4(biased) & uvec4(1, 2, 4, 8), uvec4(0));
        color = mix(texel, 2.0 * texel - 1.0, selected);
    } else if (range == 1u) {
        color = clamp(color, 0.0, 1.0);
    } else if (range == 2u) {
        color = clamp(color, -1.0, 1.0);
    } else if (range == 3u) {
        color = vec4(float7e3_bits(color.r), float7e3_bits(color.g), float7e3_bits(color.b),
            color.a);
    } else if (range == 4u) {
        color = clamp(color, vec4(0.0), vec4(31.875, 31.875, 31.875, 1.0));
    } else if (range == 5u) {
        color = round(clamp(color, 0.0, 65535.0)) / 65535.0;
    } else if (range >= 6u) {
        uvec4 bytes = uvec4(round(clamp(texel, 0.0, 1.0) * 255.0));
        if (range == 7u) {
            bytes = bytes.bgra;
        }
        uint word = bytes.r | (bytes.g << 8) | (bytes.b << 16) | (bytes.a << 24);
        uvec4 fields = uvec4(word, word >> 10, word >> 20, word >> 30)
            & uvec4(1023u, 1023u, 1023u, 3u);
        color = vec4(fields) / vec4(1023.0, 1023.0, 1023.0, 3.0);
    }
}
