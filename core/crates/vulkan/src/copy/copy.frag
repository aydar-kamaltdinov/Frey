// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// Image copy by drawing (crates/vulkan/src/copy.rs): each destination pixel takes the source
// at its own position moved by `delta` (source origin minus destination origin, in pixels) and
// scales its colour by `scale` (a resolve's exponent bias). `gather` (copy.rs `Gather`): 0 one
// texel; otherwise the source is a 4x MSAA surface drawn at its samples (2×2 a pixel, the wide
// image), and the pixel takes one sample (1-4: samples 0-3), the mean of a pair (5: 0 and 1,
// 6: 2 and 3) or the mean of all four (7)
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

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy) + push.delta;
    vec4 texel;
    if (push.gather == 0u) {
        texel = texelFetch(source, at, 0);
    } else {
        ivec2 block = at * 2;
        if (push.gather <= 4u) {
            texel = sample_at(block, push.gather - 1u);
        } else if (push.gather <= 6u) {
            uint first = (push.gather - 5u) * 2u;
            texel = (sample_at(block, first) + sample_at(block, first + 1u)) * 0.5;
        } else {
            texel = (sample_at(block, 0u) + sample_at(block, 1u) + sample_at(block, 2u)
                + sample_at(block, 3u)) * 0.25;
        }
    }
    color = vec4(texel.rgb * push.scale, texel.a);
}
