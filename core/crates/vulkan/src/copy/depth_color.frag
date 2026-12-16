// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// Depth and stencil read as 8:8:8:8 colour (crates/vulkan/src/depth_color.rs): the 32 bits a
// D24S8 pixel holds in EDRAM, depth in the top 24 and stencil in the low 8, as an unswapped
// 8:8:8:8 resolve and an EDRAM 8:8:8:8 target order them (R = bits 7-0, G = 15-8, B = 23-16,
// A = 31-24). The stencil byte is the stencil image's, or `constant` when `use_constant` is
// set (with red not written, `Stencil::Kept`, it does not matter)
#version 450

// With NUMERIC_DEPTH the depth value also goes to an R32 float attachment, read as the guest's
// depth texture. A device may flush a subnormal to zero or drop a zero's sign on the way: the
// guest's depth has 24 bits (unorm, or E4M20 float), whose least step is far above binary32's
// subnormals, so such a value is 0 in the guest's memory as well; -0 and +0 compare equal,
// and depth in [0, 1] is never infinite or NaN.

layout(set = 0, binding = 0) uniform sampler2D depth;
layout(set = 0, binding = 1) uniform usampler2D stencil;
layout(push_constant) uniform Push {
    ivec2 delta;
    uint use_constant;
    uint constant;
    uint floating_depth;
} push;
layout(location = 0) out vec4 color;
#ifdef NUMERIC_DEPTH
layout(location = 1) out float numeric;
#endif

// AMD R6xx NUMBER_FLOAT: unsigned E4M20, exponent bias 15, depth range [0,1].
// Normal values discard three FP32 mantissa bits, rounding to nearest even; subnormals
// have a fixed 2^-34 step. Exponent 15 represents 1.0 (0xF00000), not UNORM24's 0xFFFFFF.
uint float24(float value) {
    if (!(value > 0.0)) return 0u;
    value = min(value, 1.0);
    if (value < exp2(-14.0)) return uint(roundEven(value * exp2(34.0)));
    uint bits = floatBitsToUint(value);
    uint rounded = bits + 3u + ((bits >> 3u) & 1u);
    return (rounded - (112u << 23u)) >> 3u;
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy) + push.delta;
    uint stencil_byte = push.use_constant != 0u ? push.constant : texelFetch(stencil, at, 0).r;
    float z = texelFetch(depth, at, 0).r;
#ifdef NUMERIC_DEPTH
    numeric = z;
#endif
    uint packed_depth = push.floating_depth != 0u ? float24(z)
        : uint(round(clamp(z, 0.0, 1.0) * 16777215.0));
    uint value = packed_depth << 8
        | (stencil_byte & 0xFFu);
    color = vec4(uvec4(value, value >> 8, value >> 16, value >> 24) & 0xFFu) / 255.0;
}
