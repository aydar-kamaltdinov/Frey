// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// Image copy by drawing (crates/vulkan/src/copy.rs): each destination pixel fetches the source
// texel at its own position moved by `delta` (source origin minus destination origin) and
// scales its colour by `scale` (a resolve's exponent bias)
#version 450

layout(set = 0, binding = 0) uniform sampler2D source;
layout(push_constant) uniform Push {
    ivec2 delta;
    float scale;
} push;
layout(location = 0) out vec4 color;

void main() {
    vec4 texel = texelFetch(source, ivec2(gl_FragCoord.xy) + push.delta, 0);
    color = vec4(texel.rgb * push.scale, texel.a);
}
