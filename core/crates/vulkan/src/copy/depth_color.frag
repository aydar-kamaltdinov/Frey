// Depth and stencil read as 8:8:8:8 colour (crates/vulkan/src/depth_color.rs): the 32 bits a
// D24S8 pixel holds in EDRAM, depth in the top 24 and stencil in the low 8, as the colour
// target at the same place reads them (byte order as RB_COLOR_CLEAR: A R G B from the top).
// The stencil byte is the stencil image's, or `constant` when `use_constant` is set (with
// blue not written, `Stencil::Kept`, it does not matter)
#version 450

layout(set = 0, binding = 0) uniform sampler2D depth;
layout(set = 0, binding = 1) uniform usampler2D stencil;
layout(push_constant) uniform Push {
    uint use_constant;
    uint constant;
} push;
layout(location = 0) out vec4 color;

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    uint stencil_byte = push.use_constant != 0u ? push.constant : texelFetch(stencil, at, 0).r;
    uint value = uint(round(clamp(texelFetch(depth, at, 0).r, 0.0, 1.0) * 16777215.0)) << 8
        | (stencil_byte & 0xFFu);
    color = vec4(uvec4(value >> 16, value >> 8, value, value >> 24) & 0xFFu) / 255.0;
}
