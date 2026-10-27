// Image copy by drawing (crates/vulkan/src/copy.rs): each destination pixel fetches the source
// texel at its own position moved by `delta` (source origin minus destination origin).
#version 450

layout(set = 0, binding = 0) uniform sampler2D source;
layout(push_constant) uniform Push {
    ivec2 delta;
} push;
layout(location = 0) out vec4 color;

void main() {
    color = texelFetch(source, ivec2(gl_FragCoord.xy) + push.delta, 0);
}
