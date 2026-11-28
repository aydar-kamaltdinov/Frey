// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

#version 450
// One patch a cell (`patch.vert`): every edge and the inside cut into the cell's segments,
// equally spaced, so the tessellator makes the grid the CPU made before (`geometry::patch_grid`);
// the cell goes on to the evaluation shader (the title's vertex shader, `shader.rs`)
layout(vertices = 1) out;
layout(location = 0) in uint cell[];
layout(location = 0) patch out uint patch_cell;

void main() {
    float segments = float((cell[0] & 31u) + 1u);
    gl_TessLevelOuter[0] = segments;
    gl_TessLevelOuter[1] = segments;
    gl_TessLevelOuter[2] = segments;
    gl_TessLevelOuter[3] = segments;
    gl_TessLevelInner[0] = segments;
    gl_TessLevelInner[1] = segments;
    patch_cell = cell[0];
}
