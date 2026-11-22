#version 450
// Quad patches on the GPU's tessellator (`tessellation.rs`): each index is a patch's cell,
// its number << 5 | segments a side - 1 (`shader::tessellated_patch_cell`), passed on as is
layout(location = 0) out uint cell;

void main() {
    cell = uint(gl_VertexIndex);
}
