#!/bin/sh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# Compiles the Xenos shader interpreter (GLSL) to the SPIR-V modules `interpreter.rs` embeds:
# one per stage, depth export and register file size (REGISTER_FILES in interpreter.rs).
# Run after changing a .glsl/.vert/.frag here; the .spv files are committed.
set -e
cd "$(dirname "$0")"
for registers in 16 32 64; do
    glslangValidator -V --target-env vulkan1.1 -DREGISTER_COUNT=$registers vertex.vert -o vertex-$registers.spv
    glslangValidator -V --target-env vulkan1.1 -DREGISTER_COUNT=$registers pixel.frag -o pixel-$registers.spv
    glslangValidator -V --target-env vulkan1.1 -DREGISTER_COUNT=$registers -DWRITES_DEPTH pixel.frag -o pixel_depth-$registers.spv
    spirv-val --target-env vulkan1.1 vertex-$registers.spv
    spirv-val --target-env vulkan1.1 pixel-$registers.spv
    spirv-val --target-env vulkan1.1 pixel_depth-$registers.spv
done
