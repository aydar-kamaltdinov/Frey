#!/bin/sh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# Compiles the Xenos shader interpreter (GLSL) to the SPIR-V modules `interpreter.rs` embeds.
# Run after changing a .glsl/.vert/.frag here; the .spv files are committed.
set -e
cd "$(dirname "$0")"
glslangValidator -V --target-env vulkan1.1 vertex.vert -o vertex.spv
glslangValidator -V --target-env vulkan1.1 pixel.frag -o pixel.spv
glslangValidator -V --target-env vulkan1.1 -DWRITES_DEPTH pixel.frag -o pixel_depth.spv
spirv-val --target-env vulkan1.1 vertex.spv
spirv-val --target-env vulkan1.1 pixel.spv
spirv-val --target-env vulkan1.1 pixel_depth.spv
