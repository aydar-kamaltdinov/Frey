#!/bin/sh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only
#
# Compiles transfer.frag into its variants (edram_transfer.rs includes the .spv files).
# Needs glslangValidator and spirv-val (Vulkan SDK, or `brew install glslang spirv-tools`).
set -e
cd "$(dirname "$0")"
for source in colour depth; do
    for output in colour depth stencil_bit stencil depth_stencil; do
        define_source=$(echo "SRC_$source" | tr a-z A-Z)
        define_output=$(echo "OUT_$output" | tr a-z A-Z)
        module="${source}_to_${output}.spv"
        glslangValidator -V --quiet --target-env vulkan1.1 -I. \
            "-D$define_source" "-D$define_output" transfer.frag -o "$module"
        spirv-val --target-env vulkan1.1 "$module"
    done
done
