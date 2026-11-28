#!/bin/sh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# Compiles the fixed stages of hardware-tessellated quad patches to the SPIR-V modules
# `tessellation.rs` embeds. Run after changing a shader here; the .spv files are committed.
set -e
cd "$(dirname "$0")"
glslangValidator -V --target-env vulkan1.1 patch.vert -o patch.vert.spv
glslangValidator -V --target-env vulkan1.1 patch.tesc -o patch.tesc.spv
spirv-val --target-env vulkan1.1 patch.vert.spv
spirv-val --target-env vulkan1.1 patch.tesc.spv
