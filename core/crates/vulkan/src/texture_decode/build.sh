#!/bin/sh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# Compiles the texture decoder (GLSL) to the SPIR-V module `texture_decode.rs` embeds.
# Run after changing decode.comp; the .spv file is committed.
set -e
cd "$(dirname "$0")"
glslangValidator -V --target-env vulkan1.1 decode.comp -o decode.spv
spirv-val --target-env vulkan1.1 decode.spv
