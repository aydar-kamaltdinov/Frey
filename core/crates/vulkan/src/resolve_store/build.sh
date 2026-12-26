#!/bin/sh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# Compiles the resolve store (GLSL) to the SPIR-V module `resolve_store.rs` embeds.
# Run after changing store.comp; the .spv file is committed.
set -e
cd "$(dirname "$0")"
glslangValidator -V --target-env vulkan1.1 store.comp -o store.spv
spirv-val --target-env vulkan1.1 store.spv
