// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! `frey-shader-bench <directory>`: builds every SPIR-V module of a FREY_DUMP_SPIRV dump as
//! its shader part and prints the driver's time for each (`frey_vulkan`'s
//! `shader_part_bench`). The driver is the system's, or env FREY_VULKAN_DRIVER=<library>.

use frey_vulkan::renderer::VulkanRenderer;

fn main() {
    let Some(directory) = std::env::args().nth(1) else {
        eprintln!("usage: frey-shader-bench <directory of .spv modules>");
        std::process::exit(2);
    };
    let result = VulkanRenderer::new().and_then(|renderer| renderer.bench_shader_parts(&directory));
    match result {
        Ok(text) => print!("{text}"),
        Err(reason) => {
            eprintln!("frey-shader-bench: {reason}");
            std::process::exit(1);
        }
    }
}
