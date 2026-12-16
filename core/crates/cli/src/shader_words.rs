// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! `frey-shader-words <dump directory> [output directory]`: translates again every shader
//! input of a FREY_DUMP_SPIRV dump (`frey_vulkan::shader_dump`) and prints the SPIR-V size by
//! stage and the opcodes taking the most words. Translations are made for the phone's drivers
//! (`PHONE`) whatever the dump's device was. With an output directory the modules are written
//! there as `<key>-<stage>.spv` (the shader part bench's input), with the game's shader listed
//! next to each as `<key>-<stage>.txt`.

use std::collections::BTreeMap;

use frey_gpu::shader::disasm::Stage;
use frey_vulkan::shader::{self, DeviceOptions};
use frey_vulkan::shader_dump::ShaderInput;

/// SPIR-V header words before the first instruction
const SPIRV_HEADER_WORDS: usize = 5;
/// Opcodes listed per stage
const LISTED_OPCODES: usize = 20;
/// Turnip and Qualcomm's driver: sampler LOD bias in the sampler
const PHONE: DeviceOptions = DeviceOptions {
    sampler_lod_bias_limit: None,
    indexed_vertex_buffers: true,
};

#[derive(Default)]
struct Totals {
    modules: usize,
    words: usize,
    /// Opcode → (instructions, words)
    opcodes: BTreeMap<u32, (usize, usize)>,
}

impl Totals {
    fn add(&mut self, spirv: &[u32]) {
        self.modules += 1;
        self.words += spirv.len();
        let mut at = SPIRV_HEADER_WORDS;
        while at < spirv.len() {
            let (count, opcode) = ((spirv[at] >> 16) as usize, spirv[at] & 0xFFFF);
            let entry = self.opcodes.entry(opcode).or_default();
            entry.0 += 1;
            entry.1 += count;
            at += count.max(1);
        }
    }

    fn print(&self, name: &str) {
        let instructions: usize = self.opcodes.values().map(|&(count, _)| count).sum();
        println!(
            "{name}: {} modules, {} words, {instructions} instructions",
            self.modules, self.words
        );
        let mut by_words: Vec<_> = self.opcodes.iter().collect();
        by_words.sort_by_key(|(_, &(_, words))| std::cmp::Reverse(words));
        for (opcode, (count, words)) in by_words.into_iter().take(LISTED_OPCODES) {
            println!(
                "  op {opcode:4} {count:8} instructions {words:8} words {:5.1}%",
                100.0 * *words as f64 / self.words.max(1) as f64
            );
        }
    }
}

fn read_words(path: &std::path::Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect())
}

fn run(directory: &str, output: Option<&str>) -> Result<(), String> {
    let mut entries: Vec<_> = std::fs::read_dir(directory)
        .map_err(|e| format!("{directory}: {e}"))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "input"))
        .collect();
    entries.sort();
    let (mut vertex, mut pixel, mut failed) = (Totals::default(), Totals::default(), 0);
    for path in entries {
        let input = ShaderInput::from_words(&read_words(&path)?)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let translated = shader::translate_for_device(
            &input.words,
            input.stage,
            input.interpolants,
            input.volumes,
            input.cubes,
            &input.control,
            PHONE,
        );
        let spirv = match translated {
            Ok(translated) => translated.spirv,
            Err(reason) => {
                println!("{}: {reason}", path.display());
                failed += 1;
                continue;
            }
        };
        if input.stage == Stage::Pixel {
            pixel.add(&spirv);
        } else {
            vertex.add(&spirv);
        }
        if let Some(output) = output {
            let name = path.file_stem().unwrap_or_default().to_string_lossy();
            let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{output}/{name}.spv"), bytes)
                .map_err(|e| format!("{output}: {e}"))?;
            // The game's shader next to it, to read what the translation is made from
            let listing = frey_gpu::shader::disasm::disassemble(&input.words, input.stage);
            std::fs::write(format!("{output}/{name}.txt"), listing)
                .map_err(|e| format!("{output}: {e}"))?;
        }
    }
    vertex.print("vertex");
    pixel.print("pixel");
    if failed > 0 {
        println!("{failed} translations failed");
    }
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let Some(directory) = arguments.first() else {
        eprintln!("usage: frey-shader-words <dump directory> [output directory]");
        std::process::exit(2);
    };
    if let Err(reason) = run(directory, arguments.get(1).map(String::as_str)) {
        eprintln!("frey-shader-words: {reason}");
        std::process::exit(1);
    }
}
