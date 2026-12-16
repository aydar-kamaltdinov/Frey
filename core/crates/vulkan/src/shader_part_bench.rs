// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Measuring: what the driver takes to build shader parts, without a game.
//!
//! `frey-shader-bench <directory>` builds every SPIR-V module of a `FREY_DUMP_SPIRV` dump as
//! the pipeline library part a draw would ask for (`pipeline_library`), one after another on
//! this thread, and prints each build's time. Run on the phone under a profiler it shows
//! where the driver's compiler spends a title's shaders; run before and after a change of
//! the translator's output it shows what the change is worth, in seconds instead of a play
//! session.
//!
//! Each module is built once: the driver keeps what it compiled in the pipeline cache, a
//! second build of the same module would measure a lookup. Mesa's drivers (Turnip) also keep
//! compiled shaders on disk between runs: comparing runs needs MESA_SHADER_CACHE_DISABLE=true.
//! `frey-shader-words <dump> <directory>` writes a dump's modules as the phone's drivers get
//! them, for this bench.

use ash::vk;

use crate::renderer::VulkanRenderer;

/// SPIR-V: the header's words, OpEntryPoint and its execution models
const HEADER_WORDS: usize = 5;
const OP_ENTRY_POINT: u32 = 15;
const MODEL_VERTEX: u32 = 0;
const MODEL_FRAGMENT: u32 = 4;
const NANOS_PER_MILLI: f64 = 1e6;
const WORDS_PER_THOUSAND: f64 = 1000.0;

/// The execution model of a module's entry point
fn execution_model(words: &[u32]) -> Option<u32> {
    let mut at = HEADER_WORDS;
    while at < words.len() {
        let (count, opcode) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
        if count == 0 {
            return None;
        }
        if opcode == OP_ENTRY_POINT {
            return words.get(at + 1).copied();
        }
        at += count;
    }
    None
}

/// A module file's words (little-endian, as dumped)
fn module_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// Per stage: parts built, their SPIR-V words and build nanoseconds
#[derive(Default)]
struct StageTotal {
    parts: u64,
    words: u64,
    nanos: u64,
}

impl StageTotal {
    fn line(&self, name: &str) -> String {
        format!(
            "{name}: {} parts, {} words, {:.1} ms, {:.2} ms a 1000 words",
            self.parts,
            self.words,
            self.nanos as f64 / NANOS_PER_MILLI,
            self.nanos as f64 / NANOS_PER_MILLI / (self.words.max(1) as f64 / WORDS_PER_THOUSAND),
        )
    }
}

impl VulkanRenderer {
    /// Builds every `.spv` module of `directory` as its shader part and returns the times,
    /// one line a module and the totals by stage
    pub fn bench_shader_parts(&self, directory: &str) -> Result<String, String> {
        let libraries = self
            .shader_part_libraries()
            .ok_or("this driver has no pipeline libraries: no shader parts to build")?;
        let mut paths: Vec<_> = std::fs::read_dir(directory)
            .map_err(|e| format!("{directory}: {e}"))?
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|e| e == "spv"))
            .collect();
        paths.sort();
        let device = self.device();
        let mut text = String::new();
        let (mut vertex, mut pixel) = (StageTotal::default(), StageTotal::default());
        let mut skipped = 0;
        for path in paths {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let bytes = std::fs::read(&path).map_err(|e| format!("{name}: {e}"))?;
            let words = module_words(&bytes);
            let is_pixel = match execution_model(&words) {
                Some(MODEL_VERTEX) => false,
                Some(MODEL_FRAGMENT) => true,
                // Tessellated draws' evaluation shaders need their fixed stages: not measured
                _ => {
                    skipped += 1;
                    continue;
                }
            };
            // SAFETY: a module of words read whole from the file; destroyed below
            let module = unsafe {
                device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            }
            .map_err(|e| format!("{name}: module: {e}"))?;
            let began = crate::frame_costs::now_nanos();
            let part = libraries.build_part_now(module, is_pixel);
            let nanos = crate::frame_costs::now_nanos().saturating_sub(began);
            // SAFETY: made above, used by nothing else
            unsafe {
                if let Ok(part) = part {
                    device.destroy_pipeline(part, None);
                }
                device.destroy_shader_module(module, None);
            }
            part.map_err(|e| format!("{name}: part: {e}"))?;
            let total = if is_pixel { &mut pixel } else { &mut vertex };
            total.parts += 1;
            total.words += words.len() as u64;
            total.nanos += nanos;
            text += &format!(
                "{name} {} {} words {:.2} ms\n",
                if is_pixel { "pixel" } else { "vertex" },
                words.len(),
                nanos as f64 / NANOS_PER_MILLI
            );
        }
        text += &vertex.line("vertex");
        text += "\n";
        text += &pixel.line("pixel");
        text += &format!("\nmodules of other stages left out: {skipped}\n");
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_entry_points_model_is_read_past_other_instructions() {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 10, 0];
        // OpCapability Shader, then OpEntryPoint Fragment %4 "main"
        words.extend([2 << 16 | 17, 1]);
        words.extend([4 << 16 | OP_ENTRY_POINT, MODEL_FRAGMENT, 4, 0x6E69_616D]);
        assert_eq!(execution_model(&words), Some(MODEL_FRAGMENT));
        assert_eq!(execution_model(&words[..HEADER_WORDS + 2]), None);
    }

    #[test]
    fn module_bytes_are_little_endian_words() {
        assert_eq!(module_words(&[3, 2, 0x23, 7, 1, 0, 0, 0]), [0x0723_0203, 1]);
    }
}
