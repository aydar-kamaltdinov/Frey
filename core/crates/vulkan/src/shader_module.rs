// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Lazy Vulkan shader modules compiled on `frey-pipelines` worker threads.
//!
//! When a shader's binding interface is known from fast microcode inspection (`shader::inspect`),
//! SPIR-V generation (`shader::translate_decoded`) and `vkCreateShaderModule` are
//! deferred until a pipeline worker builds the shader's library part or whole pipeline. The hot
//! GPU thread never stalls on heavy SPIR-V SSA construction, dead-code elimination, or driver
//! module creation, while multiple unseen shaders translate in parallel across worker cores.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use ash::vk;
use frey_gpu::fast_hash::FastHasher;
use frey_gpu::shader::disasm::Stage;

use crate::shader::{self, ControlConstants};

/// Accumulated off-thread SPIR-V translation + `vkCreateShaderModule` timings for diagnostics.
#[derive(Default)]
pub(crate) struct ShaderCompileStats {
    total_nanos: AtomicU64,
    longest_nanos: AtomicU64,
}

impl ShaderCompileStats {
    pub(crate) fn record(&self, nanos: u64) {
        self.total_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.longest_nanos.fetch_max(nanos, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> (u64, u64) {
        (
            self.total_nanos.load(Ordering::Relaxed),
            self.longest_nanos.load(Ordering::Relaxed),
        )
    }
}

/// Hash before taking the shared pipeline lock. Equality still compares
/// every word, including for different shaders with the same digest.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct VertexCode {
    digest: u64,
    words: Arc<[u32]>,
}

impl VertexCode {
    fn new(words: Arc<[u32]>) -> Self {
        let mut hasher = FastHasher::default();
        words.hash(&mut hasher);
        Self {
            digest: hasher.finish(),
            words,
        }
    }
}

impl Hash for VertexCode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.digest);
    }
}

pub(crate) struct CompiledModule {
    pub(crate) module: vk::ShaderModule,
    pub(crate) spirv_words: usize,
    pub(crate) vertex_spirv: Option<VertexCode>,
    /// The SPIR-V, kept when pipelines are compiled on helper devices (`helper_compile`)
    pub(crate) spirv: Option<Arc<[u32]>>,
}

pub(crate) struct ModuleRecipe {
    pub(crate) key: u64,
    pub(crate) decoded: shader::DecodedShader,
    pub(crate) stage: Stage,
    pub(crate) interpolants: u32,
    pub(crate) volumes: u32,
    pub(crate) cubes: u32,
    pub(crate) control: ControlConstants,
    pub(crate) device: shader::DeviceOptions,
    pub(crate) dump_spirv: Option<(String, Vec<u32>)>,
    pub(crate) keep_vertex_spirv: bool,
}

impl ModuleRecipe {
    /// Both paths produce the same module. Only a worker has an interface
    /// that was already used to bind draws and must agree with the result.
    fn build(
        self,
        device: &ash::Device,
        inspected: Option<&shader::Translated>,
    ) -> Result<(shader::Translated, CompiledModule), String> {
        let mut translated = shader::translate_decoded(
            &self.decoded,
            self.stage,
            self.interpolants,
            self.volumes,
            self.cubes,
            &self.control,
            self.device,
            inspected.map_or(shader::SamplerMode::Instruction, |i| i.sampler_mode),
        )?;
        // Draws were already bound by the inspected interface: a translation that
        // reads other slots, textures or constants would draw wrongly, so it fails
        if let Some(field) = inspected.and_then(|i| translated.interface_difference(i)) {
            return Err(format!(
                "{:?} shader {:016x}: its inspected interface differs from its translation in {field}",
                self.stage, self.key
            ));
        }
        // Measurement (env FREY_SPIRV_REPLACE=<dir>): a module from <key>-<stage>.spv
        // there (made by spirv-opt from a FREY_DUMP_SPIRV dump) instead of ours
        if let Some(spirv) = crate::shader_dump::replacement(self.key, self.stage) {
            translated.spirv = spirv;
        }
        if let Some((directory, words)) = self.dump_spirv {
            let input = crate::shader_dump::ShaderInput {
                words,
                stage: self.stage,
                interpolants: self.interpolants,
                volumes: self.volumes,
                cubes: self.cubes,
                control: self.control,
                device: self.device,
            };
            crate::shader_dump::write(&directory, self.key, &translated.spirv, &input);
        }
        // SAFETY: valid SPIR-V emitted by `shader::translate_decoded`;
        // `device` outlives all `LazyShaderModule` instances (`VulkanRenderer::drop`
        // finishes `pipeline_pool` before destroying shader modules and the device).
        let module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&translated.spirv),
                None,
            )
        }
        .map_err(|e| e.to_string())?;

        let words = std::mem::take(&mut translated.spirv);
        Ok((
            translated,
            CompiledModule::new(module, words, self.keep_vertex_spirv),
        ))
    }
}

impl CompiledModule {
    pub(crate) fn new(module: vk::ShaderModule, words: Vec<u32>, keep_vertex: bool) -> Self {
        let spirv_words = words.len();
        let helper = crate::helper_compile::enabled();
        let kept = (keep_vertex || helper).then(|| Arc::<[u32]>::from(words));
        let spirv = if helper { kept.clone() } else { None };
        Self {
            module,
            spirv_words,
            vertex_spirv: kept.filter(|_| keep_vertex).map(VertexCode::new),
            spirv,
        }
    }
}

struct PendingModule {
    recipe: ModuleRecipe,
    stats: Arc<ShaderCompileStats>,
}

pub(crate) struct LazyShaderModule {
    /// Draws bind the same immutable interface that the worker validates.
    pub(crate) interface: shader::Translated,
    device: ash::Device,
    built: OnceLock<Result<CompiledModule, String>>,
    // Release the decoded microcode after the first build.
    pending: Mutex<Option<Box<PendingModule>>>,
}

impl LazyShaderModule {
    pub(crate) fn ready(
        device: ash::Device,
        interface: shader::Translated,
        module: CompiledModule,
    ) -> Arc<Self> {
        Arc::new(Self {
            interface,
            device,
            built: OnceLock::from(Ok(module)),
            pending: Mutex::new(None),
        })
    }

    pub(crate) fn compile(device: ash::Device, recipe: ModuleRecipe) -> Result<Arc<Self>, String> {
        let (translated, module) = recipe.build(&device, None)?;
        Ok(Self::ready(device, translated, module))
    }

    /// Defer SPIR-V generation and module creation until a pipeline needs it.
    pub(crate) fn deferred(
        device: ash::Device,
        recipe: ModuleRecipe,
        interface: shader::Translated,
        stats: Arc<ShaderCompileStats>,
    ) -> Arc<Self> {
        Arc::new(Self {
            interface,
            device,
            built: OnceLock::new(),
            pending: Mutex::new(Some(Box::new(PendingModule { recipe, stats }))),
        })
    }

    pub(crate) fn get_or_build(&self) -> Result<&CompiledModule, String> {
        self.built
            .get_or_init(|| {
                let pending = self
                    .pending
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take()
                    .ok_or_else(|| "shader module recipe missing".to_string())?;
                let began = Instant::now();
                let (_, module) = pending.recipe.build(&self.device, Some(&self.interface))?;
                pending.stats.record(began.elapsed().as_nanos() as u64);
                Ok(module)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Why the module could not be made, once a worker tried
    pub(crate) fn error(&self) -> Option<&str> {
        self.built
            .get()
            .and_then(|built| built.as_ref().err().map(String::as_str))
    }

    /// Lock-free SPIR-V word count if the module has already finished translating.
    pub(crate) fn spirv_words(&self) -> Option<usize> {
        self.built
            .get()
            .and_then(|res| res.as_ref().ok().map(|c| c.spirv_words))
    }

    /// Destroys the underlying `VkShaderModule` if one was created. Must only be called after
    /// `PipelinePool::finish` has joined all pipeline worker threads.
    pub(crate) unsafe fn destroy(&self) {
        if let Some(Ok(compiled)) = self.built.get() {
            if compiled.module != vk::ShaderModule::null() {
                unsafe { self.device.destroy_shader_module(compiled.module, None) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_cache_keeps_distinct_binaries_with_the_same_digest() {
        let first = VertexCode::new(Arc::from([1, 2, 3]));
        let collision = VertexCode {
            digest: first.digest,
            words: Arc::from([1, 2, 4]),
        };
        let mut keys = frey_gpu::fast_hash::FastSet::default();
        assert!(keys.insert(first));
        assert!(keys.insert(collision));
        assert!(!keys.insert(VertexCode::new(Arc::from([1, 2, 3]))));
    }
}
