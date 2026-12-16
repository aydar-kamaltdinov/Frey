// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Lazy Vulkan shader modules compiled on `frey-pipelines` worker threads.
//!
//! When a shader's binding interface is known from fast microcode inspection (`shader::inspect`),
//! SPIR-V generation (`shader::translate_for_device`) and `vkCreateShaderModule` are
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

pub(crate) struct CompiledModule {
    pub(crate) module: vk::ShaderModule,
    pub(crate) spirv_words: usize,
    pub(crate) spirv_hash: u64,
    /// Retained only for vertex shaders when pipeline libraries are enabled so identical
    /// translated vertex SPIR-V binaries share a single compiled pre-rasterization part.
    pub(crate) vertex_spirv: Option<Arc<[u32]>>,
    /// The SPIR-V, kept when pipelines are compiled on helper devices (`helper_compile`)
    pub(crate) spirv: Option<Arc<[u32]>>,
}

pub(crate) struct ModuleRecipe {
    pub(crate) key: u64,
    pub(crate) words: Arc<[u32]>,
    pub(crate) stage: Stage,
    pub(crate) interpolants: u32,
    pub(crate) volumes: u32,
    pub(crate) cubes: u32,
    pub(crate) control: ControlConstants,
    pub(crate) device: shader::DeviceOptions,
    pub(crate) dump_spirv: Option<String>,
    pub(crate) keep_vertex_spirv: bool,
    /// The interface the GPU thread binds the shader with (`shader::inspect_interface`):
    /// the translation must agree with it
    pub(crate) interface: shader::Translated,
}

pub(crate) struct LazyShaderModule {
    device: ash::Device,
    built: OnceLock<Result<CompiledModule, String>>,
    recipe: Mutex<Option<ModuleRecipe>>,
    stats: Arc<ShaderCompileStats>,
}

pub(crate) fn hash_spirv(words: &[u32]) -> u64 {
    let mut hasher = FastHasher::default();
    words.hash(&mut hasher);
    hasher.finish()
}

impl LazyShaderModule {
    /// Wraps an already-created `vk::ShaderModule` (used by synchronous fallback paths and tests).
    pub(crate) fn ready(
        device: ash::Device,
        module: vk::ShaderModule,
        spirv: Option<&[u32]>,
        keep_vertex_spirv: bool,
    ) -> Arc<Self> {
        let (spirv_words, spirv_hash, vertex_spirv) = match spirv {
            Some(words) => (
                words.len(),
                hash_spirv(words),
                keep_vertex_spirv.then(|| Arc::from(words)),
            ),
            None => (0, 0, None),
        };
        let built = OnceLock::new();
        let _ = built.set(Ok(CompiledModule {
            module,
            spirv_words,
            spirv_hash,
            vertex_spirv,
            spirv: spirv
                .filter(|_| crate::helper_compile::enabled())
                .map(Arc::from),
        }));
        Arc::new(Self {
            device,
            built,
            recipe: Mutex::new(None),
            stats: Arc::default(),
        })
    }

    /// Defers SPIR-V generation and `vkCreateShaderModule` to the first worker thread needing it.
    pub(crate) fn deferred(
        device: ash::Device,
        recipe: ModuleRecipe,
        stats: Arc<ShaderCompileStats>,
    ) -> Arc<Self> {
        Arc::new(Self {
            device,
            built: OnceLock::new(),
            recipe: Mutex::new(Some(recipe)),
            stats,
        })
    }

    /// Translates the microcode into SPIR-V and creates the `VkShaderModule` once, returning the
    /// cached handle to all concurrent or subsequent pipeline workers.
    pub(crate) fn get_or_build(&self) -> Result<&CompiledModule, String> {
        self.built
            .get_or_init(|| {
                let recipe = self
                    .recipe
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take()
                    .ok_or_else(|| "shader module recipe missing".to_string())?;
                let began = Instant::now();
                let mut translated = shader::translate_for_device(
                    &recipe.words,
                    recipe.stage,
                    recipe.interpolants,
                    recipe.volumes,
                    recipe.cubes,
                    &recipe.control,
                    recipe.device,
                )?;
                // Draws were already bound by the inspected interface: a translation that
                // reads other slots, textures or constants would draw wrongly, so it fails
                if let Some(field) = translated.interface_difference(&recipe.interface) {
                    return Err(format!(
                        "{:?} shader {:016x}: its inspected interface differs from its translation in {field}",
                        recipe.stage, recipe.key
                    ));
                }
                // Measurement (env FREY_SPIRV_REPLACE=<dir>): a module from <key>-<stage>.spv
                // there (made by spirv-opt from a FREY_DUMP_SPIRV dump) instead of ours
                if let Some(spirv) = crate::shader_dump::replacement(recipe.key, recipe.stage) {
                    translated.spirv = spirv;
                }
                if let Some(directory) = &recipe.dump_spirv {
                    let input = crate::shader_dump::ShaderInput {
                        words: recipe.words.to_vec(),
                        stage: recipe.stage,
                        interpolants: recipe.interpolants,
                        volumes: recipe.volumes,
                        cubes: recipe.cubes,
                        control: recipe.control,
                        device: recipe.device,
                    };
                    crate::shader_dump::write(directory, recipe.key, &translated.spirv, &input);
                }
                // SAFETY: valid SPIR-V emitted by `shader::translate_for_device`;
                // `self.device` outlives all `LazyShaderModule` instances (`VulkanRenderer::drop`
                // finishes `pipeline_pool` before destroying shader modules and the device).
                let module = unsafe {
                    self.device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&translated.spirv),
                        None,
                    )
                }
                .map_err(|e| format!("{:?} shader: {e}", recipe.stage))?;
                self.stats.record(began.elapsed().as_nanos() as u64);
                let spirv_words = translated.spirv.len();
                let spirv_hash = hash_spirv(&translated.spirv);
                let kept: Option<Arc<[u32]>> = (recipe.keep_vertex_spirv
                    || crate::helper_compile::enabled())
                .then(|| Arc::from(translated.spirv.into_boxed_slice()));
                let vertex_spirv = kept.clone().filter(|_| recipe.keep_vertex_spirv);
                let spirv = kept.filter(|_| crate::helper_compile::enabled());
                Ok(CompiledModule {
                    module,
                    spirv_words,
                    spirv_hash,
                    vertex_spirv,
                    spirv,
                })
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
