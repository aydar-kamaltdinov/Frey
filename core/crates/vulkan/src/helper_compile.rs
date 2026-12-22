// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Measuring: pipelines compiled on helper logical devices (env FREY_PIPELINE_DEVICES=n,
//! `device::Device::helper_devices`), then made on the renderer's device from the compiled
//! result.
//!
//! Why: Qualcomm's Adreno driver compiles one pipeline at a time per process or per device.
//! On the phone, six pipeline threads took 71 ms per FC3 pipeline against 30 ms for one
//! thread, while two processes compiling side by side kept 32 ms each. If the lock is per
//! device, a helper device per pipeline thread compiles in parallel inside our process.
//!
//! How: the pipeline thread compiles on its helper device into an empty pipeline cache, reads
//! the cache data and makes the same pipeline on the renderer's device from a cache holding
//! that data (a cache hit: about 1 ms on Adreno). Both devices are on one physical device, so
//! the data is valid for both.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use ash::vk;

/// Pipeline helper devices requested (env FREY_PIPELINE_DEVICES > 0)
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FREY_PIPELINE_DEVICES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .is_some_and(|count| count > 0)
    })
}

/// A helper device with its own copy of the draw pipeline layout
pub(crate) struct Helper {
    pub device: ash::Device,
    layouts: [vk::DescriptorSetLayout; 2],
    pub layout: vk::PipelineLayout,
}

/// The helper devices of the renderer
#[derive(Default)]
pub(crate) struct Helpers {
    pub helpers: Vec<Helper>,
}

impl Helpers {
    /// Layouts on each of `caps.helper_devices`
    pub(crate) fn new(caps: &crate::device::Device) -> Result<Self, String> {
        let mut helpers = Vec::new();
        for device in &caps.helper_devices {
            let (buffers, textures, layout) = crate::renderer::make_pipeline_layout(device, caps)?;
            helpers.push(Helper {
                device: device.clone(),
                layouts: [buffers, textures],
                layout,
            });
        }
        Ok(Self { helpers })
    }

    /// The helper of the calling thread: threads take helpers in turn on their first call
    pub(crate) fn for_this_thread(&self) -> Option<&Helper> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        thread_local! {
            static INDEX: usize = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        if self.helpers.is_empty() {
            return None;
        }
        Some(&self.helpers[INDEX.with(|index| *index) % self.helpers.len()])
    }

    pub(crate) fn destroy(&mut self) {
        for helper in self.helpers.drain(..) {
            // SAFETY: the pipeline threads finished (the renderer drops its pool first)
            unsafe {
                helper.device.destroy_pipeline_layout(helper.layout, None);
                for layout in helper.layouts {
                    helper.device.destroy_descriptor_set_layout(layout, None);
                }
            }
        }
    }
}

type Build<'a> = dyn Fn(
        &ash::Device,
        vk::PipelineCache,
        vk::PipelineLayout,
        vk::ShaderModule,
        vk::ShaderModule,
    ) -> Result<vk::Pipeline, String>
    + 'a;

impl Helper {
    /// Warm a temporary cache on the helper, then build on the renderer's device.
    pub(crate) fn build_with_cache(
        &self,
        device: &ash::Device,
        vertex: &[u32],
        pixel: &[u32],
        build: &Build<'_>,
        local: impl FnOnce(vk::PipelineCache) -> Result<vk::Pipeline, String>,
    ) -> Result<vk::Pipeline, String> {
        let (data, helper_ms) = compile_on_helper(self, vertex, pixel, build)?;
        let began = std::time::Instant::now();
        let cache = cache_with(device, &data)?;
        let result = local(cache);
        // SAFETY: the synchronous build has finished using the temporary cache.
        unsafe { device.destroy_pipeline_cache(cache, None) };
        if frey_gpu::renderer::pipeline_trace_enabled() {
            eprintln!(
                "helper pipeline: compiled {helper_ms:.1} ms on the helper, made {:.1} ms from {} KiB",
                began.elapsed().as_secs_f64() * 1000.0, data.len() / 1024
            );
        }
        result
    }
}

fn compile_on_helper(
    helper: &Helper,
    vertex: &[u32],
    pixel: &[u32],
    build: &Build<'_>,
) -> Result<(Vec<u8>, f64), String> {
    let device = &helper.device;
    let began = std::time::Instant::now();
    // SAFETY: objects made and destroyed here on the helper device
    unsafe {
        let module = |code: &[u32]| {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
                .map_err(|error| error.to_string())
        };
        let vertex_module = module(vertex)?;
        let pixel_module = match module(pixel) {
            Ok(pixel) => pixel,
            Err(error) => {
                device.destroy_shader_module(vertex_module, None);
                return Err(error);
            }
        };
        let cache = device
            .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            .map_err(|error| error.to_string());
        let result = cache.and_then(|cache| {
            let made = build(device, cache, helper.layout, vertex_module, pixel_module);
            let data = made.and_then(|pipeline| {
                device.destroy_pipeline(pipeline, None);
                device
                    .get_pipeline_cache_data(cache)
                    .map_err(|error| error.to_string())
            });
            device.destroy_pipeline_cache(cache, None);
            data
        });
        device.destroy_shader_module(vertex_module, None);
        device.destroy_shader_module(pixel_module, None);
        result.map(|data| (data, began.elapsed().as_secs_f64() * 1000.0))
    }
}

/// A pipeline cache on `device` holding `data` (destroy it after use)
fn cache_with(device: &ash::Device, data: &[u8]) -> Result<vk::PipelineCache, String> {
    // SAFETY: data a device on the same physical device gave out
    unsafe {
        device
            .create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(data),
                None,
            )
            .map_err(|error| error.to_string())
    }
}
