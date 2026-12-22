// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Optional comparison of interpreter pipeline creation strategies (FREY_INTERPRETER_MEASURE).

use super::{build_pipeline, HashSet, PipelineKey, VulkanRenderer};
use crate::interpreter::Interpreter;
use ash::vk::{self, Pipeline, PipelineCache, PipelineCreateFlags as Flags};

impl VulkanRenderer {
    pub(super) fn measure_interpreter(&self) -> String {
        let keys: HashSet<_> = self
            .pipelines
            .keys()
            .copied()
            .map(PipelineKey::without_shaders)
            .collect();
        let Some(&base) = keys.iter().next() else {
            return "\n  interpreter pipelines: no pipelines to measure".into();
        };
        let device = self.context.vk();
        let interpreter = match Interpreter::new(device) {
            Ok(interpreter) => interpreter,
            Err(reason) => return format!("\n  interpreter: {reason}"),
        };
        let probe = Probe {
            renderer: self,
            interpreter,
        };
        let shared = probe.with_cache(|cache| {
            summary(
                keys.iter()
                    .map(|&key| probe.time(key, cache, Pipeline::null())),
            )
        });
        let derivatives = probe.derivatives(base, keys.iter().skip(1).copied());
        let variants = probe.with_cache(|cache| {
            variants(base)
                .into_iter()
                .map(|(name, key)| {
                    probe
                        .time(key, cache, Pipeline::null())
                        .map(|ms| format!("{name} {ms:.0}"))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(|times| times.join(", "))
        });
        interpreter.destroy(device);
        let report =
            |result: Result<String, String>| result.unwrap_or_else(|e| format!("failed: {e}"));
        format!(
            "\n  interpreter pipelines (one thread):\n    shared cache: {}\n    derivatives: {}\n    one field changed (ms, shared cache): {}",
            report(shared), report(derivatives), report(variants)
        )
    }
}

struct Probe<'a> {
    renderer: &'a VulkanRenderer,
    interpreter: Interpreter,
}

impl Probe<'_> {
    fn with_cache(
        &self,
        measure: impl FnOnce(PipelineCache) -> Result<String, String>,
    ) -> Result<String, String> {
        let device = self.renderer.context.vk();
        // SAFETY: this cache is private to the synchronous measurement.
        let cache = unsafe { device.create_pipeline_cache(&Default::default(), None) }
            .map_err(|e| e.to_string())?;
        let result = measure(cache);
        // SAFETY: all creation calls have returned, including on failure.
        unsafe { device.destroy_pipeline_cache(cache, None) };
        result
    }

    fn derivatives(
        &self,
        first: PipelineKey,
        others: impl Iterator<Item = PipelineKey>,
    ) -> Result<String, String> {
        let cache = PipelineCache::null();
        let (ms, base) = self.build(first, cache, Flags::ALLOW_DERIVATIVES, Pipeline::null())?;
        let times = others.map(|key| self.time(key, cache, base));
        let result = summary(std::iter::once(Ok(ms)).chain(times));
        self.destroy(base);
        result
    }

    fn time(&self, key: PipelineKey, cache: PipelineCache, base: Pipeline) -> Result<f64, String> {
        let flags = if base == Pipeline::null() {
            Flags::empty()
        } else {
            Flags::DERIVATIVE
        };
        let (ms, pipeline) = self.build(key, cache, flags, base)?;
        self.destroy(pipeline);
        Ok(ms)
    }

    fn destroy(&self, pipeline: Pipeline) {
        // SAFETY: diagnostic pipelines are never submitted.
        unsafe { self.renderer.context.vk().destroy_pipeline(pipeline, None) };
    }

    fn build(
        &self,
        key: PipelineKey,
        cache: PipelineCache,
        flags: Flags,
        base: Pipeline,
    ) -> Result<(f64, Pipeline), String> {
        let context = &self.renderer.context;
        let mut build = self
            .renderer
            .pipeline_build(key, vk::PrimitiveTopology::from_raw(key.topology));
        build.extra = flags;
        build.base = base;
        let began = std::time::Instant::now();
        let pipeline = build_pipeline(
            &build,
            context.vk(),
            cache,
            self.renderer.pipeline_layout,
            self.interpreter.vertex[2],
            self.interpreter.pixel[2],
        )?;
        Ok((began.elapsed().as_secs_f64() * 1e3, pipeline))
    }
}

fn summary(times: impl Iterator<Item = Result<f64, String>>) -> Result<String, String> {
    let mut times = times.collect::<Result<Vec<_>, _>>()?;
    let first = *times.first().ok_or("no timings")?;
    let total: f64 = times.iter().sum();
    times.sort_by(f64::total_cmp);
    Ok(format!(
        "{} in {total:.0} ms (first {first:.0}, median {:.0}, longest {:.0})",
        times.len(),
        times[times.len() / 2],
        times[times.len() - 1]
    ))
}

fn variants(base: PipelineKey) -> [(&'static str, PipelineKey); 8] {
    use vk::{Format, PrimitiveTopology as Topology};
    let cull = base.cull ^ 3;
    let depth = base.depth ^ 0x6;
    let color_mask = base.color_mask ^ 0x8;
    let topology = if base.topology == Topology::TRIANGLE_LIST.as_raw() {
        Topology::TRIANGLE_STRIP
    } else {
        Topology::TRIANGLE_LIST
    }
    .as_raw();
    let mut blend = base.blend;
    blend[0] = if blend[0] == 0 { 0x0001_0405 } else { 0 };
    let mut formats = base.formats;
    formats[0] = if formats[0] == Format::R8G8B8A8_UNORM {
        Format::R16G16_SFLOAT
    } else {
        Format::R8G8B8A8_UNORM
    };
    [
        ("base", base),
        ("same again", base),
        ("cull", PipelineKey { cull, ..base }),
        ("depth", PipelineKey { depth, ..base }),
        ("topology", PipelineKey { topology, ..base }),
        ("blend", PipelineKey { blend, ..base }),
        ("color mask", PipelineKey { color_mask, ..base }),
        ("format", PipelineKey { formats, ..base }),
    ]
}
