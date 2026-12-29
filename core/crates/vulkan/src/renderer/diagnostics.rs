// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Renderer diagnostics. The regular report uses counters from completed work. Explicit
//! resolve statistics finish that work before reading the output images.

use ash::vk;

use super::{
    occlusion_results, texel_bytes, HashMap, HashSet, PipelineKey, VertexRequest, VulkanRenderer,
    DRAW_STAGE_NAMES, PASS_END_NAMES, VERTEX_ADDRESSES_TRACKED,
};
use crate::guest_data::half_to_f32;

impl PipelineKey {
    pub(super) fn without_shaders(self) -> Self {
        Self {
            vertex: 0,
            pixel: 0,
            ..self
        }
    }

    /// The report treats culling, topology and depth as dynamic. Points
    /// still require a distinct shader interface.
    pub(super) fn without_dynamic_state(self) -> Self {
        let topology = if self.topology == vk::PrimitiveTopology::POINT_LIST.as_raw() {
            vk::PrimitiveTopology::POINT_LIST
        } else {
            vk::PrimitiveTopology::TRIANGLE_LIST
        };
        Self {
            cull: 0,
            depth: 0,
            topology: topology.as_raw(),
            ..self
        }
    }
}

impl VulkanRenderer {
    /// Count each difference from the first pipeline built for this shader pair.
    pub(super) fn note_pipeline_variant(&mut self, key: PipelineKey) {
        use std::collections::hash_map::Entry;

        let first = match self.pipeline_pair_first.entry((key.vertex, key.pixel)) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                entry.insert(key);
                return;
            }
        };
        for (name, changed) in [
            ("blend", first.blend != key.blend),
            ("color mask", first.color_mask != key.color_mask),
            (
                "alpha to coverage",
                first.alpha_to_coverage != key.alpha_to_coverage,
            ),
            ("targets", first.targets != key.targets),
            ("formats", first.formats != key.formats),
            ("clip", first.clip_disabled != key.clip_disabled),
            ("topology", first.topology != key.topology),
            ("cull", first.cull != key.cull),
            ("depth", first.depth != key.depth),
            ("samples", first.samples != key.samples),
        ] {
            if changed {
                *self.pipeline_variant_fields.entry(name).or_default() += 1;
            }
        }
    }

    fn pipeline_count_by<T: Eq + std::hash::Hash>(
        &self,
        group: impl Fn(PipelineKey) -> T,
    ) -> usize {
        self.pipelines
            .keys()
            .copied()
            .map(group)
            .collect::<HashSet<_>>()
            .len()
    }

    pub(super) fn diagnostic_report(&self) -> String {
        let pipeline_statistics = self.pipeline_pool.statistics();
        let interpreter = if env_once!("FREY_INTERPRETER_MEASURE").is_some() {
            self.measure_interpreter()
        } else {
            String::new()
        };
        let stages = if self.draws_staged > 0 {
            let draws = self.draws_staged as f64;
            let total: u64 = self.draw_stage_nanos.iter().sum();
            let parts: Vec<String> = DRAW_STAGE_NAMES
                .iter()
                .zip(self.draw_stage_nanos)
                .map(|(name, nanos)| format!("{name} {:.0}", nanos as f64 / draws))
                .collect();
            format!(
                "draw stages, ns a draw over {} draws (total {:.0}): {}\n",
                self.draws_staged,
                total as f64 / draws,
                parts.join(", ")
            )
        } else {
            String::new()
        };
        let position_cull = {
            let [early, late] = self.position_culled;
            let blocked = self.position_early_blocked;
            format!(
                "position culling: {} draws, {} guest indices skipped (early: {} draws, late: {} draws; early skip blocked by clears {}, pass {}, height {}, query {}, color encoding {})\n",
                early[0] + late[0],
                early[1] + late[1],
                early[0],
                late[0],
                blocked.clears,
                blocked.pass,
                blocked.height,
                blocked.query,
                blocked.color_encoding
            )
        };
        stages + &position_cull + &format!(
            "vulkan ({}): {} draws, {} resolves, {} submissions (by line {:?}), {} shaders, {} pipelines, {} zero-pitch draws without writes",
            self.context.device.name,
            self.draws,
            self.resolves,
            self.submissions,
            self.flush_sites,
            self.shaders.len(),
            self.pipelines.len(),
            self.zero_pitch_draws
        ) + &self.rec.report() + &self.frame_costs.report() + &format!(
            "{interpreter}\n  interpreter: {} draws, {} pipelines, programs {} KiB; draws it could not run, by reason: {}\n  pipelines by what tells them apart: {} keys, {} without cull / topology / depth (dynamic state), {} shader pairs, {} fixed states without the shaders (with cull / topology / depth: {})\n  slowest pipelines (ms, vertex / pixel SPIR-V words, shader keys): {}",
            self.interpreter_draws,
            self.interpreter_pipelines.len(),
            self.programs_used * 4 / 1024,
            {
                let mut reasons: Vec<_> = self.interpreter_refusals.iter().collect();
                reasons.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
                reasons.iter().take(8).map(|(reason, count)| format!("{count} {reason}")).collect::<Vec<_>>().join(", ")
            },
            self.pipelines.len(),
            self.pipeline_count_by(PipelineKey::without_dynamic_state),
            self.pipeline_count_by(|key| (key.vertex, key.pixel)),
            self.pipeline_count_by(|key| key.without_shaders().without_dynamic_state()),
            self.pipeline_count_by(PipelineKey::without_shaders),
            pipeline_statistics
                .slowest
                .iter()
                .map(|(nanos, what)| format!("{:.0} ms {what}", *nanos as f64 / 1e6))
                .collect::<Vec<_>>()
                .join(", ")
        ) + &{
            // Every pipeline, and those made again for a shader pair already made (state
            // variants: the driver compiles the pair again unless the first one finished)
            let mut pairs: HashMap<&str, (u32, u64)> = HashMap::default();
            for (_, nanos, what) in &pipeline_statistics.all {
                if let Some((_, pair)) = what.split_once(" words ") {
                    let entry = pairs.entry(pair).or_default();
                    entry.0 += 1;
                    entry.1 += nanos;
                }
            }
            let mut again = (0u32, 0u32);
            for (_, nanos, what) in &pipeline_statistics.all {
                if let Some((_, pair)) = what.split_once(" words ") {
                    if pairs[pair].0 > 1 {
                        again.0 += 1;
                        again.1 += (*nanos / 1_000_000) as u32;
                    }
                }
            }
            format!(
                "\n  pipelines of shader pairs made more than once: {} pairs, {} pipelines, {} ms; fields differing from the pair's first pipeline: {:?}\n  every pipeline (start s, ms, what): {}",
                pairs.values().filter(|(count, _)| *count > 1).count(),
                again.0,
                again.1,
                {
                    let mut fields: Vec<_> = self.pipeline_variant_fields.iter().collect();
                    fields.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
                    fields
                },
                pipeline_statistics.all.iter().map(|(start, nanos, what)| format!("{start:.2} {:.0} {what}", *nanos as f64 / 1e6)).collect::<Vec<_>>().join("; ")
            )
        } + &format!(
            "\n  rendering passes begun: {} for draws, {} for copies by drawing, {} image copies (vkCmdCopyImage); {} sample count events (occlusion results: {:?}; counts written 0/1/2/3+ frames after their event: {:?}); render area heights {:?}",
            self.passes_begun[0], self.passes_begun[1], self.transfer_copies, self.sample_events, occlusion_results(), self.sample_lateness, self.area_heights
        ) + &{
            let mut ends: Vec<(&str, u64, u64)> = PASS_END_NAMES
                .iter()
                .zip(self.passes_ended.iter().zip(self.passes_resumed))
                .filter(|(_, (count, _))| **count > 0)
                .map(|(name, (count, resumed))| (*name, *count, resumed))
                .collect();
            ends.sort_by_key(|(_, count, _)| std::cmp::Reverse(*count));
            let list: Vec<String> = ends
                .iter()
                .map(|(name, count, resumed)| format!("{name} {count} ({resumed} resumed)"))
                .collect();
            format!(
                "\n  rendering passes ended: {} ({} resumed: the next draw pass on the same targets), by reason: {}; whole targets cleared later, not ending a pass on other targets: {}, inside their own open pass: {}, skipped (nothing written since the last clear): {}; draws that stayed in a pass of more targets (unused attachments): {}; new textures uploaded before the submission's draws: {}",
                self.passes_ended.iter().sum::<u64>(),
                self.passes_resumed.iter().sum::<u64>(),
                list.join(", "),
                self.whole_clears_deferred,
                self.whole_clears_in_pass,
                self.whole_clears_skipped,
                self.passes_kept_for_fewer_targets,
                self.early_uploads
            )
        } + &format!("\n  {}", self.edram_report_line())
            + &match self.extents.as_ref() {
            Some(e) => format!(
                "\n  screen extents (EVENT_WRITE_EXT, transform feedback): draws captured {}, events written {}, of them whole surface {}; draws without room {}, captured without vertices {}",
                e.captured, e.written, e.whole, e.overflows, e.uncaptured
            ),
            None => "\n  screen extents (EVENT_WRITE_EXT): whole surface (no transform feedback)".to_string(),
        } + &{
            let (worker_nanos, worker_longest) = self.shader_compile_stats.snapshot();
            let total_shader_nanos = self.shader_nanos.0 + worker_nanos;
            let longest_shader_nanos = self.shader_nanos.1.max(worker_longest);
            format!(
                "\n  pipelines made on the pipeline threads: {} in {:.1} ms (longest {:.2} ms); pipeline cache loaded {} KiB; shaders translated in {:.1} ms ({:.1} ms on GPU thread, {:.1} ms on pipeline threads, longest {:.2} ms): {} new programs, {} programs again with other state baked in; on pipeline threads {}, on the GPU thread {} (not inspectable {}, inspection failed {}, debugging {})",
                pipeline_statistics.made,
                pipeline_statistics.nanos as f64 / 1e6,
                pipeline_statistics.longest as f64 / 1e6,
                self.pipeline_cache.loaded_bytes / 1024,
                total_shader_nanos as f64 / 1e6,
                self.shader_nanos.0 as f64 / 1e6,
                worker_nanos as f64 / 1e6,
                longest_shader_nanos as f64 / 1e6,
                self.shader_translations.0,
                self.shader_translations.1,
                self.shader_paths.deferred,
                self.shader_paths.not_inspectable
                    + self.shader_paths.inspection_failed
                    + self.shader_paths.debugging,
                self.shader_paths.not_inspectable,
                self.shader_paths.inspection_failed,
                self.shader_paths.debugging,
            )
        } + &format!(
            "\n  submissions made early (GPU idle): {}; draws with the previous draw's textures: {}, slots with their previous texture: {}, vertex constants with their previous answer: {}; textures answered from the memo: {} (missed: cube over resolve outputs {}, cube/3D {}, texture epoch changed {}, cache changed {}, new {}); descriptor sets made: {}; slots' lists forgotten: {} (images destroyed: by line {:?}), {} (too long), {} (slot used often), {} (pool filled: {} pools added)\n  submission retirement waits: {:.1} ms total, {:.1} ms longest ({:.1} ms at fences); waits for memory exports: {} (draws that went on without waiting: {}); by reason: {}",
            self.early_submissions,
            self.draw_textures_reused,
            self.slot_textures_reused,
            self.vertex_slots_reused,
            self.texture_memo_hits,
            self.texture_memo_misses[0],
            self.texture_memo_misses[1],
            self.texture_memo_misses[2],
            self.texture_memo_misses[3],
            self.texture_memo_misses[4],
            self.sets_made,
            self.sets_forgotten[0],
            self.discard_sites,
            self.sets_forgotten[1],
            self.sets_forgotten[2],
            self.sets_forgotten[3],
            self.slot_pools_added,
            self.retire_wait_nanos.0 as f64 / 1e6,
            self.retire_wait_nanos.1 as f64 / 1e6,
            self.fence_wait_nanos as f64 / 1e6,
            self.export_waits,
            self.export_waits_skipped,
            {
                let mut reasons: Vec<_> = self.wait_by_reason.iter().collect();
                reasons.sort_by_key(|(_, wait)| std::cmp::Reverse(wait.retire_ns()));
                reasons
                    .iter()
                    .map(|(reason, wait)| format!(
                        "{reason} {:.1} ms (submit {:.1}, fence {:.1}), {} recorder barriers {:.1} ms",
                        wait.retire_ns() as f64 / 1e6,
                        wait.submit_ns as f64 / 1e6,
                        wait.fence_ns as f64 / 1e6,
                        wait.syncs,
                        wait.sync_ns as f64 / 1e6
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        ) + &self.draw_copies.report() + &self.gpu_timing.report(&self.context.device, self.in_flight.len(), self.frames) + &self.pass_totals.report(self.frames) + &format!(
            "\n  draws with the previous constants: {} ({} by equal values after writes); constant blocks written: {}, {} words (after compared writes, stages changed vertex/pixel/both {:?}, words vertex/pixel {:?}); resolve outputs made: {} colour, {} depth, {} dropped (memory written by the CPU); draws prepared again: {}",
            self.constants_reused, self.constants_reused_by_values, self.constant_blocks, self.constant_words, &self.constant_stage_changes[1..], self.constant_stage_words, self.outputs_made[0], self.outputs_made[1], self.overwritten_outputs, self.draws_restarted
        ) + &format!(
            "\n  host allocator settings: {}\n  transfer buffers: {} reused, {} made; by KiB {:?}\n  clear passes: {} depth, {} colour; clears inside an open pass: {}; draw passes on the attachments of the last one: {}",
            if self.allocator_refusals.is_empty() { "applied".to_string() } else { self.allocator_refusals.join("; ") },
            self.buffer_pool_uses[0], self.buffer_pool_uses[1],
            self.buffer_class_uses.iter().map(|(bytes, uses)| (bytes >> 10, uses[0], uses[1])).collect::<Vec<_>>(),
            self.clear_passes[0], self.clear_passes[1], self.clears_inside_open_pass, self.passes_reopened
        ) + &self.edram_targets_report() + &format!(
            "\n  vertex buffers: {} words copied, {} copies bound again, {} evicted for room; {} words compared with a copy of the same submission ({} equal)\n  index lists: {} bound again ({} of auto indices), {} made, {} draws of buffers rewritten too often to keep, made for one draw by source select {:?}\n  texture uploads: {} new, {} constant changed, {} memory written; {:.1} ms on the GPU thread (decoding {:.1}, swizzle {:.1}, copying {:.1}, images {:.1}; {} MiB as RGBA; {} native BC)",
            self.vertex_words_copied, self.vertex_copies_reused, self.vertex_cache.evicted,
            self.vertex_words_compared[0], self.vertex_words_compared[1],
            self.index_cache.reused, self.auto_lists_reused, self.index_cache.made, self.index_cache.volatile,
            self.index_lists_unkept,
            self.upload_reasons[0], self.upload_reasons[1], self.upload_reasons[2],
            self.texture_upload_nanos as f64 / 1e6,
            self.texture_phases[0] as f64 / 1e6,
            self.texture_phases[1] as f64 / 1e6,
            self.texture_phases[2] as f64 / 1e6,
            self.texture_phases[3] as f64 / 1e6,
            self.texture_rgba_bytes >> 20,
            self.native_textures
        ) + &self.dma_report() + &self.cpu_reads.report() + &{
            let mut formats: Vec<_> = self.texture_formats.iter().collect();
            formats.sort_by_key(|(_, v)| std::cmp::Reverse(v[4]));
            let list: Vec<String> = formats.iter().map(|(f, v)| format!("{f}: {} ({} with mips), {} KiB read, {} KiB RGBA, {:.1} ms", v[0], v[1], v[2] >> 10, v[3] >> 10, v[4] as f64 / 1e6)).collect();
            format!("\n  texture uploads by fetch format (uploads, read, decoded, decoding): {}", list.join("; ")) + &self.watched_resources_report() + &self.texture_cache_log.report() + &self.vertex_request_report() + &crate::context::image_costs_report()
                + &self.libraries.as_ref().map_or(String::new(), |libraries| libraries.report())
                + &if self.mip_checks.is_empty() {
                    String::new()
                } else {
                    format!(
                        "\n  mip levels checked (level: checked, close to the level before): {:?}; worst: {}",
                        self.mip_checks,
                        self.mip_worst.iter().map(|(_, w)| w.as_str()).collect::<Vec<_>>().join("; ")
                    )
                }
        } + &self
            .ignored_fetch
            .iter()
            .map(|(what, count)| format!("\n  not applied or approximated, {count} times: {what}"))
            .collect::<String>()
            + &self
                .target_formats
                .iter()
                .enumerate()
                .filter(|(_, &count)| count > 0)
                .map(|(format, count)| {
                    format!(
                        "\n  render target format {format}: {count} draws (0 includes its gamma form 1)"
                    )
                })
                .collect::<String>()
    }

    /// Vertex buffer requests by what they found, and how often their addresses came back
    fn watched_resources_report(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;

        let [indices, vertices] = super::WATCH_NANOS
            .each_ref()
            .map(|counter| counter.load(Relaxed) as f64 / 1e6);
        let mut packed = self.packed_depth_uses.iter().collect::<Vec<_>>();
        packed.sort_unstable_by_key(|(address, _)| **address);
        let packed = packed
            .into_iter()
            .map(|(address, [drawn, sampled])| format!("{address:08X} {drawn}/{sampled}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "\n  page watches: indices {indices:.1} ms, vertices {vertices:.1} ms\n  packed depth resolves (drawn/sampled): {packed}"
        )
    }

    fn edram_targets_report(&self) -> String {
        let mut actual_bytes = 0u64;
        let mut full_bytes = 0u64;
        let mut rows = std::collections::BTreeMap::<u32, usize>::new();
        for target in self.targets.values().chain(self.depth_targets.values()) {
            let bytes = target.image.memory_size;
            let height = u64::from(target.image.height.max(1));
            actual_bytes += bytes;
            full_bytes += bytes.saturating_mul(u64::from(super::TARGET_HEIGHT)) / height;
            *rows.entry(target.image.height).or_default() += 1;
        }
        let saved = if full_bytes > actual_bytes {
            (full_bytes - actual_bytes) as f64 * 100.0 / full_bytes as f64
        } else {
            0.0
        };
        format!(
            "\n  edram targets: {} colour, {} depth ({:.1} MiB vs {:.1} MiB at full height, {saved:.0}% saved; rows {rows:?}; grown {:?})",
            self.targets.len(),
            self.depth_targets.len(),
            actual_bytes as f64 / (1024.0 * 1024.0),
            full_bytes as f64 / (1024.0 * 1024.0),
            self.target_grows,
        )
    }

    fn vertex_request_report(&self) -> String {
        let r = &self.vertex_requests;
        let once = self.vertex_addresses.values().filter(|&&n| n == 1).count();
        let mut busiest: Vec<(u32, u32)> = self
            .vertex_addresses
            .iter()
            .map(|(&a, &n)| (a, n))
            .collect();
        const TOP_ADDRESSES: usize = 8;
        if busiest.len() > TOP_ADDRESSES {
            busiest.select_nth_unstable_by_key(TOP_ADDRESSES, |&(_, n)| std::cmp::Reverse(n));
            busiest.truncate(TOP_ADDRESSES);
        }
        busiest.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let top: Vec<String> = busiest
            .iter()
            .map(|(a, n)| format!("{a:08X} x{n}"))
            .collect();
        format!(
            "\n  vertex padding: bindings={} affected_frames={}\n  vertex buffer requests: {} bound again, missed {} (no copy) + {} (copy too short) + {} (memory written since); copied into the cache {}, copied for the draw only {} (no memory version) + {} (cache full) + {} (rewritten every time) + {} (a part of a copy written over)\n  vertex buffer addresses that missed: {} distinct{}, {} missed once; most misses: {}",
            self.vertex_ranges.padding.bindings,
            self.vertex_ranges.padding.frames,
            r[VertexRequest::Hit as usize],
            r[VertexRequest::NoEntry as usize],
            r[VertexRequest::Short as usize],
            r[VertexRequest::Rewritten as usize],
            r[VertexRequest::Cached as usize],
            r[VertexRequest::NoVersion as usize],
            r[VertexRequest::NoRoom as usize],
            r[VertexRequest::Volatile as usize],
            r[VertexRequest::Part as usize],
            self.vertex_addresses.len(),
            if self.vertex_addresses.len() >= VERTEX_ADDRESSES_TRACKED { "+" } else { "" },
            once,
            top.join(", ")
        ) + &format!(
            "\n  fields of vertices that fetch indices are made from: {} ranges read from memory, {} remembered, {} version checks",
            self.vertex_ranges.fields.read, self.vertex_ranges.fields.remembered, self.vertex_ranges.fields.version_checks
        ) + &self
            .vertex_journal
            .iter()
            .map(|line| format!("\n    {line}"))
            .collect::<String>()
    }

    /// Debugging (env FREY_OUTPUT_STATS): every resolve output's texels summarised, GPU-only
    /// ones included (waits for the GPU).
    pub(super) fn log_output_stats(&mut self) {
        if self.finish().is_err() {
            return;
        }
        let mut addresses: Vec<u32> = self.resolved.keys().copied().collect();
        addresses.sort_unstable();
        for address in addresses {
            let Some(resolved) = self.resolved.get(&address) else {
                continue;
            };
            let image = &resolved.image;
            let (width, height, format) = (image.width, image.height, image.format);
            let Ok(pixels) = self.context.read_image(image, resolved.layout) else {
                continue;
            };
            let texels = (width * height) as usize;
            let channels: Vec<Vec<f32>> = match format {
                vk::Format::R16G16B16A16_SFLOAT if pixels.len() >= texels * 8 => (0..4)
                    .map(|channel| {
                        (0..texels)
                            .map(|texel| {
                                half_to_f32(u16::from_le_bytes([
                                    pixels[texel * 8 + channel * 2],
                                    pixels[texel * 8 + channel * 2 + 1],
                                ]))
                            })
                            .collect()
                    })
                    .collect(),
                _ if texel_bytes(format) == 4 && pixels.len() >= texels * 4 => (0..4)
                    .map(|channel| {
                        (0..texels)
                            .map(|texel| pixels[texel * 4 + channel] as f32 / 255.0)
                            .collect()
                    })
                    .collect(),
                _ => continue,
            };
            let summary: Vec<String> = channels
                .iter()
                .map(|values| {
                    let finite = || values.iter().copied().filter(|v| v.is_finite());
                    let count = finite().count().max(1) as f32;
                    format!(
                        "[{:.4}..{:.4} mean {:.4} nan {} inf {}]",
                        finite().fold(f32::MAX, f32::min),
                        finite().fold(f32::MIN, f32::max),
                        finite().sum::<f32>() / count,
                        values.iter().filter(|v| v.is_nan()).count(),
                        values.iter().filter(|v| v.is_infinite()).count()
                    )
                })
                .collect();
            eprintln!(
                "output {address:08X} {width}x{height} {format:?} frame {}: {}",
                self.frames,
                summary.join(" ")
            );
        }
    }
}

impl VulkanRenderer {
    fn dma_report(&self) -> String {
        if self.guest_ram.is_none() {
            return String::new();
        }
        format!(
            "\n  shared RAM uploads: {} direct, {} saved before submission{}",
            self.dma_direct,
            self.dma_snapshots,
            self.guest_stores
                .as_ref()
                .map_or_else(String::new, |stores| stores.report())
        )
    }
}
