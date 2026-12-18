// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PM4 visibility inferred from RDR captures: 00ii, one draw, 01ii, then DRAW_INDX
//! referencing 01ii. IDs restart for the next screen band. Trust only a complete,
//! single-draw query within one recording. Results survive submissions within the frame.
//! Vulkan queries: WITH_AVAILABILITY supplies a second word. The GPU converts an
//! unavailable result to visible before EXT_conditional_rendering reads the first word.

use super::*;
use crate::buffer_compute::{Binding, BufferCompute};

const END: u32 = 0x100;
const STRIDE: u64 = 8;
const SHADER: &[u8] = include_bytes!("visibility.spv");
const PUSH_BYTES: u32 = 8;
const GROUP: u32 = 64;
const UNKNOWN: u32 = u32::MAX;
const READY: u32 = UNKNOWN - 1;

#[derive(Default)]
pub(super) struct Visibility {
    active: Option<(u32, u32, u64)>,
    results: Vec<u32>,
    pending: bool,
    pub(super) buffer: Option<Buffer>,
    pub(super) predicate: Option<u64>,
    pub(super) compute: Option<BufferCompute>,
    pub(super) draws: u64,
    pub(super) batches: u64,
    pub(super) references: u64,
}

impl Visibility {
    pub(super) fn reset(&mut self) {
        self.active = None;
        self.results.clear();
        self.predicate = None;
        self.pending = false;
    }

    pub(super) fn measuring(&self) -> bool {
        self.active.is_some()
    }

    fn packet(&mut self, word: u32, ended: u32, draws: u64) {
        let active = self.active.take();
        match (word, active) {
            (0..END, None) => {
                if self.results.len() <= word as usize {
                    self.results.resize(word as usize + 1, UNKNOWN);
                }
                self.results[word as usize] = UNKNOWN;
                self.active = Some((word, ended, draws));
            }
            (_, Some((id, first, before))) if word == END | id => {
                if ended == first + 1 && draws == before + 1 {
                    self.results[id as usize] = first;
                    self.pending = true;
                }
            }
            _ => self.results.clear(),
        }
    }

    fn lookup(&self, word: u32) -> Option<u32> {
        if self.measuring() || word & !(END - 1) != END {
            return None;
        }
        self.results
            .get((word - END) as usize)
            .copied()
            .filter(|&v| v != UNKNOWN)
    }
}

impl VulkanRenderer {
    pub(super) fn visibility_packet(&mut self, word: u32) {
        if self.context.device.conditional_rendering.is_none() {
            return;
        }
        self.close_query();
        self.visibility
            .packet(word, self.slot.queries_ended, self.draws);
    }

    pub(super) fn prepare_visibility(&mut self, word: u32) {
        self.visibility.references += 1;
        let Some(query) = self.visibility.lookup(word) else {
            return;
        };
        if query != READY {
            self.end_pass(PassEnd::Visibility);
            self.publish_visibility();
        }
        if self.visibility.lookup(word) == Some(READY) {
            self.visibility.predicate = Some(STRIDE * u64::from(word - END));
        }
    }

    /// The query pool belongs to this submission. Publish its completed results
    /// before rotating it, so a later submission can consume them on the same queue.
    pub(super) fn publish_visibility(&mut self) {
        let v = &mut self.visibility;
        // An open probe cannot span two query pools. Its ID is already unknown.
        v.active = None;
        if !v.pending {
            return;
        }
        v.pending = false;
        if v.buffer.is_none() {
            let usage = vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
            v.buffer = self
                .context
                .buffer(STRIDE * u64::from(END), usage, false)
                .ok();
        }
        let Some(buffer) = v.buffer.as_ref().map(|b| b.buffer) else {
            v.reset();
            return;
        };
        let device = self.context.vk();
        if v.compute.is_none() {
            v.compute = BufferCompute::new(device, vk::PipelineCache::null(), SHADER, PUSH_BYTES);
        }
        let Some(binding) = v.compute.as_mut().and_then(|c| c.binding(device, buffer)) else {
            v.reset();
            return;
        };
        let copies = v.take_copies();
        if copies.is_empty() {
            return;
        }
        v.batches += 1;
        let pool = self.slot.query_pool;
        self.rec.preserve_graphics(move |device, command| {
            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
            let read = S::CONDITIONAL_RENDERING_EXT;
            let transfer = S::ALL_TRANSFER;
            let compute = S::COMPUTE_SHADER;
            // Each ID can be reused by the next band, including across submissions.
            dependency(
                device,
                command,
                read | compute | transfer,
                A::SHADER_WRITE | A::TRANSFER_WRITE,
                transfer,
                A::TRANSFER_WRITE,
            );
            for &(id, first, count) in &copies {
                // SAFETY: the queries ended before this copy, outside rendering.
                // Each ID has space for both 32-bit words. No poll or WAIT.
                unsafe {
                    device.cmd_copy_query_pool_results(
                        command,
                        pool,
                        first,
                        count,
                        buffer,
                        STRIDE * u64::from(id),
                        STRIDE,
                        vk::QueryResultFlags::WITH_AVAILABILITY,
                    );
                }
            }
            dependency(
                device,
                command,
                transfer,
                A::TRANSFER_WRITE,
                compute,
                A::SHADER_READ | A::SHADER_WRITE,
            );
            convert(device, command, &binding, &copies);
            dependency(
                device,
                command,
                compute,
                A::SHADER_WRITE,
                read,
                A::CONDITIONAL_RENDERING_READ_EXT,
            );
        });
    }
}

fn dependency(
    device: &ash::Device,
    command: vk::CommandBuffer,
    src: vk::PipelineStageFlags2,
    writes: vk::AccessFlags2,
    dst: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
) {
    let barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(writes)
        .dst_stage_mask(dst)
        .dst_access_mask(access)];
    // SAFETY: outside rendering, ordered on the graphics queue.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&barriers),
        );
    }
}

fn convert(
    device: &ash::Device,
    command: vk::CommandBuffer,
    binding: &Binding,
    copies: &[(u32, u32, u32)],
) {
    // SAFETY: the pipeline and buffer live until device idle. The ranges are
    // disjoint; skip gaps to preserve predicates published by earlier batches.
    unsafe {
        let layout = binding.bind(device, command);
        for &(id, _, count) in copies {
            let mut range = [0; PUSH_BYTES as usize];
            range[..4].copy_from_slice(&id.to_ne_bytes());
            range[4..].copy_from_slice(&count.to_ne_bytes());
            device.cmd_push_constants(command, layout, vk::ShaderStageFlags::COMPUTE, 0, &range);
            device.cmd_dispatch(command, count.div_ceil(GROUP), 1, 1);
        }
    }
}

impl Visibility {
    /// Combine consecutive IDs only when their pool indices are consecutive too.
    fn take_copies(&mut self) -> Vec<(u32, u32, u32)> {
        let mut copies = Vec::new();
        for (index, query) in self.results.iter_mut().enumerate() {
            if *query >= READY {
                continue;
            }
            let id = index as u32;
            match copies.last_mut() {
                Some((start, first, count))
                    if *start + *count == id && *first + *count == *query =>
                {
                    *count += 1
                }
                _ => copies.push((id, *query, 1)),
            }
            *query = READY;
        }
        copies
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an available headless Vulkan device with compute"]
    fn only_a_ready_zero_can_hide_geometry() {
        let context = Context::new().unwrap();
        let device = context.vk();
        let mut compute =
            BufferCompute::new(device, vk::PipelineCache::null(), SHADER, PUSH_BYTES).unwrap();
        let buffer = context
            .buffer(
                STRIDE * u64::from(END),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                true,
            )
            .unwrap();
        let binding = compute.binding(device, buffer.buffer).unwrap();
        let mut pairs = [[42u32, 1]; END as usize];
        pairs[1] = [0, 0];
        pairs[2] = [u32::MAX, 0];
        pairs[3] = [0, 1];
        pairs[4] = [93, 2];
        pairs[255] = [0, u32::MAX];
        let ptr = buffer.mapped.unwrap().cast::<[u32; 2]>();
        // SAFETY: unused aligned coherent buffer, exactly one pair per ID.
        unsafe { ptr.copy_from_nonoverlapping(pairs.as_ptr(), pairs.len()) };
        context
            .submit_and_wait(|device, command| {
                convert(device, command, &binding, &[(1, 0, 65), (255, 0, 1)]);
                dependency(
                    device,
                    command,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::HOST_READ,
                );
            })
            .unwrap();
        // SAFETY: submission complete, mapped and coherent until destruction.
        let actual = unsafe { ptr.cast::<[[u32; 2]; END as usize]>().read() };
        compute.destroy(device);
        context.destroy_buffer(&buffer);
        for id in (1..=65).chain([255]) {
            let [samples, available] = pairs[id];
            pairs[id][0] = u32::from(available == 0 || samples != 0);
        }
        assert_eq!(actual, pairs);
    }

    #[test]
    fn visibility_reuse_starts_a_new_band_and_never_crosses_frames() {
        let mut v = Visibility::default();
        v.packet(0, 0, 50);
        v.packet(END, 1, 51);
        assert_eq!(v.lookup(END), Some(0));
        assert_eq!(v.lookup(0), None);
        assert_eq!(v.lookup(END | 1), None);
        v.packet(0, 9, 80);
        assert_eq!(v.lookup(END), None);
        v.packet(END, 10, 81);
        assert_eq!(v.lookup(END), Some(9));
        v.reset();
        assert_eq!(v.lookup(END), None);
    }

    #[test]
    fn visibility_batches_only_adjacent_ids_and_pool_entries() {
        let mut v = Visibility::default();
        for (id, q) in [(0, 3), (1, 4), (3, 5), (4, 9)] {
            v.packet(id, q, 10);
            v.packet(END | id, q + 1, 11);
        }
        assert_eq!(v.take_copies(), [(0, 3, 2), (3, 5, 1), (4, 9, 1)]);
        assert_eq!(v.lookup(END), Some(READY));
        assert_eq!(v.lookup(END | 2), None);
        assert!(v.take_copies().is_empty());
    }

    #[test]
    fn visibility_requires_one_draw_one_query_and_matching_id() {
        for (end, queries, draws) in [(257, 1, 1), (256, 0, 0), (256, 2, 1), (256, 1, 2)] {
            let mut v = Visibility::default();
            v.packet(0, 0, 0);
            v.packet(end, queries, draws);
            assert_eq!(v.lookup(END), None);
        }
    }
}
