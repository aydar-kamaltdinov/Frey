// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Resources reused together across submissions. A recording or in-flight slot cannot be
//! reset or destroyed while the recorder, queue, or pool reset thread still uses it.

use ash::vk;

use crate::context::{Buffer, Context};
use crate::slot_descriptors::SlotDescriptors;
use crate::upload::UploadBuffer;

/// Occlusion queries per submission (ZPASS_DONE events and depth-fail queries between them;
/// 4096 = 32 KiB/pool, preventing mid-pass flushes on occlusion-heavy frames like Fable II)
pub(crate) const SAMPLE_QUERIES: u32 = 4096;

/// What a submission needs while it is recorded and executed; reused once it finished
#[derive(Default)]
pub(crate) struct Slot {
    pub(crate) upload: UploadBuffer,
    pub(crate) dma_uploads: Vec<DmaUpload>,
    pub(crate) dma_reads: Vec<Box<dyn Send>>,
    /// Its own command pool and command buffer, reset as a whole when the slot is reused:
    /// Adreno's driver keeps a pool's memory over vkResetCommandPool, while freeing, or
    /// resetting single command buffers, unmaps it (and vkCmdCopyImage maps it again)
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command: vk::CommandBuffer,
    /// Submitted before `command`: new textures' uploads, recorded without ending the open
    /// pass (`Recorder::early_commands`)
    pub(crate) early: vk::CommandBuffer,
    pub(crate) descriptors: SlotDescriptors,
    /// The reset of the pools to wait for before this slot records again.
    pub(crate) reset_ticket: u64,
    /// Host-visible copy of the front buffer when the submission ends a frame
    pub(crate) present: Option<Buffer>,
    /// Occlusion queries of ZPASS_DONE events (`sample_count`): one between each two events,
    /// how many ended in this recording, whether one is open, and the events with the number
    /// of queries ended before each (address, ended)
    pub(crate) query_pool: vk::QueryPool,
    /// Samples failing the depth test (`measure_depth_fails`): one query per measured draw,
    /// how many ended in this recording
    pub(crate) fail_pool: vk::QueryPool,
    pub(crate) fails_ended: u32,
    /// Each depth-fail query's samples per pixel on the console (as `query_scales`)
    pub(crate) fail_scales: Vec<u32>,
    /// The pools were never reset (a new slot): the next recording resets them whole; later
    /// ones reset only the queries the previous recording used (`begin`)
    pub(crate) queries_fresh: bool,
    /// Two device timestamps, read only when this slot's existing fence signals.
    pub(crate) gpu_timing: crate::gpu_timing::Submission,
    /// Device time per pass (FREY_PASS_TIMING)
    pub(crate) pass_marks: crate::pass_timing::SlotMarks,
    pub(crate) queries_ended: u32,
    /// Guest samples per host sample in the active query, if one is recording.
    pub(crate) open_query_scale: Option<u32>,
    /// Sample count events: (address, samples-passed queries ended, depth-fail queries ended).
    pub(crate) sample_events: Vec<(u32, u32, u32)>,
    /// Guest samples per host sample in each ended query.
    pub(crate) query_scales: Vec<u32>,
}

impl Slot {
    pub(crate) fn new(context: &Context, gpu_timing_enabled: bool) -> Result<Self, String> {
        let mut slot = Self {
            queries_fresh: true,
            ..Self::default()
        };
        if let Err(error) = slot.allocate(context) {
            slot.destroy(context);
            return Err(error);
        }
        slot.gpu_timing = crate::gpu_timing::Submission::new(&context.device, gpu_timing_enabled);
        slot.pass_marks = crate::pass_timing::SlotMarks::new(
            &context.device,
            crate::pass_timing::enabled_from_env(),
        );
        Ok(slot)
    }

    fn allocate(&mut self, context: &Context) -> Result<(), String> {
        let device = context.vk();
        self.descriptors = SlotDescriptors::new(device)?;
        self.upload = UploadBuffer::new(context)?;
        let queries = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::OCCLUSION)
            .query_count(SAMPLE_QUERIES);
        // SAFETY: object creation with valid infos. Each handle is owned as soon as it is made.
        unsafe {
            self.query_pool = device
                .create_query_pool(&queries, None)
                .map_err(|e| e.to_string())?;
            self.fail_pool = device
                .create_query_pool(&queries, None)
                .map_err(|e| e.to_string())?;
            self.command_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(context.device.queue_family),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let commands = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(2),
                )
                .map_err(|e| e.to_string())?;
            self.command = commands[0];
            self.early = commands[1];
        }
        Ok(())
    }

    /// Reads both completed occlusion pools as cumulative guest sample counts.
    pub(crate) fn read_samples(
        &self,
        device: &ash::Device,
        scale: u64,
    ) -> Result<(Vec<u64>, Vec<u64>), String> {
        Ok((
            query_prefix(
                device,
                self.query_pool,
                self.queries_ended,
                &self.query_scales,
                scale,
            )?,
            query_prefix(
                device,
                self.fail_pool,
                self.fails_ended,
                &self.fail_scales,
                scale,
            )?,
        ))
    }

    /// Also used to unwind construction. Vulkan accepts null handles for these destroy calls.
    pub(crate) fn destroy(self, context: &Context) {
        let device = context.vk();
        // SAFETY: the slot is unused or its recording, submission, and resets have stopped.
        unsafe {
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_query_pool(self.query_pool, None);
            device.destroy_query_pool(self.fail_pool, None);
            self.gpu_timing.destroy(device);
            self.pass_marks.destroy(device);
        }
        self.descriptors.destroy(device);
        self.upload.destroy(context);
        if let Some(present) = &self.present {
            context.destroy_buffer(present);
        }
    }
}

fn query_prefix(
    device: &ash::Device,
    pool: vk::QueryPool,
    count: u32,
    scales: &[u32],
    extra: u64,
) -> Result<Vec<u64>, String> {
    let mut prefix = vec![0; count as usize + 1];
    if count > 0 {
        // SAFETY: the submission's signaled fence covers both occlusion pools.
        unsafe {
            device.get_query_pool_results(pool, 0, &mut prefix[1..], vk::QueryResultFlags::TYPE_64)
        }
        .map_err(|error| error.to_string())?;
    }
    let mut total = 0;
    for (index, result) in prefix[1..].iter_mut().enumerate() {
        let scale = u64::from(scales.get(index).copied().unwrap_or(1)) * extra;
        total += *result * scale;
        *result = total;
    }
    Ok(prefix)
}

/// An early image upload whose source is chosen only at submission.
pub(crate) struct DmaUpload {
    pub read: Box<dyn frey_gpu::bus::PendingRead>,
    pub offset: u64,
    pub record: Box<dyn FnOnce(&mut crate::recorder::Recorder, bool) + Send>,
}
