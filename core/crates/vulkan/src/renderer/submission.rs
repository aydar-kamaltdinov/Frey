// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Renderer submission lifecycle. The FIFO owns recorded work before the recorder sees its
//! fence. Retirement reads completed work while the fence is still signaled. Only successful
//! retirement moves resources to the spare lists for asynchronous reset and reuse.

use ash::vk;
use frey_gpu::renderer::Renderer;

use super::{display::Readback, PassEnd, VulkanRenderer, Writeback};
use crate::context::{Buffer, Context, Image};
use crate::submission_slot::{Slot, SAMPLE_QUERIES};

/// Host delays at each boundary. Queue ownership is needed by some
/// synchronous callers even after the last fence has signalled.
#[derive(Default)]
pub(super) struct WaitTimes {
    pub(super) submit_ns: u64,
    pub(super) fence_ns: u64,
    pub(super) sync_ns: u64,
    pub(super) syncs: u64,
}

impl WaitTimes {
    pub(super) fn retire_ns(&self) -> u64 {
        self.submit_ns + self.fence_ns
    }
}

/// Check for recording failures between fence wait slices.
const FENCE_WAIT_SLICE_NANOS: u64 = 500_000_000;

/// Total slot budget, including the slot currently recording. Seven outstanding submissions
/// cover a heavy frame without waiting for a slot mid-frame.
pub(super) const SUBMISSION_SLOTS: usize = 8;

/// Transfer buffers kept for reuse at most
const BUFFER_POOL_LIMIT: usize = 512;
/// Most bytes the spare transfer buffers keep allocated
const BUFFER_POOL_BYTES: u64 = 256 << 20;
/// A submitted command buffer and what it holds until its fence signals
pub(super) struct Flight {
    fence: vk::Fence,
    /// A successful submit includes the early buffer iff early commands were
    /// queued, including any recorded by commit_dma_uploads just before submit.
    pub(super) has_early_commands: bool,
    pub(super) slot: Slot,
    garbage: Garbage,
    pub(super) writebacks: Vec<Writeback>,
    /// A CPU access needs this submission. Speculative copies never set it.
    pub(super) readback_requested: bool,
    /// The front buffer copied into `slot.present`.
    presenting: Option<Readback>,
    /// The submission's number (`VulkanRenderer::submissions` when it was made)
    pub(super) number: u64,
}

#[derive(Default)]
pub(super) struct Garbage {
    pub(super) images: Vec<Image>,
    pub(super) pipelines: Vec<vk::Pipeline>,
    /// Additional views of the discarded images, used for attachment writes.
    pub(super) attachment_views: Vec<vk::ImageView>,
    pub(super) buffers: Vec<Buffer>,
    pub(super) descriptor_pools: Vec<vk::DescriptorPool>,
}

impl Garbage {
    fn destroy_images_and_pipelines(&mut self, context: &Context) {
        for pipeline in self.pipelines.drain(..) {
            // SAFETY: every draw retaining this replaced pipeline has retired.
            unsafe { context.vk().destroy_pipeline(pipeline, None) };
        }
        for view in self.attachment_views.drain(..) {
            // SAFETY: the GPU no longer uses the image or its views.
            unsafe { context.vk().destroy_image_view(view, None) };
        }
        for image in self.images.drain(..) {
            context.destroy_image(&image);
        }
    }

    /// The renderer is no longer recording and all queue work has ended.
    fn destroy(mut self, context: &Context) {
        for pool in self.descriptor_pools.drain(..) {
            // SAFETY: the renderer stopped using all descriptor sets in this pool.
            unsafe { context.vk().destroy_descriptor_pool(pool, None) };
        }
        self.destroy_images_and_pipelines(context);
        for buffer in self.buffers {
            context.destroy_buffer(&buffer);
        }
    }
}

impl VulkanRenderer {
    /// Records the start of a freshly prepared slot.
    pub(super) fn begin(&mut self) {
        // The slot's command buffer, initial (new, or its pool reset at retire): recorded on
        // the recording thread
        self.rec
            .begin(self.slot.command, self.slot.early, self.slot.gpu_timing);
        let (query_pool, fail_pool) = (self.slot.query_pool, self.slot.fail_pool);
        // Only the queries the slot's previous recording used: the others are still reset.
        // Resetting the whole pools every submission (2 x 4096 queries) cost the recording
        // thread ~40 % more per draw (run 0.0.115-86ae046 against 91ed3b2)
        let (queries, fails) = if self.slot.queries_fresh {
            (SAMPLE_QUERIES, SAMPLE_QUERIES)
        } else {
            (self.slot.queries_ended, self.slot.fails_ended)
        };
        self.slot.queries_fresh = false;
        self.rec.commands(move |device, command| {
            // SAFETY: the queries of this recording's slot, whose last use retired
            unsafe {
                if queries > 0 {
                    device.cmd_reset_query_pool(command, query_pool, 0, queries);
                }
                if fails > 0 {
                    device.cmd_reset_query_pool(command, fail_pool, 0, fails);
                }
            }
        });
        if let Some(pool) = self.slot.pass_marks.restart() {
            // SAFETY: the marks of this recording's slot, whose last use retired
            self.rec.commands(move |device, command| unsafe {
                device.cmd_reset_query_pool(command, pool, 0, crate::pass_timing::MARK_CAPACITY)
            });
            self.mark(|| crate::pass_timing::BETWEEN_PASSES.into());
        }
        self.slot.queries_ended = 0;
        self.slot.fails_ended = 0;
        self.slot.fail_scales.clear();
        self.slot.sample_events.clear();
        self.slot.query_scales.clear();
    }

    /// Submits the recorded work with a fence and opens a new command buffer on free
    /// resources so the GPU executes while the next submission is recorded. When all slots
    /// are busy, wait for the oldest to make room for the next recording.
    #[track_caller]
    pub(super) fn flush(&mut self) -> Result<(), String> {
        if let Some(error) = self.rec.error() {
            return Err(error);
        }
        self.flush_clears(None)?;
        self.flush_depth_clears(None)?;
        self.end_pass(PassEnd::Submission);
        self.publish_visibility();
        *self
            .flush_sites
            .entry(std::panic::Location::caller().line())
            .or_default() += 1;

        // Keep the recording slot and its commands intact until everything needed for
        // rotation is ready. At capacity, retire the oldest submission to make space.
        while self.spare_slots.is_empty()
            && self.in_flight.len() + 1 >= SUBMISSION_SLOTS
            && !self.in_flight.is_empty()
        {
            self.retire_oldest()?;
        }
        // Below capacity with no spare slot: a new one
        if self.spare_slots.is_empty() {
            self.spare_slots
                .push(Slot::new(&self.context, self.gpu_timing.enabled())?);
        }
        let next = self.spare_slots.last_mut().expect("slot available");
        let device = self.context.vk();
        crate::stall::gpu_waits(crate::stall::Wait::PoolReset, next.reset_ticket);
        let reset = self.pool_resetter.wait(next.reset_ticket);
        crate::stall::gpu_done();
        reset?;
        let fence = match self.spare_fences.last().copied() {
            Some(fence) => {
                // SAFETY: a spare fence belongs to a retired submission.
                unsafe { device.reset_fences(&[fence]) }.map_err(|error| error.to_string())?;
                fence
            }
            // SAFETY: object creation with a valid info.
            None => {
                let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                    .map_err(|error| error.to_string())?;
                self.spare_fences.push(fence);
                fence
            }
        };
        if let Some(reason) = next
            .descriptors
            .start_recording(device, self.view_generation)
            .map_err(|error| error.to_string())?
        {
            self.sets_forgotten[reason as usize] += 1;
        }

        self.mark(|| "submission end".into());
        let timing = self.slot.gpu_timing;
        // SAFETY: the recording's timestamp query, written after its passes ended.
        self.rec
            .commands(move |device, command| unsafe { timing.end(device, command) });
        let next = self.spare_slots.pop().expect("prepared slot");
        self.spare_fences.pop();
        let number = self.submissions;
        // No more fallible preparation or guest memory accesses before submit.
        self.last_guest_write = self.work_recorded();
        self.last_export = self.exports_recorded();
        self.commit_dma_uploads(number, fence);
        self.in_flight.push_back(Flight {
            fence,
            has_early_commands: self.rec.has_early_commands(),
            slot: std::mem::replace(&mut self.slot, next),
            garbage: std::mem::take(&mut self.garbage),
            writebacks: std::mem::take(&mut self.writebacks_recorded),
            readback_requested: false,
            presenting: self.presenting.take(),
            number,
        });
        self.submissions += 1;
        self.volatile_copies.clear();
        self.texture_flushes.forget();
        self.sampled_views_in_submission.clear();
        self.written_views_in_submission.clear();
        self.draws_at_submit = self.draws;
        self.rec.submit(fence, number);
        self.begin();
        self.rec.error().map_or(Ok(()), Err)
    }

    fn commit_dma_uploads(&mut self, number: u64, fence: vk::Fence) {
        if self.slot.dma_uploads.is_empty() {
            return;
        }
        let wait = self
            .rec
            .dma_wait(self.context.device.clone(), number, fence);
        for upload in self.slot.dma_uploads.drain(..) {
            use frey_gpu::bus::DmaSource;
            let direct = match upload.read.commit(wait.clone()) {
                DmaSource::Snapshot(bytes) => {
                    self.dma_snapshots += 1;
                    self.slot.upload.write(upload.offset, &bytes);
                    false
                }
                DmaSource::Direct(guard) => {
                    self.dma_direct += 1;
                    self.slot.dma_reads.push(guard);
                    true
                }
            };
            (upload.record)(&mut self.rec, direct);
        }
    }

    /// An image no longer used: destroyed once the submissions recorded so far are done.
    /// Counted by caller line (report): each destruction makes slots forget their sets
    #[track_caller]
    pub(super) fn discard_image(&mut self, image: Image) {
        let views = self.drop_channel_views(image.image);
        self.garbage.attachment_views.extend(views);
        *self
            .discard_sites
            .entry(std::panic::Location::caller().line())
            .or_default() += 1;
        self.garbage.images.push(image);
    }

    /// Only the oldest submission can retire next. The recorder's wait
    /// checks queue submission before touching the Vulkan fence. Retirement
    /// cancels or joins the wait before this handle can be reused.
    pub(super) fn watch_front_submission(&mut self) -> bool {
        let Some(front) = self.in_flight.front() else {
            return false;
        };
        if self.rec.failed() {
            return false;
        }
        self.result_wake.arm(|| {
            self.rec
                .dma_wait(self.context.device.clone(), front.number, front.fence)
        })
    }

    /// Waits for a submission and releases what it held: its resources become spare, its
    /// write-backs ready, its front buffer copy the shown frame.
    pub(super) fn retire_oldest(&mut self) -> Result<(), String> {
        let flight = self.in_flight.front().expect("submission to retire");
        let device = self.context.vk();
        let retire_wait = std::time::Instant::now();
        // A wait on an unsubmitted fence slept to its timeout on Adreno while the
        // recording thread waited for pipelines. Measure the two waits separately.
        self.rec.wait_submitted(flight.number)?;
        let fence_wait = std::time::Instant::now();
        // Waited for in slices: a recorder failure ends the wait with its error.
        crate::stall::gpu_waits(crate::stall::Wait::Fence, flight.number);
        loop {
            // SAFETY: our fence; it signals after the recording thread submitted it
            let result =
                unsafe { device.wait_for_fences(&[flight.fence], true, FENCE_WAIT_SLICE_NANOS) };
            match self.rec.fence_result(flight.number, result) {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) => {
                    if let Some(error) = self.rec.error() {
                        crate::stall::gpu_done();
                        return Err(error);
                    }
                }
                Err(error) => {
                    crate::stall::gpu_done();
                    return Err(error.to_string());
                }
            }
        }
        crate::stall::gpu_done();
        let fence_wait_ns = fence_wait.elapsed().as_nanos() as u64;
        let submit_ns = fence_wait.duration_since(retire_wait).as_nanos() as u64;
        let waited = submit_ns + fence_wait_ns;
        self.fence_wait_nanos += fence_wait_ns;
        let times = self.wait_by_reason.entry(self.wait_reason).or_default();
        times.submit_ns += submit_ns;
        times.fence_ns += fence_wait_ns;
        self.retire_wait_nanos.0 += waited;
        self.retire_wait_nanos.1 = self.retire_wait_nanos.1.max(waited);
        crate::recorder::journal_if_long(fence_wait_ns, || {
            format!(
                "GPU thread waited for the fence of submission {}",
                flight.number
            )
        });
        // Keep ownership in the FIFO while readback or allocation can fail. The fence
        // stays signaled, so retrying retirement does not wait for another submission.
        let samples = if flight.slot.queries_ended > 0 || !flight.slot.sample_events.is_empty() {
            let extra = env_once!("FREY_SAMPLE_SCALE")
                .and_then(|value| value.parse().ok())
                .unwrap_or(1);
            Some(flight.slot.read_samples(device, extra)?)
        } else {
            None
        };
        let new_pool = if !flight.garbage.images.is_empty() && !self.texture_sets.is_empty() {
            Some(Self::make_texture_set_pool(device)?)
        } else {
            None
        };
        let mut flight = self.in_flight.pop_front().expect("completed submission");
        self.retired += 1;
        // Its acquire semaphore (if it presented) is free again on the recording thread.
        self.rec.retired(flight.number);
        // SAFETY: the slot's existing fence completed above; no extra wait is introduced.
        unsafe {
            flight.slot.gpu_timing.collect(
                &self.context.device,
                flight.has_early_commands,
                &mut self.gpu_timing,
                flight.number,
            )
        };
        flight
            .slot
            .pass_marks
            .collect(&self.context.device, &mut self.pass_totals);
        flight.slot.dma_reads.clear();
        self.result_wake.release();
        self.spare_fences.push(flight.fence);
        // Each offset belongs to this slot. Copy the completed bytes before its upload
        // buffer returns to the reusable pool.
        let count = self
            .exports_pending
            .partition_point(|record| record.submission <= flight.number);
        for record in self.exports_pending.drain(..count) {
            debug_assert_eq!(record.submission, flight.number);
            self.exports_ready
                .push(record.copy_completed(|offset, bytes| {
                    // SAFETY: the slot's fence has signaled, and this region is still reserved.
                    unsafe { flight.slot.upload.read_completed(offset, bytes) }
                }));
        }
        if !flight.garbage.images.is_empty() {
            // Sets holding these views are dead. The slot being recorded made none with them
            // since they went to the garbage, but a new view may get a destroyed one's handle:
            // forget every cached set and retire the shared texture set pool once this
            // submission finishes.
            self.view_generation += 1;
            self.slot.descriptors.invalidate_views(self.view_generation);
            if let Some(new_pool) = new_pool {
                let old_pool = std::mem::replace(&mut self.texture_set_pool, new_pool);
                self.garbage.descriptor_pools.push(old_pool);
                self.texture_sets.clear();
            }
            self.texture_sets_generation = self.view_generation;
        }
        flight.garbage.destroy_images_and_pipelines(&self.context);
        for pool in flight.garbage.descriptor_pools {
            // SAFETY: this submission and all earlier submissions have retired on the GPU
            unsafe { self.context.vk().destroy_descriptor_pool(pool, None) };
        }
        for buffer in flight.garbage.buffers {
            if self.buffer_pool.len() < BUFFER_POOL_LIMIT
                && self.buffer_pool_bytes + buffer.size <= BUFFER_POOL_BYTES
                && buffer.mapped.is_some()
            {
                self.buffer_pool_bytes += buffer.size;
                self.buffer_pool.push(buffer);
            } else {
                self.context.destroy_buffer(&buffer);
            }
        }
        self.writebacks_ready.extend(flight.writebacks);
        let mut slot = flight.slot;
        // Events with no completed query before them still publish the unchanged count.
        if let Some((prefix, fail_prefix)) = samples {
            for (event, &(address, ended, failed)) in slot.sample_events.iter().enumerate() {
                let count = self.samples_total + prefix[ended as usize];
                let fail = self.fails_total + fail_prefix[failed as usize];
                self.sample_writes
                    .push((address, count as u32, fail as u32));
                // Debugging (env FREY_LOG_SAMPLES): each count and the samples since the
                // previous event
                if self.logging_samples() {
                    let since = prefix[ended as usize]
                        - if event > 0 {
                            prefix[slot.sample_events[event - 1].1 as usize]
                        } else {
                            0
                        };
                    eprintln!(
                        "sample count frame {} {address:08X} = {count} (+{since})",
                        self.frames
                    );
                }
            }
            self.samples_total += prefix[slot.queries_ended as usize];
            self.fails_total += fail_prefix[slot.fails_ended as usize];
        }
        // The command pool whole, its memory kept for the next recording
        // (`Slot::command_pool`); the descriptor pool only when its sets cannot be kept
        let descriptor_pool =
            slot.descriptors
                .retire(device, self.view_generation)
                .map(|(reason, pool)| {
                    self.sets_forgotten[reason as usize] += 1;
                    pool
                });
        slot.reset_ticket = self
            .pool_resetter
            .request(slot.command_pool, descriptor_pool);
        if let Some(readback) = flight.presenting {
            // The slot gets the previously shown buffer back for its next copy
            let buffer = slot.present.take().expect("copied");
            slot.present = self.shown.take().map(|(old, ..)| old);
            self.shown = Some((buffer, readback));
        }
        slot.upload.reset();
        self.spare_slots.push(slot);
        Ok(())
    }

    fn signaled(&self, flight: &Flight) -> Result<bool, String> {
        // A fence cannot be queried while the recorder is submitting it.
        if !self.rec.is_submitted(flight.number) {
            return Ok(false);
        }
        // SAFETY: the flight owns this submitted fence until retirement.
        let status = unsafe { self.context.vk().get_fence_status(flight.fence) };
        self.rec
            .fence_result(flight.number, status)
            .map_err(|error| error.to_string())
    }

    /// Whether the GPU finished every submission sent (the newest one's fence signaled)
    pub(super) fn gpu_idle(&self) -> bool {
        self.in_flight
            .back()
            .is_none_or(|flight| self.signaled(flight).unwrap_or(false))
    }

    /// Retires the submissions that finished already, oldest first, without waiting.
    pub(super) fn poll(&mut self) {
        // Opportunistic polling can retry a failed retirement. A guest waiting for
        // a specific ticket needs the error instead of polling that ticket forever.
        let _ = self.poll_ready();
    }

    pub(super) fn poll_ready(&mut self) -> Result<(), String> {
        while let Some(front) = self.in_flight.front() {
            if !self.signaled(front)? {
                break;
            }
            self.retire_oldest()?;
        }
        Ok(())
    }

    /// How many submissions, from the first, the GPU is done with
    pub(super) fn completed_submissions(&self) -> u64 {
        self.in_flight
            .front()
            .map_or(self.submissions, |oldest| oldest.number)
    }

    /// Waits until the first `count` submissions are done, sending the last if needed
    pub(super) fn finish_submissions(&mut self, count: u64) -> Result<(), String> {
        let before = std::mem::replace(&mut self.wait_reason, "the stream's own writes");
        let result = (|| {
            if count > self.submissions {
                self.flush()?;
            }
            while self.completed_submissions() < count {
                self.retire_oldest()?;
            }
            Ok(())
        })();
        self.wait_reason = before;
        result
    }

    /// Submits and waits for everything: for reading GPU results on the CPU now.
    pub(super) fn finish(&mut self) -> Result<(), String> {
        self.finish_for("other")
    }

    /// `finish`, its wait counted under `reason` in the report
    pub(super) fn finish_for(&mut self, reason: &'static str) -> Result<(), String> {
        let before = std::mem::replace(&mut self.wait_reason, reason);
        let result = (|| {
            self.flush()?;
            while !self.in_flight.is_empty() {
                self.retire_oldest()?;
            }
            // The recording thread idle too (its presents done): reads that follow may use
            // the queue themselves (debugging dumps)
            let start = std::time::Instant::now();
            let result = self.rec.sync();
            let times = self.wait_by_reason.entry(reason).or_default();
            times.sync_ns += start.elapsed().as_nanos() as u64;
            times.syncs += 1;
            result
        })();
        self.wait_reason = before;
        result
    }

    /// Releases recording, in-flight and spare submission resources after workers stopped.
    pub(super) fn destroy_submissions(&mut self) {
        self.result_wake.release();
        for flight in self.in_flight.drain(..) {
            flight.slot.destroy(&self.context);
            flight.garbage.destroy(&self.context);
            for writeback in flight.writebacks {
                if let Some(buffer) = writeback.staging {
                    self.context.destroy_buffer(&buffer);
                }
            }
            // SAFETY: the recorder and GPU are done with the submission.
            unsafe { self.context.vk().destroy_fence(flight.fence, None) };
        }
        for slot in self.spare_slots.drain(..) {
            slot.destroy(&self.context);
        }
        std::mem::take(&mut self.slot).destroy(&self.context);
        std::mem::take(&mut self.garbage).destroy(&self.context);
        for writeback in self
            .writebacks_recorded
            .drain(..)
            .chain(self.writebacks_ready.drain(..))
        {
            if let Some(buffer) = writeback.staging {
                self.context.destroy_buffer(&buffer);
            }
        }
        for fence in std::mem::take(&mut self.spare_fences) {
            // SAFETY: fences are idle and no other thread accesses them.
            unsafe { self.context.vk().destroy_fence(fence, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_completed_ticket_has_its_exports_in_memory() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = super::super::memexport::tests::Bus::default();
        let words = [
            0x4000_0000 | (0x1000 >> 2),
            0x4b00_0000,
            0x4b00_0000 | (super::super::FORMAT_32_32_32_32_FLOAT_EXPORT << 8),
            0,
            1,
            2,
            3,
            4,
        ];
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let offset = renderer.reserve(bytes.len() as u64).unwrap();
        renderer.slot.upload.write(offset, &bytes);
        let pending =
            super::super::memexport::Pending::unknown(renderer.submissions, offset, bytes.len());
        renderer.exports_pending.push(pending);

        let ticket = renderer.work_recorded();
        assert_eq!(ticket, renderer.submissions + 1);
        assert_eq!(renderer.exports_recorded(), ticket);
        assert!(renderer.complete_work(&mut bus) < ticket);
        assert!(bus.writes.is_empty());
        renderer.submit_work(ticket, false);
        assert_eq!(renderer.submissions, ticket, "an idle GPU gets the work");
        assert_eq!(renderer.work_recorded(), ticket);
        assert_eq!(renderer.exports_recorded(), ticket);
        renderer.finish_work(ticket);
        assert_eq!(renderer.exports_recorded(), ticket);
        assert!(renderer.complete_work(&mut bus) >= ticket);
        assert_eq!(bus.writes.len(), 1);

        renderer.sample_count(&mut bus, 0x2000);
        assert!(renderer.work_recorded() > ticket);
        assert_eq!(renderer.exports_recorded(), ticket);
        renderer.flush().unwrap();
        assert_eq!(renderer.exports_recorded(), ticket);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn export_retirement_publishes_records_from_multiple_slots_in_order() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = super::super::memexport::tests::Bus::default();
        let encode = |base: u32, value: u32| {
            let words = [
                0x4000_0000 | (base >> 2),
                0x4b00_0000,
                0x4b00_0000 | (super::super::FORMAT_32_32_32_32_FLOAT_EXPORT << 8),
                0,
                value,
                value,
                value,
                value,
            ];
            words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let record = |renderer: &mut VulkanRenderer, base, value| {
            let bytes = encode(base, value);
            let offset = renderer.reserve(bytes.len() as u64).unwrap();
            renderer.slot.upload.write(offset, &bytes);
            renderer
                .exports_pending
                .push(super::super::memexport::Pending::unknown(
                    renderer.submissions,
                    offset,
                    bytes.len(),
                ));
        };
        record(&mut renderer, 0x1000, 1);
        renderer.settle_exports(&mut bus).unwrap();
        assert_eq!(bus.writes, [(0x1000, [1u32.to_le_bytes(); 4].concat())]);

        // A ring-buffer switch introduces an address never used by earlier exports.
        // One producer has already been submitted, while the next is still recording.
        let first_upload = renderer.slot.upload.handle();
        record(&mut renderer, 0x4000, 2);
        renderer.flush().unwrap();
        record(&mut renderer, 0x4010, 3);
        assert_eq!(bus.writes.len(), 1);
        let submissions = renderer.submissions;
        renderer.send_exports_ahead().unwrap();
        assert_eq!(
            renderer.submissions, submissions,
            "the first export is already queued"
        );
        // Reuse the first slot and overwrite the same guest address before publication.
        renderer.retire_oldest().unwrap();
        renderer.flush().unwrap();
        assert_eq!(renderer.slot.upload.handle(), first_upload);
        record(&mut renderer, 0x4000, 4);
        assert_eq!(bus.writes.len(), 1);
        renderer.settle_exports(&mut bus).unwrap();
        assert!(renderer.exports_pending.is_empty());
        assert!(renderer.exports_ready.is_empty());
        let expected = [
            [2u32.to_le_bytes(); 4].concat(),
            [3u32.to_le_bytes(); 4].concat(),
        ]
        .concat();
        assert_eq!(bus.writes[1], (0x4000, expected));
        assert_eq!(bus.writes[2], (0x4000, [4u32.to_le_bytes(); 4].concat()));
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn submission_slots_rotate_after_reaching_capacity() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let batches = SUBMISSION_SLOTS + 2;
        for _ in 0..batches {
            renderer.flush().unwrap();
        }
        assert_eq!(renderer.in_flight.len(), SUBMISSION_SLOTS - 1);
        assert_eq!(renderer.retired, (batches - (SUBMISSION_SLOTS - 1)) as u64);
        renderer.finish().unwrap();
        assert_eq!(renderer.retired, renderer.submissions);
        assert!(renderer.in_flight.is_empty());
        assert_eq!(renderer.spare_slots.len(), SUBMISSION_SLOTS - 1);
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn recorder_failure_leaves_the_submission_owned_until_teardown() {
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let command = renderer.slot.command;
        renderer.rec.host(|| panic!("injected recorder failure"));
        let _ = renderer.flush();

        assert_eq!(
            renderer.retire_oldest().unwrap_err(),
            "recorder thread panicked"
        );
        assert_eq!(renderer.retired, 0);
        assert_eq!(renderer.in_flight.len(), 1);
        assert_eq!(renderer.in_flight[0].slot.command, command);
        assert_ne!(renderer.slot.command, command);
        assert_eq!(renderer.flush().unwrap_err(), "recorder thread panicked");
        assert_eq!(renderer.in_flight.len(), 1);
    }
}
