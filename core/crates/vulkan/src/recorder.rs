// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Vulkan command recording, submission and presentation on a thread of their own
//! (`frey-record`), beside the GPU thread that interprets the title's command stream.
//!
//! The GPU thread prepares each draw (shaders, textures, constants, descriptor sets) and hands
//! the Vulkan side of it over as an operation; this thread calls the driver: rendering passes,
//! draws, copies, barriers, the submission and the present. The driver's CPU work (Adreno
//! allocates and zeroes a block for every rendering pass) was 40 % of the GPU thread in Forza
//! Horizon 2's level, work the interpretation of the next draws need not wait for.
//!
//! Handing over: operations collect in a batch on the GPU thread and go through a channel
//! (`std::sync::mpsc`: a lock-free queue; a receiver with nothing to do sleeps until a batch
//! arrives, no polling). Batches end at pass boundaries and submissions. A pass closed
//! for a resolve can stay with the following transfers while the batch has room.
//! Each hand-over can wake this thread. Handing over by time
//! made a batch of every few draws and cost the GPU thread more than it saved. Emptied
//! batches come back through a second channel for reuse (no allocation per batch).
//!
//! Invariants:
//! - This thread alone records command buffers, submits and presents (the queue and the
//!   swapchain need external synchronization); it records in the order operations were made.
//! - Everything an operation names stays alive until the submission it went into retired:
//!   the GPU thread destroys objects only after a submission's fence, which signals only
//!   after this thread submitted it (waiting on that fence is the only wait it needs).
//! - The GPU thread hands a batch over before it waits for anything this thread produces
//!   (a fence, `sync`), so this thread is never waited for on work it has not received.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use ash::vk;

use crate::context::{image_barrier, layers};
use crate::device::Device;
use crate::present::{Pending, Presenter, WindowRef};
use crate::texture_descriptors::DrawTextures;

/// Initial allocation in operations. An individual pass can grow beyond it.
const BATCH_CAPACITY: usize = 256;

/// Upper bounds of the present-gap buckets (milliseconds); the last bucket is beyond them
const GAP_BUCKETS_MS: [f64; 8] = [20.0, 34.0, 40.0, 45.0, 50.0, 70.0, 100.0, 200.0];
/// Longest present gaps kept for the report
const LONGEST_GAPS: usize = 12;

/// Commands recorded into the command buffer being recorded
pub(crate) type Commands = Box<dyn FnOnce(&ash::Device, vk::CommandBuffer) + Send>;

/// A draw inside the open rendering pass, with all the state it needs; this thread binds only
/// what changed since the last draw
#[derive(Clone)]
pub(crate) struct DrawOp {
    pub predicate: Option<(vk::Buffer, u64)>,
    /// Made, or being made on the pipeline threads: waited for here (`pipeline_pool`). A draw
    /// is never left out while its pipeline compiles: frames stay complete (a left-out draw
    /// was not issued again and left black tiles in outputs used later)
    pub pipeline: crate::pipeline_pool::PipelineRef,
    pub layout: vk::PipelineLayout,
    /// Set 0 (constants, vertices) with dynamic offsets for binding 0 (vertex) and binding 5 (pixel)
    pub buffers: (vk::DescriptorSet, u32, u32),
    /// Set `textures_index` (textures): a made set, or the views pushed at the draw
    pub textures: DrawTextures,
    pub textures_index: u32,
    pub push: [u8; PUSH_BYTES],
    pub viewport: vk::Viewport,
    pub scissor: vk::Rect2D,
    /// Front and back stencil register values: reference, compare and write masks
    pub stencil: [u32; 2],
    /// Slope-scaled depth bias from PA_SU_POLY_OFFSET_FRONT/BACK_SCALE (constant offset is
    /// applied in depth units in the vertex shader)
    pub depth_bias_slope: f32,
    /// The constant of the CONSTANT_* blend factors (RB_BLEND_RED..ALPHA)
    pub blend_constants: [f32; 4],
    /// Culling, depth, stencil and topology set at the draw (`dynamic_state`; None: kept in
    /// the pipeline)
    pub raster: Option<crate::dynamic_state::Raster>,
    /// Transform feedback of the draw's positions for the screen extents (`extents`)
    pub capture: Option<crate::extents::CaptureOp>,
    /// Color blend enable, equations, and write mask set dynamically via
    /// VK_EXT_extended_dynamic_state3 (None: kept in the pipeline)
    pub blend: Option<crate::dynamic_state::Blend>,
    /// `alphaToCoverageEnable` set dynamically via VK_EXT_extended_dynamic_state3
    pub alpha_to_coverage: Option<bool>,
    /// `depthClampEnable` set dynamically via VK_EXT_extended_dynamic_state3
    pub depth_clamp: Option<bool>,
    /// The pipeline has colour attachment formats. One without any (a depth-only pass) may
    /// overwrite the colour blend state, blend constants included, though it was made with
    /// them dynamic: Turnip bakes an empty blend state into such a pipeline (tu_pipeline.cc,
    /// "If there are no color attachments"), so the next draw sets them again
    pub has_colour: bool,
    /// Indexed draw buffer and its Vulkan format. First index is measured in elements.
    pub index_buffer: vk::Buffer,
    pub index_type: vk::IndexType,
    pub indices: IndexedDraw,
}

/// The indices one draw reads from its bound index buffer
#[derive(Clone, Copy)]
pub(crate) struct IndexedDraw {
    pub first: u32,
    pub count: u32,
    pub vertex_offset: i32,
}

impl IndexedDraw {
    /// The caller has bound the matching index buffer and the draw's graphics state.
    pub(crate) unsafe fn emit(self, device: &ash::Device, command: vk::CommandBuffer) {
        unsafe {
            device.cmd_draw_indexed(command, self.count, 1, self.first, self.vertex_offset, 0)
        };
    }
}

/// Bytes of a draw's push constants
pub(crate) const PUSH_BYTES: usize = crate::interpreter::PUSH_BYTES as usize;

/// The front buffer blitted into the next swapchain image (`Presenter`), presented after the
/// submission it is recorded into
pub(crate) struct PresentOp {
    pub frame: u64,
    /// In TRANSFER_SRC_OPTIMAL
    pub source: vk::Image,
    pub width: u32,
    pub height: u32,
    /// The swapchain's size when it must be made again and the surface names none
    pub fallback: vk::Extent2D,
}

struct PendingPresent {
    image: Pending,
    frame: u64,
}

/// What recorded commands leave of the bound graphics state (`Bound`)
enum Leave {
    /// Anything may have changed: the next draw binds all of it again
    Unknown,
    /// Nothing changed
    Kept,
    /// vkCmdClearAttachments ran: it keeps the state by the specification, but MoltenVK (1.4.2)
    /// puts its own vertices in place of descriptor set 0 and does not bind the set again. Draws
    /// after it read wrong buffers (NHL Legacy Edition's line-up screen was black)
    KeptByClears,
}

enum Op {
    /// Recording of `command` begins (its pool was reset); `early` goes before it in the
    /// same submission (`Recorder::early_commands`)
    Begin(
        vk::CommandBuffer,
        vk::CommandBuffer,
        crate::gpu_timing::Submission,
    ),
    Commands {
        commands: Commands,
        leave: Leave,
    },
    /// Commands for the early command buffer, submitted before the main one
    Early(Commands),
    Draw(DrawOp),
    /// The command buffer ends and is submitted with `fence`; `number` is the submission's
    Submit {
        fence: vk::Fence,
        number: u64,
    },
    Present(PresentOp),
    /// The host's window changed (`present::changed_window`)
    Window {
        changes: u64,
        window: Option<WindowRef>,
    },
    /// Host work in order with the commands (RenderDoc's capture brackets)
    Host(Box<dyn FnOnce() + Send>),
    /// Answered once everything before it was done
    Sync(Sender<()>),
}

#[derive(Default)]
struct Submitted {
    /// Submissions with lower numbers are on the queue.
    next: u64,
    /// The recorder has stopped submitting. A device error alone cannot release
    /// a DMA guard while the recording thread is still inside a submit call.
    stopped: bool,
}

#[derive(Default)]
struct Failure {
    reason: Option<String>,
    handler: Option<frey_gpu::renderer::FailureHandler>,
}

/// What both threads see
#[derive(Default)]
struct Shared {
    /// Submissions the GPU thread retired (their fences waited for): numbers below it are done
    retired: AtomicU64,
    /// Submissions the recording thread handed to the queue: numbers below it are submitted
    /// (their fences can signal). A fence is waited for only after its submission (`submitted`):
    /// on Adreno a wait begun on a fence not yet submitted slept to its timeout
    submitted: Mutex<Submitted>,
    /// `submitted` without the lock, for checks that do not wait (`Recorder::is_submitted`)
    submitted_now: AtomicU64,
    submitted_changed: std::sync::Condvar,
    /// Fence waits that had to wait for their submission first: count, nanoseconds
    submission_waits: AtomicU64,
    submission_wait_nanos: AtomicU64,
    error: Mutex<Failure>,
    /// Lock-free mirror of `error.reason.is_some()` for status checks.
    has_error: AtomicBool,
    /// A swapchain exists to present into
    presenting: AtomicBool,
    presented: AtomicU64,
    dropped: AtomicU64,
    acquire_errors: AtomicU64,
    present_errors: AtomicU64,
    remakes: AtomicU64,
    /// Lines for the renderer's log
    notes: Mutex<Vec<String>>,
    /// Report: wall time spent on batches, batches, draws, binds left out as unchanged
    busy_nanos: AtomicU64,
    /// Time between accepted presents: counts by `GAP_BUCKETS_MS`, and the longest gaps
    /// (milliseconds, seconds since the thread began)
    gaps: [AtomicU64; GAP_BUCKETS_MS.len() + 1],
    longest_gaps: Mutex<Vec<(f32, f32)>>,
    batches: AtomicU64,
    draws: AtomicU64,
    binds_skipped: AtomicU64,
    /// Draws whose pipeline was still being made: count, nanoseconds waited, the longest wait
    pipeline_waits: AtomicU64,
    pipeline_wait_nanos: AtomicU64,
    longest_pipeline_wait: AtomicU64,
    /// Draws left out because their pipeline could not be made
    pipeline_failures: AtomicU64,
}

impl Shared {
    fn wait_queued(&self, number: u64) -> bool {
        let submitted = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
        let submitted = self
            .submitted_changed
            .wait_while(submitted, |s| s.next <= number && !s.stopped)
            .unwrap_or_else(|p| p.into_inner());
        submitted.next > number
    }

    fn wait_dma(
        &self,
        number: u64,
        wait: impl Fn() -> Result<(), vk::Result>,
        idle: impl FnOnce() -> Result<(), vk::Result>,
    ) {
        if !self.wait_queued(number) {
            return; // The recorder stopped before submitting this read.
        }
        let error = loop {
            match self.fence_result(number, wait()) {
                Ok(()) => return,
                Err(vk::Result::TIMEOUT) => continue,
                Err(error) => break error,
            }
        };
        // Only a stopped recorder can cancel later submissions. A writer's fence
        // error must leave their guards intact while the recorder keeps running.
        self.note(format!("DMA fence {number}: {error}"));
        if error != vk::Result::ERROR_DEVICE_LOST {
            let result = self.fence_result(number, idle());
            assert!(
                matches!(result, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)),
                "cannot establish completion of DMA read {number}: {result:?}"
            );
        }
    }

    fn note_submitted(&self, number: u64) {
        self.submitted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .next = number + 1;
        self.submitted_now.store(number + 1, Ordering::Release);
        self.submitted_changed.notify_all();
    }

    fn fence_result<T>(&self, number: u64, result: Result<T, vk::Result>) -> Result<T, vk::Result> {
        if let Err(vk::Result::ERROR_DEVICE_LOST) = &result {
            self.report_error(
                format!("submission {number}: Vulkan device lost at fence"),
                false,
            );
        }
        result
    }

    // Only the recording thread (or the sender after disconnection) can
    // confirm that pending DMA reads will never be submitted.
    fn stop_submissions(&self) {
        self.submitted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .stopped = true;
        self.submitted_changed.notify_all();
    }

    fn fail(&self, what: String) {
        self.report_error(what, true);
    }

    fn report_error(&self, what: String, stopped: bool) {
        let mut error = self.error.lock().unwrap_or_else(|p| p.into_inner());
        let handler = if error.reason.is_none() {
            error.reason = Some(what.clone());
            self.has_error.store(true, Ordering::Release);
            error.handler.take()
        } else {
            None
        };
        drop(error);
        if stopped {
            self.stop_submissions();
        }
        if let Some(handler) = handler {
            handler(what);
        }
    }

    // Registration can race the first submission. Never call out under a recorder lock.
    fn on_failure(&self, handler: frey_gpu::renderer::FailureHandler) {
        let mut error = self.error.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(reason) = error.reason.clone() {
            drop(error);
            handler(reason);
        } else {
            error.handler = Some(handler);
        }
    }

    fn note(&self, line: String) {
        self.notes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(line);
    }
}

/// The GPU thread's end: makes operations and hands them over
pub(crate) struct Recorder {
    batch: Vec<Op>,
    /// Survives batch handoffs until the next command buffer begins.
    has_early_commands: bool,
    sender: Option<Sender<Vec<Op>>>,
    returned: Receiver<Vec<Op>>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Recorder {
    pub(crate) fn new(device: Arc<Device>) -> Self {
        let watchdog = crate::stall::start_watchdog();
        let (sender, receiver) = channel::<Vec<Op>>();
        let (give_back, returned) = channel::<Vec<Op>>();
        let shared = Arc::new(Shared::default());
        let side_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("frey-record".into())
            .spawn(move || {
                let _watchdog = watchdog;
                raise_priority();
                let mut side = Side::new(device, side_shared.clone());
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    for mut batch in receiver {
                        if !side.failed && side_shared.has_error.load(Ordering::Acquire) {
                            side.failed = true;
                            side_shared.stop_submissions();
                        }
                        let began = Instant::now();
                        for op in batch.drain(..) {
                            side.run(op);
                        }
                        crate::stall::recorder_does(crate::stall::Op::Idle);
                        side.shared
                            .busy_nanos
                            .fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        side.shared.batches.fetch_add(1, Ordering::Relaxed);
                        let _ = give_back.send(batch);
                    }
                }));
                if run.is_err() {
                    side_shared.fail("recorder thread panicked".into());
                }
                side.destroy();
            })
            .expect("recorder thread");
        Self {
            batch: Vec::with_capacity(BATCH_CAPACITY),
            has_early_commands: false,
            sender: Some(sender),
            returned,
            shared,
            thread: Some(thread),
        }
    }

    fn push(&mut self, op: Op) {
        self.batch.push(op);
    }

    /// A resolve continues recording transfers from the pass we just closed.
    /// Only combine small passes. Use the original allocation as the boundary
    /// so reusing a vector that grew for a large pass cannot keep extending a
    /// chain of resolves. Submit, sync and shutdown always drain pending work.
    pub(crate) fn end_resolve_pass(&mut self) {
        if self.batch.len() >= BATCH_CAPACITY {
            self.hand_over();
        }
    }

    /// Hands the batch made so far to the recording thread
    pub(crate) fn hand_over(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        let next = self
            .returned
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(BATCH_CAPACITY));
        let batch = std::mem::replace(&mut self.batch, next);
        if let Some(sender) = &self.sender {
            if sender.send(batch).is_err() {
                self.shared.fail("recorder thread gone".into());
            }
        }
    }

    pub(crate) fn begin(
        &mut self,
        command: vk::CommandBuffer,
        early: vk::CommandBuffer,
        timing: crate::gpu_timing::Submission,
    ) {
        self.has_early_commands = false;
        self.push(Op::Begin(command, early, timing));
    }

    /// Commands that run before everything recorded in this submission's main command buffer
    /// (the early one, submitted first): work on images nothing in the submission used yet,
    /// such as a new texture's upload, recorded without ending the open rendering pass
    pub(crate) fn early_commands(
        &mut self,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static,
    ) {
        self.has_early_commands = true;
        self.push(Op::Early(Box::new(commands)));
    }

    pub(crate) fn has_early_commands(&self) -> bool {
        self.has_early_commands
    }

    /// Commands for the command buffer being recorded; they own what they use
    pub(crate) fn commands(
        &mut self,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static,
    ) {
        self.push(Op::Commands {
            commands: Box::new(commands),
            leave: Leave::Unknown,
        });
    }

    /// Records commands that leave graphics pipeline bindings and dynamic state unchanged.
    /// A barrier, query, attachment clear, or render pass delimiter keeps that state.
    pub(crate) fn preserve_graphics(
        &mut self,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static,
    ) {
        self.push(Op::Commands {
            commands: Box::new(commands),
            leave: Leave::Kept,
        });
    }

    /// `preserve_graphics` for commands that clear attachments inside a rendering pass
    pub(crate) fn clear_in_pass(
        &mut self,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static,
    ) {
        self.push(Op::Commands {
            commands: Box::new(commands),
            leave: Leave::KeptByClears,
        });
    }

    /// A full barrier moving `image` between layouts (`context::image_barrier`)
    pub(crate) fn barrier(
        &mut self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        self.preserve_graphics(move |device, command| {
            image_barrier(device, command, image, aspect, from, to)
        });
    }

    pub(crate) fn draw(&mut self, draw: DrawOp) {
        self.push(Op::Draw(draw));
    }

    /// Ends and submits the command buffer being recorded (handed over at once)
    pub(crate) fn submit(&mut self, fence: vk::Fence, number: u64) {
        self.push(Op::Submit { fence, number });
        self.hand_over();
    }

    pub(crate) fn present(&mut self, present: PresentOp) {
        self.push(Op::Present(present));
    }

    pub(crate) fn window(&mut self, changes: u64, window: Option<WindowRef>) {
        self.push(Op::Window { changes, window });
    }

    pub(crate) fn host(&mut self, work: impl FnOnce() + Send + 'static) {
        self.push(Op::Host(Box::new(work)));
    }

    /// Retires `number` after its fence.
    pub(crate) fn retired(&self, number: u64) {
        self.shared.retired.store(number + 1, Ordering::Release);
    }

    /// Only a conflicting writer pays for a wait. The slot drops its read guards
    /// before the fence can be reset or destroyed, joining any waiter in progress.
    pub(crate) fn dma_wait(
        &self,
        device: Arc<Device>,
        number: u64,
        fence: vk::Fence,
    ) -> frey_gpu::bus::WaitForRead {
        let shared = self.shared.clone();
        std::sync::Arc::new(move || {
            shared.wait_dma(
                number,
                // SAFETY: wait_dma checks submission first. The guard keeps the fence alive.
                || unsafe { device.device.wait_for_fences(&[fence], true, u64::MAX) },
                || {
                    let queue = device.queue.lock();
                    // SAFETY: this is the queue that owns the read, exclusively held.
                    unsafe { device.device.queue_wait_idle(queue.handle) }
                },
            );
        })
    }

    /// Report a lost device even when the caller polls without blocking.
    pub(crate) fn fence_result<T>(
        &self,
        number: u64,
        result: Result<T, vk::Result>,
    ) -> Result<T, vk::Result> {
        self.shared.fence_result(number, result)
    }

    /// Whether submission `number` is on the queue: its fence may be queried from now on
    /// (vkQueueSubmit uses the fence with external synchronization, so a status query while
    /// the recording thread submits it is a race)
    pub(crate) fn is_submitted(&self, number: u64) -> bool {
        self.shared.submitted_now.load(Ordering::Acquire) > number
    }

    /// Returns once submission `number` is on the queue (its fence can signal) or the recording
    /// thread failed. Woken by the recording thread, no polling.
    pub(crate) fn wait_submitted(&self, number: u64) -> Result<(), String> {
        if self.is_submitted(number) {
            return Ok(());
        }
        let s = &self.shared;
        let began = Instant::now();
        crate::stall::gpu_waits(crate::stall::Wait::QueueSubmit, number);
        let queued = s.wait_queued(number);
        crate::stall::gpu_done();
        let waited = began.elapsed().as_nanos() as u64;
        s.submission_waits.fetch_add(1, Ordering::Relaxed);
        s.submission_wait_nanos.fetch_add(waited, Ordering::Relaxed);
        journal_if_long(waited, || {
            format!("GPU thread waited for the recording thread to queue submission {number}")
        });
        if queued {
            Ok(())
        } else {
            Err(self.error().expect("published recording error"))
        }
    }

    /// Waits until the recording thread processes all operations handed over so far.
    pub(crate) fn sync(&mut self) -> Result<(), String> {
        let (answer, answered) = channel();
        self.push(Op::Sync(answer));
        self.hand_over();
        crate::stall::gpu_waits(crate::stall::Wait::RecorderSync, 0);
        let result = answered.recv();
        crate::stall::gpu_done();
        if let Some(error) = self.error() {
            return Err(error);
        }
        result.map_err(|_| "recorder stopped before reaching the synchronization point".into())
    }

    pub(crate) fn on_failure(&self, handler: frey_gpu::renderer::FailureHandler) {
        self.shared.on_failure(handler);
    }

    /// A required readback failed on the GPU thread. Wake the guest with the first
    /// failure, keeping DMA sources pinned until the recorder actually stops or submits.
    pub(crate) fn fail_readback(&self, reason: String) {
        self.shared.report_error(reason, false);
    }

    pub(crate) fn failed(&self) -> bool {
        self.shared.has_error.load(Ordering::Acquire)
    }

    /// The first terminal renderer failure, if any.
    pub(crate) fn error(&self) -> Option<String> {
        if !self.failed() {
            return None;
        }
        self.shared
            .error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .reason
            .clone()
    }

    /// Whether a swapchain to present into exists (as the recording thread last made it)
    pub(crate) fn presenting(&self) -> bool {
        self.shared.presenting.load(Ordering::Acquire)
    }

    /// Lines the recording thread logged since the last call
    pub(crate) fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut *self.shared.notes.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// The recording thread's busy time so far (nanoseconds), for per-frame accounting
    pub(crate) fn busy_nanos(&self) -> u64 {
        self.shared.busy_nanos.load(Ordering::Relaxed)
    }

    /// Time the command processor spent waiting for the recorder to submit (nanoseconds).
    pub(crate) fn submission_wait_nanos(&self) -> u64 {
        self.shared.submission_wait_nanos.load(Ordering::Relaxed)
    }

    /// Time the recorder spent waiting for pipeline compilation (nanoseconds).
    pub(crate) fn pipeline_wait_nanos(&self) -> u64 {
        self.shared.pipeline_wait_nanos.load(Ordering::Relaxed)
    }

    pub(crate) fn report(&self) -> String {
        let s = &self.shared;
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let mut bounds: Vec<String> = GAP_BUCKETS_MS
            .iter()
            .map(|ms| format!("<{ms:.0}"))
            .collect();
        bounds.push(format!(">={:.0}", GAP_BUCKETS_MS[GAP_BUCKETS_MS.len() - 1]));
        let buckets: Vec<String> = bounds
            .iter()
            .zip(&s.gaps)
            .map(|(bound, count)| format!("{bound} ms: {}", load(count)))
            .collect();
        let mut longest = s
            .longest_gaps
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        longest.sort_by(|a, b| b.0.total_cmp(&a.0));
        let longest: Vec<String> = longest
            .iter()
            .map(|(gap, at)| format!("{gap:.0} ms at {at:.1} s"))
            .collect();
        format!(
            "\n  time between accepted Vulkan presents: {}; longest: {}",
            buckets.join(", "),
            longest.join(", ")
        ) + &format!(
            "\n  fence waits that waited for their submission first: {} ({:.1} ms)",
            load(&s.submission_waits),
            load(&s.submission_wait_nanos) as f64 / 1e6,
        ) + &format!(
            "\n  pipelines still being made at their draws: {} draws waited {:.1} ms (longest {:.1} ms); {} pipeline failures",
            load(&s.pipeline_waits),
            load(&s.pipeline_wait_nanos) as f64 / 1e6,
            load(&s.longest_pipeline_wait) as f64 / 1e6,
            load(&s.pipeline_failures),
        ) + &format!(
            "\n  recording thread: {:.0} ms busy, {} batches, {} draws, {} binds left out as unchanged; swapchain: {} presents accepted, {} images unavailable, {} other acquire errors, {} present errors, {} recreations",
            load(&s.busy_nanos) as f64 / 1e6,
            load(&s.batches),
            load(&s.draws),
            load(&s.binds_skipped),
            load(&s.presented),
            load(&s.dropped),
            load(&s.acquire_errors),
            load(&s.present_errors),
            load(&s.remakes),
        )
    }

    /// Hands over what is left, lets the thread finish it (presenter destroyed) and joins it
    pub(crate) fn stop(&mut self) {
        self.hand_over();
        self.sender = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The recording thread's priority, as the GPU thread's (`frey_system::host_priority`)
fn raise_priority() {
    #[cfg(target_os = "android")]
    // SAFETY: a libc call with integer arguments; who 0 is the calling thread
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, -8);
    }
}

/// State bound in the command buffer being recorded, to leave out unchanged binds
#[derive(Default)]
struct Bound {
    pipeline: vk::Pipeline,
    buffers: (vk::DescriptorSet, u32, u32),
    textures: Option<DrawTextures>,
    viewport: [u32; 6],
    scissor: [i64; 4],
    stencil: Option<[u32; 2]>,
    depth_bias_slope: Option<u32>,
    blend_constants: Option<[u32; 4]>,
    raster: Option<crate::dynamic_state::Raster>,
    blend: Option<crate::dynamic_state::Blend>,
    alpha_to_coverage: Option<bool>,
    depth_clamp: Option<bool>,
    index_buffer: (vk::Buffer, vk::IndexType),
    /// The push constants last pushed with the draws' layout: they stay valid across draws
    /// and pipeline binds of that layout (Vulkan: compatible push constant ranges), so a draw
    /// with the same bytes pushes nothing. Other commands (copies, depth packing) push with
    /// their own layouts inside ordinary `Op::Commands`, which reset `Bound`
    push: Option<[u8; PUSH_BYTES]>,
}

impl Bound {
    /// After a draw: a pipeline without colour attachments may have put its own blend state
    /// and constants in place of the dynamic ones (`DrawOp::has_colour`), so they are unknown
    /// and the next draw sets them again
    fn after_draw(&mut self, has_colour: bool) {
        if !has_colour {
            self.blend = None;
            self.blend_constants = None;
        }
    }
}

fn viewport_bits(v: &vk::Viewport) -> [u32; 6] {
    [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits)
}

fn scissor_key(r: &vk::Rect2D) -> [i64; 4] {
    [
        r.offset.x as i64,
        r.offset.y as i64,
        r.extent.width as i64,
        r.extent.height as i64,
    ]
}

/// The recording thread's end
struct Side {
    device: Arc<Device>,
    eds3: Option<ash::ext::extended_dynamic_state3::Device>,
    shared: Arc<Shared>,
    /// The command buffer being recorded (null between a submission and the next begin)
    command: vk::CommandBuffer,
    /// The early command buffer of this submission, and whether it was begun (its first
    /// early commands begin it; submitted before `command`)
    early: vk::CommandBuffer,
    early_open: bool,
    timing: crate::gpu_timing::Submission,
    bound: Bound,
    /// A failed begin or submit invalidates subsequent recorded GPU work.
    failed: bool,
    presenter: Option<Presenter>,
    /// The swapchain image the command buffer being recorded blits into
    pending: Option<PendingPresent>,
    /// Acquire semaphores by the submission that waited for them: reused once it retired
    acquired: VecDeque<(u64, vk::Semaphore)>,
    /// When the thread began and when it last presented (present gaps)
    began: Instant,
    last_present: Option<Instant>,
}

impl Side {
    fn new(device: Arc<Device>, shared: Arc<Shared>) -> Self {
        let eds3 = device.eds3.any().then(|| {
            ash::ext::extended_dynamic_state3::Device::new(&device.instance, &device.device)
        });
        Self {
            device,
            eds3,
            shared,
            command: vk::CommandBuffer::null(),
            early: vk::CommandBuffer::null(),
            early_open: false,
            timing: crate::gpu_timing::Submission::default(),
            bound: Bound::default(),
            failed: false,
            presenter: None,
            pending: None,
            acquired: VecDeque::new(),
            began: Instant::now(),
            last_present: None,
        }
    }

    fn fail(&mut self, error: String) {
        self.failed = true;
        self.shared.fail(error);
    }

    fn run(&mut self, op: Op) {
        if self.failed && !matches!(op, Op::Host(_) | Op::Sync(_)) {
            return;
        }
        use crate::stall::Op as Doing;
        crate::stall::recorder_does(match &op {
            Op::Begin(..) => Doing::Begin,
            Op::Commands { .. } | Op::Early(_) => Doing::Commands,
            Op::Draw(_) => Doing::Draw,
            Op::Submit { .. } => Doing::Submit,
            Op::Present(_) => Doing::Present,
            Op::Window { .. } => Doing::Window,
            Op::Host(_) | Op::Sync(_) => Doing::Host,
        });
        match op {
            Op::Begin(command, early, timing) => {
                self.early = early;
                self.early_open = false;
                self.timing = timing;
                self.begin(command)
            }
            Op::Early(commands) => {
                if !self.early_open {
                    // SAFETY: the slot's early command buffer, its pool reset with the main one's
                    let result = unsafe {
                        self.device.device.begin_command_buffer(
                            self.early,
                            &vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        )
                    };
                    if let Err(error) = result {
                        self.fail(format!("begin early command buffer: {error}"));
                        return;
                    }
                    self.early_open = true;
                    // SAFETY: this is the first work recorded into the early command buffer.
                    unsafe { self.timing.begin_early(&self.device.device, self.early) };
                }
                commands(&self.device.device, self.early);
            }
            Op::Commands { commands, leave } => {
                commands(&self.device.device, self.command);
                match leave {
                    Leave::Unknown => self.bound = Bound::default(),
                    Leave::KeptByClears if self.device.driver_id == vk::DriverId::MOLTENVK => {
                        self.bound.buffers = Default::default();
                    }
                    Leave::Kept | Leave::KeptByClears => {}
                }
            }
            Op::Draw(draw) => self.draw(draw),
            Op::Submit { fence, number } => self.submit(fence, number),
            Op::Present(present) => self.blit(&present),
            Op::Window { changes, window } => self.set_window(changes, window),
            Op::Host(work) => work(),
            Op::Sync(answer) => {
                let _ = answer.send(());
            }
        }
    }

    fn begin(&mut self, command: vk::CommandBuffer) {
        self.command = command;
        self.bound = Bound::default();
        // SAFETY: the slot's command buffer, its pool reset after its last submission retired
        let result = unsafe {
            self.device.device.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        };
        match result {
            // SAFETY: this is the first work recorded into the main command buffer.
            Ok(()) => unsafe { self.timing.begin_main(&self.device.device, command) },
            Err(error) => self.fail(format!("begin command buffer: {error}")),
        }
    }

    fn draw(&mut self, op: DrawOp) {
        use crate::pipeline_pool::PipelineRef;
        let pipeline = match &op.pipeline {
            PipelineRef::Ready(pipeline) => Ok(*pipeline),
            PipelineRef::Pending(pending) => pending.try_get().unwrap_or_else(|| {
                crate::stall::recorder_does(crate::stall::Op::Pipeline);
                let (made, elapsed) = pending.wait_timed();
                crate::stall::recorder_does(crate::stall::Op::Draw);
                let waited = elapsed.as_nanos() as u64;
                journal_if_long(waited, || {
                    "recording thread waited for a draw's pipeline".into()
                });
                self.shared.pipeline_waits.fetch_add(1, Ordering::Relaxed);
                self.shared
                    .pipeline_wait_nanos
                    .fetch_add(waited, Ordering::Relaxed);
                self.shared
                    .longest_pipeline_wait
                    .fetch_max(waited, Ordering::Relaxed);
                made
            }),
        };
        let pipeline = match pipeline {
            Ok(pipeline) => pipeline,
            Err(reason) => {
                self.shared
                    .pipeline_failures
                    .fetch_add(1, Ordering::Relaxed);
                self.fail(format!(
                    "cannot record draw: pipeline creation failed: {reason}"
                ));
                return;
            }
        };
        let (device, command) = (&self.device.device, self.command);
        let mut skipped = 0;
        // SAFETY: recording into the command buffer being recorded, inside the rendering pass
        // the GPU thread began; every handle lives until the submission retires
        unsafe {
            if self.bound.pipeline != pipeline {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                self.bound.pipeline = pipeline;
            } else {
                skipped += 1;
            }
            // Set 0 leaves set 1 bound (one pipeline layout)
            if self.bound.buffers != op.buffers {
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    op.layout,
                    0,
                    &[op.buffers.0],
                    &[op.buffers.1, op.buffers.2],
                );
                self.bound.buffers = op.buffers;
            } else {
                skipped += 1;
            }
            if self.bound.textures.as_ref() != Some(&op.textures) {
                op.textures
                    .bind(&self.device, command, op.layout, op.textures_index);
                self.bound.textures = Some(op.textures);
            } else {
                skipped += 1;
            }
            if self.bound.push != Some(op.push) {
                device.cmd_push_constants(
                    command,
                    op.layout,
                    shader_stages(&self.device),
                    0,
                    &op.push,
                );
                self.bound.push = Some(op.push);
            } else {
                skipped += 1;
            }
            let viewport = viewport_bits(&op.viewport);
            if self.bound.viewport != viewport {
                device.cmd_set_viewport(command, 0, &[op.viewport]);
                self.bound.viewport = viewport;
            }
            let scissor = scissor_key(&op.scissor);
            if self.bound.scissor != scissor {
                device.cmd_set_scissor(command, 0, &[op.scissor]);
                self.bound.scissor = scissor;
            }
            if self.bound.stencil != Some(op.stencil) {
                let [front, back] = op.stencil;
                for (faces, value) in [
                    (vk::StencilFaceFlags::FRONT, front),
                    (vk::StencilFaceFlags::BACK, back),
                ] {
                    device.cmd_set_stencil_reference(command, faces, value & 0xFF);
                    device.cmd_set_stencil_compare_mask(command, faces, (value >> 8) & 0xFF);
                    device.cmd_set_stencil_write_mask(command, faces, (value >> 16) & 0xFF);
                }
                self.bound.stencil = Some(op.stencil);
            }
            let slope_bits = op.depth_bias_slope.to_bits();
            if self.bound.depth_bias_slope != Some(slope_bits) {
                device.cmd_set_depth_bias(command, 0.0, 0.0, op.depth_bias_slope);
                self.bound.depth_bias_slope = Some(slope_bits);
            }
            let blend_bits = op.blend_constants.map(f32::to_bits);
            if self.bound.blend_constants != Some(blend_bits) {
                device.cmd_set_blend_constants(command, &op.blend_constants);
                self.bound.blend_constants = Some(blend_bits);
            }
            if let Some(raster) = op.raster.filter(|r| self.bound.raster != Some(*r)) {
                crate::dynamic_state::record(device, command, &raster);
                self.bound.raster = Some(raster);
            }
            if let (Some(eds3), Some(blend)) = (
                &self.eds3,
                op.blend.filter(|b| self.bound.blend != Some(*b)),
            ) {
                crate::dynamic_state::record_blend(eds3, command, &blend);
                self.bound.blend = Some(blend);
            }
            if let (Some(eds3), Some(a2c)) = (
                &self.eds3,
                op.alpha_to_coverage
                    .filter(|v| self.bound.alpha_to_coverage != Some(*v)),
            ) {
                crate::dynamic_state::record_alpha_to_coverage(eds3, command, a2c);
                self.bound.alpha_to_coverage = Some(a2c);
            }
            if let (Some(eds3), Some(clamp)) = (
                &self.eds3,
                op.depth_clamp
                    .filter(|v| self.bound.depth_clamp != Some(*v)),
            ) {
                crate::dynamic_state::record_depth_clamp(eds3, command, clamp);
                self.bound.depth_clamp = Some(clamp);
            }
            // Both formats can live in the index cache buffer. Each draw supplies its own
            // first index in the bound format.
            let index_buffer = (op.index_buffer, op.index_type);
            if self.bound.index_buffer != index_buffer {
                device.cmd_bind_index_buffer(command, op.index_buffer, 0, op.index_type);
                self.bound.index_buffer = index_buffer;
            }
            match (op.capture, self.device.transform_feedback_commands.as_ref()) {
                // Positions captured for the screen extents (`extents`): the buffer range
                // bound, the draw, and the bytes written ended into its counter
                (Some(capture), Some(xfb)) => {
                    let fp = xfb.fp();
                    (fp.cmd_bind_transform_feedback_buffers_ext)(
                        command,
                        0,
                        1,
                        &capture.buffer,
                        &capture.offset,
                        &capture.size,
                    );
                    // No counter to resume from: the range is written from its start
                    (fp.cmd_begin_transform_feedback_ext)(
                        command,
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                    );
                    op.indices.emit(device, command);
                    (fp.cmd_end_transform_feedback_ext)(
                        command,
                        0,
                        1,
                        &capture.counters,
                        &capture.counter_offset,
                    );
                }
                _ => {
                    if let (Some((buffer, offset)), Some(ext)) =
                        (op.predicate, &self.device.conditional_rendering)
                    {
                        let info = vk::ConditionalRenderingBeginInfoEXT::default()
                            .buffer(buffer)
                            .offset(offset);
                        (ext.fp().cmd_begin_conditional_rendering_ext)(command, &info);
                        op.indices.emit(device, command);
                        (ext.fp().cmd_end_conditional_rendering_ext)(command);
                    } else {
                        op.indices.emit(device, command);
                    }
                }
            }
        }
        self.bound.after_draw(op.has_colour);
        self.shared.draws.fetch_add(1, Ordering::Relaxed);
        self.shared
            .binds_skipped
            .fetch_add(skipped, Ordering::Relaxed);
    }

    fn submit(&mut self, fence: vk::Fence, number: u64) {
        let began = Instant::now();
        self.submit_inner(fence, number);
        journal_if_long(began.elapsed().as_nanos() as u64, || {
            format!("recording thread submitting {number} (and presenting)")
        });
    }

    fn submit_inner(&mut self, fence: vk::Fence, number: u64) {
        let device = &self.device.device;
        // SAFETY: the command buffer this thread recorded; its resources live until the fence
        let early_open = std::mem::take(&mut self.early_open);
        let result = unsafe {
            let early = if early_open {
                self.timing.end_early(device, self.early);
                device.end_command_buffer(self.early)
            } else {
                Ok(())
            };
            early
                .and_then(|()| device.end_command_buffer(self.command))
                .and_then(|()| {
                    let both = [self.early, self.command];
                    let commands = if early_open { &both[..] } else { &both[1..] };
                    let (waits_buf, signals_buf, sem_count) = match &self.pending {
                        Some(p) => ([p.image.acquired], [p.image.rendered], 1),
                        None => ([vk::Semaphore::null()], [vk::Semaphore::null()], 0),
                    };
                    let stages = [vk::PipelineStageFlags::TRANSFER];
                    device.queue_submit(
                        self.device.queue.lock().handle,
                        &[vk::SubmitInfo::default()
                            .command_buffers(commands)
                            .wait_semaphores(&waits_buf[..sem_count])
                            .wait_dst_stage_mask(&stages[..sem_count])
                            .signal_semaphores(&signals_buf[..sem_count])],
                        fence,
                    )
                })
        };
        self.command = vk::CommandBuffer::null();
        crate::stall::submitted(number, result.is_ok());
        if let Err(error) = result {
            self.fail(format!("submission {number}: {error}"));
            crate::stall::log(&format!("submission {number} failed: {error}"));
            return;
        }
        self.shared.note_submitted(number);
        if let (Some(pending), Some(presenter)) = (self.pending.take(), self.presenter.as_mut()) {
            if presenter.present(&self.device, &pending.image, pending.frame, number) {
                self.shared.presented.fetch_add(1, Ordering::Relaxed);
                let now = Instant::now();
                if let Some(last) = self.last_present.replace(now) {
                    self.note_gap(now.duration_since(last).as_secs_f64() * 1e3, now);
                }
            } else {
                self.shared.present_errors.fetch_add(1, Ordering::Relaxed);
            }
            self.acquired.push_back((number, pending.image.acquired));
        }
        // Acquire semaphores of retired submissions are free again
        let retired = self.shared.retired.load(Ordering::Acquire);
        while self
            .acquired
            .front()
            .is_some_and(|&(waiter, _)| waiter < retired)
        {
            let (_, semaphore) = self.acquired.pop_front().expect("checked");
            match self.presenter.as_mut() {
                Some(presenter) => presenter.give_back(semaphore),
                // SAFETY: its submission finished
                None => unsafe { device.destroy_semaphore(semaphore, None) },
            }
        }
    }

    /// Counts a gap between presents of `gap` milliseconds, ending `now`
    fn note_gap(&self, gap: f64, now: Instant) {
        let end = frey_gpu::freeze_journal::seconds();
        frey_gpu::freeze_journal::freeze(end - gap / 1e3, end);
        let bucket = GAP_BUCKETS_MS
            .iter()
            .position(|&bound| gap < bound)
            .unwrap_or(GAP_BUCKETS_MS.len());
        self.shared.gaps[bucket].fetch_add(1, Ordering::Relaxed);
        if gap < GAP_BUCKETS_MS[1] {
            return;
        }
        let mut longest = self
            .shared
            .longest_gaps
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let at = now.duration_since(self.began).as_secs_f32();
        if longest.len() < LONGEST_GAPS {
            longest.push((gap as f32, at));
        } else if let Some(shortest) = longest.iter_mut().min_by(|a, b| a.0.total_cmp(&b.0)) {
            if (gap as f32) > shortest.0 {
                *shortest = (gap as f32, at);
            }
        }
    }

    /// Blits the front buffer into the next swapchain image (one a submission; none free:
    /// the frame is not shown)
    fn blit(&mut self, op: &PresentOp) {
        if self.pending.is_some() {
            return;
        }
        let Some(presenter) = self.presenter.as_mut() else {
            return;
        };
        if presenter.stale {
            if !presenter.remake(&self.device, op.fallback) {
                return;
            }
            self.shared.remakes.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "swapchain made again: {}x{} (frame {}x{})",
                presenter.extent.width, presenter.extent.height, op.width, op.height
            );
        }
        let pending = match presenter.acquire(&self.device) {
            Ok(pending) => pending,
            Err(vk::Result::NOT_READY | vk::Result::TIMEOUT) => {
                self.shared.dropped.fetch_add(1, Ordering::Relaxed);
                return;
            }
            Err(_) => {
                self.shared.acquire_errors.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        let (target, extent) = (pending.target, presenter.extent);
        let (device, command) = (&self.device.device, self.command);
        // The swapchain image is ours after the acquire semaphore, which the submission waits
        // for at the transfer stage (`submit_inner`): the transition must come after that wait,
        // so its first scope is that stage (Vulkan: a semaphore wait orders only the stages in
        // its dstStageMask; a barrier from NONE could transition while the presentation engine
        // still reads the image)
        let acquired = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(target)
            .subresource_range(crate::context::range(vk::ImageAspectFlags::COLOR))];
        // SAFETY: recording into the command buffer being recorded
        unsafe {
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&acquired),
            )
        };
        let corner = |x: u32, y: u32| vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 1,
        };
        let blit = vk::ImageBlit::default()
            .src_subresource(layers(vk::ImageAspectFlags::COLOR))
            .src_offsets([vk::Offset3D::default(), corner(op.width, op.height)])
            .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
            .dst_offsets([vk::Offset3D::default(), corner(extent.width, extent.height)]);
        // SAFETY: the source in TRANSFER_SRC_OPTIMAL (the GPU thread's barrier before), the
        // swapchain image ours until the present this submission signals
        unsafe {
            device.cmd_blit_image(
                command,
                op.source,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            )
        };
        image_barrier(
            device,
            command,
            target,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
        );
        self.bound = Bound::default();
        self.pending = Some(PendingPresent {
            image: pending,
            frame: op.frame,
        });
    }

    fn set_window(&mut self, changes: u64, window: Option<WindowRef>) {
        self.drop_presenter();
        self.presenter = window
            .as_deref()
            .and_then(|window| Presenter::new(&self.device, window));
        crate::present::set_active(changes, self.presenter.is_some());
        self.shared
            .presenting
            .store(self.presenter.is_some(), Ordering::Release);
        if let Some(presenter) = &self.presenter {
            let line = format!(
                "presenting through a swapchain of {} images, {}x{}, {}",
                presenter.image_count(),
                presenter.extent.width,
                presenter.extent.height,
                crate::present::present_mode_name(presenter.mode)
            );
            // In the app's log too (the renderer's notes reach only the desktop tools)
            eprintln!("{line}");
            self.shared.note(line);
        }
    }

    /// Destroys the presenter (the queue idle first) and the acquire semaphores in use
    fn drop_presenter(&mut self) {
        if let Some(presenter) = self.presenter.take() {
            presenter.destroy(&self.device);
        }
        // SAFETY: releasing the corresponding swapchain waited for every
        // submission using these semaphores. A failed submit leaves its
        // acquire semaphore in pending instead of moving it into acquired.
        unsafe {
            for (_, semaphore) in self.acquired.drain(..) {
                self.device.device.destroy_semaphore(semaphore, None);
            }
            if let Some(pending) = self.pending.take() {
                self.device
                    .device
                    .destroy_semaphore(pending.image.acquired, None);
            }
        }
    }

    fn destroy(&mut self) {
        self.drop_presenter();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_batches_keep_order_and_drain_at_capacity_submit_and_stop() {
        let (sender, batches) = channel();
        let mut recorder = Recorder {
            batch: Vec::with_capacity(BATCH_CAPACITY * 2),
            has_early_commands: false,
            sender: Some(sender),
            returned: channel().1,
            shared: Arc::default(),
            thread: None,
        };
        for _ in 1..BATCH_CAPACITY {
            recorder.host(|| {});
            recorder.end_resolve_pass();
        }
        assert!(batches.try_recv().is_err());
        recorder.host(|| {});
        recorder.end_resolve_pass();
        assert_eq!(batches.try_recv().unwrap().len(), BATCH_CAPACITY);

        recorder.host(|| {});
        recorder.end_resolve_pass();
        recorder.submit(vk::Fence::null(), 0);
        assert!(matches!(
            batches.try_recv().unwrap().as_slice(),
            [Op::Host(_), Op::Submit { number: 0, .. }]
        ));
        recorder.host(|| {});
        recorder.end_resolve_pass();
        recorder.stop();
        assert!(matches!(
            batches.try_recv().unwrap().as_slice(),
            [Op::Host(_)]
        ));
    }

    #[test]
    fn terminal_failure_reaches_early_and_late_listeners_once() {
        for late in [false, true] {
            let shared = Shared::default();
            let (tx, rx) = channel();
            if late {
                shared.fail("first".into());
            }
            shared.on_failure(Box::new(move |reason| tx.send(reason).unwrap()));
            shared.fail("first".into());
            shared.fail("second".into());
            assert_eq!(rx.try_recv().unwrap(), "first");
            assert!(rx.try_recv().is_err());
        }
    }

    #[test]
    fn a_queued_window_outlives_the_host_until_the_operation_is_consumed() {
        struct TestWindow;
        // SAFETY: this ownership test never returns a fake pointer to the driver.
        unsafe impl crate::present::NativeWindow for TestWindow {
            fn raw(&self) -> *mut std::ffi::c_void {
                unreachable!()
            }
        }
        let host: WindowRef = Arc::new(TestWindow);
        let weak = Arc::downgrade(&host);
        let queued = Op::Window {
            changes: 1,
            window: Some(host.clone()),
        };
        drop(host);
        std::thread::spawn(move || {
            assert!(weak.upgrade().is_some());
            drop(queued);
            assert!(weak.upgrade().is_none());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_pipeline_without_colour_makes_the_next_draw_set_blend_again() {
        let blend = crate::dynamic_state::Blend {
            blend: [0; crate::renderer::MAX_TARGETS],
            color_mask: 0xF,
            targets: 1,
        };
        let mut bound = Bound {
            blend: Some(blend),
            blend_constants: Some([1; 4]),
            ..Default::default()
        };
        bound.after_draw(true);
        assert!(bound.blend == Some(blend));
        assert_eq!(bound.blend_constants, Some([1; 4]));
        // Turnip bakes an empty blend state and zero constants into such a pipeline: a draw
        // after it with the same values as before it must still set them
        bound.after_draw(false);
        assert!(bound.blend.is_none());
        assert!(bound.blend_constants.is_none());
    }

    #[test]
    fn a_lost_fence_reports_failure_before_the_recorder_stops() {
        let shared = Shared::default();
        let (tx, rx) = channel();
        shared.on_failure(Box::new(move |reason| tx.send(reason).unwrap()));
        shared.note_submitted(0);

        assert!(!shared.fence_result(0, Ok(false)).unwrap());
        assert!(rx.try_recv().is_err());
        assert!(shared
            .fence_result::<bool>(0, Err(vk::Result::ERROR_DEVICE_LOST))
            .is_err());
        assert!(rx.try_recv().unwrap().contains("device lost"));
        assert!(!shared.submitted.lock().unwrap().stopped);

        // A submit racing device loss must still be accounted for. A DMA
        // writer cannot skip the wait until the recorder confirms cancellation.
        shared.note_submitted(1);
        shared.stop_submissions();
        assert!(shared.wait_queued(1));
        assert!(!shared.wait_queued(2));
    }

    #[test]
    fn a_dma_fence_can_be_the_first_observer_of_device_loss() {
        let shared = Shared::default();
        let (tx, rx) = channel();
        shared.on_failure(Box::new(move |reason| tx.send(reason).unwrap()));
        shared.note_submitted(0);
        shared.wait_dma(
            0,
            || Err(vk::Result::ERROR_DEVICE_LOST),
            || panic!("already lost"),
        );
        shared.fail("later failure".into());
        assert!(rx.try_recv().unwrap().contains("device lost"));
        assert!(rx.try_recv().is_err());
        assert!(!shared.wait_queued(1));
    }

    #[test]
    fn dma_wait_failure_does_not_cancel_later_submissions() {
        let shared = Shared::default();
        shared.note_submitted(0);
        let mut drained = false;
        shared.wait_dma(
            0,
            || Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            || {
                drained = true;
                Ok(())
            },
        );
        assert!(drained);
        assert!(!shared.has_error.load(Ordering::Acquire));

        shared.note_submitted(1);
        shared.fail("recorder stopped before submission 2".into());
        assert!(shared.wait_queued(1));
        shared.wait_dma(
            2,
            || panic!("unsubmitted fence"),
            || panic!("unexpected drain"),
        );
    }

    #[test]
    fn submission_progress_is_visible_without_waiting() {
        let shared = Shared::default();
        for number in 0..3 {
            shared.note_submitted(number);
            assert_eq!(shared.submitted_now.load(Ordering::Acquire), number + 1);
            assert!(shared.wait_queued(number));
        }
    }

    #[test]
    fn unchanged_state_compares_equal_and_changes_show() {
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let mut other = viewport;
        assert_eq!(viewport_bits(&viewport), viewport_bits(&other));
        other.height = 360.0;
        assert_ne!(viewport_bits(&viewport), viewport_bits(&other));
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 16 },
            extent: vk::Extent2D {
                width: 64,
                height: 32,
            },
        };
        let mut moved = scissor;
        moved.offset.y = 32;
        assert_ne!(scissor_key(&scissor), scissor_key(&moved));
    }
}

/// Render-thread waits and work this long go to the freeze journal (`frey_gpu::freeze_journal`)
pub(crate) const JOURNAL_NANOS: u64 = 5_000_000;

/// Notes `nanos` that just ended in the freeze journal when over `JOURNAL_NANOS`
pub(crate) fn journal_if_long(nanos: u64, what: impl FnOnce() -> String) {
    if nanos >= JOURNAL_NANOS {
        let end = frey_gpu::freeze_journal::seconds();
        frey_gpu::freeze_journal::note(end - nanos as f64 / 1e9, end, what);
    }
}

/// The stages the draws' pipeline layout serves (descriptors, push constants): vertex and
/// pixel, and tessellation evaluation when the device tessellates (`crate::tessellation`)
pub(crate) fn shader_stages(device: &crate::device::Device) -> vk::ShaderStageFlags {
    let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
    if device.tessellation {
        stages | vk::ShaderStageFlags::TESSELLATION_EVALUATION
    } else {
        stages
    }
}
