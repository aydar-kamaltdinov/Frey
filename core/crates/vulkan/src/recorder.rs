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
//! arrives, no polling). A batch is a rendering pass (the renderer hands over at each pass's
//! end) or what led to a submission: boundaries of the work itself, the same for any title.
//! Every hand-over wakes this thread (a system call on both sides); handing over by time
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
use crate::present::{Pending, Presenter};

/// Room a new batch vector starts with (it grows as needed; vectors are reused)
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
    /// Made, or being made on the pipeline threads: waited for here (`pipeline_pool`)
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
    /// Whether a still-compiling pipeline may be skipped for this frame instead of stalling
    /// the recording thread (false for occlusion queries, memexport, depth-only, and <= 6-vertex quads)
    pub allow_async: bool,
    /// Indices: the buffer, the first index (its word offset in the buffer), the count
    pub index_buffer: vk::Buffer,
    pub first_index: u32,
    pub index_count: u32,
}

/// A draw's texture set: one made and kept (`VulkanRenderer::make_set`), or its texture views
/// and samplers pushed into the command buffer (`VK_KHR_push_descriptor`)
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrawTextures {
    Set(vk::DescriptorSet),
    Push([(vk::ImageView, vk::Sampler); crate::renderer::TEXTURE_SLOTS as usize]),
}

/// Bytes of a draw's push constants
pub(crate) const PUSH_BYTES: usize = crate::interpreter::PUSH_BYTES as usize;

/// The front buffer blitted into the next swapchain image (`Presenter`), presented after the
/// submission it is recorded into
pub(crate) struct PresentOp {
    /// In TRANSFER_SRC_OPTIMAL
    pub source: vk::Image,
    pub width: u32,
    pub height: u32,
    /// The swapchain's size when it must be made again and the surface names none
    pub fallback: vk::Extent2D,
}

enum Op {
    /// Recording of `command` begins (its pool was reset); `early` goes before it in the
    /// same submission (`Recorder::early_commands`)
    Begin(vk::CommandBuffer, vk::CommandBuffer),
    Commands(Commands),
    /// Commands for the early command buffer, submitted before the main one
    Early(Commands),
    Draw(DrawOp),
    /// The command buffer ends and is submitted with `fence`; `number` is the submission's
    Submit {
        fence: vk::Fence,
        number: u64,
    },
    Present(PresentOp),
    /// The host's window changed (`present::window`)
    Window {
        changes: u64,
        window: Option<usize>,
    },
    /// Host work in order with the commands (RenderDoc's capture brackets)
    Host(Box<dyn FnOnce() + Send>),
    /// Answered once everything before it was done
    Sync(Sender<()>),
}

/// What both threads see
#[derive(Default)]
struct Shared {
    /// Submissions the GPU thread retired (their fences waited for): numbers below it are done
    retired: AtomicU64,
    /// Submissions the recording thread handed to the queue: numbers below it are submitted
    /// (their fences can signal). A fence is waited for only after its submission (`submitted`):
    /// on Adreno a wait begun on a fence not yet submitted slept to its timeout
    submitted: Mutex<u64>,
    /// `submitted` without the lock, for checks that do not wait (`Recorder::is_submitted`)
    submitted_now: AtomicU64,
    submitted_changed: std::sync::Condvar,
    /// Fence waits that had to wait for their submission first: count, nanoseconds
    submission_waits: AtomicU64,
    submission_wait_nanos: AtomicU64,
    error: Mutex<Option<String>>,
    /// Lock-free mirror of `error.is_some()` for `wait_submitted` (avoids nested lock)
    has_error: AtomicBool,
    /// A swapchain exists to present into
    presenting: AtomicBool,
    presented: AtomicU64,
    dropped: AtomicU64,
    remakes: AtomicU64,
    /// Lines for the renderer's log
    notes: Mutex<Vec<String>>,
    /// Report: wall time spent on batches, batches, draws, binds left out as unchanged
    busy_nanos: AtomicU64,
    /// Time between presents on screen: counts by `GAP_BUCKETS_MS`, and the longest gaps with
    /// when they ended (milliseconds, seconds since the thread began)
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
    /// Draws skipped while their pipeline compiled asynchronously in the background
    pipeline_async_skipped: AtomicU64,
}

impl Shared {
    fn note_submitted(&self, number: u64) {
        *self.submitted.lock().unwrap_or_else(|p| p.into_inner()) = number + 1;
        self.submitted_now.store(number + 1, Ordering::Release);
        self.submitted_changed.notify_all();
    }

    fn fail(&self, what: String) {
        self.error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_or_insert(what);
        self.has_error.store(true, Ordering::Release);
        // A GPU thread waiting for a submission sees the error
        self.submitted_changed.notify_all();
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
    sender: Option<Sender<Vec<Op>>>,
    returned: Receiver<Vec<Op>>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Recorder {
    pub(crate) fn new(device: Arc<Device>) -> Self {
        crate::stall::start_watchdog();
        let (sender, receiver) = channel::<Vec<Op>>();
        let (give_back, returned) = channel::<Vec<Op>>();
        let shared = Arc::new(Shared::default());
        let side_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("frey-record".into())
            .spawn(move || {
                raise_priority();
                let mut side = Side::new(device, side_shared);
                for mut batch in receiver {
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
                side.destroy();
            })
            .expect("recorder thread");
        Self {
            batch: Vec::with_capacity(BATCH_CAPACITY),
            sender: Some(sender),
            returned,
            shared,
            thread: Some(thread),
        }
    }

    fn push(&mut self, op: Op) {
        self.batch.push(op);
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

    pub(crate) fn begin(&mut self, command: vk::CommandBuffer, early: vk::CommandBuffer) {
        self.push(Op::Begin(command, early));
    }

    /// Commands that run before everything recorded in this submission's main command buffer
    /// (the early one, submitted first): work on images nothing in the submission used yet,
    /// such as a new texture's upload, recorded without ending the open rendering pass
    pub(crate) fn early_commands(
        &mut self,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static,
    ) {
        self.push(Op::Early(Box::new(commands)));
    }

    /// Commands for the command buffer being recorded; they own what they use
    pub(crate) fn commands(
        &mut self,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static,
    ) {
        self.push(Op::Commands(Box::new(commands)));
    }

    /// A full barrier moving `image` between layouts (`context::image_barrier`)
    pub(crate) fn barrier(
        &mut self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        self.commands(move |device, command| {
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

    pub(crate) fn window(&mut self, changes: u64, window: Option<usize>) {
        self.push(Op::Window { changes, window });
    }

    pub(crate) fn host(&mut self, work: impl FnOnce() + Send + 'static) {
        self.push(Op::Host(Box::new(work)));
    }

    /// Submissions before `number` finished on the GPU (their fences were waited for)
    pub(crate) fn retired(&self, number: u64) {
        self.shared.retired.store(number, Ordering::Release);
    }

    /// Whether submission `number` is on the queue: its fence may be queried from now on
    /// (vkQueueSubmit uses the fence with external synchronization, so a status query while
    /// the recording thread submits it is a race)
    pub(crate) fn is_submitted(&self, number: u64) -> bool {
        self.shared.submitted_now.load(Ordering::Acquire) > number
    }

    /// Returns once submission `number` is on the queue (its fence can signal) or the recording
    /// thread failed. Woken by the recording thread, no polling.
    pub(crate) fn wait_submitted(&self, number: u64) {
        let s = &self.shared;
        let mut submitted = s.submitted.lock().unwrap_or_else(|p| p.into_inner());
        if *submitted > number {
            return;
        }
        let began = Instant::now();
        while *submitted <= number && !s.has_error.load(Ordering::Acquire) {
            submitted = s
                .submitted_changed
                .wait(submitted)
                .unwrap_or_else(|p| p.into_inner());
        }
        s.submission_waits.fetch_add(1, Ordering::Relaxed);
        s.submission_wait_nanos
            .fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Returns once the recording thread did everything handed to it (debugging reads, the
    /// end): the queue is idle on its side
    pub(crate) fn sync(&mut self) {
        let (answer, answered) = channel();
        self.push(Op::Sync(answer));
        self.hand_over();
        crate::stall::gpu_waits(crate::stall::Wait::RecorderSync, 0);
        let _ = answered.recv();
        crate::stall::gpu_done();
    }

    /// The first failure of the recording thread, if any
    pub(crate) fn error(&self) -> Option<String> {
        self.shared
            .error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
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

    /// Its waits for pipelines being made so far (nanoseconds), for per-frame accounting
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
            "\n  frames on screen, time between presents: {}; longest: {}",
            buckets.join(", "),
            longest.join(", ")
        ) + &format!(
            "\n  fence waits that waited for their submission first: {} ({:.1} ms)",
            load(&s.submission_waits),
            load(&s.submission_wait_nanos) as f64 / 1e6,
        ) + &format!(
            "\n  pipelines still being made at their draws: {} draws waited {:.1} ms (longest {:.1} ms); {} skipped async; {} draws left out (pipeline not made)",
            load(&s.pipeline_waits),
            load(&s.pipeline_wait_nanos) as f64 / 1e6,
            load(&s.longest_pipeline_wait) as f64 / 1e6,
            load(&s.pipeline_async_skipped),
            load(&s.pipeline_failures),
        ) + &format!(
            "\n  recording thread: {:.0} ms busy, {} batches, {} draws, {} binds left out as unchanged; swapchain: {} frames presented, {} dropped (no free image), made {} times",
            load(&s.busy_nanos) as f64 / 1e6,
            load(&s.batches),
            load(&s.draws),
            load(&s.binds_skipped),
            load(&s.presented),
            load(&s.dropped),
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
    index_buffer: vk::Buffer,
    /// The push constants last pushed with the draws' layout: they stay valid across draws
    /// and pipeline binds of that layout (Vulkan: compatible push constant ranges), so a draw
    /// with the same bytes pushes nothing. Other commands (copies, depth packing) push with
    /// their own layouts inside `Op::Commands`, which resets `Bound`
    push: Option<[u8; PUSH_BYTES]>,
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
    bound: Bound,
    presenter: Option<Presenter>,
    /// The swapchain image the command buffer being recorded blits into
    pending: Option<Pending>,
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
            bound: Bound::default(),
            presenter: None,
            pending: None,
            acquired: VecDeque::new(),
            began: Instant::now(),
            last_present: None,
        }
    }

    fn run(&mut self, op: Op) {
        use crate::stall::Op as Doing;
        crate::stall::recorder_does(match &op {
            Op::Begin(..) => Doing::Begin,
            Op::Commands(_) | Op::Early(_) => Doing::Commands,
            Op::Draw(_) => Doing::Draw,
            Op::Submit { .. } => Doing::Submit,
            Op::Present(_) => Doing::Present,
            Op::Window { .. } => Doing::Window,
            Op::Host(_) | Op::Sync(_) => Doing::Host,
        });
        match op {
            Op::Begin(command, early) => {
                self.early = early;
                self.early_open = false;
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
                        self.shared
                            .fail(format!("begin early command buffer: {error}"));
                        return;
                    }
                    self.early_open = true;
                }
                commands(&self.device.device, self.early);
            }
            Op::Commands(commands) => {
                commands(&self.device.device, self.command);
                // They may have bound anything
                self.bound = Bound::default();
            }
            Op::Draw(draw) => self.draw(&draw),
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
        if let Err(error) = result {
            self.shared.fail(format!("begin command buffer: {error}"));
        }
    }

    fn draw(&mut self, op: &DrawOp) {
        use crate::pipeline_pool::PipelineRef;
        let pipeline = match &op.pipeline {
            PipelineRef::Ready(pipeline) => Ok(*pipeline),
            PipelineRef::Pending(pending) if op.allow_async => match pending.try_get() {
                Some(made) => made,
                None => {
                    self.shared
                        .pipeline_async_skipped
                        .fetch_add(1, Ordering::Relaxed);
                    return;
                }
            },
            PipelineRef::Pending(pending) => {
                let began = Instant::now();
                crate::stall::recorder_does(crate::stall::Op::Pipeline);
                let made = pending.wait();
                crate::stall::recorder_does(crate::stall::Op::Draw);
                let waited = began.elapsed().as_nanos() as u64;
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
            }
        };
        let pipeline = match pipeline {
            Ok(pipeline) => pipeline,
            Err(reason) => {
                if self
                    .shared
                    .pipeline_failures
                    .fetch_add(1, Ordering::Relaxed)
                    == 0
                {
                    self.shared
                        .note(format!("draw left out: pipeline not made: {reason}"));
                }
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
            if self.bound.textures != Some(op.textures) {
                match &op.textures {
                    DrawTextures::Set(set) => device.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        op.layout,
                        op.textures_index,
                        &[*set],
                        &[],
                    ),
                    DrawTextures::Push(views) => {
                        let image_infos: [vk::DescriptorImageInfo;
                            crate::renderer::TEXTURE_SLOTS as usize] =
                            std::array::from_fn(|slot| {
                                vk::DescriptorImageInfo::default()
                                    .sampler(views[slot].1)
                                    .image_view(views[slot].0)
                                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            });
                        let writes: [vk::WriteDescriptorSet;
                            crate::renderer::TEXTURE_SLOTS as usize] =
                            std::array::from_fn(|slot| {
                                vk::WriteDescriptorSet::default()
                                    .dst_binding(crate::shader::BINDING_FIRST_TEXTURE + slot as u32)
                                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                                    .image_info(std::slice::from_ref(&image_infos[slot]))
                            });
                        let push = self
                            .device
                            .push_descriptor
                            .as_ref()
                            .expect("push textures with push descriptors on");
                        push.cmd_push_descriptor_set(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            op.layout,
                            op.textures_index,
                            &writes,
                        );
                    }
                }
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
            // Bound once per buffer; each draw starts at its own first index
            if self.bound.index_buffer != op.index_buffer {
                device.cmd_bind_index_buffer(command, op.index_buffer, 0, vk::IndexType::UINT32);
                self.bound.index_buffer = op.index_buffer;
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
                    device.cmd_draw_indexed(command, op.index_count, 1, op.first_index, 0, 0);
                    (fp.cmd_end_transform_feedback_ext)(
                        command,
                        0,
                        1,
                        &capture.counters,
                        &capture.counter_offset,
                    );
                }
                _ => device.cmd_draw_indexed(command, op.index_count, 1, op.first_index, 0, 0),
            }
        }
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
        let pending = self.pending.take();
        // SAFETY: the command buffer this thread recorded; its resources live until the fence
        let early_open = std::mem::take(&mut self.early_open);
        let result = unsafe {
            let early = if early_open {
                device.end_command_buffer(self.early)
            } else {
                Ok(())
            };
            early
                .and_then(|()| device.end_command_buffer(self.command))
                .and_then(|()| {
                    let both = [self.early, self.command];
                    let commands = if early_open { &both[..] } else { &both[1..] };
                    let (waits_buf, signals_buf, sem_count) = match &pending {
                        Some(p) => ([p.acquired], [p.rendered], 1),
                        None => ([vk::Semaphore::null()], [vk::Semaphore::null()], 0),
                    };
                    let stages = [vk::PipelineStageFlags::TRANSFER];
                    device.queue_submit(
                        self.device.queue,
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
            self.shared.fail(format!("submission {number}: {error}"));
            crate::stall::log(&format!("submission {number} failed: {error}"));
            // The fence still signals (an empty submission), so the GPU thread waiting for it
            // goes on and sees the error instead of waiting forever
            // SAFETY: the fence is unsignaled and belongs to no other submission
            let _ = unsafe { device.queue_submit(self.device.queue, &[], fence) };
            self.shared.note_submitted(number);
            return;
        }
        self.shared.note_submitted(number);
        if let (Some(pending), Some(presenter)) = (pending, self.presenter.as_mut()) {
            presenter.present(&self.device, &pending);
            self.shared
                .presented
                .store(presenter.presented, Ordering::Relaxed);
            let now = Instant::now();
            if let Some(last) = self.last_present.replace(now) {
                self.note_gap(now.duration_since(last).as_secs_f64() * 1e3, now);
            }
            self.acquired.push_back((number, pending.acquired));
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
            presenter.remake(&self.device, op.fallback);
            eprintln!(
                "swapchain made again: {}x{} (frame {}x{})",
                presenter.extent.width, presenter.extent.height, op.width, op.height
            );
            self.shared
                .remakes
                .store(presenter.remakes, Ordering::Relaxed);
            if presenter.stale {
                return;
            }
        }
        let Some(pending) = presenter.acquire(&self.device) else {
            self.shared
                .dropped
                .store(presenter.dropped, Ordering::Relaxed);
            return;
        };
        let (target, extent) = (presenter.images[pending.index as usize], presenter.extent);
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
        self.pending = Some(pending);
    }

    fn set_window(&mut self, changes: u64, window: Option<usize>) {
        self.drop_presenter();
        self.presenter = window.and_then(|window| Presenter::new(&self.device, window));
        crate::present::set_active(changes, self.presenter.is_some());
        self.shared
            .presenting
            .store(self.presenter.is_some(), Ordering::Release);
        if let Some(presenter) = &self.presenter {
            let line = format!(
                "presenting through a swapchain of {} images, {}x{}, {}",
                presenter.images.len(),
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
        if let Some(mut presenter) = self.presenter.take() {
            presenter.destroy(&self.device);
        }
        // SAFETY: the queue is idle (destroy waited; without a presenter none were acquired
        // since the last one went)
        unsafe {
            let _ = self.device.device.queue_wait_idle(self.device.queue);
            for (_, semaphore) in self.acquired.drain(..) {
                self.device.device.destroy_semaphore(semaphore, None);
            }
        }
        self.pending = None;
    }

    fn destroy(&mut self) {
        self.drop_presenter();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
