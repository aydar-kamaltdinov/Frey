// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Opt-in cold pipeline timelines (FREY_PIPELINE_TRACE=1). Build and recorder lines share an
//! ID. Times in seconds use the freeze journal clock; durations in milliseconds overlap it.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ash::vk;
use frey_gpu::renderer::pipeline_trace_enabled;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Worker,
    Link,
}

impl Kind {
    fn waiting_for(self) -> &'static str {
        match self {
            Self::Worker => "queue",
            Self::Link => "dependencies",
        }
    }
}

pub(super) struct Trace {
    id: u64,
    kind: Kind,
    requested: Instant,
    queued: OnceLock<Instant>,
    began: OnceLock<Instant>,
    finished: OnceLock<Instant>,
}

impl Trace {
    pub(super) fn new(kind: Kind) -> Option<Box<Self>> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        pipeline_trace_enabled().then(|| {
            Box::new(Self {
                id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
                kind,
                requested: Instant::now(),
                queued: OnceLock::new(),
                began: OnceLock::new(),
                finished: OnceLock::new(),
            })
        })
    }

    pub(super) fn queue(&self) {
        let _ = self.queued.set(Instant::now());
    }

    fn waiting_for(&self) -> &'static str {
        if self.queued.get().is_some() {
            "queue"
        } else {
            self.kind.waiting_for()
        }
    }

    pub(super) fn begin(&self, at: Instant) {
        let _ = self.began.set(at);
    }

    pub(super) fn finish(&self) {
        let _ = self.finished.set(Instant::now());
    }

    pub(super) fn built(&self, describe: &str, vulkan: Option<VulkanTiming>) {
        let (Some(&began), Some(&finished)) = (self.began.get(), self.finished.get()) else {
            return;
        };
        let finished_s = journal_seconds(finished);
        let waiting_since = self.queued.get().copied().unwrap_or(self.requested);
        let queue = began.saturating_duration_since(waiting_since);
        let build = finished.saturating_duration_since(began);
        let driver = vulkan.map_or_else(String::new, VulkanTiming::describe);
        eprintln!(
            "pipeline trace build #{} finished_s={finished_s:.6} {}_ms={:.3} build_ms={:.3}{driver} {describe}",
            self.id,
            self.waiting_for(),
            millis(queue),
            millis(build),
        );
    }

    pub(super) fn waited(&self, began: Instant, ended: Instant) {
        let finished = self.finished.get().copied().unwrap_or(ended);
        let started = self.began.get().copied().unwrap_or(finished);
        let [queue, build, wake] = wait_intervals(began, ended, started, finished);
        let began_s = journal_seconds(began);
        eprintln!(
            "pipeline trace recorder #{} start_s={began_s:.6} wait_ms={:.3} {}_ms={:.3} build_ms={:.3} wake_ms={:.3}",
            self.id,
            millis(ended.saturating_duration_since(began)),
            self.waiting_for(),
            millis(queue),
            millis(build),
            millis(wake),
        );
    }
}

/// Both the recorder totals and the detailed trace use the same interval. In particular,
/// writing a trace to a slow sink can block the recorder after the pipeline is already ready.
pub(super) fn measure_wait<T>(
    now: impl Fn() -> Instant,
    wait: impl FnOnce() -> T,
    report: impl FnOnce(Instant, Instant),
) -> (T, Duration) {
    let began = now();
    let result = wait();
    let ended = now();
    report(began, ended);
    (result, ended.duration_since(began))
}

fn wait_intervals(
    wait_start: Instant,
    wait_end: Instant,
    build_start: Instant,
    build_end: Instant,
) -> [Duration; 3] {
    let build_end = build_end.clamp(wait_start, wait_end);
    let build_start = build_start.clamp(wait_start, build_end);
    [
        build_start - wait_start,
        build_end - build_start,
        wait_end - build_end,
    ]
}

fn journal_seconds(at: Instant) -> f64 {
    frey_gpu::freeze_journal::seconds() - at.elapsed().as_secs_f64()
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

const MAX_STAGES: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct VulkanTiming {
    began: Instant,
    elapsed: Duration,
    pipeline: vk::PipelineCreationFeedback,
    stages: [vk::PipelineCreationFeedback; MAX_STAGES],
    stage_count: usize,
}

impl VulkanTiming {
    fn describe(self) -> String {
        let began_s = journal_seconds(self.began);
        let mut output = format!(" vk_start_s={began_s:.6} vk_ms={:.3}", millis(self.elapsed));
        let valid = |feedback: vk::PipelineCreationFeedback| {
            feedback
                .flags
                .contains(vk::PipelineCreationFeedbackFlags::VALID)
        };
        if valid(self.pipeline) {
            let cache_hit = self
                .pipeline
                .flags
                .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
            let duration = millis(Duration::from_nanos(self.pipeline.duration));
            let _ = write!(
                output,
                " vk_reported_ms={duration:.3} vk_cache_hit={cache_hit}"
            );
        }
        for (index, &stage) in self.stages[..self.stage_count].iter().enumerate() {
            if valid(stage) {
                let duration = millis(Duration::from_nanos(stage.duration));
                let _ = write!(output, " vk_stage_{index}_ms={duration:.3}");
            }
        }
        output
    }
}

#[derive(Clone, Copy)]
struct Capture {
    active: bool,
    timing: Option<VulkanTiming>,
}

thread_local! {
    // Scope is one worker job. The existing build callback needs no instrumentation argument
    // and feedback stays on the worker until the result can be published to the recorder.
    static CAPTURE: Cell<Capture> = const { Cell::new(Capture { active: false, timing: None }) };
}

pub(super) fn capture_vulkan<T>(make: impl FnOnce() -> T) -> (T, Option<VulkanTiming>) {
    CAPTURE.set(Capture {
        active: true,
        timing: None,
    });
    let result = make();
    let completed = CAPTURE.replace(Capture {
        active: false,
        timing: None,
    });
    (result, completed.timing)
}

/// Shader libraries already request feedback. Reuse it for the same per-job
/// trace as monolithic pipelines without adding a second Vulkan pNext node.
pub(crate) fn record_shader_part(
    began: Instant,
    elapsed: Duration,
    pipeline: vk::PipelineCreationFeedback,
    stage: vk::PipelineCreationFeedback,
) {
    if !CAPTURE.get().active {
        return;
    }
    let mut stages = [vk::PipelineCreationFeedback::default(); MAX_STAGES];
    stages[0] = stage;
    CAPTURE.set(Capture {
        active: true,
        timing: Some(VulkanTiming {
            began,
            elapsed,
            pipeline,
            stages,
            stage_count: 1,
        }),
    });
}

/// Creates a pipeline and requests Vulkan 1.3 feedback for diagnostically traced worker jobs.
/// The stage feedback indices follow the order of the stages in the create info.
///
/// # Safety
/// The device, cache and create info must satisfy the requirements of vkCreateGraphicsPipelines.
pub(crate) unsafe fn create_graphics_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    info: vk::GraphicsPipelineCreateInfo,
) -> Result<vk::Pipeline, String> {
    let result = if pipeline_trace_enabled() && CAPTURE.get().active {
        let mut pipeline = vk::PipelineCreationFeedback::default();
        let mut stages = [vk::PipelineCreationFeedback::default(); MAX_STAGES];
        // We can still diagnose total driver duration if a future pipeline has more stages.
        let stage_count = match info.stage_count as usize {
            count if count <= MAX_STAGES => count,
            _ => 0,
        };
        let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut pipeline)
            .pipeline_stage_creation_feedbacks(&mut stages[..stage_count]);
        let info = info.push_next(&mut feedback);
        let began = Instant::now();
        // SAFETY: the caller supplies valid objects. Feedback storage lives through this call.
        let result = unsafe { device.create_graphics_pipelines(cache, &[info], None) };
        CAPTURE.set(Capture {
            active: true,
            timing: Some(VulkanTiming {
                began,
                elapsed: began.elapsed(),
                pipeline,
                stages,
                stage_count,
            }),
        });
        result
    } else {
        // SAFETY: the caller supplies valid objects and create info.
        unsafe { device.create_graphics_pipelines(cache, &[info], None) }
    };
    result
        .map(|pipelines| pipelines[0])
        .map_err(|(_, error)| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_feedback_is_scoped_to_a_single_job() {
        let record = || {
            record_shader_part(
                Instant::now(),
                Duration::from_millis(7),
                vk::PipelineCreationFeedback::default(),
                vk::PipelineCreationFeedback::default(),
            )
        };
        record();
        assert!(capture_vulkan(|| ()).1.is_none());
        let timing = capture_vulkan(record).1.unwrap();
        assert_eq!(timing.elapsed, Duration::from_millis(7));
        assert_eq!(timing.stage_count, 1);
        assert!(capture_vulkan(|| ()).1.is_none());
    }

    #[test]
    fn recorder_wait_excludes_time_spent_reporting_it() {
        let start = Instant::now();
        let clock = Cell::new(start);
        let ready = start + Duration::from_millis(1);
        let reported = ready + Duration::from_millis(2);
        let (result, elapsed) = measure_wait(
            || clock.get(),
            || {
                clock.set(ready);
                42
            },
            |began, ended| {
                assert_eq!((began, ended), (start, ready));
                clock.set(reported);
            },
        );
        assert_eq!(result, 42);
        assert_eq!(clock.get(), reported);
        assert_eq!(elapsed, ready - start);
    }

    #[test]
    fn partitions_only_the_part_of_compilation_the_recorder_waited_for() {
        let start = Instant::now();
        let at = |milliseconds| start + Duration::from_millis(milliseconds);
        let durations = |values: [u64; 3]| values.map(Duration::from_millis);
        assert_eq!(
            wait_intervals(at(1), at(10), at(3), at(9)),
            durations([2, 6, 1])
        );
        assert_eq!(
            wait_intervals(at(3), at(10), at(1), at(8)),
            durations([0, 5, 2])
        );
        assert_eq!(
            wait_intervals(at(8), at(10), at(1), at(4)),
            durations([0, 0, 2])
        );
    }
}
