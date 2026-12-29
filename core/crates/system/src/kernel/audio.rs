// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The kernel's audio state. XMA decoding is in `memory::xma_decoder`, its kernel calls in
//! `hle::xboxkrnl::xma`. The output queue below carries the guest mix to the host.

use frey_gpu::fast_hash::FastMap as HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// The guest's sound on its way to the host: interleaved stereo PCM16 at 48 kHz, taken by
/// the host's output stream when it needs more (the emulation never waits for
/// it; the stream plays silence for what has not come yet).
#[derive(Default)]
pub struct AudioOutput {
    samples: std::sync::Mutex<std::collections::VecDeque<i16>>,
    /// The frame period being mixed from the render clients (`mix_frame`)
    mixer: std::sync::Mutex<FrameMixer>,
    /// Render clients registered (XAudioRegisterRenderDriverClient), each sending one frame
    /// a period
    clients: std::sync::atomic::AtomicUsize,
    wanted: std::sync::atomic::AtomicBool,
    counters: OutputCounters,
}

#[derive(Default)]
struct OutputCounters {
    produced: AtomicU64,
    consumed: AtomicU64,
    requested: AtomicU64,
    silence_empty: AtomicU64,
    silence_lock: AtomicU64,
    overflow_discarded: AtomicU64,
    /// Host requests that got some silence after the guest's first samples (each one a
    /// possible click), and those refused whole by the lock
    gaps: AtomicU64,
    lock_gaps: AtomicU64,
    /// Samples queued when the host asked, after the guest's first samples: the sum (for the
    /// mean), the least, and the requests counted
    queued_sum: AtomicU64,
    queued_least: AtomicU64,
    requests: AtomicU64,
    fast_frames_submitted: AtomicU64,
}

/// Session totals in individual PCM16 samples (both stereo channels counted).
/// Read without the queue lock; concurrent callbacks may advance between counter loads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioOutputStats {
    /// Samples accepted from the guest while host output is wanted, including overflow.
    pub produced: u64,
    /// Queued samples supplied to the host, excluding inserted silence.
    pub consumed: u64,
    pub requested: u64,
    pub silence_empty: u64,
    pub silence_lock: u64,
    pub overflow_discarded: u64,
    pub gaps: u64,
    pub lock_gaps: u64,
    pub queued_sum: u64,
    pub queued_least: u64,
    pub requests: u64,
}

/// Interleaved stereo samples in one render frame (256 a channel)
pub const FRAME_STEREO_SAMPLES: usize = 512;

/// One period's frames of the render clients, summed: the console mixes what every client
/// sends. Far Cry 3 keeps three clients at once; queued one after another their frames
/// played two to three times too fast, as a hiss. Every client's period starts on the same
/// grid (`xaudio::wait_for_frame`), so a client's next frame begins the next period
#[derive(Default)]
struct FrameMixer {
    /// The period's interleaved stereo sum (FRAME_STEREO_SAMPLES once a frame came)
    sum: Vec<f32>,
    /// The clients (driver handles) whose frame is in `sum`
    contributed: Vec<u32>,
}

/// Samples kept at most (both channels): 200 ms; older ones are dropped, so a stalled host
/// stream does not build up latency
const KEPT_SAMPLES: usize = 48_000 * 2 / 5;

impl AudioOutput {
    pub fn stats(&self) -> AudioOutputStats {
        AudioOutputStats {
            produced: self.counters.produced.load(Ordering::Relaxed),
            consumed: self.counters.consumed.load(Ordering::Relaxed),
            requested: self.counters.requested.load(Ordering::Relaxed),
            silence_empty: self.counters.silence_empty.load(Ordering::Relaxed),
            silence_lock: self.counters.silence_lock.load(Ordering::Relaxed),
            overflow_discarded: self.counters.overflow_discarded.load(Ordering::Relaxed),
            gaps: self.counters.gaps.load(Ordering::Relaxed),
            lock_gaps: self.counters.lock_gaps.load(Ordering::Relaxed),
            queued_sum: self.counters.queued_sum.load(Ordering::Relaxed),
            queued_least: self.counters.queued_least.load(Ordering::Relaxed),
            requests: self.counters.requests.load(Ordering::Relaxed),
        }
    }

    /// Host side: whether an output stream takes the sound (nothing is kept otherwise).
    pub fn set_wanted(&self, wanted: bool) {
        self.wanted
            .store(wanted, std::sync::atomic::Ordering::Relaxed);
        if !wanted {
            self.lock().clear();
        }
    }

    pub fn wanted(&self) -> bool {
        self.wanted.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, std::collections::VecDeque<i16>> {
        self.samples
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Counts a host audio frame submitted via the lock-free worker fast path.
    pub(crate) fn note_fast_frame_submitted(&self) {
        self.counters
            .fast_frames_submitted
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Drains fast-submitted frame counts into `Audio::frames_submitted` once workers join.
    pub(crate) fn take_fast_frames_submitted(&self) -> u64 {
        self.counters
            .fast_frames_submitted
            .swap(0, Ordering::Relaxed)
    }

    /// The number of registered render clients (`mix_frame` waits for each one's frame)
    pub fn set_clients(&self, clients: usize) {
        self.clients.store(clients, Ordering::Relaxed);
    }

    /// Called between executables, with guest workers stopped. The host stream
    /// stays open, but the new executable may reuse the same driver handles.
    pub fn reset_for_launch(&self) {
        let mut mixer = self.mixer.lock().unwrap_or_else(|p| p.into_inner());
        mixer.sum.clear();
        mixer.contributed.clear();
        self.set_clients(0);
        self.lock().clear();
    }

    /// Guest side: render client `driver`'s frame (stereo, -1..1). The period's mix goes out
    /// once every registered client has sent its frame, or when one sends its next period's
    /// first (a client that skips a period adds silence to it)
    pub fn mix_frame(&self, driver: u32, frame: &[f32; FRAME_STEREO_SAMPLES]) {
        let mut mixer = self.mixer.lock().unwrap_or_else(|p| p.into_inner());
        if mixer.contributed.contains(&driver) {
            self.flush_mix(&mut mixer);
        }
        mixer.sum.resize(FRAME_STEREO_SAMPLES, 0.0);
        for (sum, sample) in mixer.sum.iter_mut().zip(frame) {
            *sum += sample;
        }
        mixer.contributed.push(driver);
        if mixer.contributed.len() >= self.clients.load(Ordering::Relaxed) {
            self.flush_mix(&mut mixer);
        }
    }

    fn flush_mix(&self, mixer: &mut FrameMixer) {
        let pcm = |value: f32| (value.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        let mut stereo = [0i16; FRAME_STEREO_SAMPLES];
        for (out, sum) in stereo.iter_mut().zip(&mixer.sum) {
            *out = pcm(*sum);
        }
        mixer.sum.fill(0.0);
        mixer.contributed.clear();
        self.push_slice(&stereo);
    }

    /// Guest side: interleaved stereo samples from an already-mixed slice (zero heap alloc).
    pub fn push_slice(&self, mixed: &[i16]) {
        if !self.wanted() {
            return;
        }
        let mut queue = self.lock();
        queue.extend(mixed.iter().copied());
        let excess = queue.len().saturating_sub(KEPT_SAMPLES);
        let dropped = excess.next_multiple_of(2).min(queue.len());
        queue.drain(..dropped);
        drop(queue);
        self.counters
            .produced
            .fetch_add(mixed.len() as u64, Ordering::Relaxed);
        self.counters
            .overflow_discarded
            .fetch_add(dropped as u64, Ordering::Relaxed);
    }

    /// Guest side: interleaved stereo samples.
    pub fn push(&self, samples: impl IntoIterator<Item = i16>) {
        if !self.wanted() {
            return;
        }
        let mixed: Vec<i16> = samples.into_iter().collect();
        self.push_slice(&mixed);
    }

    /// Counts a host request for `asked` samples that found `queued`, once the guest has
    /// produced any: before that the silence is the title starting up, not a gap
    fn note_request(&self, queued: usize, asked: usize) {
        if self.counters.produced.load(Ordering::Relaxed) == 0 {
            return;
        }
        let first = self.counters.requests.fetch_add(1, Ordering::Relaxed) == 0;
        self.counters
            .queued_sum
            .fetch_add(queued as u64, Ordering::Relaxed);
        if first {
            self.counters
                .queued_least
                .store(queued as u64, Ordering::Relaxed);
        } else {
            self.counters
                .queued_least
                .fetch_min(queued as u64, Ordering::Relaxed);
        }
        if queued < asked {
            self.counters.gaps.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Host side: fills `out` with the oldest samples, the rest with silence; returns how
    /// many there were.
    pub fn pull(&self, out: &mut [i16]) -> usize {
        self.counters
            .requested
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        // The audio callback never waits: while the guest side holds the lock (a copy) this
        // buffer is silence
        let mut queue = match self.samples.try_lock() {
            Ok(queue) => queue,
            Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                out.fill(0);
                self.counters
                    .silence_lock
                    .fetch_add(out.len() as u64, Ordering::Relaxed);
                self.counters.lock_gaps.fetch_add(1, Ordering::Relaxed);
                return 0;
            }
        };
        self.note_request(queue.len(), out.len());
        let count = out.len().min(queue.len());
        for (slot, sample) in out.iter_mut().zip(queue.drain(..count)) {
            *slot = sample;
        }
        out[count..].fill(0);
        drop(queue);
        self.counters
            .consumed
            .fetch_add(count as u64, Ordering::Relaxed);
        self.counters
            .silence_empty
            .fetch_add((out.len() - count) as u64, Ordering::Relaxed);
        count
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;

    #[test]
    fn empty_and_partial_pulls_count_only_inserted_silence() {
        let output = AudioOutput::default();
        output.set_wanted(true);
        let mut samples = [99; 6];
        assert_eq!(output.pull(&mut samples), 0);
        assert_eq!(samples, [0; 6]);
        output.push([11, 12, 13, 14]);
        assert_eq!(output.pull(&mut samples), 4);
        assert_eq!(samples, [11, 12, 13, 14, 0, 0]);
        assert_eq!(
            output.stats(),
            AudioOutputStats {
                produced: 4,
                consumed: 4,
                requested: 12,
                silence_empty: 8,
                // The first pull came before any sample (the title starting up: not a gap); the
                // second found 4 of the 6 asked
                gaps: 1,
                queued_sum: 4,
                queued_least: 4,
                requests: 1,
                ..Default::default()
            }
        );
    }

    #[test]
    fn contended_pull_does_not_wait_or_consume_queued_samples() {
        let output = AudioOutput::default();
        output.set_wanted(true);
        output.push([11, 12]);
        let queue = output.lock();
        let mut samples = [99; 4];
        assert_eq!(output.pull(&mut samples), 0);
        assert_eq!(samples, [0; 4]);
        // Statistics remain readable while the queue lock is held too.
        assert_eq!(
            output.stats(),
            AudioOutputStats {
                produced: 2,
                requested: 4,
                silence_lock: 4,
                lock_gaps: 1,
                ..Default::default()
            }
        );
        drop(queue);
        assert_eq!(output.pull(&mut samples), 2);
        assert_eq!(samples, [11, 12, 0, 0]);
        assert_eq!(
            output.stats(),
            AudioOutputStats {
                produced: 2,
                consumed: 2,
                requested: 8,
                silence_empty: 2,
                silence_lock: 4,
                lock_gaps: 1,
                // The second request found 2 of the 4 asked
                gaps: 1,
                queued_sum: 2,
                queued_least: 2,
                requests: 1,
                ..Default::default()
            }
        );
    }

    #[test]
    fn overflow_discards_oldest_samples_and_keeps_the_existing_capacity() {
        let output = AudioOutput::default();
        output.set_wanted(true);
        output.push((0..KEPT_SAMPLES + 6).map(|sample| sample as i16));
        let mut samples = vec![0; KEPT_SAMPLES];
        assert_eq!(output.pull(&mut samples), KEPT_SAMPLES);
        assert!(samples
            .iter()
            .copied()
            .eq((6..KEPT_SAMPLES + 6).map(|sample| sample as i16)));
        assert_eq!(
            output.stats(),
            AudioOutputStats {
                produced: (KEPT_SAMPLES + 6) as u64,
                consumed: KEPT_SAMPLES as u64,
                requested: KEPT_SAMPLES as u64,
                overflow_discarded: 6,
                // One request after the first samples, met in full
                queued_sum: KEPT_SAMPLES as u64,
                queued_least: KEPT_SAMPLES as u64,
                requests: 1,
                ..Default::default()
            }
        );
    }
}

#[derive(Default)]
pub struct Audio {
    /// Mixed frames the title submits, for the host's output stream
    pub output: std::sync::Arc<AudioOutput>,
    /// Shared callback loop, installed once on first registration.
    pub render_stub: u32,
    /// Driver handle → the thread's private callback and context (r31).
    pub render_clients: HashMap<u32, u32>,
    /// Per render client (its client block): when its next frame is due (FILETIME)
    pub frame_deadlines: crate::address_map::AddressMap<u64>,
    /// Audio frames the render clients were called back for
    pub frames_called: u64,
    /// Frames the title submitted (XAudioSubmitRenderDriverFrame)
    pub frames_submitted: u64,
    /// Frames the title came back for after they were already due (it had mixed the previous
    /// one for longer than a frame lasts), the longest such delay in FILETIME ticks, and the
    /// times the schedule fell so far behind that it restarted from now
    pub frames_late: u64,
    pub latest_frame_ticks: u64,
    pub schedule_restarts: u64,
    /// Number of client periods skipped when moving the deadline forward.
    pub skipped_periods: u64,
    pub recent_restarts: std::collections::VecDeque<String>,
}

#[cfg(test)]
mod mixer_tests {
    use super::*;

    #[test]
    fn launching_another_executable_discards_queued_audio_and_an_unfinished_mix() {
        let output = AudioOutput::default();
        output.set_wanted(true);
        output.set_clients(2);
        let quarter = [0.25; FRAME_STEREO_SAMPLES];
        output.mix_frame(1, &quarter);
        output.mix_frame(2, &quarter);
        output.mix_frame(1, &quarter);
        assert_eq!(output.stats().produced, FRAME_STEREO_SAMPLES as u64);

        output.reset_for_launch();
        assert!(output.wanted());
        assert_eq!(output.clients.load(Ordering::Relaxed), 0);
        output.set_clients(1);
        output.mix_frame(1, &[0.0; FRAME_STEREO_SAMPLES]);
        let mut samples = [-1; FRAME_STEREO_SAMPLES * 2];
        assert_eq!(output.pull(&mut samples), FRAME_STEREO_SAMPLES);
        assert!(samples.iter().all(|&sample| sample == 0));
    }

    #[test]
    fn frames_of_several_clients_are_summed_into_one_period() {
        let output = AudioOutput::default();
        output.set_wanted(true);
        output.set_clients(2);
        let quarter = [0.25f32; FRAME_STEREO_SAMPLES];
        output.mix_frame(1, &quarter);
        assert_eq!(output.stats().produced, 0, "waits for the second client");
        output.mix_frame(2, &quarter);
        assert_eq!(output.stats().produced, FRAME_STEREO_SAMPLES as u64);
        // A client sending its next period's frame closes the open one alone
        output.mix_frame(1, &quarter);
        output.mix_frame(1, &quarter);
        assert_eq!(output.stats().produced, 2 * FRAME_STEREO_SAMPLES as u64);
        let mut out = [0i16; 2 * FRAME_STEREO_SAMPLES];
        output.pull(&mut out);
        assert_eq!(out[0], (0.5 * i16::MAX as f32) as i16);
        assert_eq!(out[FRAME_STEREO_SAMPLES], (0.25 * i16::MAX as f32) as i16);
    }
}
