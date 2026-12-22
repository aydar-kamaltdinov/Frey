// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The audio render driver (XAudioRegisterRenderDriverClient and friends).
//!
//! A title registers a callback `{function, context}`; the console's driver calls it once per
//! audio frame (256 samples at 48 kHz = 5.33 ms) and the title submits each mixed frame with
//! XAudioSubmitRenderDriverFrame. We keep that rhythm with a system guest thread running a small
//! stub, so the title's audio engine advances; submitted frames go to the host's output
//! (`kernel::audio::AudioOutput`), mixed down to stereo.
//!
//! All client threads execute the same code. Each has its own r31 pointing to
//! its client block, so replacing a client never rewrites executable memory.
//!
//! The callback gets the address of the context word in the driver's copy of the callback
//! block, not the context itself: Beyond Good & Evil HD's callback (82765410) loads its object
//! from `0(r3)`, and its registered context is that object's address (the word there is a
//! vtable). NFS MW's callback ignores r3.
//!
//! Signature from NFS 8285BDAC: (XAUDIO_CALLBACK*, PVOID* driver) → status (>= 0 success).

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::scheduler::{Wait, WaitKind};
use crate::loader::SC;
use crate::system::create_thread;

/// FILETIME ticks of one render frame: 256 / 48000 s
const FRAME_TICKS: u64 = 53_333;
/// The client thread's loop: `sc` (wait for the next frame, `wait_for_frame`), `sc` (end if
/// the title unregistered the client meanwhile, `end_if_unregistered`), then the callback with
/// its context and back to the top
const STUB: [u32; 7] = [
    SC,
    SC,
    0x819F_0000, // lwz r12, 0(r31): the callback
    0x387F_0004, // addi r3, r31, 4: its context's address
    0x7D89_03A6, // mtctr r12
    0x4E80_0421, // bctrl
    0x4BFF_FFE8, // b -24: the top
];
/// Where the stub's second `sc` lies
const STUB_CHECK_OFFSET: u32 = 4;
/// Guest register holding the client block in the stub
const CLIENT_REGISTER: usize = 31;
/// Base of driver handles given to titles
const DRIVER_HANDLE_BASE: u32 = 0x4155_0000;
const STUB_STACK_SIZE: u32 = 0x4000;
/// The priority of a client's thread: above every thread of the title on its processor, so it
/// runs as soon as its wait ends. Our choice: no document found states the priority (or the
/// hardware thread) of the console's thread that calls a render driver client
/// (docs/reference/scheduling). 31 is NT's highest level; titles set small increments.
/// Far Cry 3 frees a client's buffer 0.7 ms after its mixer wakes the client's thread and
/// counts on the copy having been made by then.
const CLIENT_PRIORITY: i32 = 31;

/// Frames the schedule may fall behind before it restarts from now (instead of calling the
/// title back in a burst)
const MAX_FRAMES_BEHIND: u64 = 8;
const RESTARTS_KEPT: usize = 16;

/// Both deadlines lie on the same grid. Moving to the new deadline skips
/// the old slot and all intervening slots, even if we only just missed one.
fn skipped_periods(deadline: u64, now: u64) -> u64 {
    if deadline + MAX_FRAMES_BEHIND * FRAME_TICKS < now {
        (now - deadline).div_ceil(FRAME_TICKS)
    } else {
        0
    }
}

#[test]
fn a_restart_counts_only_periods_actually_skipped() {
    let due = 12 * FRAME_TICKS;
    let limit = due + MAX_FRAMES_BEHIND * FRAME_TICKS;
    assert_eq!(skipped_periods(due, due - 1), 0);
    assert_eq!(skipped_periods(due, limit), 0);
    assert_eq!(skipped_periods(due, limit + 1), 9);
    assert_eq!(skipped_periods(due, limit + FRAME_TICKS), 9);
    assert_eq!(skipped_periods(due, limit + FRAME_TICKS + 1), 10);
}

fn trace_callback(call: &mut Call, skipped: u64, late: u64) {
    let current = call.current_thread();
    let Some(thread) = call.kernel.scheduler.by_kthread(current) else {
        return;
    };
    let Some(stats) = thread.wait_stats.as_deref_mut() else {
        return;
    };
    if skipped != 0 {
        let recent = &mut call.kernel.audio.recent_restarts;
        if recent.len() == RESTARTS_KEPT {
            recent.pop_front();
        }
        let at = frey_gpu::freeze_journal::seconds();
        let id = thread.block.id;
        let late_ms = late as f64 / 10_000.0;
        recent.push_back(format!("  {at:.3} s t{id} late {late_ms:.2} ms, skipped {skipped} periods, last cycle: {stats}"));
    }
    *stats = Default::default();
}

/// Internal call at the top of the stub: wait until the next audio frame. Frames are due on a
/// fixed schedule (the previous deadline + one frame): waiting a frame from the call drifted
/// late by the scheduling latency each time (177 frames/s instead of 187.5 — the title's audio
/// clock, which its movie player follows, ran slow).
pub fn wait_for_frame(call: &mut Call) -> Result<Outcome, Failure> {
    dump_xma_contexts(call)?;
    let client = call.state.gpr[CLIENT_REGISTER] as u32;
    let now = call.kernel.clock.system_time();
    let previous = call.kernel.audio.frame_deadlines.get(&client).copied();
    // Every client's periods start on one grid, as the console's audio driver calls all its
    // clients for each frame (their frames are mixed per period, `AudioOutput::mix_frame`)
    let on_grid = now.next_multiple_of(FRAME_TICKS);
    let mut deadline = previous.map_or(on_grid, |due| due + FRAME_TICKS);
    if deadline < now {
        let audio = &mut call.kernel.audio;
        audio.frames_late += 1;
        audio.latest_frame_ticks = audio.latest_frame_ticks.max(now - deadline);
    }
    let skipped = skipped_periods(deadline, now);
    trace_callback(call, skipped, now.saturating_sub(deadline));
    if skipped != 0 {
        deadline = on_grid;
        call.kernel.audio.skipped_periods += skipped;
        call.kernel.audio.schedule_restarts += 1;
    }
    call.kernel.audio.frame_deadlines.insert(client, deadline);
    call.kernel.audio.frames_called += 1;
    Ok(Outcome::Wait(Wait {
        objects: Vec::new(),
        kind: WaitKind::Delay,
        deadline: Some(deadline),
    }))
}

/// Internal call after the frame wait: a client the title unregistered while its thread waited
/// ends here, before a callback, so the title is never called back with a context it has freed
/// (Far Cry 3 frees and reuses one)
pub fn end_if_unregistered(call: &mut Call) -> Result<Outcome, Failure> {
    let client = call.state.gpr[CLIENT_REGISTER] as u32;
    let registered = call
        .kernel
        .audio
        .render_clients
        .values()
        .any(|&block| block == client);
    if registered {
        Ok(Outcome::Return(call.state.gpr[3]))
    } else {
        Ok(Outcome::ExitThread(0))
    }
}

/// XAudioRegisterRenderDriverClient(XAUDIO_CALLBACK*, PVOID* driver)
pub fn x_audio_register_render_driver_client(call: &mut Call) -> Result<Outcome, Failure> {
    let callback = call.argument_u32(0);
    let driver_out = call.argument_u32(1);
    let function = call.memory.read_u32(callback)?;
    let context = call.memory.read_u32(callback + 4)?;

    let client = call.data.allocate(call.memory, 8)?;
    call.memory.write_u32(client, function)?;
    call.memory.write_u32(client + 4, context)?;
    if call.kernel.audio.render_stub == 0 {
        let stub = super::sync::guest_stub(call, &STUB, "audio render")?;
        call.kernel.internal_calls.insert(stub, wait_for_frame);
        call.kernel
            .internal_calls
            .insert(stub + STUB_CHECK_OFFSET, end_if_unregistered);
        call.kernel.audio.render_stub = stub;
    }
    let stub = call.kernel.audio.render_stub;
    let index = create_thread(
        call.memory,
        call.data,
        call.kernel,
        STUB_STACK_SIZE,
        stub,
        &[],
        false,
    )?;
    let thread = &mut call.kernel.scheduler.threads[index];
    thread.state.gpr[CLIENT_REGISTER] = client as u64;
    thread.priority = CLIENT_PRIORITY;
    thread.wait_stats = Some(Default::default());
    let driver = DRIVER_HANDLE_BASE + thread.block.id;
    call.kernel.audio.render_clients.insert(driver, client);
    let clients = call.kernel.audio.render_clients.len();
    call.kernel.audio.output.set_clients(clients);
    call.kernel.log.push(format!(
        "audio client {driver:08X}: callback {function:08X} context {context:08X}"
    ));
    call.memory.write_u32(driver_out, driver)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XAudioUnregisterRenderDriverClient(driver): the client is called back no more; its thread
/// ends when its frame wait is over (`end_if_unregistered`). Ending it from here by its status
/// raced a worker running it: the status was written over and the thread went on calling back
pub fn x_audio_unregister_render_driver_client(call: &mut Call) -> Result<Outcome, Failure> {
    let driver = call.argument_u32(0);
    match call.kernel.audio.render_clients.remove(&driver) {
        Some(client) => {
            call.kernel.audio.frame_deadlines.remove(&client);
            call.kernel
                .log
                .push(format!("audio client {driver:08X}: unregistered"));
        }
        None => call.kernel.log.push(format!(
            "XAudioUnregisterRenderDriverClient: {driver:08X} is no client"
        )),
    }
    let clients = call.kernel.audio.render_clients.len();
    call.kernel.audio.output.set_clients(clients);
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// A submitted frame: 6 channels one after another, 256 big-endian floats each. Derived from
/// NFS MW's intro movie: channels 0 and 1 carry the stereo sound, 2-5 stay 0, and the
/// signal is continuous across frames only read this way. The order 5.1 (front left, front
/// right, center, low frequency, surround left, surround right) is the console's usual one,
/// unconfirmed by a title yet.
const FRAME_CHANNELS: u32 = 6;
const FRAME_SAMPLES: u32 = 256;
const CHANNEL_FRONT_LEFT: usize = 0;
const CHANNEL_FRONT_RIGHT: usize = 1;
const CHANNEL_CENTER: usize = 2;
const CHANNEL_SURROUND_LEFT: usize = 4;
const CHANNEL_SURROUND_RIGHT: usize = 5;
/// Center and surround channels go into both sides at -3 dB
const SIDE_MIX: f32 = std::f32::consts::FRAC_1_SQRT_2;

pub(crate) fn audio_dump_path() -> &'static Option<String> {
    static DUMP: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DUMP.get_or_init(|| std::env::var("FREY_AUDIO_DUMP").ok())
}

/// Mixes 6x256 big-endian float32 guest samples into stereo PCM16 on the stack and pushes
/// them to `output` without touching the kernel lock or heap.
pub(crate) fn submit_render_driver_frame(
    memory: &mut crate::memory::GuestMemory,
    output: &crate::kernel::audio::AudioOutput,
    driver: u32,
    samples: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    let dump = audio_dump_path();
    if !output.wanted() && dump.is_none() {
        return Ok(());
    }
    const FRAME_BYTES: usize = FRAME_CHANNELS as usize * FRAME_SAMPLES as usize * 4;
    let mut raw = [0u8; FRAME_BYTES];
    memory.read(samples, &mut raw)?;
    if let Some(path) = dump {
        use std::io::Write;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = file.write_all(&raw);
        }
    }
    if !output.wanted() {
        return Ok(());
    }
    let ch_stride = FRAME_SAMPLES as usize * 4;
    let sample_at = |ch: usize, i: usize| {
        let at = ch * ch_stride + i * 4;
        f32::from_be_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
    };
    let mut stereo = [0f32; crate::kernel::audio::FRAME_STEREO_SAMPLES];
    for i in 0..FRAME_SAMPLES as usize {
        let center = sample_at(CHANNEL_CENTER, i) * SIDE_MIX;
        let left = sample_at(CHANNEL_FRONT_LEFT, i)
            + center
            + sample_at(CHANNEL_SURROUND_LEFT, i) * SIDE_MIX;
        let right = sample_at(CHANNEL_FRONT_RIGHT, i)
            + center
            + sample_at(CHANNEL_SURROUND_RIGHT, i) * SIDE_MIX;
        stereo[2 * i] = left;
        stereo[2 * i + 1] = right;
    }
    output.mix_frame(driver, &stereo);
    Ok(())
}

/// XAudioSubmitRenderDriverFrame(driver, samples): the frame, mixed down to stereo PCM16,
/// to the host's output. Debugging (env FREY_AUDIO_DUMP=<file>): its raw bytes are appended.
pub fn x_audio_submit_render_driver_frame(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.audio.frames_submitted += 1;
    let output = call.kernel.audio.output.clone();
    submit_render_driver_frame(
        call.memory,
        &output,
        call.argument_u32(0),
        call.argument_u32(1),
    )?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XAudioGetVoiceCategoryVolumeChangeMask(driver, DWORD* mask): volumes never change yet
pub fn x_audio_get_voice_category_volume_change_mask(call: &mut Call) -> Result<Outcome, Failure> {
    write_volume_change_mask(call.memory, call.argument_u32(1))?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XAudioGetVoiceCategoryVolumeChangeMask's answer into `out` (no change; nothing if null).
/// Shared with the workers' fast form (`system::fast_calls`)
pub(crate) fn write_volume_change_mask(
    memory: &mut crate::memory::GuestMemory,
    out: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    if out != 0 {
        memory.write_u32(out, 0)?;
    }
    Ok(())
}

/// XAudioGetVoiceCategoryVolume(category, float* volume): full volume
pub fn x_audio_get_voice_category_volume(call: &mut Call) -> Result<Outcome, Failure> {
    write_category_volume(call.memory, call.argument_u32(1))?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XAudioGetVoiceCategoryVolume's answer into `out` (full volume; nothing if null). Shared
/// with the workers' fast form (`system::fast_calls`)
pub(crate) fn write_category_volume(
    memory: &mut crate::memory::GuestMemory,
    out: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    if out != 0 {
        memory.write_u32(out, 1.0f32.to_bits())?;
    }
    Ok(())
}

/// XAudioQueryDriverPerformance(driver, PERFORMANCE*): no statistics (zeroed, 0x20 bytes assumed)
pub fn x_audio_query_driver_performance(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(1);
    if out != 0 {
        call.memory.write_bytes(out, &[0; 0x20])?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// The speaker configuration reported: 0, plain stereo (Beyond Good & Evil HD, 82765674,
/// tests only the top bit to pick a wider channel layout)
const SPEAKER_CONFIG: u32 = 0;

/// XAudioGetSpeakerConfig(DWORD* config) → S_OK
pub fn x_audio_get_speaker_config(call: &mut Call) -> Result<Outcome, Failure> {
    write_speaker_config(call.memory, call.argument_u32(0))?;
    Ok(Outcome::Return(0))
}

/// XAudioGetSpeakerConfig's answer into `out` (`SPEAKER_CONFIG`; nothing if null). Shared
/// with the workers' fast form (`system::fast_calls`)
pub(crate) fn write_speaker_config(
    memory: &mut crate::memory::GuestMemory,
    out: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    if out != 0 {
        memory.write_u32(out, SPEAKER_CONFIG)?;
    }
    Ok(())
}

/// Fixed voice-chat ducker parameters returned in `f1` (PowerPC single-precision return ABI).
/// NHL Legacy's XAudio2 mastering voice stores `f1` directly (`stfs f1, 0(r31)` at 830DFBF8)
/// and divides by the level, hold, attack, and release times (830E3A94..830E3BE0), so every
/// time and level must be strictly positive.
const DUCKER_LEVEL: f32 = 0.251_188_64; // -12 dB
const DUCKER_THRESHOLD: f32 = 0.063_095_73; // -24 dB
const DUCKER_ATTACK_SECONDS: f32 = 0.05;
const DUCKER_RELEASE_SECONDS: f32 = 0.30;
const DUCKER_HOLD_SECONDS: f32 = 0.50;

fn return_ducker_float(call: &mut Call, value: f32) -> Result<Outcome, Failure> {
    call.state.fpr[1] = f64::from(value);
    Ok(Outcome::Return(0))
}

/// XAudioEnableDucker(BOOL enable) → S_OK
pub fn x_audio_enable_ducker(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XAudioEnableDucker: accepted, voice ducker is inactive");
    Ok(Outcome::Return(0))
}

/// XAudioGetDuckerLevel() → float in f1
pub fn x_audio_get_ducker_level(call: &mut Call) -> Result<Outcome, Failure> {
    return_ducker_float(call, DUCKER_LEVEL)
}

/// XAudioGetDuckerThreshold() → float in f1
pub fn x_audio_get_ducker_threshold(call: &mut Call) -> Result<Outcome, Failure> {
    return_ducker_float(call, DUCKER_THRESHOLD)
}

/// XAudioGetDuckerAttackTime() → float seconds in f1
pub fn x_audio_get_ducker_attack_time(call: &mut Call) -> Result<Outcome, Failure> {
    return_ducker_float(call, DUCKER_ATTACK_SECONDS)
}

/// XAudioGetDuckerReleaseTime() → float seconds in f1
pub fn x_audio_get_ducker_release_time(call: &mut Call) -> Result<Outcome, Failure> {
    return_ducker_float(call, DUCKER_RELEASE_SECONDS)
}

/// XAudioGetDuckerHoldTime() → float seconds in f1
pub fn x_audio_get_ducker_hold_time(call: &mut Call) -> Result<Outcome, Failure> {
    return_ducker_float(call, DUCKER_HOLD_SECONDS)
}

/// Debugging (env FREY_XMA_DUMP=<frames>): every that many audio frames, the words of the
/// contexts the title's XMA code kicked since (`memory::xma`)
fn dump_xma_contexts(call: &mut Call) -> Result<(), Failure> {
    static EVERY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let Some(every) = *EVERY.get_or_init(|| {
        std::env::var("FREY_XMA_DUMP")
            .ok()
            .and_then(|t| t.parse().ok())
    }) else {
        return Ok(());
    };
    let frame = FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if frame % every != 0 {
        return Ok(());
    }
    let kicked = std::mem::take(&mut call.memory.xma().kicked);
    let array = call.memory.xma().array;
    for number in kicked {
        let base = crate::memory::map::PHYSICAL_64K_BASE
            | (array + number * crate::memory::xma::CONTEXT_BYTES);
        let mut words = [0u32; 16];
        for (index, word) in words.iter_mut().enumerate() {
            *word = call.memory.read_u32(base + 4 * index as u32)?;
        }
        eprintln!("xma frame {frame} context {number}: {words:08X?}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::GuestMemory;
    use frey_cpu::state::ThreadState;

    #[test]
    fn ducker_queries_return_positive_floats_in_f1() {
        let mut memory = GuestMemory::new();
        let mut data = Default::default();
        let mut kernel = Default::default();
        let image = Default::default();

        for (query, expected) in [
            (x_audio_get_ducker_level as fn(&mut Call) -> _, DUCKER_LEVEL),
            (x_audio_get_ducker_threshold, DUCKER_THRESHOLD),
            (x_audio_get_ducker_attack_time, DUCKER_ATTACK_SECONDS),
            (x_audio_get_ducker_release_time, DUCKER_RELEASE_SECONDS),
            (x_audio_get_ducker_hold_time, DUCKER_HOLD_SECONDS),
        ] {
            let mut state = ThreadState::default();
            let outcome = query(&mut Call {
                state: &mut state,
                memory: &mut memory,
                data: &mut data,
                kernel: &mut kernel,
                image: &image,
            })
            .unwrap();
            assert!(matches!(outcome, Outcome::Return(0)));
            let returned = state.fpr[1] as f32;
            assert!(returned.is_finite() && returned > 0.0);
            assert_eq!(returned.to_bits(), expected.to_bits());
        }

        let mut state = ThreadState::default();
        state.gpr[3] = 1;
        let outcome = x_audio_enable_ducker(&mut Call {
            state: &mut state,
            memory: &mut memory,
            data: &mut data,
            kernel: &mut kernel,
            image: &image,
        })
        .unwrap();
        assert!(matches!(outcome, Outcome::Return(0)));
    }
}
