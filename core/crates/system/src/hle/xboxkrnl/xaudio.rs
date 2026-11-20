//! The audio render driver (XAudioRegisterRenderDriverClient and friends) — silent for now.
//!
//! A title registers a callback `{function, context}`; the console's driver calls it once per
//! audio frame (256 samples at 48 kHz = 5.33 ms) and the title submits each mixed frame with
//! XAudioSubmitRenderDriverFrame. We keep that rhythm with a system guest thread running a small
//! stub, so the title's audio engine advances; submitted frames go to the host's output
//! (`kernel::audio::AudioOutput`), mixed down to stereo.
//!
//! Stub (in system data, `r31` = the client block `{function, context}`):
//! `sc` (wait for the next frame) · `lwz r12,0(r31)` · `addi r3,r31,4` · `mtctr r12` · `bctrl` ·
//! `b` back to the `sc`.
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
use crate::system::create_thread;

/// FILETIME ticks of one render frame: 256 / 48000 s
const FRAME_TICKS: u64 = 53_333;
/// Stub words after the `sc`
const STUB_BODY: [u32; 5] = [
    0x819F_0000,
    0x387F_0004,
    0x7D89_03A6,
    0x4E80_0421,
    0x4BFF_FFEC,
];
const SC: u32 = 0x4400_0002;
/// Guest register holding the client block in the stub
const CLIENT_REGISTER: usize = 31;
/// Base of driver handles given to titles
const DRIVER_HANDLE_BASE: u32 = 0x4155_0000;
const STUB_STACK_SIZE: u32 = 0x4000;

/// Frames the schedule may fall behind before it restarts from now (instead of calling the
/// title back in a burst)
const MAX_FRAMES_BEHIND: u64 = 8;

/// Internal call at the top of the stub: wait until the next audio frame. Frames are due on a
/// fixed schedule (the previous deadline + one frame): waiting a frame from the call drifted
/// late by the scheduling latency each time (177 frames/s instead of 187.5 — the title's audio
/// clock, which its movie player follows, ran slow).
pub fn wait_for_frame(call: &mut Call) -> Result<Outcome, Failure> {
    dump_xma_contexts(call)?;
    // The workers decode before they take the kernel's lock (`decode_frame_ahead`): FFmpeg's
    // work for every playing voice held it 0.3 ms, 187 times a second
    if !std::mem::take(&mut call.kernel.xma_decoded_ahead) {
        let decoder = call.kernel.xma_decoder.clone();
        decoder
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .run(call.memory)?;
    }
    let now = call.kernel.clock.system_time();
    let client = call.state.gpr[CLIENT_REGISTER] as u32;
    let previous = call.kernel.audio.frame_deadlines.get(&client).copied();
    let mut deadline = previous.map_or(now, |due| due + FRAME_TICKS);
    if deadline + MAX_FRAMES_BEHIND * FRAME_TICKS < now {
        deadline = now;
    }
    call.kernel.audio.frame_deadlines.insert(client, deadline);
    call.kernel.audio.frames_called += 1;
    Ok(Outcome::Wait(Wait {
        objects: Vec::new(),
        kind: WaitKind::Delay,
        deadline: Some(deadline),
    }))
}

/// Whether `function` is the audio driver's frame call (`wait_for_frame`): its decoding may
/// be done ahead, outside the kernel's lock
pub fn is_frame_call(function: crate::hle::Function) -> bool {
    function as usize == wait_for_frame as crate::hle::Function as usize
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
    let stub = call
        .data
        .allocate_code(call.memory, 4 * (1 + STUB_BODY.len() as u32))?;
    call.memory.write_u32(stub, SC)?;
    for (index, word) in STUB_BODY.iter().enumerate() {
        call.memory
            .write_u32(stub + 4 * (index as u32 + 1), *word)?;
    }
    call.kernel.internal_calls.insert(stub, wait_for_frame);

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
    let driver = DRIVER_HANDLE_BASE + thread.block.id;
    call.kernel.audio.render_clients.insert(driver, index);
    call.kernel.log.push(format!(
        "audio client {driver:08X}: callback {function:08X} context {context:08X}"
    ));
    call.memory.write_u32(driver_out, driver)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XAudioUnregisterRenderDriverClient(driver): its thread ends
pub fn x_audio_unregister_render_driver_client(call: &mut Call) -> Result<Outcome, Failure> {
    let driver = call.argument_u32(0);
    if let Some(index) = call.kernel.audio.render_clients.remove(&driver) {
        call.kernel.scheduler.threads[index].status =
            crate::kernel::scheduler::ThreadStatus::Exited(0);
    }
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

/// XAudioSubmitRenderDriverFrame(driver, samples): the frame, mixed down to stereo PCM16,
/// to the host's output. Debugging (env FREY_AUDIO_DUMP=<file>): its raw bytes are appended.
pub fn x_audio_submit_render_driver_frame(call: &mut Call) -> Result<Outcome, Failure> {
    static DUMP: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let dump = DUMP.get_or_init(|| std::env::var("FREY_AUDIO_DUMP").ok());
    call.kernel.audio.frames_submitted += 1;
    let output = call.kernel.audio.output.clone();
    if !output.wanted() && dump.is_none() {
        return Ok(Outcome::Return(status::SUCCESS as u64));
    }
    let samples = call.argument_u32(1);
    const FRAME_BYTES: usize = FRAME_CHANNELS as usize * FRAME_SAMPLES as usize * 4;
    let mut raw = [0u8; FRAME_BYTES];
    call.memory.read(samples, &mut raw)?;
    let mut frame = [[0f32; FRAME_SAMPLES as usize]; FRAME_CHANNELS as usize];
    for (channel, values) in frame.iter_mut().enumerate() {
        let offset = channel * FRAME_SAMPLES as usize * 4;
        for (index, value) in values.iter_mut().enumerate() {
            let at = offset + index * 4;
            *value = f32::from_be_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
        }
    }
    if let Some(path) = dump {
        let bytes: Vec<u8> = frame
            .iter()
            .flatten()
            .flat_map(|v| v.to_bits().to_be_bytes())
            .collect();
        use std::io::Write;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = file.write_all(&bytes);
        }
    }
    let pcm = |value: f32| (value.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
    output.push((0..FRAME_SAMPLES as usize).flat_map(|i| {
        let center = frame[CHANNEL_CENTER][i] * SIDE_MIX;
        let left =
            frame[CHANNEL_FRONT_LEFT][i] + center + frame[CHANNEL_SURROUND_LEFT][i] * SIDE_MIX;
        let right =
            frame[CHANNEL_FRONT_RIGHT][i] + center + frame[CHANNEL_SURROUND_RIGHT][i] * SIDE_MIX;
        [pcm(left), pcm(right)]
    }));
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XAudioGetVoiceCategoryVolumeChangeMask(driver, DWORD* mask): volumes never change yet
pub fn x_audio_get_voice_category_volume_change_mask(call: &mut Call) -> Result<Outcome, Failure> {
    let mask_out = call.argument_u32(1);
    if mask_out != 0 {
        call.memory.write_u32(mask_out, 0)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XAudioGetVoiceCategoryVolume(category, float* volume): full volume
pub fn x_audio_get_voice_category_volume(call: &mut Call) -> Result<Outcome, Failure> {
    let volume_out = call.argument_u32(1);
    if volume_out != 0 {
        call.memory.write_u32(volume_out, 1.0f32.to_bits())?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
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
    let out = call.argument_u32(0);
    call.memory.write_u32(out, SPEAKER_CONFIG)?;
    Ok(Outcome::Return(0))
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
