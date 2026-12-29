// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Controllers as titles see them. The host (Android touch/gamepad, desktop keyboard) writes the
//! state here; XAM input functions read it. For now one pad is connected at user 0, idle.
//! Layouts: Microsoft XInput (public documentation): XINPUT_GAMEPAD buttons, triggers, sticks.

use super::timers::TICKS_PER_MILLISECOND;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

// Host service keeps its own cadence even when guest pacing is disabled.
pub(crate) const INPUT_INTERVAL: u64 = 4 * TICKS_PER_MILLISECOND;
pub(crate) const OUTPUT_INTERVAL: u64 = 8 * TICKS_PER_MILLISECOND;

pub const MAX_PADS: usize = 4;

/// XINPUT_GAMEPAD.wButtons bits (Microsoft XInput). The Android app maps its gamepad 1:1 by
/// label (Android A → A ...): Frey uses the Xbox layout only (decision of 2026-10-26).
pub mod button {
    pub const DPAD_UP: u16 = 0x0001;
    pub const DPAD_DOWN: u16 = 0x0002;
    pub const DPAD_LEFT: u16 = 0x0004;
    pub const DPAD_RIGHT: u16 = 0x0008;
    pub const START: u16 = 0x0010;
    pub const BACK: u16 = 0x0020;
    pub const LEFT_THUMB: u16 = 0x0040;
    pub const RIGHT_THUMB: u16 = 0x0080;
    pub const LEFT_SHOULDER: u16 = 0x0100;
    pub const RIGHT_SHOULDER: u16 = 0x0200;
    pub const A: u16 = 0x1000;
    pub const B: u16 = 0x2000;
    pub const X: u16 = 0x4000;
    pub const Y: u16 = 0x8000;
}

/// Worker calls share the packed XINPUT_STATE without entering the scheduler.
/// Copy it before writing guest memory, which can fault or block.
#[derive(Default)]
pub struct Pad {
    state: Mutex<[u8; 16]>,
    publication: AtomicU64,
    report: [[AtomicU64; 2]; 2],
    requested_motors: AtomicU32,
}

impl Pad {
    pub(crate) fn state(&self) -> [u8; 16] {
        // Writers serialize on state and fill the inactive slot before publishing.
        // A reader can finish even while a writer is suspended mid-update.
        // If a later writer reuses this slot, acquiring either of its words
        // also observes the intervening publication at the final check.
        loop {
            let version = self.publication.load(Ordering::Acquire);
            let report = &self.report[(version & 1) as usize];
            let first = report[0].load(Ordering::Acquire);
            let second = report[1].load(Ordering::Acquire);
            if self.publication.load(Ordering::Acquire) == version {
                let mut bytes = [0; 16];
                bytes[..8].copy_from_slice(&first.to_ne_bytes());
                bytes[8..].copy_from_slice(&second.to_ne_bytes());
                return bytes;
            }
        }
    }

    pub fn apply(&self, controls: Controls) {
        let mut report = [0; 16];
        report[4..6].copy_from_slice(&controls.buttons.to_be_bytes());
        report[6] = controls.left_trigger;
        report[7] = controls.right_trigger;
        for (axis, value) in report[8..].chunks_exact_mut(2).zip(controls.thumbs) {
            axis.copy_from_slice(&value.to_be_bytes());
        }
        let mut state = self.state.lock().unwrap();
        if state[4..] != report[4..] {
            let packet = u32::from_be_bytes(state[..4].try_into().unwrap());
            report[..4].copy_from_slice(&packet.wrapping_add(1).to_be_bytes());
            *state = report;
            let version = self.publication.load(Ordering::Relaxed).wrapping_add(1);
            let target = &self.report[(version & 1) as usize];
            for (slot, bytes) in target.iter().zip(report.chunks_exact(8)) {
                slot.store(
                    u64::from_ne_bytes(bytes.try_into().unwrap()),
                    Ordering::Release,
                );
            }
            self.publication.store(version, Ordering::Release);
        }
    }

    /// Two big-endian motor speeds. Never retain a caller's guest pointer.
    pub(crate) fn request_motors(&self, speeds: u32) {
        if self.requested_motors.load(Ordering::Relaxed) != speeds {
            self.requested_motors.store(speeds, Ordering::Relaxed);
        }
    }
}

pub struct Input {
    pub connected: [bool; MAX_PADS],
    pub pads: Arc<[Pad; MAX_PADS]>,
    next_input: Option<u64>,
    next_output: u64,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            connected: [true, false, false, false],
            pads: Arc::default(),
            next_input: None,
            next_output: 0,
        }
    }
}

impl Input {
    /// Only a live host has periodic I/O. Scripted pads are updated directly.
    pub(crate) fn next_service(&self) -> u64 {
        // Zero makes the initial sample due before the first guest pick.
        self.next_input.unwrap_or(0).min(self.next_output)
    }

    /// Use the existing scheduler clock. A new executable samples held buttons
    /// on its first turn, but a host slice boundary never resets the intervals.
    pub(crate) fn service(&mut self, host: &HostControls, now: u64) {
        let pad = &self.pads[0];
        let due = self.next_input.unwrap_or(now);
        if now >= due {
            if self.next_input.is_none() || host.changed.load(Ordering::Acquire) {
                pad.apply(host.sample());
            }
            self.next_input = Some(now + (INPUT_INTERVAL - (now - due) % INPUT_INTERVAL));
        }
        if now >= self.next_output {
            let due = if self.next_output == 0 {
                now
            } else {
                self.next_output
            };
            self.next_output = now + (OUTPUT_INTERVAL - (now - due) % OUTPUT_INTERVAL);
            let speeds = pad.requested_motors.load(Ordering::Relaxed);
            if speeds != host.motors.load(Ordering::Relaxed) {
                host.motors.store(speeds, Ordering::Relaxed);
            }
        }
    }
}

/// One controller's controls as the host sets them (no packet number: `Pad::apply` keeps it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Controls {
    pub buttons: u16,
    pub left_trigger: u8,
    pub right_trigger: u8,
    /// Left x, left y, right x, right y; up and right positive (XINPUT_GAMEPAD)
    pub thumbs: [i16; 4],
}

#[derive(Default)]
struct Pending {
    latest: Controls,
    pressed: u16,
}

/// One UI producer and one logical consumer (the scheduler under its kernel lock).
#[derive(Default)]
pub struct HostControls {
    changed: AtomicBool,
    pending: Mutex<Pending>,
    motors: AtomicU32,
}

impl HostControls {
    pub fn publish(&self, controls: Controls) {
        let mut pending = self.pending.lock().unwrap();
        if pending.latest != controls {
            pending.pressed |= controls.buttons & !pending.latest.buttons;
            pending.latest = controls;
            self.changed.store(true, Ordering::Release);
        }
    }

    fn sample(&self) -> Controls {
        let mut pending = self.pending.lock().unwrap();
        let mut report = pending.latest;
        // Preserve taps that began and ended between input reports.
        report.buttons |= std::mem::take(&mut pending.pressed);
        self.changed
            .store(report != pending.latest, Ordering::Release);
        report
    }

    /// Last virtual controller output, left and right motor respectively.
    pub fn vibration(&self) -> [u16; 2] {
        let speeds = self.motors.load(Ordering::Relaxed);
        [(speeds >> 16) as u16, speeds as u16]
    }
}

/// Button names for scripts and logs (`FREY_PRESS`).
pub fn button_named(name: &str) -> Option<u16> {
    use button::*;
    Some(match name.to_ascii_uppercase().as_str() {
        "UP" => DPAD_UP,
        "DOWN" => DPAD_DOWN,
        "LEFT" => DPAD_LEFT,
        "RIGHT" => DPAD_RIGHT,
        "START" => START,
        "BACK" => BACK,
        "LS" => LEFT_THUMB,
        "RS" => RIGHT_THUMB,
        "LB" => LEFT_SHOULDER,
        "RB" => RIGHT_SHOULDER,
        "A" => A,
        "B" => B,
        "X" => X,
        "Y" => Y,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_reader_does_not_wait_for_a_writer() {
        let pad = Pad::default();
        pad.apply(Controls {
            buttons: button::A,
            ..Default::default()
        });
        let _writer = pad.state.lock().unwrap();
        pad.report[0][0].store(u64::MAX, Ordering::Release);
        assert_eq!(pad.state()[..6], [0, 0, 0, 1, 0x10, 0]);
    }

    #[test]
    fn concurrent_reads_preserve_both_halves_and_packet_number() {
        let pad = Pad::default();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for n in 1..=8192 {
                    pad.apply(Controls {
                        buttons: n,
                        thumbs: [n as i16; 4],
                        ..Default::default()
                    });
                }
            });
            for _ in 0..8192 {
                let bytes = pad.state();
                let packet = u32::from_be_bytes(bytes[..4].try_into().unwrap());
                let value = (packet as u16).to_be_bytes();
                assert_eq!(bytes[4..6], value);
                assert!(bytes[8..].chunks_exact(2).all(|pair| pair == value));
            }
        });
        assert_eq!(pad.state()[..4], 8192u32.to_be_bytes());
    }

    #[test]
    fn reports_preserve_taps_and_count_only_changes() {
        let host = HostControls::default();
        let mut input = Input::default();
        input.service(&host, 0);
        let pressed = Controls {
            buttons: button::A,
            left_trigger: 7,
            right_trigger: 9,
            thumbs: [1, -2, 3, -4],
        };
        host.publish(pressed);
        host.publish(Controls::default());
        input.service(&host, INPUT_INTERVAL - 1);
        assert_eq!(input.pads[0].state(), [0; 16]);
        input.service(&host, INPUT_INTERVAL);
        assert_eq!(input.pads[0].state()[..6], [0, 0, 0, 1, 0x10, 0]);
        input.service(&host, 2 * INPUT_INTERVAL);
        assert_eq!(input.pads[0].state()[..6], [0, 0, 0, 2, 0, 0]);
        host.publish(pressed);
        input.service(&host, 3 * INPUT_INTERVAL);
        host.publish(pressed);
        assert!(!host.changed.load(Ordering::Acquire));
        let mut fresh = Input::default();
        fresh.service(&host, 0);
        fresh.pads[0].apply(pressed);
        assert_eq!(
            fresh.pads[0].state(),
            [0, 0, 0, 1, 0x10, 0, 7, 9, 0, 1, 255, 254, 0, 3, 255, 252]
        );
    }

    #[test]
    fn reads_refresh_at_four_ms_and_motors_at_eight_ms() {
        let host = HostControls::default();
        let mut input = Input::default();
        input.service(&host, 0);
        host.publish(Controls {
            buttons: button::A,
            ..Default::default()
        });
        input.pads[0].request_motors(0x1234_abcd);
        let ms = TICKS_PER_MILLISECOND;
        input.service(&host, 4 * ms - 1);
        assert_eq!(input.pads[0].state(), [0; 16]);
        input.service(&host, 4 * ms);
        assert_eq!(input.pads[0].state()[..6], [0, 0, 0, 1, 0x10, 0]);
        input.service(&host, 8 * ms - 1);
        assert_eq!(host.vibration(), [0, 0]);
        input.service(&host, 8 * ms);
        assert_eq!(host.vibration(), [0x1234, 0xabcd]);
    }

    #[test]
    fn idle_polls_and_late_service_keep_the_report_clock() {
        let host = HostControls::default();
        let mut input = Input::default();
        input.service(&host, 0);
        input.service(&host, INPUT_INTERVAL + 1);
        host.publish(Controls {
            buttons: button::A,
            ..Default::default()
        });
        input.service(&host, 2 * INPUT_INTERVAL - 1);
        assert_eq!(input.pads[0].state(), [0; 16]);
        input.service(&host, 2 * INPUT_INTERVAL);
        assert_eq!(input.pads[0].state()[..6], [0, 0, 0, 1, 0x10, 0]);
    }

    #[test]
    fn motor_reports_coalesce_and_deliver_the_final_stop() {
        let host = HostControls::default();
        let mut input = Input::default();
        input.pads[0].request_motors(0x1234_abcd);
        input.service(&host, 0);
        input.pads[0].request_motors(u32::MAX);
        input.service(&host, OUTPUT_INTERVAL - 1);
        assert_eq!(host.vibration(), [0x1234, 0xabcd]);
        input.pads[0].request_motors(0);
        input.service(&host, OUTPUT_INTERVAL);
        assert_eq!(host.vibration(), [0, 0]);
    }
}
