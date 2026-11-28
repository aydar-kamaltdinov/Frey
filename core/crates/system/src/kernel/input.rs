// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Controllers as titles see them. The host (Android touch/gamepad, desktop keyboard) writes the
//! state here; XAM input functions read it. For now one pad is connected at user 0, idle.
//! Layouts: Microsoft XInput (public documentation): XINPUT_GAMEPAD buttons, triggers, sticks.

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

#[derive(Clone, Copy, Debug, Default)]
pub struct Pad {
    pub connected: bool,
    pub buttons: u16,
    pub left_trigger: u8,
    pub right_trigger: u8,
    pub thumbs: [i16; 4],
    /// Incremented whenever the state changes (XINPUT_STATE.dwPacketNumber)
    pub packet: u32,
}

pub struct Input {
    pub pads: [Pad; MAX_PADS],
}

impl Default for Input {
    fn default() -> Self {
        let mut pads = [Pad::default(); MAX_PADS];
        pads[0].connected = true;
        Self { pads }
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

impl Pad {
    /// Takes `controls`; the packet number grows when anything changed, as XInput reports.
    pub fn apply(&mut self, controls: Controls) {
        let current = Controls {
            buttons: self.buttons,
            left_trigger: self.left_trigger,
            right_trigger: self.right_trigger,
            thumbs: self.thumbs,
        };
        if current != controls {
            self.buttons = controls.buttons;
            self.left_trigger = controls.left_trigger;
            self.right_trigger = controls.right_trigger;
            self.thumbs = controls.thumbs;
            self.packet = self.packet.wrapping_add(1);
        }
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
    fn packets_count_changes_only() {
        let mut pad = Pad::default();
        let pressed = Controls {
            buttons: button::START,
            ..Controls::default()
        };
        pad.apply(pressed);
        pad.apply(pressed);
        assert_eq!(pad.packet, 1);
        pad.apply(Controls::default());
        assert_eq!((pad.packet, pad.buttons), (2, 0));
    }
}
