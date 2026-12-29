// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! HalSendSMCMessage, ordinal 41 (xkelib _kernelext.h).
//! Free60 SMC query samples and smc360 docs/ipc.md. The virtual console
//! has fixed peripherals. A command never controls host hardware.
use super::super::{Call, Failure, Outcome};
use frey_cpu::memory::Memory;

const RTC_EPOCH: u64 = 126_502_560_000_000_000; // FILETIME, 2001-11-15 UTC
fn reply(command: u8, now: u64) -> Option<[u8; 16]> {
    let mut packet = [0; 16];
    packet[0] = command;
    match command {
        0x01 => packet[1] = 0x11, // power button (xkelib keSmc.h)
        0x04 => {
            let millis = now.saturating_sub(RTC_EPOCH) / 10_000;
            packet[1..6].copy_from_slice(&millis.to_le_bytes()[..5]);
            packet[6] = 1; // time set, wake alarm disabled
        }
        // Fixed Free60 sample, four little-endian 8.8 temperatures
        // followed by the fan target. Never report host telemetry.
        0x07 => {
            packet[1..10].copy_from_slice(&[0xff, 0x24, 0x1b, 0x2f, 0xa4, 0x2c, 0xfa, 0x26, 0x2c])
        }
        0x0a => packet[1] = 0x62, // tray fully closed
        0x0f => packet[1] = 0x1c, // no analog plug, HDMI present (active low)
        0x12 => packet[1..4].copy_from_slice(&[0x41, 2, 3]),
        0x16 => packet[1] = 0x0f,
        0x17 => packet[1] = 0,
        _ => return None,
    }
    Some(packet)
}
pub(super) fn send(call: &mut Call) -> Result<Outcome, Failure> {
    let mut request = [0; 16];
    let input = call.argument_u32(0);
    let output = call.argument_u32(1);
    call.memory.read(input, &mut request)?;
    if output != 0 {
        if request[0] == 0x13 {
            call.memory.write(output, &request)?;
        } else if let Some(packet) = reply(request[0], call.kernel.clock.system_time()) {
            call.memory.write(output, &packet)?;
        } else {
            call.kernel.note_once("SMC: unsupported query");
            call.memory.write(output, &[0; 16])?;
        }
    }
    Ok(Outcome::Return(0))
}

#[test]
fn rtc_advances_only_at_whole_guest_milliseconds() {
    assert_eq!(reply(4, RTC_EPOCH), reply(4, RTC_EPOCH + 9999));
    assert_eq!(
        &reply(4, RTC_EPOCH + 0x1234 * 10_000).unwrap()[..9],
        &[4, 0x34, 0x12, 0, 0, 0, 1, 0, 0]
    );
    assert_eq!(
        reply(4, RTC_EPOCH + (1u64 << 40) * 10_000),
        reply(4, RTC_EPOCH)
    );
    assert_eq!(&reply(0x0a, 0).unwrap()[..3], &[10, 0x62, 0]);
    assert_eq!(reply(7, 0).unwrap()[9], 44);
    assert!(reply(0xff, 0).is_none());
}
