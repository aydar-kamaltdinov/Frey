// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Tests of the XAM calls added for Fable II's missing imports, through real `Call`s.

use frey_cpu::memory::Memory;
use frey_cpu::state::ThreadState;

use super::super::{Call, Failure, Outcome};
use crate::memory::GuestMemory;

const MEMORY: u32 = 0x4000_0000;

fn run(
    function: fn(&mut Call) -> Result<Outcome, Failure>,
    arguments: &[u64],
    setup: impl FnOnce(&mut GuestMemory),
) -> (u64, GuestMemory) {
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 0x10000).unwrap();
    setup(&mut memory);
    let mut state = ThreadState::default();
    for (index, value) in arguments.iter().enumerate() {
        state.gpr[3 + index] = *value;
    }
    let (mut data, mut kernel, image) =
        (Default::default(), Default::default(), Default::default());
    let outcome = function(&mut Call {
        state: &mut state,
        memory: &mut memory,
        data: &mut data,
        kernel: &mut kernel,
        image: &image,
    });
    match outcome {
        Ok(Outcome::Return(value)) => (value, memory),
        other => panic!("not a return: {:?}", other.err()),
    }
}

#[test]
fn the_keyboard_enters_its_default_text_cut_to_the_buffer() {
    let (default, result, overlapped) = (MEMORY, MEMORY + 0x100, MEMORY + 0x200);
    let (value, mut memory) = run(
        super::ui::xam_show_keyboard_ui,
        &[
            0,
            0,
            default as u64,
            0,
            0,
            result as u64,
            4,
            overlapped as u64,
        ],
        |m| {
            for (index, unit) in "Hero".encode_utf16().chain([0]).enumerate() {
                m.write_u16(default + 2 * index as u32, unit).unwrap();
            }
        },
    );
    assert_eq!(value, super::overlapped::ERROR_IO_PENDING);
    let text: Vec<u16> = (0..4)
        .map(|i| memory.read_u16(result + 2 * i).unwrap())
        .collect();
    assert_eq!(text, ['H' as u16, 'e' as u16, 'r' as u16, 0]);
    assert_eq!(memory.read_u32(overlapped).unwrap(), 0);
}

#[test]
fn an_overlapped_result_reads_what_completion_wrote() {
    let (overlapped, out) = (MEMORY, MEMORY + 0x100);
    let (_, mut memory) = run(
        super::overlapped::x_msg_complete_io_request,
        &[overlapped as u64, 0, 7, 96],
        |_| {},
    );
    let status = memory.read_u32(overlapped).unwrap();
    let (value, mut memory) = run(
        super::overlapped::xam_get_overlapped_result,
        &[overlapped as u64, out as u64, 0],
        |m| {
            m.write_u32(overlapped, status).unwrap();
            m.write_u32(overlapped + 4, 96).unwrap();
        },
    );
    assert_eq!(value, 0);
    assert_eq!(memory.read_u32(out).unwrap(), 96);
    let (pending, _) = run(
        super::overlapped::xam_get_overlapped_result,
        &[overlapped as u64, out as u64, 0],
        |m| {
            m.write_u32(overlapped, super::overlapped::ERROR_IO_PENDING as u32)
                .unwrap();
        },
    );
    assert_eq!(pending, 996);
}

#[test]
fn nobody_is_a_friend() {
    let result = MEMORY;
    let (value, mut memory) = run(
        super::ui::xam_user_are_users_friends,
        &[0, 0, 1, result as u64, 0],
        |m| {
            m.write_u32(result, 1).unwrap();
        },
    );
    assert_eq!(value, 0);
    assert_eq!(memory.read_u32(result).unwrap(), 0);
}
