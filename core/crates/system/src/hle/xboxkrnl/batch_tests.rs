// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Tests of the kernel calls added for Fable II's missing imports, through real `Call`s.

use frey_cpu::memory::Memory;
use frey_cpu::state::ThreadState;

use super::super::{Call, Failure, Outcome};
use crate::memory::GuestMemory;

const MEMORY: u32 = 0x4000_0000;

/// Runs `function` with `arguments` in r3... over a fresh memory `setup` fills; the outcome and
/// the memory
fn run(
    function: fn(&mut Call) -> Result<Outcome, Failure>,
    arguments: &[u64],
    setup: impl FnOnce(&mut GuestMemory),
) -> (Result<Outcome, Failure>, GuestMemory) {
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 0x10000).unwrap();
    setup(&mut memory);
    let mut state = ThreadState::default();
    for (index, value) in arguments.iter().enumerate() {
        state.gpr[3 + index] = *value;
    }
    let mut data = Default::default();
    let mut kernel = Default::default();
    let image = Default::default();
    let outcome = function(&mut Call {
        state: &mut state,
        memory: &mut memory,
        data: &mut data,
        kernel: &mut kernel,
        image: &image,
    });
    (outcome, memory)
}

fn returned(outcome: Result<Outcome, Failure>) -> u64 {
    match outcome {
        Ok(Outcome::Return(value)) => value,
        other => panic!("not a return: {:?}", other.err()),
    }
}

fn write_wide(memory: &mut GuestMemory, at: u32, text: &str) {
    for (index, unit) in text.encode_utf16().chain([0]).enumerate() {
        memory.write_u16(at + 2 * index as u32, unit).unwrap();
    }
}

fn read_wide(memory: &mut GuestMemory, at: u32) -> String {
    let mut units = Vec::new();
    for index in 0.. {
        match memory.read_u16(at + 2 * index).unwrap() {
            0 => break,
            unit => units.push(unit),
        }
    }
    String::from_utf16_lossy(&units)
}

#[test]
fn vswprintf_formats_wide_and_narrow_strings() {
    let (buffer, format, list, wide, narrow) = (
        MEMORY,
        MEMORY + 0x1000,
        MEMORY + 0x2000,
        MEMORY + 0x3000,
        MEMORY + 0x3100,
    );
    let (outcome, mut memory) = run(
        super::printf::vswprintf,
        &[buffer as u64, format as u64, list as u64],
        |m| {
            write_wide(m, format, "%s/%hs=%d %c");
            write_wide(m, wide, "Fable");
            m.write_bytes(narrow, b"save\0").unwrap();
            for (index, value) in [wide as u64, narrow as u64, 42, 'Z' as u64]
                .iter()
                .enumerate()
            {
                m.write_u64(list + 8 * index as u32, *value).unwrap();
            }
        },
    );
    assert_eq!(returned(outcome), 15);
    assert_eq!(read_wide(&mut memory, buffer), "Fable/save=42 Z");
}

#[test]
fn vscwprintf_counts_without_writing() {
    let (format, list, wide) = (MEMORY + 0x1000, MEMORY + 0x2000, MEMORY + 0x3000);
    let (outcome, mut memory) = run(
        super::printf::vscwprintf,
        &[format as u64, list as u64],
        |m| {
            write_wide(m, format, "%s-%04d");
            write_wide(m, wide, "Cry");
            m.write_u64(list, wide as u64).unwrap();
            m.write_u64(list + 8, 7).unwrap();
        },
    );
    assert_eq!(returned(outcome), 8);
    assert_eq!(memory.read_u16(MEMORY).unwrap(), 0);
}

#[test]
fn swprintf_formats_its_own_arguments() {
    let (buffer, format) = (MEMORY, MEMORY + 0x1000);
    let (outcome, mut memory) = run(
        super::printf::swprintf,
        &[buffer as u64, format as u64, 3, 'x' as u64],
        |m| write_wide(m, format, "%d%c"),
    );
    assert_eq!(returned(outcome), 2);
    assert_eq!(read_wide(&mut memory, buffer), "3x");
}

#[test]
fn rtl_compare_string_n_compares_bytes_then_lengths() {
    let (a, b) = (MEMORY, MEMORY + 0x100);
    let compare = |first: &'static [u8], second: &'static [u8], insensitive: u64| {
        let (outcome, _) = run(
            super::strings::rtl_compare_string_n,
            &[
                a as u64,
                first.len() as u64,
                b as u64,
                second.len() as u64,
                insensitive,
            ],
            |m| {
                m.write_bytes(a, first).unwrap();
                m.write_bytes(b, second).unwrap();
            },
        );
        returned(outcome) as i64 as i32
    };
    assert_eq!(compare(b"Data", b"DATA", 1), 0);
    assert!(compare(b"Data", b"DATA", 0) > 0);
    assert!(compare(b"dat", b"data", 1) < 0);
    assert!(compare(b"datb", b"data", 1) > 0);
}

#[test]
fn rtl_upcase_unicode_char_maps_one_unit() {
    let upper =
        |c: char| returned(run(super::strings::rtl_upcase_unicode_char, &[c as u64], |_| {}).0);
    assert_eq!(upper('a'), 'A' as u64);
    assert_eq!(upper('ж'), 'Ж' as u64);
    assert_eq!(upper('1'), '1' as u64);
    // ß upper-cases to two characters: kept
    assert_eq!(upper('ß'), 'ß' as u64);
}

#[test]
fn xe_crypt_sha_hashes_its_inputs_together() {
    let (input, out) = (MEMORY, MEMORY + 0x100);
    let (outcome, mut memory) = run(
        super::crypt::xe_crypt_sha,
        &[input as u64, 1, input as u64 + 1, 2, 0, 0, out as u64, 20],
        |m| m.write_bytes(input, b"abc").unwrap(),
    );
    returned(outcome);
    let mut digest = [0u8; 20];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = memory.read_u8(out + index as u32).unwrap();
    }
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, "a9993e364706816aba3e25717850c26c9cd0d89d");
}

#[test]
fn rtl_image_xex_header_field_finds_values_and_data() {
    let header = MEMORY;
    let field = |key: u64| {
        returned(
            run(
                super::executable::rtl_image_xex_header_field,
                &[header as u64, key],
                |m| {
                    m.write_u32(header, 0x5845_5832).unwrap();
                    m.write_u32(header + 0x14, 2).unwrap();
                    // A value field (low byte 1) and a data field at offset 0x200
                    for (index, (key, value)) in [(0x0001_0001u32, 0x1234u32), (0x0002_0104, 0x200)]
                        .iter()
                        .enumerate()
                    {
                        m.write_u32(header + 0x18 + 8 * index as u32, *key).unwrap();
                        m.write_u32(header + 0x1C + 8 * index as u32, *value)
                            .unwrap();
                    }
                },
            )
            .0,
        )
    };
    assert_eq!(field(0x0001_0001), 0x1234);
    assert_eq!(field(0x0002_0104), (header + 0x200) as u64);
    assert_eq!(field(0x0003_0001), 0);
}

#[test]
fn a_bug_check_stops_the_title_with_its_code() {
    let (outcome, _) = run(super::debug::ke_bug_check_ex, &[0xF4, 1, 2, 3, 4], |_| {});
    match outcome {
        Err(Failure::TitleStopped(reason)) => {
            assert!(
                reason.contains("000000F4") && reason.contains("00000004"),
                "{reason}"
            );
        }
        other => panic!("{:?}", other.err()),
    }
}

#[test]
fn physical_memory_fits_an_inclusive_highest_address() {
    // Far Cry 3 asks for pieces of a freed block back at exactly [low, low + size - 1]
    const READ_WRITE: u64 = 4;
    let (low, size) = (0x1_0000u64, 0x1000u64);
    let (outcome, _) = run(
        super::physical::mm_allocate_physical_memory_ex,
        &[0, size, READ_WRITE, low, low + size - 1, 0],
        |_| {},
    );
    assert_eq!(
        returned(outcome),
        u64::from(crate::memory::map::physical_to_window(
            low as u32,
            crate::memory::map::PHYSICAL_4K_BASE
        ))
    );
}

/// An audio client the title unregistered while its thread waited for a frame is called back
/// no more: the thread ends on waking, before the callback (Far Cry 3 freed the client's
/// context and reused it; a thread ended by status alone, or checked only before its wait,
/// called back with the freed context)
#[test]
fn an_unregistered_audio_client_ends_before_its_next_callback() {
    const DRIVER: u32 = 0x4155_002E;
    const CLIENT_BLOCK: u32 = MEMORY + 0x100;
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 0x10000).unwrap();
    let mut data = Default::default();
    let mut kernel: crate::kernel::Kernel = Default::default();
    let image = Default::default();
    kernel.audio.render_clients.insert(DRIVER, CLIENT_BLOCK);
    let mut call = |kernel: &mut crate::kernel::Kernel,
                    function: fn(&mut Call) -> Result<Outcome, Failure>,
                    registers: &[(usize, u64)]| {
        let mut state = ThreadState::default();
        for &(register, value) in registers {
            state.gpr[register] = value;
        }
        function(&mut Call {
            state: &mut state,
            memory: &mut memory,
            data: &mut data,
            kernel,
            image: &image,
        })
    };
    let client_thread = [(31, u64::from(CLIENT_BLOCK))];
    let waiting = call(&mut kernel, super::xaudio::wait_for_frame, &client_thread);
    assert!(matches!(waiting, Ok(Outcome::Wait(_))));
    let woken = call(
        &mut kernel,
        super::xaudio::end_if_unregistered,
        &client_thread,
    );
    assert!(matches!(woken, Ok(Outcome::Return(_))));

    let waiting = call(&mut kernel, super::xaudio::wait_for_frame, &client_thread);
    assert!(matches!(waiting, Ok(Outcome::Wait(_))));
    let unregistered = call(
        &mut kernel,
        super::xaudio::x_audio_unregister_render_driver_client,
        &[(3, u64::from(DRIVER))],
    );
    assert_eq!(returned(unregistered), 0);
    // Unregistered during that wait: on waking it ends instead of calling back
    let woken = call(
        &mut kernel,
        super::xaudio::end_if_unregistered,
        &client_thread,
    );
    assert!(matches!(woken, Ok(Outcome::ExitThread(0))));
}

/// Creating a kernel callback must not invalidate unrelated translations. A title can
/// unregister and replace audio clients while an old client is still asleep.
#[test]
fn audio_clients_share_code_without_invalidating_live_stubs() {
    use super::xaudio::{
        end_if_unregistered, x_audio_register_render_driver_client as register,
        x_audio_unregister_render_driver_client as unregister,
    };
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 0x1000).unwrap();
    let mut data = crate::system_data::SystemData::default();
    let exit = data.allocate_code(&mut memory, 8).unwrap();
    memory.write_u32(exit, crate::loader::SC).unwrap();
    memory.watch_code(exit).unwrap();
    let epoch = memory.code_epoch();
    let mut call = Call {
        state: &mut ThreadState::default(),
        memory: &mut memory,
        data: &mut data,
        kernel: &mut Default::default(),
        image: &Default::default(),
    };
    call.state.gpr[3] = MEMORY.into();
    call.state.gpr[4] = (MEMORY + 8).into();
    call.memory.write_u32(MEMORY, 0x8200_0000).unwrap();
    call.memory.write_u32(MEMORY + 4, 17).unwrap();
    assert_eq!(returned(register(&mut call)), 0);
    assert_eq!(call.memory.code_epoch(), epoch);
    let old = &call.kernel.scheduler.threads[0].state;
    let (stub, client) = (old.pc, old.gpr[31]);
    call.memory.watch_code(stub).unwrap();
    let driver = call.memory.read_u32(MEMORY + 8).unwrap();
    call.memory.write_u32(MEMORY + 4, 29).unwrap();
    assert_eq!(returned(register(&mut call)), 0);
    let new = &call.kernel.scheduler.threads[1].state;
    let other = new.gpr[31];
    assert_eq!(new.pc, stub);
    assert_eq!(call.memory.code_epoch(), epoch);
    assert_ne!(client, other);
    assert_eq!(call.memory.read_u32(client as u32 + 4).unwrap(), 17);
    assert_eq!(call.memory.read_u32(other as u32 + 4).unwrap(), 29);
    call.state.gpr[3] = driver.into();
    assert_eq!(returned(unregister(&mut call)), 0);
    call.state.gpr[31] = client;
    assert!(matches!(
        end_if_unregistered(&mut call),
        Ok(Outcome::ExitThread(0))
    ));
    call.state.gpr[31] = other;
    assert!(matches!(
        end_if_unregistered(&mut call),
        Ok(Outcome::Return(_))
    ));
    // A real edit of executable bytes must still invalidate the translations.
    call.memory.write_u32(exit, crate::loader::BLR).unwrap();
    assert_ne!(call.memory.code_epoch(), epoch);
}

#[test]
fn graphics_interrupt_registration_reuses_watched_code() {
    use super::video::vd_set_graphics_interrupt_callback as register;
    let mut call = Call {
        state: &mut ThreadState::default(),
        memory: &mut GuestMemory::new(),
        data: &mut Default::default(),
        kernel: &mut Default::default(),
        image: &Default::default(),
    };
    call.memory.map(MEMORY, 0x1000).unwrap();
    call.state.gpr[13] = MEMORY.into();
    call.state.gpr[3] = 0x8200_0000;
    assert_eq!(returned(register(&mut call)), 0);
    let stub = call.kernel.scheduler.threads[0].state.pc;
    call.memory.watch_code(stub).unwrap();
    let epoch = call.memory.code_epoch();
    for callback in [0, 0x8200_0100] {
        call.state.gpr[3] = callback;
        assert_eq!(returned(register(&mut call)), 0);
    }
    assert_eq!(call.memory.code_epoch(), epoch);
    assert_eq!(call.kernel.scheduler.threads.last().unwrap().state.pc, stub);
    assert_eq!(
        call.kernel.graphics.interrupt_callback,
        Some((0x8200_0100, 0))
    );
}

/// DOOM 3 BFG: the title's main thread (priority 1) spins on the processor that takes the
/// graphics interrupts until the GPU goes on, which needs the interrupt callback to run
#[test]
fn the_graphics_interrupt_thread_outranks_a_spinning_title_thread() {
    use super::video::vd_set_graphics_interrupt_callback as register;
    const WORKERS: usize = 6;
    let mut call = Call {
        state: &mut ThreadState::default(),
        memory: &mut GuestMemory::new(),
        data: &mut Default::default(),
        kernel: &mut Default::default(),
        image: &Default::default(),
    };
    call.memory.map(MEMORY, 0x1000).unwrap();
    call.state.gpr[13] = MEMORY.into();
    call.state.gpr[3] = 0x8200_0000;
    assert_eq!(returned(register(&mut call)), 0);
    let interrupt = call.kernel.scheduler.threads.len() - 1;
    let title = crate::system::create_thread(
        call.memory,
        call.data,
        call.kernel,
        0x4000,
        MEMORY,
        &[],
        false,
    )
    .unwrap();
    let scheduler = &mut call.kernel.scheduler;
    scheduler.threads[title].affinity = scheduler.threads[interrupt].affinity;
    // As high as an audio client's thread: an interrupt still goes first
    for priority in [1, 31] {
        scheduler.threads[title].priority = priority;
        for mut cursor in 0..scheduler.threads.len() {
            assert_eq!(
                scheduler.next_runnable_for(0, 0, WORKERS, &mut cursor),
                Some(interrupt)
            );
        }
        // Running, the title's thread is put out for it
        scheduler.threads[title].running = true;
        assert!(scheduler.outranked(title, WORKERS));
        assert_eq!(scheduler.worker_masks::<WORKERS>(0).1, 1);
        scheduler.threads[title].running = false;
    }
}

#[test]
fn section_lookup_uses_the_requested_modules_resources() {
    use crate::kernel::modules::Module;
    use frey_formats::xex::resources::Resource;

    let resource = |address| Resource {
        name: "shared".into(),
        address,
        size: 128,
    };
    let mut image = crate::loader::LoadedImage::default();
    image.module_handle = 0x9100_0000;
    image.resources.push(resource(0x8200_1000));
    let mut kernel = crate::kernel::Kernel::default();
    let dll = 0x9000_0000;
    kernel.modules.loaded.push(Module {
        name: "audio.dll".into(),
        handle: dll,
        base: 0x8800_0000,
        exports: Default::default(),
        references: 1,
        resources: vec![resource(0x8800_2000)],
    });
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 4096).unwrap();
    memory.write_bytes(MEMORY, b"shared\0").unwrap();
    let mut call = Call {
        memory: &mut memory,
        kernel: &mut kernel,
        image: &image,
        state: &mut ThreadState::default(),
        data: &mut Default::default(),
    };
    call.state.gpr[4] = (MEMORY + 16).into();
    assert_eq!(
        returned(super::executable::xex_get_module_handle(&mut call)),
        0
    );
    let title = call.memory.read_u32(MEMORY + 16).unwrap();
    assert_eq!(title, image.module_handle);
    for (handle, expected) in [(dll, 0x8800_2000), (title, 0x8200_1000)] {
        call.state.gpr[3..7].copy_from_slice(&[
            handle.into(),
            MEMORY.into(),
            (MEMORY + 8).into(),
            (MEMORY + 12).into(),
        ]);
        assert_eq!(
            returned(super::executable::xex_get_module_section(&mut call)),
            0
        );
        assert_eq!(call.memory.read_u32(MEMORY + 8).unwrap(), expected);
        assert_eq!(call.memory.read_u32(MEMORY + 12).unwrap(), 128);
    }
}

#[test]
fn aes_cbc_updates_the_feed_in_place() {
    // NIST SP 800-38A, F.2.1 / F.2.2, first block.
    let key = 0x2b7e151628aed2a6abf7158809cf4f3cu128.to_be_bytes();
    let iv = 0x000102030405060708090a0b0c0d0e0fu128.to_be_bytes();
    let plain = 0x6bc1bee22e409f96e93d7e117393172au128.to_be_bytes();
    let cipher = 0x7649abac8119b246cee98e9b12e9197du128.to_be_bytes();
    let (state, data, feed) = (MEMORY, MEMORY + 512, MEMORY + 528);
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 4096).unwrap();
    memory.write_bytes(data, &key).unwrap();
    let mut call = Call {
        memory: &mut memory,
        kernel: &mut Default::default(),
        image: &Default::default(),
        state: &mut ThreadState::default(),
        data: &mut Default::default(),
    };
    call.state.gpr[3..8].copy_from_slice(&[
        state.into(),
        data.into(),
        16,
        data.into(),
        feed.into(),
    ]);
    returned(super::crypt::xe_crypt_aes_key(&mut call));
    for (encrypt, input, expected) in [(1, plain, cipher), (0, cipher, plain)] {
        call.state.gpr[8] = encrypt;
        call.memory.write_bytes(data, &input).unwrap();
        call.memory.write_bytes(feed, &iv).unwrap();
        returned(super::crypt::xe_crypt_aes_cbc(&mut call));
        let mut block = [0; 16];
        call.memory.read(data, &mut block).unwrap();
        assert_eq!(block, expected);
        call.memory.read(feed, &mut block).unwrap();
        assert_eq!(block, cipher);
    }
}
