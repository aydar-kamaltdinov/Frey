// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Tests of kernel imports through real `Call`s.

use frey_cpu::memory::Memory;
use frey_cpu::state::ThreadState;

use super::super::{find, Call, Failure, Outcome};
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

#[test]
fn delay_yields_when_due_and_otherwise_parks_without_objects() {
    use crate::kernel::scheduler::WaitKind;

    let (result, _) = run(
        |call| {
            call.kernel.clock.pause();
            let now = call.kernel.clock.system_time();
            for (interval, expected) in [
                (0, None),
                (now - 1, None),
                (now + 3, Some(now + 3)),
                ((-7i64) as u64, Some(now + 7)),
            ] {
                call.memory.write_u64(MEMORY, interval)?;
                let outcome = super::sync::ke_delay_execution_thread(call)?;
                match (expected, outcome) {
                    (None, Outcome::YieldZero) if interval == 0 => {}
                    (None, Outcome::Yield(0)) if interval != 0 => {}
                    (Some(deadline), Outcome::Wait(wait)) => {
                        assert!(wait.objects.is_empty());
                        assert_eq!(wait.kind, WaitKind::Delay);
                        assert_eq!(wait.deadline, Some(deadline));
                    }
                    (_, other) => panic!("unexpected delay result: {other:?}"),
                }
            }
            Ok(Outcome::Return(0))
        },
        &[0, 0, u64::from(MEMORY)],
        |_| {},
    );
    assert_eq!(returned(result), 0);
}

#[test]
fn named_events_share_one_object_until_the_last_handle_closes() {
    use super::sync;
    use crate::{hle::status, kernel::objects};

    const ATTRIBUTES: u32 = MEMORY;
    const STRING: u32 = MEMORY + 0x10;
    const BUFFER: u32 = MEMORY + 0x20;
    const OUT: u32 = MEMORY + 0x40;
    const ROOT: u32 = (-4i32) as u32;
    const CASE_INSENSITIVE: u32 = 0x40;
    const OPEN_IF: u32 = 0x80;
    const NOT_FOUND: u64 = status::OBJECT_NAME_NOT_FOUND as u64;

    fn open(call: &mut Call) -> u64 {
        call.state.gpr[3..7].copy_from_slice(&[ATTRIBUTES.into(), 0, 0, OUT.into()]);
        returned(sync::ob_open_object_by_name(call))
    }

    fn create(call: &mut Call, initial: u64) -> u64 {
        call.state.gpr[3..7].copy_from_slice(&[OUT.into(), ATTRIBUTES.into(), 0, initial]);
        returned(sync::nt_create_event(call))
    }

    fn close(call: &mut Call, handle: u32) {
        call.state.gpr[3] = handle.into();
        assert_eq!(returned(sync::nt_close(call)), 0);
    }

    let (result, _) = run(
        |call| {
            call.memory.write_u32(ATTRIBUTES, ROOT)?;
            call.memory.write_u32(ATTRIBUTES + 4, STRING)?;
            call.memory.write_u32(ATTRIBUTES + 8, 0)?;
            call.memory.write_u16(STRING, 5)?;
            call.memory.write_u16(STRING + 2, 5)?;
            call.memory.write_u32(STRING + 4, BUFFER)?;
            call.memory.write_bytes(BUFFER, b"Ready")?;

            assert_eq!(open(call), NOT_FOUND);
            assert_eq!(create(call, 1), 0);
            let first = call.memory.read_u32(OUT)?;
            let event = call.kernel.handles.object(first).unwrap();
            assert_eq!(create(call, 0), u64::from(status::OBJECT_NAME_COLLISION));

            call.memory.write_u32(ATTRIBUTES, (-3i32) as u32)?;
            assert_eq!(open(call), NOT_FOUND);
            call.memory.write_u32(ATTRIBUTES, ROOT)?;
            call.memory.write_u8(BUFFER, b'r')?;
            assert_eq!(open(call), NOT_FOUND);
            call.memory.write_u32(ATTRIBUTES + 8, CASE_INSENSITIVE)?;
            assert_eq!(open(call), 0);
            let second = call.memory.read_u32(OUT)?;
            assert_ne!(first, second);
            assert_eq!(call.kernel.handles.object(second), Some(event));

            call.memory
                .write_u32(ATTRIBUTES + 8, CASE_INSENSITIVE | OPEN_IF)?;
            assert_eq!(create(call, 0), u64::from(status::OBJECT_NAME_EXISTS));
            let third = call.memory.read_u32(OUT)?;
            assert_ne!(third, first);
            assert_ne!(third, second);
            assert_eq!(call.kernel.handles.object(third), Some(event));
            assert_eq!(objects::signal_state(call.memory, event)?, 1);

            close(call, first);
            close(call, third);
            assert_eq!(open(call), 0);
            let last = call.memory.read_u32(OUT)?;
            assert_eq!(call.kernel.handles.object(last), Some(event));
            close(call, second);
            close(call, last);
            assert_eq!(open(call), NOT_FOUND);
            Ok(Outcome::Return(0))
        },
        &[],
        |_| {},
    );
    assert_eq!(returned(result), 0);
}

#[test]
fn random_bytes_respect_the_guest_buffer_and_reject_wraparound() {
    let fill = find("xboxkrnl.exe", "XeCryptRandom").unwrap();
    assert_eq!(returned(run(fill, &[0, 0], |_| {}).0), 0);
    let start = MEMORY + 0xFFF;
    let count = 1056;
    let (result, mut memory) = run(fill, &[start.into(), count.into()], |memory| {
        memory.write_u8(start - 1, 0xAB).unwrap();
        memory.write_u8(start + count, 0xCD).unwrap();
    });
    assert_eq!(returned(result), 0);
    assert_eq!(memory.read_u8(start - 1).unwrap(), 0xAB);
    assert_eq!(memory.read_u8(start + count).unwrap(), 0xCD);
    // The exact bytes are unpredictable. Check that the final partial chunk
    // reaches memory by placing it beyond the end of the mapping.
    let end = MEMORY + 0x10000;
    let (fault, _) = run(fill, &[(end - 1024).into(), count.into()], |_| {});
    assert!(matches!(fault, Err(Failure::Memory(_))));
    let (wrap, _) = run(fill, &[u32::MAX.into(), 2], |_| {});
    assert!(matches!(wrap, Err(Failure::Unsupported(_))));
}

#[test]
fn changing_another_threads_affinity_keeps_its_live_processor_until_handoff() {
    use crate::{kernel::layout::pcr, system::create_thread};

    let (result, _) = run(
        |call| {
            let set = find("xboxkrnl.exe", "KeSetAffinityThread").unwrap();
            let spawn =
                |c: &mut Call| create_thread(c.memory, c.data, c.kernel, 0, MEMORY, &[], false);
            let target = spawn(call)?;
            let caller = spawn(call)?;
            let waiting = spawn(call)?;
            let scheduler = &mut call.kernel.scheduler;
            let pcr = scheduler.threads[target].block.pcr;
            call.state.gpr[13] = scheduler.threads[caller].block.pcr.into();
            call.state.gpr[3] = scheduler.threads[target].block.kthread.into();
            call.state.gpr[4] = 1 << 1;
            call.state.gpr[5] = MEMORY.into();
            scheduler.threads[caller].set_affinity(call.memory, 1 << 1)?;
            scheduler.threads[caller].start_on_worker();
            scheduler.threads[target].start_on_worker();
            scheduler.threads[waiting].priority = 1;
            assert_eq!(returned(set(call)), 0);
            assert_eq!(call.memory.read_u32(MEMORY)?, 0);
            assert_eq!(call.memory.read_u8(pcr + pcr::PROCESSOR_NUMBER)?, 0);
            let scheduler = &mut call.kernel.scheduler;
            assert_eq!(scheduler.threads[target].processor(), 0);
            assert_eq!(scheduler.worker_masks::<2>(0, |_, _, _| false), (0, 1));

            // Another change before the return updates the requested mask only.
            call.state.gpr[4] = 1 << 2;
            assert_eq!(returned(set(call)), 0);
            assert_eq!(call.memory.read_u32(MEMORY)?, 1 << 1);
            let thread = &mut call.kernel.scheduler.threads[target];
            assert_eq!(thread.active_affinity(), 0);
            assert!(thread.return_from_worker(call.memory)?);
            assert_eq!(thread.processor(), 2);
            assert_eq!(call.memory.read_u8(pcr + pcr::PROCESSOR_NUMBER)?, 2);
            assert!(thread.runs_on(2, 3));

            // Resetting our own mask also yields, then moves the PCR back to CPU 0.
            thread.start_on_worker();
            call.state.gpr[13] = pcr.into();
            call.state.gpr[4] = 0;
            assert!(matches!(set(call)?, Outcome::Yield(0)));
            assert_eq!(call.memory.read_u32(MEMORY)?, 1 << 2);
            assert_eq!(call.memory.read_u8(pcr + pcr::PROCESSOR_NUMBER)?, 2);
            let thread = &mut call.kernel.scheduler.threads[target];
            assert!(thread.return_from_worker(call.memory)?);
            assert_eq!(thread.processor(), 0);
            assert_eq!(call.memory.read_u8(pcr + pcr::PROCESSOR_NUMBER)?, 0);
            Ok(Outcome::Return(0))
        },
        &[],
        |_| {},
    );
    assert_eq!(returned(result), 0);
}

#[test]
fn exclusive_read_write_locks_wake_one_waiter_per_release() {
    use crate::system::create_thread;
    const OTHER: u32 = MEMORY + 0x100;

    let (result, _) = run(
        |call| {
            let initialize = find("xboxkrnl.exe", "ExInitializeReadWriteLock").unwrap();
            let acquire = find("xboxkrnl.exe", "ExAcquireReadWriteLockExclusive").unwrap();
            let release = find("xboxkrnl.exe", "ExReleaseReadWriteLock").unwrap();
            let spawn =
                |c: &mut Call| create_thread(c.memory, c.data, c.kernel, 0, MEMORY, &[], false);
            let owner = spawn(call)?;
            call.state.gpr[13] = call.kernel.scheduler.threads[owner].block.pcr.into();
            for lock in [MEMORY, OTHER] {
                call.state.gpr[3] = lock.into();
                assert_eq!(returned(initialize(call)), 0);
                assert_eq!(returned(acquire(call)), 0);
            }
            let mut waiters = Vec::new();
            for _ in 0..2 {
                let id = spawn(call)?;
                call.state.gpr[13] = call.kernel.scheduler.threads[id].block.pcr.into();
                call.state.gpr[3] = MEMORY.into();
                let Outcome::Wait(wait) = acquire(call)? else {
                    panic!("exclusive lock already held")
                };
                assert_eq!(wait.deadline, None);
                call.kernel.scheduler.park(id, wait);
                call.kernel.scheduler.threads[id].start_on_worker();
                waiters.push(id);
            }
            call.state.gpr[13] = call.kernel.scheduler.threads[owner].block.pcr.into();
            call.state.gpr[3] = OTHER.into();
            assert_eq!(returned(release(call)), 0);
            call.kernel.scheduler.wake(call.memory, 0)?;
            assert_eq!(call.kernel.scheduler.runnable_count(), 1);

            call.state.gpr[3] = MEMORY.into();
            while !waiters.is_empty() {
                assert!(matches!(release(call)?, Outcome::Yield(0)));
                let scheduler = &mut call.kernel.scheduler;
                // The first release arrives before the workers return the guest registers.
                scheduler.wake(call.memory, 1)?;
                scheduler.wake(call.memory, 2)?;
                for &id in &waiters {
                    let thread = &mut scheduler.threads[id];
                    thread.running_affinity = None;
                    thread.take_satisfied_wait();
                }
                let ready = |&id: &usize| scheduler.threads[id].runnable();
                let next = waiters.remove(waiters.iter().position(ready).unwrap());
                assert!(!waiters.iter().any(ready));
                call.state.gpr[13] = scheduler.threads[next].block.pcr.into();
            }
            assert_eq!(returned(release(call)), 0);
            acquire(call)
        },
        &[],
        |_| {},
    );
    assert_eq!(returned(result), 0);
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
fn xe_crypt_swaps_32_qwords_in_place_without_reordering_them() {
    let address = MEMORY + 4; // The guest only aligns this buffer to four bytes.
    let input: [u8; 256] = std::array::from_fn(|i| i as u8);
    let (outcome, mut memory) = run(
        find("xboxkrnl.exe", "XeCryptBnQw_SwapDwQwLeBe").unwrap(),
        &[address as u64, address as u64, 32],
        |m| {
            m.write_bytes(address, &input).unwrap();
            m.write_u64(address + 256, 42).unwrap();
        },
    );
    returned(outcome);
    let mut output = [0; 256];
    memory.read(address, &mut output).unwrap();
    assert_eq!(output, std::array::from_fn(|i| input[i ^ 7]));
    assert_eq!(memory.read_u64(address + 256).unwrap(), 42);
}

#[test]
fn xe_crypt_verifies_an_openssl_rsa_sha1_signature() {
    const KEY: u32 = MEMORY;
    const SIGNATURE: u32 = MEMORY + 0x200;
    const BLOCK: u32 = MEMORY + 0x300;
    const HASH: u32 = MEMORY + 0x400;

    fn invoke(call: &mut Call, name: &str, args: [u32; 3]) -> u64 {
        call.state.gpr[3..6].copy_from_slice(&args.map(u64::from));
        returned(find("xboxkrnl.exe", name).unwrap()(call))
    }

    fn verify(call: &mut Call, bytes: u32) -> u64 {
        invoke(call, "XeCryptBnDwLePkcs1Verify", [HASH, BLOCK, bytes])
    }

    let (result, _) = run(
        |call| {
            let args = [SIGNATURE, BLOCK, KEY];
            let rsa = "XeCryptBnQwNeRsaPubCrypt";
            assert_eq!(invoke(call, rsa, [KEY + 16, BLOCK, KEY]), 0);
            assert_eq!(invoke(call, rsa, args), 1);
            // First and last QWORD of the OpenSSL recovered message, in guest order.
            assert_eq!(call.memory.read_u64(BLOCK)?, 0x7850_c26c_9cd0_d89d);
            assert_eq!(call.memory.read_u64(BLOCK + 248)?, 0x0001_ffff_ffff_ffff);
            invoke(call, "XeCryptBnQw_SwapDwQwLeBe", [BLOCK, BLOCK, 32]);
            assert_eq!(verify(call, 256), 1);
            assert_eq!(verify(call, 255), 0);
            assert_eq!(verify(call, u32::MAX), 0);
            for address in [HASH, BLOCK + 128] {
                let original = call.memory.read_u8(address)?;
                call.memory.write_u8(address, original ^ 1)?;
                assert_eq!(verify(call, 256), 0);
                call.memory.write_u8(address, original)?;
            }
            call.memory.write_u32(KEY, 0)?;
            assert_eq!(invoke(call, rsa, args), 0);
            Ok(Outcome::Return(0))
        },
        &[],
        |m| {
            // OpenSSL dgst -sha1 -sign on the three bytes "abc". Modulus and
            // signature are in guest order, least significant 64-bit word first.
            m.write_u32(KEY, 32).unwrap();
            m.write_u32(KEY + 4, 65537).unwrap();
            let mut write_hex = |address, hex: &str| {
                let bytes: Vec<_> = (0..hex.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                    .collect();
                m.write_bytes(address, &bytes).unwrap();
            };
            write_hex(HASH, "a9993e364706816aba3e25717850c26c9cd0d89d");
            write_hex(
                KEY + 16,
                "000c54f3b2543459c51a53e787f99c1b30a593ee8e2672acded0cc03f83be9f3\
                 f4ef04af0678cb6bf28703de14ebfd39b61a2d6920ee071036d8eacb7b837aad\
                 770981d7e306e65c99211edc673f9c1385297665e49993d34cb1cbc23627a954\
                 d47414edccf239046d6a2514a7002d97ef04e21e2a07965fc71ecfcc3575978a\
                 2e922dcc2f84d456514937178d1afb8f267e23f1a6ae8866648876ab03bbdd52\
                 f06e5d7620426c0f51869e72d3f90fb6d3077eb9ab764a7b39d796e0b8b9ee31\
                 e306b053a72a5e533b5326d802c89c8605f288fda9e191d8e98aa9016654f91c\
                 c578af284914f215ba4967c4c236988c4812803f12daa9889f29de2573cff524",
            );
            write_hex(
                SIGNATURE,
                "70e991cc1537393f84eab1f0e6908d5ff97b8c49dbe4d5acced9620b2a01a9da\
                 70f0052ea8d8d95bb65bc0936d17d48fc2e7f44d9faf56977a128dec519c06b8\
                 f7e8f3a7b165901f77610b4daedb9e068de9d615283dfae1424b8e2c334a54c1\
                 96da555d5a0d5cdcbb9a99ee03946eaaca84ce1640bc098b2ad740b1b5391f50\
                 baa5118d0247ddc6ca1e6e6fcb03a7f373c17c28136d15de01ea2be8982c5aeb\
                 f6ea6c61c66c52377e702ab6b278f7b6255a140e3b5e33018864fffebe9d35a0\
                 663b6f28f91011cf3d4f86b5c2ad7fa0fef1038c690b61dee833781e78094bd9\
                 41e78cf25cf7c1f18249a4b45348ad88baf2214a97b0f78a83c9c7e310dc42c1",
            );
        },
    );
    returned(result);
}

#[test]
fn xe_crypt_public_key_calls_propagate_guest_memory_faults() {
    let start = u64::from(MEMORY);
    let end = start + 0x10000;
    for (name, args) in [
        ("XeCryptBnQw_SwapDwQwLeBe", [start, end, 1]),
        ("XeCryptBnQwNeRsaPubCrypt", [start, start, end]),
        ("XeCryptBnDwLePkcs1Verify", [start, end - 255, 256]),
    ] {
        let (result, _) = run(find("xboxkrnl.exe", name).unwrap(), &args, |_| {});
        assert!(matches!(result, Err(Failure::Memory(_))), "{name}");
    }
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
fn graphics_interrupt_registration_reuses_the_dispatcher_and_watched_code() {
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
    let event = call.kernel.graphics.interrupt_event;
    call.memory.watch_code(stub).unwrap();
    let epoch = call.memory.code_epoch();
    for callback in [0, 0x8200_0100] {
        call.state.gpr[3] = callback;
        assert_eq!(returned(register(&mut call)), 0);
    }
    assert_eq!(call.memory.code_epoch(), epoch);
    assert_eq!(call.kernel.scheduler.threads.len(), 1);
    assert_eq!(call.kernel.scheduler.threads[0].state.pc, stub);
    assert_eq!(call.kernel.graphics.interrupt_event, event);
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
        scheduler.threads[title].start_on_worker();
        assert!(scheduler.outranked(title, WORKERS));
        assert_eq!(scheduler.worker_masks::<WORKERS>(0, |_, _, _| false).1, 1);
        scheduler.threads[title].running_affinity = None;
    }
}

#[test]
fn xam_load_and_lookup_share_the_resident_party_exports() {
    use super::executable::*;
    let mut memory = GuestMemory::new();
    memory.map(MEMORY, 4096).unwrap();
    memory.write_bytes(MEMORY, b"XAM.XEX\0").unwrap();
    let mut call = Call {
        memory: &mut memory,
        kernel: &mut Default::default(),
        image: &Default::default(),
        state: &mut ThreadState::default(),
        data: &mut Default::default(),
    };
    let out = MEMORY + 16;
    for count in 1..=2 {
        call.state.gpr[3..7].copy_from_slice(&[MEMORY.into(), 9, 0, out.into()]);
        assert_eq!(returned(xex_load_image(&mut call)), 0);
        assert_eq!(call.kernel.modules.xam_references, count);
    }
    let handle = call.memory.read_u32(out).unwrap();
    assert_ne!(handle, 0);
    for ordinal in [0xAFF, 0xB00, 0xB0B, 0xB10, 0x305, 0x30B] {
        call.state.gpr[3..6].copy_from_slice(&[handle.into(), ordinal, out.into()]);
        assert_eq!(returned(xex_get_procedure_address(&mut call)), 0);
        assert_ne!(call.memory.read_u32(out).unwrap(), 0);
    }
    assert_eq!(call.kernel.modules.new_thunks.len(), 6);
    let query = find("xam.xex", "XamPartyGetUserList").unwrap();
    call.memory.write_u32(out, 0x1234).unwrap();
    call.state.gpr[3..5].copy_from_slice(&[1, out.into()]);
    assert_eq!(returned(query(&mut call)), 0x807D_0003);
    assert_eq!(call.memory.read_u32(out).unwrap(), 0x1234);
    for count in [1, 0] {
        call.state.gpr[3] = handle.into();
        assert_eq!(returned(xex_unload_image(&mut call)), 0);
        assert_eq!(call.kernel.modules.xam_references, count);
    }
    call.state.gpr[3..5].copy_from_slice(&[MEMORY.into(), out.into()]);
    assert_eq!(returned(xex_get_module_handle(&mut call)), 0);
    assert_eq!(call.memory.read_u32(out).unwrap(), handle);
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
