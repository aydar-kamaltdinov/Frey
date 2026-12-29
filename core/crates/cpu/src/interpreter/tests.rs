// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Interpreter behaviour, one rule per test, on a flat fake memory.

use super::{Exit, Interpreter};
use crate::isa::table;
use crate::memory::{FlatMemory, Memory, MemoryFault};
use crate::state::{cr, ThreadState};

const BASE: u32 = 0x8200_0000;
const SIZE: usize = 0x1_0000;
const DATA: u32 = BASE + 0x8000;

/// Runs `words` from BASE until they are used up; returns the state.
fn run(
    words: &[u32],
    setup: impl FnOnce(&mut ThreadState, &mut FlatMemory),
) -> (ThreadState, FlatMemory) {
    let _engines = crate::test_engines::shared();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    for (index, word) in words.iter().enumerate() {
        memory.write_u32(BASE + 4 * index as u32, *word).unwrap();
    }
    let mut state = ThreadState {
        pc: BASE,
        ..ThreadState::default()
    };
    setup(&mut state, &mut memory);
    let end = BASE + 4 * words.len() as u32;
    let mut steps = 0;
    while state.pc != end {
        if let Some(exit) = interpreter.step(&mut state, &mut memory) {
            panic!("stopped at {:08X}: {exit:?}", state.pc);
        }
        steps += 1;
        assert!(steps < 1000, "runaway");
    }
    (state, memory)
}

#[test]
fn retries_a_first_instruction_fetch_invalidated_by_a_write() {
    struct RewrittenCode {
        word: u32,
        epoch: u64,
        watched: bool,
        rewrite_on_read: bool,
    }

    impl Memory for RewrittenCode {
        fn read(&mut self, address: u32, buffer: &mut [u8]) -> Result<(), MemoryFault> {
            assert_eq!(address, BASE);
            buffer.copy_from_slice(&self.word.to_be_bytes());
            if std::mem::take(&mut self.rewrite_on_read) {
                // Model another view's store after the read copied the old word.
                self.write_u32(address, 0x3860_0007)?; // li r3,7
            }
            Ok(())
        }

        fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryFault> {
            assert_eq!(address, BASE);
            self.word = u32::from_be_bytes(data.try_into().unwrap());
            if std::mem::take(&mut self.watched) {
                self.epoch += 1;
            }
            Ok(())
        }

        fn watch_code(&mut self, address: u32) -> Result<(), MemoryFault> {
            assert_eq!(address, BASE);
            self.watched = true;
            Ok(())
        }

        fn code_epoch(&self) -> u64 {
            self.epoch
        }
    }

    let mut memory = RewrittenCode {
        word: 0x3860_0001, // li r3,1
        epoch: 0,
        watched: false,
        rewrite_on_read: true,
    };
    let _engines = crate::test_engines::shared();
    let mut interpreter = Interpreter::new();
    let mut state = ThreadState {
        pc: BASE,
        ..ThreadState::default()
    };
    assert_eq!(interpreter.step(&mut state, &mut memory), None);
    assert_eq!(state.gpr[3], 7);

    // Retrying must restore the watch, including for writes after the new word was cached.
    memory.write_u32(BASE, 0x3860_0009).unwrap(); // li r3,9
    state.pc = BASE;
    assert_eq!(interpreter.step(&mut state, &mut memory), None);
    assert_eq!(state.gpr[3], 9);
}

#[test]
fn cached_load_retry_keeps_its_exit_and_retires_only_on_completion() {
    use crate::memory::LoadError;

    struct Retry(FlatMemory, Option<LoadError>);
    impl Memory for Retry {
        fn code_epoch(&self) -> u64 {
            self.0.code_epoch()
        }
        fn read(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), MemoryFault> {
            self.0.read(address, bytes)
        }
        fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), MemoryFault> {
            self.0.write(address, bytes)
        }
        fn load(&mut self, address: u32, bytes: &mut [u8]) -> Result<(), LoadError> {
            if let Some(error) = self.1 {
                return Err(error);
            }
            self.0.load(address, bytes)
        }
    }

    let _engines = crate::test_engines::shared();
    let mut cpu = Interpreter::new();
    let mut memory = Retry(FlatMemory::new(BASE, SIZE), None);
    memory.write_u32(BASE, 0x84A4_0004).unwrap(); // lwzu r5,4(r4)
    memory.write_u32(BASE + 4, 0x4400_0002).unwrap(); // sc
    memory.write_u32(DATA, 42).unwrap();
    let fault = MemoryFault {
        address: DATA,
        write: false,
    };
    for _ in 0..2 {
        let mut state = ThreadState {
            pc: BASE,
            ..ThreadState::default()
        };
        state.gpr[4] = u64::from(DATA - 4);
        for error in [LoadError::Pending(7), LoadError::Fault(fault)] {
            memory.1 = Some(error);
            assert_eq!(
                cpu.run_block(&mut state, &mut memory, 64),
                (0, Some(error.into()))
            );
            assert_eq!((state.pc, state.retired_instructions), (BASE, 0));
            assert_eq!((state.gpr[4], state.gpr[5]), (u64::from(DATA - 4), 0));
        }
        memory.1 = None;
        assert_eq!(
            cpu.run_block(&mut state, &mut memory, 64),
            (2, Some(Exit::SystemCall { level: 0 }))
        );
        assert_eq!((state.pc, state.retired_instructions), (BASE + 8, 2));
        assert_eq!((state.gpr[4], state.gpr[5]), (u64::from(DATA), 42));
    }
}

#[test]
fn every_handler_name_is_a_table_row() {
    for (name, _) in super::handlers::handlers::<FlatMemory>() {
        assert!(
            table::all().any(|row| row.mnemonic == name),
            "{name} is not in the table"
        );
    }
}

#[test]
fn addi_with_ra_zero_loads_the_immediate() {
    // li r3,-1
    let (state, _) = run(&[0x3860_FFFF], |_, _| {});
    assert_eq!(state.gpr[3], u64::MAX);
}

#[test]
fn record_form_uses_the_low_word_in_32_bit_mode() {
    // add. r3,r4,r5 with a sum of 0x1_0000_0000: zero in the low word
    let (state, _) = run(&[0x7C64_2A15], |state, _| {
        state.gpr[4] = 0xFFFF_FFFF;
        state.gpr[5] = 1;
    });
    assert_eq!(state.gpr[3], 0x1_0000_0000);
    assert_eq!(state.cr_field(0), cr::EQ);
}

#[test]
fn subfc_sets_carry_when_no_borrow() {
    // subfc r3,r4,r5 = r5 - r4
    let (state, _) = run(&[0x7C64_2810], |state, _| {
        state.gpr[4] = 1;
        state.gpr[5] = 3;
    });
    assert_eq!(state.gpr[3], 2);
    assert!(state.xer.ca);
}

#[test]
fn rlwinm_extracts_a_field() {
    // rlwinm r3,r4,8,24,31: the top byte of the word
    let (state, _) = run(&[0x5483_463E], |state, _| state.gpr[4] = 0xAABB_CCDD);
    assert_eq!(state.gpr[3], 0xAA);
}

#[test]
fn srawi_sets_carry_for_negative_values_losing_ones() {
    // srawi r3,r4,1
    let (state, _) = run(&[0x7C83_0E70], |state, _| {
        state.gpr[4] = 0xFFFF_FFFF_FFFF_FFFF
    });
    assert_eq!(state.gpr[3], u64::MAX);
    assert!(state.xer.ca);
}

#[test]
fn compare_word_ignores_the_high_half() {
    // cmpwi cr7,r3,0
    let (state, _) = run(&[0x2F83_0000], |state, _| state.gpr[3] = 0x1_0000_0000);
    assert_eq!(state.cr_field(7), cr::EQ);
}

#[test]
fn branch_and_link_then_return() {
    // bl +8 ; (skipped) ; blr target returns past the skipped word
    let words = [0x4800_0009, 0x3860_0001, 0x4E80_0020];
    let _engines = crate::test_engines::shared();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    for (index, word) in words.iter().enumerate() {
        memory.write_u32(BASE + 4 * index as u32, *word).unwrap();
    }
    let mut state = ThreadState {
        pc: BASE,
        ..ThreadState::default()
    };
    interpreter.step(&mut state, &mut memory);
    assert_eq!(state.pc, BASE + 8);
    assert_eq!(state.lr, (BASE + 4) as u64);
    interpreter.step(&mut state, &mut memory);
    assert_eq!(state.pc, BASE + 4);
}

#[test]
fn bdnz_counts_down_the_low_word() {
    // mtctr r3 ; addi r4,r4,1 ; bdnz -4
    let (state, _) = run(&[0x7C69_03A6, 0x3884_0001, 0x4200_FFFC], |state, _| {
        state.gpr[3] = 0xFFFF_FFFF_0000_0003;
    });
    assert_eq!(state.gpr[4], 3);
}

#[test]
fn loads_and_stores_are_big_endian_and_update() {
    // stwu r4,4(r3) ; lhz r5,0(r3)
    let (state, memory) = run(&[0x9483_0004, 0xA0A3_0000], |state, _| {
        state.gpr[3] = DATA as u64;
        state.gpr[4] = 0x1122_3344;
    });
    assert_eq!(state.gpr[3], (DATA + 4) as u64);
    assert_eq!(state.gpr[5], 0x1122);
    assert_eq!(&memory.bytes[0x8004..0x8008], &[0x11, 0x22, 0x33, 0x44]);
}

#[test]
fn byte_reversed_load() {
    // lwbrx r3,0,r4
    let (state, _) = run(&[0x7C60_242C], |state, memory| {
        state.gpr[4] = DATA as u64;
        memory.write_u32(DATA, 0x1122_3344).unwrap();
    });
    assert_eq!(state.gpr[3], 0x4433_2211);
}

#[test]
fn reservation_succeeds_when_memory_is_unchanged() {
    let _engines = crate::test_engines::exclusive();
    // lwarx r3,0,r4 ; addi r3,r3,1 ; stwcx. r3,0,r4
    let (state, mut memory) = run(&[0x7C60_2028, 0x3863_0001, 0x7C60_212D], |state, memory| {
        state.gpr[4] = DATA as u64;
        memory.write_u32(DATA, 41).unwrap();
    });
    assert_eq!(state.cr_field(0) & cr::EQ, cr::EQ);
    assert_eq!(memory.read_u32(DATA).unwrap(), 42);
}

#[test]
fn store_conditional_without_reservation_fails() {
    // stwcx. r3,0,r4
    let (state, mut memory) = run(&[0x7C60_212D], |state, _| state.gpr[4] = DATA as u64);
    assert_eq!(state.cr_field(0) & cr::EQ, 0);
    assert_eq!(memory.read_u32(DATA).unwrap(), 0);
}

#[test]
fn mtmsrd_l1_only_changes_interrupt_enable() {
    // mtmsrd r13,1
    let (state, _) = run(&[0x7DA1_0164], |state, _| {
        state.msr = 0x8000;
        state.gpr[13] = 0x2;
    });
    assert_eq!(state.msr, 0x2);
}

#[test]
fn float_multiply_add_is_fused() {
    // fmadd f1,f2,f3,f4 = f2*f3+f4
    let (state, _) = run(&[0xFC22_20FA], |state, _| {
        state.fpr[2] = 2.0;
        state.fpr[3] = 3.0;
        state.fpr[4] = 1.0;
    });
    assert_eq!(state.fpr[1], 7.0);
}

/// fctiwz then fcfid, the way the console's compiler truncates a double (`fcfid` reads all 64
/// bits): the pair gives the truncated value for negative numbers too
#[test]
fn a_word_conversion_read_back_as_a_doubleword_keeps_its_sign() {
    const FCTIWZ_F8_F11: u32 = 0xFD00_581E;
    const FCFID_F8_F8: u32 = 0xFD00_469C;
    for (value, truncated) in [
        (-1.0, -1.0),
        (-1.75, -1.0),
        (2.5, 2.0),
        (-3.0e9, i32::MIN as f64),
        (f64::NAN, i32::MIN as f64),
    ] {
        let (state, _) = run(&[FCTIWZ_F8_F11, FCFID_F8_F8], |state, _| {
            state.fpr[11] = value
        });
        assert_eq!(state.fpr[8], truncated, "{value}");
    }
}

#[test]
fn single_load_converts_to_double() {
    // lfs f1,0(r3)
    let (state, _) = run(&[0xC023_0000], |state, memory| {
        state.gpr[3] = DATA as u64;
        memory.write_u32(DATA, 1.5f32.to_bits()).unwrap();
    });
    assert_eq!(state.fpr[1], 1.5);
}

#[test]
fn system_call_stops_past_the_instruction() {
    let _engines = crate::test_engines::shared();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    memory.write_u32(BASE, 0x4400_0002).unwrap();
    let mut state = ThreadState {
        pc: BASE,
        ..ThreadState::default()
    };
    assert_eq!(
        interpreter.step(&mut state, &mut memory),
        Some(Exit::SystemCall { level: 0 })
    );
    assert_eq!(state.pc, BASE + 4);
}

#[test]
fn unimplemented_rows_name_themselves() {
    let _engines = crate::test_engines::shared();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    // vpkd3d128 v0,v0,6,1,0 (type 6 has no implementation yet)
    memory
        .write_u32(BASE, (6 << 26) | 0x610 | (6 << 18) | (1 << 16))
        .unwrap();
    let mut state = ThreadState {
        pc: BASE,
        ..ThreadState::default()
    };
    let exit = interpreter.step(&mut state, &mut memory);
    assert!(
        matches!(
            exit,
            Some(Exit::Unimplemented {
                mnemonic: &"vpkd3d128 type 6",
                ..
            })
        ),
        "{exit:?}"
    );
    assert_eq!(state.pc, BASE);
}

#[test]
fn vpkd3d128_pack_3_puts_four_halves_after_the_first_four() {
    // Fallout: New Vegas 824596F4: vpkd3d128 v59,v60,5,2,2 ; vpkd3d128 v59,v56,5,3,0
    let floats = |values: [f32; 4]| {
        values.into_iter().fold(0u128, |value, float| {
            (value << 32) | float.to_bits() as u128
        })
    };
    let (state, _) = run(&[0x1B76_E695, 0x1B77_C615], |state, _| {
        state.vr[60] = floats([1.0, 2.0, 3.0, 4.0]);
        state.vr[56] = floats([5.0, 6.0, 7.0, 8.0]);
    });
    assert_eq!(state.vr[59], 0x3C00_4000_4200_4400_4500_4600_4700_4800_u128);
}

#[test]
fn vpkd3d128_64bit_pack_with_32bit_type_zeroes_upper_word() {
    // Red Dead Redemption 82942578: vpkd3d128 v51,v59,0,2,2 -> [0, 0, -1, -1]
    // Red Dead Redemption 8239939C: vpkd3d128 v50,v63,0,3,0 -> [-1, -1, 0, 0]
    let (state, _) = run(&[0x1A62_DE95, 0x1A43_FE15], |state, _| {
        state.vr[51] = u128::MAX;
        state.vr[59] = u128::MAX;
        state.vr[50] = u128::MAX;
        state.vr[63] = u128::MAX;
    });
    assert_eq!(state.vr[51], 0x0000_0000_0000_0000_FFFF_FFFF_FFFF_FFFF_u128);
    assert_eq!(state.vr[50], 0xFFFF_FFFF_FFFF_FFFF_0000_0000_0000_0000_u128);
}

/// Handler results must fit two registers (decision F8)
#[test]
fn exec_result_fits_two_registers() {
    assert!(std::mem::size_of::<super::ExecResult>() <= 16);
}

#[test]
fn vmx128_signed_fixed_point_to_float_uses_unsigned_scale() {
    // The signedness belongs to the integer lanes; the five-bit scale is 0..31.
    // In particular, 16, 17 and 31 must not become -16, -15 and -1.
    let pack = |words: [u32; 4]| {
        words
            .into_iter()
            .fold(0u128, |value, word| (value << 32) | word as u128)
    };
    for scale in 0..32 {
        // vcsxwfp128 v100,v101,scale: exercise both high register fields as well.
        let word = (6 << 26) | (4 << 21) | (3 << 2) | (5 << 11) | 3 | 688 | (scale << 16);
        let (state, _) = run(&[word], |state, _| {
            state.vr[101] = pack([0x4000_0000, 0xC000_0000, 0x8000_0000, 0]);
        });
        let magnitude = 2f32.powi(30 - scale as i32);
        let expected = [magnitude, -magnitude, -2f32.powi(31 - scale as i32), 0.0];
        assert_eq!(
            state.vr[100],
            pack(expected.map(f32::to_bits)),
            "scale {scale}"
        );
        assert_eq!(state.vscr, 0, "scale {scale} must not saturate");
    }
}

#[test]
fn vmx128_float_to_signed_fixed_point_uses_unsigned_scale() {
    let pack = |words: [u32; 4]| {
        words
            .into_iter()
            .fold(0u128, |value, word| (value << 32) | word as u128)
    };
    for scale in 0..32 {
        // vcfpsxws128 v100,v101,scale, with exact powers of two and no saturation.
        let word = (6 << 26) | (4 << 21) | (3 << 2) | (5 << 11) | 3 | 560 | (scale << 16);
        let (state, _) = run(&[word], |state, _| {
            state.vr[101] = pack([0.5, -0.5, 0.0, 2f32.powi(-(scale as i32))].map(f32::to_bits));
        });
        let magnitude = if scale == 0 { 0 } else { 1i32 << (scale - 1) };
        let expected = [magnitude as u32, (-magnitude) as u32, 0, 1];
        assert_eq!(state.vr[100], pack(expected), "scale {scale}");
        assert_eq!(state.vscr, 0, "scale {scale} must not saturate");
    }
}

#[test]
fn switching_guest_threads_on_an_unrelated_worker_preserves_a_reservation() {
    let _engines = crate::test_engines::exclusive();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    memory.write_u32(BASE, 0x7C60_2028).unwrap(); // lwarx r3,0,r4
    memory.write_u32(BASE + 4, 0x7C60_212D).unwrap(); // stwcx. r3,0,r4
    let mut state = ThreadState {
        pc: BASE,
        ..Default::default()
    };
    state.gpr[4] = DATA.into();
    assert_eq!(interpreter.step(&mut state, &mut memory), None);
    std::thread::spawn(|| {
        let mut other = FlatMemory::new(BASE, SIZE);
        other.write_u32(BASE, 0x6000_0000).unwrap(); // nop
        let mut cpu = Interpreter::new();
        let mut threads = [ThreadState::default(), ThreadState::default()];
        for thread in &mut threads {
            thread.pc = BASE;
            assert_eq!(cpu.step(thread, &mut other), None);
        }
    })
    .join()
    .unwrap();
    state.gpr[3] = 7;
    assert_eq!(interpreter.step(&mut state, &mut memory), None);
    assert_eq!(state.cr_field(0) & cr::EQ, cr::EQ);
    assert_eq!(memory.read_u32(DATA).unwrap(), 7);
}

#[test]
fn a_reservation_does_not_follow_a_thread_back_to_its_previous_worker() {
    let _engines = crate::test_engines::exclusive();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    memory.write_u32(BASE, 0x6000_0000).unwrap(); // nop
    memory.write_u32(BASE + 4, 0x7C60_2028).unwrap(); // lwarx r3,0,r4
    memory.write_u32(BASE + 8, 0x7C60_212D).unwrap(); // stwcx. r3,0,r4
    let mut state = ThreadState {
        pc: BASE,
        ..Default::default()
    };
    state.gpr[4] = DATA.into();
    assert_eq!(interpreter.step(&mut state, &mut memory), None);
    std::thread::scope(|scope| {
        scope.spawn(|| assert_eq!(Interpreter::new().step(&mut state, &mut memory), None));
    });
    state.gpr[3] = 7;
    assert_eq!(interpreter.step(&mut state, &mut memory), None);
    assert_eq!(state.cr_field(0) & cr::EQ, 0);
    assert_eq!(memory.read_u32(DATA).unwrap(), 0);
}

#[test]
fn audit_frey_reservation_detects_another_threads_aba_write() {
    let mut memory = FlatMemory::new(BASE, SIZE);
    memory.write_u32(BASE, 0x7C60_2028).unwrap(); // lwarx r3,0,r4
    memory.write_u32(BASE + 4, 0x7C60_212D).unwrap(); // stwcx. r3,0,r4
    memory.write_u32(BASE + 0x100, 0x90C4_0000).unwrap(); // stw r6,0(r4)
    memory.write_u32(DATA, 41).unwrap();
    let _engines = crate::test_engines::exclusive();
    let mut interpreter = Interpreter::new();
    let mut first = ThreadState {
        pc: BASE,
        ..ThreadState::default()
    };
    first.gpr[4] = DATA as u64;
    assert_eq!(interpreter.step(&mut first, &mut memory), None);
    let mut second = ThreadState {
        pc: BASE + 0x100,
        ..ThreadState::default()
    };
    second.gpr[4] = DATA as u64;
    for value in [42, 41] {
        second.pc = BASE + 0x100;
        second.gpr[6] = value;
        assert_eq!(interpreter.step(&mut second, &mut memory), None);
    }
    first.gpr[3] = 99;
    assert_eq!(interpreter.step(&mut first, &mut memory), None);
    assert_eq!(
        first.cr_field(0) & cr::EQ,
        0,
        "a store from another emulated thread must invalidate the reservation even after ABA"
    );
}

/// Non-Java mode flushes the denormal operands of every VMX float instruction, compares
/// included (AltiVec PEM 3.2.1): a denormal compares as ±0 there and as itself in Java mode.
/// Extended opcodes from the PEM's VXR table (vcmpeqfp 198, vcmpgefp 454, vcmpgtfp 710,
/// vcmpbfp 966; Rc in bit 21)
#[test]
fn float_compares_read_denormals_as_zero_in_non_java_mode() {
    const PRIMARY: u32 = 4;
    const VSCR_NON_JAVA: u32 = 1 << 16;
    const RECORD: u32 = 1 << 10;
    let compare = |extended: u32| (PRIMARY << 26) | (3 << 21) | (1 << 16) | (2 << 11) | extended;
    let decoder = crate::isa::decode::Decoder::new();
    let splat = |word: u32| (0..4).fold(0u128, |value, _| (value << 32) | u128::from(word));
    // v1 = smallest positive denormal, v2 = +0
    const DENORMAL: u32 = 1;
    let cases = [
        ("vcmpeqfp", 198, false, true),
        ("vcmpgefp", 454, true, true),
        ("vcmpgtfp", 710, true, false),
        // In bounds |v1| <= v2 only when v1 reads as 0: bit 31 (above) set otherwise
        ("vcmpbfp", 966, true, false),
    ];
    for (mnemonic, extended, java, non_java) in cases {
        let word = compare(extended) | RECORD;
        let decoded = decoder.decode(word).expect("compare decodes");
        assert_eq!(decoded.opcode.mnemonic, mnemonic);
        for (vscr, expected) in [(0, java), (VSCR_NON_JAVA, non_java)] {
            let (state, _) = run(&[word], |state, _| {
                state.vscr = vscr;
                state.vr[1] = splat(DENORMAL);
                state.vr[2] = 0;
            });
            let truth = if mnemonic == "vcmpbfp" {
                state.vr[3] != 0
            } else {
                state.vr[3] == u128::MAX
            };
            assert_eq!(truth, expected, "{mnemonic} vscr {vscr:#x}");
        }
    }
}

/// Non-Java mode detects underflow before rounding (AltiVec PEM 3.2.4.6): (1 - 2^-24) * 2^-126
/// lies halfway between the largest denormal and 2^-126 and rounds (ties to even) up to
/// 2^-126; that is the result in Java mode, and zero in non-Java mode. vmulfp128 v3,v1,v2
/// (VX128 form: primary 5, extended 0x090) and vmaddfp v3,v1,v4,v5 (VA form, xo 46) adding 0
#[test]
fn non_java_mode_flushes_results_tiny_before_rounding() {
    const VSCR_NON_JAVA: u32 = 1 << 16;
    const BELOW_ONE: u32 = 0x3F7F_FFFF;
    const SMALLEST_NORMAL: u32 = 0x0080_0000;
    let decoder = crate::isa::decode::Decoder::new();
    let multiply = (5 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | 0x090;
    let multiply_add = (4 << 26) | (3 << 21) | (1 << 16) | (5 << 11) | (4 << 6) | 46;
    assert_eq!(
        decoder.decode(multiply).unwrap().opcode.mnemonic,
        "vmulfp128"
    );
    assert_eq!(
        decoder.decode(multiply_add).unwrap().opcode.mnemonic,
        "vmaddfp"
    );
    let splat = |word: u32| (0..4).fold(0u128, |value, _| (value << 32) | u128::from(word));
    for word in [multiply, multiply_add] {
        for (vscr, expected) in [(0, SMALLEST_NORMAL), (VSCR_NON_JAVA, 0)] {
            let (state, _) = run(&[word], |state, _| {
                state.vscr = vscr;
                state.vr[1] = splat(BELOW_ONE);
                state.vr[2] = splat(SMALLEST_NORMAL);
                state.vr[4] = splat(SMALLEST_NORMAL);
                state.vr[5] = 0;
            });
            let expected = splat(expected);
            assert_eq!(state.vr[3], expected, "{word:08X} vscr {vscr:#x}");
        }
    }
}

/// Every row of the decoder outside Book III (privileged: games run in user mode) has a
/// handler: an instruction the decoder knows never stops a game as unimplemented
#[test]
fn every_user_mode_instruction_has_a_handler() {
    use super::dispatch::InstructionDispatch;
    use crate::isa::Source;
    let dispatch = InstructionDispatch::<FlatMemory>::new();
    let decoder = dispatch.decoder();
    let missing: Vec<&str> = (0..decoder.row_count() as u16)
        .filter(|&index| decoder.row(index).source != Source::PowerPcBook3)
        .filter(|&index| dispatch.handler(index).is_none())
        .map(|index| decoder.row(index).mnemonic)
        .collect();
    assert!(missing.is_empty(), "rows without a handler: {missing:?}");
}

/// The VA-form multiply-sums read vA, vB and vC from their fields and set VSCR[SAT] when they
/// saturate; vsumsws (VX form) clears words 0-2. vmsumshs v3,v1,v2,v4 (xo 41) and
/// vsumsws v5,v1,v4 (xo 1928), AltiVec PEM
#[test]
fn integer_multiply_sums_take_their_operands_and_saturate() {
    const VSCR_SATURATED: u32 = 1;
    let multiply_sum = (4 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (4 << 6) | 41;
    let sum_across = (4 << 26) | (5 << 21) | (1 << 16) | (4 << 11) | 1928;
    let decoder = crate::isa::decode::Decoder::new();
    assert_eq!(
        decoder.decode(multiply_sum).unwrap().opcode.mnemonic,
        "vmsumshs"
    );
    assert_eq!(
        decoder.decode(sum_across).unwrap().opcode.mnemonic,
        "vsumsws"
    );
    let words = |w: [u32; 4]| w.iter().fold(0u128, |v, &x| (v << 32) | u128::from(x));
    let (state, _) = run(&[multiply_sum, sum_across], |state, _| {
        // halfwords (2, 3) and (-1, 0) in each word of v1; (4, 5) and (1, 0) in v2
        state.vr[1] = words([0x0002_0003, 0xFFFF_0000, 0x0002_0003, 0x0002_0003]);
        state.vr[2] = words([0x0004_0005, 0x0001_0000, 0x0004_0005, 0x0004_0005]);
        state.vr[4] = words([100, 7, 0x7FFF_FFFF, 0]);
    });
    assert_eq!(state.vr[3], words([123, 6, 0x7FFF_FFFF, 23]));
    // v1's words as signed (three 0x0002_0003 and -0x1_0000) and v4's word 3 (0)
    assert_eq!(state.vr[5], words([0, 0, 0, 3 * 0x0002_0003 - 0x1_0000]));
    assert_eq!(state.vscr & VSCR_SATURATED, VSCR_SATURATED);
}

#[test]
fn single_block_stops_at_a_branch_to_the_next_instruction_cold_and_warm() {
    let _engines = crate::test_engines::shared();
    let mut memory = FlatMemory::new(BASE, SIZE);
    memory.write_u32(BASE, 0x4800_0004).unwrap(); // b .+4
    memory.write_u32(BASE + 4, 0x3860_0007).unwrap(); // li r3,7
    let mut interpreter = Interpreter::new();
    let mut state = ThreadState::default();
    for retired in 1..=2 {
        state.pc = BASE;
        assert_eq!(interpreter.run_block(&mut state, &mut memory, 2), (1, None));
        assert_eq!((state.pc, state.retired_instructions), (BASE + 4, retired));
        assert_eq!(state.gpr[3], 0);
    }
    state.pc = BASE;
    assert_eq!(interpreter.run(&mut state, &mut memory, 2), (2, None));
    assert_eq!(state.gpr[3], 7);
}

#[test]
fn vmx128_unpacks_tell_bytes_from_halfwords() {
    // Far Cry 4 838A1B58, 838A1B6C: vupkhsb128 v62,v62 ; vupkhsh128 v62,v62 (byte indices to
    // words), then the low forms
    let bytes = 0x0009_01FE_0A0B_0C0D_1011_8013_1415_1617_u128;
    let (state, _) = run(&[0x1BC0_F385, 0x1BC0_F7A5], |state, _| state.vr[62] = bytes);
    assert_eq!(state.vr[62], 0x0000_0000_0000_0009_0000_0001_FFFF_FFFE_u128);
    let (state, _) = run(&[0x1BC0_F3C5, 0x1BC0_F7E5], |state, _| state.vr[62] = bytes);
    assert_eq!(state.vr[62], 0x0000_0014_0000_0015_0000_0016_0000_0017_u128);
}

#[test]
fn vupkd3d128_normshort4_biases_four_signed_halves_into_three() {
    // NHL Legacy Edition 83729174: vupkd3d128 v57,v0,16 of zero is 3.0 in every element
    let (state, _) = run(&[0x1B30_07F4], |state, _| {
        state.vr[0] = 0;
        state.vr[57] = u128::MAX;
    });
    assert_eq!(state.vr[57], 0x4040_0000_4040_0000_4040_0000_4040_0000_u128);
    // Words 2 and 3, high half first; words 0 and 1 are not read
    let (state, _) = run(&[0x1B30_07F4], |state, _| {
        state.vr[0] = 0x1234_5678_9ABC_DEF0_0001_FFFF_7FFF_8001_u128;
    });
    assert_eq!(state.vr[57], 0x4040_0001_403F_FFFF_4040_7FFF_403F_8001_u128);
}

#[test]
fn observed_opcode_tracks_the_cached_handler_across_code_changes() {
    let _engines = crate::test_engines::shared();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    let mut state = ThreadState::default();
    let mut seen = Vec::new();
    // Two visits to each instruction. The second visits use the decoded page.
    for word in [0x3863_0001, 0x6063_0004] {
        memory.write_u32(BASE, word).unwrap();
        let row = interpreter.decoder().decode(word).unwrap().index;
        for _ in 0..2 {
            state.pc = BASE;
            let exit = interpreter.step_decoded(&mut state, &mut memory, |before, ins| {
                assert_eq!((ins.word, ins.index), (word, row));
                seen.push((before.gpr[3], ins.opcode.mnemonic));
            });
            assert!(exit.is_none());
        }
    }
    assert_eq!(seen, [(0, "addi"), (1, "addi"), (2, "ori"), (6, "ori")]);
    assert_eq!(state.gpr[3], 6);
    memory.write_u32(BASE, 0).unwrap();
    state.pc = BASE;
    let exit = interpreter.step_decoded(&mut state, &mut memory, |_, _| panic!("stale row"));
    assert_eq!(exit, Some(Exit::Undefined { word: 0 }));
    assert_eq!(state.retired_instructions, 4);
}

#[test]
fn observed_steps_report_the_fetched_word_before_execution() {
    let _engines = crate::test_engines::shared();
    let mut interpreter = Interpreter::new();
    let mut memory = FlatMemory::new(BASE, SIZE);
    let mut state = ThreadState::default();
    let mut seen = Vec::new();
    for word in [0x3863_0001, 0x3863_0002] {
        // addi r3,r3,1 then 2 at the same PC
        memory.write_u32(BASE, word).unwrap();
        state.pc = BASE;
        let exit = interpreter.step_observed(&mut state, &mut memory, |before, decoder, raw| {
            assert_eq!(decoder.decode(raw).unwrap().opcode.mnemonic, "addi");
            seen.push((before.pc, before.gpr[3], raw));
        });
        assert!(exit.is_none());
    }
    assert_eq!(seen, [(BASE, 0, 0x3863_0001), (BASE, 1, 0x3863_0002)]);
    assert_eq!(state.gpr[3], 3);
    memory.write_u32(BASE, 0).unwrap();
    state.pc = BASE;
    let invalid =
        interpreter.step_observed(&mut state, &mut memory, |_, _, _| panic!("invalid opcode"));
    assert!(matches!(invalid, Some(Exit::Undefined { .. })));
    state.pc = 0;
    let fault =
        interpreter.step_observed(&mut state, &mut memory, |_, _, _| panic!("fetch failed"));
    assert!(matches!(fault, Some(Exit::MemoryFault(_))));
    assert_eq!(state.retired_instructions, 2);
}
