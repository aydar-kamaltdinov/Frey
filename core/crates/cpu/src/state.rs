// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Architectural state of one Xenon hardware thread.
//!
//! Registers follow PowerPC Book I v2.02 (GPR, FPR, CR, XER, LR, CTR, FPSCR) and the AltiVec PEM
//! (VR, VSCR, VRSAVE); VMX128 widens the vector file to 128 registers.
//!
//! Games run with MSR[SF] = 0 (32-bit mode): registers stay 64-bit, but effective addresses,
//! CR0 of record forms, XER[CA]/[OV] and the CTR test of branches use the low 32 bits
//! (Book I 2.3.1, 3.3.8). This was measured in the previous project on NFS: computing CR0 from
//! 64 bits sent a GPU identity check down the wrong path. [`ThreadState::sixty_four_bit`] reads it.

/// MSR bits (Book III; IBM bit 0 is the most significant of 64)
pub mod msr {
    /// Sixty-four-bit mode
    pub const SF: u64 = 1 << 63;
    /// External interrupt enable: what games toggle with `mtmsrd rS,1`
    pub const EE: u64 = 1 << 15;
    /// Recoverable interrupt
    pub const RI: u64 = 1 << 1;
    /// Bits `mtmsrd` with L = 1 may change
    pub const L1_MASK: u64 = EE | RI;
}

/// CR field bits, in the field's 4-bit value (IBM bit order LT, GT, EQ, SO)
pub mod cr {
    pub const LT: u32 = 0b1000;
    pub const GT: u32 = 0b0100;
    pub const EQ: u32 = 0b0010;
    pub const SO: u32 = 0b0001;
    /// Unordered, the fourth bit of floating-point compares
    pub const UN: u32 = 0b0001;
    pub const FIELD_BITS: u32 = 4;
    pub const FIELDS: u32 = 8;
}

/// XER: summary overflow, overflow, carry and the string byte count
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Xer {
    pub so: bool,
    pub ov: bool,
    pub ca: bool,
    /// Bits 57-63: byte count of lswx/stswx
    pub byte_count: u8,
}

impl Xer {
    const SO: u64 = 1 << 31;
    const OV: u64 = 1 << 30;
    const CA: u64 = 1 << 29;
    const BYTE_COUNT_MASK: u64 = 0x7F;

    pub fn to_bits(self) -> u64 {
        (if self.so { Self::SO } else { 0 })
            | (if self.ov { Self::OV } else { 0 })
            | (if self.ca { Self::CA } else { 0 })
            | self.byte_count as u64
    }

    pub fn from_bits(bits: u64) -> Self {
        Self {
            so: bits & Self::SO != 0,
            ov: bits & Self::OV != 0,
            ca: bits & Self::CA != 0,
            byte_count: (bits & Self::BYTE_COUNT_MASK) as u8,
        }
    }
}

/// A reservation made by lwarx/ldarx: the store-conditional succeeds only if no other
/// guest thread ran and no store-conditional succeeded since (`reservation_generation`),
/// and memory still holds `value` at `address` (`Memory::compare_exchange`). The value alone
/// let another thread's write of a different value and back (ABA) through.
///
/// A plain layout (`size` 0: none) so generated code reads and writes it (`jit` lwarx/stwcx.).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Reservation {
    pub address: u32,
    /// 4 (lwarx) or 8 (ldarx); 0: no reservation
    pub size: u32,
    pub value: u64,
    pub generation: u64,
}

impl Reservation {
    /// The reservation, leaving none (a store-conditional consumes it either way)
    pub fn take(&mut self) -> Option<Reservation> {
        let reservation = std::mem::take(self);
        (reservation.size != 0).then_some(reservation)
    }
}

/// The generation counter's address, for generated code (`jit` lwarx/stwcx.)
pub fn reservation_generation_address() -> u64 {
    &RESERVATION_GENERATION as *const std::sync::atomic::AtomicU64 as u64
}

/// Reservations made before the generation changed are lost: it advances when a
/// store-conditional succeeds and when a different guest thread starts running
/// (`note_running_thread`). The architecture lets a store-conditional fail for any
/// intervening access; failing on every switch is within that.
static RESERVATION_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
thread_local! {
    /// The thread state that last ran on this host thread (its address), to see switches:
    /// each host thread running guest code (`System::run_parallel`) sees its own
    static RUNNING_THREAD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn reservation_generation() -> u64 {
    RESERVATION_GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

/// Invalidates every reservation (a store-conditional succeeded, or the thread changed).
pub fn lose_reservations() {
    RESERVATION_GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// The CPU engines call this as they start running `state`: a different thread than the
/// last one loses every reservation made before.
#[inline]
pub fn note_running_thread(state: &ThreadState) {
    let this = state as *const ThreadState as usize;
    if RUNNING_THREAD.with(|running| running.replace(this)) != this {
        lose_reservations();
    }
}

#[derive(Clone, Debug)]
pub struct ThreadState {
    pub gpr: [u64; 32],
    pub fpr: [f64; 32],
    /// Vector registers; the u128 is the register's 16 bytes read big-endian, so element 0 of
    /// any lane size is the most significant part
    pub vr: [u128; 128],
    pub cr: u32,
    pub xer: Xer,
    pub lr: u64,
    pub ctr: u64,
    pub fpscr: u32,
    pub vscr: u32,
    pub vrsave: u32,
    pub msr: u64,
    /// Address of the next instruction
    pub pc: u32,
    pub reservation: Reservation,
    /// Time base, advanced by the system layer; read by mftb
    pub time_base: u64,
    pub retired_instructions: u64,
    /// Spin-wait hints (`or r31,r31,r31`) generated code passed without leaving
    /// (`Jit::count_yield_hints`); whoever runs the thread takes the count and charges each
    /// `YIELD_HINT_COST` of its quantum
    pub yield_hints: u64,
}

/// Instructions of the quantum a spin-wait hint (`or r31,r31,r31`) uses up: spin delays issue
/// dozens in a row, so a hint costs part of the quantum rather than ending it
pub const YIELD_HINT_COST: u64 = 512;

impl Default for ThreadState {
    fn default() -> Self {
        Self {
            gpr: [0; 32],
            fpr: [0.0; 32],
            vr: [0; 128],
            cr: 0,
            xer: Xer::default(),
            lr: 0,
            ctr: 0,
            fpscr: 0,
            vscr: 0,
            vrsave: 0,
            msr: 0,
            pc: 0,
            reservation: Reservation::default(),
            time_base: 0,
            retired_instructions: 0,
            yield_hints: 0,
        }
    }
}

impl ThreadState {
    pub fn sixty_four_bit(&self) -> bool {
        self.msr & msr::SF != 0
    }

    /// The 4-bit value of CR field `field` (0 = CR0, the most significant).
    pub fn cr_field(&self, field: u32) -> u32 {
        (self.cr >> ((cr::FIELDS - 1 - field) * cr::FIELD_BITS)) & 0xF
    }

    pub fn set_cr_field(&mut self, field: u32, value: u32) {
        let shift = (cr::FIELDS - 1 - field) * cr::FIELD_BITS;
        self.cr = (self.cr & !(0xF << shift)) | ((value & 0xF) << shift);
    }

    /// CR bit `bit` in IBM numbering (0 = CR0[LT]).
    pub fn cr_bit(&self, bit: u32) -> bool {
        self.cr & (1 << (31 - bit)) != 0
    }

    pub fn set_cr_bit(&mut self, bit: u32, value: bool) {
        let mask = 1 << (31 - bit);
        if value {
            self.cr |= mask;
        } else {
            self.cr &= !mask;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cr_fields_are_numbered_from_the_top() {
        let mut state = ThreadState::default();
        state.set_cr_field(0, cr::EQ);
        state.set_cr_field(7, cr::LT);
        assert_eq!(state.cr, 0x2000_0008);
        assert!(state.cr_bit(2));
        assert!(state.cr_bit(28));
    }

    #[test]
    fn xer_round_trips() {
        let xer = Xer {
            so: true,
            ov: false,
            ca: true,
            byte_count: 5,
        };
        assert_eq!(Xer::from_bits(xer.to_bits()), xer);
        assert_eq!(xer.to_bits(), 0xA000_0005);
    }
}
