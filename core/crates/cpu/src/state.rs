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

/// A reservation made by lwarx/ldarx. Memory with physical aliases can also
/// retain the actual byte offset and the version of its reservation granule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Reservation {
    pub address: u32,
    /// 4 (lwarx) or 8 (ldarx); 0: no reservation
    pub size: u32,
    pub value: u64,
    pub generation: u64,
    pub physical: u32,
    /// Identity of the memory that issued the reservation, shared by its views.
    pub domain: u32,
    pub version: u64,
}

impl Reservation {
    /// The reservation, leaving none (a store-conditional consumes it either way)
    pub fn take(&mut self) -> Option<Reservation> {
        let reservation = std::mem::take(self);
        (reservation.size != 0).then_some(reservation)
    }
}

/// One per independent RAM. The JIT reads the counters and identity directly.
/// A pointer is not an identity: a subsequent session could reuse its address.
#[repr(C)]
pub struct ReservationClock {
    pub(crate) generation: std::sync::atomic::AtomicU64,
    pub domain: u32,
    // An emulated device or unaligned access can re-enter the memory manager.
    // Never wait for one when retiring a RAM frame.
    fallback: std::sync::atomic::AtomicU64,
    pub(crate) versions: Box<[std::sync::atomic::AtomicU64; RESERVATION_SLOTS]>,
}

/// One slot per physical granule of the 512 MiB RAM. Simple memories with
/// larger address spaces may conservatively collide above this range.
pub const RESERVATION_BYTES: usize = 512 * 1024 * 1024;
pub(crate) const RESERVATION_SLOTS: usize =
    RESERVATION_BYTES / crate::memory::RESERVATION_GRANULE as usize;

impl Default for ReservationClock {
    fn default() -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let domain = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("reservation domains exhausted");
        Self {
            generation: Default::default(),
            domain,
            fallback: Default::default(),
            // SAFETY: every AtomicU64 has a valid zero representation. Leave
            // untouched pages backed by the OS zero page, as for guest RAM.
            versions: unsafe { Box::new_zeroed().assume_init() },
        }
    }
}

impl ReservationClock {
    fn slot(&self, physical: u32) -> &std::sync::atomic::AtomicU64 {
        let index = physical / crate::memory::RESERVATION_GRANULE;
        self.versions.get(index as usize).unwrap_or(&self.fallback)
    }

    pub fn version(&self, physical: u32) -> u64 {
        self.slot(physical)
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Claim only this granule for the duration of the data CAS. An LR that
    /// observed an odd version cannot win. Never wait for another writer.
    /// Call after any GPU waits that can change the mapping.
    pub fn claim(&self, token: &Reservation) -> Option<ReservationClaim<'_>> {
        use std::sync::atomic::Ordering;
        let version = token.version;
        if token.domain != self.domain || version & 1 != 0 {
            return None;
        }
        let slot = self.slot(token.physical);
        slot.compare_exchange(version, version + 1, Ordering::SeqCst, Ordering::Acquire)
            .ok()?;
        let claim = ReservationClaim { slot, version };
        (token.generation == self.current()).then_some(claim)
    }

    /// Mapping changes can invalidate a token even if the bytes did not change.
    pub fn current(&self) -> u64 {
        self.generation.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Before reusing frames, follow this with `drain_stores` on their ranges.
    pub fn invalidate(&self) {
        self.generation
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// After invalidation, drain only stores that already passed their final
    /// mapping check. The claim and epoch use sequential consistency so that
    /// either the writer sees the new epoch or we see its odd version.
    pub fn drain_stores(&self, bytes: std::ops::Range<usize>) {
        use std::sync::atomic::Ordering;
        let granule = crate::memory::RESERVATION_GRANULE as usize;
        for slot in &self.versions[bytes.start / granule..bytes.end.div_ceil(granule)] {
            while slot.load(Ordering::SeqCst) & 1 != 0 {
                std::thread::yield_now();
            }
        }
    }
}

/// An unfinished store (including a fault) restores the previous version.
pub struct ReservationClaim<'a> {
    slot: &'a std::sync::atomic::AtomicU64,
    version: u64,
}

impl ReservationClaim<'_> {
    pub fn finish(mut self, stored: bool) -> bool {
        if stored {
            self.version = self.version.wrapping_add(2);
        }
        stored
    }
}

impl Drop for ReservationClaim<'_> {
    fn drop(&mut self) {
        self.slot
            .store(self.version, std::sync::atomic::Ordering::Release);
    }
}

/// Memories without their own clock share the same granule versions.
pub(crate) static DEFAULT_RESERVATIONS: std::sync::LazyLock<std::sync::Arc<ReservationClock>> =
    std::sync::LazyLock::new(Default::default);

thread_local! {
    /// Host worker and the last guest state it ran. Never dereference a
    /// previously seen address: the guest may have exited or moved.
    static RUNNING_THREAD: (std::thread::ThreadId, std::cell::Cell<usize>) =
        (std::thread::current().id(), std::cell::Cell::new(0));
}

/// A guest keeps its reservation only across consecutive runs on the same
/// worker. Check both ends: a guest can migrate and come back while its old
/// worker was idle. Never invalidate a reservation on an unrelated worker.
#[inline]
pub fn note_running_thread(state: &mut ThreadState) {
    let this = state as *const ThreadState as usize;
    RUNNING_THREAD.with(|(worker, running)| {
        if running.replace(this) != this || state.last_worker != Some(*worker) {
            if state.last_worker.is_some() {
                state.reservation = Reservation::default();
            }
            state.last_worker = Some(*worker);
        }
    });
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
    /// Host worker on which this guest state last ran (`note_running_thread`).
    pub last_worker: Option<std::thread::ThreadId>,
    /// Architectural Time Base (`mftb` / `mfspr 268|269`), initialized by the system layer.
    pub time_base: TimeBase,
    pub retired_instructions: u64,
    /// Spin-wait hints (`or r31,r31,r31`) counted in generated code for profiling.
    /// Each one is already included in `retired_instructions`.
    pub yield_hints: u64,
    /// Non-architectural hint for the scheduler. Effective address and value of a
    /// possible completion counter. A zero address means no observation.
    pub poll_load: [u32; 2],
}

/// `or r31,r31,r31` with Rc clear. The scheduler checks this hint at a GPU fence.
pub const YIELD_HINT: u32 = 0x7FFF_FB78;

/// Xenon architectural time base frequency (49.875 MHz).
pub const GUEST_TIME_BASE_HZ: u64 = 49_875_000;

/// PowerPC Time Base special-purpose register selector (Book II 4.2 `mftb` / `mfspr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeBaseSpr {
    /// SPR 268 (`TB` / `TBL` — full 64-bit counter on 64-bit PowerPC).
    Full,
    /// SPR 269 (`TBU` — upper 32 bits zero-extended to 64 bits).
    Upper,
}

impl TimeBaseSpr {
    pub const SPR_FULL: u16 = 268;
    pub const SPR_UPPER: u16 = 269;

    #[inline]
    pub const fn from_spr(spr: u16) -> Option<Self> {
        match spr {
            Self::SPR_FULL => Some(Self::Full),
            Self::SPR_UPPER => Some(Self::Upper),
            _ => None,
        }
    }

    #[inline]
    pub const fn extract(self, ticks: u64) -> u64 {
        match self {
            Self::Full => ticks,
            Self::Upper => ticks >> 32,
        }
    }
}

/// Fixed-point 64.64 multiplier (`whole + frac / 2^64`) converting host hardware counter
/// deltas into 49.875 MHz Xenon time base ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeBaseScale {
    pub whole: u64,
    pub frac: u64,
}

impl TimeBaseScale {
    pub const fn for_host_hz(host_hz: u64) -> Self {
        if host_hz == 0 {
            return Self { whole: 1, frac: 0 };
        }
        let whole = GUEST_TIME_BASE_HZ / host_hz;
        let rem = GUEST_TIME_BASE_HZ % host_hz;
        let frac = (((rem as u128) << 64) / (host_hz as u128)) as u64;
        Self { whole, frac }
    }

    /// Cached multiplier for the current host hardware counter frequency.
    #[inline]
    pub fn host() -> Self {
        static SCALE: std::sync::OnceLock<TimeBaseScale> = std::sync::OnceLock::new();
        *SCALE.get_or_init(|| Self::for_host_hz(host_time_base_frequency()))
    }

    /// Scales a host counter delta using the exact `mul + umulh` formula emitted by the JIT.
    #[inline]
    pub const fn scale(self, delta: u64) -> u64 {
        let high = ((delta as u128 * self.frac as u128) >> 64) as u64;
        delta.wrapping_mul(self.whole).wrapping_add(high)
    }
}

/// Guest 49.875 MHz Time Base anchor paired with an unprivileged host counter origin.
///
/// `#[repr(C)]` allows generated AArch64 code to load `base` and `origin` directly via
/// `offset_of!`. When `origin == 0`, the value stays frozen at `base` for deterministic tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct TimeBase {
    pub base: u64,
    pub origin: u64,
}

impl TimeBase {
    /// Frozen value (`origin == 0`) for deterministic differential tests.
    #[inline]
    pub const fn fixed(ticks: u64) -> Self {
        Self {
            base: ticks,
            origin: 0,
        }
    }

    /// Live time base starting at `base` ticks from the current host hardware counter.
    #[inline]
    pub fn live_now(base: u64) -> Self {
        Self {
            base,
            origin: new_time_base_origin(),
        }
    }

    /// Current 64-bit time base value in 49.875 MHz ticks.
    #[inline]
    pub fn current(self) -> u64 {
        if self.origin == 0 {
            return self.base;
        }
        let delta = host_time_base_counter().saturating_sub(self.origin);
        self.base.wrapping_add(TimeBaseScale::host().scale(delta))
    }

    /// Reads either the full 64-bit time base (`SPR 268`) or upper 32 bits (`SPR 269`).
    #[inline]
    pub fn read(self, reg: TimeBaseSpr) -> u64 {
        reg.extract(self.current())
    }
}

/// Reads the unprivileged monotonic host hardware counter (`CNTVCT_EL0` on AArch64).
#[inline]
pub fn host_time_base_counter() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let count: u64;
        // SAFETY: CNTVCT_EL0 is an unprivileged read-only monotonic counter in EL0.
        unsafe {
            std::arch::asm!(
                "mrs {}, cntvct_el0",
                out(reg) count,
                options(nomem, nostack, preserves_flags),
            );
        }
        count
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        0
    }
}

#[inline]
fn host_time_base_frequency() -> u64 {
    static FREQ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FREQ.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        {
            let freq: u64;
            // SAFETY: CNTFRQ_EL0 is an unprivileged read-only register in EL0.
            unsafe {
                std::arch::asm!(
                    "mrs {}, cntfrq_el0",
                    out(reg) freq,
                    options(nomem, nostack, preserves_flags),
                );
            }
            freq.max(1)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            GUEST_TIME_BASE_HZ
        }
    })
}

#[inline]
fn new_time_base_origin() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        host_time_base_counter().max(1)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        0
    }
}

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
            last_worker: None,
            time_base: TimeBase::default(),
            retired_instructions: 0,
            yield_hints: 0,
            poll_load: [0; 2],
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

    #[test]
    fn time_base_scale_is_exact_for_apple_and_snapdragon_counters() {
        // Apple Silicon CNTVCT_EL0: 24 MHz -> 49_875_000 / 24_000_000 = 2 + 5/64
        let apple = TimeBaseScale::for_host_hz(24_000_000);
        assert_eq!(apple.whole, 2);
        assert_eq!(apple.frac, 0x1400_0000_0000_0000);
        assert_eq!(apple.scale(24_000_000), GUEST_TIME_BASE_HZ);

        // Qualcomm Snapdragon CNTVCT_EL0: 19.2 MHz -> 49_875_000 / 19_200_000 = 2 + 153/256
        let qc = TimeBaseScale::for_host_hz(19_200_000);
        assert_eq!(qc.whole, 2);
        assert_eq!(qc.frac, 0x9900_0000_0000_0000);
        assert_eq!(qc.scale(19_200_000), GUEST_TIME_BASE_HZ);
    }
}
