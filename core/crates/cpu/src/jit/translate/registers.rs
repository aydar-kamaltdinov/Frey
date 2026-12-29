// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest register operands and writeback. Read all inputs before taking a
//! destination. A conditional path must preserve the cache at its join.

use super::*;

/// Integer registers available to every pass over a block. Without fastmem
/// x21-x23 hold page tables, and T0/T2 are needed for address translation.
#[derive(Clone, Copy)]
pub(super) struct RegisterLayout {
    fastmem: bool,
    pub(super) counters_in_registers: bool,
    pub(super) gp_cache: &'static [Reg],
}

impl RegisterLayout {
    /// The frame initializer and generated blocks must agree on x21.
    pub(super) fn uses_counters(fastmem: bool) -> bool {
        fastmem && *COUNTER_IN_REGISTER
    }

    pub(super) fn new(fastmem: bool) -> Self {
        Self {
            fastmem,
            counters_in_registers: Self::uses_counters(fastmem),
            gp_cache: match (fastmem, WIDE_CACHE.with(|on| *on)) {
                (false, _) => &CACHE_REGISTERS,
                (true, true) => &FASTMEM_CACHE_REGISTERS,
                (true, false) => &COMMON_CACHE_REGISTERS,
            },
        }
    }

    /// These operands survive direct links and never occupy a block cache slot.
    pub(super) fn pinned(&self, guest: usize) -> Option<Reg> {
        match guest {
            1 => Some(host::GPR1),
            31 => Some(host::GPR31),
            _ if self.fastmem => FASTMEM_PINNED
                .iter()
                .find_map(|&(host, r)| (guest == r).then_some(host)),
            _ => None,
        }
    }
}

/// One mapping for the emitter, native entry and helper boundaries.
/// The shared stub spills x7, x8 and x17 before calling Rust and reloads them
/// even if the helper exits the chain with a fault.
const FASTMEM_PINNED: [(Reg, usize); 5] = [
    (host::GPR3, 3),
    (host::GPR9, 9),
    (host::GPR10, 10),
    (host::GPR11, 11),
    (host::CONDITION, CR_GUEST),
];

pub(super) fn load_fastmem_gprs(asm: &mut Assembler) {
    for (host, guest) in FASTMEM_PINNED {
        asm.emit(cache_load(host, guest));
    }
}

/// Publish the chain at either host boundary. Only fastmem frees the
/// table registers for CR and the budget. The caller handles guest LR
/// before the outermost call. Leave the arguments and return value alone.
pub(super) fn save_chain(asm: &mut Assembler) {
    use host::*;
    asm.emit(cache_store(GPR1, 1));
    asm.emit(cache_store(GPR31, 31));
    let done = asm.label();
    asm.compare_zero_to(SPARE, true, false, done);
    for (host, guest) in FASTMEM_PINNED {
        asm.emit(cache_store(host, guest));
    }
    if RegisterLayout::uses_counters(true) {
        // Subtraction modulo 2^64 recovers the count even on overshoot.
        asm.emit(arm64::ldr_x(CALL, CONTEXT, CONTEXT_BUDGET_END));
        asm.emit(arm64::sub_reg(true, CALL, CALL, REMAINING));
        asm.emit(arm64::str_x(CALL, STATE, retired()));
    }
    asm.bind(done);
}

/// Restore the chain even on exceptional returns. A helper can lower the
/// budget or change guest registers. Its result spans x0 and x1 for reads.
pub(super) fn reload_chain(asm: &mut Assembler) {
    use host::*;
    asm.emit(cache_load(GPR1, 1));
    asm.emit(cache_load(GPR31, 31));
    let done = asm.label();
    asm.compare_zero_to(SPARE, true, false, done);
    load_fastmem_gprs(asm);
    if RegisterLayout::uses_counters(true) {
        asm.emit(arm64::ldr_x(REMAINING, STATE, retired()));
        asm.emit(arm64::ldr_x(CALL, CONTEXT, CONTEXT_LIMIT));
        // A code change can set the limit to zero. Publish the exact
        // retired count on exit without allowing another block.
        asm.emit(arm64::cmp_reg(true, CALL, REMAINING));
        asm.emit(arm64::csel(true, CALL, CALL, REMAINING, cond::HS));
        asm.emit(arm64::str_x(CALL, CONTEXT, CONTEXT_BUDGET_END));
        asm.emit(arm64::sub_reg(true, REMAINING, CALL, REMAINING));
    }
    asm.bind(done);
}

impl Emitter<'_> {
    fn pool_for(&self, class: RegClass) -> &'static [Reg] {
        match class {
            RegClass::Gp => self.layout.gp_cache,
            RegClass::Fpr => fpr_cache_registers(self.has_vector),
            RegClass::Vr => vr_cache_registers(self.float_mode, self.has_scalar_float),
        }
    }

    /// The host register holding guest `register` in the cache, marked used
    pub(super) fn cached(&mut self, register: usize, reads: bool, writes: bool) -> Option<Reg> {
        self.lookup_cached(register, reads, writes, false)
    }

    fn lookup_cached(
        &mut self,
        register: usize,
        reads: bool,
        writes: bool,
        float_read: bool,
    ) -> Option<Reg> {
        self.note_use(register, reads, writes, float_read);
        self.cache_tick += 1;
        let tick = self.cache_tick;
        self.cache
            .iter_mut()
            .find(|c| c.guest == register)
            .map(|c| {
                c.used = tick;
                c.host
            })
    }

    pub(super) fn load_gpr(&mut self, d: Reg, register: usize) {
        let source = self.src(register, d);
        if d != source {
            self.emit(arm64::mov(d, source));
        }
    }

    pub(super) fn store_gpr(&mut self, s: Reg, register: usize) {
        if let Some(cached) = self.layout.pinned(register) {
            if cached != s {
                self.emit(arm64::mov(cached, s));
            }
            return;
        }
        if !self.caching() {
            self.emit(arm64::str_x(s, host::STATE, gpr(register)));
            return;
        }
        let host = self.cached_for_write(register, false);
        if host != s {
            self.emit(arm64::mov(host, s));
        }
    }

    /// Whether guest GPRs are held in cache registers here (not in stubs, which run with the
    /// fast path's cache written back)
    pub(super) fn caching(&self) -> bool {
        !self.in_stub && CACHE_GPRS.with(|on| *on)
    }

    /// Whether guest FPRs and VRs are held in cache registers here (always, but in stubs)
    pub(super) fn caching_vectors(&self) -> bool {
        !self.in_stub
    }

    /// The cache register of `guest` (a GPR, CR or CTR) for an instruction that writes it:
    /// taken now when it has none, and newer than the state from here on. `keep`: the
    /// instruction changes the value it has, so a register taken now is loaded first.
    pub(super) fn cached_for_write(&mut self, guest: usize, keep: bool) -> Reg {
        let host = match self.cached(guest, keep, true) {
            Some(host) => host,
            None => {
                let host = self.allocate_cached(guest);
                if keep {
                    self.emit(cache_load(host, guest));
                }
                host
            }
        };
        if let Some(c) = self.cache.iter_mut().find(|c| c.guest == guest) {
            c.dirty = true;
        }
        host
    }

    fn resident_integer(&mut self, register: usize) -> Option<Reg> {
        self.layout
            .pinned(register)
            .or_else(|| self.cached(register, true, false))
    }

    /// A guest move needs at most one load or MOV. Look up the source before
    /// allocating the destination so register eviction sees the read.
    pub(super) fn copy_gpr(&mut self, target: usize, source: usize, record: bool) {
        if source == target {
            if record {
                let value = self.src(source, host::A);
                self.record(value);
            }
            return;
        }
        let value = self.resident_integer(source);
        let d = self.dst(target, host::A);
        match value {
            Some(s) => self.emit(arm64::mov(d, s)),
            None => self.emit(arm64::ldr_x(d, host::STATE, gpr(source))),
        }
        self.commit_recorded(d, target, record);
    }

    /// Read a GPR, CR or CTR from its pinned register, the block cache or the state.
    pub(super) fn src(&mut self, register: usize, scratch: Reg) -> Reg {
        match self.resident_integer(register) {
            Some(host) => host,
            None => {
                self.emit(cache_load(scratch, register));
                scratch
            }
        }
    }

    /// CR and CTR writes cannot fault. Preserve the old bits for partial writes.
    pub(super) fn special_destination(&mut self, guest: usize, scratch: Reg, keep: bool) -> Reg {
        if let Some(reg) = self.layout.pinned(guest) {
            return reg;
        }
        if self.caching() {
            return self.cached_for_write(guest, keep);
        }
        if keep {
            self.emit(cache_load(scratch, guest));
        }
        scratch
    }

    pub(super) fn commit_special(&mut self, guest: usize, reg: Reg) {
        if self.layout.pinned(guest).is_none() && !self.caching() {
            self.emit(cache_store(reg, guest));
        }
    }

    /// Write directly to a pinned or cached register, otherwise use scratch.
    /// As with a cached destination, a faulting load leaves the old value
    /// intact. Its slow path restores the chain before installing the result.
    /// Operands are taken first (`src`), so the least recently used register this may give
    /// back is never one of them.
    pub(super) fn dst(&mut self, register: usize, scratch: Reg) -> Reg {
        if let Some(host) = self.layout.pinned(register) {
            return host;
        }
        if !self.caching() {
            return scratch;
        }
        match self.cached(register, false, true) {
            Some(host) => host,
            None => self.allocate_cached(register),
        }
    }

    /// A destination is dirty only after the operation succeeds. A faulting
    /// load must still see the old register in its slow-entry snapshot.
    fn commit_cached(&mut self, guest: usize, host: Reg) -> bool {
        if let Some(c) = self
            .cache
            .iter_mut()
            .find(|c| c.guest == guest && c.host == host)
        {
            c.dirty = true;
            return true;
        }
        false
    }

    pub(super) fn commit(&mut self, d: Reg, register: usize) {
        if !self.commit_cached(register, d) {
            self.store_gpr(d, register);
        }
    }

    /// [`commit`] plus CR0 when the instruction records (`Rc` = 1).
    pub(super) fn commit_recorded(&mut self, d: Reg, register: usize, record: bool) {
        self.commit(d, register);
        if record {
            self.record(d);
        }
    }

    /// FPRs and VRs use separate pools but both cache on first read. Stubs
    /// use scratch registers after the main path has written back its cache.
    fn simd_source(&mut self, guest: usize, scratch: Reg, float_read: bool) -> Reg {
        if let Some(host) = self.lookup_cached(guest, true, false, float_read) {
            return host;
        }
        let host = if self.caching_vectors() {
            self.allocate_cached(guest)
        } else {
            scratch
        };
        self.emit(cache_load(host, guest));
        host
    }

    fn simd_destination(&mut self, guest: usize, scratch: Reg) -> Reg {
        if !self.caching_vectors() {
            return scratch;
        }
        self.cached(guest, false, true)
            .unwrap_or_else(|| self.allocate_cached(guest))
    }

    fn commit_simd(&mut self, host: Reg, guest: usize) {
        if !self.commit_cached(guest, host) {
            self.emit(cache_store(host, guest));
        }
    }

    pub(super) fn src_fpr(&mut self, register: usize, scratch: Reg) -> Reg {
        self.simd_source(FPR_GUEST_BASE + register, scratch, false)
    }

    pub(super) fn dst_fpr(&mut self, register: usize, scratch: Reg) -> Reg {
        self.simd_destination(FPR_GUEST_BASE + register, scratch)
    }

    pub(super) fn commit_fpr(&mut self, d: Reg, register: usize) {
        self.commit_simd(d, FPR_GUEST_BASE + register);
    }

    pub(super) fn src_vr(&mut self, register: usize, scratch: Reg) -> Reg {
        self.simd_source(VR_GUEST_BASE + register, scratch, false)
    }

    pub(super) fn src_float_vr(&mut self, register: usize, scratch: Reg) -> Reg {
        self.simd_source(VR_GUEST_BASE + register, scratch, true)
    }

    pub(super) fn dst_vr(&mut self, register: usize, scratch: Reg) -> Reg {
        self.simd_destination(VR_GUEST_BASE + register, scratch)
    }

    pub(super) fn commit_vr(&mut self, d: Reg, register: usize) {
        self.flushed_vrs.forget(register);
        self.quiet_vrs.forget(register);
        self.prequieted_vrs.forget(register);
        self.commit_simd(d, VR_GUEST_BASE + register);
    }

    pub(super) fn move_simd(&mut self, dst: Reg, src: Reg) {
        if dst != src {
            self.emit(arm64::simd3(arm64::simd::ORR, 0, dst, src, src));
        }
    }

    /// A cache register in `register`'s class: a free one, else a dead or furthest-next-read
    /// entry of that class written back (`cached` already recorded the use).
    fn allocate_cached(&mut self, register: usize) -> Reg {
        // Taken on one way of a branch only, the register (and the one it evicts) would
        // differ between the ways into the join
        debug_assert_eq!(
            self.conditional_depth, 0,
            "cache register for guest {register} taken on a conditional path"
        );
        let class = guest_class(register);
        self.cache_tick += 1;
        let tick = self.cache_tick;
        let host = self
            .free_register(class)
            .unwrap_or_else(|| self.evict_register(class));
        self.cache.push(Cached {
            host,
            guest: register,
            dirty: false,
            used: tick,
        });
        host
    }

    fn free_register(&self, class: RegClass) -> Option<Reg> {
        // Match the pool's preference order with one scan of live assignments.
        // ARM64 integer and SIMD registers can have the same number.
        let mut occupied = 0u32;
        for c in &self.cache {
            if guest_class(c.guest) == class {
                occupied |= 1 << c.host;
            }
        }
        self.pool_for(class)
            .iter()
            .copied()
            .find(|host| occupied & (1 << host) == 0)
    }

    fn evict_register(&mut self, class: RegClass) -> Reg {
        let places = self.planned.sites();
        let inner = enclosing_loop(self.loop_heads, self.pc);
        let (at, victim) = self
            .cache
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, c)| guest_class(c.guest) == class)
            .max_by_key(|(_, c)| {
                // Unplanned (no first pass): by age alone
                let ahead = if places.is_empty() {
                    0
                } else {
                    next_use(places, inner, c.guest, self.pc).map_or(u64::MAX, u64::from)
                };
                (ahead, std::cmp::Reverse(c.used))
            })
            .expect("full register class cache");
        if victim.dirty {
            self.emit(cache_store(victim.host, victim.guest));
        }
        self.forget_prequieted_guest(victim.guest);
        self.cache.remove(at);
        victim.host
    }

    fn forget_prequieted_guest(&mut self, guest: usize) {
        if guest < VR_GUEST_BASE {
            return;
        }
        let vr = guest - VR_GUEST_BASE;
        if self.prequieted_vrs.holds(vr) {
            self.prequieted_vrs.forget(vr);
            self.quiet_vrs.forget(vr);
        }
    }

    /// First pass over a block with loops: counts a use of `register` (`LoopHead::bound`)
    fn note_use(&mut self, register: usize, reads: bool, writes: bool, float_read: bool) {
        if !self.in_stub {
            let pc = self.pc;
            if let Some(uses) = &mut self.uses {
                uses.push(CacheUse {
                    pc,
                    register,
                    reads,
                    writes,
                    float_read,
                });
            }
        }
    }

    /// A branch back to a loop head: the cache as the head has it (`LoopHead::bound`). What
    /// is cached elsewhere and dirty is written back first, then the bound registers not in
    /// place are loaded; the emitter's own cache marks stay (the code goes on after the
    /// branch with them)
    pub(super) fn emit_cache_for_head(&mut self, at: usize) {
        let bound = &self.loop_heads[at].bound;
        for c in &self.cache {
            if c.dirty
                && !bound
                    .iter()
                    .any(|&(host, guest, _)| (host, guest) == (c.host, c.guest))
            {
                self.asm.emit(cache_store(c.host, c.guest));
            }
        }
        for &(host, guest, _) in bound {
            if !self
                .cache
                .iter()
                .any(|c| (c.host, c.guest) == (host, guest))
            {
                self.asm.emit(cache_load(host, guest));
            }
        }
    }

    /// Writes the dirty cached registers to the state (they stay cached, now clean)
    pub(super) fn flush_cache(&mut self) {
        for c in self.cache.iter_mut().filter(|c| c.dirty) {
            c.dirty = false;
            self.asm.emit(cache_store(c.host, c.guest));
        }
    }
}
