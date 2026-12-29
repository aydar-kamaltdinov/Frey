// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC waits on RAM. Execute a complete path with the normal interpreter.
//! A return to the same PC and scalar state can wait only if every input is
//! ordinary RAM or the timed display blank flag. Stores require a real input
//! outside the stack and byte-for-byte restoration of the thread's own stack.
//! These are level checks. Publish at CPU
//! handoff (Wake::notify_cpu) and recheck under the sleeper lock before waiting.
//! No fastmem protection changes on the read-only path. Timer/device service
//! still bounds a wait for external writers. No instruction is synthesized.
//! Sources: PowerPC Book I (loads, comparisons and branches), Book II (sync).
use super::*;
use crate::system::fast_calls::FastCall;

#[cfg(test)]
mod fence_tests;

// Bound interpreter work on paths that don't close. Hitting this limit
// resumes normal execution without waiting.
const MAX_PATH: usize = 64;
pub(super) struct Entry {
    pc: u32,
    lr: u64,
    registers: Registers,
    left: usize,
    /// Only a new quantum may extend a read-only check to include stack effects.
    resume: bool,
    listener: Option<Notification>,
}

impl Observer {
    /// The priority hint has already retired. The next instruction must
    /// execute normally, even when the producer wrote just before the load.
    pub(in crate::system) fn after_hint(&mut self, s: &ThreadState, mem: &GuestMemory) {
        if self.observing() || self.pending.is_some() || s.poll_load[0] != 0 {
            return;
        }
        let Some(word) = mem.peek_u32(s.pc) else {
            return;
        };
        if matches!(word >> 26, 32 | 58) || (word >> 26 == 31 && (word >> 1) & 1023 == 23) {
            self.begin_ram(s, mem);
        }
    }

    pub(in crate::system) fn begin_ram(&mut self, s: &ThreadState, mem: &GuestMemory) {
        let Some(word) = mem.peek_u32(s.pc) else {
            return;
        };
        if Self::read_only_entry(s, mem, word) {
            self.begin_memory(s, mem, false);
        }
    }

    /// Keep mid-quantum hint and query checks short. At dispatch, start at
    /// the actual interrupted instruction regardless of the path taken.
    fn read_only_entry(s: &ThreadState, mem: &GuestMemory, word: u32) -> bool {
        // Include address formation and indexing before a load. The actual fetch
        // is authoritative, even if another CPU just rewrote the code.
        // A return or branch immediately following sc can also begin a yield loop.
        // The import must actually execute and confirm the yield before arming.
        if !matches!(word >> 26, 10 | 11 | 14 | 15 | 21 | 32 | 58)
            && !(word >> 26 == 31 && matches!((word >> 1) & 1023, 0 | 32 | 23))
            && !(matches!(word >> 26, 16 | 18 | 19)
                && mem.peek_u32(s.pc.wrapping_sub(4)) == Some(crate::loader::SC))
        {
            return false;
        }
        // A straight-line block with a store or an unsupported opcode before
        // its first branch cannot close a read-only loop. Leave it to the JIT.
        // This filter can only decline observation. Execution validates every op.
        let mut op = word >> 26;
        for i in 1..MAX_PATH {
            match op {
                16 | 18 | 19 => break,
                10 | 11 | 14 | 15 | 21 | 24 | 28 | 29 | 30 | 31 | 32 | 58 => (),
                _ => return false,
            }
            let Some(next) = mem.peek_u32(s.pc.wrapping_add(i as u32 * 4)) else {
                return false;
            };
            op = next >> 26;
        }
        matches!(op, 16 | 18 | 19)
    }

    pub(in crate::system) fn begin_resume(
        &mut self,
        s: &ThreadState,
        mem: &GuestMemory,
        call_at: impl FnOnce(u32) -> Option<FastCall>,
    ) {
        let Some(word) = mem.peek_u32(s.pc) else {
            return;
        };
        // A loader thunk ends in sc; blr. Re-entering an object wait at
        // that sc cannot close a RAM observation: its reply is neither a
        // query nor a yield. Let the JIT execute the return. Its sc hook
        // handles repeated zero waits separately in turn().
        if word == crate::loader::BLR
            && mem.peek_u32(s.pc.wrapping_sub(4)) == Some(crate::loader::SC)
            && matches!(
                call_at(s.pc.wrapping_sub(4)),
                Some(
                    FastCall::WaitForSingleObject
                        | FastCall::KeWaitForSingleObject
                        | FastCall::WaitForMultiple(_)
                )
            )
        {
            return;
        }
        if Self::read_only_entry(s, mem, word) {
            self.begin_memory(s, mem, false);
        }
    }

    /// The scheduler actually interrupted guest execution. Start at the
    /// saved PC, including in the middle of a nested or counted operation.
    pub(in crate::system) fn begin_continuation(&mut self, s: &ThreadState, mem: &GuestMemory) {
        self.begin_memory(s, mem, true);
    }

    fn begin_memory(&mut self, s: &ThreadState, mem: &GuestMemory, resume: bool) {
        if s.reservation.size != 0 || passive_irql(s, mem).is_none() {
            return;
        }
        let Some(epoch) = mem.direct_ram_epoch() else {
            return;
        };
        self.iteration.begin(mem.code_epoch(), epoch);
        self.iteration.stores = Stores::StackOnly;
        self.ram = Some(Entry {
            pc: s.pc,
            lr: s.lr,
            registers: Registers::capture(s),
            left: MAX_PATH,
            resume,
            listener: None,
        });
    }

    /// The empty reply has already been returned to the guest. Only a
    /// second completed query of this same queue can end the observation.
    pub(super) fn empty_notification(
        &mut self,
        listener: Notification,
        state: &ThreadState,
        memory: &GuestMemory,
        fast: &FastCalls,
    ) -> CallAnswer {
        let entry = self.ram.take();
        self.cancel();
        if let Some(entry) = entry.filter(|e| e.listener.is_some()) {
            if entry.listener != Some(listener)
                || state.pc != entry.pc
                || state.lr != entry.lr
                || !entry.registers.matches(state)
                || state.reservation.size != 0
                || passive_irql(state, memory).is_none()
                || !matches!(self.iteration.inputs.source, PollSource::Ram)
            {
                return CallAnswer::Continue;
            }
            // Notifications::post queues the item before setting the event.
            // Observe the signal word before rechecking the live listener.
            let Some(signal) = listener.event.checked_add(header::SIGNAL_STATE) else {
                return CallAnswer::Continue;
            };
            self.iteration.inputs.words.push((signal, 0));
            self.pending = self
                .iteration
                .arm(memory, Some(signal), PollSource::Notify(listener))
                .filter(|wait| wait.valid(memory, fast));
            return if self.pending.is_some() {
                CallAnswer::EndQuantum
            } else {
                CallAnswer::Continue
            };
        }
        if self.query_started {
            return CallAnswer::Continue;
        }
        self.query_started = true;
        self.begin_memory(state, memory, true);
        let Some(entry) = self.ram.as_mut() else {
            return CallAnswer::Continue;
        };
        entry.listener = Some(listener);
        CallAnswer::EndSlice
    }

    /// A bounded observation starts at the actual query return. A failed
    /// observation hands back to the JIT for the rest of this quantum.
    pub(in crate::system) fn query(
        &mut self,
        state: &ThreadState,
        memory: &GuestMemory,
        word: Option<(u32, u32)>,
    ) -> CallAnswer {
        if self.ram.is_some() {
            if word
                .is_none_or(|(addr, value)| self.iteration.access(addr, value.into(), false, false))
            {
                self.finish_call(state, memory, 0);
            }
            self.cancel();
            return if self.pending.is_some() {
                CallAnswer::EndQuantum
            } else {
                CallAnswer::Continue
            };
        }
        self.cancel();
        if !self.query_started {
            self.query_started = true;
            self.begin_ram(state, memory);
            if self.ram.is_some() {
                return CallAnswer::EndSlice;
            }
        }
        CallAnswer::Continue
    }

    /// NtYieldExecution, non-alertable Sleep(0) and validated register queries.
    /// The caller has already executed the call, including its result in r3.
    pub(in crate::system) fn finish_call(
        &mut self,
        state: &ThreadState,
        memory: &GuestMemory,
        interval: u32,
    ) {
        let Some(entry) = self.ram.take() else { return };
        if entry.listener.is_some()
            || state.pc != entry.pc
            || state.lr != entry.lr
            || !entry.registers.matches(state)
            || state.reservation.size != 0
            || passive_irql(state, memory).is_none()
        {
            return;
        }
        if interval != 0 && !self.iteration.access(interval, 0, true, false) {
            return;
        }
        self.pending = self.iteration.arm_ram(memory);
    }

    pub(super) fn ram_step(
        &mut self,
        state: &mut ThreadState,
        memory: &mut GuestMemory,
    ) -> Option<Exit> {
        let entry = self.ram.as_mut()?;
        let cpu = self.cpu.get_or_insert_with(Default::default);
        let exit = self.iteration.step(cpu, state, memory);
        if matches!(exit, Some(Exit::SystemCall { .. }))
            && state.pc == entry.pc
            && (entry.listener.is_some() || !self.iteration.stack_written)
        {
            // The import has not run yet. Its post-call state is authoritative.
            return exit;
        }
        if !self.iteration.active || (self.iteration.stack_written && !entry.resume) {
            self.ram = None;
            return exit;
        }
        if entry.listener.is_some() {
            // Returning to this PC by a branch does not query the queue.
            if state.pc == entry.pc {
                self.ram = None;
            }
            return exit;
        }
        if self.iteration.stack_written {
            // A counted inner branch may revisit this PC with a changed
            // counter. Keep the original snapshot and the original budget.
            if state.pc != entry.pc || state.lr != entry.lr || !entry.registers.matches(state) {
                return exit;
            }
            self.ram = None;
            if state.reservation.size == 0 && passive_irql(state, memory).is_some() {
                self.pending = self.iteration.arm_ram(memory);
            }
            return self.end_observation(exit);
        }
        entry.left -= 1;
        if entry.pc != state.pc {
            if entry.left == 0 {
                self.ram = None;
            }
            return exit;
        }
        // The published tick may have changed during a wait. Execute the
        // new path with the updated registers before testing for equality.
        // Never extend the observation budget or elide a counted branch.
        let same = entry.registers.matches(state);
        if self.iteration.clock.is_some()
            && entry.left != 0
            && state.lr == entry.lr
            && state.ctr == entry.registers.ctr
            && !same
        {
            entry.registers = Registers::capture(state);
            return exit;
        }
        let closed = state.lr == entry.lr && same;
        self.ram = None;
        if !closed
            || (self.iteration.inputs.words.is_empty() && self.iteration.inputs.blank.is_none())
            || passive_irql(state, memory).is_none()
        {
            return exit;
        }
        self.pending = self.iteration.arm_ram(memory);
        self.end_observation(exit)
    }

    fn end_observation(&self, exit: Option<Exit>) -> Option<Exit> {
        // A loop starting after a priority hint closes on the next hint.
        // Preserve its normal instruction and quantum accounting.
        if self.pending.is_some() && exit != Some(Exit::Yield) {
            Some(Exit::CallHandled { poll: false })
        } else {
            exit
        }
    }
}
impl Iteration {
    pub(super) fn ram_load(
        &mut self,
        memory: &GuestMemory,
        address: u32,
        value: u64,
        wide: bool,
    ) -> bool {
        let status = crate::memory::map::GPU_REGISTERS_BASE + 4 * crate::kernel::video::CRTC_STATUS;
        if wide || address != status {
            return self.access(address, value, wide, false);
        }
        let value = value as u32;
        let Some(until) = memory.blank_deadline(value) else {
            return false;
        };
        let observed = (value, until);
        *self.inputs.blank.get_or_insert(observed) == observed
    }

    fn arm_ram(&mut self, memory: &GuestMemory) -> Option<Box<TickWait>> {
        // Recheck all dependencies at registration. A write to another
        // word on the same page must not force this thread to run.
        let source =
            match self.inputs.source {
                PollSource::Fence(watch) => PollSource::Fence(watch),
                _ if self.stack_written
                    && !self.inputs.words.iter().any(|&(address, _)| {
                        !(self.stack[0]..self.stack[1]).contains(&address)
                    }) =>
                {
                    return None
                }
                _ => PollSource::Ram,
            };
        self.arm(memory, None, source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::audit_deep::import_test_system;
    const A: u32 = 0xa000_3000;
    const B: u32 = 0xa000_5000;
    fn setup(program: &[u32]) -> (GuestMemory, ThreadState) {
        let (mut system, mut s) = import_test_system();
        let m = &mut system.memory;
        m.map(s.pc, 4096).unwrap();
        for (i, w) in program.iter().enumerate() {
            m.write_u32(s.pc + i as u32 * 4, *w).unwrap();
        }
        s.gpr[4] = A.into();
        s.gpr[5] = B.into();
        s.gpr[6] = 0;
        s.gpr[7] = 0;
        s.gpr[8] = 0;
        m.write_u64(A, 0).unwrap();
        m.write_u32(B, 0).unwrap();
        (system.memory.worker_view(), s)
    }
    fn execute(m: &mut GuestMemory, s: &mut ThreadState) -> Option<Box<TickWait>> {
        let mut o = Observer::default();
        o.begin_ram(s, m);
        while o.observing() {
            let (_, exit) = o.run_step(s, m, |_, _, _, _| unreachable!());
            assert!(
                matches!(exit, None | Some(Exit::CallHandled { .. } | Exit::Yield)),
                "{exit:?}"
            );
        }
        o.pending
    }

    /// Compare wall time for a fixed number of real observations with a warm
    /// decoder. Each path includes one RAM read and returns to the same PC.
    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_ram_observer() {
        const ITERATIONS: u64 = 1_000_000;
        // lwz r7,0(r4); cmpwi r7,0; beq -8
        let program = [0x80e4_0000, 0x2c07_0000, 0x4182_fff8];
        let (mut memory, mut state) = setup(&program);
        state.cr = 0x2000_0000;
        let mut observer = Observer::default();
        let start = state.pc;
        let mut run = || {
            observer.begin_ram(&state, &memory);
            for _ in program {
                std::hint::black_box(observer.step(&mut state, &mut memory));
            }
            assert_eq!(state.pc, start);
            assert!(observer.pending.take().is_some());
        };
        run();
        let began = std::time::Instant::now();
        for _ in 0..ITERATIONS {
            run();
        }
        let elapsed = began.elapsed();
        assert_eq!(
            state.retired_instructions,
            (ITERATIONS + 1) * program.len() as u64
        );
        println!("{ITERATIONS} RAM poll observations in {elapsed:?}");
    }

    #[test]
    fn object_wait_returns_resume_in_the_jit_but_yields_and_queries_still_probe() {
        use crate::loader::{BLR, SC};
        use crate::system::audit_deep::add_test_import;

        let (mut system, mut state) = import_test_system();
        system.memory.map(state.pc, 4096).unwrap();
        for (name, probe) in [
            ("NtWaitForSingleObjectEx", false),
            ("KeWaitForSingleObject", false),
            ("NtWaitForMultipleObjectsEx", false),
            ("KeWaitForMultipleObjects", false),
            ("NetDll_WSAWaitForMultipleEvents", false),
            ("NtYieldExecution", true),
            ("KeDelayExecutionThread", true),
            ("XMAIsInputBuffer0Valid", true),
            ("NetDll_XNetGetEthernetLinkStatus", true),
        ] {
            let site = add_test_import(&mut system, name);
            system.memory.write_u32(site, SC).unwrap();
            system.memory.write_u32(site + 4, BLR).unwrap();
            state.pc = site + 4;
            let fast = FastCalls::new(&system);
            for parallel in [false, true] {
                let mut observer = Observer::default();
                observer.begin_resume(&state, &system.memory, |pc| {
                    assert_eq!(pc, site);
                    if parallel {
                        fast.at(pc)
                    } else {
                        system.fast_call_at(pc)
                    }
                });
                assert_eq!(observer.observing(), probe, "{name}, parallel={parallel}");
                assert!(observer.pending.is_none());
            }
        }
    }

    #[test]
    fn skipping_the_return_probe_preserves_repeated_zero_wait_detection() {
        use crate::loader::{BLR, SC};
        use crate::system::audit_deep::add_test_import;

        let (mut system, mut state) = import_test_system();
        let site = add_test_import(&mut system, "NtWaitForSingleObjectEx");
        system.memory.map(site, 4096).unwrap();
        system.memory.write_u32(site, SC).unwrap();
        system.memory.write_u32(site + 4, BLR).unwrap();
        state.pc = site + 4;
        let fast = FastCalls::new(&system);
        let mut observer = Observer::default();
        observer.reset([0, 0], Some(B));
        observer.begin_resume(&state, &system.memory, |pc| fast.at(pc));
        assert!(!observer.observing());

        // The sc hook reports a miss, then two equally long turns.
        for answer in [
            CallAnswer::Continue,
            CallAnswer::Continue,
            CallAnswer::EndSlice,
        ] {
            state.retired_instructions += 3;
            assert_eq!(
                observer.call(
                    FastExit::Missed { timeout: A },
                    1,
                    &state,
                    &system.memory,
                    &fast
                ),
                answer
            );
        }
        assert!(observer.observing());
        assert!(observer.pending.is_none());
    }

    #[test]
    fn only_a_known_import_return_can_skip_the_probe() {
        use crate::loader::{BLR, SC};

        let (mut memory, mut state) = setup(&[SC, BLR]);
        state.pc += 4;
        let mut observer = Observer::default();
        observer.begin_resume(&state, &memory, |_| None);
        assert!(observer.observing());
        observer.cancel();

        // The same address can be rewritten as a normal RAM loop.
        // lwz r7,0(r4); b -4
        memory.write_u32(state.pc, 0x80e4_0000).unwrap();
        memory.write_u32(state.pc + 4, 0x4bff_fffc).unwrap();
        observer.begin_resume(&state, &memory, |_| panic!("unexpected import lookup"));
        assert!(observer.observing());
        assert!(observer.step(&mut state, &mut memory).is_none());
        assert!(matches!(
            observer.step(&mut state, &mut memory),
            Some(Exit::CallHandled { .. })
        ));
        assert!(observer.pending.is_some());
        assert_eq!(state.retired_instructions, 2);
    }

    #[test]
    fn blank_wait_rechecks_status_and_excludes_position() {
        use crate::kernel::video::{initialize_display_registers, CRTC_POSITION, CRTC_STATUS};
        use crate::memory::map::GPU_REGISTERS_BASE;
        let (mut m, mut s) = setup(&[0x80e4_0000, 0x4bff_fffc]);
        initialize_display_registers(&mut m.gpu_registers);
        let clock = crate::kernel::time::Clock::default();
        m.scanout
            .lock()
            .unwrap()
            .sync(&clock, Some(clock.system_time()), 1_000_000_000);
        let status = GPU_REGISTERS_BASE + 4 * CRTC_STATUS;
        s.gpr[4] = status.into();
        s.gpr[7] = m.read_u32(status).unwrap().into();
        let wait = execute(&mut m, &mut s).unwrap();
        assert!(wait.inputs.unchanged(&m));
        m.gpu_registers.set(CRTC_STATUS, 4);
        assert!(!wait.inputs.unchanged(&m));
        s.gpr[4] = (GPU_REGISTERS_BASE + 4 * CRTC_POSITION).into();
        s.gpr[7] = m.read_u32(s.gpr[4] as u32).unwrap().into();
        assert!(execute(&mut m, &mut s).is_none());
    }

    #[test]
    fn updated_tick_requires_a_closed_path_with_the_new_value() {
        // lwz r7,0(r4); b -4
        let (mut m, mut s) = setup(&[0x80e4_0000, 0x4bff_fffc]);
        m.write_u32(A, 7).unwrap();
        let mut observer = Observer::default();
        observer.reset([0, 0], Some(A));
        observer.begin_ram(&s, &m);
        for _ in 0..3 {
            assert!(observer.step(&mut s, &mut m).is_none());
            assert!(observer.pending.is_none());
        }
        assert_eq!(s.gpr[7], 7);
        assert!(matches!(
            observer.step(&mut s, &mut m),
            Some(Exit::CallHandled { .. })
        ));
        let wait = observer.pending.unwrap();
        assert_eq!(s.retired_instructions, 4);
        m.write_u32(A, 8).unwrap();
        assert!(!wait.inputs.unchanged(&m));
    }

    #[test]
    fn store_watch_allows_poll_reads_but_pending_gpu_readback_does_not() {
        use frey_gpu::bus::GpuBus;
        let (mut m, mut s) = setup(&[0x80e4_0000, 0x4bff_fffc]);
        let mut gpu = m.gpu_view();
        gpu.watch_for_textures(0x3000, 4);
        let wait = execute(&mut m, &mut s).unwrap();
        assert!(wait.inputs.unchanged(&m));
        gpu.protect_gpu_read(0x3000, 4);
        assert!(!wait.inputs.unchanged(&m));
        gpu.unprotect_gpu_read(0x3000, 4);
    }

    #[test]
    fn indexed_and_wide_reads_wake_on_either_page() {
        // ld r7,0(r4); lwzx r8,r5,r6; b -8
        for address in [A, A + 4, B] {
            let (mut m, mut s) = setup(&[0xe8e4_0000, 0x7d05_302e, 0x4bff_fff8]);
            let start = s.pc;
            let wait = execute(&mut m, &mut s).unwrap();
            assert_eq!(s.pc, start);
            assert_eq!(s.retired_instructions, 3);
            assert!(wait.inputs.page.is_none());
            assert_eq!(wait.inputs.words.len(), 3);
            let mut writer = m.worker_view();
            writer.write_u32(A + 8, 1).unwrap();
            assert!(wait.inputs.unchanged(&m));
            writer.write_u32(address, 1).unwrap();
            assert!(!wait.inputs.unchanged(&m));
            drop(wait);
            assert!(m.observe_word(A).is_some());
            assert!(m.observe_word(B).is_some());
        }
    }

    #[test]
    fn hint_is_charged_and_changed_word_exits_normally() {
        // lwz r7,0(r4); cmpwi r7,0; priority hint; beq -12
        let (mut m, mut s) = setup(&[0x80e4_0000, 0x2c07_0000, 0x7fff_fb78, 0x4182_fff4]);
        let start = s.pc;
        s.cr = 0x2000_0000;
        let wait = execute(&mut m, &mut s).unwrap();
        assert_eq!(s.pc, start);
        m.write_u32(A, 1).unwrap();
        assert!(!wait.inputs.unchanged(&m));
        drop(wait);
        m.write_u32(start + 16, 0x90e5_0000).unwrap();
        assert!(execute(&mut m, &mut s).is_none());
        assert_eq!(m.read_u32(B).unwrap(), 1);
    }

    #[test]
    fn no_wait_on_store_counted_loop_or_reservation() {
        let (mut m, mut s) = setup(&[0x80e4_0000, 0x90e5_0000, 0x4bff_fff8]);
        let mut observer = Observer::default();
        observer.begin_ram(&s, &m);
        assert!(!observer.observing());
        assert!(execute(&mut m, &mut s).is_none());
        let (mut m, mut s) = setup(&[0x80e4_0000, 0x4200_fffc]);
        s.ctr = 3;
        assert!(execute(&mut m, &mut s).is_none());
        assert_eq!(s.ctr, 2);
        let (mut m, mut s) = setup(&[0x80e4_0000, 0x8105_0000, 0x4bff_fff8]);
        m.watch_code(B).unwrap();
        s.reservation.size = 4;
        assert!(execute(&mut m, &mut s).is_none());
        s.reservation.size = 0;
        let wait = execute(&mut m, &mut s).unwrap();
        assert!(wait.inputs.unchanged(&m));
        m.write_u32(B, 1).unwrap();
        assert!(!wait.inputs.unchanged(&m));
    }
}
