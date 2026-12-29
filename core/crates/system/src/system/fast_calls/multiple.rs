// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Waits on several objects from xboxkrnl::sync and xam::net that end at once, under the
//! dispatcher lock alone (as kernel::scheduler::evaluate_held ends them):
//!
//! - every object is clear and the timeout zero: nothing is acquired;
//! - the wait is satisfied by objects nobody else waits on. Gears of War 2 takes a mutant
//!   this way 200000 times a second, each time through the kernel's lock before.
//!
//! All other outcomes belong to the kernel.

use super::{current_thread, FastCalls, GuestMemory, ThreadState};
use crate::hle::status;
use crate::hle::xboxkrnl::sync::{MAXIMUM_WAIT_OBJECTS, WAIT_ALL};
use crate::kernel::objects::{header, Dispatcher, ObjectType, Signal};
use frey_cpu::memory::MemoryFault;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::system) enum Api {
    Ke,
    Nt,
    Wsa,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::system) struct WaitList {
    api: Api,
    count: u32,
    list: u32,
    all: bool,
    timeout: u32,
}

impl WaitList {
    /// The status of a wait that ends at once, or None for the kernel to answer it
    pub(super) fn answer(
        api: Api,
        kthread: Option<u32>,
        state: &ThreadState,
        memory: &mut GuestMemory,
        fast: &FastCalls,
    ) -> Result<Option<u32>, MemoryFault> {
        let Some(wait) = Self::from_arguments(api, state) else {
            return Ok(None);
        };
        let zero = wait.zero_timeout(memory);
        if api == Api::Wsa && !zero {
            return Ok(None);
        }
        let thread = current_thread(kthread, state, memory)?;
        // Preserve the dispatcher lock's ordering with signal and acquisition.
        // checked_word never requests readback or touches MMIO under this lock.
        let mut held = fast.contended.lock().unwrap_or_else(|p| p.into_inner());
        if zero && wait.all_clear(memory, fast).is_some() {
            return Ok(Some(status::TIMEOUT));
        }
        match api {
            Api::Wsa => Ok(None),
            _ if wait.all => wait.acquire_all(memory, fast, &mut held, thread),
            _ => wait.acquire_any(memory, fast, &mut held, thread),
        }
    }

    fn from_arguments(api: Api, state: &ThreadState) -> Option<Self> {
        let arg = |i: usize| state.gpr[3 + i] as u32;
        let (alertable, timeout) = match api {
            Api::Ke => (arg(5), arg(6)),
            Api::Nt => (arg(4), arg(5)),
            Api::Wsa => (arg(4), arg(3)),
        };
        let count = arg(0);
        if alertable != 0 || !(1..=MAXIMUM_WAIT_OBJECTS).contains(&count) || arg(1) == 0 {
            return None;
        }
        Some(Self {
            api,
            count,
            list: arg(1),
            all: arg(2) == WAIT_ALL,
            timeout,
        })
    }

    /// The object at `index` of the list, by address or live handle
    fn object(self, index: u32, memory: &GuestMemory, fast: &FastCalls) -> Option<u32> {
        let item = memory.checked_word(self.list.checked_add(4 * index)?)?;
        let object = match self.api {
            Api::Ke => item,
            Api::Nt | Api::Wsa => fast.object_for_poll(item)?,
        };
        (object != 0).then_some(object)
    }

    /// WaitAny: the first available object, in list order
    fn acquire_any(
        self,
        memory: &mut GuestMemory,
        fast: &FastCalls,
        held: &mut Dispatcher,
        thread: u32,
    ) -> Result<Option<u32>, MemoryFault> {
        for index in 0..self.count {
            let Some(object) = self.object(index, memory, fast) else {
                return Ok(None);
            };
            let Some(signal) = Self::signal(object, memory, held)? else {
                return Ok(None);
            };
            if signal.available(memory, thread)? {
                let base = held.acquire_signal(memory, signal, thread)?;
                return Ok(Some(base + index));
            }
        }
        Ok(None)
    }

    /// WaitAll: every object or none. Abandonment is reported once, without an index.
    fn acquire_all(
        self,
        memory: &mut GuestMemory,
        fast: &FastCalls,
        held: &mut Dispatcher,
        thread: u32,
    ) -> Result<Option<u32>, MemoryFault> {
        let mut objects = [0; MAXIMUM_WAIT_OBJECTS as usize];
        let objects = &mut objects[..self.count as usize];
        for (index, object) in objects.iter_mut().enumerate() {
            let Some(target) = self.object(index as u32, memory, fast) else {
                return Ok(None);
            };
            match Self::signal(target, memory, held)? {
                Some(signal) if signal.available(memory, thread)? => *object = target,
                _ => return Ok(None),
            }
        }
        let mut result = status::WAIT_0;
        for &object in objects.iter() {
            if held.acquire(memory, object, thread)? == status::ABANDONED_WAIT_0 {
                result = status::ABANDONED_WAIT_0;
            }
        }
        Ok(Some(result))
    }

    /// The state of `object`. None when the kernel has to decide: another kind of object, or
    /// one that only the scheduler may hand to one of its waiters.
    fn signal(
        object: u32,
        memory: &mut GuestMemory,
        held: &Dispatcher,
    ) -> Result<Option<Signal>, MemoryFault> {
        if memory.checked_word(object).is_none() {
            return Ok(None);
        }
        let signal = Signal::read(memory, object)?;
        let waited_on = match signal.kind {
            ObjectType::NotificationEvent => false,
            ObjectType::SynchronizationEvent | ObjectType::Semaphore => {
                held.waiters.contains(&object)
            }
            ObjectType::Mutant => held.mutant_has_waiters(object),
            _ => return Ok(None),
        };
        Ok((signal.value <= 0 || !waited_on).then_some(signal))
    }

    fn zero_timeout(self, memory: &GuestMemory) -> bool {
        if self.api == Api::Wsa {
            return self.timeout == 0;
        }
        self.timeout != 0
            && memory.checked_word(self.timeout) == Some(0)
            && self
                .timeout
                .checked_add(4)
                .and_then(|a| memory.checked_word(a))
                == Some(0)
    }

    fn all_clear(self, memory: &GuestMemory, fast: &FastCalls) -> Option<()> {
        for index in 0..self.count {
            let object = self.object(index, memory, fast)?;
            let kind = ObjectType::from_raw(memory.checked_word(object)?.to_be_bytes()[0]);
            match kind {
                ObjectType::NotificationEvent | ObjectType::SynchronizationEvent => {}
                ObjectType::Semaphore
                | ObjectType::NotificationTimer
                | ObjectType::SynchronizationTimer
                    if self.api != Api::Wsa => {}
                _ => return None,
            }
            let signal = object.checked_add(header::SIGNAL_STATE)?;
            if memory.checked_word(signal)? != 0 {
                return None;
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{run, FastCall, FastExit};
    use super::*;
    use crate::hle::{status, Call, Outcome};
    use crate::kernel::objects;
    use frey_cpu::memory::Memory;

    const FIRST: u32 = 0x2000;
    const SECOND: u32 = 0x3000;
    const LIST: u32 = 0x4000;
    const TIMEOUT: u32 = LIST + 16;

    #[test]
    fn empty_lists_match_all_three_abis_and_never_consume_a_signal() {
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        system.memory.map(FIRST, 0x3000).unwrap();
        let a = system.kernel.handles.insert(FIRST);
        let b = system.kernel.handles.insert(SECOND);
        let fast = FastCalls::new(&system);
        for (api, name, alert, delay) in [
            (Api::Ke, "KeWaitForMultipleObjects", 5, 6),
            (Api::Nt, "NtWaitForMultipleObjectsEx", 4, 5),
            (Api::Wsa, "NetDll_WSAWaitForMultipleEvents", 4, 3),
        ] {
            let by_pointer = api == Api::Ke;
            let wsa = api == Api::Wsa;
            let call = FastCall::by_name(name).unwrap();
            let library = if wsa { "xam.xex" } else { "xboxkrnl.exe" };
            let hle = crate::hle::find(library, name).unwrap();
            let (left, right) = if by_pointer { (FIRST, SECOND) } else { (a, b) };
            system.memory.write_u32(LIST, left).unwrap();
            system.memory.write_u32(LIST + 4, right).unwrap();
            for mode in [0, 1] {
                for object in [FIRST, SECOND] {
                    objects::initialize(
                        &mut system.memory,
                        object,
                        ObjectType::SynchronizationEvent,
                        0,
                    )
                    .unwrap();
                }
                let mut state = (*system.kernel.scheduler.threads[0].state).clone();
                state.gpr[3..10].fill(0);
                state.gpr[3..6].copy_from_slice(&[2, LIST.into(), mode]);
                if !wsa {
                    state.gpr[3 + delay] = TIMEOUT.into();
                }
                let mut expected = state.clone();
                let result = hle(&mut Call {
                    state: &mut expected,
                    memory: &mut system.memory,
                    data: &mut system.data,
                    kernel: &mut system.kernel,
                    image: &system.image,
                })
                .unwrap();
                let Outcome::Return(value) = result else {
                    panic!("expected a zero timeout")
                };
                assert_eq!(value, status::TIMEOUT as u64);
                let mut reply = state.clone();
                let Some(FastExit::Continue) =
                    run(call, 0, &mut reply, &mut system.memory, &fast).unwrap()
                else {
                    panic!("{name} did not recognize an empty list")
                };
                assert_eq!(reply.gpr[3], value);
                for (register, value) in [
                    (alert, 1),
                    (delay, if wsa { 1 } else { 0 }),
                    (0, 0),
                    (0, 65),
                    (1, u32::MAX as u64),
                ] {
                    let mut other = state.clone();
                    other.gpr[3 + register] = value;
                    assert!(run(call, 0, &mut other, &mut system.memory, &fast)
                        .unwrap()
                        .is_none());
                }
                if !wsa {
                    system.memory.write_u64(TIMEOUT, u64::MAX).unwrap();
                    assert!(run(call, 0, &mut state, &mut system.memory, &fast)
                        .unwrap()
                        .is_none());
                    system.memory.write_u64(TIMEOUT, 0).unwrap();
                }
                // The second event occupies a separate, unguarded page.
                objects::set_signal_state(&mut system.memory, SECOND, 1).unwrap();
                // WaitAny takes it. WaitAll and Winsock leave it to the kernel.
                let taken = !wsa && mode == 1;
                let mut reply = state.clone();
                let exit = run(call, 0, &mut reply, &mut system.memory, &fast).unwrap();
                assert_eq!(exit.is_some(), taken);
                if taken {
                    assert_eq!(reply.gpr[3], 1);
                }
                assert_eq!(
                    objects::signal_state(&mut system.memory, SECOND).unwrap(),
                    i32::from(!taken)
                );
                objects::set_signal_state(&mut system.memory, SECOND, 0).unwrap();
                system.memory.write_u32(LIST + 4, u32::MAX).unwrap();
                assert!(run(call, 0, &mut state, &mut system.memory, &fast)
                    .unwrap()
                    .is_none());
                system.memory.write_u32(LIST + 4, right).unwrap();
                if wsa && mode == 1 {
                    assert!(system.kernel.handles.close(b));
                    assert!(run(call, 0, &mut state, &mut system.memory, &fast)
                        .unwrap()
                        .is_none());
                }
            }
        }
    }

    /// The fast answer and the kernel's own, from the same state, leave the same objects
    #[test]
    fn a_satisfied_wait_acquires_exactly_what_the_kernel_does() {
        use ObjectType::{Mutant, NotificationEvent, Semaphore, SynchronizationEvent};
        const WAIT_ANY: u64 = 1;
        let (mut system, _) = crate::system::audit_deep::import_test_system();
        system.memory.map(FIRST, 0x3000).unwrap();
        let handles = [FIRST, SECOND].map(|object| system.kernel.handles.insert(object));
        for (index, handle) in handles.into_iter().enumerate() {
            let slot = LIST + 4 * index as u32;
            system.memory.write_u32(slot, handle).unwrap();
        }
        let name = "NtWaitForMultipleObjectsEx";
        let hle = crate::hle::find("xboxkrnl.exe", name).unwrap();
        let call = FastCall::by_name(name).unwrap();
        let fast = FastCalls::new(&system);
        let state = &system.kernel.scheduler.threads[0].state;
        let mut state = (**state).clone();
        state.gpr[3..10].fill(0);
        let cases = [
            ((SynchronizationEvent, 0), (Mutant, 1)),
            ((Mutant, 1), (SynchronizationEvent, 1)),
            ((NotificationEvent, 1), (Semaphore, 2)),
            ((Semaphore, 0), (SynchronizationEvent, 1)),
            ((NotificationEvent, 1), (Mutant, 1)),
        ];
        for (first, second) in cases {
            for mode in [u64::from(WAIT_ALL), WAIT_ANY] {
                // No timeout: only a satisfied wait may be answered
                state.gpr[3..6].copy_from_slice(&[2, LIST.into(), mode]);
                let mut outcomes = Vec::new();
                for by_kernel in [true, false] {
                    for (object, (kind, value)) in [(FIRST, first), (SECOND, second)] {
                        objects::initialize(&mut system.memory, object, kind, value).unwrap();
                        let owner = object + objects::MUTANT_OWNER;
                        system.memory.write_u32(owner, 0).unwrap();
                    }
                    let mut reply = state.clone();
                    let result = if by_kernel {
                        let outcome = hle(&mut Call {
                            state: &mut reply,
                            memory: &mut system.memory,
                            data: &mut system.data,
                            kernel: &mut system.kernel,
                            image: &system.image,
                        });
                        match outcome.unwrap() {
                            Outcome::Return(value) => Some(value),
                            _ => None,
                        }
                    } else {
                        run(call, 0, &mut reply, &mut system.memory, &fast)
                            .unwrap()
                            .map(|_| reply.gpr[3])
                    };
                    let left = [FIRST, SECOND].map(|object| {
                        let value = objects::signal_state(&mut system.memory, object).unwrap();
                        let owner = object + objects::MUTANT_OWNER;
                        (value, system.memory.read_u32(owner).unwrap())
                    });
                    system
                        .kernel
                        .scheduler
                        .contended
                        .lock()
                        .unwrap()
                        .waiters
                        .clear();
                    outcomes.push((result, left));
                }
                assert_eq!(outcomes[0], outcomes[1], "{first:?} {second:?} mode {mode}");
            }
        }

        // An object somebody waits on is handed over by the scheduler only
        objects::initialize(&mut system.memory, FIRST, Mutant, 1).unwrap();
        fast.contended.lock().unwrap().waiters.insert(FIRST);
        let exit = run(call, 0, &mut state, &mut system.memory, &fast).unwrap();
        assert!(exit.is_none());
        assert_eq!(objects::signal_state(&mut system.memory, FIRST).unwrap(), 1);
    }

    /// Bink's file thread while a game holds its reads back: take a mutant by a wait on several
    /// handles, note the turn, find nothing to do, release. An iteration that puts every word
    /// back may sleep until one of its inputs changes.
    #[test]
    fn a_loop_around_a_wait_on_several_handles_sleeps_only_when_it_changes_nothing() {
        use crate::kernel::objects::ObjectType::Mutant;
        use crate::system::poll::{Observer, TickWait};
        use frey_cpu::jit::CallAnswer;

        const CODE: u32 = 0x10000;
        const SHARED: u32 = 0x5000;
        const TICK: u32 = 0x5100;
        const FLAG: u32 = SHARED + 4;
        const TURNS: usize = 12;
        // r30 = the shared block. A word is cleared and put back; r9 counts turns when asked
        const RESTORES: [u32; 4] = [
            0x917e_0000, // stw r11,0(r30), r11 = 0
            0x7c00_f22c, // dcbt 0,r30
            0x915e_0000, // stw r10,0(r30), r10 = 7
            0x813e_0004, // lwz r9,4(r30)
        ];
        const COUNTS: [u32; 4] = [
            0x6000_0000, // nop
            0x813e_0000, // lwz r9,0(r30)
            0x3929_0001, // addi r9,r9,1
            0x913e_0000, // stw r9,0(r30)
        ];
        // Reads the clock, which no memory watch covers
        const DEVICE: [u32; 4] = [
            0x6000_0000, // nop
            0x7d2c_42e6, // mftb r9
            0x3920_0000, // li r9,0
            0x6000_0000, // nop
        ];

        let observe = |body: [u32; 4]| -> Option<(Box<TickWait>, _, _)> {
            let (mut system, mut state) = crate::system::audit_deep::import_test_system();
            for page in [FIRST, SECOND, LIST, SHARED, CODE] {
                system.memory.map(page, 0x1000).unwrap();
            }
            for object in [FIRST, SECOND] {
                objects::initialize(&mut system.memory, object, Mutant, 1).unwrap();
            }
            let first = system.kernel.handles.insert(FIRST);
            let second = system.kernel.handles.insert(SECOND);
            for (address, value) in [(LIST, first), (LIST + 4, second), (SHARED, 7)] {
                system.memory.write_u32(address, value).unwrap();
            }
            for (i, word) in body.into_iter().enumerate() {
                system.memory.write_u32(CODE + 4 * i as u32, word).unwrap();
            }
            let fast = FastCalls::new(&system);
            let mut view = system.memory.worker_view();
            let mut observer = Observer::default();
            observer.reset([0, 0], Some(TICK));
            state.gpr[30] = SHARED.into();
            state.gpr[10] = 7;
            state.gpr[11] = 0;
            for _ in 0..TURNS {
                let mut call = |observer: &mut Observer, state: &mut ThreadState, name, args| {
                    let args: [u32; 6] = args;
                    for (i, value) in args.into_iter().enumerate() {
                        state.gpr[3 + i] = value.into();
                    }
                    let call = FastCall::by_name(name).unwrap();
                    let exit = run(call, 0, state, &mut view, &fast).unwrap().unwrap();
                    observer.call(exit, args[0], state, &view, &fast)
                };
                call(
                    &mut observer,
                    &mut state,
                    "NtWaitForMultipleObjectsEx",
                    [2, LIST, 1, 1, 0, 0],
                );
                state.pc = CODE;
                for _ in 0..body.len() {
                    if observer.observing() {
                        observer.step(&mut state, &mut system.memory);
                    } else {
                        frey_cpu::interpreter::Interpreter::new()
                            .step(&mut state, &mut system.memory);
                    }
                }
                let answer = call(
                    &mut observer,
                    &mut state,
                    "NtReleaseMutant",
                    [first, 0, 0, 0, 0, 0],
                );
                if let Some(wait) = observer.pending.take() {
                    assert!(matches!(answer, CallAnswer::EndQuantum));
                    return Some((wait, system, fast));
                }
            }
            None
        };

        assert!(observe(COUNTS).is_none(), "a turn that counts is work");
        assert!(observe(DEVICE).is_none(), "a clock read is no constant");

        let (wait, mut system, fast) = observe(RESTORES).expect("nothing changed");
        assert!(wait.valid(&system.memory, &fast));
        // Never longer than the clock tick, for writers nobody reports
        assert!(wait
            .remaining(0)
            .is_some_and(|ticks| ticks <= crate::kernel::timers::TICKS_PER_MILLISECOND));
        // The flag, the word it restores, the handle list and the mutant each end the wait
        for address in [FLAG, SHARED, LIST, FIRST + header::SIGNAL_STATE] {
            let before = system.memory.read_u32(address).unwrap();
            system.memory.write_u32(address, before ^ 1).unwrap();
            assert!(!wait.valid(&system.memory, &fast), "{address:08X}");
            system.memory.write_u32(address, before).unwrap();
            assert!(wait.valid(&system.memory, &fast));
        }
        // Another waiter's list entry is no input: the first handle was free
        system.memory.write_u32(LIST + 4, 0).unwrap();
        assert!(wait.valid(&system.memory, &fast));
    }

    /// A title that asks an event with a zero wait and does nothing else holds a whole core
    #[test]
    fn a_loop_around_a_clear_event_sleeps_until_it_is_signalled() {
        use crate::kernel::objects::ObjectType::{Mutant, NotificationEvent};
        use crate::system::poll::Observer;
        use frey_cpu::jit::CallAnswer;

        const TICK: u32 = 0x5100;
        const TURNS: usize = 12;
        const CLEAR: i32 = 0;
        for (kind, turn_differs) in [
            (NotificationEvent, false),
            (Mutant, false),
            (NotificationEvent, true),
        ] {
            let (mut system, mut state) = crate::system::audit_deep::import_test_system();
            system.memory.map(FIRST, 0x1000).unwrap();
            system.memory.map(LIST, 0x1000).unwrap();
            objects::initialize(&mut system.memory, FIRST, kind, CLEAR).unwrap();
            if kind == Mutant {
                let owner = FIRST + objects::MUTANT_OWNER;
                system.memory.write_u32(owner, SECOND).unwrap();
            }
            let handle = system.kernel.handles.insert(FIRST);
            let fast = FastCalls::new(&system);
            let mut view = system.memory.worker_view();
            let mut observer = Observer::default();
            observer.reset([0, 0], Some(TICK));
            let mut wait = None;
            for turn in 0..TURNS {
                state.gpr[3..7].copy_from_slice(&[handle.into(), 1, 0, TIMEOUT.into()]);
                state.retired_instructions += if turn_differs { turn as u64 } else { 4 };
                let call = FastCall::by_name("NtWaitForSingleObjectEx").unwrap();
                let exit = run(call, 0, &mut state, &mut view, &fast).unwrap().unwrap();
                let answer = observer.call(exit, handle, &state, &view, &fast);
                wait = observer.pending.take();
                if wait.is_some() {
                    assert!(matches!(answer, CallAnswer::EndQuantum));
                    // Two equal turns come before the observed one
                    assert_eq!(turn, 3);
                    break;
                }
            }
            assert_eq!(wait.is_none(), turn_differs);
            let Some(wait) = wait else { continue };
            assert!(wait.valid(&system.memory, &fast));
            let signal = FIRST + header::SIGNAL_STATE;
            system.memory.write_u32(signal, 1).unwrap();
            assert!(!wait.valid(&system.memory, &fast));
            system.memory.write_u32(signal, 0).unwrap();
            // Another object behind the same handle is another wait
            system.kernel.handles.close(handle);
            assert!(!wait.valid(&system.memory, &fast));
        }
    }
}
