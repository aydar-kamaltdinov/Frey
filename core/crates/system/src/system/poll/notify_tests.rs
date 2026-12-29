// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The empty reply must survive a complete guest retry and the final wait check.
use super::*;
use crate::kernel::notifications::{Listener, XN_SYS_UI};
use crate::kernel::objects::{self, ObjectType};
use crate::loader::{BLR, SC};
use crate::system::audit_deep::import_test_system;
use crate::system::fast_calls::{run, FastCall};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Retry {
    Same,
    Listener,
    Alias,
    Filter,
    Progress,
    Post,
    Store,
    OtherCall,
}

fn retry(case: Retry, wanted: u32) {
    let (mut system, mut s) = import_test_system();
    let block = system.kernel.scheduler.threads[0].block;
    let base = s.pc;
    let out = base + 4096;
    system.memory.map(base, 8192).unwrap();
    let mut listener = |event| {
        objects::initialize(&mut system.memory, event, ObjectType::NotificationEvent, 0).unwrap();
        system.kernel.notifications.insert_listener(
            event,
            Listener {
                areas: 1,
                ..Default::default()
            },
        );
        system.kernel.handles.insert(event)
    };
    let event = out + 0x100;
    let handle = listener(event);
    let next = match case {
        Retry::Listener => listener(out + 0x200),
        Retry::Alias => system.kernel.handles.insert(event),
        _ => handle,
    };
    let extra = match case {
        Retry::Filter => 0x3880_0000,   // li r4,0
        Retry::Progress => 0x3908_0001, // addi r8,r8,1
        Retry::Store => 0x90e5_0000,    // stw r7,0(r5)
        Retry::OtherCall => SC,
        _ => 0x6000_0000, // nop
    };
    let code = [
        SC,
        BLR,
        0x4bff_fff9, // bl back to sc
        extra,
        0x7ce3_3b78, // mr r3,r7
        0x4bff_fff4, // b back to bl
    ];
    for (i, word) in code.into_iter().enumerate() {
        system.memory.write_u32(base + 4 * i as u32, word).unwrap();
    }
    let fast = FastCalls::new(&system);
    let mut mem = system.memory.worker_view();
    let mut observer = Observer::default();
    observer.reset([block.stack_limit, block.stack_base], None);
    s.pc = base + 8;
    s.gpr[3..8].copy_from_slice(&[handle, wanted, out, out + 8, next].map(u64::from));
    let mut cpu = Interpreter::default();
    assert_eq!(cpu.step(&mut s, &mut mem), None);
    assert_eq!((s.pc, s.lr), (base, u64::from(base + 12)));
    assert!(matches!(
        cpu.step(&mut s, &mut mem),
        Some(Exit::SystemCall { .. })
    ));
    let first = run(FastCall::NotifyGetNext, base, &mut s, &mut mem, &fast)
        .unwrap()
        .unwrap();
    assert!(
        matches!(first, FastExit::NotifyEmpty { event: e, wanted: w } if (e, w) == (event, wanted))
    );
    assert_eq!(s.gpr[3], 0);
    assert_eq!(
        observer.call(first, handle, &s, &mem, &fast),
        CallAnswer::EndSlice
    );
    assert!(observer.pending.is_none());
    let regs = Registers::capture(&s);
    let mut post = || {
        system
            .kernel
            .notifications
            .post(&mut system.memory, XN_SYS_UI, 1)
            .unwrap()
    };
    let mut answer = None;
    for _ in 0..code.len() {
        if !observer.observing() {
            break;
        }
        let (_, exit) = observer.run_step(&mut s, &mut mem, |obs, s, mem, site| {
            if site != base {
                assert_eq!(case, Retry::OtherCall);
                return obs.call(FastExit::Continue, 0, s, mem, &fast);
            }
            assert_eq!(s.gpr[3], u64::from(next));
            let reply = run(FastCall::NotifyGetNext, site, s, mem, &fast)
                .unwrap()
                .unwrap();
            assert_eq!(s.gpr[3], 0);
            if case == Retry::Post {
                // The worker has already obtained FALSE when a publisher wins the race.
                post();
            }
            let result = obs.call(reply, next, s, mem, &fast);
            answer = Some(result);
            result
        });
        assert!(matches!(exit, None | Some(Exit::CallHandled { .. })));
    }
    if case == Retry::Store {
        assert_eq!(mem.read_u32(out).unwrap(), handle);
    }
    if case != Retry::Same {
        assert_ne!(answer, Some(CallAnswer::EndQuantum), "{case:?}");
        assert!(observer.pending.is_none(), "{case:?}");
        return;
    }
    assert_eq!(answer, Some(CallAnswer::EndQuantum));
    assert_eq!((s.pc, s.lr), (base + 4, u64::from(base + 12)));
    assert!(regs.matches(&s));
    let wait = observer.pending.unwrap();
    assert!(wait.valid(&mem, &fast));
    post();
    assert!(!wait.valid(&mem, &fast));
    assert_eq!(
        system.kernel.notifications.pop_matching(event, wanted),
        Some(((XN_SYS_UI, 1), true))
    );
}

#[test]
fn repeated_empty_notify_wakes_on_a_matching_post() {
    retry(Retry::Same, 0);
    retry(Retry::Same, XN_SYS_UI);
}

#[test]
fn notify_rejects_a_changed_query_a_racing_post_or_intervening_work() {
    for case in [
        Retry::Listener,
        Retry::Alias,
        Retry::Filter,
        Retry::Progress,
        Retry::Post,
        Retry::Store,
        Retry::OtherCall,
    ] {
        retry(case, XN_SYS_UI);
    }
}
