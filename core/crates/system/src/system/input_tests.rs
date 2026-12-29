// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Deterministic input deadline tests. Use explicit FILETIME values for
//! admission so that a slow host cannot change the result.
use super::{audit_deep::import_test_system, *};
use crate::kernel::input::{button, Controls, HostControls, INPUT_INTERVAL, OUTPUT_INTERVAL};

pub(super) fn bind(system: &mut System, site: u32, name: &'static str) -> InputPoll {
    let import = Import {
        library: "xam.xex".into(),
        ordinal: 0,
        name: Some(name),
    };
    let rule = InputPoll::from_import(&import).unwrap();
    system.import_by_site.insert(site, system.imports.len());
    system.imports.push(ImportSlot::bind(import));
    rule
}

#[test]
fn input_retry_keeps_registers_and_reads_a_fresh_snapshot_across_thunks() {
    let (mut system, mut state) = import_test_system();
    let rule = bind(&mut system, 0x1000, "XamInputGetState");
    bind(&mut system, 0x1010, "XamInputGetState");
    system.memory.map(0x2000, 0x1000).unwrap();
    system.memory.write_u32(0x2020, u32::MAX).unwrap();
    state.gpr[3..6].copy_from_slice(&[0, 0, 0x2000]);
    assert!(!system.pace_input(0, &mut state, 0x1000, 0, rule, 100));
    state.pc = 0x1014;
    state.lr = 0x9000;
    state.retired_instructions += 100_000;
    state.gpr[3..6].copy_from_slice(&[0, 7, 0x2020]);
    let args = state.gpr;
    assert!(system.pace_input(0, &mut state, 0x1010, 1, rule, 200));
    assert_eq!(state.pc, 0x1010);
    assert_eq!(state.gpr, args);
    assert_eq!(system.memory.read_u32(0x2020).unwrap(), u32::MAX);
    assert_eq!(system.imports[1].calls, 0);
    assert_eq!(system.imports[1].paced_calls, 1);
    let deadline = 100 + INPUT_INTERVAL;
    let scheduler = &mut system.kernel.scheduler;
    assert_eq!(scheduler.earliest_serial_ready(0), Some(deadline));
    assert_eq!(scheduler.next_runnable(deadline - 1), None);
    assert_eq!(
        scheduler.next_runnable_for(deadline - 1, 0, 1, &mut 0),
        None
    );
    assert_eq!(scheduler.next_runnable(deadline), Some(0));
    assert_eq!(scheduler.next_runnable_for(deadline, 0, 1, &mut 0), Some(0));
    scheduler.threads[0].dispatched();
    assert_eq!(scheduler.earliest_serial_ready(0), None);
    system.kernel.input.pads[0].apply(Controls {
        buttons: button::A,
        ..Default::default()
    });
    state.pc += 4;
    assert!(!system.pace_input(0, &mut state, 0x1010, 1, rule, deadline));
    let function = system.imports[1].function.unwrap();
    assert!(matches!(
        system.finish_call(0, &mut state, 0x1010, Some(1), function, false),
        AfterCall::Continue
    ));
    assert_eq!(system.memory.read_u32(0x2020).unwrap(), 1);
    assert_eq!(system.memory.read_u16(0x2024).unwrap(), button::A);
}

#[test]
fn input_retry_does_not_read_motors_until_admitted() {
    let (mut system, mut state) = import_test_system();
    let rule = bind(&mut system, 0x1000, "XamInputSetState");
    state.gpr[3..6].copy_from_slice(&[0, 0, 0x2000]);
    // The guest buffer doesn't exist yet. Only the retried SC may read it.
    assert!(!system.pace_input(0, &mut state, 0x1000, 0, rule, 100));
    assert!(system.pace_input(0, &mut state, 0x1000, 0, rule, 101));
    assert_eq!(
        system.kernel.scheduler.threads[0].poll_until,
        100 + OUTPUT_INTERVAL
    );
    system.memory.map(0x2000, 0x1000).unwrap();
    system.memory.write_u32(0x2000, 0x1234_5678).unwrap();
    system.kernel.scheduler.threads[0].dispatched();
    state.pc += 4;
    assert!(!system.pace_input(0, &mut state, 0x1000, 0, rule, 100 + OUTPUT_INTERVAL));
    let function = system.imports[0].function.unwrap();
    assert!(matches!(
        system.finish_call(0, &mut state, 0x1000, Some(0), function, false),
        AfterCall::Continue
    ));
    let host = HostControls::default();
    system.kernel.input.service(&host, 100 + OUTPUT_INTERVAL);
    assert_eq!(host.vibration(), [0x1234, 0x5678]);
}

#[test]
fn input_retry_requires_a_readable_irql_below_dispatch() {
    let (mut system, mut state) = import_test_system();
    let rule = bind(&mut system, 0x1000, "XamInputGetState");
    state.gpr[3] = 0;
    assert!(!system.pace_input(0, &mut state, 0x1000, 0, rule, 100));
    let irql = state.gpr[13] as u32 + crate::kernel::layout::pcr::CURRENT_IRQL;
    system
        .memory
        .write_u8(irql, parallel::DISPATCH_LEVEL)
        .unwrap();
    assert!(!system.pace_input(0, &mut state, 0x1000, 0, rule, 101));
    state.gpr[13] = 0;
    assert!(!system.pace_input(0, &mut state, 0x1000, 0, rule, 102));
    assert_eq!(system.kernel.scheduler.threads[0].poll_until, 0);
}

#[test]
fn input_wait_survives_short_host_slices() {
    let (mut system, _) = import_test_system();
    let deadline = system.kernel.clock.live_system_time().unwrap() + 10_000_000;
    system.kernel.scheduler.threads[0].poll_until = deadline;
    for stop in [
        system.run_for(Duration::from_millis(2), 100),
        system.run_slice(100),
    ] {
        assert!(matches!(stop, Stop::StepLimit), "{stop:?}");
    }
    assert_eq!(system.retired_instructions, 0);
    assert_eq!(system.kernel.scheduler.threads[0].poll_until, deadline);
}
