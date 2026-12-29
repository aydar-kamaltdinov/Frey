// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

#[test]
fn repeated_device_calls_never_arm_a_wait() {
    let system = crate::system::audit_deep::empty_system();
    let fast = FastCalls::new(&system);
    let mut observer = Observer::default();
    let mut state = ThreadState::default();
    let mut memory = system.memory.view();
    for _ in 0..128 {
        state.gpr[3] = 0xa000_1000;
        let exit = crate::system::fast_calls::run(
            crate::system::fast_calls::FastCall::AudioSpeakerConfig,
            0,
            &mut state,
            &mut memory,
            &fast,
        )
        .unwrap()
        .unwrap();
        assert!(matches!(
            observer.call(exit, 0, &state, &memory, &fast),
            CallAnswer::Continue
        ));
        assert!(!observer.observing() && observer.pending.is_none());
    }
}
