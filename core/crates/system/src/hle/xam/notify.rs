// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Notification functions of xam.xex (see `kernel::notifications`). Signatures inferred from
//! call sites: XamNotifyCreateListener(ULONGLONG areas, ...) → HANDLE
//! (NFS 825E30B8: r3 = 0x20, r4 = 0).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::kernel::notifications::Listener;
use crate::kernel::objects::{self, ObjectType, EVENT_SIZE};

/// XamNotifyCreateListener(areas, ...) → listener handle, 0 on failure
pub fn xam_notify_create_listener(call: &mut Call) -> Result<Outcome, Failure> {
    let areas = call.argument(0);
    let event = call.data.allocate(call.memory, EVENT_SIZE)?;
    objects::initialize(call.memory, event, ObjectType::NotificationEvent, 0)?;
    call.kernel.notifications.listeners.insert(
        event,
        Listener {
            areas,
            ..Listener::default()
        },
    );
    // Experiment (env FREY_NOTIFY_ON_LISTEN=1): the current state as events, for titles that
    // query devices and users only when told to
    if std::env::var("FREY_NOTIFY_ON_LISTEN").as_deref() == Ok("1") {
        use crate::kernel::notifications::{
            XN_SYS_INPUTDEVICESCHANGED, XN_SYS_PROFILE_SETTINGS, XN_SYS_SIGNINCHANGED,
        };
        let users = (0..4).filter(|&user| call.kernel.profiles.user(user).is_some());
        let mask = users.fold(0, |mask, user| mask | 1 << user);
        call.kernel
            .notifications
            .post(call.memory, XN_SYS_SIGNINCHANGED, mask)?;
        call.kernel
            .notifications
            .post(call.memory, XN_SYS_INPUTDEVICESCHANGED, 0)?;
        call.kernel
            .notifications
            .post(call.memory, XN_SYS_PROFILE_SETTINGS, mask)?;
    }
    let handle = call.kernel.handles.insert(event);
    Ok(Outcome::Return(handle as u64))
}

/// XNotifyGetNext(handle, match id, DWORD* id, ULONG_PTR* parameter) → BOOL
pub fn x_notify_get_next(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let wanted = call.argument_u32(1);
    let id_out = call.argument_u32(2);
    let parameter_out = call.argument_u32(3);
    let Some(event) = call.kernel.handles.object(handle) else {
        return Ok(Outcome::Return(0));
    };
    let Some(listener) = call.kernel.notifications.listeners.get_mut(&event) else {
        return Ok(Outcome::Return(0));
    };
    let position = listener
        .queue
        .iter()
        .position(|(id, _)| wanted == 0 || *id == wanted);
    let Some((id, parameter)) = position.and_then(|index| listener.queue.remove(index)) else {
        return Ok(Outcome::Return(0));
    };
    let empty = listener.queue.is_empty();
    if id_out != 0 {
        call.memory.write_u32(id_out, id)?;
    }
    if parameter_out != 0 {
        call.memory.write_u32(parameter_out, parameter)?;
    }
    if empty {
        objects::set_signal_state(call.memory, event, 0)?;
    }
    Ok(Outcome::Return(1))
}

/// XNotifyPositionUI(position): where system notifications appear; there is no system UI
/// here, so the position is accepted (no result)
pub fn x_notify_position_ui(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XNotifyPositionUI: accepted, no system notification UI");
    Ok(Outcome::Return(0))
}
