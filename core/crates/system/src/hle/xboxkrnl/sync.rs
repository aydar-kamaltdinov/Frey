// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Waits, events, semaphores and mutants of xboxkrnl.exe (see `kernel::objects` and
//! `kernel::scheduler`). Ke* functions take object pointers, Nt* functions take handles.
//! Signatures: NT (DDK); KeWaitForSingleObject, KeSetEvent, KeDelayExecutionThread also in
//! xkelib. Named events use Xbox OBJECT_ATTRIBUTES and counted ANSI names.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::objects::{
    self, ObjectType, EVENT_SIZE, MUTANT_SIZE, SEMAPHORE_LIMIT, SEMAPHORE_SIZE,
};
use crate::kernel::scheduler::{self, Wait, WaitKind};

/// KeWaitForMultipleObjects / NtWaitForMultipleObjectsEx wait type
pub(crate) const WAIT_ALL: u32 = 0;
/// Most objects one wait may name (MAXIMUM_WAIT_OBJECTS)
pub(crate) const MAXIMUM_WAIT_OBJECTS: u32 = 64;

/// Starts a wait with an NT timeout (PLARGE_INTEGER, 0 for none): completes at once when
/// possible, else parks the thread.
pub(super) fn wait(
    call: &mut Call,
    objects: Vec<u32>,
    kind: WaitKind,
    timeout: u32,
) -> Result<Outcome, Failure> {
    // One fresh sample for both conversion and evaluation. The cached
    // scheduler clock can predate an entire guest quantum.
    let now = call.kernel.clock.deadline_time();
    let deadline = scheduler::deadline(call.memory, timeout, now)?;
    wait_until(call, objects, kind, deadline, now)
}

/// Starts a wait that ends by `deadline` (system time; None: never)
pub(crate) fn wait_until(
    call: &mut Call,
    objects: Vec<u32>,
    kind: WaitKind,
    deadline: Option<u64>,
    now: u64,
) -> Result<Outcome, Failure> {
    let thread = call.current_thread();
    let wait = Wait {
        objects,
        kind,
        deadline,
    };
    if wait.objects.contains(&0) {
        return Err(Failure::Unsupported(format!(
            "wait on a null object: {:08X?}",
            wait.objects
        )));
    }
    match call
        .kernel
        .scheduler
        .evaluate_marking(call.memory, &wait, thread, now)?
    {
        Some(result) => Ok(Outcome::Return(result as u64)),
        None => Ok(Outcome::Wait(wait)),
    }
}

pub(crate) fn read_list(call: &mut Call, pointer: u32, count: u32) -> Result<Vec<u32>, Failure> {
    if count == 0 || count > MAXIMUM_WAIT_OBJECTS {
        return Err(Failure::Unsupported(format!("wait on {count} objects")));
    }
    (0..count)
        .map(|index| Ok(call.memory.read_u32(pointer + 4 * index)?))
        .collect()
}

fn wait_kind(raw: u32) -> WaitKind {
    if raw == WAIT_ALL {
        WaitKind::All
    } else {
        WaitKind::Any
    }
}

/// The object a handle names, or None
pub(crate) fn object(call: &mut Call, handle: u32) -> Option<u32> {
    call.thread_of_handle(handle)
}

// Waits

/// KeWaitForSingleObject(object, reason, mode, alertable, PLARGE_INTEGER timeout)
pub fn ke_wait_for_single_object(call: &mut Call) -> Result<Outcome, Failure> {
    if let Some(outcome) = deliver_apc(call, call.argument_u32(3))? {
        return Ok(outcome);
    }
    let object = call.argument_u32(0);
    let timeout = call.argument_u32(4);
    wait(call, vec![object], WaitKind::Any, timeout)
}

/// KeWaitForMultipleObjects(count, objects[], type, reason, mode, alertable, timeout, blocks)
pub fn ke_wait_for_multiple_objects(call: &mut Call) -> Result<Outcome, Failure> {
    if let Some(outcome) = deliver_apc(call, call.argument_u32(5))? {
        return Ok(outcome);
    }
    let count = call.argument_u32(0);
    let list = call.argument_u32(1);
    let kind = wait_kind(call.argument_u32(2));
    let timeout = call.argument_u32(6);
    let objects = read_list(call, list, count)?;
    wait(call, objects, kind, timeout)
}

/// NtWaitForSingleObjectEx(handle, mode, alertable, timeout)
pub fn nt_wait_for_single_object_ex(call: &mut Call) -> Result<Outcome, Failure> {
    if let Some(outcome) = deliver_apc(call, call.argument_u32(2))? {
        call.kernel.scheduler.sync_stats.nt[5] += 1;
        return Ok(outcome);
    }
    let handle = call.argument_u32(0);
    let timeout = call.argument_u32(3);
    let Some(object) = object(call, handle) else {
        call.kernel.scheduler.sync_stats.nt[4] += 1;
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let value = (timeout != 0)
        .then(|| call.memory.read_u64(timeout))
        .transpose()?;
    let now = call.kernel.clock.deadline_time();
    let deadline = value.map(|v| scheduler::deadline_value(v as i64, now));
    let outcome = wait_until(call, vec![object], WaitKind::Any, deadline, now)?;
    let stats = &mut call.kernel.scheduler.sync_stats;
    match &outcome {
        Outcome::Return(result) => stats.immediate(
            *result,
            value == Some(0),
            call.state.lr as u32,
            handle,
            None,
        ),
        Outcome::Wait(_) => stats.nt[3] += 1,
        _ => unreachable!(),
    }
    Ok(outcome)
}

/// NtWaitForMultipleObjectsEx(count, handles[], type, mode, alertable, timeout)
pub fn nt_wait_for_multiple_objects_ex(call: &mut Call) -> Result<Outcome, Failure> {
    if let Some(outcome) = deliver_apc(call, call.argument_u32(4))? {
        return Ok(outcome);
    }
    let count = call.argument_u32(0);
    let list = call.argument_u32(1);
    let kind = wait_kind(call.argument_u32(2));
    let timeout = call.argument_u32(5);
    let mut objects = Vec::new();
    for handle in read_list(call, list, count)? {
        match object(call, handle) {
            Some(object) => objects.push(object),
            None => return Ok(Outcome::Return(status::INVALID_HANDLE as u64)),
        }
    }
    wait(call, objects, kind, timeout)
}

/// NtSignalAndWaitForSingleObjectEx(signal handle, wait handle, mode, alertable, timeout):
/// signals an event (set), semaphore (release 1) or mutant (release), then waits
pub fn nt_signal_and_wait_for_single_object_ex(call: &mut Call) -> Result<Outcome, Failure> {
    let (signal_handle, wait_handle) = (call.argument_u32(0), call.argument_u32(1));
    let timeout = call.argument_u32(4);
    let (Some(signal), Some(waited)) = (object(call, signal_handle), object(call, wait_handle))
    else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    match objects::object_type(call.memory, signal)? {
        ObjectType::NotificationEvent | ObjectType::SynchronizationEvent => {
            set_event_state(call, signal, 1)?;
        }
        ObjectType::Semaphore => {
            if release_semaphore(call, signal, 1)?.is_none() {
                return Ok(Outcome::Return(status::SEMAPHORE_LIMIT_EXCEEDED as u64));
            }
        }
        ObjectType::Mutant => {
            if release_mutant(call, signal, false)?.is_none() {
                return Ok(Outcome::Return(status::MUTANT_NOT_OWNED as u64));
            }
        }
        other => return Err(Failure::Unsupported(format!("signalling a {other:?}"))),
    }
    if let Some(outcome) = deliver_apc(call, call.argument_u32(3))? {
        return Ok(outcome);
    }
    wait(call, vec![waited], WaitKind::Any, timeout)
}

/// KeDelayExecutionThread(mode, alertable, PLARGE_INTEGER interval)
pub fn ke_delay_execution_thread(call: &mut Call) -> Result<Outcome, Failure> {
    if let Some(outcome) = deliver_apc(call, call.argument_u32(1))? {
        call.kernel.scheduler.sync_stats.delay_apc += 1;
        return Ok(outcome);
    }
    let interval = call.argument_u32(2);
    let value = (interval != 0)
        .then(|| call.memory.read_u64(interval))
        .transpose()?
        .map(|v| v as i64);
    let now = call.kernel.clock.deadline_time();
    call.kernel.scheduler.sync_stats.delay(value, now);
    // Keep Frey's null-pointer compatibility case distinct in the report.
    let Some(value) = value.filter(|v| *v != 0) else {
        return Ok(Outcome::YieldZero);
    };
    static LOG_LONG_DELAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LOG_LONG_DELAYS.get_or_init(|| std::env::var_os("FREY_LOG_LONG_DELAYS").is_some())
        && (value < -500_000 || value > 0)
    {
        eprintln!(
            "long delay {value} ({:.1} ms relative) lr {:08X}",
            -(value as f64) / 10_000.0,
            call.state.lr as u32
        );
    }
    let deadline = scheduler::deadline_value(value, now);
    // A delay has no object to acquire or mark in Contended.
    if deadline <= now {
        return Ok(Outcome::Yield(status::SUCCESS as u64));
    }
    Ok(Outcome::Wait(Wait {
        objects: Vec::new(),
        kind: WaitKind::Delay,
        deadline: Some(deadline),
    }))
}

// Creating objects through handles

pub(crate) fn create(
    call: &mut Call,
    size: u32,
    kind: ObjectType,
    signal: i32,
) -> Result<(u32, u32), Failure> {
    let object = call.data.allocate(call.memory, size)?;
    objects::initialize(call.memory, object, kind, signal)?;
    let handle = call.kernel.handles.insert(object);
    Ok((object, handle))
}

// xkelib exttypes.h (OBJECT_ATTRIBUTES) and _kernelext.h (OBJ_*).
const OBJECT_NAME: u32 = 4;
const ATTRIBUTES: u32 = 8;
const OBJ_CASE_INSENSITIVE: u32 = 0x40;
const OBJ_OPENIF: u32 = 0x80;

struct ObjectName {
    root: u32,
    name: Vec<u8>,
    flags: u32,
}

impl ObjectName {
    fn read(call: &mut Call, attributes: u32) -> Result<Option<Self>, Failure> {
        if attributes == 0 {
            return Ok(None);
        }
        let string = call.memory.read_u32(attributes.wrapping_add(OBJECT_NAME))?;
        if string == 0 || call.memory.read_u16(string)? == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            root: call.memory.read_u32(attributes)?,
            name: super::strings::read_ansi(call, string)?,
            flags: call.memory.read_u32(attributes.wrapping_add(ATTRIBUTES))?,
        }))
    }

    fn event(&self, call: &Call) -> Option<u32> {
        call.kernel
            .named_events
            .iter()
            .find_map(|(&object, (root, name))| {
                let matches = if self.flags & OBJ_CASE_INSENSITIVE != 0 {
                    name.eq_ignore_ascii_case(&self.name)
                } else {
                    name == &self.name
                };
                (*root == self.root && matches).then_some(object)
            })
    }
}

/// ObOpenObjectByName(attributes, type, parse context, handle*). Opening
/// never creates an object. HostLoader passes ExEventObjectType in r4.
pub fn ob_open_object_by_name(call: &mut Call) -> Result<Outcome, Failure> {
    let attributes = call.argument_u32(0);
    let requested = call.argument_u32(1);
    let out = call.argument_u32(3);
    let Some(name) = ObjectName::read(call, attributes)? else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    };
    let Some(event) = name.event(call) else {
        return Ok(Outcome::Return(status::OBJECT_NAME_NOT_FOUND.into()));
    };
    if requested != 0
        && !call
            .image
            .variables
            .iter()
            .chain(&call.kernel.modules.variables)
            .any(|(import, address)| {
                *address == requested && import.name == Some("ExEventObjectType")
            })
    {
        return Ok(Outcome::Return(status::OBJECT_TYPE_MISMATCH.into()));
    }
    let handle = call.kernel.handles.insert(event);
    call.memory.write_u32(out, handle)?;
    Ok(Outcome::Return(status::SUCCESS.into()))
}

/// NtCreateEvent(PHANDLE, attributes, EVENT_TYPE (0 notification, 1 synchronization), state)
pub fn nt_create_event(call: &mut Call) -> Result<Outcome, Failure> {
    let handle_out = call.argument_u32(0);
    let attributes = call.argument_u32(1);
    let name = ObjectName::read(call, attributes)?;
    if let Some(name) = &name {
        if let Some(event) = name.event(call) {
            if name.flags & OBJ_OPENIF == 0 {
                return Ok(Outcome::Return(status::OBJECT_NAME_COLLISION.into()));
            }
            let handle = call.kernel.handles.insert(event);
            call.memory.write_u32(handle_out, handle)?;
            return Ok(Outcome::Return(status::OBJECT_NAME_EXISTS.into()));
        }
    }
    let kind = if call.argument_u32(2) == 0 {
        ObjectType::NotificationEvent
    } else {
        ObjectType::SynchronizationEvent
    };
    let initial = (call.argument_u32(3) != 0) as i32;
    let (event, handle) = create(call, EVENT_SIZE, kind, initial)?;
    if let Some(name) = name {
        call.kernel
            .named_events
            .insert(event, (name.root, name.name));
    }
    call.memory.write_u32(handle_out, handle)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtCreateSemaphore(PHANDLE, attributes, initial count, maximum count)
pub fn nt_create_semaphore(call: &mut Call) -> Result<Outcome, Failure> {
    let handle_out = call.argument_u32(0);
    let initial = call.argument_u32(2) as i32;
    let maximum = call.argument_u32(3) as i32;
    if initial < 0 || maximum <= 0 || initial > maximum {
        return Ok(Outcome::Return(status::INVALID_PARAMETER as u64));
    }
    let (object, handle) = create(call, SEMAPHORE_SIZE, ObjectType::Semaphore, initial)?;
    call.memory
        .write_u32(object + SEMAPHORE_LIMIT, maximum as u32)?;
    call.memory.write_u32(handle_out, handle)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtCreateMutant(PHANDLE, attributes, initial owner)
pub fn nt_create_mutant(call: &mut Call) -> Result<Outcome, Failure> {
    let handle_out = call.argument_u32(0);
    let owned = call.argument_u32(2) != 0;
    let object = call.data.allocate(call.memory, MUTANT_SIZE)?;
    objects::initialize(call.memory, object, ObjectType::Mutant, 1)?;
    if owned {
        let thread = call.current_thread();
        call.kernel
            .scheduler
            .contended
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .acquire(call.memory, object, thread)?;
    }
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(handle_out, handle)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

// Events

/// Sets `event` to `state`; returns the previous state.
fn set_event_state(call: &mut Call, event: u32, state: i32) -> Result<i32, Failure> {
    let _held = call
        .kernel
        .scheduler
        .contended
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let previous = objects::signal_state(call.memory, event)?;
    objects::set_signal_state(call.memory, event, state)?;
    Ok(previous)
}

/// KeSetEvent(PKEVENT, increment, wait) → previous state
pub fn ke_set_event(call: &mut Call) -> Result<Outcome, Failure> {
    let event = call.argument_u32(0);
    Ok(Outcome::Return(set_event_state(call, event, 1)? as u64))
}

/// KeResetEvent(PKEVENT) → previous state
pub fn ke_reset_event(call: &mut Call) -> Result<Outcome, Failure> {
    let event = call.argument_u32(0);
    Ok(Outcome::Return(set_event_state(call, event, 0)? as u64))
}

fn nt_event(
    call: &mut Call,
    state: i32,
    previous_argument: Option<usize>,
) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let Some(event) = object(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let previous = set_event_state(call, event, state)?;
    if let Some(index) = previous_argument {
        let out = call.argument_u32(index);
        if out != 0 {
            call.memory.write_u32(out, previous as u32)?;
        }
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtSetEvent(handle, PLONG previous)
pub fn nt_set_event(call: &mut Call) -> Result<Outcome, Failure> {
    nt_event(call, 1, Some(1))
}

/// The event `handle` set, its previous state not asked for: STATUS_SUCCESS or
/// STATUS_INVALID_HANDLE
pub fn set_event(call: &mut Call) -> Result<Outcome, Failure> {
    nt_event(call, 1, None)
}

/// NtClearEvent(handle)
pub fn nt_clear_event(call: &mut Call) -> Result<Outcome, Failure> {
    nt_event(call, 0, None)
}

/// NtPulseEvent(handle, PLONG previous) (NT's ZwPulseEvent): the event is set, the waits it
/// satisfies complete now, and it is reset; the previous state goes to `previous`
pub fn nt_pulse_event(call: &mut Call) -> Result<Outcome, Failure> {
    let (handle, out) = (call.argument_u32(0), call.argument_u32(1));
    let Some(event) = object(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let previous = set_event_state(call, event, 1)?;
    let now = call.kernel.clock.deadline_time();
    call.kernel.scheduler.wake(call.memory, now)?;
    set_event_state(call, event, 0)?;
    if out != 0 {
        call.memory.write_u32(out, previous as u32)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

// Exclusive ERWLOCK operations (xkelib kernelext.h, exports 17 and 7).
// Halo 4 passes the same opaque storage to initialize, acquire and release.
// Use a synchronization event as a single permit: a successful wait consumes
// it, even when the scheduler completes the wait later. This private layout
// only covers exclusive access. Shared acquisition would need a reader count.
pub fn ex_initialize_read_write_lock(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    objects::initialize(call.memory, lock, ObjectType::SynchronizationEvent, 1)?;
    Ok(Outcome::Return(0))
}

pub fn ex_acquire_read_write_lock_exclusive(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    wait_until(
        call,
        vec![lock],
        WaitKind::Any,
        None,
        call.kernel.clock.system_time(),
    )
}

pub fn ex_release_read_write_lock(call: &mut Call) -> Result<Outcome, Failure> {
    let lock = call.argument_u32(0);
    let dispatcher = call
        .kernel
        .scheduler
        .contended
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    objects::set_signal_state(call.memory, lock, 1)?;
    // Let a parked waiter consume the permit before this thread can reacquire.
    Ok(if dispatcher.waiters.contains(&lock) {
        Outcome::Yield(0)
    } else {
        Outcome::Return(0)
    })
}

// Semaphores

/// Adds `count` to a semaphore; the previous count, or None if `count <= 0` or past its limit.
fn release_semaphore(call: &mut Call, semaphore: u32, count: i32) -> Result<Option<i32>, Failure> {
    if count <= 0 {
        return Ok(None);
    }
    let _held = call
        .kernel
        .scheduler
        .contended
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let previous = objects::signal_state(call.memory, semaphore)?;
    let limit = call.memory.read_u32(semaphore + SEMAPHORE_LIMIT)? as i32;
    let Some(next) = previous.checked_add(count) else {
        return Ok(None);
    };
    if next > limit {
        return Ok(None);
    }
    objects::set_signal_state(call.memory, semaphore, next)?;
    Ok(Some(previous))
}

/// KeInitializeSemaphore(PKSEMAPHORE, count, limit)
pub fn ke_initialize_semaphore(call: &mut Call) -> Result<Outcome, Failure> {
    let semaphore = call.argument_u32(0);
    let count = call.argument_u32(1) as i32;
    let limit = call.argument_u32(2);
    objects::initialize(call.memory, semaphore, ObjectType::Semaphore, count)?;
    call.memory.write_u32(semaphore + SEMAPHORE_LIMIT, limit)?;
    Ok(Outcome::Return(0))
}

/// KeReleaseSemaphore(PKSEMAPHORE, increment, adjustment, wait) → previous count
pub fn ke_release_semaphore(call: &mut Call) -> Result<Outcome, Failure> {
    let semaphore = call.argument_u32(0);
    let adjustment = call.argument_u32(2) as i32;
    match release_semaphore(call, semaphore, adjustment)? {
        Some(previous) => Ok(Outcome::Return(previous as u64)),
        None => Err(Failure::Unsupported(
            "KeReleaseSemaphore past the limit".into(),
        )),
    }
}

/// NtReleaseSemaphore(handle, count, PLONG previous)
pub fn nt_release_semaphore(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let count = call.argument_u32(1) as i32;
    let previous_out = call.argument_u32(2);
    let Some(semaphore) = object(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let Some(previous) = release_semaphore(call, semaphore, count)? else {
        return Ok(Outcome::Return(status::SEMAPHORE_LIMIT_EXCEEDED as u64));
    };
    if previous_out != 0 {
        call.memory.write_u32(previous_out, previous as u32)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

// Mutants

/// Releases one level of ownership; the previous signal state, or None when not the owner.
fn release_mutant(call: &mut Call, mutant: u32, abandon: bool) -> Result<Option<i32>, Failure> {
    let thread = call.current_thread();
    let mut dispatcher = call
        .kernel
        .scheduler
        .contended
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    Ok(dispatcher.release_mutant(call.memory, mutant, thread, abandon)?)
}

/// NtReleaseMutant(handle, PLONG previous)
pub fn nt_release_mutant(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let previous_out = call.argument_u32(1);
    let Some(mutant) = object(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    if objects::object_type(call.memory, mutant)? != ObjectType::Mutant {
        return Ok(Outcome::Return(status::OBJECT_TYPE_MISMATCH as u64));
    }
    let Some(previous) = release_mutant(call, mutant, false)? else {
        return Ok(Outcome::Return(status::MUTANT_NOT_OWNED as u64));
    };
    if previous_out != 0 {
        call.memory.write_u32(previous_out, previous as u32)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// KeReleaseMutant(PKMUTANT, increment, abandoned, wait) → previous state
pub fn ke_release_mutant(call: &mut Call) -> Result<Outcome, Failure> {
    let mutant = call.argument_u32(0);
    match release_mutant(call, mutant, call.argument_u32(2) != 0)? {
        Some(previous) => Ok(Outcome::Return(previous as u64)),
        None => Err(Failure::Unsupported(
            "KeReleaseMutant by a thread that does not own it".into(),
        )),
    }
}

// Handles

/// NtClose(handle)
pub fn nt_close(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let object = call.kernel.handles.object(handle);
    let closed = {
        let contended = call.kernel.scheduler.contended.clone();
        let _held = contended.lock().unwrap_or_else(|p| p.into_inner());
        call.kernel.handles.close(handle)
    };
    if !closed {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    }
    if let Some(object) = object.filter(|&o| !call.kernel.handles.has_object(o)) {
        call.kernel.named_events.remove(&object);
        call.kernel.scheduler.ports.close(object);
        call.kernel.notifications.remove_listener(object);
        call.kernel.files.open.remove(&object);
        call.kernel.thread_objects.last_handle_closed(object);
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// ObReferenceObjectByHandle(handle, object type, PVOID* object)
pub fn ob_reference_object_by_handle(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let out = call.argument_u32(2);
    let Some(object) = object(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let kernel = &mut call.kernel;
    let object = kernel.thread_objects.expose(
        call.memory,
        call.data,
        &mut kernel.handles,
        object,
        kernel.title_process,
    )?;
    call.memory.write_u32(out, object)?;
    kernel.thread_objects.reference(object);
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// ObDereferenceObject(object): thread pointers pin the object independently of handles.
pub fn ob_dereference_object(call: &mut Call) -> Result<Outcome, Failure> {
    let object = call.argument_u32(0);
    call.kernel
        .thread_objects
        .dereference(&call.kernel.handles, object);
    Ok(Outcome::Return(0))
}

/// NtDuplicateObject(handle, PHANDLE new, options)
pub fn nt_duplicate_object(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let out = call.argument_u32(1);
    let Some(object) = object(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let duplicate = call.kernel.handles.insert(object);
    call.memory.write_u32(out, duplicate)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// The APC trampoline: saves LR, allocates a 96-byte (0x60) PowerPC ABI frame so the callee's
/// parameter home area (0x14..0x54(r1)) cannot overwrite the saved LR at old_r1 - 8, calls
/// the routine in r6 with r3-r5, and returns STATUS_USER_APC (0xC0) to the wait's caller.
const APC_STUB: [u32; 10] = [
    0x7C08_02A6, // mflr r0
    0x9001_FFF8, // stw r0,-8(r1)
    0x9421_FFA0, // stwu r1,-96(r1)
    0x7CC9_03A6, // mtctr r6
    0x4E80_0421, // bctrl
    0x3821_0060, // addi r1,r1,96
    0x8001_FFF8, // lwz r0,-8(r1)
    0x7C08_03A6, // mtlr r0
    0x3860_00C0, // li r3,0xC0
    0x4E80_0020, // blr
];

/// Writes kernel-made guest code (a trampoline) into code memory; returns its address
pub(crate) fn guest_stub(call: &mut Call, words: &[u32], name: &str) -> Result<u32, Failure> {
    let stub = call
        .data
        .allocate_code(call.memory, 4 * words.len() as u32)?;
    for (index, word) in words.iter().enumerate() {
        call.memory.write_u32(stub + 4 * index as u32, *word)?;
    }
    call.kernel
        .log
        .push(format!("{name} trampoline at {stub:08X}"));
    Ok(stub)
}

/// An alertable wait with a user APC queued for its thread runs that APC instead of waiting
/// and returns STATUS_USER_APC (NT); one APC a wait (the caller waits again)
pub fn deliver_apc(call: &mut Call, alertable: u32) -> Result<Option<Outcome>, Failure> {
    if alertable == 0 {
        return Ok(None);
    }
    let thread = call.current_thread();
    let Some([routine, context, io_status]) = call
        .kernel
        .user_apcs
        .get_mut(&thread)
        .and_then(|queue| queue.pop_front())
    else {
        return Ok(None);
    };
    if call.kernel.apc_stub == 0 {
        call.kernel.apc_stub = guest_stub(call, &APC_STUB, "APC")?;
    }
    Ok(Some(Outcome::TailCall {
        target: call.kernel.apc_stub,
        arguments: vec![context as u64, io_status as u64, 0, routine as u64],
    }))
}

/// ObOpenObjectByPointer(object, PHANDLE): a new handle to an object the caller holds
pub fn ob_open_object_by_pointer(call: &mut Call) -> Result<Outcome, Failure> {
    let object = call.argument_u32(0);
    let out = call.argument_u32(1);
    let handle = call.kernel.handles.insert(object);
    call.memory.write_u32(out, handle)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}
