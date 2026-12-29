// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! NT completion ports. The guest KQUEUE layout follows xkelib kePrivateStructs.h.
//! NtRemoveIoCompletion returns the wait status separately from the I/O result.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use super::sync;
use crate::kernel::{
    graphics::PROCESSORS,
    io_completion::{Outputs, Packet},
    objects::{self, ObjectType},
    scheduler::WaitKind,
};

const QUEUE_SIZE: u32 = 40;
const ENTRY_LIST: u32 = 16;
const MAXIMUM_COUNT: u32 = 28;
const THREAD_LIST: u32 = 32;

pub(super) fn port(call: &Call, handle: u32) -> Option<u32> {
    let object = call.kernel.handles.object(handle)?;
    call.kernel
        .scheduler
        .ports
        .contains(object)
        .then_some(object)
}

/// NtCreateIoCompletion(out, access, attributes, concurrency)
pub fn create(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    if out == 0 {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    }
    let limit = match call.argument_u32(3) {
        0 => u32::from(PROCESSORS),
        n => n,
    };
    let (object, handle) = sync::create(call, QUEUE_SIZE, ObjectType::Queue, 0)?;
    for head in [object + ENTRY_LIST, object + THREAD_LIST] {
        call.memory.write_u32(head, head)?;
        call.memory.write_u32(head + 4, head)?;
    }
    call.memory.write_u32(object + MAXIMUM_COUNT, limit)?;
    call.kernel.scheduler.ports.create(object, limit);
    call.memory.write_u32(out, handle)?;
    Ok(Outcome::Return(status::SUCCESS.into()))
}

/// NtRemoveIoCompletion(handle, key, context, io_status, timeout)
pub fn remove(call: &mut Call) -> Result<Outcome, Failure> {
    let Some(object) = port(call, call.argument_u32(0)) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE.into()));
    };
    let out = Outputs {
        key: call.argument_u32(1),
        context: call.argument_u32(2),
        io_status: call.argument_u32(3),
    };
    if out.io_status == 0 {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    }
    let thread = call.current_thread();
    call.kernel.scheduler.ports.release(thread);
    sync::wait(
        call,
        vec![object],
        WaitKind::IoCompletion(out),
        call.argument_u32(4),
    )
}

/// NtSetIoCompletion(handle, key, context, status, information)
pub fn set(call: &mut Call) -> Result<Outcome, Failure> {
    let Some(object) = port(call, call.argument_u32(0)) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE.into()));
    };
    let packet = Packet {
        key: call.argument_u32(1),
        context: call.argument_u32(2),
        status: call.argument_u32(3),
        information: call.argument_u32(4),
    };
    call.kernel
        .scheduler
        .ports
        .post(call.memory, object, packet)?;
    Ok(Outcome::Return(status::SUCCESS.into()))
}

/// NtQueryIoCompletion(handle, IoCompletionBasicInformation, out, length, returned)
pub fn query(call: &mut Call) -> Result<Outcome, Failure> {
    let Some(object) = port(call, call.argument_u32(0)) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE.into()));
    };
    if call.argument_u32(1) != 0 {
        return Ok(Outcome::Return(status::INVALID_INFO_CLASS.into()));
    }
    if call.argument_u32(3) != 4 {
        return Ok(Outcome::Return(status::INFO_LENGTH_MISMATCH.into()));
    }
    let depth = objects::signal_state(call.memory, object)?;
    call.memory.write_u32(call.argument_u32(2), depth as u32)?;
    let returned = call.argument_u32(4);
    if returned != 0 {
        call.memory.write_u32(returned, 4)?;
    }
    Ok(Outcome::Return(status::SUCCESS.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::xboxkrnl::files;
    use crate::{hle, kernel::scheduler::Wait, memory::GuestMemory};
    use frey_cpu::state::ThreadState;

    const OUT: u32 = 0x4000_0000;
    const KEY: u32 = OUT + 4;
    const CONTEXT: u32 = OUT + 8;
    const STATUS: u32 = OUT + 12;
    const POLL: u32 = OUT + 24;

    fn arguments(call: &mut Call, args: &[u32]) {
        call.state.gpr[3..11].fill(0);
        for (reg, arg) in call.state.gpr[3..].iter_mut().zip(args) {
            *reg = u64::from(*arg);
        }
    }

    fn invoke(call: &mut Call, name: &str, args: &[u32]) -> Outcome {
        arguments(call, args);
        hle::find("xboxkrnl.exe", name).unwrap()(call).unwrap()
    }

    fn expect(call: &mut Call, name: &str, args: &[u32], code: u32) {
        assert!(
            matches!(invoke(call, name, args), Outcome::Return(value) if value == u64::from(code)),
            "{name}"
        );
    }

    fn with_port(run: impl FnOnce(&mut Call, u32)) {
        let mut memory = GuestMemory::new();
        memory.map(OUT, 4096).unwrap();
        let mut call = Call {
            memory: &mut memory,
            state: &mut ThreadState::default(),
            data: &mut Default::default(),
            kernel: &mut Default::default(),
            image: &Default::default(),
        };
        expect(
            &mut call,
            "NtCreateIoCompletion",
            &[OUT, 0x1F0003, 0, 1],
            status::SUCCESS,
        );
        let handle = call.memory.read_u32(OUT).unwrap();
        run(&mut call, handle);
    }

    fn wait(call: &mut Call, handle: u32) -> Wait {
        let Outcome::Wait(wait) = invoke(
            call,
            "NtRemoveIoCompletion",
            &[handle, KEY, CONTEXT, STATUS, 0],
        ) else {
            panic!("expected a parked worker")
        };
        wait
    }

    #[test]
    fn fifo_separates_request_errors_from_wait_results() {
        with_port(|call, h| {
            let poll = [h, KEY, CONTEXT, STATUS, POLL];
            expect(call, "NtRemoveIoCompletion", &poll, status::TIMEOUT);
            for key in [7, 8] {
                expect(
                    call,
                    "NtSetIoCompletion",
                    &[h, key, 9, status::IO_DEVICE_ERROR, 23],
                    0,
                );
            }
            expect(call, "NtQueryIoCompletion", &[h, 0, KEY, 4, CONTEXT], 0);
            assert_eq!(call.memory.read_u32(KEY).unwrap(), 2);
            assert_eq!(call.memory.read_u32(CONTEXT).unwrap(), 4);
            for key in [7, 8] {
                expect(call, "NtRemoveIoCompletion", &poll, 0);
                assert_eq!(call.memory.read_u32(KEY).unwrap(), key);
                assert_eq!(call.memory.read_u32(CONTEXT).unwrap(), 9);
                assert_eq!(
                    call.memory.read_u32(STATUS).unwrap(),
                    status::IO_DEVICE_ERROR
                );
                assert_eq!(call.memory.read_u32(STATUS + 4).unwrap(), 23);
            }
            expect(call, "NtRemoveIoCompletion", &poll, status::TIMEOUT);
        });
    }

    #[test]
    fn concurrency_slot_and_duplicate_handle_lifetime() {
        with_port(|call, h| {
            let object = port(call, h).unwrap();
            let duplicate = call.kernel.handles.insert(object);
            let request = wait(call, h);
            expect(call, "NtClose", &[h], 0);
            expect(
                call,
                "NtSetIoCompletion",
                &[h, 0, 0, 0, 0],
                status::INVALID_HANDLE,
            );
            for i in [1, 2] {
                expect(call, "NtSetIoCompletion", &[duplicate, i, 0, 0, 0], 0);
            }
            let scheduler = &mut call.kernel.scheduler;
            assert_eq!(
                scheduler
                    .evaluate_marking(call.memory, &request, 1, 0)
                    .unwrap(),
                Some(0)
            );
            assert_eq!(
                scheduler
                    .evaluate_marking(call.memory, &request, 2, 0)
                    .unwrap(),
                None
            );
            assert!(scheduler.ports.release(1));
            assert_eq!(
                scheduler
                    .evaluate_marking(call.memory, &request, 2, 0)
                    .unwrap(),
                Some(0)
            );
            assert_eq!(call.memory.read_u32(KEY).unwrap(), 2);
            expect(call, "NtClose", &[duplicate], 0);
            assert_eq!(
                call.kernel
                    .scheduler
                    .evaluate_marking(call.memory, &request, 1, 0)
                    .unwrap(),
                Some(status::INVALID_HANDLE)
            );
        });
    }

    /// A handle of an asynchronous file that holds `bytes`
    fn asynchronous_file(call: &mut Call, bytes: &[u8]) -> u32 {
        use crate::kernel::{
            content::ContentVolume,
            files::{Node, OpenFile},
        };
        let volume = std::sync::Arc::new(ContentVolume::default());
        let file = volume.create("test", false);
        file.write_at(0, bytes).unwrap();
        let object = OUT + 256;
        call.kernel.files.open.insert(
            object,
            OpenFile {
                volume,
                content: None,
                writable: Some(file.clone()),
                path: "test".into(),
                node: Node::File(file),
                position: 0,
                asynchronous: true,
                completion: None,
                enumeration: 0,
                enumeration_mask: None,
                enumeration_entries: None,
                enumeration_returned: 0,
            },
        );
        call.kernel.handles.insert(object)
    }

    #[test]
    fn file_apc_is_published_only_when_the_worker_finishes_the_read() {
        with_port(|call, _| {
            let handle = asynchronous_file(call, b"abcd");
            let (data, pcr, thread) = (OUT + 128, OUT + 512, OUT + 1024);
            call.state.gpr[13] = pcr.into();
            call.memory
                .write_u32(pcr + crate::kernel::layout::pcr::CURRENT_THREAD, thread)
                .unwrap();
            arguments(call, &[handle, 0, 11, 22, STATUS, data, 8, 0]);
            let read = files::prepare_read_file(call, files::FileBuffer::Buffer(data))
                .unwrap()
                .unwrap();
            assert!(call.kernel.user_apcs.is_empty());
            assert!(read.notify.needed()); // No event or port, only an APC.
            files::execute_prepared_read(&read, &mut call.memory.view()).unwrap();
            assert_eq!(
                call.memory.read_u32(data).unwrap(),
                u32::from_be_bytes(*b"abcd")
            );
            assert_eq!(call.memory.read_u64(STATUS).unwrap(), 4);
            assert!(call.kernel.user_apcs.is_empty());
            let result = files::finish_prepared_read(&read, call.memory, call.kernel).unwrap();
            assert!(matches!(result, Outcome::Return(code) if code == status::PENDING as u64));
            assert_eq!(call.kernel.user_apcs[&thread], [[11, 22, STATUS]]);

            expect(
                call,
                "NtWriteFile",
                &[handle, 0, 33, 44, STATUS, data, 2, 0],
                0,
            );
            assert_eq!(call.memory.read_u64(STATUS).unwrap(), 2);
            assert_eq!(
                call.kernel.user_apcs[&thread],
                [[11, 22, STATUS], [33, 44, STATUS]]
            );
        });
    }

    #[test]
    fn file_apcs_are_not_queued_for_rejected_requests() {
        with_port(|call, _| {
            let handle = asynchronous_file(call, b"a");
            let data = OUT + 128;
            for name in ["NtReadFile", "NtWriteFile"] {
                expect(
                    call,
                    name,
                    &[0, 0, 11, 22, STATUS, data, 1, 0],
                    status::INVALID_HANDLE,
                );
            }
            let object = call.kernel.handles.object(handle).unwrap();
            let file = call.kernel.files.open.get_mut(&object).unwrap();
            file.writable = None;
            file.node = crate::kernel::files::Node::Directory;
            let args = [handle, 0, 11, 22, STATUS, data, 1, 0];
            expect(call, "NtReadFile", &args, status::INVALID_DEVICE_REQUEST);
            expect(call, "NtWriteFile", &args, status::MEDIA_WRITE_PROTECTED);
            assert!(call.kernel.user_apcs.is_empty());
        });
    }

    #[test]
    fn file_apcs_are_not_queued_on_a_guest_memory_fault() {
        with_port(|call, _| {
            let handle = asynchronous_file(call, b"a");
            let unmapped = OUT + 4096;
            arguments(call, &[handle, 0, 11, 22, STATUS, unmapped, 1, 0]);
            assert!(matches!(
                files::nt_write_file(call),
                Err(Failure::Memory(_))
            ));
            assert!(matches!(files::nt_read_file(call), Err(Failure::Memory(_))));
            assert!(call.kernel.user_apcs.is_empty());
        });
    }

    #[test]
    fn file_apcs_follow_the_same_completion_boundary_as_events() {
        with_port(|call, _| {
            let handle = asynchronous_file(call, b"");
            let data = OUT + 128;
            expect(call, "NtCreateEvent", &[OUT, 0, 0, 0], 0);
            let event = call.memory.read_u32(OUT).unwrap();
            let object = call.kernel.handles.object(event).unwrap();
            // EOF is returned during preparation. Only the status block is written.
            let read = [handle, event, 11, 22, STATUS, data, 1, 0];
            expect(call, "NtReadFile", &read, status::END_OF_FILE);
            assert_eq!(
                call.memory.read_u64(STATUS).unwrap(),
                u64::from(status::END_OF_FILE) << 32
            );
            assert_eq!(objects::signal_state(call.memory, object).unwrap(), 0);
            assert!(call.kernel.user_apcs.is_empty());

            // A write the storage rejected has completed, with zero bytes and an error.
            let offset = OUT + 64;
            call.memory.write_u64(offset, u64::MAX).unwrap();
            let write = [handle, event, 33, 44, STATUS, data, 1, offset];
            expect(call, "NtWriteFile", &write, status::IO_DEVICE_ERROR);
            assert_eq!(
                call.memory.read_u64(STATUS).unwrap(),
                u64::from(status::IO_DEVICE_ERROR) << 32
            );
            assert_eq!(objects::signal_state(call.memory, object).unwrap(), 1);
            let thread = call.current_thread();
            assert_eq!(call.kernel.user_apcs[&thread], [[33, 44, STATUS]]);
        });
    }

    #[test]
    fn cancelling_after_an_asynchronous_read_keeps_its_result() {
        with_port(|call, _| {
            let handle = asynchronous_file(call, b"abcd");
            let (io_status, data) = (OUT + 64, OUT + 128);
            expect(call, "NtCreateEvent", &[OUT, 0, 0, 0], 0);
            let event = call.memory.read_u32(OUT).unwrap();
            let read = [handle, event, 0, 0, io_status, data, 4, 0];
            expect(call, "NtReadFile", &read, status::PENDING);
            // The second register is a leftover of the caller, even when it is a valid address
            expect(call, "NtCancelIoFile", &[handle, io_status], 0);
            assert_eq!(call.memory.read_u64(io_status).unwrap(), 4);
            assert_eq!(
                call.memory.read_u32(data).unwrap(),
                u32::from_be_bytes(*b"abcd")
            );
            expect(call, "NtClose", &[handle], 0);
            expect(call, "NtCancelIoFile", &[handle, 1], status::INVALID_HANDLE);
        });
    }

    #[test]
    fn asynchronous_file_without_event_delivers_the_overlapped_context() {
        with_port(|call, h| {
            let handle = asynchronous_file(call, b"abcd");
            call.memory.write_u32(KEY, h).unwrap();
            call.memory.write_u32(CONTEXT, 99).unwrap();
            let bind = [handle, STATUS, KEY, 8, 30];
            expect(call, "NtSetInformationFile", &bind, 0);
            expect(
                call,
                "NtSetInformationFile",
                &bind,
                status::INVALID_PARAMETER,
            );
            let worker = call.current_thread();
            let request = wait(call, h);
            let data = OUT + 128;
            expect(
                call,
                "NtReadFile",
                &[handle, 0, 0, 0x1234, OUT + 64, data, 8, 0],
                status::PENDING,
            );
            assert_eq!(
                call.kernel
                    .scheduler
                    .evaluate_marking(call.memory, &request, worker, 0)
                    .unwrap(),
                Some(0)
            );
            assert_eq!(
                call.memory.read_u32(data).unwrap(),
                u32::from_be_bytes(*b"abcd")
            );
            assert_eq!(call.memory.read_u32(KEY).unwrap(), 99);
            assert_eq!(call.memory.read_u32(CONTEXT).unwrap(), 0x1234);
            assert_eq!(call.memory.read_u64(STATUS).unwrap(), 4);
            assert_eq!(call.memory.read_u64(OUT + 64).unwrap(), 4);

            expect(
                call,
                "NtWriteFile",
                &[handle, 0, 0, 0x5678, OUT + 64, data, 2, 0],
                0,
            );
            let poll = [h, KEY, CONTEXT, STATUS, POLL];
            expect(call, "NtRemoveIoCompletion", &poll, 0);
            assert_eq!(call.memory.read_u32(CONTEXT).unwrap(), 0x5678);
            assert_eq!(call.memory.read_u64(STATUS).unwrap(), 2);

            expect(call, "NtCreateEvent", &[OUT, 0, 0, 0], 0);
            let event = call.memory.read_u32(OUT).unwrap();
            expect(
                call,
                "NtWriteFile",
                &[handle, event | 1, 0, 0, OUT + 64, data, 1, 0],
                0,
            );
            let object = call.kernel.handles.object(event).unwrap();
            assert_eq!(objects::signal_state(call.memory, object).unwrap(), 1);
            expect(call, "NtRemoveIoCompletion", &poll, status::TIMEOUT);
        });
    }
}
