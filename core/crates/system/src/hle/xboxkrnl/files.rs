// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! File functions of xboxkrnl.exe over `kernel::files`. NT signatures (DDK) with the Xbox
//! OBJECT_ATTRIBUTES (`HANDLE RootDirectory, PANSI_STRING ObjectName, ULONG Attributes`); the
//! 9th argument of NtCreateFile is on the stack (NFS 8284DA24 `stw r11,0x54(r1)`).
//! LARGE_INTEGERs in guest structures are big-endian 64-bit values.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use super::{io_completion, strings};
use crate::kernel::files::{FileSystem, Node, OpenFile, Resolved};
use crate::kernel::io_completion::{Binding, Packet};

/// OBJECT_ATTRIBUTES
const ATTRIBUTES_ROOT: u32 = 0x0;
const ATTRIBUTES_NAME: u32 = 0x4;
/// IO_STATUS_BLOCK: status, information
const IO_STATUS: u32 = 0x0;
const IO_INFORMATION: u32 = 0x4;
/// IO_STATUS_BLOCK.Information after a successful open
const FILE_SUPERSEDED: u32 = 0;
const FILE_OPENED: u32 = 1;
const FILE_CREATED: u32 = 2;
const FILE_OVERWRITTEN: u32 = 3;
const FILE_SUPERSEDE: u32 = 0;
/// Create dispositions that create a missing file
const FILE_CREATE: u32 = 2;
const FILE_OPEN_IF: u32 = 3;
const FILE_OVERWRITE: u32 = 4;
const FILE_OVERWRITE_IF: u32 = 5;
/// Create options
const FILE_DIRECTORY_FILE: u32 = 0x1;
const FILE_NON_DIRECTORY_FILE: u32 = 0x40;
const FILE_SYNCHRONOUS_IO: u32 = 0x10 | 0x20;
/// File attributes
const FILE_ATTRIBUTE_READONLY: u32 = 0x01;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
/// Size of the guest object behind a file handle (its contents are not used)
const FILE_OBJECT_SIZE: u32 = 0x10;
/// Information classes (NT FILE_INFORMATION_CLASS)
const FILE_BASIC_INFORMATION: u32 = 4;
const FILE_STANDARD_INFORMATION: u32 = 5;
const FILE_INTERNAL_INFORMATION: u32 = 6;
const FILE_POSITION_INFORMATION: u32 = 14;
const FILE_END_OF_FILE_INFORMATION: u32 = 20;
/// Delete on close (BOOLEAN first)
const FILE_DISPOSITION_INFORMATION: u32 = 13;
/// The space set aside for a file (its end stays where it is)
const FILE_ALLOCATION_INFORMATION: u32 = 19;
const FILE_COMPLETION_INFORMATION: u32 = 30;
const FILE_NETWORK_OPEN_INFORMATION: u32 = 34;
const BASIC_SIZE: u32 = 0x28;
const STANDARD_SIZE: u32 = 0x18;
const INTERNAL_SIZE: u32 = 8;
const NETWORK_OPEN_SIZE: u32 = 0x38;
/// Disc block size reported as allocation granularity
const ALLOCATION_UNIT: u64 = 0x800;

impl Call<'_> {
    /// Argument `index` (8 and up) passed on the stack: 8-byte slots from r1+0x10, low word.
    pub fn stack_argument(&mut self, index: usize) -> Result<u32, Failure> {
        let slot = self.state.gpr[1] as u32 + 0x10 + 8 * index as u32 + 4;
        Ok(self.memory.read_u32(slot)?)
    }

    fn write_io_status(
        &mut self,
        block: u32,
        result: u32,
        information: u32,
    ) -> Result<(), Failure> {
        if block != 0 {
            self.memory.write_u32(block + IO_STATUS, result)?;
            self.memory.write_u32(block + IO_INFORMATION, information)?;
        }
        Ok(())
    }
}

/// The full guest path an OBJECT_ATTRIBUTES names.
fn object_path(call: &mut Call, attributes: u32) -> Result<(String, Option<Resolved>), Failure> {
    let root = call.memory.read_u32(attributes + ATTRIBUTES_ROOT)?;
    let name_string = call.memory.read_u32(attributes + ATTRIBUTES_NAME)?;
    let name = String::from_utf8_lossy(&strings::read_ansi(call, name_string)?).into_owned();
    if root != 0 {
        let base = call
            .kernel
            .handles
            .object(root)
            .and_then(|object| call.kernel.files.open.get(&object))
            .map(|file| (file.volume.clone(), file.path.clone(), file.content.clone()));
        let Some((volume, base, content)) = base else {
            // Not a directory we opened (an object directory pseudo-handle): the name is absolute
            let resolved = call.kernel.files.resolve(&name);
            return Ok((format!("{name} (root {root:08X})"), resolved));
        };
        let relative = name.trim_matches('\\').replace('\\', "/");
        let path = [base.as_str(), relative.as_str()]
            .iter()
            .filter(|part| !part.is_empty())
            .copied()
            .collect::<Vec<_>>()
            .join("/");
        return Ok((
            name,
            Some(Resolved {
                volume,
                path,
                content,
            }),
        ));
    }
    let resolved = call.kernel.files.resolve(&name);
    Ok((name, resolved))
}

fn open(
    call: &mut Call,
    handle_out: u32,
    attributes: u32,
    io_status: u32,
    disposition: u32,
    options: u32,
) -> Result<Outcome, Failure> {
    let (name, resolved) = object_path(call, attributes)?;
    let mut opened = resolved
        .as_ref()
        .and_then(|resolved| FileSystem::open_node(resolved).map(|(node, _)| node));
    // Content packages are writable: files and directories are created there
    let mut information = FILE_OPENED;
    let mut collision = false;
    let mut writable = None;
    if let Some(Resolved {
        path,
        content: Some(package),
        ..
    }) = &resolved
    {
        let creates = matches!(
            disposition,
            FILE_SUPERSEDE | FILE_CREATE | FILE_OPEN_IF | FILE_OVERWRITE_IF
        );
        match &opened {
            None if creates && options & FILE_DIRECTORY_FILE != 0 => {
                package.create_directory(path);
                opened = Some(Node::Directory);
                information = FILE_CREATED;
            }
            None if creates => {
                let file = package.create(path, false);
                opened = Some(Node::File(file.clone()));
                writable = Some(file);
                information = FILE_CREATED;
            }
            Some(_) if disposition == FILE_CREATE => collision = true,
            Some(Node::File(_)) => {
                writable = package.file(path);
                let truncate = matches!(
                    disposition,
                    FILE_SUPERSEDE | FILE_OVERWRITE | FILE_OVERWRITE_IF
                );
                if let (true, Some(file)) = (truncate, &writable) {
                    file.truncate();
                    information = if disposition == FILE_SUPERSEDE {
                        FILE_SUPERSEDED
                    } else {
                        FILE_OVERWRITTEN
                    };
                }
            }
            _ => {}
        }
    }
    let result = match (&resolved, opened) {
        (None, _) => Err(status::OBJECT_PATH_NOT_FOUND),
        (Some(_), Some(_)) if collision => Err(status::OBJECT_NAME_COLLISION),
        (Some(_), None)
            if matches!(disposition, FILE_CREATE | FILE_OPEN_IF | FILE_OVERWRITE_IF) =>
        {
            Err(status::MEDIA_WRITE_PROTECTED)
        }
        (Some(_), None) => Err(status::OBJECT_NAME_NOT_FOUND),
        (Some(_), Some(Node::Directory)) if options & FILE_NON_DIRECTORY_FILE != 0 => {
            Err(status::FILE_IS_A_DIRECTORY)
        }
        (Some(_), Some(Node::File(_))) if options & FILE_DIRECTORY_FILE != 0 => {
            Err(status::NOT_A_DIRECTORY)
        }
        (Some(resolved), Some(node)) => Ok((resolved, node)),
    };
    let code = match result {
        Ok((resolved, node)) => {
            let object = call.data.allocate(call.memory, FILE_OBJECT_SIZE)?;
            call.kernel.files.open.insert(
                object,
                OpenFile {
                    volume: resolved.volume.clone(),
                    content: resolved.content.clone(),
                    writable,
                    path: resolved.path.clone(),
                    node,
                    position: 0,
                    asynchronous: options & FILE_SYNCHRONOUS_IO == 0,
                    completion: None,
                    enumeration: 0,
                    enumeration_mask: None,
                    enumeration_entries: None,
                    enumeration_returned: 0,
                },
            );
            let handle = call.kernel.handles.insert(object);
            call.memory.write_u32(handle_out, handle)?;
            call.write_io_status(io_status, status::SUCCESS, information)?;
            status::SUCCESS
        }
        Err(code) => {
            call.write_io_status(io_status, code, 0)?;
            code
        }
    };
    call.kernel.files.log.push(format!(
        "open {name:?} -> {code:08X} at {:.2} s",
        call.kernel.clock.elapsed_nanos() as f64 / 1e9
    ));
    Ok(Outcome::Return(code as u64))
}

/// NtCreateFile(PHANDLE, access, attributes, io status, allocation size, file attributes,
/// share, disposition, [stack] options)
pub fn nt_create_file(call: &mut Call) -> Result<Outcome, Failure> {
    let handle_out = call.argument_u32(0);
    let attributes = call.argument_u32(2);
    let io_status = call.argument_u32(3);
    let disposition = call.argument_u32(7);
    let options = call.stack_argument(8)?;
    open(
        call,
        handle_out,
        attributes,
        io_status,
        disposition,
        options,
    )
}

/// NtOpenFile(PHANDLE, access, attributes, io status, share, options)
pub fn nt_open_file(call: &mut Call) -> Result<Outcome, Failure> {
    let handle_out = call.argument_u32(0);
    let attributes = call.argument_u32(2);
    let io_status = call.argument_u32(3);
    let options = call.argument_u32(5);
    open(call, handle_out, attributes, io_status, 1, options)
}

/// The open file behind a handle.
fn open_file<'a>(call: &'a mut Call, handle: u32) -> Option<&'a mut OpenFile> {
    let object = call.kernel.handles.object(handle)?;
    call.kernel.files.open.get_mut(&object)
}

/// Bytes each FILE_SEGMENT_ELEMENT of NtReadFileScatter / NtWriteFileGather holds (a page)
const SEGMENT_BYTES: usize = 0x1000;
/// FILE_SEGMENT_ELEMENT: a 64-bit pointer (PVOID64), the address in its low word
const SEGMENT_ELEMENT_BYTES: u32 = 8;

/// The guest memory a read fills or a write takes its bytes from
#[derive(Clone, Copy)]
pub enum FileBuffer {
    /// NtReadFile / NtWriteFile: one buffer
    Buffer(u32),
    /// NtReadFileScatter / NtWriteFileGather: a FILE_SEGMENT_ELEMENT array, a page per element
    Segments(u32),
}

fn segment_address(memory: &mut impl Memory, array: u32, index: usize) -> Result<u32, Failure> {
    let element = array.wrapping_add(SEGMENT_ELEMENT_BYTES * index as u32);
    Ok(memory.read_u32(element.wrapping_add(4))?)
}

/// Read the entire source before changing the file. A fault on the last page
/// must leave both the file and its position untouched.
fn gather(memory: &mut impl Memory, source: FileBuffer, length: u32) -> Result<Vec<u8>, Failure> {
    if length == 0 {
        return Ok(Vec::new());
    }
    let mut bytes = vec![0; length as usize];
    match source {
        FileBuffer::Buffer(address) => memory.read(address, &mut bytes)?,
        FileBuffer::Segments(array) => {
            for (index, page) in bytes.chunks_mut(SEGMENT_BYTES).enumerate() {
                let address = segment_address(memory, array, index)?;
                memory.read(address, page)?;
            }
        }
    }
    Ok(bytes)
}

/// A validated file read whose blocking storage I/O can execute outside the kernel lock.
pub struct PreparedRead {
    pub storage: std::sync::Arc<dyn frey_formats::storage::ReadAt>,
    pub position: u64,
    pub count: usize,
    pub target: FileBuffer,
    pub io_status: u32,
    pub pending: bool,
    pub(crate) notify: Notification,
}

/// NtReadFile(handle, event, APC routine, APC context, io status, buffer, length,
/// PLARGE_INTEGER offset)
pub fn nt_read_file(call: &mut Call) -> Result<Outcome, Failure> {
    let buffer = call.argument_u32(5);
    read_file(call, FileBuffer::Buffer(buffer))
}

/// NtReadFileScatter(handle, event, APC routine, APC context, io status, FILE_SEGMENT_ELEMENT
/// array, length, PLARGE_INTEGER offset): NtReadFile into pages listed one per element
pub fn nt_read_file_scatter(call: &mut Call) -> Result<Outcome, Failure> {
    let segments = call.argument_u32(5);
    // The element layout is Win32 ReadFileScatter's (an analogue: not documented for the
    // console)
    call.kernel.note_once(
        "NtReadFileScatter: 4 KiB per element, the address in its low word (assumed as on Win32)",
    );
    read_file(call, FileBuffer::Segments(segments))
}

/// Validates arguments and advances file state under the kernel lock, returning either a
/// `PreparedRead` ready for lock-free I/O or an immediate `Outcome` (invalid handle / EOF).
pub fn prepare_read_file(
    call: &mut Call,
    target: FileBuffer,
) -> Result<Result<PreparedRead, Outcome>, Failure> {
    let handle = call.argument_u32(0);
    let event = call.argument_u32(1);
    let routine = call.argument_u32(2);
    let io_status = call.argument_u32(4);
    let length = call.argument_u32(6);
    let offset_pointer = call.argument_u32(7);
    let offset = if offset_pointer != 0 {
        Some(call.memory.read_u64(offset_pointer)?)
    } else {
        None
    };
    let log_reads = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FREY_LOG_FILE_READS").is_some_and(|v| v == "1"))
    };
    let (callers, thread, seconds) = if log_reads {
        // The calling code (file log: who reads, Forza Horizon 2's streaming)
        const LOGGED_FRAMES: usize = 8;
        let callers: Vec<String> = call
            .backtrace(LOGGED_FRAMES)
            .iter()
            .map(|a| format!("{a:08X}"))
            .collect();
        let kthread = call.current_thread();
        let thread = call
            .kernel
            .scheduler
            .by_kthread(kthread)
            .map_or(0, |thread| thread.block.id);
        let seconds = call.kernel.clock.elapsed_nanos() as f64 / 1e9;
        (callers, thread, seconds)
    } else {
        (Vec::new(), 0, 0.0)
    };
    let Some(file) = open_file(call, handle) else {
        return Ok(Err(Outcome::Return(status::INVALID_HANDLE as u64)));
    };
    let Node::File(storage) = &file.node else {
        return Ok(Err(Outcome::Return(status::INVALID_DEVICE_REQUEST as u64)));
    };
    let storage = storage.clone();
    let binding = file.completion;
    let pending = file.asynchronous && (event != 0 || routine != 0 || binding.is_some());
    let position = offset.unwrap_or(file.position);
    let available = storage.len().saturating_sub(position);
    let count = (length as u64).min(available) as usize;
    file.position = position + count as u64;
    if log_reads {
        let note = format!(
            "read {:?} at {position:#x} length {length:#x} -> {count:#x} into {} (thread {thread}, event {event:08X}, calls {}) at {:.2} s",
            file.path,
            match target {
                FileBuffer::Buffer(buffer) => format!("{buffer:08X}"),
                FileBuffer::Segments(array) => format!("segments {array:08X}"),
            },
            callers.join(" "),
            seconds
        );
        call.kernel.files.log.push(note);
    }
    if count == 0 && length > 0 {
        call.write_io_status(io_status, status::END_OF_FILE, 0)?;
        return Ok(Err(Outcome::Return(status::END_OF_FILE as u64)));
    }
    Ok(Ok(PreparedRead {
        storage,
        position,
        count,
        target,
        io_status,
        pending,
        notify: Notification::new(call, binding),
    }))
}

/// Executes the blocking storage read and writes guest memory + IO_STATUS_BLOCK without
/// needing the kernel lock.
pub fn execute_prepared_read(
    read: &PreparedRead,
    memory: &mut crate::memory::GuestMemory,
) -> Result<(), Failure> {
    let mut bytes = vec![0; read.count];
    const JOURNAL_READ_THRESHOLD: std::time::Duration = std::time::Duration::from_millis(5);
    let began = std::time::Instant::now();
    let result = read.storage.read_at(read.position, &mut bytes);
    let elapsed = began.elapsed();
    if elapsed >= JOURNAL_READ_THRESHOLD {
        let end = frey_gpu::freeze_journal::seconds();
        frey_gpu::freeze_journal::note(end - elapsed.as_secs_f64(), end, || {
            format!(
                "host storage read of {} bytes at file offset {:#x}",
                read.count, read.position
            )
        });
    }
    result.map_err(|error| Failure::Unsupported(format!("disc read failed: {error}")))?;
    match read.target {
        // A read of nothing leaves the buffer alone: Gears of War 3 reads 0 bytes into a null
        // buffer after START (829803E0) and the empty write faulted at address 0
        FileBuffer::Buffer(_) if bytes.is_empty() => {}
        FileBuffer::Buffer(buffer) => memory.write_bytes(buffer, &bytes)?,
        FileBuffer::Segments(array) => {
            for (index, page) in bytes.chunks(SEGMENT_BYTES).enumerate() {
                let address = segment_address(memory, array, index)?;
                memory.write_bytes(address, page)?;
            }
        }
    }
    if read.io_status != 0 {
        memory.write_u32(read.io_status + IO_STATUS, status::SUCCESS)?;
        memory.write_u32(read.io_status + IO_INFORMATION, read.count as u32)?;
    }
    Ok(())
}

pub(crate) struct Notification {
    pub event: u32,
    binding: Option<Binding>,
    context: u32,
    /// Issuing KTHREAD and its completion routine, context and IO_STATUS_BLOCK.
    /// A worker captures them before releasing the kernel lock for the read.
    apc: Option<(u32, [u32; 3])>,
}

impl Notification {
    fn new(call: &mut Call, binding: Option<Binding>) -> Self {
        let event = call.argument_u32(1);
        let routine = call.argument_u32(2);
        let context = call.argument_u32(3);
        // OVERLAPPED.hEvent bit 0 requests the event without a port packet.
        let event_only = binding.is_some() && event & 1 != 0;
        Self {
            event: if event_only { event & !1 } else { event },
            binding: if event_only { None } else { binding },
            context,
            apc: (routine != 0).then(|| {
                (
                    call.current_thread(),
                    [routine, context, call.argument_u32(4)],
                )
            }),
        }
    }

    pub fn needed(&self) -> bool {
        self.event != 0 || self.binding.is_some() || self.apc.is_some()
    }

    /// The caller has already written the data and the request's IO_STATUS_BLOCK.
    fn publish(
        &self,
        memory: &mut crate::memory::GuestMemory,
        kernel: &mut crate::kernel::Kernel,
        status: u32,
        information: u32,
    ) -> Result<(), Failure> {
        if let Some(binding) = self.binding {
            let packet = Packet {
                key: binding.key,
                context: self.context,
                status,
                information,
            };
            kernel.scheduler.ports.post(memory, binding.port, packet)?;
        }
        if let Some(object) = kernel.handles.object(self.event) {
            let _held = kernel
                .scheduler
                .contended
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            crate::kernel::objects::set_signal_state(memory, object, 1)?;
        }
        if let Some((thread, apc)) = self.apc {
            kernel.user_apcs.entry(thread).or_default().push_back(apc);
        }
        Ok(())
    }
}

pub fn finish_prepared_read(
    read: &PreparedRead,
    memory: &mut crate::memory::GuestMemory,
    kernel: &mut crate::kernel::Kernel,
) -> Result<Outcome, Failure> {
    read.notify
        .publish(memory, kernel, status::SUCCESS, read.count as u32)?;
    // An asynchronous read reports pending although done (event set, io status written):
    // titles count on it, Forza Horizon 2 reissues a read whose ReadFile returns TRUE without
    // moving on (82DFCFF0) and spun on one textures.zip block
    if read.pending {
        return Ok(Outcome::Return(status::PENDING as u64));
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

fn read_file(call: &mut Call, target: FileBuffer) -> Result<Outcome, Failure> {
    let prepared = match prepare_read_file(call, target)? {
        Ok(prepared) => prepared,
        Err(outcome) => return Ok(outcome),
    };
    execute_prepared_read(&prepared, call.memory)?;
    finish_prepared_read(&prepared, call.memory, call.kernel)
}

/// NtFlushBuffersFile(handle, io status): writes reach their package at once, nothing waits
pub fn nt_flush_buffers_file(call: &mut Call) -> Result<Outcome, Failure> {
    let (handle, io_status) = (call.argument_u32(0), call.argument_u32(1));
    if open_file(call, handle).is_none() {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    }
    call.write_io_status(io_status, status::SUCCESS, 0)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtCancelIoFile(handle): cancels what the calling thread still has pending on the file. A
/// request is finished before its call returns (`finish_prepared_read`), so nothing is. Halo:
/// CE Anniversary's CancelIo (8311D5C8) sets only the handle: r4 holds a leftover there, never
/// an IO_STATUS_BLOCK to write
pub fn nt_cancel_io_file(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    if open_file(call, handle).is_none() {
        return Ok(Outcome::Return(status::INVALID_HANDLE.into()));
    }
    Ok(Outcome::Return(status::SUCCESS.into()))
}

/// NtWriteFile(handle, event, APC routine, APC context, io status, buffer, length,
/// PLARGE_INTEGER offset): files of content packages only (the disc is read-only)
pub fn nt_write_file(call: &mut Call) -> Result<Outcome, Failure> {
    let buffer = call.argument_u32(5);
    write_file(call, FileBuffer::Buffer(buffer))
}

/// NtWriteFileGather(handle, event, APC routine, APC context, io status, FILE_SEGMENT_ELEMENT
/// array, length, PLARGE_INTEGER offset): NtWriteFile from pages listed one per element
/// (NT's NtWriteFileGather; the element layout as NtReadFileScatter's)
pub fn nt_write_file_gather(call: &mut Call) -> Result<Outcome, Failure> {
    let segments = call.argument_u32(5);
    call.kernel.note_once(
        "NtWriteFileGather: 4 KiB per element, the address in its low word (assumed as on Win32)",
    );
    write_file(call, FileBuffer::Segments(segments))
}

fn write_file(call: &mut Call, source: FileBuffer) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let io_status = call.argument_u32(4);
    let length = call.argument_u32(6);
    let offset_pointer = call.argument_u32(7);
    let offset = if offset_pointer != 0 {
        Some(call.memory.read_u64(offset_pointer)?)
    } else {
        None
    };
    let bytes = gather(call.memory, source, length)?;
    let Some(file) = open_file(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let Some(writable) = file.writable.clone() else {
        return Ok(Outcome::Return(status::MEDIA_WRITE_PROTECTED as u64));
    };
    let position = offset.unwrap_or(file.position);
    let binding = file.completion;
    let status = match writable.write_at(position, &bytes) {
        Ok(()) => {
            file.position = position + length as u64;
            let note = format!("write {:?} at {position:#x} length {length:#x}", file.path);
            call.kernel.files.log.push(note);
            call.write_io_status(io_status, status::SUCCESS, length)?;
            status::SUCCESS
        }
        Err(error) => {
            call.kernel.note_once(&format!("NtWriteFile: {error}"));
            call.write_io_status(io_status, status::IO_DEVICE_ERROR, 0)?;
            status::IO_DEVICE_ERROR
        }
    };
    let notify = Notification::new(call, binding);
    let written = if status == status::SUCCESS { length } else { 0 };
    notify.publish(call.memory, call.kernel, status, written)?;
    Ok(Outcome::Return(status as u64))
}

/// NtQueryInformationFile class 26: the file's physical sort key (assumed), 4 bytes
const FILE_PHYSICAL_SORT_KEY: u32 = 26;
const PHYSICAL_SORT_KEY_SIZE: u32 = 4;
/// Disc sectors (GDFX): the unit of the physical sort key
const DISC_SECTOR_BYTES: u64 = 2048;

/// FILE_ATTRIBUTE_NORMAL: a writable file without other attributes
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

/// Size and attributes of an open file.
fn describe(file: &OpenFile) -> (u64, u32) {
    match &file.node {
        Node::File(storage) if file.writable.is_some() => (storage.len(), FILE_ATTRIBUTE_NORMAL),
        Node::File(storage) => (storage.len(), FILE_ATTRIBUTE_READONLY),
        Node::Directory => (0, FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_READONLY),
    }
}

/// FILE_NETWORK_OPEN_INFORMATION: four times, allocation size, end of file, attributes
fn write_network_open(
    call: &mut Call,
    out: u32,
    size: u64,
    attributes: u32,
) -> Result<(), Failure> {
    call.memory
        .write_bytes(out, &[0; NETWORK_OPEN_SIZE as usize])?;
    call.memory
        .write_u64(out + 0x20, size.next_multiple_of(ALLOCATION_UNIT))?;
    call.memory.write_u64(out + 0x28, size)?;
    call.memory.write_u32(out + 0x30, attributes)?;
    Ok(())
}

/// NtQueryInformationFile(handle, io status, buffer, length, class)
pub fn nt_query_information_file(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let io_status = call.argument_u32(1);
    let out = call.argument_u32(2);
    let class = call.argument_u32(4);
    // FILE_INTERNAL_INFORMATION contains only a LARGE_INTEGER IndexNumber
    // (NT IFS, ntifs.h). The Xbox class number also matches keFileInfo.h.
    if class == FILE_INTERNAL_INFORMATION {
        let Some(index) = call
            .kernel
            .handles
            .object(handle)
            .and_then(|object| call.kernel.files.index_number(object))
        else {
            return Ok(Outcome::Return(status::INVALID_HANDLE.into()));
        };
        if call.argument_u32(3) < INTERNAL_SIZE {
            return Ok(Outcome::Return(status::INFO_LENGTH_MISMATCH.into()));
        }
        call.memory.write_u64(out, index)?;
        call.write_io_status(io_status, status::SUCCESS, INTERNAL_SIZE)?;
        return Ok(Outcome::Return(status::SUCCESS.into()));
    }
    let Some(file) = open_file(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let (size, attributes) = describe(file);
    let position = file.position;
    let sort_key = match &file.node {
        Node::File(storage) => storage
            .image_offset()
            .map_or(0, |offset| (offset / DISC_SECTOR_BYTES) as u32),
        Node::Directory => 0,
    };
    let written = match class {
        FILE_BASIC_INFORMATION => {
            call.memory.write_bytes(out, &[0; BASIC_SIZE as usize])?;
            call.memory.write_u32(out + 0x20, attributes)?;
            BASIC_SIZE
        }
        FILE_STANDARD_INFORMATION => {
            call.memory.write_bytes(out, &[0; STANDARD_SIZE as usize])?;
            call.memory
                .write_u64(out, size.next_multiple_of(ALLOCATION_UNIT))?;
            call.memory.write_u64(out + 0x8, size)?;
            call.memory.write_u32(out + 0x10, 1)?;
            call.memory.write_u8(
                out + 0x15,
                (attributes & FILE_ATTRIBUTE_DIRECTORY != 0) as u8,
            )?;
            STANDARD_SIZE
        }
        FILE_POSITION_INFORMATION => {
            call.memory.write_u64(out, position)?;
            8
        }
        FILE_NETWORK_OPEN_INFORMATION => {
            write_network_open(call, out, size, attributes)?;
            NETWORK_OPEN_SIZE
        }
        // Class 26, 4 bytes: the file's physical sort key (assumed: the CRT function asking
        // it returns the 4 bytes or -1 as XGetFilePhysicalSortKey does; Gears of War 3 and
        // Fable II ask it of every file they open). Answered with the file's first 2 KiB
        // sector in its disc image, 0 for files read from a folder. Failing it (before),
        // Gears of War 3 stored -1 in each file reader
        FILE_PHYSICAL_SORT_KEY => {
            call.kernel.note_once(
                "NtQueryInformationFile class 26: answered as the file's physical sort key (its first disc sector; assumed)",
            );
            call.memory.write_u32(out, sort_key)?;
            PHYSICAL_SORT_KEY_SIZE
        }
        // Unknown classes fail as the kernel's own would; noted once each
        other => {
            call.kernel.note_once(&format!(
                "NtQueryInformationFile: class {other} unknown, failed"
            ));
            return Ok(Outcome::Return(status::INVALID_INFO_CLASS as u64));
        }
    };
    call.write_io_status(io_status, status::SUCCESS, written)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// FILE_COMPLETION_INFORMATION is a pair of 32-bit guest words (port handle and key).
fn bind_completion_port(
    call: &mut Call,
    handle: u32,
    buffer: u32,
    io_status: u32,
) -> Result<Outcome, Failure> {
    if call.argument_u32(3) != 8 {
        return Ok(Outcome::Return(status::INFO_LENGTH_MISMATCH.into()));
    }
    let port_handle = call.memory.read_u32(buffer)?;
    let key = call.memory.read_u32(buffer + 4)?;
    let Some(port) = io_completion::port(call, port_handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE.into()));
    };
    let Some(file) = open_file(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE.into()));
    };
    if !file.asynchronous || file.completion.is_some() {
        return Ok(Outcome::Return(status::INVALID_PARAMETER.into()));
    }
    file.completion = Some(Binding { port, key });
    call.write_io_status(io_status, status::SUCCESS, 0)?;
    Ok(Outcome::Return(status::SUCCESS.into()))
}

/// NtSetInformationFile(handle, io status, buffer, length, class): the position of any file;
/// the size, times and removal of a package's
pub fn nt_set_information_file(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let io_status = call.argument_u32(1);
    let buffer = call.argument_u32(2);
    let class = call.argument_u32(4);
    if class == FILE_COMPLETION_INFORMATION {
        return bind_completion_port(call, handle, buffer, io_status);
    }
    let value = call.memory.read_u64(buffer)?;
    let Some(file) = open_file(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    match class {
        FILE_POSITION_INFORMATION => file.position = value,
        FILE_END_OF_FILE_INFORMATION => match &file.writable {
            Some(writable) => {
                if let Err(error) = writable.set_len(value) {
                    call.kernel
                        .note_once(&format!("NtSetInformationFile: {error}"));
                    call.write_io_status(io_status, status::IO_DEVICE_ERROR, 0)?;
                    return Ok(Outcome::Return(status::IO_DEVICE_ERROR as u64));
                }
            }
            None => return Ok(Outcome::Return(status::MEDIA_WRITE_PROTECTED as u64)),
        },
        // Times and attributes: packages keep neither, queries answer times of 0. Shadow of
        // Mordor's installer dates each file it has copied
        FILE_BASIC_INFORMATION if file.content.is_some() => {
            call.kernel
                .note_once("NtSetInformationFile: file times and attributes are not kept");
        }
        FILE_BASIC_INFORMATION => return Ok(Outcome::Return(status::MEDIA_WRITE_PROTECTED as u64)),
        // Packages grow as they are written: nothing to set aside (Forza Horizon 2 saves)
        FILE_ALLOCATION_INFORMATION if file.writable.is_some() => {}
        FILE_ALLOCATION_INFORMATION => {
            return Ok(Outcome::Return(status::MEDIA_WRITE_PROTECTED as u64))
        }
        // Deleted at once rather than at the close (open handles keep the data)
        FILE_DISPOSITION_INFORMATION => match &file.content {
            Some(package) if value >> 56 != 0 => {
                package.remove(&file.path);
            }
            Some(_) => {}
            None => return Ok(Outcome::Return(status::MEDIA_WRITE_PROTECTED as u64)),
        },
        other => {
            return Err(Failure::Unsupported(format!(
                "set file information class {other}"
            )))
        }
    }
    call.write_io_status(io_status, status::SUCCESS, 0)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtQueryFullAttributesFile(attributes, FILE_NETWORK_OPEN_INFORMATION*)
pub fn nt_query_full_attributes_file(call: &mut Call) -> Result<Outcome, Failure> {
    let attributes = call.argument_u32(0);
    let out = call.argument_u32(1);
    let (name, resolved) = object_path(call, attributes)?;
    let found = resolved.as_ref().and_then(FileSystem::open_node);
    let code = match found {
        Some((node, _)) => {
            let (size, attributes) = match node {
                Node::File(storage) => (storage.len(), FILE_ATTRIBUTE_READONLY),
                Node::Directory => (0, FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_READONLY),
            };
            write_network_open(call, out, size, attributes)?;
            status::SUCCESS
        }
        None if resolved.is_none() => status::OBJECT_PATH_NOT_FOUND,
        None => status::OBJECT_NAME_NOT_FOUND,
    };
    call.kernel
        .files
        .log
        .push(format!("attributes {name:?} -> {code:08X}"));
    Ok(Outcome::Return(code as u64))
}

/// FscSetCacheElementCount(partition, count): the file system cache's size. Files are read
/// from the host without a guest-side cache, so the request is accepted (STATUS_SUCCESS).
pub fn fsc_set_cache_element_count(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("FscSetCacheElementCount: accepted, no file system cache");
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// NtDeviceIoControlFile(handle, event, apc, apc context, io status, ioctl, input, input len,
/// [stack] output, [stack] output len): raw device/disk IOCTLs are not served by host volumes →
/// STATUS_INVALID_HANDLE on an unknown handle, STATUS_INVALID_DEVICE_REQUEST otherwise
pub fn nt_device_io_control_file(call: &mut Call) -> Result<Outcome, Failure> {
    let handle = call.argument_u32(0);
    let io_status = call.argument_u32(4);
    let ioctl = call.argument_u32(5);
    if open_file(call, handle).is_none() {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    }
    call.kernel.note_once(&format!(
        "NtDeviceIoControlFile: ioctl {ioctl:#x} unsupported, STATUS_INVALID_DEVICE_REQUEST"
    ));
    call.write_io_status(io_status, status::INVALID_DEVICE_REQUEST, 0)?;
    Ok(Outcome::Return(status::INVALID_DEVICE_REQUEST as u64))
}

/// Volume information classes (FS_INFORMATION_CLASS)
const FILE_FS_VOLUME_INFORMATION: u32 = 1;
const FILE_FS_SIZE_INFORMATION: u32 = 3;
const FILE_FS_DEVICE_INFORMATION: u32 = 4;
const FILE_FS_ATTRIBUTE_INFORMATION: u32 = 5;
const FILE_FS_FULL_SIZE_INFORMATION: u32 = 7;
/// The volume every handle reports: 16 KB clusters of 512-byte sectors, 8 GB, half free
const BYTES_PER_SECTOR: u32 = 512;
const SECTORS_PER_UNIT: u32 = 32;
const TOTAL_UNITS: u64 = 8 << 30 >> 14;
const FREE_UNITS: u64 = TOTAL_UNITS / 2;
const VOLUME_SERIAL: u32 = 0x1234_5678;
/// FILE_DEVICE_DISK
const DEVICE_DISK: u32 = 7;
/// File system names (UTF-16) and longest name parts: FATX on writable storage (content
/// packages), the disc's GDFX elsewhere. Fable II reads dir.manifest (its file list, which finds
/// the levels inside levels.bnk) only on a volume allowing names longer than 42 characters
/// (822F2750), so a disc reported as FATX left every level unloadable. The disc's name and
/// length (255, its name-length byte) are assumptions; only "longer than FATX" is known
const FATX_NAME: &str = "FATX";
const FATX_MAX_COMPONENT_LENGTH: u32 = 42;
const DISC_FILE_SYSTEM_NAME: &str = "GDFX";
const DISC_MAX_COMPONENT_LENGTH: u32 = 255;

/// NtQueryVolumeInformationFile(handle, io status, buffer, length, class): the same volume
/// for every handle (see the constants above)
pub fn nt_query_volume_information_file(call: &mut Call) -> Result<Outcome, Failure> {
    let (handle, io_status, out, length, class) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
        call.argument_u32(3),
        call.argument_u32(4),
    );
    let Some(file) = open_file(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let (file_system, max_component) = if file.content.is_some() {
        (FATX_NAME, FATX_MAX_COMPONENT_LENGTH)
    } else {
        (DISC_FILE_SYSTEM_NAME, DISC_MAX_COMPONENT_LENGTH)
    };
    let mut bytes: Vec<u8> = Vec::new();
    match class {
        FILE_FS_VOLUME_INFORMATION => {
            bytes.extend_from_slice(&0u64.to_be_bytes());
            bytes.extend_from_slice(&VOLUME_SERIAL.to_be_bytes());
            bytes.extend_from_slice(&0u32.to_be_bytes());
            bytes.extend_from_slice(&[0; 8]);
        }
        FILE_FS_SIZE_INFORMATION => {
            bytes.extend_from_slice(&TOTAL_UNITS.to_be_bytes());
            bytes.extend_from_slice(&FREE_UNITS.to_be_bytes());
            bytes.extend_from_slice(&SECTORS_PER_UNIT.to_be_bytes());
            bytes.extend_from_slice(&BYTES_PER_SECTOR.to_be_bytes());
        }
        FILE_FS_DEVICE_INFORMATION => {
            bytes.extend_from_slice(&DEVICE_DISK.to_be_bytes());
            bytes.extend_from_slice(&0u32.to_be_bytes());
        }
        FILE_FS_ATTRIBUTE_INFORMATION => {
            let name: Vec<u8> = file_system
                .encode_utf16()
                .flat_map(u16::to_be_bytes)
                .collect();
            bytes.extend_from_slice(&0u32.to_be_bytes());
            bytes.extend_from_slice(&max_component.to_be_bytes());
            bytes.extend_from_slice(&(name.len() as u32).to_be_bytes());
            bytes.extend_from_slice(&name);
        }
        FILE_FS_FULL_SIZE_INFORMATION => {
            bytes.extend_from_slice(&TOTAL_UNITS.to_be_bytes());
            bytes.extend_from_slice(&FREE_UNITS.to_be_bytes());
            bytes.extend_from_slice(&FREE_UNITS.to_be_bytes());
            bytes.extend_from_slice(&SECTORS_PER_UNIT.to_be_bytes());
            bytes.extend_from_slice(&BYTES_PER_SECTOR.to_be_bytes());
        }
        other => {
            return Err(Failure::Unsupported(format!(
                "volume information class {other}"
            )))
        }
    }
    let written = bytes.len().min(length as usize);
    call.memory.write_bytes(out, &bytes[..written])?;
    call.write_io_status(io_status, status::SUCCESS, written as u32)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// FILE_DIRECTORY_INFORMATION: times, sizes and attributes, then the name's length (+0x3C)
/// and its characters (ANSI, +0x40)
const DIRECTORY_INFORMATION_NAME: u32 = 0x40;

/// Whether `name` matches `mask` (`*` any run, `?` any one character; case ignored)
fn matches_mask(name: &[u8], mask: &[u8]) -> bool {
    match (mask.first(), name.first()) {
        (None, None) => true,
        (Some(b'*'), _) => {
            matches_mask(name, &mask[1..]) || (!name.is_empty() && matches_mask(&name[1..], mask))
        }
        (Some(b'?'), Some(_)) => matches_mask(&name[1..], &mask[1..]),
        (Some(m), Some(n)) if m.eq_ignore_ascii_case(n) => matches_mask(&name[1..], &mask[1..]),
        _ => false,
    }
}

/// NtQueryDirectoryFile(handle, event, apc, apc context, io status, buffer, length, ANSI_STRING*
/// mask, restart [stack]): the next entry of the directory matching the mask, one a call;
/// STATUS_NO_MORE_FILES after the last (STATUS_NO_SUCH_FILE when none ever matched).
///
/// The mask is taken from the first call on the handle and kept for the calls after it, which
/// leave it out (NtQueryDirectoryFile's documentation: the file name is used only on the first
/// call; FindNextFile passes none). A restart with a mask takes the new one. Reading a later
/// call's missing mask as `*` listed every file after the first match: Fallout: New Vegas
/// looks for `*.ini` in the disc's root and parsed the next file, `nxeart`, as one.
pub fn nt_query_directory_file(call: &mut Call) -> Result<Outcome, Failure> {
    let (handle, io_status, out, length, mask_at) = (
        call.argument_u32(0),
        call.argument_u32(4),
        call.argument_u32(5),
        call.argument_u32(6),
        call.argument_u32(7),
    );
    let restart = call.stack_argument(8)? != 0;
    let given = if mask_at != 0 {
        Some(strings::read_ansi(call, mask_at)?).filter(|mask| !mask.is_empty())
    } else {
        None
    };
    let Some(file) = open_file(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    if restart {
        file.enumeration = 0;
        file.enumeration_returned = 0;
        file.enumeration_entries = None;
        if given.is_some() {
            file.enumeration_mask = None;
        }
    }
    let mask = file
        .enumeration_mask
        .get_or_insert_with(|| given.unwrap_or_else(|| b"*".to_vec()))
        .clone();
    let first = file.enumeration == 0;
    let path = file.path.clone();
    let (entries_len, found) = {
        let entries = file
            .enumeration_entries
            .get_or_insert_with(|| file.volume.read_dir(&file.path).unwrap_or_default());
        let found = entries
            .iter()
            .enumerate()
            .skip(file.enumeration)
            .find(|(_, entry)| matches_mask(entry.name.as_bytes(), &mask))
            .map(|(index, entry)| (index, entry.name.clone(), entry.size, entry.is_directory()));
        (entries.len(), found)
    };
    // One line where a listing starts and one where it ends (not one per entry): which
    // directories a title walks, with what mask, and how far
    let mask_text = String::from_utf8_lossy(&mask).into_owned();
    let seconds = call.kernel.clock.elapsed_nanos() as f64 / 1e9;
    if first {
        call.kernel.files.log.push(format!(
            "list {path:?} mask {mask_text:?}: {entries_len} entries at {seconds:.2} s"
        ));
    }
    let Some(file) = open_file(call, handle) else {
        return Ok(Outcome::Return(status::INVALID_HANDLE as u64));
    };
    let Some((index, name, size, directory)) = found else {
        let returned = file.enumeration_returned;
        file.enumeration = entries_len;
        file.enumeration_returned = 0;
        call.kernel.files.log.push(format!(
            "list {path:?} mask {mask_text:?} ended: {returned} returned at {seconds:.2} s"
        ));
        let result = if first {
            status::NO_SUCH_FILE
        } else {
            status::NO_MORE_FILES
        };
        call.write_io_status(io_status, result, 0)?;
        return Ok(Outcome::Return(result as u64));
    };
    file.enumeration = index + 1;
    file.enumeration_returned += 1;
    let needed = DIRECTORY_INFORMATION_NAME + name.len() as u32;
    if length < needed {
        call.write_io_status(io_status, status::BUFFER_OVERFLOW, 0)?;
        return Ok(Outcome::Return(status::BUFFER_OVERFLOW as u64));
    }
    call.memory
        .write_bytes(out, &[0; DIRECTORY_INFORMATION_NAME as usize])?;
    call.memory.write_u64(out + 0x28, size)?;
    call.memory
        .write_u64(out + 0x30, size.next_multiple_of(ALLOCATION_UNIT))?;
    let attributes = if directory {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_NORMAL
    };
    call.memory.write_u32(out + 0x38, attributes)?;
    call.memory.write_u32(out + 0x3C, name.len() as u32)?;
    call.memory
        .write_bytes(out + DIRECTORY_INFORMATION_NAME, name.as_bytes())?;
    call.write_io_status(io_status, status::SUCCESS, needed)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::content::ContentVolume;
    use crate::kernel::Kernel;
    use crate::memory::GuestMemory;
    use frey_cpu::state::ThreadState;
    use std::sync::Arc;

    const MEMORY: u32 = 0x4000_0000;
    const SEGMENTS: u32 = MEMORY;
    const OFFSET: u32 = MEMORY + 0x100;
    const PAGES: [u32; 2] = [MEMORY + 0x3000, MEMORY + 0x1000];

    #[test]
    fn internal_information_identifies_the_file_across_opens() {
        const OUT: u32 = MEMORY + 0x100;
        const GUARD: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        let mut memory = GuestMemory::new();
        memory.map(MEMORY, 0x1000).unwrap();
        let package = Arc::new(ContentVolume::default());
        let mut kernel = Kernel::default();
        let (mut data, image) = (Default::default(), Default::default());
        let mut ids = Vec::new();
        for (i, path) in ["dir/one", "dir/two", "DIR/One"].into_iter().enumerate() {
            let object = MEMORY + 0x800 + i as u32 * FILE_OBJECT_SIZE;
            let file = package.create(&path.to_ascii_lowercase(), false);
            kernel.files.open.insert(
                object,
                OpenFile {
                    volume: package.clone(),
                    content: None,
                    writable: None,
                    path: path.into(),
                    node: Node::File(file),
                    position: 0,
                    asynchronous: false,
                    completion: None,
                    enumeration: 0,
                    enumeration_mask: None,
                    enumeration_entries: None,
                    enumeration_returned: 0,
                },
            );
            let handle = kernel.handles.insert(object);
            let mut state = ThreadState::default();
            for (length, expected) in [(7, status::INFO_LENGTH_MISMATCH), (8, status::SUCCESS)] {
                memory.write_u64(OUT, GUARD).unwrap();
                memory.write_u64(OUT + 8, GUARD).unwrap();
                let args = [handle, MEMORY, OUT, length, FILE_INTERNAL_INFORMATION];
                for (n, value) in args.into_iter().enumerate() {
                    state.gpr[3 + n] = value.into();
                }
                let result = nt_query_information_file(&mut Call {
                    state: &mut state,
                    memory: &mut memory,
                    data: &mut data,
                    kernel: &mut kernel,
                    image: &image,
                });
                assert!(matches!(result, Ok(Outcome::Return(code)) if code == expected as u64));
                assert_eq!(memory.read_u64(OUT + 8).unwrap(), GUARD);
                if expected == status::SUCCESS {
                    assert_eq!(memory.read_u32(MEMORY).unwrap(), status::SUCCESS);
                    assert_eq!(memory.read_u32(MEMORY + 4).unwrap(), INTERNAL_SIZE);
                    ids.push(memory.read_u64(OUT).unwrap());
                } else {
                    assert_eq!(memory.read_u64(OUT).unwrap(), GUARD);
                }
            }
            kernel.files.open.remove(&object);
        }
        assert_ne!(ids[0], 0);
        assert_ne!(ids[0], ids[1]);
        assert_eq!(ids[0], ids[2]);
    }

    #[test]
    fn recreating_a_save_preserves_the_old_handles_index_only() {
        let package = Arc::new(ContentVolume::default());
        let mut kernel = Kernel::default();
        let mut open = |object, replace| {
            if replace {
                assert!(package.remove("save.bin"));
            }
            let file = package.create("save.bin", false);
            kernel.files.open.insert(
                object,
                OpenFile {
                    volume: package.clone(),
                    content: Some(package.clone()),
                    writable: Some(file.clone()),
                    path: "save.bin".into(),
                    node: Node::File(file),
                    position: 0,
                    asynchronous: false,
                    completion: None,
                    enumeration: 0,
                    enumeration_mask: None,
                    enumeration_entries: None,
                    enumeration_returned: 0,
                },
            );
            kernel.files.index_number(object).unwrap()
        };
        let old = open(1, false);
        assert_eq!(open(2, false), old);
        assert_ne!(open(3, true), old);
        assert_eq!(kernel.files.index_number(1), Some(old));
    }

    #[test]
    fn ordinary_writes_read_unaligned_buffers_across_pages() {
        let mut memory = GuestMemory::new();
        memory.map(MEMORY, 0x2000).unwrap();
        let data = vec![0xA5; SEGMENT_BYTES + 1];
        let source = FileBuffer::Buffer(MEMORY + 0xFFF);
        memory.write_bytes(MEMORY + 0xFFF, &data).unwrap();
        assert_eq!(
            gather(&mut memory, source, data.len() as u32).unwrap(),
            data
        );
        assert!(
            matches!(gather(&mut memory, source, 0x1002), Err(Failure::Memory(fault))
            if fault.address == MEMORY + 0x2000 && !fault.write)
        );
    }

    #[test]
    fn empty_writes_never_read_the_pointer_or_segment_array() {
        let mut memory = GuestMemory::new();
        for source in [FileBuffer::Buffer(0), FileBuffer::Segments(0)] {
            assert!(gather(&mut memory, source, 0).unwrap().is_empty());
        }
    }

    #[test]
    fn a_missing_final_segment_fails_the_whole_gather() {
        let mut memory = GuestMemory::new();
        memory.map(MEMORY, 0x2000).unwrap();
        memory.write_u32(SEGMENTS + 4, PAGES[1]).unwrap();
        memory.write_u32(SEGMENTS + 12, PAGES[0]).unwrap();
        let result = gather(&mut memory, FileBuffer::Segments(SEGMENTS), 0x1001);
        assert!(matches!(result, Err(Failure::Memory(fault)) if fault.address == PAGES[0]));
    }

    /// Two pages listed in reverse order, the second written only in part: the file gets the
    /// first page whole, then the start of the second, at the offset given
    #[test]
    fn a_gathered_write_takes_a_page_from_each_element_in_turn() {
        let mut memory = GuestMemory::new();
        memory.map(MEMORY, 0x10000).unwrap();
        for (index, page) in PAGES.iter().enumerate() {
            memory.write_u32(SEGMENTS + 8 * index as u32, 0).unwrap();
            memory
                .write_u32(SEGMENTS + 8 * index as u32 + 4, *page)
                .unwrap();
            memory
                .write_bytes(*page, &[index as u8 + 1; SEGMENT_BYTES])
                .unwrap();
        }
        memory.write_u64(OFFSET, 0x10).unwrap();
        let package = Arc::new(ContentVolume::default());
        let file = package.create("save.bin", false);
        let mut kernel = Kernel::default();
        let object = MEMORY + 0x8000;
        kernel.files.open.insert(
            object,
            OpenFile {
                volume: package.clone(),
                content: Some(package.clone()),
                writable: Some(file.clone()),
                path: "save.bin".into(),
                node: Node::File(file.clone()),
                position: 0,
                asynchronous: false,
                completion: None,
                enumeration: 0,
                enumeration_mask: None,
                enumeration_entries: None,
                enumeration_returned: 0,
            },
        );
        let handle = kernel.handles.insert(object);
        let length = SEGMENT_BYTES as u32 + 0x20;
        let mut state = ThreadState::default();
        for (index, value) in [handle, 0, 0, 0, 0, SEGMENTS, length, OFFSET]
            .into_iter()
            .enumerate()
        {
            state.gpr[3 + index] = value.into();
        }
        let (mut data, image) = (Default::default(), Default::default());
        let outcome = nt_write_file_gather(&mut Call {
            state: &mut state,
            memory: &mut memory,
            data: &mut data,
            kernel: &mut kernel,
            image: &image,
        });
        assert!(matches!(outcome, Ok(Outcome::Return(code)) if code == status::SUCCESS as u64));
        use frey_formats::storage::ReadAt;
        let written = file.read_vec(0, file.len() as usize).unwrap();
        let mut expected = vec![0; 0x10];
        expected.extend([1; SEGMENT_BYTES]);
        expected.extend([2; 0x20]);
        assert_eq!(written, expected);
    }

    #[test]
    fn a_package_file_can_be_dated_and_a_disc_file_cannot() {
        let mut memory = GuestMemory::new();
        memory.map(MEMORY, 0x10000).unwrap();
        let package = Arc::new(ContentVolume::default());
        let file = package.create("layer01.arch05", false);
        file.write_at(0, &[1, 2, 3]).unwrap();
        let mut kernel = Kernel::default();
        let (mut data, image) = (Default::default(), Default::default());
        for (index, (in_package, expected)) in [
            (true, status::SUCCESS),
            (false, status::MEDIA_WRITE_PROTECTED),
        ]
        .into_iter()
        .enumerate()
        {
            let object = MEMORY + 0x8000 + 0x100 * index as u32;
            kernel.files.open.insert(
                object,
                OpenFile {
                    volume: package.clone(),
                    content: in_package.then(|| package.clone()),
                    writable: in_package.then(|| file.clone()),
                    path: "layer01.arch05".into(),
                    node: Node::File(file.clone()),
                    position: 0,
                    asynchronous: false,
                    completion: None,
                    enumeration: 0,
                    enumeration_mask: None,
                    enumeration_entries: None,
                    enumeration_returned: 0,
                },
            );
            let handle = kernel.handles.insert(object);
            let mut state = ThreadState::default();
            let arguments = [
                handle,
                MEMORY,
                MEMORY + 0x100,
                BASIC_SIZE,
                FILE_BASIC_INFORMATION,
            ];
            for (index, value) in arguments.into_iter().enumerate() {
                state.gpr[3 + index] = value.into();
            }
            let outcome = nt_set_information_file(&mut Call {
                state: &mut state,
                memory: &mut memory,
                data: &mut data,
                kernel: &mut kernel,
                image: &image,
            });
            assert!(matches!(outcome, Ok(Outcome::Return(code)) if code == expected as u64));
        }
        assert_eq!(frey_formats::storage::ReadAt::len(&*file), 3);
    }
}
