// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Virtual memory functions of xboxkrnl.exe.
//!
//! Calling convention seen in NFS: `NtAllocateVirtualMemory(PVOID* base, SIZE_T* size,
//! ULONG type, ULONG protect, ...)` — the NT function without the process handle and zero-bits
//! arguments. Base and size are in/out; the result is an NTSTATUS.

use super::super::status;
use super::super::{Call, Failure, Outcome};
use crate::kernel::virtual_memory::{PageSize, VirtualError};
use frey_cpu::memory::Memory;

/// Allocation type flags (NT winnt.h; LARGE_PAGES = 64 KiB pages on the Xbox 360)
mod allocation {
    pub const COMMIT: u32 = 0x0000_1000;
    pub const RESERVE: u32 = 0x0000_2000;
    pub const DECOMMIT: u32 = 0x0000_4000;
    pub const RELEASE: u32 = 0x0000_8000;
    pub const TOP_DOWN: u32 = 0x0010_0000;
    pub const LARGE_PAGES: u32 = 0x2000_0000;
}

/// Debugging (env FREY_VM_LOG=1): log every NtAllocate/FreeVirtualMemory call into kernel.log.
/// Off by default: titles call these tens of thousands of times under the kernel lock.
fn log_virtual_memory() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_VM_LOG").is_some())
}

fn status_of(error: VirtualError) -> u32 {
    match error {
        VirtualError::NoSpace => status::NO_MEMORY,
        VirtualError::NotReserved => status::MEMORY_NOT_ALLOCATED,
        VirtualError::Conflict => status::CONFLICTING_ADDRESSES,
    }
}

pub fn nt_allocate_virtual_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let base_pointer = call.argument_u32(0);
    let size_pointer = call.argument_u32(1);
    let kind = call.argument_u32(2);
    let requested_base = call.memory.read_u32(base_pointer)?;
    let requested_size = call.memory.read_u32(size_pointer)?;
    if kind & (allocation::COMMIT | allocation::RESERVE) == 0 || requested_size == 0 {
        return Ok(Outcome::Return(status::INVALID_PARAMETER as u64));
    }
    let page_size = if kind & allocation::LARGE_PAGES != 0 {
        PageSize::Large
    } else {
        PageSize::Small
    };
    let vm = &mut call.kernel.virtual_memory;
    // A commit without a base reserves too: only a commit at a given address needs an
    // existing reservation (VirtualAlloc, MEM_COMMIT; NFS MW's movie buffer, 82632D08)
    let reserves = kind & allocation::RESERVE != 0 || requested_base == 0;
    let base = if reserves {
        match vm.reserve(
            requested_base,
            requested_size,
            page_size,
            kind & allocation::TOP_DOWN != 0,
        ) {
            Ok(base) => base,
            Err(error) => return Ok(Outcome::Return(status_of(error) as u64)),
        }
    } else {
        requested_base
    };
    let (base, size) = if kind & allocation::COMMIT != 0 {
        match vm.commit(call.memory, base, requested_size) {
            Ok(range) => range,
            Err(error) => {
                call.kernel.log.push(format!(
                    "NtAllocateVirtualMemory: commit {base:08X}+{requested_size:#x} type {kind:08X} \
                     failed: {error:?} (lr {:08X})",
                    call.state.lr as u32
                ));
                return Ok(Outcome::Return(status_of(error) as u64));
            }
        }
    } else {
        (base, requested_size.next_multiple_of(page_size.bytes()))
    };
    call.memory.write_u32(base_pointer, base)?;
    call.memory.write_u32(size_pointer, size)?;
    if log_virtual_memory() {
        let thread = call.current_thread();
        call.kernel.log.push(format!(
            "virtual memory: allocate {base:08X}+{size:#x} type {kind:08X} by KTHREAD {thread:08X}"
        ));
    }
    call.kernel
        .virtual_memory
        .set_protect(base, call.argument_u32(3));
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// MmQueryAddressProtect(address) → PAGE_* protection, 0 when unmapped. NFS (826A0340) tests
/// PAGE_NOCACHE | PAGE_WRITECOMBINE to decide whether memory is cached.
pub fn mm_query_address_protect(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(0);
    if !call.memory.is_mapped(address) {
        return Ok(Outcome::Return(0));
    }
    let protect = call
        .kernel
        .physical_allocations
        .range(..=address)
        .next_back()
        .filter(|(&start, (size, _))| address < start + size)
        .map(|(_, (_, protect))| *protect)
        .or_else(|| {
            call.kernel
                .virtual_memory
                .region_of(address)
                .map(|(_, region)| region.protect)
        })
        .unwrap_or(PAGE_READWRITE);
    Ok(Outcome::Return(protect as u64))
}

/// PAGE_READWRITE (winnt.h)
const PAGE_READWRITE: u32 = 0x04;
/// MEMORY_BASIC_INFORMATION (winnt.h, 32-bit, 28 bytes): base, allocation base, allocation
/// protect, region size, state, protect, type
const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_FREE: u32 = 0x1_0000;
const MEM_PRIVATE: u32 = 0x2_0000;
const QUERY_PAGE: u32 = 0x1000;

/// NtQueryVirtualMemory(address, MEMORY_BASIC_INFORMATION*, ?): the allocation (virtual or
/// physical) around `address`, and the run of pages from its page on that are alike committed
/// (mapped) or only reserved; outside any allocation a free page (Forza Horizon 2's
/// VirtualQuery, 831D6D38)
pub fn nt_query_virtual_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let (address, out) = (call.argument_u32(0), call.argument_u32(1));
    let page = address & !(QUERY_PAGE - 1);
    let physical = call
        .kernel
        .physical_allocations
        .range(..=address)
        .next_back()
        .filter(|(&start, (size, _))| address < start + size)
        .map(|(&start, &(size, protect))| (start, size, protect));
    let allocation = physical.or_else(|| {
        call.kernel
            .virtual_memory
            .region_of(address)
            .map(|(start, region)| (start, region.size, region.protect))
    });
    let fields = match allocation {
        Some((start, size, protect)) => {
            let committed = call.memory.is_mapped(page);
            let end = start + size;
            let mut run_end = page + QUERY_PAGE;
            while run_end < end && call.memory.is_mapped(run_end) == committed {
                run_end += QUERY_PAGE;
            }
            let state = if committed { MEM_COMMIT } else { MEM_RESERVE };
            [
                page,
                start,
                protect,
                run_end - page,
                state,
                if committed { protect } else { 0 },
                MEM_PRIVATE,
            ]
        }
        None => [page, 0, 0, QUERY_PAGE, MEM_FREE, 0, 0],
    };
    for (index, value) in fields.iter().enumerate() {
        call.memory.write_u32(out + 4 * index as u32, *value)?;
    }
    Ok(Outcome::Return(status::SUCCESS as u64))
}

pub fn nt_free_virtual_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let base_pointer = call.argument_u32(0);
    let size_pointer = call.argument_u32(1);
    let kind = call.argument_u32(2);
    let base = call.memory.read_u32(base_pointer)?;
    let size = call.memory.read_u32(size_pointer)?;
    let vm = &mut call.kernel.virtual_memory;
    let result = if kind & allocation::RELEASE != 0 {
        vm.release(call.memory, base).map(|freed| (base, freed))
    } else if kind & allocation::DECOMMIT != 0 {
        vm.decommit(call.memory, base, size)
    } else {
        return Ok(Outcome::Return(status::INVALID_PARAMETER as u64));
    };
    match result {
        Ok((freed_base, freed_size)) => {
            if log_virtual_memory() {
                let thread = call.current_thread();
                call.kernel.log.push(format!(
                    "virtual memory: free {freed_base:08X}+{freed_size:#x} type {kind:08X} (asked {base:08X}+{size:#x}) by KTHREAD {thread:08X}"
                ));
            }
            let (base, size) = (freed_base, freed_size);
            call.memory.write_u32(base_pointer, base)?;
            call.memory.write_u32(size_pointer, size)?;
            Ok(Outcome::Return(status::SUCCESS as u64))
        }
        Err(error) => Ok(Outcome::Return(status_of(error) as u64)),
    }
}

/// MmSetAddressProtect(address, size, protect): page protection is not modelled (every
/// mapped page is readable, writable and executable), so the change is accepted (no result).
pub fn mm_set_address_protect(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("MmSetAddressProtect: accepted, page protection not modelled");
    Ok(Outcome::Return(0))
}

/// NtProtectVirtualMemory(PVOID* base, SIZE* size, new protection, ULONG* old protection, 0)
/// (no process handle on the console: Fable II's call, 82CBBB80): the region's protection is
/// recorded and the old one returned; page protection itself is not modelled (every mapped
/// page stays readable, writable, executable)
pub fn nt_protect_virtual_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let (base_pointer, protect, old_out) = (
        call.argument_u32(0),
        call.argument_u32(2),
        call.argument_u32(3),
    );
    let base = call.memory.read_u32(base_pointer)?;
    let old = call
        .kernel
        .virtual_memory
        .region_of(base)
        .map_or(PAGE_READWRITE, |(_, region)| region.protect);
    call.kernel.virtual_memory.set_protect(base, protect);
    if old_out != 0 {
        call.memory.write_u32(old_out, old)?;
    }
    call.kernel
        .note_once("NtProtectVirtualMemory: protection recorded, not enforced");
    Ok(Outcome::Return(status::SUCCESS as u64))
}
