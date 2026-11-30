// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The guest memory of a thread: stack, PCR and KTHREAD, filled as `layout` describes.
//!
//! The stack is the caller's (`system::create_thread` takes it from the title's virtual memory,
//! released when the thread exits); PCR, KTHREAD and the TLS block come from the system data,
//! or are an exited thread's, made new (`system::create_thread` picks them).

use frey_cpu::memory::{Memory, MemoryFault};

use super::layout::{pcr, process_type, thread};
use super::tls::TlsLayout;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

#[derive(Clone, Copy, Debug)]
pub struct ThreadBlock {
    pub pcr: u32,
    pub kthread: u32,
    pub stack_base: u32,
    pub stack_limit: u32,
    pub id: u32,
    pub tls_data: u32,
}

impl ThreadBlock {
    /// The thread's blocks around the stack `[stack_limit, stack_limit + stack_size)`, mapped
    /// and zeroed by the caller; PCR, KTHREAD and TLS block are `spare`'s when given (an exited
    /// thread's, cleared here), else new
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        memory: &mut GuestMemory,
        data: &mut SystemData,
        spare: Option<ThreadBlock>,
        stack_limit: u32,
        stack_size: u32,
        id: u32,
        start_address: u32,
        tls: &TlsLayout,
    ) -> Result<Self, MemoryFault> {
        let stack_base = stack_limit + stack_size;
        let (pcr_address, kthread, tls_data) = match spare {
            Some(spare) => {
                memory.write_bytes(spare.pcr, &[0; pcr::SIZE as usize])?;
                memory.write_bytes(spare.kthread, &[0; thread::SIZE as usize])?;
                tls.fill_block(memory, spare.tls_data)?;
                (spare.pcr, spare.kthread, spare.tls_data)
            }
            None => (
                data.allocate(memory, pcr::SIZE)?,
                data.allocate(memory, thread::SIZE)?,
                tls.create_block(memory, data)?,
            ),
        };
        memory.write_u32(pcr_address + pcr::TLS_DATA, tls_data)?;
        memory.write_u32(kthread + thread::TLS_DATA, tls_data)?;

        memory.write_u32(pcr_address + pcr::STACK_BASE, stack_base)?;
        memory.write_u32(pcr_address + pcr::STACK_LIMIT, stack_limit)?;
        memory.write_u32(pcr_address + pcr::CURRENT_THREAD, kthread)?;

        memory.write_u32(kthread + thread::STACK_BASE, stack_base)?;
        memory.write_u32(kthread + thread::STACK_LIMIT, stack_limit)?;
        memory.write_u8(kthread + thread::CREATE_PROCESS_TYPE, process_type::USER)?;
        memory.write_u8(kthread + thread::CURRENT_PROCESS_TYPE, process_type::USER)?;
        memory.write_u32(kthread + thread::THREAD_ID, id)?;
        memory.write_u32(kthread + thread::START_ADDRESS, start_address)?;
        Ok(Self {
            pcr: pcr_address,
            kthread,
            stack_base,
            stack_limit,
            id,
            tls_data,
        })
    }
}
