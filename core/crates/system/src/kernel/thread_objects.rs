// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A handle needs a waitable header, but ObReferenceObjectByHandle gives the
//! title a readable KTHREAD. Keep unqueried exits small: Alone in the Dark
//! leaves thousands of worker handles open in the 16 MiB system data window.
//! Only the guest memory of a directly referenced object must stay at its address.

use super::handles::Handles;
use super::layout::thread;
use super::objects::{self, ObjectType};
use super::thread_block::ThreadBlock;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;
use frey_cpu::memory::{Memory, MemoryFault};
use frey_gpu::fast_hash::FastMap;

enum ThreadObject {
    /// Original KTHREAD, recycled together with its PCR and TLS.
    Block(usize),
    /// A signaled dispatcher header for handles used only to wait.
    Header { status: u32, id: u32, start: u32 },
    /// A KTHREAD restored on demand, recycled independently of the scheduler.
    Restored(usize),
}

use ThreadObject::{Block, Header, Restored};

#[derive(Default)]
pub(crate) struct ThreadObjects {
    objects: FastMap<u32, ThreadObject>,
    free_headers: Vec<u32>,
    free_threads: Vec<u32>,
}

impl ThreadObjects {
    pub fn register(&mut self, object: u32) {
        self.objects.insert(object, Block(0));
    }

    pub fn referenced(&self, object: u32) -> bool {
        matches!(self.objects.get(&object), Some(Block(n) | Restored(n)) if *n > 0)
    }

    /// Publish the code before signaling. A title may already hold a pointer
    /// obtained while the thread was running.
    pub fn exit(
        &mut self,
        memory: &mut GuestMemory,
        data: &mut SystemData,
        handles: &mut Handles,
        block: ThreadBlock,
        status: u32,
    ) -> Result<(), MemoryFault> {
        let object = block.kthread;
        memory.write_u32(object + thread::EXIT_STATUS, status)?;
        if !self.referenced(object) && handles.has_object(object) {
            let header = match self.free_headers.pop() {
                Some(address) => address,
                None => data.allocate(memory, objects::header::SIZE)?,
            };
            let start = memory.read_u32(object + thread::START_ADDRESS)?;
            objects::initialize(memory, header, ObjectType::Thread, 1)?;
            self.objects.insert(
                header,
                Header {
                    status,
                    id: block.id,
                    start,
                },
            );
            handles.repoint(object, header);
        }
        objects::set_signal_state(memory, object, 1)
    }

    /// On the first request for a pointer, move all aliases together. Header
    /// addresses never escape through the object API.
    pub fn expose(
        &mut self,
        memory: &mut GuestMemory,
        data: &mut SystemData,
        handles: &mut Handles,
        address: u32,
        process: u32,
    ) -> Result<u32, MemoryFault> {
        let Some(&Header { status, id, start }) = self.objects.get(&address) else {
            return Ok(address);
        };
        let object = match self.free_threads.pop() {
            Some(object) => {
                memory.write_bytes(object, &[0; thread::SIZE as usize])?;
                object
            }
            None => data.allocate(memory, thread::SIZE)?,
        };
        objects::initialize(memory, object, ObjectType::Thread, 1)?;
        memory.write_u32(object + thread::EXIT_STATUS, status)?;
        memory.write_u32(object + thread::THREAD_ID, id)?;
        memory.write_u32(object + thread::START_ADDRESS, start)?;
        memory.write_u32(object + thread::PROCESS, process)?;
        handles.repoint(address, object);
        self.objects.insert(object, Restored(0));
        self.last_handle_closed(address);
        Ok(object)
    }

    pub fn reference(&mut self, object: u32) {
        if let Some(Block(n) | Restored(n)) = self.objects.get_mut(&object) {
            *n += 1;
        }
    }

    pub fn dereference(&mut self, handles: &Handles, object: u32) {
        match self.objects.get_mut(&object) {
            Some(Restored(1)) if !handles.has_object(object) => self.recycle_thread(object),
            Some(Block(n) | Restored(n)) if *n > 0 => *n -= 1,
            _ => {}
        }
    }

    pub fn last_handle_closed(&mut self, object: u32) {
        match self.objects.get(&object) {
            Some(Header { .. }) => {
                self.objects.remove(&object);
                self.free_headers.push(object);
            }
            Some(Restored(0)) => self.recycle_thread(object),
            _ => {}
        }
    }

    fn recycle_thread(&mut self, object: u32) {
        self.objects.remove(&object);
        self.free_threads.push(object);
    }

    #[cfg(test)]
    pub fn is_header(&self, object: u32) -> bool {
        matches!(self.objects.get(&object), Some(Header { .. }))
    }
}
