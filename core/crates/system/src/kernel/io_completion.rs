// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Completion packets and worker slots are protected by the kernel lock.
//! A port is identified by its object address, shared by duplicate handles.

use std::collections::VecDeque;

use frey_cpu::memory::{Memory, MemoryFault};

use super::{objects, HashMap};
use crate::{hle::status, memory::GuestMemory};

#[derive(Clone, Copy)]
pub(crate) struct Binding {
    pub port: u32,
    pub key: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct Packet {
    pub key: u32,
    pub context: u32,
    pub status: u32,
    pub information: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outputs {
    pub key: u32,
    pub context: u32,
    pub io_status: u32,
}

struct Port {
    queue: VecDeque<Packet>,
    limit: u32,
    active: u32,
}

#[derive(Default)]
pub(crate) struct Ports {
    ports: HashMap<u32, Port>,
    /// A worker occupies a slot until it blocks, exits or changes ports.
    workers: HashMap<u32, u32>,
}

impl Ports {
    pub fn create(&mut self, object: u32, limit: u32) {
        self.ports.insert(
            object,
            Port {
                queue: VecDeque::new(),
                limit,
                active: 0,
            },
        );
    }

    pub fn contains(&self, object: u32) -> bool {
        self.ports.contains_key(&object)
    }

    pub fn close(&mut self, object: u32) {
        if self.ports.remove(&object).is_some() {
            self.workers.retain(|_, port| *port != object);
        }
    }

    pub fn release(&mut self, thread: u32) -> bool {
        if let Some(port) = self.workers.remove(&thread) {
            self.ports.get_mut(&port).unwrap().active -= 1;
            return true;
        }
        false
    }

    pub fn post(
        &mut self,
        memory: &mut GuestMemory,
        object: u32,
        packet: Packet,
    ) -> Result<(), MemoryFault> {
        // A read may finish after the last port handle was closed.
        if let Some(port) = self.ports.get_mut(&object) {
            port.queue.push_back(packet);
            objects::set_signal_state(memory, object, port.queue.len() as i32)?;
        }
        Ok(())
    }

    pub fn remove(
        &mut self,
        memory: &mut GuestMemory,
        object: u32,
        thread: u32,
        out: Outputs,
    ) -> Result<Option<u32>, MemoryFault> {
        let Some(port) = self.ports.get_mut(&object) else {
            return Ok(Some(status::INVALID_HANDLE));
        };
        let active = self.workers.get(&thread) == Some(&object);
        if !active && port.active >= port.limit {
            return Ok(None);
        }
        let Some(packet) = port.queue.front() else {
            return Ok(None);
        };
        if out.key != 0 {
            memory.write_u32(out.key, packet.key)?;
        }
        if out.context != 0 {
            memory.write_u32(out.context, packet.context)?;
        }
        memory.write_u32(out.io_status, packet.status)?;
        memory.write_u32(out.io_status + 4, packet.information)?;
        port.queue.pop_front();
        objects::set_signal_state(memory, object, port.queue.len() as i32)?;
        if !active {
            port.active += 1;
            self.workers.insert(thread, object);
        }
        Ok(Some(status::SUCCESS))
    }
}
