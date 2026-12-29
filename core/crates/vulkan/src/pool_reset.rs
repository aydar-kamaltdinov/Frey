// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Resets finished slots' command and descriptor pools on a thread of its own. Adreno's
//! vkResetCommandPool frees kernel objects per pass recorded: 10 % of the GPU thread in Forza
//! Horizon 2's level, work the emulated frame does not need to wait for.
//!
//! A slot goes back into use only after its reset finished (`PoolResetter::wait`), so the
//! pools are never touched by two threads at once, as Vulkan requires.

use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use ash::vk;

/// What the thread published: resets done, the first failure
#[derive(Default)]
struct Progress {
    done: u64,
    failure: Option<String>,
}

#[derive(Default)]
struct Shared {
    progress: Mutex<Progress>,
    changed: Condvar,
}

pub(crate) struct PoolResetter {
    sender: Option<Sender<(vk::CommandPool, Option<vk::DescriptorPool>)>>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<Shared>,
    requested: u64,
}

fn reset(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    descriptor_pool: Option<vk::DescriptorPool>,
) -> Result<(), vk::Result> {
    // SAFETY: the slot's submission finished and the slot stays out of use until `wait`
    unsafe {
        device.reset_command_pool(command_pool, vk::CommandPoolResetFlags::empty())?;
        match descriptor_pool {
            Some(pool) => device.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty()),
            None => Ok(()),
        }
    }
}

impl PoolResetter {
    pub(crate) fn new(device: ash::Device) -> Self {
        let (sender, receiver) = channel::<(vk::CommandPool, Option<vk::DescriptorPool>)>();
        let shared = Arc::new(Shared::default());
        let published = shared.clone();
        let thread = std::thread::Builder::new()
            .name("frey-pool-reset".into())
            .spawn(move || {
                for (command_pool, descriptor_pool) in receiver {
                    let result = reset(&device, command_pool, descriptor_pool);
                    let mut progress = published.progress.lock().unwrap_or_else(|p| p.into_inner());
                    progress.done += 1;
                    if let Err(error) = result {
                        progress
                            .failure
                            .get_or_insert_with(|| format!("pool reset: {error}"));
                    }
                    published.changed.notify_all();
                }
            })
            .expect("pool reset thread");
        Self {
            sender: Some(sender),
            thread: Some(thread),
            shared,
            requested: 0,
        }
    }

    /// Queues the reset of a finished slot's command pool, and of its descriptor pool when
    /// its sets are not kept; the ticket to `wait` for
    pub(crate) fn request(
        &mut self,
        command_pool: vk::CommandPool,
        descriptor_pool: Option<vk::DescriptorPool>,
    ) -> u64 {
        self.requested += 1;
        let sender = self.sender.as_ref().expect("resetter running");
        sender
            .send((command_pool, descriptor_pool))
            .expect("reset thread alive");
        self.requested
    }

    /// Simulate a failed pool reset without invalidating live Vulkan objects.
    #[cfg(test)]
    pub(crate) fn inject_failure(&self) {
        self.shared.progress.lock().unwrap().failure = Some("injected pool reset failure".into());
    }

    /// Returns once the reset of `ticket` (and those before it) finished
    pub(crate) fn wait(&self, ticket: u64) -> Result<(), String> {
        let mut progress = self
            .shared
            .progress
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        while progress.done < ticket {
            progress = self
                .shared
                .changed
                .wait(progress)
                .unwrap_or_else(|p| p.into_inner());
        }
        progress.failure.clone().map_or(Ok(()), Err)
    }

    /// Finishes the queued resets and ends the thread (before the pools are destroyed)
    pub(crate) fn finish(&mut self) {
        self.sender = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for PoolResetter {
    fn drop(&mut self) {
        self.finish();
    }
}
