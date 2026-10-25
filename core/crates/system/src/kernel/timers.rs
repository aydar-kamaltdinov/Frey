//! Kernel timers: objects that become signaled at a due time, optionally every `period`.
//! A KTIMER is a dispatcher object in guest memory (`objects`); this list keeps when each armed
//! timer fires. The scheduler fires due timers before it re-checks waits.

use frey_cpu::memory::MemoryFault;

use super::objects;
use crate::memory::GuestMemory;

/// FILETIME ticks per millisecond (timer periods are in milliseconds)
pub const TICKS_PER_MILLISECOND: u64 = 10_000;

#[derive(Clone, Copy, Debug)]
struct Armed {
    timer: u32,
    due: u64,
    period_ticks: u64,
}

#[derive(Default)]
pub struct Timers {
    armed: Vec<Armed>,
}

impl Timers {
    /// Arms `timer` to fire at `due` (FILETIME), then every `period_ms` if non-zero.
    pub fn arm(&mut self, timer: u32, due: u64, period_ms: u32) {
        self.cancel(timer);
        self.armed.push(Armed {
            timer,
            due,
            period_ticks: period_ms as u64 * TICKS_PER_MILLISECOND,
        });
    }

    /// Disarms `timer`; true if it was armed.
    pub fn cancel(&mut self, timer: u32) -> bool {
        let before = self.armed.len();
        self.armed.retain(|armed| armed.timer != timer);
        self.armed.len() != before
    }

    /// Signals every timer due at `now`; periodic ones are re-armed.
    pub fn fire(&mut self, memory: &mut GuestMemory, now: u64) -> Result<(), MemoryFault> {
        for armed in &mut self.armed {
            if armed.due > now {
                continue;
            }
            objects::set_signal_state(memory, armed.timer, 1)?;
            if armed.period_ticks > 0 {
                while armed.due <= now {
                    armed.due += armed.period_ticks;
                }
            }
        }
        self.armed
            .retain(|armed| armed.due > now || armed.period_ticks > 0);
        Ok(())
    }

    pub fn earliest(&self) -> Option<u64> {
        self.armed.iter().map(|armed| armed.due).min()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::objects::ObjectType;

    const TIMER: u32 = 0xA000_1000;

    #[test]
    fn periodic_timers_rearm() {
        let mut memory = GuestMemory::new();
        objects::initialize(&mut memory, TIMER, ObjectType::SynchronizationTimer, 0).unwrap();
        let mut timers = Timers::default();
        timers.arm(TIMER, 100, 1);
        timers.fire(&mut memory, 50).unwrap();
        assert_eq!(objects::signal_state(&mut memory, TIMER).unwrap(), 0);
        timers.fire(&mut memory, 100).unwrap();
        assert_eq!(objects::signal_state(&mut memory, TIMER).unwrap(), 1);
        assert_eq!(timers.earliest(), Some(100 + TICKS_PER_MILLISECOND));
    }

    #[test]
    fn one_shot_timers_disarm_after_firing() {
        let mut memory = GuestMemory::new();
        objects::initialize(&mut memory, TIMER, ObjectType::NotificationTimer, 0).unwrap();
        let mut timers = Timers::default();
        timers.arm(TIMER, 10, 0);
        timers.fire(&mut memory, 10).unwrap();
        assert_eq!(timers.earliest(), None);
    }
}
