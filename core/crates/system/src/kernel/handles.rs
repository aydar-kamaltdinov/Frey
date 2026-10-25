//! The handle table: handles name kernel objects (by their guest address) for Nt* functions.
//! Handle values look like the console's (high, multiples of 4) so they never collide with
//! small integers titles use as sentinels.

use std::collections::HashMap;

/// First handle value and spacing
const FIRST_HANDLE: u32 = 0xF800_0004;
const HANDLE_STEP: u32 = 4;
/// Pseudo-handles of the current thread and process (NtCurrentThread / NtCurrentProcess)
pub const CURRENT_THREAD: u32 = 0xFFFF_FFFE;
pub const CURRENT_PROCESS: u32 = 0xFFFF_FFFF;

pub struct Handles {
    next: u32,
    objects: HashMap<u32, u32>,
}

impl Default for Handles {
    fn default() -> Self {
        Self {
            next: FIRST_HANDLE,
            objects: HashMap::new(),
        }
    }
}

impl Handles {
    pub fn insert(&mut self, object: u32) -> u32 {
        let handle = self.next;
        self.next += HANDLE_STEP;
        self.objects.insert(handle, object);
        handle
    }

    pub fn object(&self, handle: u32) -> Option<u32> {
        self.objects.get(&handle).copied()
    }

    pub fn close(&mut self, handle: u32) -> bool {
        self.objects.remove(&handle).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_are_distinct_and_closable() {
        let mut handles = Handles::default();
        let a = handles.insert(0x1000);
        let b = handles.insert(0x2000);
        assert_ne!(a, b);
        assert_eq!(handles.object(b), Some(0x2000));
        assert!(handles.close(a));
        assert_eq!(handles.object(a), None);
    }
}
