// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Whole-part eviction and far-branch veneer management in the 256 MiB shared executable arena.
//! The compiler appends to one part and reserves one for the next rotation. Older generations
//! with fewer recent dispatch samples are reclaimed first. Unused parts are selected before live
//! ones. A worker contributes samples when filling its own lookup table; direct links between
//! compiled blocks carry no sampling instructions.
//!
//! Far-branch veneers (`> ±128 MiB`):
//! - Direct ARM64 `B imm26` instructions span `±128 MiB`. When a link site in one half of the
//!   256 MiB ring jumps to a block in the opposite half whose entry is beyond `±128 MiB`, the
//!   ring allocates a 16-byte veneer in the caller's outer 2 MiB veneer pool (`L` or `U`),
//!   deduplicated per target guest `pc` and half (`veneers`).
//! - The 16-byte veneer loads `entry` into `x16` (`IP0`, scratch and dead at
//!   every chained block entry) and branches via `BR x16`, with instruction-cache maintenance
//!   completed before patching the caller's single 32-bit `B` instruction.
//! - Unlinking restores the caller's single 32-bit `B` to its own cold lookup. Freed veneer
//!   slots are retired behind `drop_epoch` (`VeneerPool::retiring`) and reused only after
//!   `workers_left(cache, epoch)` confirms no worker could still be executing inside the veneer.
//!
//! Dropping a part, compiler thread only (`drop_part`):
//! 1. every block of the part leaves the block table (its slot goes back to empty: the next
//!    worker that needs it requests it again);
//! 2. every direct or veneered jump from another part into those blocks is unlinked: its `B`
//!    goes back to the original branch to the cold lookup, and waits to be linked
//!    to the block once it is compiled again;
//! 3. the drop epoch goes up. A worker clears its lookup cache when it sees a new epoch
//!    (between two blocks run from the run loop) and says so (`SharedInner::workers`).
//! The part's memory (and any veneers targeting its blocks) is written again only when every
//! worker has seen that epoch or is out of generated code (`workers_left`).

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use frey_hash::{FastMap, FastSet};

use super::super::arm64;
use super::super::exec_memory::{ExecMemory, RING_PARTS};
use super::{CodeArena, SharedInner};
use crate::memory::Memory;

/// A worker out of generated code (`SharedInner::workers`): it clears its lookup cache before
/// it runs code again
pub(super) const OUTSIDE: u64 = u64::MAX;
/// One diagnostic if reclaiming a part stalls compilation. The log threshold
/// never authorizes reuse. Only worker progress or shutdown ends the wait.
const SLOW_LEAVE_WARNING: Duration = Duration::from_millis(50);

/// Scratch register `IP0` (`x16`), dead at `entry` (`translate::host::CALL`).
const VENEER_REG: arm64::Reg = 16;

/// A direct jump in generated code (a B at `at`), in part `part` of generation `generation`
#[derive(Clone, Copy)]
struct Site {
    at: usize,
    /// The caller's relocated B, saved before the first link and kept across relinks.
    fallback: u32,
    // Share a machine word with the instruction on 64-bit hosts.
    part: u32,
    generation: u64,
}

#[derive(Default)]
struct VeneerPool {
    next_slot: usize,
    free: Vec<usize>,
    /// `(drop_epoch, slots)` waiting for `workers_left(cache, drop_epoch)` before reuse.
    retiring: VecDeque<(u64, Vec<usize>)>,
}

impl VeneerPool {
    fn reclaim<M: Memory + Send + 'static>(&mut self, cache: &SharedInner<M>) {
        while let Some(&(epoch, _)) = self.retiring.front() {
            if !workers_left(cache, epoch) {
                break;
            }
            let (_, slots) = self.retiring.pop_front().expect("checked front");
            self.free.extend(slots);
        }
    }

    fn allocate<M: Memory + Send + 'static>(
        &mut self,
        cache: &SharedInner<M>,
        capacity: usize,
    ) -> Option<usize> {
        self.reclaim(cache);
        if let Some(slot) = self.free.pop() {
            return Some(slot);
        }
        if self.next_slot < capacity {
            let slot = self.next_slot;
            self.next_slot += 1;
            return Some(slot);
        }
        None
    }

    fn retire(&mut self, epoch: u64, slots: Vec<usize>) {
        if !slots.is_empty() {
            self.retiring.push_back((epoch, slots));
        }
    }
}

struct Part {
    /// Blocks placed here: guest pc and entry
    blocks: Vec<(u32, usize)>,
    /// Goes up when the part is dropped: its link sites are void from then on
    generation: u64,
    /// When the part was begun (`trace::now_nanos`) and the guest instructions placed in it
    began: u64,
    instructions: u64,
    /// Rotation when this generation was opened. Zero denotes a never-opened part.
    opened: u64,
    /// Decayed dispatch samples over recent rotations.
    samples: u64,
    /// Dropped and not written again yet: the drop epoch the workers must have seen first
    leaving: Option<u64>,
}

pub(super) struct Ring {
    parts: Vec<Part>,
    /// Already detached, or never used. No other part may be overwritten.
    spare: usize,
    pub(super) rotation: u64,
    /// Link sites waiting for a block at a guest pc, and sites jumping into a placed block
    waiting: FastMap<u32, Vec<Site>>,
    linked: FastMap<u32, Vec<Site>>,
    /// Per target `pc`, optional `[lower_slot, upper_slot]` veneers shared by far callers.
    veneers: FastMap<u32, [Option<usize>; 2]>,
    veneer_pools: [VeneerPool; 2],
    /// Guest pcs of dropped blocks: placing one again is a regeneration (bounded by the
    /// title's distinct code; emptied with a fresh arena)
    dropped_pcs: FastSet<u32>,
    pub regenerated: u64,
    pub regenerated_instructions: u64,
    pub dropped_blocks: u64,
    pub dropped_parts: u64,
    /// Regenerations counted at the last part drop (the log says how many came since)
    regenerated_at_drop: u64,
}

impl Ring {
    pub(super) fn new() -> Self {
        Ring {
            rotation: 1,
            spare: 1,
            parts: (0..RING_PARTS)
                .map(|index| Part {
                    blocks: Vec::new(),
                    generation: 0,
                    began: super::super::trace::now_nanos(),
                    instructions: 0,
                    opened: u64::from(index == 0),
                    samples: 0,
                    leaving: None,
                })
                .collect(),
            waiting: FastMap::default(),
            linked: FastMap::default(),
            veneers: FastMap::default(),
            veneer_pools: std::array::from_fn(|_| VeneerPool::default()),
            dropped_pcs: FastSet::default(),
            regenerated: 0,
            regenerated_instructions: u64::default(),
            dropped_blocks: 0,
            dropped_parts: 0,
            regenerated_at_drop: 0,
        }
    }

    /// A ring for a fresh arena: nothing placed, the counts kept
    pub(super) fn fresh(&self) -> Self {
        Ring {
            regenerated: self.regenerated,
            regenerated_instructions: self.regenerated_instructions,
            dropped_blocks: self.dropped_blocks,
            dropped_parts: self.dropped_parts,
            regenerated_at_drop: self.regenerated_at_drop,
            ..Ring::new()
        }
    }

    fn valid(&self, site: &Site) -> bool {
        self.parts[site.part as usize].generation == site.generation
    }

    fn select_spare(&self, samples: &[std::sync::atomic::AtomicU64; RING_PARTS]) -> usize {
        // Give newly opened generations time to accumulate samples. Otherwise a
        // just-filled part can be repeatedly detached before it ever registers use.
        let rotation = self.rotation + 1;
        (0..RING_PARTS)
            .filter(|&i| i != self.spare)
            .min_by_key(|&i| {
                let part = &self.parts[i];
                let recent = samples[i].load(Ordering::Relaxed);
                (
                    part.opened != 0,
                    rotation - part.opened < (RING_PARTS / 2) as u64,
                    (part.samples / 2).saturating_add(recent),
                    part.opened,
                )
            })
            .expect("at least two code parts")
    }

    /// Opens the reserved part and prepares another. Background translation stops
    /// before detaching live code. Reuse waits for workers in the old generation.
    pub(super) fn advance<M: Memory + Send + 'static>(
        &mut self,
        cache: &SharedInner<M>,
        arena: &CodeArena<M>,
        may_drop: bool,
    ) -> bool {
        let next = self.spare;
        let rotation = self.rotation + 1;
        let victim = self.select_spare(&arena.dispatch_samples);
        if !may_drop && !self.parts[victim].blocks.is_empty() {
            return false;
        }
        if let Some(epoch) = self.parts[next].leaving {
            if !wait_for_workers(cache, epoch, next) {
                return false;
            }
            self.parts[next].leaving = None;
        }
        for pool in &mut self.veneer_pools {
            pool.reclaim(cache);
        }
        for (i, part) in self.parts.iter_mut().enumerate() {
            let recent = arena.dispatch_samples[i].swap(0, Ordering::Relaxed);
            part.samples = (part.samples / 2).saturating_add(recent);
        }
        arena.fault_sites.clear_part(next);
        // SAFETY: the compiler is the sole writer and the old workers have left.
        unsafe { &mut *arena.code.get() }.begin_part(next);
        let part = &mut self.parts[next];
        part.began = super::super::trace::now_nanos();
        part.instructions = 0;
        part.opened = rotation;
        part.samples = 0;
        self.rotation = rotation;
        self.spare = victim;
        super::super::usage::opened_part(next);
        if !self.parts[victim].blocks.is_empty() {
            self.drop_part(cache, arena, victim);
        }
        true
    }

    /// Links `at` to `(target_pc, entry)`, either directly via `B imm26` or through a shared
    /// per-half 16-byte veneer when `entry` lies beyond `±128 MiB`.
    fn link_site<M: Memory + Send + 'static>(
        &mut self,
        cache: &SharedInner<M>,
        code: &mut ExecMemory,
        at: usize,
        target_pc: u32,
        entry: usize,
    ) {
        let into = entry as u64;
        if let Some(word) = arm64::Branch::Always.encode((into as i64 - at as i64) / 4) {
            code.patch_instruction(at as *const u8, word);
            return;
        }
        let upper = code.is_upper_half(at);
        let half = usize::from(upper);
        let slot = match self.veneers.get(&target_pc).and_then(|slots| slots[half]) {
            Some(slot) => slot,
            None => {
                let Some(slot) = self.veneer_pools[half].allocate(cache, code.veneer_capacity())
                else {
                    return;
                };
                let veneer = code.veneer_address(upper, slot);
                code.write_veneer(veneer, &encode_veneer(into));
                self.veneers.entry(target_pc).or_default()[half] = Some(slot);
                slot
            }
        };
        let veneer = code.veneer_address(upper, slot);
        let word = arm64::Branch::Always
            .encode((veneer as i64 - at as i64) / 4)
            .expect("veneer in caller's half must fit B imm26");
        code.patch_instruction(at as *const u8, word);
    }

    /// A block was placed at `entry` in the current part: counted, and its link sites linked
    /// where their targets are placed (else they wait for them); the sites waiting for it
    /// are linked to it. Each site supplies its address, guest target and original B.
    pub(super) fn placed<M: Memory + Send + 'static>(
        &mut self,
        cache: &SharedInner<M>,
        arena: &CodeArena<M>,
        pc: u32,
        entry: usize,
        instructions: usize,
        sites: impl Iterator<Item = (usize, u32, u32)>,
    ) {
        debug_assert!(!self.veneers.contains_key(&pc));
        // SAFETY: the compiler thread (the caller) is the sole writer to `code`
        let code = unsafe { &mut *arena.code.get() };
        let current = code.part();
        let generation = self.parts[current].generation;
        let part = &mut self.parts[current];
        part.blocks.push((pc, entry));
        part.instructions += instructions as u64;
        if self.dropped_pcs.remove(&pc) {
            self.regenerated += 1;
            self.regenerated_instructions += instructions as u64;
        }
        for (at, target, fallback) in sites {
            let site = Site {
                at,
                fallback,
                part: u32::try_from(current).expect("ring part fits in u32"),
                generation,
            };
            let slot = if target == pc {
                entry
            } else {
                arena.load_slot(target)
            };
            if slot >= 4 {
                self.link_site(cache, code, at, target, slot);
                self.linked.entry(target).or_default().push(site);
            } else {
                self.waiting.entry(target).or_default().push(site);
            }
        }
        if let Some(waiting) = self.waiting.remove(&pc) {
            let mut linked = Vec::new();
            for site in waiting {
                if self.valid(&site) {
                    self.link_site(cache, code, site.at, pc, entry);
                    linked.push(site);
                }
            }
            self.linked.entry(pc).or_default().extend(linked);
        }
    }

    /// Drops part `part`: its blocks leave the block table, the jumps into them are unlinked,
    /// the workers are told (the drop epoch); its memory and veneers are written again once
    /// they left it
    fn drop_part<M: Memory + Send + 'static>(
        &mut self,
        cache: &SharedInner<M>,
        arena: &CodeArena<M>,
        part: usize,
    ) {
        // SAFETY: the compiler thread (the caller) is the sole writer to `code`
        let code = unsafe { &mut *arena.code.get() };
        let blocks = std::mem::take(&mut self.parts[part].blocks);
        // Its own sites are void from here on
        self.parts[part].generation += 1;
        let mut retired_veneers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for &(pc, entry) in &blocks {
            arena.clear_slot(pc, entry);
            self.dropped_pcs.insert(pc);
            if let Some(slots) = self.veneers.remove(&pc) {
                for (half, slot) in slots.into_iter().enumerate() {
                    if let Some(slot) = slot {
                        retired_veneers[half].push(slot);
                    }
                }
            }
            if let Some(sites) = self.linked.remove(&pc) {
                let mut unlinked = Vec::new();
                for site in sites {
                    if self.valid(&site) {
                        code.patch_instruction(site.at as *const u8, site.fallback);
                        unlinked.push(site);
                    }
                }
                if !unlinked.is_empty() {
                    self.waiting.entry(pc).or_default().extend(unlinked);
                }
            }
        }
        // Void sites (of dropped parts) are forgotten now and then
        let generations: Vec<u64> = self.parts.iter().map(|part| part.generation).collect();
        let still = |site: &Site| generations[site.part as usize] == site.generation;
        self.waiting.retain(|_, sites| {
            sites.retain(still);
            !sites.is_empty()
        });
        self.linked.retain(|_, sites| {
            sites.retain(still);
            !sites.is_empty()
        });
        let epoch = cache.drop_epoch.fetch_add(1, Ordering::SeqCst) + 1;
        for (half, slots) in retired_veneers.into_iter().enumerate() {
            self.veneer_pools[half].retire(epoch, slots);
        }
        self.parts[part].leaving = Some(epoch);
        self.dropped_blocks += blocks.len() as u64;
        self.dropped_parts += 1;
        let now = super::super::trace::now_nanos();
        let since = self.regenerated - self.regenerated_at_drop;
        self.regenerated_at_drop = self.regenerated;
        eprintln!(
            "jit: code part {part} dropped at {:.1} s (ring full; drop {}): it lived {:.1} s, {} blocks of {} guest instructions; {} blocks compiled again after a drop so far ({since} since the last drop, {} guest instructions in all)",
            now as f64 / 1e9,
            self.dropped_parts,
            now.saturating_sub(self.parts[part].began) as f64 / 1e9,
            blocks.len(),
            self.parts[part].instructions,
            self.regenerated,
            self.regenerated_instructions,
        );
        super::super::usage::dropped_part(part, blocks.len());
    }
}

/// Encodes a 16-byte ARM64 far-branch veneer jumping to `into` via `x16` (`IP0`).
fn encode_veneer(into: u64) -> [u32; 4] {
    if into >> 48 == 0 {
        [
            arm64::movz(true, VENEER_REG, into as u32, 0),
            arm64::movk(true, VENEER_REG, (into >> 16) as u32, 1),
            arm64::movk(true, VENEER_REG, (into >> 32) as u32, 2),
            arm64::br(VENEER_REG),
        ]
    } else {
        [
            arm64::ldr_x_literal(VENEER_REG, 8),
            arm64::br(VENEER_REG),
            into as u32,
            (into >> 32) as u32,
        ]
    }
}

/// Whether every worker saw drop epoch `epoch` or is out of generated code
fn workers_left<M: Memory + Send + 'static>(cache: &SharedInner<M>, epoch: u64) -> bool {
    cache
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .iter()
        .all(|seen| {
            let seen = seen.load(Ordering::SeqCst);
            seen == OUTSIDE || seen >= epoch
        })
}

/// Waits until every worker left the code of a part dropped at `epoch`; false if the cache
/// shuts down first. Asleep meanwhile: a worker that leaves generated code or sees the new
/// epoch wakes it (`SharedInner::left`, asked for through `leave_waiting`)
pub(super) fn wait_for_workers<M: Memory + Send + 'static>(
    cache: &SharedInner<M>,
    epoch: u64,
    part: usize,
) -> bool {
    let began = Instant::now();
    let mut said = false;
    cache.leave_waiting.store(true, Ordering::SeqCst);
    let mut queue = cache.lock_queue();
    // A worker wakes the compiler under the queue lock: the check below and the sleep after
    // it cannot miss a wake between them
    let left = loop {
        if queue.shutdown {
            break false;
        }
        if workers_left(cache, epoch) {
            break true;
        }
        let waited = began.elapsed();
        if waited >= SLOW_LEAVE_WARNING && !said {
            said = true;
            eprintln!(
                "warning: jit: compiling waits for a worker still in the old code of part {part} ({} ms so far)",
                waited.as_millis()
            );
        }
        queue = if said {
            cache
                .left
                .wait(queue)
                .unwrap_or_else(|poison| poison.into_inner())
        } else {
            cache
                .left
                .wait_timeout(queue, SLOW_LEAVE_WARNING - waited)
                .unwrap_or_else(|poison| poison.into_inner())
                .0
        };
    };
    drop(queue);
    cache.leave_waiting.store(false, Ordering::SeqCst);
    if said && left {
        eprintln!(
            "jit: the workers left part {part} after {} ms",
            began.elapsed().as_millis()
        );
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn unused_then_cold_generations_are_preferred() {
        let mut ring = Ring::new();
        let samples = std::array::from_fn(|_| AtomicU64::new(0));
        assert_eq!(
            ring.select_spare(&samples),
            2,
            "parts 0 and 1 are in use or reserved"
        );

        ring.rotation = RING_PARTS as u64;
        ring.spare = RING_PARTS - 1;
        for (i, part) in ring.parts.iter_mut().enumerate() {
            part.opened = (i + 1) as u64;
        }
        assert_eq!(
            ring.select_spare(&samples),
            0,
            "equal scores retire the oldest"
        );
        samples[0].store(40, Ordering::Relaxed);
        ring.parts[1].samples = 80;
        assert_eq!(
            ring.select_spare(&samples),
            2,
            "preserve both current and recent activity"
        );
        for counter in &samples[..RING_PARTS / 2 + 1] {
            counter.store(50, Ordering::Relaxed);
        }
        assert_eq!(
            ring.select_spare(&samples),
            0,
            "a young unsampled part gets time to mature"
        );
    }

    #[test]
    fn veneer_encodings_cover_48bit_and_full_64bit_addresses() {
        let low = encode_veneer(0x0000_7fff_dead_beef);
        assert_eq!(low[0], arm64::movz(true, VENEER_REG, 0xbeef, 0));
        assert_eq!(low[1], arm64::movk(true, VENEER_REG, 0xdead, 1));
        assert_eq!(low[2], arm64::movk(true, VENEER_REG, 0x7fff, 2));
        assert_eq!(low[3], arm64::br(VENEER_REG));

        let high = encode_veneer(0x0102_0304_0506_0708);
        assert_eq!(high[0], arm64::ldr_x_literal(VENEER_REG, 8));
        assert_eq!(high[1], arm64::br(VENEER_REG));
        assert_eq!(high[2], 0x0506_0708);
        assert_eq!(high[3], 0x0102_0304);
    }
}
