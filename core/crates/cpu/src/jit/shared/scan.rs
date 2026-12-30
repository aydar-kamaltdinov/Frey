// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Indexed first-match searches for repeated VMX point tests while the shared JIT is
//! compiling. Enter only after a real, complete miss has taken the back edge.
//! The hit, end of scan, partial iterations and any restart stay in guest code.

mod index;
mod pattern;
#[cfg(test)]
mod tests;

use crate::{
    interpreter::{scan_result, Interpreter},
    memory::Memory,
    state::ThreadState,
};
use index::DataCache;
use index::{coordinate, STRIDE, WIDTH};
use pattern::Pattern;

use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};

// Two loads, two differences, a permutation, a test and two branches at least.
pub(super) const MIN_BODY: u64 = 8;
const MIN_MISSES: usize = 4;
const BYTE_INDEX: u128 = u128::from_be_bytes([31; 16]);

pub(super) struct Run {
    pub(super) epoch: u64,
    pub(super) ran: u64,
    pub(super) budget: u64,
}

/// Shared by all guest workers. A code change invalidates the plan independently
/// of the data. Table writes never invalidate a compiled instruction.
#[derive(Default)]
pub(super) struct Caches {
    code: OnceLock<Mutex<BTreeMap<u32, (u64, Pattern)>>>,
    data: DataCache,
}

impl Caches {
    pub(super) fn next_entry(&self, pc: u32, epoch: u64) -> Option<u32> {
        let end = pc | ((1 << crate::jit::PAGE_SHIFT) - 1);
        if pc == end {
            return None;
        }
        let code = self.code.get()?.lock().unwrap_or_else(|e| e.into_inner());
        code.range(pc.checked_add(1)?..=end)
            .find_map(|(&addr, &(e, _))| (e == epoch).then_some(addr))
    }

    fn plan<M: Memory>(&self, interp: &Interpreter<M>, pc: u32, run: &Run) -> Option<Pattern> {
        if let Some(code) = self.code.get() {
            let map = code.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&(epoch, p)) = map.get(&pc) {
                if epoch == run.epoch {
                    return Some(p);
                }
            }
        }
        let mut words = [0; super::TIER0_BLOCK_LIMIT as usize];
        let body = words.get_mut(..run.ran as usize)?;
        interp.decoded_words(pc, body)?;
        let plan = Pattern::decode(body, interp.decoder())?;
        let mut code = self
            .code
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        code.retain(|_, (epoch, _)| *epoch == run.epoch);
        code.insert(pc, (run.epoch, plan));
        Some(plan)
    }
}

/// Remember the last lookup, including negative matches, off the shared lock.
#[derive(Default)]
pub(super) struct Local(Option<(u64, u32, Option<Pattern>)>);

impl Local {
    pub(super) fn inside(&self, pc: u32, epoch: u64) -> bool {
        matches!(self.0,Some((e,head,Some(p))) if e==epoch && (4..4*p.length as u32).contains(&pc.wrapping_sub(head)))
    }
    pub(super) fn advance<M: Memory>(
        &mut self,
        cache: &Caches,
        interpreter: &Interpreter<M>,
        state: &mut ThreadState,
        memory: &M,
        run: Run,
    ) -> u64 {
        if run.budget < MIN_MISSES as u64 * run.ran || memory.decode_epoch() != run.epoch {
            return 0;
        }
        let pc = state.pc;
        let plan = match self.0 {
            Some((e, p, result)) if e == run.epoch && p == pc => result,
            _ => {
                let result = cache.plan(interpreter, pc, &run);
                self.0 = Some((run.epoch, pc, result));
                result
            }
        };
        plan.filter(|p| p.length == run.ran as usize)
            .and_then(|p| p.advance(&cache.data, state, memory, run.budget, run.epoch))
            .unwrap_or(0)
    }
}

impl Pattern {
    fn advance(
        self,
        cache: &DataCache,
        s: &mut ThreadState,
        memory: &impl Memory,
        budget: u64,
        epoch: u64,
    ) -> Option<u64> {
        let ptr = s.gpr[self.pointer] as u32;
        let i = s.gpr[self.index] as u32;
        let end = s.gpr[self.limit] as u32;
        let point = s.vr[self.point];
        let control = s.vr[self.control];
        let iteration = self.length as u64;
        if ptr & 15 != 0 || i % self.increment != 0 || i >= end || s.vr[self.zero] != 0 {
            return None;
        }
        let lanes = dimensions(control)?;
        let [x, y] = lanes.map(|k| f32::from_bits((point >> (96 - 32 * k)) as u32));
        if !coordinate(x) || !coordinate(y) {
            return None;
        }
        let offset = (i / self.increment) as usize % WIDTH;
        let remaining = (end - i).div_ceil(self.increment) as usize;
        let max = (remaining - 1)
            .min(WIDTH - offset)
            .min((budget / iteration) as usize);
        if max < MIN_MISSES {
            return None;
        }
        let base = ptr.checked_sub((offset * STRIDE) as u32)?;
        let table = cache.get(memory, base, (remaining + offset).min(WIDTH), lanes)?;
        let n = table.misses(x, y, offset).min(max);
        let Some((low, high)) = table.validate(memory, ptr, offset, n) else {
            cache.invalidate(&table);
            return None;
        };
        if n < MIN_MISSES {
            return None;
        }
        let (mask, delta) = scan_result(point, low, high, control, s.vscr);
        if mask == u128::MAX || memory.decode_epoch() != epoch {
            return None;
        }
        // Repeated taken misses leave the scalar temporary, CR0 and CR6 identical
        // to the first one. Only the two scratch vectors and induction variables
        // change. Keep the original 64-bit addi semantics and precise CPU budget.
        s.vr[self.lo] = mask;
        s.vr[self.hi] = delta;
        s.gpr[self.pointer] = s.gpr[self.pointer].wrapping_add((n * STRIDE) as u64);
        s.gpr[self.index] = s.gpr[self.index].wrapping_add(u64::from(self.increment) * n as u64);
        let retired = n as u64 * iteration;
        s.retired_instructions += retired;
        Some(retired)
    }
}

/// Four whole words, testing the same two axes against both bounds in any order.
fn dimensions(control: u128) -> Option<[usize; 2]> {
    let mut selected = 0u8;
    for lane in (control & BYTE_INDEX).to_be_bytes().chunks_exact(4) {
        let a = lane[0];
        if a % 4 != 0 || lane != [a, a + 1, a + 2, a + 3] {
            return None;
        }
        selected |= 1 << (a / 4);
    }
    if selected.count_ones() != 4 || selected & 15 != selected >> 4 {
        return None;
    }
    Some([
        selected.trailing_zeros() as usize,
        3 - selected.leading_zeros() as usize,
    ])
}
