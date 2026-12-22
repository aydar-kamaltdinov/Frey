// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Register planning for loops. Preserve read-before-write order within each guest PC.
//! The plan is immutable across emission retries.

use super::*;

/// VR cache registers a loop using more VRs than the pool holds leaves unbound (`loop_registers`):
/// a VMX float loop of 84 instructions from a game's job workers went from 3.68 to 3.44 host
/// words per guest instruction with 8 free; 4 or 12 free did less (`benchmark_vmx128_float_loop`)
const LOOP_FREE_VECTOR_REGISTERS: usize = 8;

/// Translations of a block with loops that narrow what the heads assume (`LoopHead::unkept`)
/// before giving up on head assumptions altogether
const HEAD_ASSUMPTION_PASSES: usize = 3;

/// Count uses once, then reuse the plan if a branch back invalidates a head assumption.
pub(super) fn translate_loop(
    asm: &mut Assembler,
    heads: &mut [LoopHead],
    mut options: PassOptions<'_>,
) -> Option<Translation> {
    // FPRs and VRs are cached even when GPR caching is off.
    let plan = if LOOP_BINDING.with(|on| *on) {
        bind_registers(asm, heads, &mut options)
    } else {
        UsePlan::default()
    };
    let options = PassOptions {
        planned: &plan,
        ..options
    };
    // A branch back can lose a flushed VR or the flush constants. Retry with
    // just the lost facts removed, then fall back to assuming nothing.
    for _ in 0..HEAD_ASSUMPTION_PASSES {
        let kept = translate_pass(
            asm,
            heads,
            PassOptions {
                keep_flushed_at_heads: true,
                ..options
            },
        );
        if kept.translation.is_some() {
            return kept.translation;
        }
        let mut narrowed = false;
        for (head, (lost, lost_ready)) in heads.iter_mut().zip(&kept.lost_at_heads) {
            let before = head.unkept;
            head.unkept.add_all(lost);
            narrowed |= head.unkept != before || (*lost_ready && !head.unkept_ready);
            head.unkept_ready |= lost_ready;
        }
        if !narrowed {
            break;
        }
    }
    for head in heads.iter_mut() {
        head.unkept = FlushedVectors::default();
        head.unkept_ready = false;
    }
    translate_pass(asm, heads, options).translation
}

fn bind_registers(
    asm: &mut Assembler,
    heads: &mut [LoopHead],
    options: &mut PassOptions<'_>,
) -> UsePlan {
    let first = translate_pass(
        asm,
        heads,
        PassOptions {
            count_uses: true,
            ..*options
        },
    );
    let uses = first.uses.unwrap_or_default();
    if options.float_mode == FloatMode::VectorHardware && first.fallbacks > 0 {
        options.float_mode = FloatMode::Default;
    }
    for head in heads {
        head.bound = loop_registers(head, &uses, options);
        head.prequiet = float_only_loop_vrs(head, &uses);
    }
    UsePlan::new(uses)
}

type Sites = frey_hash::FastMap<usize, Vec<UseSite>>;

/// Loops that fit in the host registers never evict a value. Build the lookup table
/// on the first eviction and share it across any subsequent translation passes.
#[derive(Default)]
pub(super) struct UsePlan {
    uses: Vec<CacheUse>,
    sites: std::cell::OnceCell<Sites>,
}

impl UsePlan {
    pub(super) fn new(uses: Vec<CacheUse>) -> Self {
        Self {
            uses,
            sites: Default::default(),
        }
    }

    pub(super) fn sites(&self) -> &Sites {
        self.sites.get_or_init(|| operands_by_pc(&self.uses))
    }
}

/// Merged access summary of a guest register at one instruction PC (`operands_by_pc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UseSite {
    pc: u32,
    reads: bool,
    writes: bool,
}

/// Aggregated usage of one guest register inside a loop (`loop_registers`).
#[derive(Clone, Copy)]
struct LoopRegUse {
    register: usize,
    count: u32,
    written: bool,
    live_in: bool,
}

/// Where each guest register is used, from a first pass: its instructions' sites in order
/// (`Emitter::planned`)
fn operands_by_pc(uses: &[CacheUse]) -> Sites {
    let mut places = Sites::default();
    for &u in uses {
        let list = places.entry(u.register).or_default();
        if let Some(existing) = list.last_mut().filter(|site| site.pc == u.pc) {
            existing.reads |= u.reads && !existing.writes;
            existing.writes |= u.writes;
        } else {
            list.push(UseSite {
                pc: u.pc,
                reads: u.reads,
                writes: u.writes,
            });
        }
    }
    places
}

/// The innermost loop is shared by every eviction candidate at this PC.
pub(super) fn enclosing_loop(heads: &[LoopHead], pc: u32) -> Option<&LoopHead> {
    heads
        .iter()
        .filter(|head| pc.wrapping_sub(head.head) <= head.last.wrapping_sub(head.head))
        .min_by_key(|head| head.last.wrapping_sub(head.head))
}

/// How far ahead (bytes of guest code) `register`'s current value is next read from `pc`, by
/// `places` (`operands_by_pc`): 0 at `pc` itself; `None` when the next access overwrites it
/// without reading or when it is not read again (inside a loop of `heads`, a read before `pc`
/// comes round in the next iteration only when the loop reads it before overwriting it).
pub(super) fn next_use(
    places: &Sites,
    inner: Option<&LoopHead>,
    register: usize,
    pc: u32,
) -> Option<u32> {
    let sites = places.get(&register)?;
    let at = sites.partition_point(|site| site.pc < pc);
    if let Some(&next) = sites.get(at) {
        if next.pc == pc {
            return Some(0);
        }
        if inner.is_none_or(|head| next.pc <= head.last) {
            return next.reads.then_some(next.pc - pc);
        }
    }
    let head = inner?;
    let first = sites.get(sites.partition_point(|site| site.pc < head.head))?;
    (first.pc < pc && first.reads).then(|| head.last - pc + 4 + (first.pc - head.head))
}

/// The registers bound at a loop's head: those live across the loop head (read before being
/// overwritten in the loop) come first, then the most frequently accessed intra-iteration
/// temporaries for any remaining host registers of each class.
fn loop_registers(
    head: &LoopHead,
    uses: &[CacheUse],
    options: &PassOptions<'_>,
) -> Vec<(Reg, usize, bool)> {
    // Guest numbers include the VMX128 register file. Keep only the active
    // registers in the sortable list and index them directly while counting.
    const VMX_REGISTER_COUNT: usize = 128;
    let mut slots = [usize::MAX; VR_GUEST_BASE + VMX_REGISTER_COUNT];
    let mut regs: Vec<LoopRegUse> = Vec::new();
    for &u in uses {
        if u.pc.wrapping_sub(head.head) > head.last.wrapping_sub(head.head)
            || options.layout.pinned(u.register).is_some()
        {
            continue;
        }
        let slot = &mut slots[u.register];
        if *slot == usize::MAX {
            *slot = regs.len();
            regs.push(LoopRegUse {
                register: u.register,
                count: 0,
                written: false,
                live_in: u.reads,
            });
        }
        let entry = &mut regs[*slot];
        entry.count += 1;
        entry.written |= u.writes;
    }
    regs.sort_unstable_by_key(|entry| {
        (
            std::cmp::Reverse(entry.live_in),
            std::cmp::Reverse(entry.count),
            entry.register,
        )
    });
    let mut bound = Vec::new();
    if CACHE_GPRS.with(|on| *on) {
        // GPRs, CR and CTR count as dirty at the head (exits from the loop write them back)
        bind_class(
            &mut bound,
            &regs,
            RegClass::Gp,
            options.layout.gp_cache,
            true,
        );
    }
    bind_class(
        &mut bound,
        &regs,
        RegClass::Fpr,
        fpr_cache_registers(options.has_vector),
        false,
    );
    // A loop using more VRs than there are cache registers keeps some unbound for the values
    // it makes as it goes: with every register bound, each new value evicted a bound one, to
    // be stored and loaded again at the branch back in every pass
    let vr_pool = vr_cache_registers(options.float_mode, options.has_scalar_float);
    let loop_vrs = regs
        .iter()
        .filter(|entry| guest_class(entry.register) == RegClass::Vr)
        .count();
    let vr_bound = if loop_vrs > vr_pool.len() {
        vr_pool.len().saturating_sub(LOOP_FREE_VECTOR_REGISTERS)
    } else {
        vr_pool.len()
    };
    bind_class(&mut bound, &regs, RegClass::Vr, &vr_pool[..vr_bound], false);
    bound
}

/// The highest-priority registers of `class` (`regs`, sorted live-in then most used first), one
/// per host register of `pool`, as `(host, guest, dirty at the head)`: dirty when written in the
/// loop or `dirty`
fn bind_class(
    bound: &mut Vec<(Reg, usize, bool)>,
    regs: &[LoopRegUse],
    class: RegClass,
    pool: &[Reg],
    dirty: bool,
) {
    let of_class = regs
        .iter()
        .filter(|entry| guest_class(entry.register) == class);
    bound.extend(
        of_class
            .zip(pool.iter().copied())
            .map(|(entry, host)| (host, entry.register, entry.written || dirty)),
    );
}

/// Read-only bound VRs of `head` whose every access from `head.head` to the end of the block is
/// a VMX float read (`CacheUse::float_read`), so quieting SNaN lanes in the preheader is
/// unobservable by any integer/bitwise/store instruction and never written back to `ThreadState`.
fn float_only_loop_vrs(head: &LoopHead, uses: &[CacheUse]) -> FlushedVectors {
    let mut set = FlushedVectors::default();
    for &(_, guest, written) in &head.bound {
        if !written && guest >= VR_GUEST_BASE {
            set.mark(guest - VR_GUEST_BASE);
        }
    }
    // A bitwise use even after the loop can observe a quieted signalling NaN.
    for u in uses {
        if u.register >= VR_GUEST_BASE
            && u.pc >= head.head
            && (u.writes || (u.reads && !u.float_read))
        {
            set.forget(u.register - VR_GUEST_BASE);
        }
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    const VR127: usize = VR_GUEST_BASE + 127;

    fn loop_head() -> LoopHead {
        LoopHead {
            head: 4,
            last: 12,
            bound: vec![(VR_CACHE_REGISTERS[0], VR127, false)],
            ..Default::default()
        }
    }

    #[test]
    fn next_use_preserves_access_order_at_one_pc() {
        let access = |register, reads| CacheUse {
            pc: 8,
            register,
            reads,
            writes: !reads,
            float_read: false,
        };
        let uses = [
            access(0, true),
            access(0, false),
            access(VR127, false),
            access(VR127, true),
        ];
        let plan = UsePlan::new(uses.to_vec());
        assert!(plan.sites.get().is_none());
        let places = plan.sites();
        assert!(std::ptr::eq(places, plan.sites()));
        let head = loop_head();
        assert_eq!(next_use(places, Some(&head), 0, 4), Some(4));
        assert_eq!(next_use(places, Some(&head), VR127, 4), None);
        assert_eq!(next_use(places, Some(&head), 0, 12), Some(8));
        assert_eq!(next_use(places, Some(&head), VR127, 12), None);
    }

    #[test]
    fn quieting_depends_on_plain_reads_from_loop_head_through_block_end() {
        let head = loop_head();
        let read = |pc, float_read| CacheUse {
            pc,
            register: VR127,
            reads: true,
            writes: false,
            float_read,
        };
        let uses = [read(0, false), read(4, true), read(16, false)];
        assert!(float_only_loop_vrs(&head, &uses[..2]).holds(127));
        assert!(!float_only_loop_vrs(&head, &uses).holds(127));
    }
}
