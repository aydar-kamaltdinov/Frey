// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Bound a block before analysing its floating-point requirements. The loop search can
//! read past the final boundary, and linking to a known entry can shorten the block.

use super::super::trace;
use super::*;

/// How far a block reaches for the end of a loop of its own (`Block::decode`): one ending past
/// `MAX_BLOCK_INSTRUCTIONS` makes the block that long. Cut at 64, Far Cry 3's 84-instruction
/// job loop (83524564) left its block every iteration through the dispatcher, all its
/// registers stored and loaded again
const MAX_LOOP_BLOCK_INSTRUCTIONS: usize = 256;

/// Instructions after which a block ends: only these handlers change the PC.
fn ends_block(mnemonic: &str) -> bool {
    matches!(mnemonic, "b" | "bc" | "bclr" | "bcctr" | "sc")
}

#[derive(Default)]
pub(super) struct Block {
    pub(super) instructions: Vec<(u32, Decoded)>,
    pub(super) heads: Vec<LoopHead>,
}

impl Block {
    /// Decode once for the float analysis and every emission pass. Only relative bc without
    /// LK can extend the block. An absolute bc can still fall through as a side exit, but
    /// ends the search for loops. A traced branch uses its interpreter handler and ends here.
    pub(super) fn decode(
        &mut self,
        start: u32,
        mut fetch: impl FnMut(u32) -> Option<u32>,
        decode: impl Fn(u32) -> Option<Decoded>,
        side_exits: bool,
    ) {
        let mut search_loops = side_exits;
        let mut limit = MAX_BLOCK_INSTRUCTIONS;
        for index in 0..MAX_LOOP_BLOCK_INSTRUCTIONS {
            if !search_loops && index >= MAX_BLOCK_INSTRUCTIONS {
                break;
            }
            let pc = start.wrapping_add(4 * index as u32);
            if (pc ^ start) >> PAGE_SHIFT != 0 {
                break;
            }
            let Some(word) = fetch(pc) else { break };
            let Some(decoded) = decode(word) else { break };
            let mnemonic = decoded.mnemonic;
            self.instructions.push((word, decoded));
            if !ends_block(mnemonic) {
                continue;
            }
            if mnemonic != "bc" || bit31(word) || !side_exits || trace::traced(pc) {
                break;
            }
            search_loops &= !bit30(word);
            if !search_loops {
                continue;
            }
            let target = pc.wrapping_add(bd(word) as u32);
            if !(start..=pc).contains(&target) {
                continue;
            }
            limit = limit.max(index + 1);
            match self.heads.iter_mut().find(|head| head.head == target) {
                Some(head) => head.last = pc,
                None => self.heads.push(LoopHead {
                    head: target,
                    last: pc,
                    ..Default::default()
                }),
            }
        }
        self.instructions.truncate(limit);
    }

    /// Move only an artificial boundary. Keep loops intact, leave conditional branches
    /// with both neighbours and never introduce a link into a short block.
    pub(super) fn trim_at_link(&mut self, start: u32, independent: impl Fn(u32) -> bool) {
        let instructions = &mut self.instructions;
        if !self.heads.is_empty()
            || instructions.len() != MAX_BLOCK_INSTRUCTIONS
            || ends_block(instructions[MAX_BLOCK_INSTRUCTIONS - 1].1.mnemonic)
            || !LATE_LINKS.with(|on| *on)
        {
            return;
        }
        if let Some(cut) = (1..instructions.len()).find(|&i| {
            instructions[i - 1].1.mnemonic != "bc"
                && instructions[i].1.mnemonic != "bc"
                && independent(start.wrapping_add(4 * i as u32))
        }) {
            instructions.truncate(cut);
        }
    }
}

/// Which float instructions a block may hold (`FloatMode`)
#[derive(Default)]
pub(super) struct FloatInstructions {
    /// Any scalar FPR instruction (reserves `d26..d31` when mixed with VMX)
    pub(super) any_scalar: bool,
    /// Any VMX vector instruction (reserves `v16..v25, v8..v15` away from scalar FPRs)
    pub(super) any_vector: bool,
    /// Scalar float instructions sensitive to `FPCR[24:22]` (`FZ` or `RMode`)
    scalar_fpcr: bool,
    /// VMX vector float instructions sensitive to `FPCR[24:22]` (`FZ = VSCR[NJ]`)
    vector_fpcr: bool,
}

pub(super) fn float_instructions(instructions: &[(u32, Decoded)]) -> FloatInstructions {
    const SCALAR: [&str; 6] = ["f", "lf", "stf", "mffs", "mtfs", "mcrfs"];
    const VECTOR: [&str; 5] = ["v", "lv", "stv", "mtvscr", "mfvscr"];
    let mut found = FloatInstructions::default();
    for (word, decoded) in instructions {
        let name = decoded.mnemonic;
        // Once a class needs FPCR, later instructions cannot change its requirements.
        if !found.scalar_fpcr && SCALAR.iter().any(|prefix| name.starts_with(prefix)) {
            found.any_scalar = true;
            found.scalar_fpcr = float::uses_scalar_fpcr(name);
        } else if !found.vector_fpcr && VECTOR.iter().any(|prefix| name.starts_with(prefix)) {
            found.any_vector = true;
            found.vector_fpcr = vector::uses_vector_fpcr(name, *word);
        }
        if found.scalar_fpcr && found.vector_fpcr {
            break;
        }
    }
    found
}

impl FloatInstructions {
    pub(super) fn mode(&self) -> FloatMode {
        match (self.scalar_fpcr, self.vector_fpcr) {
            (false, false) => FloatMode::None,
            (true, false) => FloatMode::Scalar,
            (false, true) if HARDWARE_FLUSH.with(|on| *on) => FloatMode::VectorHardware,
            (_, true) => FloatMode::Default,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_relative_side_exits_extend_a_block_within_its_page() {
        let scan = |start, sides, branches: &[(usize, u32)]| {
            let mut block = Block::default();
            block.decode(
                start,
                |pc| {
                    let index = ((pc - start) / 4) as usize;
                    Some(
                        branches
                            .iter()
                            .find(|(i, _)| *i == index)
                            .map_or(0x3863_0001, |(_, flags)| {
                                0x4200_0000 | (start.wrapping_sub(pc) & 0xfffc) | flags
                            }),
                    )
                },
                |word| {
                    Some(Decoded {
                        mnemonic: if word >> 26 == 16 { "bc" } else { "addi" },
                        handler: 0,
                    })
                },
                sides,
            );
            (block.instructions, block.heads)
        };
        assert_eq!(scan(0x1000, true, &[]).0.len(), MAX_BLOCK_INSTRUCTIONS);
        let (body, heads) = scan(0x1000, true, &[(2, 0), (83, 0)]);
        assert_eq!(
            (body.len(), heads.len(), heads[0].last),
            (84, 1, 0x1000 + 83 * 4)
        );
        assert_eq!(scan(0x1000, true, &[(255, 0)]).0.len(), 256);
        assert_eq!(scan(0x1000, true, &[(256, 0)]).0.len(), 64);
        assert_eq!(scan(0x1000, true, &[(2, 2), (83, 0)]).0.len(), 64);
        assert_eq!(scan(0x1000, true, &[(2, 1)]).0.len(), 3);
        assert_eq!(scan(0x1000, false, &[(2, 0)]).0.len(), 3);
        assert_eq!(scan(0x1ff8, true, &[]).0.len(), 2);
        let (body, heads) = scan(0xffff_fff8, true, &[(1, 0)]);
        assert_eq!((body.len(), heads[0].head), (2, 0xffff_fff8));
    }
}
