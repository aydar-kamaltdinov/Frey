// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The 0 rule (0 times anything is 0) for multiplies by a reciprocal.
//!
//! `Builder::legacy_mul` is a plain multiply, so `0 * infinity` is NaN. Scalar operations clamp
//! their infinities, but sums and products overflow, and the zero such a value meets is its own
//! reciprocal: normalizing an overflowed vector is `inf * RECIPSQ(inf)`, `inf * 0`. Gears of
//! War 2's particle sprites cross the view direction with a FLT_MAX constant, which overflows
//! for some directions; the NaN reached the position and the King Raven's rotor blades, one
//! sprite each, vanished.
//!
//! The operands that may be a reciprocal are found before translation, following the registers
//! through the clauses (loops and jumps too): a register written again holds none. Covered:
//! vector MUL. MULADD, the dot products and the scalar multiplies stay plain.

use std::collections::HashMap;

use super::*;

/// RECIP_CLAMP, RECIP_FF, RECIP_IEEE, RECIPSQ_CLAMP, RECIPSQ_FF, RECIPSQ_IEEE
const RECIPROCAL_FIRST: u32 = 17;
const RECIPROCAL_LAST: u32 = 22;
const VECTOR_MAX: u32 = 2;
const VECTOR_MIN: u32 = 3;
const SCALAR_MAX: u32 = 5;
const SCALAR_MIN: u32 = 6;
/// The channels of src3 a scalar operation of two operands reads
const SCALAR_OPERANDS: [usize; 2] = [0, 3];

/// What holds a reciprocal, or a copy of one, at one point of the shader.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Held {
    /// Per register, the channels (bit n: channel n)
    registers: [u8; REGISTERS as usize],
    /// The previous scalar result, which RETAIN_PREV writes again
    previous: bool,
}

impl Held {
    const NOTHING: Self = Self {
        registers: [0; REGISTERS as usize],
        previous: false,
    };

    /// Adds what `other` holds: two ways through the shader meet.
    fn join(&mut self, other: &Self) {
        for (held, more) in self.registers.iter_mut().zip(other.registers) {
            *held |= more;
        }
        self.previous |= other.previous;
    }

    /// The destination channels for which `source` reads a reciprocal.
    fn channels_holding(&self, source: AluSource) -> u32 {
        (0..4)
            .map(|channel| 1 << channel)
            .filter(|&channel| self.holds(source, channel))
            .fold(0, |mask, channel| mask | channel)
    }

    /// Whether `source` reads a reciprocal for a destination channel in `mask`.
    fn holds(&self, source: AluSource, mask: u32) -> bool {
        source.temporary && self.registers[source.index as usize] & channels_read(source, mask) != 0
    }

    fn run(&mut self, operation: Operation) {
        match operation {
            Operation::Alu(alu) => self.run_alu(alu),
            Operation::Fetch(fetch) => self.run_fetch(fetch),
        }
    }

    fn run_alu(&mut self, alu: Alu) {
        // Both units read their operands before either writes
        let vector = vector_copy(alu).map_or(0, |source| self.channels_holding(source));
        let scalar = self.scalar_result(alu);
        let predicated = alu.predicate_select() & 2 != 0;

        if !alu.export() {
            self.write(Write {
                register: alu.vector_dest(),
                indexed: alu.vector_dest_relative(),
                channels: alu.vector_write_mask(),
                reciprocals: vector,
                predicated,
            });
            self.write(Write {
                register: alu.scalar_dest(),
                indexed: alu.scalar_dest_relative(),
                channels: alu.scalar_write_mask(),
                reciprocals: if scalar { alu.scalar_write_mask() } else { 0 },
                predicated,
            });
        }
        match alu.scalar_opcode() {
            SCALAR_NONE | RETAIN_PREVIOUS => {}
            _ if predicated => self.previous |= scalar,
            _ => self.previous = scalar,
        }
    }

    /// Whether the scalar result is a reciprocal or a copy of one.
    fn scalar_result(&self, alu: Alu) -> bool {
        let opcode = alu.scalar_opcode();
        let copied = scalar_copy(alu).is_some_and(|(source, channel)| self.holds(source, channel));
        (RECIPROCAL_FIRST..=RECIPROCAL_LAST).contains(&opcode)
            || copied
            || (opcode == RETAIN_PREVIOUS && self.previous)
    }

    /// Texels and vertex data are no reciprocals.
    fn run_fetch(&mut self, fetch: Fetch) {
        if !matches!(fetch.opcode(), FETCH_VERTEX | FETCH_TEXTURE) {
            return;
        }
        let channels = (0..4)
            .filter(|channel| fetch.dest_swizzle() >> (3 * channel) & 7 != SELECT_KEEP)
            .fold(0, |mask, channel| mask | 1 << channel);
        self.write(Write {
            register: fetch.dest_register(),
            indexed: false,
            channels,
            reciprocals: 0,
            predicated: fetch.predicate_select(),
        });
    }

    fn write(&mut self, write: Write) {
        let reciprocals = (write.reciprocals & write.channels) as u8;
        if write.indexed {
            // Any register may be the one written
            self.registers
                .iter_mut()
                .for_each(|held| *held |= reciprocals);
            return;
        }
        let held = &mut self.registers[write.register as usize];
        if !write.predicated {
            *held &= !(write.channels as u8);
        }
        *held |= reciprocals;
    }
}

/// One unit's write to a register
struct Write {
    register: u32,
    indexed: bool,
    channels: u32,
    /// The channels that get a reciprocal
    reciprocals: u32,
    /// Lanes without the predicate keep what the register held
    predicated: bool,
}

#[derive(Clone, Copy)]
enum Operation {
    Alu(Alu),
    Fetch(Fetch),
}

/// Per ALU instruction (its words), the destination channels for which its first and second
/// operand may be a reciprocal. Equal instructions at different places share their answer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ReciprocalOperands(HashMap<u128, [u32; 2]>);

impl ReciprocalOperands {
    /// Follows the reciprocals through the clauses `cfs` along every way the shader can take.
    pub(super) fn of_shader(cfs: &[Cf], slots: &[Slot]) -> Self {
        let mut found = Self::default();
        // What holds a reciprocal where each clause starts; `None`: not reached yet
        let mut at_clause: Vec<Option<Held>> = vec![None; cfs.len()];
        let mut waiting = Vec::new();
        if let Some(first) = at_clause.first_mut() {
            *first = Some(Held::NOTHING);
            waiting.push(0);
        }

        while let Some(index) = waiting.pop() {
            let Some(before) = at_clause[index].clone() else {
                continue;
            };
            let mut after = before.clone();
            for operation in operations(cfs[index], slots) {
                found.note(operation, &after);
                after.run(operation);
            }
            // A clause can be skipped: by its condition, by a jump, or in some lanes only
            if !matches!(cfs[index].opcode(), CfOpcode::Exec | CfOpcode::ExecEnd) {
                after.join(&before);
            }

            for next in next_clauses(cfs, index) {
                let mut joined = at_clause[next].clone().unwrap_or(Held::NOTHING);
                joined.join(&after);
                if at_clause[next].as_ref() != Some(&joined) {
                    at_clause[next] = Some(joined);
                    waiting.push(next);
                }
            }
        }
        found
    }

    fn note(&mut self, operation: Operation, held: &Held) {
        let Operation::Alu(alu) = operation else {
            return;
        };
        let operands = [1, 2].map(|number| held.channels_holding(alu.source(number)));
        if operands != [0, 0] {
            let noted = self.0.entry(alu.0 .0).or_default();
            noted[0] |= operands[0];
            noted[1] |= operands[1];
        }
    }

    /// Whether the first, the second operand of `alu` may be a reciprocal in a channel of `mask`.
    fn of(&self, alu: Alu, mask: u32) -> [bool; 2] {
        let operands = self.0.get(&alu.0 .0).copied().unwrap_or_default();
        operands.map(|channels| channels & mask != 0)
    }
}

/// The clauses that can run after clause `index`.
fn next_clauses(cfs: &[Cf], index: usize) -> Vec<usize> {
    let mut next = vec![index + 1];
    match cfs[index].opcode() {
        CfOpcode::CondJmp => next.push(cfs[index].jump_address() as usize),
        CfOpcode::LoopStart => next.extend(loop_end(cfs, index).map(|end| end + 1)),
        CfOpcode::LoopEnd => {
            next.extend((0..index).filter(|&start| loop_end(cfs, start) == Some(index)))
        }
        _ => {}
    }
    next.retain(|&clause| clause < cfs.len());
    next
}

/// The LOOP_END that closes the LOOP_START at `start` (loops nest).
fn loop_end(cfs: &[Cf], start: usize) -> Option<usize> {
    if cfs[start].opcode() != CfOpcode::LoopStart {
        return None;
    }
    let mut depth = 0;
    (start..cfs.len()).find(|&index| {
        match cfs[index].opcode() {
            CfOpcode::LoopStart => depth += 1,
            CfOpcode::LoopEnd => depth -= 1,
            _ => {}
        }
        depth == 0
    })
}

/// The instructions an execution clause runs.
fn operations(clause: Cf, slots: &[Slot]) -> impl Iterator<Item = Operation> + '_ {
    let count = if clause.opcode().is_exec() {
        clause.exec_count()
    } else {
        0
    };
    (0..count).filter_map(move |index| {
        let slot = *slots.get((clause.exec_address() + index) as usize)?;
        // Two bits per instruction, the lower one set for a fetch
        let fetch = clause.exec_sequence() >> (2 * index) & 1 != 0;
        Some(if fetch {
            Operation::Fetch(Fetch(slot))
        } else {
            Operation::Alu(Alu(slot))
        })
    })
}

/// The register channels `source` reads for the destination channels in `mask`.
fn channels_read(source: AluSource, mask: u32) -> u8 {
    let channels = source.channels();
    (0..4)
        .filter(|channel| mask & (1 << channel) != 0)
        .fold(0, |read, channel| read | 1 << channels[channel])
}

/// The operand a vector move copies: Microsoft's compiler writes it as the larger of a value
/// and itself.
fn vector_copy(alu: Alu) -> Option<AluSource> {
    let same = alu.source(1) == alu.source(2);
    (matches!(alu.vector_opcode(), VECTOR_MAX | VECTOR_MIN) && same).then(|| alu.source(1))
}

/// The operand a scalar move copies and the mask of the channel it reads.
fn scalar_copy(alu: Alu) -> Option<(AluSource, u32)> {
    let source = alu.source(3);
    let [x, w] = SCALAR_OPERANDS.map(|operand| source.channels()[operand]);
    let copies = match alu.scalar_opcode() {
        SCALAR_MAX | SCALAR_MIN => x == w,
        RETAIN_PREVIOUS => true,
        _ => false,
    };
    copies.then_some((source, 1 << SCALAR_OPERANDS[1]))
}

impl Builder {
    /// `product` of the vector MUL `alu`, or 0 where an operand that may be a reciprocal is 0.
    /// `factors` are its two operands for the destination channels in `mask`.
    pub(super) fn reciprocal_product(
        &mut self,
        alu: Alu,
        mask: u32,
        factors: [Id; 2],
        mut product: Id,
        vector: bool,
    ) -> Id {
        let reciprocal = self.reciprocal_operands.of(alu, mask);
        for (reciprocal, factor) in reciprocal.into_iter().zip(factors) {
            if reciprocal {
                product = self.zero_where_zero(product, factor, vector);
            }
        }
        product
    }

    /// `product`, or 0 where `factor` is 0.
    fn zero_where_zero(&mut self, product: Id, factor: Id, vector: bool) -> Id {
        let (kind, zero) = if vector {
            (self.vec4, self.vconst([0.0; 4]))
        } else {
            (self.float, self.fconst(0.0))
        };
        let is_zero = self.compare(op::F_ORD_EQUAL, factor, zero, vector);
        self.compute(op::SELECT, kind, &[is_zero, zero, product])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gears of War 2's sprite shader (vs 1772a3cf): `R0.w = RECIPSQ(|R2.y|)`
    const RECIPSQ_R0W: [u32; 3] = [0x588c0003, 0x00b41bc6, 0xe1090083];
    /// The same instruction with RETAIN_PREV, a copy of R3.y, as its scalar operation
    const COPY_R0W: [u32; 3] = [0xc88c0003, 0x00b41bc6, 0xe1090083];
    /// `R12.xyz = R9 * R0.w`
    const MUL_BY_R0W: [u32; 3] = [0xc807000c, 0x00c01b6c, 0xe1090082];

    const X: u32 = 1;
    const W: u32 = 8;

    fn alu(words: [u32; 3]) -> Alu {
        Alu(Slot::from_words(words))
    }

    /// `R<to>.<mask> = R<from>.<mask>` as a vector MAX of the register with itself
    fn vector_move(to: u32, from: u32, mask: u32) -> [u32; 3] {
        let nothing = RETAIN_PREVIOUS << 26;
        [
            nothing | mask << 16 | to,
            0,
            1 << 31 | 1 << 30 | VECTOR_MAX << 24 | from << 16 | from << 8,
        ]
    }

    /// What holds a reciprocal after `instructions`, run one after another.
    fn held_after(instructions: &[[u32; 3]]) -> Held {
        let mut held = Held::NOTHING;
        for &words in instructions {
            held.run_alu(alu(words));
        }
        held
    }

    fn held(instructions: &[[u32; 3]], register: usize) -> u32 {
        held_after(instructions).registers[register].into()
    }

    /// `words` run only where the predicate is set
    fn predicated([first, second, third]: [u32; 3]) -> [u32; 3] {
        const WHERE_SET: u32 = 3 << 27;
        [first, second | WHERE_SET, third]
    }

    #[test]
    fn a_reciprocal_marks_only_the_channel_it_writes() {
        assert_eq!(held(&[RECIPSQ_R0W], 0), W);
        assert_eq!(held(&[RECIPSQ_R0W], 3), 0);
        assert_eq!(held(&[COPY_R0W], 0), 0);
    }

    #[test]
    fn a_copy_carries_the_mark() {
        let copy = vector_move(5, 0, X | W);
        let copy_of_copy = vector_move(6, 5, W);
        assert_eq!(held(&[RECIPSQ_R0W, copy], 5), W);
        assert_eq!(held(&[RECIPSQ_R0W, copy, copy_of_copy], 6), W);
        assert_eq!(held(&[copy, RECIPSQ_R0W], 5), 0);
    }

    #[test]
    fn a_register_written_again_holds_no_reciprocal() {
        let overwrite = vector_move(0, 7, W);
        assert_eq!(held(&[RECIPSQ_R0W, overwrite], 0), 0);
        // Another channel, or only some lanes: the reciprocal is still there
        assert_eq!(held(&[RECIPSQ_R0W, vector_move(0, 7, X)], 0), W);
        assert_eq!(held(&[RECIPSQ_R0W, predicated(overwrite)], 0), W);
    }

    #[test]
    fn an_indexed_destination_marks_every_register() {
        const SCALAR_DEST_RELATIVE: u32 = 1 << 14;
        let [first, second, third] = RECIPSQ_R0W;
        let indexed = [first | SCALAR_DEST_RELATIVE, second, third];
        assert_eq!(held(&[indexed], 0), W);
        assert_eq!(held(&[indexed], 63), W);
    }

    #[test]
    fn operands_are_matched_through_their_swizzle() {
        let held = held_after(&[RECIPSQ_R0W]);
        let multiply = alu(MUL_BY_R0W);
        // R0.wwww reads the reciprocal for every channel, R9 never does
        assert!(held.holds(multiply.source(2), X));
        assert!(!held.holds(multiply.source(1), X));
    }

    /// Whether the second operand of `MUL_BY_R0W` may be a reciprocal in a shader of `clauses`
    /// whose instructions follow them.
    fn multiply_is_guarded(clauses: &[u64], instructions: &[[u32; 3]]) -> bool {
        let clauses: Vec<Cf> = clauses.iter().map(|&bits| Cf(bits)).collect();
        let slots: Vec<Slot> = instructions
            .iter()
            .map(|&words| Slot::from_words(words))
            .collect();
        ReciprocalOperands::of_shader(&clauses, &slots).of(alu(MUL_BY_R0W), X)[1]
    }

    /// A clause that runs the instruction in slot `slot`
    fn exec(opcode: CfOpcode, slot: u64) -> u64 {
        (opcode as u64) << 44 | 1 << 12 | slot
    }

    fn clause(opcode: CfOpcode, address: u64) -> u64 {
        (opcode as u64) << 44 | address
    }

    #[test]
    fn a_loop_brings_a_reciprocal_back_to_its_start() {
        let body = [exec(CfOpcode::Exec, 0), exec(CfOpcode::Exec, 1)];
        let code = [MUL_BY_R0W, RECIPSQ_R0W];
        assert!(!multiply_is_guarded(&body, &code));

        let looped = [
            clause(CfOpcode::LoopStart, 4),
            body[0],
            body[1],
            clause(CfOpcode::LoopEnd, 1),
        ];
        assert!(multiply_is_guarded(&looped, &code));

        let jump_back = [body[0], body[1], clause(CfOpcode::CondJmp, 0)];
        assert!(multiply_is_guarded(&jump_back, &code));
    }

    #[test]
    fn a_skipped_overwrite_leaves_the_reciprocal() {
        let code = [RECIPSQ_R0W, vector_move(0, 7, W), MUL_BY_R0W];
        let overwritten_by = |overwrite| {
            let clauses = [
                exec(CfOpcode::Exec, 0),
                exec(overwrite, 1),
                exec(CfOpcode::ExecEnd, 2),
            ];
            multiply_is_guarded(&clauses, &code)
        };
        assert!(!overwritten_by(CfOpcode::Exec));
        assert!(overwritten_by(CfOpcode::CondExec));
        assert!(overwritten_by(CfOpcode::CondPredExec));

        let jumped_over = [
            exec(CfOpcode::Exec, 0),
            clause(CfOpcode::CondJmp, 3),
            exec(CfOpcode::Exec, 1),
            exec(CfOpcode::ExecEnd, 2),
        ];
        assert!(multiply_is_guarded(&jumped_over, &code));
    }

    /// Selects between 0 and a product in the vertex shader made of `instructions` that
    /// exports R12 as its position.
    fn guarded_products(instructions: &[[u32; 3]]) -> usize {
        let count = instructions.len() as u128;
        let exec = 1u128 << 44 | count << 12 | 1;
        let end = 2u128 << 44 | 1 << 12 | (1 + count);
        let clauses = exec | end << 48;
        let mut words = vec![
            clauses as u32,
            (clauses >> 32) as u32,
            (clauses >> 64) as u32,
        ];
        words.extend(instructions.iter().flatten());
        // export62 = R12
        words.extend([0xc80f803e, 0, 0xc20c0c00]);
        let control = ControlConstants::default();
        let translated = translate(&words, Stage::Vertex, 0, 0, 0, &control).unwrap();
        crate::shader::tests::validate(&translated.spirv);
        let mut products = std::collections::HashSet::new();
        let mut guarded = 0;
        let mut code = &translated.spirv[5..];
        while !code.is_empty() {
            let size = (code[0] >> 16) as usize;
            match code[0] as u16 {
                op::F_MUL => {
                    products.insert(code[2]);
                }
                op::SELECT if products.contains(&code[5]) => guarded += 1,
                _ => {}
            }
            code = &code[size..];
        }
        guarded
    }

    /// An overflowed R2 makes R0.w 0 beside an infinite R9: the product has to be 0, not NaN.
    #[test]
    fn a_multiply_by_a_reciprocal_keeps_the_zero_rule() {
        // R9 is never written, so its three channels share one product
        assert_eq!(guarded_products(&[RECIPSQ_R0W, MUL_BY_R0W]), 1);
        assert_eq!(guarded_products(&[MUL_BY_R0W, RECIPSQ_R0W]), 0);
        assert_eq!(guarded_products(&[COPY_R0W, MUL_BY_R0W]), 0);
    }
}
