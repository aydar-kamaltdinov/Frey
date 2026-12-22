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

use super::loops::loop_end;
use super::*;

/// RECIP_CLAMP, RECIP_FF, RECIP_IEEE, RECIPSQ_CLAMP, RECIPSQ_FF, RECIPSQ_IEEE
const RECIPROCAL_FIRST: u32 = 17;
const RECIPROCAL_LAST: u32 = 22;
const VECTOR_MAX: u32 = 2;
const VECTOR_MIN: u32 = 3;
/// Scalar copy operations read the W lane of the swizzled third operand.
const SCALAR_W: u32 = 1 << 3;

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
        if !source.temporary {
            return 0;
        }
        let held = self.registers[source.index as usize];
        let mut mask = 0;
        for (lane, channel) in source.channels().into_iter().enumerate() {
            if held & (1 << channel) != 0 {
                mask |= 1 << lane;
            }
        }
        mask
    }

    fn holds(&self, source: AluSource, mask: u32) -> bool {
        self.channels_holding(source) & mask != 0
    }

    fn run_alu(&mut self, alu: Alu) {
        // Both units read their operands before either writes
        let vector = vector_copy(alu).map_or(0, |source| self.channels_holding(source));
        let scalar = self.scalar_result(alu);
        let predicated = alu.predicate().is_some();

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
        match alu.scalar_opcode() {
            RECIPROCAL_FIRST..=RECIPROCAL_LAST => true,
            RETAIN_PREVIOUS => self.previous || self.holds(alu.source(3), SCALAR_W),
            SCALAR_MAX | SCALAR_MIN => {
                let source = alu.source(3);
                let [x, _, _, w] = source.channels();
                x == w && self.holds(source, SCALAR_W)
            }
            _ => false,
        }
    }

    /// Texels and vertex data are no reciprocals.
    fn run_fetch(&mut self, fetch: Fetch) {
        if !matches!(fetch.opcode(), FETCH_VERTEX | FETCH_TEXTURE) {
            return;
        }
        let mut channels = 0;
        for (lane, select) in fetch.dest_channels().into_iter().enumerate() {
            if select != SELECT_KEEP {
                channels |= 1 << lane;
            }
        }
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

/// Per ALU instruction (its words), the destination channels for which its first and second
/// operand may be a reciprocal. Equal instructions at different places share their answer.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ReciprocalOperands(FastMap<Alu, [u32; 2]>);

impl ReciprocalOperands {
    pub(super) fn of_shader(cfs: &[Cf], slots: &[Slot]) -> Self {
        let mut found = Self::default();
        if cfs.iter().any(|cf| {
            matches!(
                cf.opcode(),
                CfOpcode::CondJmp | CfOpcode::LoopStart | CfOpcode::LoopEnd
            )
        }) {
            found.follow_branches(cfs, slots);
        } else {
            let mut held = Held::NOTHING;
            for &clause in cfs {
                held = found.run_clause(clause, slots, &held);
            }
        }
        found
    }

    /// Revisit a clause only when a new path brings in more reciprocal channels.
    fn follow_branches(&mut self, cfs: &[Cf], slots: &[Slot]) {
        let mut inputs = vec![None; cfs.len()];
        inputs[0] = Some(Held::NOTHING);
        let mut waiting = vec![0];
        while let Some(index) = waiting.pop() {
            let before = inputs[index].as_ref().expect("queued clause has an input");
            let after = self.run_clause(cfs[index], slots, before);
            for next in next_clauses(cfs, index) {
                let mut joined = after.clone();
                if let Some(previous) = &inputs[next] {
                    joined.join(previous);
                    if joined == *previous {
                        continue;
                    }
                }
                inputs[next] = Some(joined);
                waiting.push(next);
            }
        }
    }

    fn run_clause(&mut self, clause: Cf, slots: &[Slot], before: &Held) -> Held {
        let mut held = before.clone();
        for (address, fetch) in clause.exec_instructions() {
            let Some(&slot) = slots.get(address) else {
                continue;
            };
            if fetch {
                held.run_fetch(Fetch(slot));
                continue;
            }
            let alu = Alu(slot);
            self.note_multiply(alu, &held);
            held.run_alu(alu);
        }
        // Lanes that skip a conditional EXEC keep their incoming values.
        if clause.opcode().is_exec()
            && !matches!(clause.opcode(), CfOpcode::Exec | CfOpcode::ExecEnd)
        {
            held.join(before);
        }
        held
    }

    /// Only vector MUL consumes the masks. Read them before either unit writes.
    fn note_multiply(&mut self, alu: Alu, held: &Held) {
        if alu.vector_opcode() != VECTOR_MUL {
            return;
        }
        let operands = [1, 2].map(|number| held.channels_holding(alu.source(number)));
        if operands != [0, 0] {
            let noted = self.0.entry(alu).or_default();
            noted[0] |= operands[0];
            noted[1] |= operands[1];
        }
    }

    /// Whether the first, the second operand of `alu` may be a reciprocal in a channel of `mask`.
    fn of(&self, alu: Alu, mask: u32) -> [bool; 2] {
        let operands = self.0.get(&alu).copied().unwrap_or_default();
        operands.map(|channels| channels & mask != 0)
    }
}

/// A clause can fall through and take at most one other edge.
fn next_clauses(cfs: &[Cf], index: usize) -> impl Iterator<Item = usize> + '_ {
    let other = match cfs[index].opcode() {
        CfOpcode::CondJmp => Some(cfs[index].jump_address() as usize),
        CfOpcode::LoopStart => loop_end(cfs, index).map(|end| end + 1),
        CfOpcode::LoopEnd => (0..index)
            .rev()
            .find(|&start| loop_end(cfs, start) == Some(index)),
        _ => None,
    };
    std::iter::once(index + 1)
        .chain(other)
        .filter(move |&next| next < cfs.len())
}

/// The operand a vector move copies: Microsoft's compiler writes it as the larger of a value
/// and itself.
fn vector_copy(alu: Alu) -> Option<AluSource> {
    if !matches!(alu.vector_opcode(), VECTOR_MAX | VECTOR_MIN) {
        return None;
    }
    let source = alu.source(1);
    (source == alu.source(2)).then_some(source)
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
    fn sampler_retry_keeps_reciprocal_guards() {
        let mut shader = DecodedShader::new(&super::super::tests::sampler_overflow_program());
        let first = shader.slots.len() as u64;
        shader
            .slots
            .extend([RECIPSQ_R0W, MUL_BY_R0W].map(Slot::from_words));
        shader
            .clauses
            .insert(0, Cf(clause(CfOpcode::Exec, first) | 2 << 12));

        let compile = |mode| {
            translate_decoded(
                &shader,
                Stage::Pixel,
                0,
                0,
                0,
                &ControlConstants::default(),
                DeviceOptions::default(),
                mode,
            )
            .unwrap()
        };
        let retry = compile(SamplerMode::Instruction);
        assert_eq!(retry.sampler_mode, SamplerMode::FetchConstants);
        assert_eq!(retry.spirv, compile(SamplerMode::FetchConstants).spirv);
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

    #[test]
    fn matching_predicates_do_not_prove_a_product_is_safe() {
        // With C0 = FLT_MAX, C1 = 2 and C2 = 0, R9 overflows and the overwrite
        // supplies zero. Even though the reciprocal cannot reach this MUL, dropping
        // the zero guard would let infinity * 0 reach the exported position.
        let multiply_constants = [0xc8070009, 0, 0x01000100]; // R9.xyz = C0 * C1
        let when_clear = |[a, b, c]: [u32; 3]| [a, b | (2 << 27), c];
        let overwrite = [0xc8080000, 0, 0x02020200]; // R0.w = MAX(C2.w, C2.w)
        let code = [
            multiply_constants,
            RECIPSQ_R0W,
            when_clear(overwrite),
            when_clear(MUL_BY_R0W),
        ];
        assert_eq!(guarded_products(&code), 3);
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
