// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xenos shader microcode: control flow (CF), ALU and FETCH instructions.
//!
//! Layout from Mesa's freedreno `instr-a2xx.h` (MIT; `references/cache/gpu/mesa-ir2`): Adreno 2xx
//! descends from Xenos and keeps its shader ISA. Every instruction is 96 bits (three words);
//! fields are GCC bitfields, least significant bit first across the words as one 96-bit
//! little-endian number. A CF instruction is 48 bits, two per 96-bit slot; the CF program comes
//! first and refers to ALU/FETCH instructions by 96-bit slot address.

/// A 96-bit instruction as one number (word 0 = bits 0-31).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot(pub u128);

impl Slot {
    pub fn from_words(words: [u32; 3]) -> Self {
        Slot(words[0] as u128 | (words[1] as u128) << 32 | (words[2] as u128) << 64)
    }

    /// `width` bits from bit `start`.
    pub fn bits(self, start: u32, width: u32) -> u32 {
        ((self.0 >> start) & ((1u128 << width) - 1)) as u32
    }

    pub fn bit(self, start: u32) -> bool {
        self.bits(start, 1) != 0
    }
}

// Control flow

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfOpcode {
    Nop,
    Exec,
    ExecEnd,
    CondExec,
    CondExecEnd,
    CondPredExec,
    CondPredExecEnd,
    LoopStart,
    LoopEnd,
    CondCall,
    Return,
    CondJmp,
    Alloc,
    /// Conditioned by a bool constant like `CondExec`, not by the predicate (the name says the
    /// clause leaves the predicate as it was). Measured on Forza Horizon 2's shaders: of 72
    /// that use it without `CondPredExec`, 70 never set a predicate at all, and their clauses
    /// carry bool addresses (0xE4, 0x82..., pixel shader bools) in if/else pairs. Run by the
    /// never-set predicate, the "else" side always ran: the sea took no light and came out
    /// black.
    CondExecPredClean,
    CondExecPredCleanEnd,
    MarkVsFetchDone,
}

impl CfOpcode {
    fn from_bits(bits: u32) -> Self {
        use CfOpcode::*;
        [
            Nop,
            Exec,
            ExecEnd,
            CondExec,
            CondExecEnd,
            CondPredExec,
            CondPredExecEnd,
            LoopStart,
            LoopEnd,
            CondCall,
            Return,
            CondJmp,
            Alloc,
            CondExecPredClean,
            CondExecPredCleanEnd,
            MarkVsFetchDone,
        ][bits as usize & 0xF]
    }

    pub fn is_exec(self) -> bool {
        use CfOpcode::*;
        matches!(
            self,
            Exec | ExecEnd
                | CondExec
                | CondExecEnd
                | CondPredExec
                | CondPredExecEnd
                | CondExecPredClean
                | CondExecPredCleanEnd
        )
    }

    /// The shader ends after this clause
    pub fn is_end(self) -> bool {
        use CfOpcode::*;
        matches!(
            self,
            ExecEnd | CondExecEnd | CondPredExecEnd | CondExecPredCleanEnd
        )
    }
}

/// ALLOC buffer select
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocBuffer {
    None,
    Position,
    ParameterOrPixel,
    Memory,
}

/// EXEC packs two flags per instruction, starting with the lowest pair.
/// The two flags are independent: both ALU and FETCH may serialize.
#[derive(Clone, Copy)]
pub struct ExecSequence(pub u32);

impl ExecSequence {
    pub fn starting_at(self, index: u32) -> Self {
        Self(self.0 >> (2 * index))
    }

    pub fn is_fetch(self, index: u32) -> bool {
        self.starting_at(index).0 & 1 != 0
    }

    pub fn serializes(self, index: u32) -> bool {
        self.starting_at(index).0 & 2 != 0
    }
}

/// One 48-bit CF instruction (`instr_cf_t`), as its low 48 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cf(pub u64);

impl Cf {
    fn bits(self, start: u32, width: u32) -> u32 {
        ((self.0 >> start) & ((1u64 << width) - 1)) as u32
    }

    pub fn opcode(self) -> CfOpcode {
        CfOpcode::from_bits(self.bits(44, 4))
    }

    // EXEC family (`instr_cf_exec_t`)
    const EXEC_COUNT_BITS: u32 = 3;
    pub const MAX_EXEC_COUNT: usize = (1 << Self::EXEC_COUNT_BITS) - 1;

    /// First ALU/FETCH slot, in the low field before the count at bit 12.
    /// Fable II's Xenos shaders use slots beyond the A2xx 9-bit range.
    pub fn exec_address(self) -> u32 {
        self.bits(0, 12)
    }
    pub fn exec_count(self) -> u32 {
        self.bits(12, Self::EXEC_COUNT_BITS)
    }
    pub fn exec_yield(self) -> bool {
        self.bits(15, 1) != 0
    }
    /// Two bits per instruction: bit 0 FETCH (else ALU), bit 1 serialize
    pub fn exec_sequence(self) -> u32 {
        self.bits(16, 12)
    }
    pub fn exec_flags(self) -> ExecSequence {
        ExecSequence(self.exec_sequence())
    }

    /// Slot address and FETCH flag for each instruction in execution order.
    /// Non-EXEC control-flow instructions have no instruction slots.
    pub fn exec_instructions(self) -> impl Iterator<Item = (usize, bool)> {
        let count = if self.opcode().is_exec() {
            self.exec_count()
        } else {
            0
        };
        let sequence = self.exec_flags();
        (0..count).map(move |i| ((self.exec_address() + i) as usize, sequence.is_fetch(i)))
    }

    pub fn exec_vertex_cache(self) -> u32 {
        self.bits(28, 6)
    }
    /// An EXEC run only when its bool constant has the clause's condition
    pub fn tests_bool(self) -> bool {
        use CfOpcode::*;
        matches!(
            self.opcode(),
            CondExec | CondExecEnd | CondExecPredClean | CondExecPredCleanEnd
        )
    }
    pub fn bool_address(self) -> u32 {
        self.bits(34, 8)
    }
    pub fn condition(self) -> bool {
        self.bits(42, 1) != 0
    }
    pub fn absolute_address(self) -> bool {
        self.bits(43, 1) != 0
    }

    // LOOP_START / LOOP_END (`instr_cf_loop_t`)
    pub fn loop_address(self) -> u32 {
        self.bits(0, 10)
    }
    pub fn loop_id(self) -> u32 {
        self.bits(16, 5)
    }

    // COND_CALL / RETURN / COND_JMP (`instr_cf_jmp_call_t`)
    pub fn jump_address(self) -> u32 {
        self.bits(0, 10)
    }
    pub fn force_call(self) -> bool {
        self.bits(13, 1) != 0
    }
    pub fn predicated_jump(self) -> bool {
        self.bits(14, 1) != 0
    }
    pub fn jump_direction(self) -> bool {
        self.bits(33, 1) != 0
    }

    // ALLOC (`instr_cf_alloc_t`)
    pub fn alloc_size(self) -> u32 {
        self.bits(0, 4)
    }
    pub fn alloc_buffer(self) -> AllocBuffer {
        [
            AllocBuffer::None,
            AllocBuffer::Position,
            AllocBuffer::ParameterOrPixel,
            AllocBuffer::Memory,
        ][self.bits(41, 2) as usize]
    }
}

/// The two CF instructions of a 96-bit slot.
pub fn cf_pair(slot: Slot) -> [Cf; 2] {
    const LOW_48: u128 = (1 << 48) - 1;
    [
        Cf((slot.0 & LOW_48) as u64),
        Cf(((slot.0 >> 48) & LOW_48) as u64),
    ]
}

/// The two 48-bit clauses per slot precede the ALU/FETCH instructions. The earliest
/// instruction named by an EXEC up to the first end clause bounds the control region.
/// Include the end clause even if a malformed reference points inside that region.
pub fn control_flow(slots: &[Slot]) -> Vec<Cf> {
    let mut clauses = slots.iter().copied().flat_map(cf_pair);
    let mut prefix = Vec::new();
    let mut first_instruction = slots.len();
    while let Some(clause) = clauses.next() {
        let opcode = clause.opcode();
        if opcode.is_exec() && clause.exec_count() > 0 {
            first_instruction = first_instruction.min(clause.exec_address() as usize);
        }
        prefix.push(clause);
        if opcode.is_end() {
            prefix.extend(clauses.take((2 * first_instruction).saturating_sub(prefix.len())));
            break;
        }
    }
    prefix
}

// ALU (`instr_alu_t`)

/// A source operand of an ALU instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AluSource {
    /// Register (temporary) or constant index
    pub index: u32,
    pub temporary: bool,
    /// Raw 8-bit swizzle: per channel, (source channel - destination channel) mod 4
    pub swizzle: u32,
    pub negate: bool,
    pub absolute: bool,
}

impl AluSource {
    /// The source channel each destination channel (x, y, z, w) reads.
    pub fn channels(&self) -> [u32; 4] {
        std::array::from_fn(|i| ((self.swizzle >> (2 * i)) + i as u32) & 3)
    }

    /// Source channels needed for the selected destination lanes.
    pub fn read_mask(self, lanes: u32) -> u8 {
        let channels = self.channels();
        (0..4)
            .filter(|lane| lanes & (1 << lane) != 0)
            .fold(0, |read, lane| read | 1 << channels[lane])
    }
}

/// The operands of MUL/ADD/SUB_CONST_0/1 (`Alu::constant_scalar_operands`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstantScalarOperands {
    pub constant: u32,
    pub constant_channel: u32,
    pub negate: bool,
    pub register: u32,
    pub register_channel: u32,
}

/// MUL_CONST_0, the first of MUL/ADD/SUB_CONST_0/1
pub const CONSTANT_SCALAR_FIRST: u32 = 42;
pub const CONSTANT_SCALAR_LAST: u32 = 47;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Alu(pub Slot);

impl Alu {
    pub fn vector_dest(self) -> u32 {
        self.0.bits(0, 6)
    }
    pub fn vector_dest_relative(self) -> bool {
        self.0.bit(6)
    }
    pub fn scalar_dest(self) -> u32 {
        self.0.bits(8, 6)
    }
    pub fn scalar_dest_relative(self) -> bool {
        self.0.bit(14)
    }
    /// Destinations are exports (position, interpolants, colors) rather than registers
    pub fn export(self) -> bool {
        self.0.bit(15)
    }
    pub fn vector_write_mask(self) -> u32 {
        self.0.bits(16, 4)
    }
    pub fn scalar_write_mask(self) -> u32 {
        self.0.bits(20, 4)
    }
    pub fn vector_clamp(self) -> bool {
        self.0.bit(24)
    }
    pub fn scalar_clamp(self) -> bool {
        self.0.bit(25)
    }
    pub fn scalar_opcode(self) -> u32 {
        self.0.bits(26, 6)
    }
    /// 0/1: unpredicated; 2: execute when the predicate is false; 3: when true
    pub fn predicate_select(self) -> u32 {
        self.0.bits(32 + 27, 2)
    }
    /// Required predicate value, or None when this instruction always runs.
    pub fn predicate(self) -> Option<bool> {
        match self.predicate_select() {
            2 => Some(false),
            3 => Some(true),
            _ => None,
        }
    }
    /// Addressing mode for relative constant operands (bit 61): `true` selects `a0` (`MOVA*`),
    /// `false` selects the loop counter `aL` (`LOOP_START`).
    pub fn relative_address(self) -> bool {
        self.0.bit(32 + 29)
    }
    /// Bit 63 (`const_0_rel_abs`): first constant operand is indexed by `a0` or `aL`.
    pub fn const_0_relative(self) -> bool {
        self.0.bit(32 + 31)
    }
    /// Bit 62 (`const_1_rel_abs`): second constant operand is indexed by `a0` or `aL`.
    pub fn const_1_relative(self) -> bool {
        self.0.bit(32 + 30)
    }
    /// Whether either constant operand uses relative addressing (`a0` or `aL`).
    pub fn has_relative_constant(self) -> bool {
        self.const_0_relative() || self.const_1_relative()
    }
    /// Whether constant operand `number` (1..=3) is indexed by `a0` or `aL`. There are two bits,
    /// for the first two constant operands in order. A third one shares the bit of the earlier
    /// operand that names the same constant: Shadow of Mordor's skinning multiplies c61[a0] in
    /// both units at once, and as plain c61 its faces lost a part of the bones' rotations.
    pub fn constant_relative(self, number: u32) -> bool {
        let constants = || (1..number).filter(|&earlier| !self.source(earlier).temporary);
        match constants().count() {
            0 => self.const_0_relative(),
            1 => self.const_1_relative(),
            _ => {
                let index = self.source(number).index;
                constants()
                    .zip([self.const_0_relative(), self.const_1_relative()])
                    .any(|(earlier, relative)| relative && self.source(earlier).index == index)
            }
        }
    }
    /// Whether source 3 is a third constant, different from both earlier ones, in an instruction
    /// with a relative constant: no bit says how it is addressed
    pub fn third_constant_unaddressed(self) -> bool {
        let third = self.source(3);
        self.has_relative_constant()
            && !third.temporary
            && [1, 2].into_iter().all(|number| {
                let earlier = self.source(number);
                !earlier.temporary && earlier.index != third.index
            })
    }
    pub fn vector_opcode(self) -> u32 {
        self.0.bits(64 + 24, 5)
    }

    /// MUL/ADD/SUB_CONST_0/1's operands, decoded from source 3. Mesa names these ops but not
    /// their operands; the encoding is derived from NFS MW's shaders:
    /// - the constant is c[src3 byte] (also when src3's select bit is set), its channel the
    ///   swizzle's W slot, negated by src3's negate bit;
    /// - the register is (opcode bit 0) | (src3 select << 1) | (swizzle Y bits << 2) |
    ///   (swizzle Z bits << 4), its channel the swizzle's X bits. Bits 1 and 2 were the other
    ///   way round (NFS MW's shaders did not tell them apart): Gears of War's lightmap shader
    ///   scales its three lightmaps R0, R5 and R2 by C5, C4 and C3, and read R0, R3 and R4
    ///   (view vectors lit its walls teal)
    pub fn constant_scalar_operands(self) -> ConstantScalarOperands {
        let source = self.source(3);
        let swizzle = source.swizzle;
        let select = self.0.bit(64 + 29) as u32;
        ConstantScalarOperands {
            constant: self.0.bits(64, 8),
            constant_channel: ((swizzle >> 6) + 3) & 3,
            negate: source.negate,
            register: (self.scalar_opcode() & 1)
                | select << 1
                | ((swizzle >> 2) & 3) << 2
                | ((swizzle >> 4) & 3) << 4,
            register_channel: swizzle & 3,
        }
    }

    /// Source 1, 2 or 3. Constants use the full 8-bit index.
    pub fn source(self, number: u32) -> AluSource {
        let (swizzle_bit, negate_bit, register_bit, select_bit) = match number {
            1 => (32 + 16, 32 + 26, 64 + 16, 64 + 31),
            2 => (32 + 8, 32 + 25, 64 + 8, 64 + 30),
            _ => (32, 32 + 24, 64, 64 + 29),
        };
        let temporary = self.0.bit(select_bit);
        AluSource {
            index: if temporary {
                self.0.bits(register_bit, 6)
            } else {
                self.0.bits(register_bit, 8)
            },
            temporary,
            swizzle: self.0.bits(swizzle_bit, 8),
            negate: self.0.bit(negate_bit),
            absolute: temporary && self.0.bit(register_bit + 7),
        }
    }
}

/// Vector opcode names and source counts (`instr_vector_opc_t`).
pub const VECTOR_OPCODES: [(&str, u32); 32] = [
    ("ADDv", 2),
    ("MULv", 2),
    ("MAXv", 2),
    ("MINv", 2),
    ("SETEv", 2),
    ("SETGTv", 2),
    ("SETGTEv", 2),
    ("SETNEv", 2),
    ("FRACv", 1),
    ("TRUNCv", 1),
    ("FLOORv", 1),
    ("MULADDv", 3),
    ("CNDEv", 3),
    ("CNDGTEv", 3),
    ("CNDGTv", 3),
    ("DOT4v", 2),
    ("DOT3v", 2),
    ("DOT2ADDv", 3),
    ("CUBEv", 2),
    ("MAX4v", 1),
    ("PRED_SETE_PUSHv", 2),
    ("PRED_SETNE_PUSHv", 2),
    ("PRED_SETGT_PUSHv", 2),
    ("PRED_SETGTE_PUSHv", 2),
    ("KILLEv", 2),
    ("KILLGTv", 2),
    ("KILLGTEv", 2),
    ("KILLNEv", 2),
    ("DSTv", 2),
    ("MOVAv", 1),
    ("OP30v", 0),
    ("NONEv", 0),
];

/// Scalar opcode names (`instr_scalar_opc_t`); unnamed entries are reserved.
pub const SCALAR_OPCODES: [&str; 64] = [
    "ADDs",
    "ADD_PREVs",
    "MULs",
    "MUL_PREVs",
    "MUL_PREV2s",
    "MAXs",
    "MINs",
    "SETEs",
    "SETGTs",
    "SETGTEs",
    "SETNEs",
    "FRACs",
    "TRUNCs",
    "FLOORs",
    "EXP_IEEE",
    "LOG_CLAMP",
    "LOG_IEEE",
    "RECIP_CLAMP",
    "RECIP_FF",
    "RECIP_IEEE",
    "RECIPSQ_CLAMP",
    "RECIPSQ_FF",
    "RECIPSQ_IEEE",
    "MOVAs",
    "MOVA_FLOORs",
    "SUBs",
    "SUB_PREVs",
    "PRED_SETEs",
    "PRED_SETNEs",
    "PRED_SETGTs",
    "PRED_SETGTEs",
    "PRED_SET_INVs",
    "PRED_SET_POPs",
    "PRED_SET_CLRs",
    "PRED_SET_RESTOREs",
    "KILLEs",
    "KILLGTs",
    "KILLGTEs",
    "KILLNEs",
    "KILLONEs",
    "SQRT_IEEE",
    "OP41s",
    "MUL_CONST_0",
    "MUL_CONST_1",
    "ADD_CONST_0",
    "ADD_CONST_1",
    "SUB_CONST_0",
    "SUB_CONST_1",
    "SIN",
    "COS",
    "RETAIN_PREV",
    "OP51s",
    "OP52s",
    "OP53s",
    "OP54s",
    "OP55s",
    "OP56s",
    "OP57s",
    "OP58s",
    "OP59s",
    "OP60s",
    "OP61s",
    "OP62s",
    "NONEs",
];

// FETCH (`instr_fetch_t`)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fetch(pub Slot);

pub const FETCH_VERTEX: u32 = 0;
pub const FETCH_TEXTURE: u32 = 1;
/// TEX_GET_COMP_TEX_LOD (`instr_fetch_opc_t`): X = the LOD computed for the pixels in the
/// quad (AMD R600 ISA, TEX_DWORD0 TEX_INST_GET_COMP_TEX_LOD)
pub const FETCH_GET_COMPUTED_LOD: u32 = 17;
/// TEX_SET_GRADIENTS_H, _V (`instr_fetch_opc_t`): "XYZ set horizontal (vertical) gradients"
/// (AMD R600 ISA, TEX_INST_SET_GRADIENTS_H/V), used by fetches with USE_REG_GRADIENTS
pub const FETCH_SET_GRADIENTS_HORIZONTAL: u32 = 25;
pub const FETCH_SET_GRADIENTS_VERTICAL: u32 = 26;

/// Special destination selectors beyond the four fetched components.
pub const SELECT_ZERO: u32 = 4;
pub const SELECT_ONE: u32 = 5;
pub const SELECT_RESERVED: u32 = 6;
pub const SELECT_KEEP: u32 = 7;

impl Fetch {
    pub fn opcode(self) -> u32 {
        self.0.bits(0, 5)
    }
    pub fn source_register(self) -> u32 {
        self.0.bits(5, 6)
    }
    pub fn dest_register(self) -> u32 {
        self.0.bits(12, 6)
    }
    /// Per destination channel, 3 bits: 0-3 x/y/z/w, 4 = 0, 5 = 1, 7 = keep
    pub fn dest_swizzle(self) -> u32 {
        self.0.bits(32, 12)
    }
    pub fn dest_channels(self) -> [u32; 4] {
        let packed = self.dest_swizzle();
        std::array::from_fn(|lane| (packed >> (3 * lane)) & 7)
    }
    /// R0.x holds the incoming vertex index until the first write to that lane.
    pub fn writes_vertex_index(self) -> bool {
        self.dest_register() == 0 && self.dest_channels()[0] != SELECT_KEEP
    }
    pub fn predicate_select(self) -> bool {
        self.0.bit(32 + 31)
    }
    pub fn predicate_condition(self) -> bool {
        self.0.bit(64 + 31)
    }

    // Vertex fetch (`instr_fetch_vtx_t`)
    /// Fetch constant slot: index × 3 + select (two words each)
    pub fn vertex_constant(self) -> u32 {
        self.0.bits(20, 5) * 3 + self.0.bits(25, 2)
    }
    pub fn vertex_source_swizzle(self) -> u32 {
        self.0.bits(30, 2)
    }
    pub fn vertex_signed(self) -> bool {
        self.0.bit(32 + 12)
    }
    /// Values as integers (else normalized to [0, 1] / [-1, 1])
    pub fn vertex_integer(self) -> bool {
        self.0.bit(32 + 13)
    }
    pub fn vertex_format(self) -> u32 {
        self.0.bits(32 + 16, 6)
    }
    pub fn vertex_exponent_adjust(self) -> i32 {
        ((self.0.bits(32 + 24, 6) << 26) as i32) >> 26
    }
    /// Stride in words
    pub fn vertex_stride(self) -> u32 {
        self.0.bits(64, 8)
    }
    /// Offset in words
    pub fn vertex_offset(self) -> u32 {
        self.0.bits(64 + 8, 22)
    }

    // Texture fetch (`instr_fetch_tex_t`)
    pub fn texture_constant(self) -> u32 {
        self.0.bits(20, 5)
    }
    /// Three source channels, 2 bits each
    pub fn texture_source_swizzle(self) -> u32 {
        self.0.bits(26, 6)
    }
    pub fn texture_source_channels(self) -> [u32; 3] {
        let packed = self.texture_source_swizzle();
        std::array::from_fn(|lane| (packed >> (2 * lane)) & 3)
    }
    pub fn texture_unnormalized(self) -> bool {
        self.0.bit(25)
    }
    /// Filters set by the instruction: mag, min, mip (each 0 point, 1 linear, 2 base map,
    /// 3 the fetch constant's)
    pub fn texture_filters(self) -> [u32; 3] {
        [
            self.0.bits(32 + 12, 2),
            self.0.bits(32 + 14, 2),
            self.0.bits(32 + 16, 2),
        ]
    }
    /// Sample location: true at the pixel center, false at the centroid
    pub fn texture_sample_center(self) -> bool {
        self.0.bit(64 + 1)
    }
    /// USE_REG_LOD: the LOD a TEX_SET_TEX_LOD put in a register instead of the computed one
    pub fn texture_register_lod(self) -> bool {
        self.0.bit(32 + 29)
    }
    /// USE_REG_GRADIENTS: gradients set by TEX_SET_GRADIENTS_H/V instead of the computed ones
    pub fn texture_register_gradients(self) -> bool {
        self.0.bit(64)
    }
    /// LOD_BIAS: added to the LOD, 7 bits signed (`instr_fetch_tex_t` lod_bias)
    pub fn texture_lod_bias(self) -> i32 {
        ((self.0.bits(64 + 2, 7) << 25) as i32) >> 25
    }
    /// USE_COMP_LOD: the LOD computed from the coordinates' derivatives takes part
    pub fn texture_computed_lod(self) -> bool {
        self.0.bit(32 + 28)
    }
    /// The instruction's anisotropy (`instr_aniso_filter_t`; 7 the fetch constant's)
    pub fn texture_anisotropy(self) -> u32 {
        self.0.bits(32 + 18, 3)
    }
    /// ARBITRARY_FILTER (`instr_arbitrary_filter_t`; 7 the fetch constant's)
    pub fn texture_arbitrary_filter(self) -> u32 {
        self.0.bits(32 + 21, 3)
    }
    /// The instruction's filters between a 3D texture's slices: mag, min (3 the constant's)
    pub fn texture_volume_filters(self) -> [u32; 2] {
        [self.0.bits(32 + 24, 2), self.0.bits(32 + 26, 2)]
    }
    /// FETCH_VALID_ONLY
    pub fn texture_valid_only(self) -> bool {
        self.0.bit(19)
    }
    /// Texel offsets x, y, z added to the coordinates: 5-bit signed, in half texels
    pub fn texture_offsets(self) -> [i32; 3] {
        let signed = |bits: u32| ((bits << 27) as i32) >> 27;
        [
            signed(self.0.bits(64 + 16, 5)),
            signed(self.0.bits(64 + 21, 5)),
            signed(self.0.bits(64 + 26, 5)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_channels_follow_lane_order_and_preserve_the_vertex_index() {
        let fetch = Fetch(Slot((0o5417 << 32) | (0b01_10_11 << 26)));
        assert_eq!(fetch.texture_source_channels(), [3, 2, 1]);
        assert_eq!(
            fetch.dest_channels(),
            [SELECT_KEEP, 1, SELECT_ZERO, SELECT_ONE]
        );
        assert!(!fetch.writes_vertex_index());
        assert!(Fetch(Slot(0)).writes_vertex_index());
    }

    #[test]
    fn exec_sequence_keeps_serialization_separate_from_fetch() {
        let clause = Cf((1 << 44) | (0b11_01_10_00 << 16) | (4 << 12) | 9);
        let seq = clause.exec_flags();
        assert_eq!(
            clause.exec_instructions().collect::<Vec<_>>(),
            [(9, false), (10, false), (11, true), (12, true)]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|i| seq.serializes(i)),
            [false, true, false, true]
        );
        assert!(seq.starting_at(2).is_fetch(0));
        assert_eq!(Cf(7 << 12).exec_instructions().count(), 0);
    }

    #[test]
    fn cf_pairs_split_at_bit_48() {
        // EXEC_END ADDR(5) CNT(0) in the second half: opcode 2 at bit 48 + 44
        let slot = Slot(2u128 << (48 + 44) | 5u128 << 48 | (1u128 << 44) | 3);
        let [first, second] = cf_pair(slot);
        assert_eq!(first.opcode(), CfOpcode::Exec);
        assert_eq!(first.exec_address(), 3);
        assert_eq!(second.opcode(), CfOpcode::ExecEnd);
        assert_eq!(second.exec_address(), 5);
    }

    #[test]
    fn exec_addresses_extend_past_the_first_512_slots() {
        let clause = Cf(2 << 44 | 1 << 15 | 3 << 12 | 0x201);
        assert_eq!(clause.opcode(), CfOpcode::ExecEnd);
        assert_eq!(clause.exec_address(), 0x201);
        assert_eq!(clause.exec_count(), 3);
        assert!(clause.exec_yield());
    }

    #[test]
    fn swizzles_are_relative_to_the_channel() {
        // swizzle 0 reads xyzw
        let source = AluSource {
            index: 0,
            temporary: true,
            swizzle: 0,
            negate: false,
            absolute: false,
        };
        assert_eq!(source.channels(), [0, 1, 2, 3]);
        // every channel reads x: offsets 0, 3, 2, 1
        let broadcast = AluSource {
            swizzle: 0b01_10_11_00,
            ..source
        };
        assert_eq!(broadcast.channels(), [0, 0, 0, 0]);
    }

    /// Shadow of Mordor, vs 87fc8a2e slot 1d: MULv r3.x__w = c61[a0], c61[a0] with
    /// MULs r11.__z_ = c61[a0]: three constant operands and two relative bits
    #[test]
    fn a_third_constant_shares_the_relative_bit_of_the_same_constant() {
        let alu = |words: [u32; 3]| {
            Alu(Slot(
                u128::from(words[0]) | u128::from(words[1]) << 32 | u128::from(words[2]) << 64,
            ))
        };
        let same = alu([0x0849_0b03, 0xE0C5_186C, 0x013D_3D3D]);
        assert_eq!([1, 2, 3].map(|n| same.constant_relative(n)), [true; 3]);
        assert!(!same.third_constant_unaddressed());

        // Only the second operand relative; the third names the first, plain one
        let first = alu([0x0849_0b03, 0x60C5_186C, 0x013D_3E3D]);
        assert_eq!(
            [1, 2, 3].map(|n| first.constant_relative(n)),
            [false, true, false]
        );
        let other = alu([0x0849_0b03, 0xE0C5_186C, 0x013D_3D3E]);
        assert!(!other.constant_relative(3));
        assert!(other.third_constant_unaddressed());
    }
}
