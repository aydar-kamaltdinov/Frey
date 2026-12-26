// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PM4 packet headers and type-3 opcodes (freedreno `adreno-pm4.xml`, A2XX variants).

pub const TYPE_SHIFT: u32 = 30;
pub const TYPE0: u32 = 0;
pub const TYPE1: u32 = 1;
pub const TYPE2: u32 = 2;
pub const TYPE3: u32 = 3;

/// Type 0: `count - 1` in bits 16-29, base register in bits 0-14, bit 15 = write one register
pub const COUNT_SHIFT: u32 = 16;
pub const COUNT_MASK: u32 = 0x3FFF;
pub const TYPE0_REGISTER_MASK: u32 = 0x7FFF;
pub const TYPE0_ONE_REGISTER: u32 = 1 << 15;
/// Type 1: two registers in bits 0-10 and 11-21
pub const TYPE1_REGISTER_MASK: u32 = 0x7FF;
pub const TYPE1_SECOND_SHIFT: u32 = 11;
/// Type 3: opcode in bits 8-14
pub const OPCODE_SHIFT: u32 = 8;
/// Type-3 header bit 0: the packet is predicated on the bin mask (kgsl adreno_pm4types.h)
pub const TYPE3_PREDICATE: u32 = 1;
pub const OPCODE_MASK: u32 = 0x7F;

pub const NOP: u8 = 0x10;
pub const REG_RMW: u8 = 0x21;
pub const DRAW_INDX: u8 = 0x22;
pub const VIZ_QUERY: u8 = 0x23;
pub const SET_STATE: u8 = 0x25;
pub const WAIT_FOR_IDLE: u8 = 0x26;
pub const IM_LOAD: u8 = 0x27;
pub const IM_LOAD_IMMEDIATE: u8 = 0x2B;
pub const SET_CONSTANT: u8 = 0x2D;
pub const LOAD_CONSTANT_CONTEXT: u8 = 0x2E;
/// Constants from memory: address, target (type << 16 | offset, as SET_CONSTANT), dword count
/// (Beyond Good & Evil HD's shader literals: D3D keeps them just before the microcode)
pub const SET_SHADER_CONSTANTS: u8 = 0x2F;
pub const DRAW_INDX_BIN: u8 = 0x34;
pub const DRAW_INDX_2_BIN: u8 = 0x35;
pub const DRAW_INDX_2: u8 = 0x36;
pub const INDIRECT_BUFFER_PFD: u8 = 0x37;
pub const INVALIDATE_STATE: u8 = 0x3B;
/// Shader instruction address/size masks (KGSL a2xx context restore).
pub const INVALIDATE_VERTEX_SHADER: u32 = 0x100;
pub const INVALIDATE_PIXEL_SHADER: u32 = 0x200;
pub const WAIT_REG_MEM: u8 = 0x3C;
pub const MEM_WRITE: u8 = 0x3D;
pub const REG_TO_MEM: u8 = 0x3E;
pub const INDIRECT_BUFFER: u8 = 0x3F;
pub const INTERRUPT: u8 = 0x40;
pub const COND_EXEC: u8 = 0x44;
pub const COND_WRITE: u8 = 0x45;
pub const EVENT_WRITE: u8 = 0x46;
/// Addressless EVENT_WRITE selectors (Yamato VGT_EVENT_TYPE).
pub const CACHE_FLUSH: u32 = 0x06;
pub const TILE_FLUSH: u32 = 0x0F;
pub const ME_INIT: u8 = 0x48;
pub const SET_SHADER_BASES: u8 = 0x4A;
pub const SET_BIN_MASK: u8 = 0x50;
pub const SET_BIN_SELECT: u8 = 0x51;
/// The halves of the bin registers one word at a time (freedreno's a2xx PM4 list:
/// CP_SET_BIN_MASK_LO/HI, CP_SET_BIN_SELECT_LO/HI); Beyond Good & Evil HD uses these
pub const SET_BIN_MASK_LO: u8 = 0x60;
pub const SET_BIN_MASK_HI: u8 = 0x61;
pub const SET_BIN_SELECT_LO: u8 = 0x62;
pub const SET_BIN_SELECT_HI: u8 = 0x63;
/// Registers from an absolute index: first word the register (dword index), then the values
/// (freedreno's a2xx list names 0x55 CP_SET_CONSTANT2; Forza Horizon 2 sets its tile windows
/// (0x2080: window offset and scissor) and resolve destinations (0x2319) with it)
pub const SET_CONSTANT2: u8 = 0x55;
/// Shader constants from an absolute register index, then the values, as SET_CONSTANT2. Halo: CE
/// Anniversary sets float constants (0x4000 + 4 * index; its bone matrices) and texture fetch
/// constants (0x4800 + 6 * slot) with it
pub const SET_SHADER_CONSTANTS_INLINE: u8 = 0x56;
pub const WAIT_REG_EQ: u8 = 0x52;
pub const WAIT_REG_GTE: u8 = 0x53;
pub const EVENT_WRITE_SHD: u8 = 0x58;
pub const EVENT_WRITE_CFL: u8 = 0x59;
pub const EVENT_WRITE_EXT: u8 = 0x5A;
pub const EVENT_WRITE_ZPD: u8 = 0x5B;
pub const WAIT_UNTIL_READ: u8 = 0x5C;
pub const CONTEXT_UPDATE: u8 = 0x5E;
/// Xenos CPU interrupt (not in the Adreno tables). Seen in NFS's stream (IB 16E18660): the D3D
/// runtime puts a function and its argument in SCRATCH_REG4/5, sets SCRATCH_REG0, issues this
/// packet, then waits until the CPU clears the scratch word — the interrupt callback (source 1)
/// calls the function. Payload: one word (4 in NFS).
pub const XE_INTERRUPT: u8 = 0x54;
