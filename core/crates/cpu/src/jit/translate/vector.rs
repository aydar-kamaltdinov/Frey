//! VMX → Advanced SIMD (NEON).
//!
//! A guest vector register is a u128 holding its 16 bytes big-endian (`ThreadState::vr`); on
//! the little-endian host its memory is the guest vector with all 16 bytes reversed. Loaded
//! into a NEON register, guest element `i` of `n` lanes is host lane `n - 1 - i`, with its
//! value intact (the reversal also swaps the bytes inside each element). So:
//! - lane-wise operations are the NEON instruction of the same lane size;
//! - operations that move elements map their indices: merges are ZIP of (B, A), vsldoi is EXT
//!   of (B, A), vperm is TBL over {B, A} with index 31 - (control & 31), packs put B in the
//!   lower half and A in the upper, splats take lane `n - 1 - index`;
//! - full-vector loads and stores reverse the 16 bytes (REV64 + EXT #8) between guest memory
//!   order and the register.
//!
//! Semantics are the interpreter's (`interpreter::vector`), checked by differential tests;
//! saturating operations set VSCR[SAT] as it does. Memory accesses take the page table fast
//! path; the slow path is the interpreter's handler (its address computation is the same).

use super::{arm64, host, Emitter, Slow, PAGE_SHIFT};
use crate::isa::fields::{field, ra, rb, rc, rt, sign_extend, va128, vb128, vd128};
use crate::state::ThreadState;
use arm64::{simd, Narrow, Reg};
use std::mem::offset_of;

/// Host vector registers (caller-saved, free between guest instructions). TBL takes B and A
/// as a consecutive pair: B in `TABLE`, A in `TABLE + 1`.
const RESULT: Reg = 0;
const TABLE: Reg = 1;
const SECOND: Reg = 2;
const THIRD: Reg = 3;
const TEMP: Reg = 4;
const WRAPPED: Reg = 5;

/// VSCR[SAT] (AltiVec PEM 2.3.2)
const VSCR_SATURATED: u64 = 1;
/// Bytes of a vector; full-vector accesses ignore the low four address bits
const VECTOR_BYTES: u32 = 16;

fn vr(register: usize) -> u32 {
    (offset_of!(ThreadState, vr) + 16 * register) as u32
}

fn vscr() -> u32 {
    offset_of!(ThreadState, vscr) as u32
}

/// Register fields of the two encodings.
fn classic(word: u32) -> (usize, usize, usize) {
    (rt(word), ra(word), rb(word))
}

fn vmx128(word: u32) -> (usize, usize, usize) {
    (
        vd128(word) as usize,
        va128(word) as usize,
        vb128(word) as usize,
    )
}

/// A lane-wise operation; `wrapped` is the modulo operation whose result differs from the
/// saturating one exactly when it saturated.
struct Lanes {
    op: u32,
    size: u32,
    wrapped: Option<u32>,
}

fn lanes(mnemonic: &str) -> Option<Lanes> {
    use simd::*;
    let (op, size, wrapped) = match mnemonic {
        "vaddubm" => (ADD, 0, None),
        "vadduhm" => (ADD, 1, None),
        "vadduwm" => (ADD, 2, None),
        "vsububm" => (SUB, 0, None),
        "vsubuhm" => (SUB, 1, None),
        "vsubuwm" => (SUB, 2, None),
        "vaddubs" => (UQADD, 0, Some(ADD)),
        "vadduhs" => (UQADD, 1, Some(ADD)),
        "vadduws" => (UQADD, 2, Some(ADD)),
        "vaddsbs" => (SQADD, 0, Some(ADD)),
        "vaddshs" => (SQADD, 1, Some(ADD)),
        "vaddsws" => (SQADD, 2, Some(ADD)),
        "vsububs" => (UQSUB, 0, Some(SUB)),
        "vsubuhs" => (UQSUB, 1, Some(SUB)),
        "vsubuws" => (UQSUB, 2, Some(SUB)),
        "vsubsbs" => (SQSUB, 0, Some(SUB)),
        "vsubshs" => (SQSUB, 1, Some(SUB)),
        "vsubsws" => (SQSUB, 2, Some(SUB)),
        "vmaxub" => (UMAX, 0, None),
        "vmaxuh" => (UMAX, 1, None),
        "vmaxuw" => (UMAX, 2, None),
        "vmaxsb" => (SMAX, 0, None),
        "vmaxsh" => (SMAX, 1, None),
        "vmaxsw" => (SMAX, 2, None),
        "vminub" => (UMIN, 0, None),
        "vminuh" => (UMIN, 1, None),
        "vminuw" => (UMIN, 2, None),
        "vminsb" => (SMIN, 0, None),
        "vminsh" => (SMIN, 1, None),
        "vminsw" => (SMIN, 2, None),
        "vavgub" => (URHADD, 0, None),
        "vavguh" => (URHADD, 1, None),
        "vavguw" => (URHADD, 2, None),
        "vavgsb" => (SRHADD, 0, None),
        "vavgsh" => (SRHADD, 1, None),
        "vavgsw" => (SRHADD, 2, None),
        _ => return None,
    };
    Some(Lanes { op, size, wrapped })
}

/// Logic operations, classic and VMX128 (the same semantics).
fn logic(mnemonic: &str) -> Option<(u32, bool)> {
    Some(match mnemonic.trim_end_matches("128") {
        "vand" => (simd::AND, false),
        "vandc" => (simd::BIC, false),
        "vor" => (simd::ORR, false),
        "vxor" => (simd::EOR, false),
        "vnor" => (simd::ORR, true),
        _ => return None,
    })
}

#[derive(Clone, Copy)]
enum Shift {
    Left,
    Right,
    RightArithmetic,
}

/// Element shifts by the low bits of B's element: (kind, lane size).
fn shift(mnemonic: &str) -> Option<(Shift, u32)> {
    use Shift::*;
    Some(match mnemonic.trim_end_matches("128") {
        "vslb" => (Left, 0),
        "vslh" => (Left, 1),
        "vslw" => (Left, 2),
        "vsrb" => (Right, 0),
        "vsrh" => (Right, 1),
        "vsrw" => (Right, 2),
        "vsrab" => (RightArithmetic, 0),
        "vsrah" => (RightArithmetic, 1),
        "vsraw" => (RightArithmetic, 2),
        _ => return None,
    })
}

/// Packs: (narrowing, wide lane size − 1 = narrow lane size).
fn pack(mnemonic: &str) -> Option<(Narrow, u32)> {
    use Narrow::*;
    Some(match mnemonic.trim_end_matches("128") {
        "vpkuhum" => (Truncate, 0),
        "vpkuwum" => (Truncate, 1),
        "vpkshss" => (SignedSaturate, 0),
        "vpkswss" => (SignedSaturate, 1),
        "vpkuhus" => (UnsignedSaturate, 0),
        "vpkuwus" => (UnsignedSaturate, 1),
        "vpkshus" => (SignedToUnsignedSaturate, 0),
        "vpkswus" => (SignedToUnsignedSaturate, 1),
        _ => return None,
    })
}

/// Full-vector and word-element accesses: (store, element bytes or 16, VMX128 register field).
fn access(mnemonic: &str) -> Option<(bool, u32, bool)> {
    Some(match mnemonic {
        "lvx" | "lvxl" => (false, VECTOR_BYTES, false),
        "lvx128" | "lvxl128" => (false, VECTOR_BYTES, true),
        "stvx" | "stvxl" => (true, VECTOR_BYTES, false),
        "stvx128" | "stvxl128" => (true, VECTOR_BYTES, true),
        "stvewx" => (true, 4, false),
        "stvewx128" => (true, 4, true),
        _ => return None,
    })
}

impl Emitter {
    fn load_vr(&mut self, host: Reg, register: usize) {
        self.emit(arm64::ldr_q(host, host::STATE, vr(register)));
    }

    fn store_vr(&mut self, host: Reg, register: usize) {
        self.emit(arm64::str_q(host, host::STATE, vr(register)));
    }

    /// Reverses the 16 bytes of `v` (guest memory order ↔ register).
    fn reverse_vector(&mut self, v: Reg) {
        self.emit(arm64::simd2(simd::REV64, 0, v, v));
        self.emit(arm64::ext(v, v, v, 8));
    }

    /// VSCR[SAT] |= (RESULT != WRAPPED) (clobbers WRAPPED, A, B).
    fn saturation(&mut self) {
        self.emit(arm64::simd3(simd::EOR, 0, WRAPPED, WRAPPED, RESULT));
        self.saturated_if_nonzero();
    }

    /// VSCR[SAT] |= (WRAPPED != 0) (clobbers WRAPPED, A, B).
    fn saturated_if_nonzero(&mut self) {
        use host::*;
        let done = self.asm.label();
        self.emit(arm64::umaxv_bytes(WRAPPED, WRAPPED));
        self.emit(arm64::fmov_to_general(A, WRAPPED));
        self.asm.compare_zero_to(A, false, false, done);
        self.emit(arm64::ldr_w(A, STATE, vscr()));
        self.asm.load_constant(false, B, VSCR_SATURATED);
        self.emit(arm64::logic_reg(false, arm64::Logic::Orr, false, A, A, B));
        self.emit(arm64::str_w(A, STATE, vscr()));
        self.asm.bind(done);
    }

    /// Translates a vector instruction natively; false when it is not one of those.
    pub(super) fn vector(&mut self, handler: u64, mnemonic: &str, word: u32, pc: u32, index: usize) -> bool {
        let fields = if mnemonic.ends_with("128") {
            vmx128(word)
        } else {
            classic(word)
        };
        let (d, a, b) = fields;
        if let Some(lanes) = lanes(mnemonic) {
            self.load_vr(TABLE, a);
            self.load_vr(SECOND, b);
            self.emit(arm64::simd3(lanes.op, lanes.size, RESULT, TABLE, SECOND));
            if let Some(wrapped) = lanes.wrapped {
                self.emit(arm64::simd3(wrapped, lanes.size, WRAPPED, TABLE, SECOND));
                self.saturation();
            }
            self.store_vr(RESULT, d);
            return true;
        }
        if let Some((op, invert)) = logic(mnemonic) {
            self.load_vr(TABLE, a);
            self.load_vr(SECOND, b);
            self.emit(arm64::simd3(op, 0, RESULT, TABLE, SECOND));
            if invert {
                self.emit(arm64::simd2(simd::NOT, 0, RESULT, RESULT));
            }
            self.store_vr(RESULT, d);
            return true;
        }
        if let Some((kind, size)) = shift(mnemonic) {
            // The count is the element's low log2(bits) bits; NEON shifts right by negative
            // counts (of the lane's low byte)
            self.load_vr(TABLE, a);
            self.load_vr(SECOND, b);
            self.emit(arm64::movi(size, TEMP, (8 << size) - 1));
            self.emit(arm64::simd3(simd::AND, 0, SECOND, SECOND, TEMP));
            let op = match kind {
                Shift::Left => simd::USHL,
                Shift::Right => {
                    self.emit(arm64::simd2(simd::NEG, size, SECOND, SECOND));
                    simd::USHL
                }
                Shift::RightArithmetic => {
                    self.emit(arm64::simd2(simd::NEG, size, SECOND, SECOND));
                    simd::SSHL
                }
            };
            self.emit(arm64::simd3(op, size, RESULT, TABLE, SECOND));
            self.store_vr(RESULT, d);
            return true;
        }
        if let Some((op, size)) = pack(mnemonic) {
            // Guest: A's elements then B's; host lanes reversed: B narrowed into the lower half
            self.load_vr(TABLE, a);
            self.load_vr(SECOND, b);
            self.emit(arm64::narrow(op, false, size, RESULT, SECOND));
            self.emit(arm64::narrow(op, true, size, RESULT, TABLE));
            if op != Narrow::Truncate {
                self.pack_saturation(op, size);
            }
            self.store_vr(RESULT, d);
            return true;
        }
        match mnemonic {
            "vsel" | "vsel128" => {
                // vD = (A & !C) | (B & C); VMX128's mask is VD
                let mask = if mnemonic == "vsel" { rc(word) } else { d };
                self.load_vr(RESULT, mask);
                self.load_vr(TABLE, a);
                self.load_vr(SECOND, b);
                self.emit(arm64::simd3(simd::BSL, 0, RESULT, SECOND, TABLE));
                self.store_vr(RESULT, d);
            }
            "vperm" | "vperm128" => {
                let control = if mnemonic == "vperm" {
                    rc(word)
                } else {
                    field(word, 6, 3) as usize
                };
                self.load_vr(TABLE, b);
                self.load_vr(TABLE + 1, a);
                self.load_vr(THIRD, control);
                self.emit(arm64::movi(0, TEMP, 31));
                self.emit(arm64::simd3(simd::BIC, 0, THIRD, TEMP, THIRD));
                self.emit(arm64::tbl2(RESULT, TABLE, THIRD));
                self.store_vr(RESULT, d);
            }
            "vsldoi" | "vsldoi128" => {
                let shift = field(word, 6, 4);
                self.load_vr(TABLE, a);
                if shift != 0 {
                    self.load_vr(SECOND, b);
                    self.emit(arm64::ext(TABLE, SECOND, TABLE, VECTOR_BYTES - shift));
                }
                self.store_vr(TABLE, d);
            }
            "vmrghb" | "vmrghh" | "vmrghw" | "vmrghw128" | "vmrglb" | "vmrglh" | "vmrglw"
            | "vmrglw128" => {
                let base = mnemonic.trim_end_matches("128");
                let size = match base.as_bytes()[base.len() - 1] {
                    b'b' => 0,
                    b'h' => 1,
                    _ => 2,
                };
                let op = if base.starts_with("vmrgh") {
                    simd::ZIP2
                } else {
                    simd::ZIP1
                };
                self.load_vr(TABLE, a);
                self.load_vr(SECOND, b);
                self.emit(arm64::simd3(op, size, RESULT, SECOND, TABLE));
                self.store_vr(RESULT, d);
            }
            "vupkhsb" | "vupkhsb128" | "vupklsb" | "vupklsb128" | "vupkhsh" | "vupklsh" => {
                // Guest high elements are the host's upper half
                let size = if mnemonic.contains("sh") { 1 } else { 0 };
                let upper = mnemonic.starts_with("vupkh");
                let (d, b) = if mnemonic.ends_with("128") {
                    (vd128(word) as usize, vb128(word) as usize)
                } else {
                    (rt(word), rb(word))
                };
                self.load_vr(SECOND, b);
                self.emit(arm64::sign_extend_long(upper, size, RESULT, SECOND));
                self.store_vr(RESULT, d);
            }
            "vspltb" | "vsplth" | "vspltw" | "vspltw128" => {
                let size = match mnemonic.trim_end_matches("128") {
                    "vspltb" => 0,
                    "vsplth" => 1,
                    _ => 2,
                };
                let count = 16 >> size;
                let (d, b) = if mnemonic.ends_with("128") {
                    (vd128(word) as usize, vb128(word) as usize)
                } else {
                    (rt(word), rb(word))
                };
                let element = field(word, 16, 5) & (count - 1);
                self.load_vr(SECOND, b);
                self.emit(arm64::dup_element(size, RESULT, SECOND, count - 1 - element));
                self.store_vr(RESULT, d);
            }
            "vspltisb" | "vspltish" | "vspltisw" | "vspltisw128" => {
                let size = match mnemonic.trim_end_matches("128") {
                    "vspltisb" => 0,
                    "vspltish" => 1,
                    _ => 2,
                };
                let d = if mnemonic.ends_with("128") {
                    vd128(word) as usize
                } else {
                    rt(word)
                };
                let value = sign_extend(field(word, 16, 5), 5) as u32;
                self.asm.load_constant(false, host::A, value as u64);
                self.emit(arm64::dup_general(size, RESULT, host::A));
                self.store_vr(RESULT, d);
            }
            _ => match access(mnemonic) {
                Some((store, bytes, wide_field)) => {
                    let register = if wide_field { vd128(word) as usize } else { rt(word) };
                    self.vector_access(handler, store, bytes, register, word, pc, index);
                }
                None => return false,
            },
        }
        true
    }

    /// VSCR[SAT] for packs: a lane saturated exactly when widening its result back (with the
    /// result's signedness) does not give the source element (clobbers TEMP, WRAPPED).
    fn pack_saturation(&mut self, op: Narrow, size: u32) {
        let signed = op == Narrow::SignedSaturate;
        // Lower half from B (SECOND), upper half from A (TABLE)
        self.widen(signed, false, size, TEMP, RESULT);
        self.emit(arm64::simd3(simd::EOR, 0, TEMP, TEMP, SECOND));
        self.widen(signed, true, size, WRAPPED, RESULT);
        self.emit(arm64::simd3(simd::EOR, 0, WRAPPED, WRAPPED, TABLE));
        self.emit(arm64::simd3(simd::ORR, 0, WRAPPED, WRAPPED, TEMP));
        self.saturated_if_nonzero();
    }

    /// SXTL/UXTL of a half of `n` (narrow lane size `size`).
    fn widen(&mut self, signed: bool, upper: bool, size: u32, d: Reg, n: Reg) {
        let word = arm64::sign_extend_long(upper, size, d, n);
        // UXTL is USHLL: the U bit (29) set
        self.emit(if signed { word } else { word | 1 << 29 });
    }

    /// lvx/stvx (aligned 16 bytes) and stvewx (the word element at the address).
    #[allow(clippy::too_many_arguments)]
    fn vector_access(
        &mut self,
        handler: u64,
        store: bool,
        bytes: u32,
        register: usize,
        word: u32,
        pc: u32,
        index: usize,
    ) {
        use host::*;
        if !self.fast {
            self.fallback_handler(handler, word, pc, index);
            return;
        }
        self.effective_address(super::Form::Indexed, word);
        // Aligned to the access: it never crosses a page
        self.emit(arm64::lsr(false, ADDRESS, ADDRESS, bytes.trailing_zeros()));
        self.emit(arm64::lsl(false, ADDRESS, ADDRESS, bytes.trailing_zeros()));
        let entry = self.asm.label();
        let join = self.asm.label();
        self.emit(arm64::lsr(false, A, ADDRESS, PAGE_SHIFT));
        self.emit(arm64::load_store_register(4, true, B, PAGES, A, true));
        self.asm.compare_zero_to(B, false, false, entry);
        self.emit(arm64::ubfx(false, C, ADDRESS, 0, PAGE_SHIFT));
        self.emit(arm64::sub_imm(false, B, B, 1));
        if store {
            self.emit(arm64::load_store_register(1, true, D, CODE_PAGES, B, false));
            self.asm.compare_zero_to(D, false, true, entry);
        }
        self.emit(arm64::add_reg(true, B, C, B, PAGE_SHIFT));
        if store {
            self.load_vr(RESULT, register);
            self.reverse_vector(RESULT);
            if bytes == VECTOR_BYTES {
                self.emit(arm64::str_q_reg(RESULT, PHYSICAL, B));
            } else {
                // The element's word in guest order, through the context's scratch
                self.emit(arm64::str_q(RESULT, CONTEXT, super::CONTEXT_SCRATCH));
                self.emit(arm64::ubfx(false, C, ADDRESS, 0, 4));
                self.emit(arm64::add_imm(true, D, CONTEXT, super::CONTEXT_SCRATCH));
                self.emit(arm64::load_store_register(4, true, VALUE, D, C, false));
                self.emit(arm64::load_store_register(4, false, VALUE, PHYSICAL, B, false));
            }
        } else {
            self.emit(arm64::ldr_q_reg(RESULT, PHYSICAL, B));
            self.reverse_vector(RESULT);
            self.store_vr(RESULT, register);
        }
        self.asm.bind(join);
        self.slow.push(Slow::Handler {
            entry,
            join,
            handler,
            word,
            pc,
            index,
        });
    }
}
