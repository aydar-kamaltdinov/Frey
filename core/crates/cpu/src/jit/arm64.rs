//! A small AArch64 assembler for the JIT: each function returns the encoding of one host
//! instruction (ARM ARM C6), and [`Assembler`] collects them with labels that may be bound
//! before or after the branches to them. Only what the translator emits is here.

/// Host registers by number; 31 is XZR or SP depending on the instruction.
pub type Reg = u32;
pub const ZR: Reg = 31;
pub const SP: Reg = 31;
pub const FP: Reg = 29;
pub const LR: Reg = 30;

pub const INSTRUCTION_BYTES: usize = 4;

/// Condition codes (B.cond, CSEL, CSET).
#[allow(dead_code)]
pub mod cond {
    pub const EQ: u32 = 0;
    pub const NE: u32 = 1;
    /// Unsigned higher or same / lower
    pub const HS: u32 = 2;
    pub const LO: u32 = 3;
    /// Unsigned higher / lower or same
    pub const HI: u32 = 8;
    pub const LS: u32 = 9;
    pub const GE: u32 = 10;
    pub const LT: u32 = 11;
    pub const GT: u32 = 12;
    pub const LE: u32 = 13;
}

// Loads and stores, unsigned scaled offset

/// LDR/STR of `bytes` (1, 2, 4, 8) at [Xn, #offset]; `offset` a multiple of `bytes`.
pub fn load_store_offset(bytes: u32, load: bool, t: Reg, n: Reg, offset: u32) -> u32 {
    debug_assert!(offset % bytes == 0 && offset / bytes < 4096);
    let size = bytes.trailing_zeros();
    (size << 30) | 0x3900_0000 | ((load as u32) << 22) | ((offset / bytes) << 10) | (n << 5) | t
}

pub fn ldr_x(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(8, true, t, n, offset)
}
pub fn str_x(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(8, false, t, n, offset)
}
pub fn ldr_w(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(4, true, t, n, offset)
}
pub fn str_w(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(4, false, t, n, offset)
}
pub fn ldrb(t: Reg, n: Reg, offset: u32) -> u32 {
    load_store_offset(1, true, t, n, offset)
}

/// LDR/STR of `bytes` at [Xn, Xm] (`scaled`: Xm LSL log2(bytes)).
pub fn load_store_register(bytes: u32, load: bool, t: Reg, n: Reg, m: Reg, scaled: bool) -> u32 {
    let size = bytes.trailing_zeros();
    // option 011 = LSL/UXTX
    (size << 30)
        | 0x3820_6800
        | ((load as u32) << 22)
        | (m << 16)
        | ((scaled as u32) << 12)
        | (n << 5)
        | t
}

/// STP / LDP Xa, Xb, [SP, #offset]! / [SP], #offset / [SP, #offset].
pub fn stp_pre(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA980_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
pub fn ldp_post(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA8C0_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
pub fn stp(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA900_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}
pub fn ldp(a: Reg, b: Reg, offset: i32) -> u32 {
    0xA940_0000 | ((((offset / 8) as u32) & 0x7f) << 15) | (b << 10) | (SP << 5) | a
}

// Arithmetic. `wide` selects X (64-bit) over W (32-bit) registers.

fn sf(wide: bool) -> u32 {
    (wide as u32) << 31
}

/// ADD / SUB Xd|SP, Xn|SP, #imm12.
pub fn add_imm(wide: bool, d: Reg, n: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 4096);
    sf(wide) | 0x1100_0000 | (imm << 10) | (n << 5) | d
}
pub fn sub_imm(wide: bool, d: Reg, n: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 4096);
    sf(wide) | 0x5100_0000 | (imm << 10) | (n << 5) | d
}
/// CMP Rn, #imm12 (SUBS ZR).
pub fn cmp_imm(wide: bool, n: Reg, imm: u32) -> u32 {
    debug_assert!(imm < 4096);
    sf(wide) | 0x7100_001F | (imm << 10) | (n << 5)
}

/// ADD / SUB Rd, Rn, Rm, LSL #shift.
pub fn add_reg(wide: bool, d: Reg, n: Reg, m: Reg, shift: u32) -> u32 {
    sf(wide) | 0x0B00_0000 | (m << 16) | (shift << 10) | (n << 5) | d
}
pub fn sub_reg(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x4B00_0000 | (m << 16) | (n << 5) | d
}
/// CMP Rn, Rm (SUBS ZR).
pub fn cmp_reg(wide: bool, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x6B00_001F | (m << 16) | (n << 5)
}
/// MUL Rd, Rn, Rm (MADD with ZR).
pub fn mul(wide: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide) | 0x1B00_7C00 | (m << 16) | (n << 5) | d
}

/// Logical shifted register: AND, ORR, EOR, and their inverted-operand forms.
#[derive(Clone, Copy)]
pub enum Logic {
    And = 0,
    Orr = 1,
    Eor = 2,
}

/// <op> Rd, Rn, Rm (`invert`: BIC / ORN / EON — Rm inverted).
pub fn logic_reg(wide: bool, op: Logic, invert: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    sf(wide)
        | 0x0A00_0000
        | ((op as u32) << 29)
        | ((invert as u32) << 21)
        | (m << 16)
        | (n << 5)
        | d
}

/// MOV Xd, Xm.
pub fn mov(d: Reg, m: Reg) -> u32 {
    logic_reg(true, Logic::Orr, false, d, ZR, m)
}
/// MOV Xd, SP / MOV SP, Xn (ADD #0).
pub fn mov_sp(d: Reg, n: Reg) -> u32 {
    add_imm(true, d, n, 0)
}

/// MOVZ / MOVK / MOVN Rd, #imm16, LSL #(16 * hw).
pub fn movz(wide: bool, d: Reg, imm: u32, hw: u32) -> u32 {
    sf(wide) | 0x5280_0000 | (hw << 21) | ((imm & 0xffff) << 5) | d
}
pub fn movk(wide: bool, d: Reg, imm: u32, hw: u32) -> u32 {
    sf(wide) | 0x7280_0000 | (hw << 21) | ((imm & 0xffff) << 5) | d
}

/// Bitfield moves (UBFM / SBFM / BFM).
pub fn ubfm(wide: bool, d: Reg, n: Reg, immr: u32, imms: u32) -> u32 {
    sf(wide) | 0x5300_0000 | ((wide as u32) << 22) | (immr << 16) | (imms << 10) | (n << 5) | d
}
pub fn sbfm(wide: bool, d: Reg, n: Reg, immr: u32, imms: u32) -> u32 {
    sf(wide) | 0x1300_0000 | ((wide as u32) << 22) | (immr << 16) | (imms << 10) | (n << 5) | d
}
pub fn bfm(wide: bool, d: Reg, n: Reg, immr: u32, imms: u32) -> u32 {
    sf(wide) | 0x3300_0000 | ((wide as u32) << 22) | (immr << 16) | (imms << 10) | (n << 5) | d
}

fn width(wide: bool) -> u32 {
    if wide {
        64
    } else {
        32
    }
}

/// LSR / LSL Rd, Rn, #shift.
pub fn lsr(wide: bool, d: Reg, n: Reg, shift: u32) -> u32 {
    ubfm(wide, d, n, shift, width(wide) - 1)
}
pub fn lsl(wide: bool, d: Reg, n: Reg, shift: u32) -> u32 {
    let bits = width(wide);
    ubfm(wide, d, n, (bits - shift) % bits, bits - 1 - shift)
}
/// UBFX Rd, Rn, #lsb, #width.
pub fn ubfx(wide: bool, d: Reg, n: Reg, lsb: u32, bits: u32) -> u32 {
    ubfm(wide, d, n, lsb, lsb + bits - 1)
}
/// BFI Rd, Rn, #lsb, #width.
pub fn bfi(wide: bool, d: Reg, n: Reg, lsb: u32, bits: u32) -> u32 {
    let total = width(wide);
    bfm(wide, d, n, (total - lsb) % total, bits - 1)
}
/// SXTB / SXTH / SXTW Xd, Wn: sign extension of the low `bits` to 64 bits.
pub fn sign_extend(d: Reg, n: Reg, bits: u32) -> u32 {
    sbfm(true, d, n, 0, bits - 1)
}
/// ROR Xd, Xn, #shift (EXTR Xd, Xn, Xn).
pub fn ror_x(d: Reg, n: Reg, shift: u32) -> u32 {
    0x93C0_0000 | (n << 16) | (shift << 10) | (n << 5) | d
}

/// REV of the low `bytes` (2, 4, 8): REV16 W, REV W, REV X.
pub fn rev(bytes: u32, d: Reg, n: Reg) -> u32 {
    match bytes {
        2 => 0x5AC0_0400 | (n << 5) | d,
        4 => 0x5AC0_0800 | (n << 5) | d,
        _ => 0xDAC0_0C00 | (n << 5) | d,
    }
}

/// EOR Wd, Wn, #1.
pub fn eor_one(d: Reg, n: Reg) -> u32 {
    0x5200_0000 | (n << 5) | d
}

/// CSET Wd, cond (CSINC Wd, WZR, WZR, !cond).
pub fn cset(d: Reg, condition: u32) -> u32 {
    0x1A9F_07E0 | ((condition ^ 1) << 12) | d
}
/// CSEL Rd, Rn, Rm, cond.
pub fn csel(wide: bool, d: Reg, n: Reg, m: Reg, condition: u32) -> u32 {
    sf(wide) | 0x1A80_0000 | (m << 16) | (condition << 12) | (n << 5) | d
}

// Control flow

pub fn br(n: Reg) -> u32 {
    0xD61F_0000 | (n << 5)
}

pub fn blr(n: Reg) -> u32 {
    0xD63F_0000 | (n << 5)
}
pub fn ret() -> u32 {
    0xD65F_03C0
}

fn b(offset: i32) -> u32 {
    0x1400_0000 | ((offset as u32) & 0x03ff_ffff)
}
fn b_cond(condition: u32, offset: i32) -> u32 {
    0x5400_0000 | (((offset as u32) & 0x7ffff) << 5) | condition
}
/// CBZ / CBNZ of Wt or Xt.
fn compare_zero(t: Reg, wide: bool, nonzero: bool, offset: i32) -> u32 {
    sf(wide) | 0x3400_0000 | ((nonzero as u32) << 24) | (((offset as u32) & 0x7ffff) << 5) | t
}

/// A branch site waiting for its label's position.
#[derive(Clone, Copy)]
enum Site {
    B(usize),
    Cond(usize, u32),
    CompareZero(usize, Reg, bool, bool),
}

/// A branch target: an index into the assembler's labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

#[derive(Default)]
pub struct Assembler {
    pub code: Vec<u32>,
    /// Where each label was bound (instruction index)
    labels: Vec<Option<usize>>,
    sites: Vec<(Label, Site)>,
}

impl Assembler {
    pub fn emit(&mut self, word: u32) {
        self.code.push(word);
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    /// Places `label` at the next instruction.
    pub fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none());
        self.labels[label.0] = Some(self.code.len());
    }

    pub fn b_to(&mut self, label: Label) {
        self.sites.push((label, Site::B(self.code.len())));
        self.emit(0);
    }

    pub fn b_cond_to(&mut self, condition: u32, label: Label) {
        self.sites
            .push((label, Site::Cond(self.code.len(), condition)));
        self.emit(0);
    }

    /// CBZ / CBNZ (`nonzero`) of Wt (`wide` false) or Xt.
    pub fn compare_zero_to(&mut self, t: Reg, wide: bool, nonzero: bool, label: Label) {
        self.sites
            .push((label, Site::CompareZero(self.code.len(), t, wide, nonzero)));
        self.emit(0);
    }

    /// Loads a constant into Wd / Xd with MOVZ and the MOVKs it needs.
    pub fn load_constant(&mut self, wide: bool, d: Reg, value: u64) {
        let parts = if wide { 4 } else { 2 };
        self.emit(movz(wide, d, value as u32, 0));
        for hw in 1..parts {
            let part = (value >> (16 * hw)) as u32 & 0xffff;
            if part != 0 {
                self.emit(movk(wide, d, part, hw));
            }
        }
    }

    /// The code with every branch resolved.
    pub fn finish(mut self) -> Vec<u32> {
        for (label, site) in std::mem::take(&mut self.sites) {
            let target = self.labels[label.0].expect("branch to an unbound label") as i32;
            match site {
                Site::B(at) => self.code[at] = b(target - at as i32),
                Site::Cond(at, condition) => self.code[at] = b_cond(condition, target - at as i32),
                Site::CompareZero(at, t, wide, nonzero) => {
                    self.code[at] = compare_zero(t, wide, nonzero, target - at as i32)
                }
            }
        }
        self.code
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected words from the system assembler (clang, arm64)
    #[test]
    fn encodings_match_the_assembler() {
        assert_eq!(ldr_x(9, 19, 0x10), 0xf9400a69); // ldr x9, [x19, #16]
        assert_eq!(str_w(9, 19, 0x8), 0xb9000a69); // str w9, [x19, #8]
        assert_eq!(ldrb(10, 19, 0x101), 0x3944066a); // ldrb w10, [x19, #257]
        assert_eq!(stp_pre(FP, LR, -64), 0xa9bc7bfd); // stp x29, x30, [sp, #-64]!
        assert_eq!(ldp_post(FP, LR, 64), 0xa8c47bfd); // ldp x29, x30, [sp], #64
        assert_eq!(movz(true, 9, 0x1234, 1), 0xd2a24689); // mov x9, #0x12340000
        assert_eq!(movk(true, 9, 0xbeef, 3), 0xf2f7dde9); // movk x9, #0xbeef, lsl #48
        assert_eq!(mov(0, 20), 0xaa1403e0); // mov x0, x20
        assert_eq!(blr(16), 0xd63f0200);
    }
}

#[cfg(test)]
mod system_assembler {
    use super::*;

    /// Every encoder against the system assembler, when one is installed (macOS with Xcode
    /// tools): `cargo test -p frey-cpu encodings_against_clang -- --nocapture`.
    #[test]
    fn encodings_against_clang() {
        let cases: Vec<(u32, &str)> = vec![
            (ldr_w(9, 19, 0x24), "ldr w9, [x19, #0x24]"),
            (load_store_offset(2, true, 3, 4, 6), "ldrh w3, [x4, #6]"),
            (load_store_offset(8, false, 3, 4, 16), "str x3, [x4, #16]"),
            (
                load_store_register(4, true, 10, 21, 9, true),
                "ldr w10, [x21, x9, lsl #2]",
            ),
            (
                load_store_register(1, true, 12, 22, 10, false),
                "ldrb w12, [x22, x10]",
            ),
            (
                load_store_register(2, false, 13, 22, 10, false),
                "strh w13, [x22, x10]",
            ),
            (
                load_store_register(8, true, 12, 22, 10, false),
                "ldr x12, [x22, x10]",
            ),
            (
                load_store_register(4, false, 13, 22, 10, false),
                "str w13, [x22, x10]",
            ),
            (stp(19, 20, 16), "stp x19, x20, [sp, #16]"),
            (ldp(23, 24, 48), "ldp x23, x24, [sp, #48]"),
            (add_imm(false, 24, 9, 0x7ff), "add w24, w9, #0x7ff"),
            (sub_imm(true, 9, 9, 1), "sub x9, x9, #1"),
            (cmp_imm(false, 11, 0xffc), "cmp w11, #0xffc"),
            (add_reg(true, 10, 11, 10, 12), "add x10, x11, x10, lsl #12"),
            (add_reg(false, 24, 9, 10, 0), "add w24, w9, w10"),
            (sub_reg(true, 9, 10, 11), "sub x9, x10, x11"),
            (cmp_reg(false, 9, 10), "cmp w9, w10"),
            (mul(false, 9, 10, 11), "mul w9, w10, w11"),
            (
                logic_reg(true, Logic::And, false, 9, 10, 11),
                "and x9, x10, x11",
            ),
            (
                logic_reg(true, Logic::Orr, true, 9, 10, 11),
                "orn x9, x10, x11",
            ),
            (
                logic_reg(true, Logic::And, true, 9, 10, 11),
                "bic x9, x10, x11",
            ),
            (
                logic_reg(true, Logic::Eor, false, 9, 10, 11),
                "eor x9, x10, x11",
            ),
            (
                logic_reg(false, Logic::Orr, false, 9, 10, 11),
                "orr w9, w10, w11",
            ),
            (mov_sp(FP, SP), "mov x29, sp"),
            (movz(false, 9, 0xabcd, 1), "mov w9, #0xabcd0000"),
            (movk(false, 9, 0x1234, 0), "movk w9, #0x1234"),
            (lsr(false, 9, 24, 12), "lsr w9, w24, #12"),
            (lsl(true, 9, 9, 2), "lsl x9, x9, #2"),
            (lsr(true, 9, 9, 2), "lsr x9, x9, #2"),
            (ubfx(false, 10, 10, 5, 1), "ubfx w10, w10, #5, #1"),
            (ubfx(false, 11, 24, 0, 12), "ubfx w11, w24, #0, #12"),
            (bfi(false, 13, 11, 28, 4), "bfi w13, w11, #28, #4"),
            (bfi(false, 13, 11, 0, 4), "bfi w13, w11, #0, #4"),
            (bfi(true, 9, 9, 32, 32), "bfi x9, x9, #32, #32"),
            (sign_extend(9, 9, 16), "sxth x9, w9"),
            (sign_extend(9, 9, 32), "sxtw x9, w9"),
            (sign_extend(9, 9, 8), "sxtb x9, w9"),
            (ror_x(9, 9, 60), "ror x9, x9, #60"),
            (rev(2, 13, 12), "rev16 w13, w12"),
            (rev(4, 13, 12), "rev w13, w12"),
            (rev(8, 13, 12), "rev x13, x12"),
            (eor_one(10, 10), "eor w10, w10, #1"),
            (cset(11, cond::LT), "cset w11, lt"),
            (cset(11, cond::HI), "cset w11, hi"),
            (csel(false, 12, 12, 13, cond::NE), "csel w12, w12, w13, ne"),
            (csel(true, 12, 12, 13, cond::EQ), "csel x12, x12, x13, eq"),
            (ret(), "ret"),
            (br(14), "br x14"),
            (cmp_reg(true, 13, 11), "cmp x13, x11"),
            (ubfx(false, 12, 11, 2, 16), "ubfx w12, w11, #2, #16"),
        ];
        let dir = std::env::temp_dir().join(format!("frey-arm64-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("cases.s");
        let text: String = cases.iter().map(|(_, asm)| format!("{asm}\n")).collect();
        std::fs::write(&source, text).unwrap();
        let object = dir.join("cases.o");
        let Ok(status) = std::process::Command::new("clang")
            .args(["-c", "-arch", "arm64", "-o"])
            .arg(&object)
            .arg(&source)
            .status()
        else {
            return;
        };
        assert!(status.success());
        let output = std::process::Command::new("objdump")
            .arg("-d")
            .arg(&object)
            .output()
            .unwrap();
        let listing = String::from_utf8_lossy(&output.stdout);
        // "       c: b8697aaa     	ldr	w10, [x21, x9, lsl #2]"
        let words: Vec<u32> = listing
            .lines()
            .filter_map(|line| {
                let (_, rest) = line.split_once(": ")?;
                let hex = rest.split_whitespace().next()?;
                (hex.len() == 8)
                    .then(|| u32::from_str_radix(hex, 16).ok())
                    .flatten()
            })
            .collect();
        assert_eq!(words.len(), cases.len(), "{listing}");
        let mut wrong = Vec::new();
        for ((ours, asm), theirs) in cases.iter().zip(&words) {
            if ours != theirs {
                wrong.push(format!("{asm}: ours {ours:08x}, assembler {theirs:08x}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
