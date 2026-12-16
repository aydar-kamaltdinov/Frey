//! A small PowerPC assembler for the code enhancements put into guest memory: the handful of
//! instructions they use, branches to labels inside the block, and calls/jumps to absolute
//! title addresses (through the count register, so the block can sit anywhere).

use std::collections::HashMap;

/// Condition register fields the code compares into
pub const CR0: u32 = 0;
pub const CR6: u32 = 6;

/// A block of instructions being assembled, with labels resolved by `finish`
#[derive(Default)]
pub struct Block {
    words: Vec<u32>,
    labels: HashMap<&'static str, usize>,
    /// (instruction index, label, conditional) for branches still to resolve
    branches: Vec<(usize, &'static str, bool)>,
}

/// The branch condition a conditional branch tests: (BO, bit within the CR field)
#[derive(Clone, Copy)]
pub enum Condition {
    Less,
    NotLess,
    Equal,
    NotEqual,
    NotGreater,
}

impl Condition {
    fn fields(self, field: u32) -> (u32, u32) {
        // BO 12: branch if the bit is set; 4: if it is clear
        match self {
            Condition::Less => (12, field * 4),
            Condition::NotLess => (4, field * 4),
            Condition::Equal => (12, field * 4 + 2),
            Condition::NotEqual => (4, field * 4 + 2),
            Condition::NotGreater => (4, field * 4 + 1),
        }
    }
}

fn d_form(opcode: u32, rt: u32, ra: u32, immediate: u32) -> u32 {
    opcode << 26 | rt << 21 | ra << 16 | (immediate & 0xFFFF)
}

fn x_form(rt: u32, ra: u32, rb: u32, extended: u32, record: bool) -> u32 {
    31 << 26 | rt << 21 | ra << 16 | rb << 11 | extended << 1 | record as u32
}

impl Block {
    pub fn word(&mut self, word: u32) {
        self.words.push(word);
    }

    /// Instructions assembled so far
    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.words.len());
    }

    pub fn addi(&mut self, rt: u32, ra: u32, value: i16) {
        self.word(d_form(14, rt, ra, value as u16 as u32));
    }

    /// `rt` = the 32-bit `value` (lis + ori)
    pub fn load_immediate(&mut self, rt: u32, value: u32) {
        self.word(d_form(15, rt, 0, value >> 16));
        self.word(d_form(24, rt, rt, value & 0xFFFF));
    }

    pub fn lwz(&mut self, rt: u32, offset: i16, ra: u32) {
        self.word(d_form(32, rt, ra, offset as u16 as u32));
    }

    pub fn stw(&mut self, rs: u32, offset: i16, ra: u32) {
        self.word(d_form(36, rs, ra, offset as u16 as u32));
    }

    pub fn ld(&mut self, rt: u32, offset: i16, ra: u32) {
        debug_assert_eq!(offset & 3, 0);
        self.word(d_form(58, rt, ra, offset as u16 as u32 & 0xFFFC));
    }

    pub fn std(&mut self, rs: u32, offset: i16, ra: u32) {
        debug_assert_eq!(offset & 3, 0);
        self.word(d_form(62, rs, ra, offset as u16 as u32 & 0xFFFC));
    }

    /// Signed 32-bit compare with an immediate
    pub fn cmpwi(&mut self, field: u32, ra: u32, value: i16) {
        self.word(11 << 26 | field << 23 | ra << 16 | value as u16 as u32);
    }

    /// Unsigned 32-bit compare with an immediate
    pub fn cmplwi(&mut self, field: u32, ra: u32, value: u16) {
        self.word(10 << 26 | field << 23 | ra << 16 | value as u32);
    }

    /// Unsigned 32-bit compare of two registers
    pub fn cmplw(&mut self, field: u32, ra: u32, rb: u32) {
        self.word(31 << 26 | field << 23 | ra << 16 | rb << 11 | 32 << 1);
    }

    /// Signed 32-bit compare of two registers
    pub fn cmpw(&mut self, field: u32, ra: u32, rb: u32) {
        self.word(31 << 26 | field << 23 | ra << 16 | rb << 11);
    }

    pub fn add(&mut self, rt: u32, ra: u32, rb: u32) {
        self.word(x_form(rt, ra, rb, 266, false));
    }

    /// `rt` = `rb` - `ra`; with `record`, CR0 compares the result with 0
    pub fn subf(&mut self, rt: u32, ra: u32, rb: u32, record: bool) {
        self.word(x_form(rt, ra, rb, 40, record));
    }

    pub fn mr(&mut self, ra: u32, rs: u32) {
        self.word(x_form(rs, ra, rs, 444, false));
    }

    pub fn rlwinm(&mut self, ra: u32, rs: u32, shift: u32, first: u32, last: u32, record: bool) {
        self.word(
            21 << 26 | rs << 21 | ra << 16 | shift << 11 | first << 6 | last << 1 | record as u32,
        );
    }

    /// 64-bit rotate left and clear the bits above `first` (rldicl)
    pub fn rldicl(&mut self, ra: u32, rs: u32, shift: u32, first: u32) {
        let first_field = (first & 0x1F) << 1 | first >> 5;
        self.word(
            30 << 26
                | rs << 21
                | ra << 16
                | (shift & 0x1F) << 11
                | first_field << 5
                | (shift >> 5) << 1,
        );
    }

    /// lwarx RT,0,RB: the word at RB, reserved
    pub fn lwarx(&mut self, rt: u32, rb: u32) {
        self.word(x_form(rt, 0, rb, 20, false));
    }

    /// stwcx. RS,0,RB: stores the word if the reservation holds; CR0[EQ] says whether it did
    pub fn stwcx(&mut self, rs: u32, rb: u32) {
        self.word(x_form(rs, 0, rb, 150, true));
    }

    /// sc: a kernel call (the HLE kernel runs the import its address is bound to)
    pub fn sc(&mut self) {
        self.word(0x4400_0002);
    }

    /// blr: return to the caller
    pub fn blr(&mut self) {
        self.word(0x4E80_0020);
    }

    pub fn mtctr(&mut self, rs: u32) {
        // mtspr 9 (the SPR number's halves swapped in the field)
        self.word(31 << 26 | rs << 21 | 9 << 16 | 467 << 1);
    }

    /// Calls the title function at `address` (r12 and the count register used)
    pub fn call(&mut self, address: u32) {
        self.count_register(address);
        self.word(0x4E80_0421); // bctrl
    }

    /// Jumps to the title code at `address` (r12 and the count register used)
    pub fn jump(&mut self, address: u32) {
        self.count_register(address);
        self.word(0x4E80_0420); // bctr
    }

    fn count_register(&mut self, address: u32) {
        self.load_immediate(12, address);
        // lis sign-extends: the target's upper word cleared
        self.rldicl(12, 12, 0, 32);
        self.mtctr(12);
    }

    pub fn branch(&mut self, label: &'static str) {
        self.branches.push((self.words.len(), label, false));
        self.word(18 << 26);
    }

    pub fn branch_if(&mut self, condition: Condition, field: u32, label: &'static str) {
        let (options, bit) = condition.fields(field);
        self.branches.push((self.words.len(), label, true));
        self.word(16 << 26 | options << 21 | bit << 16);
    }

    /// The block's words with every branch pointing at its label
    pub fn finish(mut self) -> Vec<u32> {
        for &(at, label, conditional) in &self.branches {
            let target = *self
                .labels
                .get(label)
                .unwrap_or_else(|| panic!("enhancement code: no label {label}"));
            let offset = (target as i64 - at as i64) * 4;
            let mask = if conditional { 0xFFFC } else { 0x03FF_FFFC };
            self.words[at] |= offset as u32 & mask;
        }
        self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each encoding against a word of a title's own code (its disassembly as the reference)
    #[test]
    fn encodings_match_title_code() {
        let mut block = Block::default();
        block.addi(11, 0, 10); // 3960000A addi r11,0,10
        block.lwz(27, 5284, 24); // 837814A4 lwz r27,5284(r24)
        block.stw(8, 4, 30); // 911E0004 stw r8,4(r30)
        block.ld(11, 376, 29); // E97D0178 ld r11,376(r29)
        block.ld(28, -8, 10); // EB8AFFF8 ld r28,-8(r10)
        block.cmplwi(CR6, 11, 10); // 2B0B000A cmpli cr6,0,r11,10
        block.subf(11, 30, 11, false); // 7D7E5850 subf r11,r30,r11
        block.add(10, 9, 10); // 7D495214 add r10,r9,r10
        block.mr(3, 27); // 7F63DB78 or r3,r27,r27
        block.rlwinm(11, 9, 18, 14, 31, true); // 552B93BF rlwinm. r11,r9,18,14,31
        block.rldicl(4, 28, 32, 32); // 7B840022 rldicl r4,r28,32,32
        block.mtctr(11); // 7D6903A6 mtspr 9,r11
        block.label("target");
        block.branch_if(Condition::NotEqual, CR0, "target"); // 4082xxxx bc 4,2
        block.branch_if(Condition::Equal, CR6, "target"); // 419Axxxx bc 12,26
        assert_eq!(
            block.finish(),
            [
                0x3960000A, 0x837814A4, 0x911E0004, 0xE97D0178, 0xEB8AFFF8, 0x2B0B000A, 0x7D7E5850,
                0x7D495214, 0x7F63DB78, 0x552B93BF, 0x7B840022, 0x7D6903A6, 0x40820000, 0x419AFFFC,
            ]
        );
    }

    #[test]
    fn signed_compares_and_calls() {
        let mut block = Block::default();
        block.cmpwi(CR6, 26, 0); // cmpi cr6,0,r26,0
        block.cmpw(CR6, 11, 10); // cmp cr6,0,r11,r10
        block.std(28, 40, 9);
        block.call(0x8332_2260);
        assert_eq!(
            block.finish(),
            [
                0x2F1A0000, 0x7F0B5000, 0xFB890028, 0x3D808332, 0x618C2260, 0x798C0020, 0x7D8903A6,
                0x4E800421,
            ]
        );
    }
}
