//! Shader warm-up retry: warm-up attempts that failed because their data was still loading
//! are completed once it has loaded.
//!
//! Found in Far Cry 3 (Dunia engine). Its tiled lighting draws with one shader variant per
//! combination of light kinds on a 16×16 tile; a combination whose variant is not in the
//! game's table yet is not drawn for that frame (a black tile). To fill the table ahead of
//! time, a per-frame handler walks a list of ~21 700 keys, 10 a frame. Creating a key's
//! variant succeeds only when the shader object behind it is loaded; a failed attempt starts
//! the load, but the game drops the key and never tries it again (console captures show the
//! black tiles too).
//!
//! The handler's warm-up loop is replaced by the same loop plus a list of keys waiting for
//! their data. Every frame each waiting key is created again: for a key whose load is
//! under way the game's create only looks at the key's record and returns the variant or 0,
//! so the call is the game's own readiness check. A key whose variant now exists goes on as
//! the game sends a warmed-up key; the rest keep waiting. No time is assumed: a key is taken
//! the first frame after its data arrived.
//!
//! The loop is found by its instructions (`PATTERN`), not by address, so every version of a
//! game with this code is covered; the addresses it calls, the global and field offsets are
//! read from the code found.

use super::powerpc::{Block, Condition, CR0, CR6};
use crate::loader::LoadedImage;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;
use frey_cpu::memory::{Memory, MemoryFault};

/// The warm-up loop as Far Cry 3 (title update 5) has it, from the instruction after the
/// handler reads the list length to the call that frees the list. Offsets of fields and
/// globals and branch targets are masked out (`mask`): they differ between versions
const PATTERN: [u32; 45] = [
    0x552B93BF, 0x3BEA01C8, 0x418200AC, 0x837814A4, 0x2B0B000A, 0x40990008, 0x3960000A, 0x2B0B0000,
    0x419A0080, 0x3BDD0158, 0x7D7A5B78, 0x817E0004, 0x7F63DB78, 0x815E0000, 0x556B93BE, 0x811E0004,
    0x55691838, 0x396BFFFF, 0x7D495214, 0x51687022, 0xEB8AFFF8, 0x911E0004, 0x7F84E378, 0x48082981,
    0xE97D0178, 0x7F235840, 0x409A0030, 0x38E00000, 0x38C00000, 0x38A00001, 0x7F84E378, 0x7F63DB78,
    0x48084D9D, 0x28030000, 0x41820010, 0x7B840022, 0x807D01FC, 0x4BFC9E79, 0x375AFFFF, 0x4082FF90,
    0x817D015C, 0x556B0023, 0x4082000C, 0x387D0158, 0x4B46DDD5,
];

/// Indexes into `PATTERN` of the instructions the replacement takes values from
mod at {
    /// `addi r31,r10,<table>`: the table warmed-up variants go into
    pub const TABLE: usize = 1;
    /// `beq <after the loop>` (no list)
    pub const AFTER_LOOP: usize = 2;
    /// `lwz r27,<global>(r24)`: the shader manager
    pub const MANAGER: usize = 3;
    /// `addi r30,r29,<list>`: the warm-up list
    pub const LIST: usize = 9;
    /// The list's pop, as the game does it: the last key read, the length stored one less
    pub const POP: usize = 11;
    pub const POP_LENGTH: usize = 11;
    /// `bl <key kind>`
    pub const KEY_KIND: usize = 23;
    /// `ld r11,<kind>(r29)`: the key kind this handler warms up
    pub const KIND: usize = 24;
    /// `bl <create>`
    pub const CREATE: usize = 32;
    /// `lwz r3,<queue>(r29)`: where warmed-up keys are sent
    pub const QUEUE: usize = 36;
    /// `bl <queue push>`
    pub const QUEUE_PUSH: usize = 37;
    /// `lwz r11,<length>(r29)`: the list's length word
    pub const LENGTH: usize = 40;
    /// `bl <list free>`
    pub const LIST_FREE: usize = 44;
}

/// Which bits of a pattern word must match: branch targets and the immediates of loads,
/// stores and adds (field and global offsets) may differ
fn mask(word: u32) -> u32 {
    match word >> 26 {
        18 => 0xFC00_0003,
        16 => 0xFFFF_0003,
        14 | 15 | 32 | 34 | 36 | 40 | 58 | 62 => 0xFFFF_0000,
        _ => 0xFFFF_FFFF,
    }
}

/// Attempts at new keys a frame, as the game makes them
const ATTEMPTS_PER_FRAME: i16 = 10;

/// The data block: counters, then the waiting keys
const FRAME: i16 = 0;
const WAITING: i16 = 4;
/// The list's length when the frame's loop started (the list is freed when it runs out)
const LENGTH_AT_START: i16 = 8;
/// Keys whose variant was made after waiting, and the frames they waited in all
const COMPLETED: u32 = 12;
const FRAMES_WAITED: u32 = 16;
/// The most keys waiting at once
const MOST_WAITING: u32 = 20;
/// Failed keys a full waiting list could not take
const DROPPED: u32 = 24;
const ENTRIES: i16 = 32;
/// Entry: frame it failed (word), unused word, key (doubleword)
const ENTRY_SIZE: u32 = 16;
const ENTRY_KEY: i16 = ENTRIES + 8;
/// Far Cry 3 has about 1 050 keys failing during its warm-up, most of them waiting at once
const CAPACITY: u32 = 2048;
const DATA_SIZE: u32 = ENTRIES as u32 + CAPACITY * ENTRY_SIZE;

/// Registers of the handler, as its own loop uses them
const KEY: u32 = 28;
const THIS: u32 = 29;
const LIST: u32 = 30;
const MANAGER: u32 = 27;
/// The waiting key looked at, then the attempts left
const COUNTER: u32 = 26;
/// Volatile: the data block (reloaded after every call)
const DATA: u32 = 12;

/// What the replacement takes from the game's loop
struct Found {
    start: u32,
    words: [u32; 45],
}

impl Found {
    fn immediate(&self, index: usize) -> i16 {
        self.words[index] as u16 as i16
    }

    /// The target of the branch at `index`
    fn target(&self, index: usize) -> u32 {
        let word = self.words[index];
        let offset = if word >> 26 == 18 {
            ((word & 0x03FF_FFFC) << 6) as i32 >> 6
        } else {
            (word & 0xFFFC) as u16 as i16 as i32
        };
        (self.start + index as u32 * 4).wrapping_add(offset as u32)
    }
}

/// The game's loop, if its image has it exactly once
fn find(image: &LoadedImage, memory: &mut GuestMemory) -> Result<Found, String> {
    const CHUNK: u32 = 1 << 16;
    let masks = PATTERN.map(mask);
    let first = PATTERN[0] & masks[0];
    let mut found = Vec::new();
    let mut bytes = vec![0u8; (CHUNK + PATTERN.len() as u32 * 4) as usize];
    let end = image.base.saturating_add(image.size);
    let mut chunk = image.base;
    while chunk < end {
        let length = (end - chunk).min(CHUNK + PATTERN.len() as u32 * 4) as usize & !3;
        if memory.read(chunk, &mut bytes[..length]).is_ok() {
            let words: Vec<u32> = bytes[..length]
                .chunks_exact(4)
                .map(|word| u32::from_be_bytes(word.try_into().unwrap()))
                .collect();
            let starts = (CHUNK as usize / 4).min(words.len().saturating_sub(PATTERN.len() - 1));
            for index in 0..starts {
                if words[index] & masks[0] == first
                    && (1..PATTERN.len())
                        .all(|k| words[index + k] & masks[k] == PATTERN[k] & masks[k])
                {
                    let mut copy = [0; 45];
                    copy.copy_from_slice(&words[index..index + PATTERN.len()]);
                    found.push(Found {
                        start: chunk + index as u32 * 4,
                        words: copy,
                    });
                }
            }
        }
        chunk = chunk.saturating_add(CHUNK);
    }
    match found.len() {
        1 => Ok(found.pop().unwrap()),
        0 => Err("the game has no such warm-up loop".into()),
        count => Err(format!(
            "the warm-up loop's instructions are in {count} places"
        )),
    }
}

/// Applies it to the loaded game: its data block, or why not
pub fn apply(
    image: &LoadedImage,
    memory: &mut GuestMemory,
    data: &mut SystemData,
) -> Result<u32, String> {
    let found = find(image, memory)?;
    let fault = |error: MemoryFault| format!("guest memory: {error:?}");
    let block = data.allocate(memory, DATA_SIZE).map_err(fault)?;
    let words = loop_code(&found, block);
    let code = data
        .allocate_code(memory, words.len() as u32 * 4)
        .map_err(fault)?;
    for (index, &word) in words.iter().enumerate() {
        memory
            .write_u32(code + index as u32 * 4, word)
            .map_err(fault)?;
    }
    let mut entry = Block::default();
    entry.jump(code);
    for (index, &word) in entry.finish().iter().enumerate() {
        memory
            .write_u32(found.start + index as u32 * 4, word)
            .map_err(fault)?;
    }
    Ok(block)
}

/// The warm-up loop with its waiting keys; `block` is the data block's address
fn loop_code(found: &Found, block: u32) -> Vec<u32> {
    let mut code = Block::default();
    // The handler's own setup the jump here skipped: r31 = the table being filled
    code.addi(31, 10, found.immediate(at::TABLE));
    code.lwz(MANAGER, found.immediate(at::MANAGER), 24);
    code.addi(LIST, THIS, found.immediate(at::LIST));
    code.load_immediate(DATA, block);
    code.lwz(11, FRAME, DATA);
    code.addi(11, 11, 1);
    code.stw(11, FRAME, DATA);
    list_length(&mut code, found, 11, false);
    code.stw(11, LENGTH_AT_START, DATA);

    // Every waiting key is created again; one that now exists goes on and leaves the list
    code.addi(COUNTER, 0, 0);
    code.label("waiting");
    code.load_immediate(DATA, block);
    code.lwz(11, WAITING, DATA);
    code.cmpw(CR6, COUNTER, 11);
    code.branch_if(Condition::NotLess, CR6, "new_keys");
    entry(&mut code, 9, COUNTER);
    code.ld(KEY, ENTRY_KEY, 9);
    create(&mut code, found);
    code.cmplwi(CR0, 3, 0);
    code.branch_if(Condition::Equal, CR0, "still_waiting");
    send(&mut code, found);
    // The game's queue full: the key waits for the next frame
    code.cmplwi(CR0, 3, 0);
    code.branch_if(Condition::Equal, CR0, "still_waiting");
    code.load_immediate(DATA, block);
    entry(&mut code, 9, COUNTER);
    code.lwz(7, FRAME, DATA);
    code.lwz(6, ENTRIES, 9);
    code.subf(7, 6, 7, false);
    add_to(&mut code, FRAMES_WAITED, 7, 6);
    code.addi(7, 0, 1);
    add_to(&mut code, COMPLETED, 7, 6);
    // The last waiting key takes its place
    code.lwz(11, WAITING, DATA);
    code.addi(11, 11, -1);
    code.stw(11, WAITING, DATA);
    entry(&mut code, 8, 11);
    code.lwz(7, ENTRIES, 8);
    code.stw(7, ENTRIES, 9);
    code.ld(7, ENTRY_KEY, 8);
    code.std(7, ENTRY_KEY, 9);
    code.branch("waiting");
    code.label("still_waiting");
    code.addi(COUNTER, COUNTER, 1);
    code.branch("waiting");

    // New keys from the list, as many a frame as the game takes
    code.label("new_keys");
    code.addi(COUNTER, 0, ATTEMPTS_PER_FRAME);
    code.label("attempt");
    code.cmpwi(CR6, COUNTER, 0);
    code.branch_if(Condition::Equal, CR6, "done");
    list_length(&mut code, found, 11, true);
    code.branch_if(Condition::Equal, CR0, "done");
    for &word in &found.words[at::POP..at::POP + at::POP_LENGTH] {
        code.word(word);
    }
    // Only keys of the kind the handler warms up
    code.mr(3, MANAGER);
    code.mr(4, KEY);
    code.call(found.target(at::KEY_KIND));
    code.ld(11, found.immediate(at::KIND), THIS);
    code.word(0x7F23_5840); // cmpld cr6,r3,r11
    code.branch_if(Condition::NotEqual, CR6, "next");
    create(&mut code, found);
    code.cmplwi(CR0, 3, 0);
    code.branch_if(Condition::Equal, CR0, "failed");
    send(&mut code, found);
    code.branch("next");

    // Failed: the key waits for its data
    code.label("failed");
    code.load_immediate(DATA, block);
    code.lwz(11, WAITING, DATA);
    code.cmplwi(CR6, 11, CAPACITY as u16);
    code.branch_if(Condition::NotLess, CR6, "full");
    entry(&mut code, 9, 11);
    code.lwz(8, FRAME, DATA);
    code.stw(8, ENTRIES, 9);
    code.std(KEY, ENTRY_KEY, 9);
    code.addi(11, 11, 1);
    code.stw(11, WAITING, DATA);
    code.lwz(8, MOST_WAITING as i16, DATA);
    code.cmplw(CR6, 11, 8);
    code.branch_if(Condition::NotGreater, CR6, "next");
    code.stw(11, MOST_WAITING as i16, DATA);
    code.branch("next");
    code.label("full");
    code.addi(7, 0, 1);
    add_to(&mut code, DROPPED, 7, 6);

    code.label("next");
    code.addi(COUNTER, COUNTER, -1);
    code.branch("attempt");

    // The list ran out this frame: freed as the game does
    code.label("done");
    code.load_immediate(DATA, block);
    code.lwz(11, LENGTH_AT_START, DATA);
    code.cmpwi(CR6, 11, 0);
    code.branch_if(Condition::Equal, CR6, "out");
    code.lwz(11, found.immediate(at::LENGTH), THIS);
    code.word(0x556B_0023); // rlwinm. r11,r11,0,0,17
    code.branch_if(Condition::NotEqual, CR0, "out");
    code.addi(3, THIS, found.immediate(at::LIST));
    code.call(found.target(at::LIST_FREE));
    code.label("out");
    code.jump(found.target(at::AFTER_LOOP));
    code.finish()
}

/// r3 = the game's create for KEY (0: its data is not loaded)
fn create(code: &mut Block, found: &Found) {
    code.addi(7, 0, 0);
    code.addi(6, 0, 0);
    code.addi(5, 0, 1);
    code.mr(4, KEY);
    code.mr(3, MANAGER);
    code.call(found.target(at::CREATE));
}

/// KEY sent on as the game sends a warmed-up key; r3 = 0 when its queue was full
fn send(code: &mut Block, found: &Found) {
    code.rldicl(4, KEY, 32, 32);
    code.lwz(3, found.immediate(at::QUEUE), THIS);
    code.call(found.target(at::QUEUE_PUSH));
}

/// `target` = the warm-up list's length (the upper 18 bits of its length word)
fn list_length(code: &mut Block, found: &Found, target: u32, record: bool) {
    code.lwz(target, found.immediate(at::LENGTH), THIS);
    code.rlwinm(target, target, 18, 14, 31, record);
}

/// `target` = the data block + entry `index` × ENTRY_SIZE (entry fields are at ENTRIES on)
fn entry(code: &mut Block, target: u32, index: u32) {
    // index × 16, index below CAPACITY (2048)
    code.rlwinm(target, index, 4, 17, 27, false);
    code.add(target, target, DATA);
}

/// The counter at `offset` += `value` (`scratch` used)
fn add_to(code: &mut Block, offset: u32, value: u32, scratch: u32) {
    code.lwz(scratch, offset as i16, DATA);
    code.add(scratch, scratch, value);
    code.stw(scratch, offset as i16, DATA);
}

/// Its counters for the report
pub fn summary(memory: &GuestMemory, block: u32) -> String {
    let word = |offset: u32| memory.peek_u32(block + offset).unwrap_or(0);
    let completed = word(COMPLETED);
    let average = if completed == 0 {
        0.0
    } else {
        word(FRAMES_WAITED) as f64 / completed as f64
    };
    format!(
        "{completed} keys made after waiting for their data ({average:.1} frames on average), \
         {} still waiting, at most {} at once, {} dropped by a full list",
        word(WAITING as u32),
        word(MOST_WAITING),
        word(DROPPED)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn far_cry_3() -> Found {
        Found {
            start: 0x8329_F884,
            words: PATTERN,
        }
    }

    #[test]
    fn values_read_from_the_loop() {
        let found = far_cry_3();
        assert_eq!(found.immediate(at::TABLE), 456);
        assert_eq!(found.immediate(at::MANAGER), 5284);
        assert_eq!(found.immediate(at::LIST), 344);
        assert_eq!(found.immediate(at::KIND), 376);
        assert_eq!(found.immediate(at::QUEUE), 508);
        assert_eq!(found.immediate(at::LENGTH), 348);
        assert_eq!(found.target(at::AFTER_LOOP), 0x8329_F938);
        assert_eq!(found.target(at::KEY_KIND), 0x8332_2260);
        assert_eq!(found.target(at::CREATE), 0x8332_46A0);
        assert_eq!(found.target(at::QUEUE_PUSH), 0x8326_9790);
        assert_eq!(found.target(at::LIST_FREE), 0x8270_D708);
    }

    #[test]
    fn pop_takes_the_key_and_stores_the_shorter_length() {
        let pop = &PATTERN[at::POP..at::POP + at::POP_LENGTH];
        assert_eq!(pop[0], 0x817E_0004); // lwz r11,4(r30): the length word
        assert!(pop.contains(&0xEB8A_FFF8)); // ld r28,-8(r10): the key
        assert_eq!(*pop.last().unwrap(), 0x911E_0004); // stw r8,4(r30): one less
    }

    #[test]
    fn capacity_fits_the_entry_mask() {
        // entry() keeps bits 17-27 after a shift of 4: indexes below 2048
        assert_eq!(CAPACITY * ENTRY_SIZE, 1 << 15);
    }

    #[test]
    fn branches_stay_inside() {
        let words = loop_code(&far_cry_3(), 0x4000_0000);
        for (index, &word) in words.iter().enumerate() {
            let offset = match word >> 26 {
                16 => (word & 0xFFFC) as i16 as i64,
                18 => ((word & 0x03FF_FFFC) << 6) as i32 as i64 >> 6,
                _ => continue,
            };
            let target = index as i64 + offset / 4;
            assert!(
                (0..words.len() as i64).contains(&target),
                "branch at {index}"
            );
        }
    }

    #[test]
    fn pattern_masks_keep_the_shape() {
        // The version without the title update differs only in masked bits
        let base = {
            let mut words = PATTERN;
            words[at::MANAGER] = 0x8378_0994;
            words[at::KEY_KIND] = 0x4808_20F1;
            words[at::CREATE] = 0x4808_45A5;
            words[at::QUEUE_PUSH] = 0x4BFC_9A39;
            words[at::LIST_FREE] = 0x4B16_DC6D;
            words
        };
        for (k, (&a, &b)) in PATTERN.iter().zip(&base).enumerate() {
            assert_eq!(a & mask(a), b & mask(a), "word {k}");
        }
    }
}
