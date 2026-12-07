// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Text form of Xenos shader microcode, in the syntax of Mesa's `disasm-a2xx.c` so listings can
//! be compared: CF clauses with their ALU/FETCH instructions indented under them.

use std::fmt::Write as _;

use super::ucode::*;

const CHANNELS: [char; 4] = ['x', 'y', 'z', 'w'];
/// Fetch destination channel selects
const FETCH_CHANNELS: [char; 8] = ['x', 'y', 'z', 'w', '0', '1', '?', '_'];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Vertex,
    Pixel,
}

/// The 96-bit slots of a shader.
pub fn slots(words: &[u32]) -> Vec<Slot> {
    words
        .chunks_exact(3)
        .map(|chunk| Slot::from_words([chunk[0], chunk[1], chunk[2]]))
        .collect()
}

fn source(text: &mut String, source: AluSource) {
    if source.negate {
        text.push('-');
    }
    if source.absolute {
        text.push('|');
    }
    let _ = write!(
        text,
        "{}{}",
        if source.temporary { 'R' } else { 'C' },
        source.index
    );
    if source.swizzle != 0 {
        text.push('.');
        for channel in source.channels() {
            text.push(CHANNELS[channel as usize]);
        }
    }
    if source.absolute {
        text.push('|');
    }
}

fn destination(text: &mut String, index: u32, mask: u32, export: bool) {
    let _ = write!(text, "{}{index}", if export { "export" } else { "R" });
    if mask != 0xF {
        text.push('.');
        for (channel, name) in CHANNELS.iter().enumerate() {
            text.push(if mask & (1 << channel) != 0 {
                *name
            } else {
                '_'
            });
        }
    }
}

fn export_comment(text: &mut String, stage: Stage, index: u32) {
    let name = match (stage, index) {
        (Stage::Vertex, 62) => "position",
        (Stage::Vertex, 63) => "point size",
        (Stage::Pixel, 0) => "color 0",
        _ => return,
    };
    let _ = write!(text, "\t; {name}");
}

fn alu(text: &mut String, alu: Alu, stage: Stage, serialize: bool) {
    let (name, sources) = VECTOR_OPCODES[alu.vector_opcode() as usize];
    // Debugging (env FREY_DISASM_RAW): the instruction's three words
    if std::env::var("FREY_DISASM_RAW").is_ok() {
        let _ = write!(
            text,
            "\t\t[{:08X} {:08X} {:08X}]\n",
            alu.0.bits(0, 32),
            alu.0.bits(32, 32),
            alu.0.bits(64, 32)
        );
    }
    let _ = write!(
        text,
        "\t   {}ALU:\t{name}",
        if serialize { "(S)" } else { "   " }
    );
    if alu.predicate_select() & 2 != 0 {
        text.push_str(if alu.predicate_select() & 1 != 0 {
            "EQ"
        } else {
            "NE"
        });
    }
    text.push('\t');
    destination(
        text,
        alu.vector_dest(),
        alu.vector_write_mask(),
        alu.export(),
    );
    text.push_str(" = ");
    if sources == 3 {
        source(text, alu.source(3));
        text.push_str(", ");
    }
    source(text, alu.source(1));
    if sources > 1 {
        text.push_str(", ");
        source(text, alu.source(2));
    }
    if alu.vector_clamp() {
        text.push_str(" CLAMP");
    }
    if alu.export() {
        export_comment(text, stage, alu.vector_dest());
    }
    text.push('\n');
    // Every scalar operation but none (opcode 63) is listed, with an empty mask too: it still
    // sets PS for a following *_PREV (predicate and kill ops act besides)
    const SCALAR_NONE: u32 = 63;
    if alu.scalar_opcode() != SCALAR_NONE {
        let _ = write!(
            text,
            "\t\t    \t{}\t",
            SCALAR_OPCODES[alu.scalar_opcode() as usize]
        );
        // An export's scalar result goes to the vector's export (as the translator writes it)
        let scalar_dest = if alu.export() {
            alu.vector_dest()
        } else {
            alu.scalar_dest()
        };
        destination(text, scalar_dest, alu.scalar_write_mask(), alu.export());
        // The field itself, where it names another export (`questions::alu`)
        if alu.export() && alu.scalar_write_mask() != 0 && alu.scalar_dest() != alu.vector_dest() {
            let _ = write!(text, " [scalar_dest {}]", alu.scalar_dest());
        }
        text.push_str(" = ");
        if (CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST).contains(&alu.scalar_opcode()) {
            let operands = alu.constant_scalar_operands();
            let _ = write!(
                text,
                "{}C{}.{}, R{}.{}",
                if operands.negate { "-" } else { "" },
                operands.constant,
                CHANNELS[operands.constant_channel as usize],
                operands.register,
                CHANNELS[operands.register_channel as usize]
            );
            // Debugging (env FREY_DISASM_RAW): the raw source-3 fields the operands come from
            if std::env::var("FREY_DISASM_RAW").is_ok() {
                let src3 = alu.source(3);
                let _ = write!(
                    text,
                    "  [op {} sel {} swz {:08b} idx {}]",
                    alu.scalar_opcode(),
                    alu.0.bit(64 + 29) as u32,
                    src3.swizzle,
                    src3.index
                );
            }
        } else {
            source(text, alu.source(3));
        }
        if alu.scalar_clamp() {
            text.push_str(" CLAMP");
        }
        if alu.export() {
            export_comment(text, stage, scalar_dest);
        }
        text.push('\n');
    }
}

fn fetch_destination(text: &mut String, fetch: Fetch) {
    let _ = write!(text, "\tR{}.", fetch.dest_register());
    let mut swizzle = fetch.dest_swizzle();
    for _ in 0..4 {
        text.push(FETCH_CHANNELS[(swizzle & 7) as usize]);
        swizzle >>= 3;
    }
}

fn fetch(text: &mut String, fetch: Fetch, serialize: bool) {
    // Debugging (env FREY_DISASM_RAW): the instruction's three words
    if std::env::var("FREY_DISASM_RAW").is_ok() {
        let _ = write!(
            text,
            "\t\t[{:08X} {:08X} {:08X}]\n",
            fetch.0.bits(0, 32),
            fetch.0.bits(32, 32),
            fetch.0.bits(64, 32)
        );
    }
    let _ = write!(
        text,
        "\t   {}FETCH:\t",
        if serialize { "(S)" } else { "   " }
    );
    if fetch.predicate_select() {
        text.push_str(if fetch.predicate_condition() {
            "EQ"
        } else {
            "NE"
        });
    }
    match fetch.opcode() {
        FETCH_VERTEX => {
            text.push_str("VERTEX");
            fetch_destination(text, fetch);
            let _ = write!(
                text,
                " = R{}.{} FMT({}) {}{} STRIDE({}) OFFSET({}) CONST({})",
                fetch.source_register(),
                CHANNELS[fetch.vertex_source_swizzle() as usize],
                fetch.vertex_format(),
                if fetch.vertex_signed() {
                    "SIGNED"
                } else {
                    "UNSIGNED"
                },
                if fetch.vertex_integer() {
                    ""
                } else {
                    " NORMALIZED"
                },
                fetch.vertex_stride(),
                fetch.vertex_offset(),
                fetch.vertex_constant()
            );
        }
        FETCH_TEXTURE => {
            text.push_str("SAMPLE");
            fetch_destination(text, fetch);
            let _ = write!(text, " = R{}.", fetch.source_register());
            let mut swizzle = fetch.texture_source_swizzle();
            for _ in 0..3 {
                text.push(CHANNELS[(swizzle & 3) as usize]);
                swizzle >>= 2;
            }
            let _ = write!(text, " CONST({})", fetch.texture_constant());
            const FILTERS: [&str; 4] = ["POINT", "LINEAR", "BASEMAP", ""];
            for (name, filter) in ["MAG", "MIN", "MIP"].iter().zip(fetch.texture_filters()) {
                if filter != 3 {
                    let _ = write!(text, " {name}({})", FILTERS[filter as usize]);
                }
            }
            if !fetch.texture_sample_center() {
                text.push_str(" CENTROID");
            }
            if fetch.texture_offsets() != [0; 3] {
                let _ = write!(text, " OFFSETS({:?})", fetch.texture_offsets());
            }
            if fetch.texture_anisotropy() != 7 {
                let _ = write!(text, " ANISO({})", fetch.texture_anisotropy());
            }
            if fetch.texture_arbitrary_filter() != 7 {
                let _ = write!(text, " ARBITRARY({})", fetch.texture_arbitrary_filter());
            }
            if fetch.texture_volume_filters() != [3; 2] {
                let _ = write!(text, " VOLUME({:?})", fetch.texture_volume_filters());
            }
            if !fetch.texture_computed_lod() {
                text.push_str(" NO_COMPUTED_LOD");
            }
            if fetch.texture_register_lod() {
                text.push_str(" REGISTER_LOD");
            }
            if fetch.texture_register_gradients() {
                text.push_str(" REGISTER_GRADIENTS");
            }
            if fetch.texture_lod_bias() != 0 {
                let _ = write!(text, " LOD_BIAS({})", fetch.texture_lod_bias());
            }
            if fetch.texture_unnormalized() {
                text.push_str(" UNNORMALIZED");
            }
            if !fetch.texture_valid_only() {
                text.push_str(" FETCH_ALL");
            }
        }
        // The other texture-unit operations (instr_fetch_opc_t) share SAMPLE's register fields
        other => {
            const NAMES: [(u32, &str); 7] = [
                (16, "GET_BORDER_COLOR_FRAC"),
                (17, "GET_COMP_TEX_LOD"),
                (18, "GET_GRADIENTS"),
                (19, "GET_WEIGHTS"),
                (24, "SET_TEX_LOD"),
                (25, "SET_GRADIENTS_H"),
                (26, "SET_GRADIENTS_V"),
            ];
            match NAMES.iter().find(|(opcode, _)| *opcode == other) {
                Some((_, name)) => text.push_str(name),
                None => {
                    let _ = write!(text, "OP{other}");
                }
            }
            fetch_destination(text, fetch);
            let _ = write!(text, " = R{}.", fetch.source_register());
            let mut swizzle = fetch.texture_source_swizzle();
            for _ in 0..3 {
                text.push(CHANNELS[(swizzle & 3) as usize]);
                swizzle >>= 2;
            }
        }
    }
    text.push('\n');
}

fn cf(text: &mut String, cf: Cf) {
    let opcode = cf.opcode();
    let _ = write!(text, "{}", format!("{opcode:?}").to_uppercase());
    if opcode.is_exec() {
        let _ = write!(
            text,
            " ADDR(0x{:x}) CNT(0x{:x})",
            cf.exec_address(),
            cf.exec_count()
        );
        if cf.exec_yield() {
            text.push_str(" YIELD");
        }
        if cf.exec_vertex_cache() != 0 {
            let _ = write!(text, " VC(0x{:x})", cf.exec_vertex_cache());
        }
        if cf.bool_address() != 0 {
            let _ = write!(text, " BOOL_ADDR(0x{:x})", cf.bool_address());
        }
        if !matches!(opcode, CfOpcode::Exec | CfOpcode::ExecEnd) {
            let _ = write!(text, " COND({})", cf.condition() as u32);
        }
    }
    match opcode {
        CfOpcode::LoopStart | CfOpcode::LoopEnd => {
            let _ = write!(
                text,
                " ADDR(0x{:x}) LOOP_ID({})",
                cf.loop_address(),
                cf.loop_id()
            );
        }
        CfOpcode::CondCall | CfOpcode::Return | CfOpcode::CondJmp => {
            let _ = write!(
                text,
                " ADDR(0x{:x}) DIR({})",
                cf.jump_address(),
                cf.jump_direction() as u32
            );
            if cf.predicated_jump() {
                let _ = write!(text, " COND({})", cf.condition() as u32);
            }
        }
        CfOpcode::Alloc => {
            let _ = write!(
                text,
                " {:?} SIZE(0x{:x})",
                cf.alloc_buffer(),
                cf.alloc_size()
            );
        }
        _ => {}
    }
    text.push('\n');
}

/// Lists the control clauses and the ALU/FETCH instructions they name.
pub fn disassemble(words: &[u32], stage: Stage) -> String {
    let slots = slots(words);
    let clauses = control_flow(&slots);
    if !clauses.iter().any(|clause| clause.opcode().is_exec()) {
        return "no EXEC clause\n".into();
    }
    let mut text = String::new();
    for clause in clauses {
        cf(&mut text, clause);
        if clause.opcode().is_exec() {
            let mut sequence = clause.exec_sequence();
            for i in 0..clause.exec_count() {
                let address = (clause.exec_address() + i) as usize;
                let Some(&slot) = slots.get(address) else {
                    text.push_str("\t   (past the end)\n");
                    break;
                };
                if sequence & 1 != 0 {
                    fetch(&mut text, Fetch(slot), sequence & 2 != 0);
                } else {
                    alu(&mut text, Alu(slot), stage, sequence & 2 != 0);
                }
                sequence >>= 2;
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_exec_does_not_hide_the_following_clause() {
        let mut words = [0; 9];
        let exec = 1u128 << 44;
        let end = 2u128 << 44 | 1 << 12 | 2;
        let clauses = exec | end << 48;
        words[0] = clauses as u32;
        words[1] = (clauses >> 32) as u32;
        words[2] = (clauses >> 64) as u32;
        words[6] = 0xf << 16 | 1 << 15 | 62;

        let text = disassemble(&words, Stage::Vertex);
        assert!(text.contains("EXECEND ADDR(0x2) CNT(0x1)"));
        assert!(text.contains("export62"));
    }

    #[test]
    fn exec_end_disassembles_the_export_beyond_slot_511() {
        const EXPORT_SLOT: usize = 0x201;
        let mut words = vec![0; 3 * (EXPORT_SLOT + 1)];
        // Pack EXEC at slot 2 and EXEC_END at EXPORT_SLOT into two 48-bit clauses.
        let exec = 1u128 << 44 | 1 << 12 | 2;
        let end = 2u128 << 44 | 1 << 12 | EXPORT_SLOT as u128;
        let clauses = exec | end << 48;
        words[0] = clauses as u32;
        words[1] = (clauses >> 32) as u32;
        words[2] = (clauses >> 64) as u32;
        // ADDv writing export 62: position.
        words[3 * EXPORT_SLOT] = 0xf << 16 | 1 << 15 | 62;

        let text = disassemble(&words, Stage::Vertex);
        assert!(text.contains("EXECEND ADDR(0x201) CNT(0x1)"));
        assert!(text.contains("export62"));
    }
}
