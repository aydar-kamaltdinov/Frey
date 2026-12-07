// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Instruction handlers indexed by Frey's declarative ISA rows. The row index is stable
//! across execution and translation. Only interpreters that execute guest code own a
//! mutable decoded-page cache; the background compiler needs just this dispatch table.

use super::{handlers, Handler};
use crate::isa::Decoder;
use crate::memory::Memory;

pub(crate) struct InstructionDispatch<M: Memory> {
    decoder: Decoder,
    handlers: Vec<Option<Handler<M>>>,
}

impl<M: Memory> InstructionDispatch<M> {
    pub(crate) fn new() -> Self {
        let decoder = Decoder::new();
        let table = handlers::handlers::<M>();
        let handlers = (0..decoder.row_count())
            .map(|index| {
                let mnemonic = decoder.row(index as u16).mnemonic;
                table
                    .iter()
                    .find(|(name, _)| *name == mnemonic)
                    .map(|(_, handler)| *handler)
            })
            .collect();
        Self { decoder, handlers }
    }

    pub(super) fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    pub(super) fn handler(&self, index: u16) -> Option<Handler<M>> {
        self.handlers[index as usize]
    }

    pub(crate) fn lookup(&self, word: u32) -> Option<(&'static str, Handler<M>)> {
        let instruction = self.decoder.decode(word)?;
        Some((
            instruction.opcode.mnemonic,
            self.handler(instruction.index)?,
        ))
    }
}
