// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::{ControlConstants, Stage, REGISTERS};
use crate::shader_analysis::{control_flow, ProgramInputs};
use frey_gpu::shader::disasm::slots;
use frey_gpu::shader::ucode::{Cf, CfOpcode, Slot};

/// A single decode shared by interface inspection and SPIR-V emission.
/// Owned by the pending module only until the worker has translated it.
pub(crate) struct DecodedShader {
    pub(super) slots: Vec<Slot>,
    pub(super) clauses: Vec<Cf>,
    pub(super) jumps: Jumps,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Jumps {
    None,
    Forward,
    IncludesBackEdge,
}

impl DecodedShader {
    pub(crate) fn new(words: &[u32]) -> Self {
        let slots = slots(words);
        let clauses = control_flow(&slots);
        let mut jumps = Jumps::None;
        for (index, clause) in clauses.iter().enumerate() {
            if clause.opcode() == CfOpcode::CondJmp {
                if (clause.jump_address() as usize) < index {
                    jumps = Jumps::IncludesBackEdge;
                    break;
                }
                jumps = Jumps::Forward;
            }
        }
        Self {
            slots,
            clauses,
            jumps,
        }
    }

    pub(crate) fn program_inputs(&self) -> ProgramInputs {
        ProgramInputs::analyze(&self.slots, &self.clauses)
    }

    pub(super) fn validate(&self, stage: Stage, control: &ControlConstants) -> Result<(), String> {
        if stage == Stage::Pixel
            && control.param_gen != 0
            && !(1..=REGISTERS).contains(&(control.param_gen & 0xFF))
        {
            return Err("PARAM_GEN position register outside the pixel register file".into());
        }
        if !self.clauses.iter().any(|clause| clause.opcode().is_end()) {
            return Err("no EXEC_END".into());
        }
        Ok(())
    }
}
