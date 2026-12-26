// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Control-flow facts shared by the interface inspector and the SPIR-V emitter.
//! A jump can skip a whole clause. Its own condition only guards the instructions:
//! even a disabled conditional EXEC_END still ends the shader for lanes that reach it.

use super::{Cf, CfOpcode, ControlConstants, RuntimeFlags};

/// The `skip` value(s) translation can prove at a point of the code: its stores are constants,
/// so it is exactly one value until a jump is taken in some lanes only (a predicated jump or
/// end), after which it is one of several, none above a known clause
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SkipKnown {
    /// Every lane holds this value
    Exactly(i32),
    /// Lanes may differ; no lane holds more than this
    AtMost(i32),
}

/// Which lanes can reach the clause after earlier jumps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Reach {
    All,
    None,
    /// Individual lanes may be skipped. Test the skip register at runtime.
    Partial,
}

impl SkipKnown {
    pub(super) fn upper_bound(self) -> i32 {
        match self {
            Self::Exactly(target) | Self::AtMost(target) => target,
        }
    }

    pub(super) fn reach(self, index: usize, jumps: bool) -> Reach {
        if !jumps || self.upper_bound() <= index as i32 {
            return Reach::All;
        }
        match self {
            Self::Exactly(_) => Reach::None,
            Self::AtMost(_) => Reach::Partial,
        }
    }

    pub(super) fn store(&mut self, target: i32, all_lanes: bool) {
        *self = if all_lanes {
            Self::Exactly(target)
        } else {
            Self::AtMost(self.upper_bound().max(target))
        };
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Condition {
    Always,
    Never,
    Predicate(bool),
    /// A bool constant tested while the shader runs (`RuntimeFlags`), the same for all lanes
    Flag(u32, bool),
}

impl Condition {
    pub(super) fn exec(
        clause: Cf,
        control: &ControlConstants,
        flags: RuntimeFlags,
    ) -> Self {
        match clause.opcode() {
            CfOpcode::Exec | CfOpcode::ExecEnd => Self::Always,
            CfOpcode::CondPredExec | CfOpcode::CondPredExecEnd => {
                Self::Predicate(clause.condition())
            }
            _ if flags.has(clause.bool_address()) => {
                Self::Flag(clause.bool_address(), clause.condition())
            }
            // COND_EXEC_PRED_CLEAN also tests a boolean constant.
            _ => Self::from_constant(clause, control),
        }
    }

    /// The direction bit can also be set on forward jumps. A back edge
    /// reaching this point crosses another loop or targets the jump itself.
    pub(super) fn forward_jump(
        index: usize,
        clause: Cf,
        control: &ControlConstants,
    ) -> Result<(i32, Self), String> {
        let target = clause.jump_address() as usize;
        if target <= index {
            return Err(format!(
                "jump {index} -> {target} (backward, not a nested loop)"
            ));
        }
        Ok((target as i32, Self::jump(clause, control)))
    }

    pub(super) fn jump(clause: Cf, control: &ControlConstants) -> Self {
        if clause.force_call() {
            Self::Always
        } else if clause.predicated_jump() {
            Self::Predicate(clause.condition())
        } else {
            Self::from_constant(clause, control)
        }
    }

    fn from_constant(clause: Cf, control: &ControlConstants) -> Self {
        if control.bool(clause.bool_address()) == clause.condition() {
            Self::Always
        } else {
            Self::Never
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_jumps_keep_both_targets_until_the_last_one_is_reached() {
        let mut skip = SkipKnown::Exactly(6);
        assert_eq!(skip.reach(5, true), Reach::None);
        skip.store(3, false);
        assert_eq!(skip.reach(5, true), Reach::Partial);
        assert_eq!(skip.reach(6, true), Reach::All);
        skip.store(9, false);
        assert_eq!(skip.reach(6, true), Reach::Partial);
        skip.store(4, true);
        assert_eq!(skip.reach(4, true), Reach::All);
    }
}
