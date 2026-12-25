//! The one traversal of the values SSA-IR reads.
//!
//! Lowering, constant folding and the validator all ask which values an op or a
//! terminator uses. They share these visitors, so a new call or terminator form
//! has to be handled here, once.

use crate::vm::jit::wasm::primitive_op;

use super::ir::{
    SsaCallArgs, SsaCallOp, SsaCallOperandLoc, SsaEdge, SsaInst, SsaOp, SsaOperand, SsaProgram,
    SsaScalarResultLoc, SsaTerminator, SsaValue,
};

/// Visit every value `inst` reads. `extra_args` are those of its block.
///
/// Inline operands are visited whatever the op is, so no op kind can be
/// forgotten here.
#[inline]
pub(crate) fn visit_inst_uses(
    inst: &SsaInst,
    program: &SsaProgram,
    extra_args: &[SsaOperand],
    mut visit: impl FnMut(SsaValue),
) {
    let mut visit_operands = |operands: &[SsaOperand]| {
        for operand in operands {
            if let Some(value) = operand.as_value() {
                visit(value);
            }
        }
    };
    visit_operands(&inst.args);
    // Few blocks have overflow operands, and counting them takes a lookup.
    if !extra_args.is_empty() {
        if let Some(index) = inst.op.as_primitive_idx() {
            let kind = &program.primitive_pool[index as usize];
            let extra = primitive_op::stack_effect(kind)
                .0
                .saturating_sub(inst.args.len());
            if extra != 0 {
                let start = usize::from(inst.meta);
                visit_operands(&extra_args[start..start + extra]);
            }
        }
    }
    if inst.op == SsaOp::CALL {
        visit_call_uses(&program.call_ops[usize::from(inst.meta)], visit);
    }
}

/// Visit every value a call reads.
pub(crate) fn visit_call_uses(call: &SsaCallOp, mut visit: impl FnMut(SsaValue)) {
    match call {
        SsaCallOp::CallDirect { args, .. } => visit_call_args(args, &mut visit),
        SsaCallOp::CallIndirect { args, index, .. } => {
            visit_call_args(args, &mut visit);
            visit_call_operand(index, &mut visit);
        }
        SsaCallOp::CallRef {
            args, callee_ref, ..
        } => {
            visit_call_args(args, &mut visit);
            visit_call_operand(callee_ref, &mut visit);
        }
        SsaCallOp::Exception(_) => {}
    }
}

/// Visit every value a terminator reads, including those its edges bind.
pub(crate) fn visit_terminator_uses(terminator: &SsaTerminator, mut visit: impl FnMut(SsaValue)) {
    match terminator {
        SsaTerminator::Goto(edge) => visit_edge(edge, &mut visit),
        SsaTerminator::Branch {
            cond,
            then_edge,
            else_edge,
        } => {
            visit(*cond);
            visit_edge(then_edge, &mut visit);
            visit_edge(else_edge, &mut visit);
        }
        SsaTerminator::BrTable { index, entries } => {
            visit(*index);
            for edge in entries {
                visit_edge(edge, &mut visit);
            }
        }
        SsaTerminator::OnThrow { next, handler } => {
            visit_edge(next, &mut visit);
            visit_edge(handler, &mut visit);
        }
        SsaTerminator::ReturnScalar { result, .. } => match result {
            SsaScalarResultLoc::Live { value, .. } => visit(*value),
            SsaScalarResultLoc::Stack { .. } => {}
        },
        SsaTerminator::TailCallDirect { args, .. } => visit_call_args(args, &mut visit),
        SsaTerminator::TailCallIndirect { args, index, .. } => {
            visit_call_args(args, &mut visit);
            visit_call_operand(index, &mut visit);
        }
        SsaTerminator::TailCallRef {
            args, callee_ref, ..
        } => {
            visit_call_args(args, &mut visit);
            visit_call_operand(callee_ref, &mut visit);
        }
        // Their operands are already in the frame.
        SsaTerminator::Return { .. }
        | SsaTerminator::TrapUnreachable
        | SsaTerminator::EhThrow { .. }
        | SsaTerminator::EhThrowRef { .. } => {}
    }
}

fn visit_edge(edge: &SsaEdge, visit: &mut impl FnMut(SsaValue)) {
    for binding in &edge.bindings {
        visit(binding.value);
    }
}

fn visit_call_args(args: &SsaCallArgs, visit: &mut impl FnMut(SsaValue)) {
    for arg in &args.live_suffix {
        visit(arg.value);
    }
}

fn visit_call_operand(operand: &SsaCallOperandLoc, visit: &mut impl FnMut(SsaValue)) {
    match operand {
        SsaCallOperandLoc::Live { value, .. } => visit(*value),
        SsaCallOperandLoc::Stack { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collections;
    use crate::value_type::ValueType;
    use crate::vm::jit::middle::frame::{FrameSlot, FrameSpan};
    use crate::vm::jit::middle::ssa_ir::{
        ir::{SsaBinding, SsaCallLiveArg},
        target::SsaTarget,
    };
    use crate::vm::jit::wasm::primitive_op::PrimitiveOpKind;

    const SLOT: FrameSlot = FrameSlot(3);

    fn live(value: u32) -> SsaCallOperandLoc {
        SsaCallOperandLoc::Live {
            value: SsaValue(value),
            ty: ValueType::I32,
            slot: SLOT,
        }
    }

    fn args(values: &[u32]) -> SsaCallArgs {
        SsaCallArgs {
            frame_base: SLOT,
            total_params: values.len() as u16,
            param_types: collections::vec![ValueType::I32; values.len()],
            stack_prefix_count: 0,
            live_suffix: values
                .iter()
                .enumerate()
                .map(|(index, &value)| SsaCallLiveArg {
                    param_index: index as u16,
                    value: SsaValue(value),
                    ty: ValueType::I32,
                    frame_slot: SLOT,
                })
                .collect(),
        }
    }

    fn edge(values: &[u32]) -> SsaEdge {
        SsaEdge {
            target: SsaTarget(0),
            bindings: values
                .iter()
                .map(|&value| SsaBinding {
                    param: SsaValue(90),
                    value: SsaValue(value),
                })
                .collect(),
        }
    }

    fn terminator_uses(terminator: SsaTerminator) -> collections::Vec<u32> {
        let mut uses = collections::Vec::new();
        visit_terminator_uses(&terminator, |value| uses.push(value.0));
        uses
    }

    #[test]
    fn terminators_report_operands_and_edge_values() {
        let span = FrameSpan::new(SLOT, 1);
        assert_eq!(terminator_uses(SsaTerminator::Goto(edge(&[1, 2]))), [1, 2]);
        let branch = SsaTerminator::Branch {
            cond: SsaValue(1),
            then_edge: edge(&[2]),
            else_edge: edge(&[2, 3]),
        };
        assert_eq!(terminator_uses(branch), [1, 2, 2, 3]);
        let table = SsaTerminator::BrTable {
            index: SsaValue(1),
            entries: collections::vec![edge(&[2]), edge(&[3])],
        };
        assert_eq!(terminator_uses(table), [1, 2, 3]);
        let scalar = |result| SsaTerminator::ReturnScalar {
            result,
            results: span,
        };
        let ty = ValueType::I32;
        let value = SsaValue(4);
        let kept = SsaScalarResultLoc::Live {
            value,
            ty,
            slot: SLOT,
        };
        assert_eq!(terminator_uses(scalar(kept)), [4]);
        let stored = SsaScalarResultLoc::Stack { slot: SLOT, ty };
        assert!(terminator_uses(scalar(stored)).is_empty());
        let tail_call = SsaTerminator::TailCallRef {
            type_idx: 0,
            callee_ref: live(5),
            args: args(&[6, 7]),
            return_results: None,
        };
        assert_eq!(terminator_uses(tail_call), [6, 7, 5]);
    }

    #[test]
    fn instructions_report_inline_overflow_and_call_operands() {
        let program = SsaProgram {
            primitive_pool: collections::vec![PrimitiveOpKind::I32Add, PrimitiveOpKind::Select],
            call_ops: collections::vec![SsaCallOp::CallIndirect {
                type_idx: 0,
                table_idx: 0,
                index: live(8),
                index64: false,
                args: args(&[9]),
                results: FrameSpan::new(SLOT, 0),
                result_types: collections::Vec::new(),
            }],
            ..Default::default()
        };
        // Another op's overflow operand comes first.
        let extra_args = [
            SsaOperand::value(SsaValue(50)),
            SsaOperand::value(SsaValue(3)),
        ];
        let uses = |op, meta, inline: [SsaOperand; 2]| {
            let inst = SsaInst {
                op,
                meta,
                result: SsaValue(10),
                args: inline,
            };
            let mut uses = collections::Vec::new();
            visit_inst_uses(&inst, &program, &extra_args, |value| uses.push(value.0));
            uses
        };
        let value = |value| SsaOperand::value(SsaValue(value));
        assert_eq!(uses(SsaOp::primitive(0), 0, [value(1), value(2)]), [1, 2]);
        assert_eq!(
            uses(SsaOp::primitive(1), 1, [value(1), value(2)]),
            [1, 2, 3]
        );
        let constant = SsaOperand::const_idx(0);
        assert_eq!(uses(SsaOp::primitive(0), 0, [value(1), constant]), [1]);
        let none = SsaOperand::NONE;
        assert_eq!(uses(SsaOp::CELL_SET_SLOT, 7, [value(1), none]), [1]);
        assert!(uses(SsaOp::CELL_GET_SLOT, 7, [none, none]).is_empty());
        assert_eq!(uses(SsaOp::CALL, 0, [none, none]), [9, 8]);
    }
}
