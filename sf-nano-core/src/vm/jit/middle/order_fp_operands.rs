//! Evaluate the register-hungrier operand of a commutative FP operation first.
//!
//! Stack code for `a + (b + (c + d))` pushes every term before the first
//! addition, so all of them are live at once. Evaluating the deeper operand
//! first needs one lane for its result while the shallow one is computed
//! (Sethi-Ullman ordering). The residency planner reserves lanes for a
//! block's worst moment, so one deep expression otherwise keeps locals out of
//! registers for the whole block. That is why this runs before planning.
//!
//! Only the two operands of an `add` or `mul` trade places. Wasm leaves the
//! choice between two NaN operands open, and every other result is symmetric.

use crate::collections;
use crate::value_type::ValueType;
use crate::vm::jit::wasm::{
    primitive_op::{result_type, stack_effect, PrimitiveOpKind},
    semantic_ir::{SemanticOp, SemanticOpKind, SemanticProgram},
};

/// Longest operand pair worth moving. Bounds the work on deeply nested
/// generated expressions, where each level would move all the inner ones.
const MAX_MOVED_OPS: usize = 64;

/// The contiguous ops computing one stack value, all free of writes.
#[derive(Clone, Copy)]
struct Subtree {
    start: usize,
    end: usize,
    /// Most FP lanes live at once while it is computed, its result included.
    lanes: usize,
    is_fp: bool,
    may_trap: bool,
}

// Inlined, this grows `prepare_function` enough to slow every compile by 1%.
#[inline(never)]
pub(super) fn order_fp_operands(semantic: &mut SemanticProgram) {
    // Without FP locals there is nothing to keep in the lanes this frees.
    if !semantic.local_types.iter().any(|&ty| is_fp(ty)) {
        return;
    }
    // `None` is a value whose ops must stay where they are. Values from before
    // the last control transfer are missing altogether, which means the same.
    let mut stack: collections::Vec<Option<Subtree>> = collections::Vec::new();
    for index in 0..semantic.ops.len() {
        let kind = match &semantic.ops[index].kind {
            SemanticOpKind::LocalGet { idx } => {
                let ty = semantic.local_types.get(usize::from(*idx)).copied();
                stack.push(ty.map(|ty| leaf(index, ty)));
                continue;
            }
            SemanticOpKind::LocalSet { .. } => {
                stack.pop();
                continue;
            }
            SemanticOpKind::LocalTee { .. } => {
                stack.pop();
                stack.push(None);
                continue;
            }
            SemanticOpKind::Primitive(kind) => kind,
            _ => {
                stack.clear();
                continue;
            }
        };
        let (pops, pushes) = stack_effect(kind);
        let base = stack.len().saturating_sub(pops);
        let operands = &mut stack[base..];
        let result = match (movability(kind), result_type(kind)) {
            (Some(may_trap), Some(ty)) if operands.len() == pops => {
                if commutes(kind) {
                    swap_operands(&mut semantic.ops[..index], operands);
                }
                let op = Subtree {
                    may_trap,
                    ..leaf(index, ty)
                };
                join(operands, op)
            }
            _ => None,
        };
        stack.truncate(base);
        stack.extend(core::iter::repeat_n(result, pushes));
    }
}

/// Exchange the two operands ending `ops` if the second needs more lanes.
fn swap_operands(ops: &mut [SemanticOp], operands: &mut [Option<Subtree>]) {
    let [Some(lhs), Some(rhs)] = operands else {
        return;
    };
    let pair = lhs.start..ops.len();
    if rhs.lanes <= lhs.lanes
        || lhs.end != rhs.start
        || rhs.end != pair.end
        || pair.len() > MAX_MOVED_OPS
        // Two trapping operands must trap in order.
        || (lhs.may_trap && rhs.may_trap)
    {
        return;
    }
    let (lhs_len, rhs_len) = (lhs.end - lhs.start, rhs.end - rhs.start);
    ops[pair.clone()].rotate_left(lhs_len);
    core::mem::swap(lhs, rhs);
    (lhs.start, lhs.end) = (pair.start, pair.start + rhs_len);
    (rhs.start, rhs.end) = (lhs.end, pair.end);
}

fn is_fp(ty: ValueType) -> bool {
    matches!(ty, ValueType::F32 | ValueType::F64)
}

fn leaf(index: usize, ty: ValueType) -> Subtree {
    Subtree {
        start: index,
        end: index + 1,
        lanes: usize::from(is_fp(ty)),
        is_fp: is_fp(ty),
        may_trap: false,
    }
}

/// `op` together with its operands, if they are contiguous and all movable.
fn join(operands: &[Option<Subtree>], op: Subtree) -> Option<Subtree> {
    let mut joined = op;
    for operand in operands.iter().rev() {
        let operand = (*operand)?;
        if operand.end != joined.start {
            return None;
        }
        let rest = if joined.start == op.start {
            0
        } else {
            joined.lanes
        };
        joined.lanes = operand
            .lanes
            .max(usize::from(operand.is_fp) + rest)
            .max(op.lanes);
        joined.start = operand.start;
        joined.may_trap |= operand.may_trap;
    }
    Some(joined)
}

fn commutes(kind: &PrimitiveOpKind) -> bool {
    use PrimitiveOpKind as P;
    matches!(kind, P::F32Add | P::F32Mul | P::F64Add | P::F64Mul)
}

/// Whether moving `kind` within straight-line code that writes nothing is
/// sound, and if so whether it may trap. Covers what FP operands are made of.
fn movability(kind: &PrimitiveOpKind) -> Option<bool> {
    use PrimitiveOpKind as P;
    match kind {
        P::F32Load { .. } | P::F64Load { .. } | P::I32Load { .. } => Some(true),
        P::F32Const { .. }
        | P::F32Add
        | P::F32Sub
        | P::F32Mul
        | P::F32Div
        | P::F32Abs
        | P::F32Neg
        | P::F32Sqrt
        | P::F64Const { .. }
        | P::F64Add
        | P::F64Sub
        | P::F64Mul
        | P::F64Div
        | P::F64Abs
        | P::F64Neg
        | P::F64Sqrt
        | P::F32DemoteF64
        | P::F64PromoteF32
        | P::F32ConvertI32S
        | P::F64ConvertI32S
        | P::I32Const { .. }
        | P::I32Add
        | P::I32Sub
        | P::I32Mul
        | P::I32Shl => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Locals `a`..`d` are f64 and `i` is i32. `x`: read local x, `=x`: set,
    /// `~x`: tee, `L`: f64.load, `#`: f64.const, `?`: select, `{` `}`: a block.
    fn parse(text: &str) -> collections::Vec<SemanticOp> {
        use PrimitiveOpKind as P;
        let local = |name: char| "abcdi".find(name).expect("local name") as u16;
        text.split_whitespace()
            .map(|token| {
                let last = token.chars().last().unwrap();
                let kind = match token.chars().next().unwrap() {
                    '=' => SemanticOpKind::LocalSet { idx: local(last) },
                    '~' => SemanticOpKind::LocalTee { idx: local(last) },
                    '{' => SemanticOpKind::Block {
                        params: 0,
                        results: 0,
                    },
                    '}' => SemanticOpKind::End,
                    '+' => P::F64Add.into(),
                    '*' => P::F64Mul.into(),
                    '-' => P::F64Sub.into(),
                    '#' => P::F64Const { value: 1 }.into(),
                    '?' => P::Select.into(),
                    'L' => P::F64Load {
                        offset: 0,
                        memidx: 0,
                    }
                    .into(),
                    name => SemanticOpKind::LocalGet { idx: local(name) },
                };
                SemanticOp { kind }
            })
            .collect()
    }

    fn program(text: &str) -> SemanticProgram {
        SemanticProgram {
            local_count: 5,
            local_types: collections::vec![
                ValueType::F64,
                ValueType::F64,
                ValueType::F64,
                ValueType::F64,
                ValueType::I32,
            ],
            ops: parse(text),
            ..Default::default()
        }
    }

    #[track_caller]
    fn check(before: &str, after: &str) {
        let mut semantic = program(before);
        order_fp_operands(&mut semantic);
        assert_eq!(semantic.ops, parse(after), "{before}");
    }

    #[test]
    fn computes_the_deeper_operand_first() {
        check(
            "a a * b b * c c * d d * + + + =a",
            "c c * d d * + b b * + a a * + =a",
        );
        // Inside a non-commutative operation, and below an unmovable value.
        check("a ~b a b c * + - =a", "a ~b b c * a + - =a");
    }

    #[test]
    fn moves_at_most_one_trapping_operand() {
        check("a i L b * + =a", "i L b * a + =a");
        check("i L a b * + =a", "a b * i L + =a");
        for text in ["i L i L b * + =a", "i L a i L * b - + =a"] {
            check(text, text);
        }
    }

    #[test]
    fn leaves_everything_else_alone() {
        for text in [
            // Neither operand needs more lanes than the other, or the first does.
            "a a * b b * + =a",
            "a a * b + =a",
            // Not commutative.
            "a b c * - =a",
            // A local is written inside an operand, or between the two.
            "a ~b b c * + =a",
            "a b c * ~a + =a",
            "a b =a a c * + =a",
            // An operation this pass does not know.
            "a b c i ? d * + =a",
            // The first operand was computed before a control transfer.
            "a { } b c * + =a",
        ] {
            check(text, text);
        }
    }

    #[test]
    fn needs_an_fp_local() {
        let text = "# # # * + =i";
        let mut semantic = program(text);
        order_fp_operands(&mut semantic);
        assert_eq!(semantic.ops, parse("# # * # + =i"));

        let mut semantic = program(text);
        semantic.local_types = collections::vec![ValueType::I32; 5];
        order_fp_operands(&mut semantic);
        assert_eq!(semantic.ops, parse(text));
    }

    #[test]
    fn stops_moving_once_an_expression_is_long() {
        let depth = 100;
        let text = "a ".repeat(depth) + &"+ ".repeat(depth - 1);
        let mut semantic = program(&text);
        order_fp_operands(&mut semantic);
        // The innermost levels are flattened to `a a + a + ..`; the levels
        // whose operands exceed the limit still push their leaf first.
        let leading = |ops: &[SemanticOp]| {
            ops.iter()
                .take_while(|op| matches!(op.kind, SemanticOpKind::LocalGet { .. }))
                .count()
        };
        let moved_levels = (MAX_MOVED_OPS - 2) / 2;
        assert_eq!(leading(&semantic.ops), depth - moved_levels);
        assert_eq!(semantic.ops.len(), 2 * depth - 1);
    }
}
