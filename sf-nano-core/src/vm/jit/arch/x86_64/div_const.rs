//! Division and remainder by a constant without DIV.
//!
//! A divisor known at compile time needs neither the zero check nor the
//! overflow check, and its reciprocal turns the quotient into the high half
//! of one widening multiply. Powers of two are shifts. Divisors 0, 1 and -1
//! keep the general lowering: they trap, or are not worth a special case.
//!
//! The reciprocals are the round-up method of Granlund and Montgomery,
//! "Division by Invariant Integers using Multiplication" (PLDI 1994).

use crate::error::WasmError;
use crate::vm::jit::machine::machine_ir::{MachineIntBinaryOp, MachineIntWidth};

use super::{backend::X86_64Backend, enc, reg::X86Reg};

/// How to compute the truncated quotient by a positive divisor. `high` is
/// the high 64 bits of the widening product with the 64-bit multiplier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quotient {
    /// `n >> shift`, after biasing a negative signed dividend.
    PowerOfTwo { shift: u8 },
    /// `high(n * multiplier) >> shift`. For a signed divide, the caller adds
    /// one to the quotient of a negative dividend.
    Multiply { multiplier: u64, shift: u8 },
    /// The multiplier is `2^64 + multiplier`. Unsigned:
    /// `(((n - high) >> 1) + high) >> shift`. Signed, where `multiplier` is
    /// read as negative: `(high + n) >> shift`, then as above.
    MultiplyAdd { multiplier: u64, shift: u8 },
}

/// Plan an unsigned quotient by `divisor`, at least 2 and within `width`.
fn unsigned_quotient(width: MachineIntWidth, divisor: u64) -> Quotient {
    if divisor.is_power_of_two() {
        return Quotient::PowerOfTwo {
            shift: divisor.trailing_zeros() as u8,
        };
    }
    // floor(2^64 / d) + 1 is exact for every 32-bit dividend: the error it
    // adds, below n / 2^64, cannot reach the next multiple of 1 / d.
    let reciprocal = u64::MAX / divisor + 1;
    if width == MachineIntWidth::I32 {
        return Quotient::Multiply {
            multiplier: reciprocal,
            shift: 0,
        };
    }
    // With 2^shift < d < 2^(shift + 1), ceil(2^(64 + shift) / d) fits in 64
    // bits and is exact when it overshoots by at most 2^shift. Otherwise one
    // more bit of precision always suffices.
    let shift = divisor.ilog2();
    let numerator = 1u128 << (64 + shift);
    let divisor = u128::from(divisor);
    let multiplier = numerator.div_ceil(divisor);
    if multiplier * divisor - numerator <= 1u128 << shift {
        Quotient::Multiply {
            multiplier: multiplier as u64,
            shift: shift as u8,
        }
    } else {
        // ceil(2 * numerator / d), doubled after dividing because the
        // doubled numerator itself needs 129 bits for the largest divisors.
        let (quotient, remainder) = (numerator / divisor, numerator % divisor);
        Quotient::MultiplyAdd {
            multiplier: (2 * quotient + (2 * remainder).div_ceil(divisor)) as u64,
            shift: shift as u8,
        }
    }
}

/// Plan a signed quotient by `divisor`, the magnitude of the real divisor:
/// at least 2, and at most 2^31 or 2^63 for the width.
fn signed_quotient(width: MachineIntWidth, divisor: u64) -> Quotient {
    if divisor.is_power_of_two() {
        return Quotient::PowerOfTwo {
            shift: divisor.trailing_zeros() as u8,
        };
    }
    if width == MachineIntWidth::I32 {
        return Quotient::Multiply {
            multiplier: u64::MAX / divisor + 1,
            shift: 0,
        };
    }
    // Dividends have 63 magnitude bits, so this multiplier always suffices.
    let shift = divisor.ilog2();
    let multiplier = ((1u128 << (64 + shift)) / u128::from(divisor) + 1) as u64;
    if multiplier >> 63 == 0 {
        Quotient::Multiply {
            multiplier,
            shift: shift as u8,
        }
    } else {
        Quotient::MultiplyAdd {
            multiplier,
            shift: shift as u8,
        }
    }
}

/// The divisor's magnitude and sign when this module can lower it.
fn supported_divisor(
    width: MachineIntWidth,
    op: MachineIntBinaryOp,
    divisor: u64,
) -> Option<(u64, bool)> {
    let signed = matches!(op, MachineIntBinaryOp::DivS | MachineIntBinaryOp::RemS);
    let (magnitude, negative) = match (width, signed) {
        (MachineIntWidth::I32, false) => (u64::from(divisor as u32), false),
        (MachineIntWidth::I64, false) => (divisor, false),
        (MachineIntWidth::I32, true) => {
            let divisor = divisor as u32 as i32;
            (u64::from(divisor.unsigned_abs()), divisor < 0)
        }
        (MachineIntWidth::I64, true) => {
            let divisor = divisor as i64;
            (divisor.unsigned_abs(), divisor < 0)
        }
    };
    (magnitude >= 2).then_some((magnitude, negative))
}

impl X86_64Backend<'_> {
    /// Lower `dst = lhs op divisor`, or return false for a divisor that
    /// needs the general form. RAX and RDX must be free; `lhs` and `dst` may
    /// be the same register but are neither of those two.
    pub(super) fn try_lower_div_rem_const(
        &mut self,
        width: MachineIntWidth,
        op: MachineIntBinaryOp,
        dst: X86Reg,
        lhs: X86Reg,
        divisor: u64,
    ) -> Result<bool, WasmError> {
        let Some((magnitude, negative)) = supported_divisor(width, op, divisor) else {
            return Ok(false);
        };
        match op {
            MachineIntBinaryOp::DivU => {
                self.emit_unsigned_quotient(width, lhs, magnitude);
                self.emit_gp_move_width(width, dst, X86Reg::RDX);
            }
            MachineIntBinaryOp::RemU if magnitude.is_power_of_two() => {
                self.emit_low_bits(width, dst, lhs, magnitude);
            }
            MachineIntBinaryOp::RemU => {
                self.emit_unsigned_quotient(width, lhs, magnitude);
                self.emit_remainder(width, dst, lhs, magnitude);
            }
            MachineIntBinaryOp::DivS => {
                self.emit_signed_quotient(width, lhs, magnitude);
                if negative {
                    enc::neg_r(
                        &mut self.core.text,
                        width == MachineIntWidth::I64,
                        X86Reg::RDX,
                    );
                }
                self.emit_gp_move_width(width, dst, X86Reg::RDX);
            }
            // The remainder takes the dividend's sign; the divisor's is moot.
            MachineIntBinaryOp::RemS => {
                self.emit_signed_quotient(width, lhs, magnitude);
                self.emit_remainder(width, dst, lhs, magnitude);
            }
            _ => {
                return Err(WasmError::internal(
                    "x86_64 constant division received another operation".into(),
                ))
            }
        }
        Ok(true)
    }

    /// RDX = lhs / divisor, unsigned. Clobbers RAX.
    fn emit_unsigned_quotient(&mut self, width: MachineIntWidth, lhs: X86Reg, divisor: u64) {
        let (rax, rdx) = (X86Reg::RAX, X86Reg::RDX);
        match unsigned_quotient(width, divisor) {
            Quotient::PowerOfTwo { shift } => {
                self.emit_gp_move_width(width, rdx, lhs);
                match width {
                    MachineIntWidth::I32 => enc::shr_imm_32(&mut self.core.text, rdx, shift),
                    MachineIntWidth::I64 => enc::shr_imm_64(&mut self.core.text, rdx, shift),
                }
            }
            Quotient::Multiply { multiplier, shift } => {
                // The move also zero-extends a 32-bit dividend.
                self.emit_gp_move_width(width, rdx, lhs);
                self.materialize_u64(rax, multiplier);
                enc::mul_rm_64(&mut self.core.text, rdx);
                if shift != 0 {
                    enc::shr_imm_64(&mut self.core.text, rdx, shift);
                }
            }
            Quotient::MultiplyAdd { multiplier, shift } => {
                self.materialize_u64(rax, multiplier);
                enc::mul_rm_64(&mut self.core.text, lhs);
                enc::mov_rr_64(&mut self.core.text, rax, lhs);
                enc::sub_rr_64(&mut self.core.text, rax, rdx);
                enc::shr_imm_64(&mut self.core.text, rax, 1);
                enc::add_rr_64(&mut self.core.text, rdx, rax);
                enc::shr_imm_64(&mut self.core.text, rdx, shift);
            }
        }
    }

    /// RDX = lhs / divisor, truncated, for a positive divisor. Clobbers RAX.
    fn emit_signed_quotient(&mut self, width: MachineIntWidth, lhs: X86Reg, divisor: u64) {
        let (rax, rdx) = (X86Reg::RAX, X86Reg::RDX);
        let (multiplier, shift, add_dividend) = match signed_quotient(width, divisor) {
            Quotient::PowerOfTwo { shift } => {
                // Bias a negative dividend by divisor - 1 so that the
                // arithmetic shift truncates toward zero.
                self.emit_gp_move_width(width, rdx, lhs);
                match width {
                    MachineIntWidth::I32 => {
                        enc::sar_imm_32(&mut self.core.text, rdx, 31);
                        enc::shr_imm_32(&mut self.core.text, rdx, 32 - shift);
                        enc::add_rr_32(&mut self.core.text, rdx, lhs);
                        enc::sar_imm_32(&mut self.core.text, rdx, shift);
                    }
                    MachineIntWidth::I64 => {
                        enc::sar_imm_64(&mut self.core.text, rdx, 63);
                        enc::shr_imm_64(&mut self.core.text, rdx, 64 - shift);
                        enc::add_rr_64(&mut self.core.text, rdx, lhs);
                        enc::sar_imm_64(&mut self.core.text, rdx, shift);
                    }
                }
                return;
            }
            Quotient::Multiply { multiplier, shift } => (multiplier, shift, false),
            Quotient::MultiplyAdd { multiplier, shift } => (multiplier, shift, true),
        };
        self.materialize_u64(rax, multiplier);
        let dividend = match width {
            MachineIntWidth::I32 => {
                enc::movsxd_r64_r32(&mut self.core.text, rdx, lhs);
                rdx
            }
            MachineIntWidth::I64 => lhs,
        };
        enc::imul_rm_64(&mut self.core.text, dividend);
        if add_dividend {
            enc::add_rr_64(&mut self.core.text, rdx, lhs);
        }
        if shift != 0 {
            enc::sar_imm_64(&mut self.core.text, rdx, shift);
        }
        // The product rounds down; a negative dividend must round up.
        self.emit_gp_move_width(width, rax, lhs);
        match width {
            MachineIntWidth::I32 => {
                enc::shr_imm_32(&mut self.core.text, rax, 31);
                enc::add_rr_32(&mut self.core.text, rdx, rax);
            }
            MachineIntWidth::I64 => {
                enc::shr_imm_64(&mut self.core.text, rax, 63);
                enc::add_rr_64(&mut self.core.text, rdx, rax);
            }
        }
    }

    /// dst = lhs - RDX * divisor. Clobbers RAX and RDX.
    fn emit_remainder(&mut self, width: MachineIntWidth, dst: X86Reg, lhs: X86Reg, divisor: u64) {
        let (rax, rdx) = (X86Reg::RAX, X86Reg::RDX);
        let w64 = width == MachineIntWidth::I64;
        if !w64 || i32::try_from(divisor).is_ok() {
            enc::imul_rri(&mut self.core.text, w64, rdx, rdx, divisor as u32 as i32);
        } else {
            self.materialize_u64(rax, divisor);
            enc::imul_rr_64(&mut self.core.text, rdx, rax);
        }
        if dst != lhs {
            self.emit_gp_move_width(width, dst, lhs);
        }
        match width {
            MachineIntWidth::I32 => enc::sub_rr_32(&mut self.core.text, dst, rdx),
            MachineIntWidth::I64 => enc::sub_rr_64(&mut self.core.text, dst, rdx),
        }
        self.note_int_flags(width, dst);
    }

    /// dst = lhs % divisor, unsigned, for a power of two. Clobbers RAX.
    fn emit_low_bits(&mut self, width: MachineIntWidth, dst: X86Reg, lhs: X86Reg, divisor: u64) {
        let mask = divisor - 1;
        let immediate = i32::try_from(mask);
        if dst != lhs {
            self.emit_gp_move_width(width, dst, lhs);
        }
        match (width, immediate) {
            (MachineIntWidth::I32, _) => {
                enc::and_ri_32(&mut self.core.text, dst, mask as u32 as i32)
            }
            (MachineIntWidth::I64, Ok(mask)) => enc::and_ri_64(&mut self.core.text, dst, mask),
            (MachineIntWidth::I64, Err(_)) => {
                self.materialize_u64(X86Reg::RAX, mask);
                enc::and_rr_64(&mut self.core.text, dst, X86Reg::RAX);
            }
        }
        self.note_int_flags(width, dst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collections;

    fn divide_unsigned(width: MachineIntWidth, n: u64, divisor: u64) -> u64 {
        let high = |m: u64| ((u128::from(n) * u128::from(m)) >> 64) as u64;
        match unsigned_quotient(width, divisor) {
            Quotient::PowerOfTwo { shift } => n >> shift,
            Quotient::Multiply { multiplier, shift } => high(multiplier) >> shift,
            Quotient::MultiplyAdd { multiplier, shift } => {
                let high = high(multiplier);
                (((n - high) >> 1) + high) >> shift
            }
        }
    }

    fn divide_signed(width: MachineIntWidth, n: i64, divisor: u64) -> i64 {
        let high = |m: u64| ((i128::from(n) * i128::from(m as i64)) >> 64) as i64;
        let negative = i64::from(n < 0);
        match signed_quotient(width, divisor) {
            Quotient::PowerOfTwo { shift } => {
                (n.wrapping_add(((n >> 63) as u64 >> (64 - shift)) as i64)) >> shift
            }
            Quotient::Multiply { multiplier, shift } => (high(multiplier) >> shift) + negative,
            Quotient::MultiplyAdd { multiplier, shift } => {
                (high(multiplier).wrapping_add(n) >> shift) + negative
            }
        }
    }

    /// Values around every power of two, which is where a reciprocal of
    /// insufficient precision first goes wrong, plus a deterministic spread.
    fn interesting(bits: u32) -> collections::Vec<u64> {
        let mask = u64::MAX >> (64 - bits);
        let mut values = collections::Vec::new();
        for shift in 0..bits {
            for delta in [-3i64, -2, -1, 0, 1, 2, 3] {
                values.push((1u64 << shift).wrapping_add(delta as u64) & mask);
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for index in 0..400u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            values.push((state & mask) >> (index % bits));
        }
        values.extend([mask, mask - 1, 10, 100, 1000, 641, 6_700_417]);
        values
    }

    #[test]
    fn unsigned_quotients_are_exact() {
        for (width, bits) in [(MachineIntWidth::I32, 32), (MachineIntWidth::I64, 64)] {
            let values = interesting(bits);
            for &divisor in values.iter().filter(|&&divisor| divisor >= 2) {
                let last_multiple = (u64::MAX >> (64 - bits)) / divisor * divisor;
                for n in values
                    .iter()
                    .copied()
                    .chain([last_multiple, last_multiple - 1])
                {
                    assert_eq!(
                        divide_unsigned(width, n, divisor),
                        n / divisor,
                        "{width:?} {n} / {divisor}"
                    );
                }
            }
        }
    }

    #[test]
    fn signed_quotients_are_exact() {
        for (width, bits) in [(MachineIntWidth::I32, 32), (MachineIntWidth::I64, 64)] {
            let values = interesting(bits);
            let sign_extend = |value: u64| (value << (64 - bits)) as i64 >> (64 - bits);
            let magnitudes = values
                .iter()
                .map(|&value| sign_extend(value).unsigned_abs())
                .filter(|&magnitude| magnitude >= 2);
            for divisor in magnitudes {
                for n in values.iter().map(|&value| sign_extend(value)) {
                    assert_eq!(
                        i128::from(divide_signed(width, n, divisor)),
                        i128::from(n) / i128::from(divisor),
                        "{width:?} {n} / {divisor}"
                    );
                }
            }
        }
    }
}
