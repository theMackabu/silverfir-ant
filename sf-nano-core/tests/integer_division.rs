//! Constant divisions must return Wasm results or traps, never exhaust codegen temps.
use sf_nano_core::{Config, Engine, Instance, Value};

#[test]
fn constant_integer_division_and_remainder_preserve_results_and_traps() {
    for width in [32, 64] {
        let ty = format!("i{width}");
        let minimum = if width == 32 {
            i32::MIN as i64
        } else {
            i64::MIN
        };
        let maximum = if width == 32 {
            i32::MAX as i64
        } else {
            i64::MAX
        };
        let mut source = String::from("(module");
        let mut cases = Vec::new();
        for op in ["div_s", "div_u", "rem_s", "rem_u"] {
            for lhs in [minimum, -17, 0, 37, maximum] {
                for rhs in [0, -1, 1, 7] {
                    let name = format!("case{}", cases.len());
                    source.push_str(&format!(
                        r#"(func (export "{name}") (param i64) (result i64 {ty})
                            (local.get 0) ({ty}.{op} ({ty}.const {lhs}) ({ty}.const {rhs})))"#
                    ));
                    cases.push((name, op, lhs, rhs));
                }
            }
        }
        source.push(')');
        let wasm = wat::parse_str(source).unwrap();
        let engine = Engine::new(Config::new()).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        for (name, op, lhs, rhs) in cases {
            let result = instance.invoke(&name, &[Value::I64(0x7654_3210_ffff_eeee)]);
            if rhs == 0 || (op == "div_s" && lhs == minimum && rhs == -1) {
                assert!(result.is_err(), "{ty}.{op}: {lhs}, {rhs}");
                continue;
            }
            let unsigned = |x| {
                if width == 32 {
                    x as u32 as u64
                } else {
                    x as u64
                }
            };
            let expected = match op {
                "div_s" => lhs / rhs,
                "rem_s" => lhs.wrapping_rem(rhs),
                "div_u" => (unsigned(lhs) / unsigned(rhs)) as i64,
                "rem_u" => (unsigned(lhs) % unsigned(rhs)) as i64,
                _ => unreachable!(),
            };
            let expected = if width == 32 {
                Value::I32(expected as i32)
            } else {
                Value::I64(expected)
            };
            assert_eq!(
                result.unwrap().as_slice(),
                &[Value::I64(0x7654_3210_ffff_eeee), expected],
                "{ty}.{op}: {lhs}, {rhs}"
            );
        }
    }
}

/// A constant divisor is lowered without a division instruction, so check a
/// dividend that only arrives at run time against every shape of reciprocal:
/// powers of two, multipliers with and without the extra bit, negative and
/// extreme divisors.
#[test]
fn runtime_dividends_by_constant_divisors_match_the_wasm_semantics() {
    let divisors = [
        1i64,
        2,
        3,
        5,
        7,
        10,
        16,
        24,
        255,
        641,
        1000,
        65_535,
        65_536,
        1_000_003,
        i32::MAX as i64,
        1 << 31,
        u32::MAX as i64,
        1 << 32,
        (1 << 32) + 1,
        1 << 40,
        i64::MAX - 1,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
        i32::MIN as i64,
        -2,
        -3,
        -7,
        -10,
        -16,
        -255,
    ];
    let mut dividends = vec![0i64, i64::MAX, i64::MIN, i32::MAX as i64, i32::MIN as i64];
    for divisor in divisors {
        for multiple in [1i64, 2, 3, 12_345] {
            for delta in [-1, 0, 1] {
                let near = divisor.wrapping_mul(multiple).wrapping_add(delta);
                dividends.extend([near, near.wrapping_neg()]);
            }
        }
    }

    let mut source = String::from("(module");
    for width in [32, 64] {
        for op in ["div_s", "div_u", "rem_s", "rem_u"] {
            for (index, divisor) in divisors.iter().enumerate() {
                let constant = if width == 32 {
                    i64::from(*divisor as i32)
                } else {
                    *divisor
                };
                // The dividend stays live across the operation, so an
                // implementation that clobbers its register is caught.
                source.push_str(&format!(
                    r#"(func (export "i{width}.{op}.{index}") (param i{width}) (result i{width} i{width})
                        (i{width}.{op} (local.get 0) (i{width}.const {constant})) (local.get 0))"#
                ));
            }
        }
    }
    source.push(')');
    let wasm = wat::parse_str(source).unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();

    for op in ["div_s", "div_u", "rem_s", "rem_u"] {
        for (index, &divisor) in divisors.iter().enumerate() {
            for &dividend in &dividends {
                let (n, d) = (dividend as i32, divisor as i32);
                let expected = match op {
                    _ if d == 0 => None,
                    "div_s" => n.checked_div(d),
                    "rem_s" => Some(n.wrapping_rem(d)),
                    "div_u" => Some((n as u32 / d as u32) as i32),
                    _ => Some((n as u32 % d as u32) as i32),
                };
                let actual = instance.invoke(&format!("i32.{op}.{index}"), &[Value::I32(n)]);
                match expected {
                    Some(value) => assert_eq!(
                        actual.unwrap().as_slice(),
                        &[Value::I32(value), Value::I32(n)],
                        "i32.{op}: {n}, {d}"
                    ),
                    None => assert!(actual.is_err(), "i32.{op}: {n}, {d}"),
                }

                let (n, d) = (dividend, divisor);
                let expected = match op {
                    "div_s" => n.checked_div(d),
                    "rem_s" => Some(n.wrapping_rem(d)),
                    "div_u" => Some((n as u64 / d as u64) as i64),
                    _ => Some((n as u64 % d as u64) as i64),
                };
                let actual = instance.invoke(&format!("i64.{op}.{index}"), &[Value::I64(n)]);
                match expected {
                    Some(value) => assert_eq!(
                        actual.unwrap().as_slice(),
                        &[Value::I64(value), Value::I64(n)],
                        "i64.{op}: {n}, {d}"
                    ),
                    None => assert!(actual.is_err(), "i64.{op}: {n}, {d}"),
                }
            }
        }
    }
}
