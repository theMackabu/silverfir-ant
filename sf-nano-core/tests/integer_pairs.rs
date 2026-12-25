//! 64-bit integers on every target. A 32-bit one keeps them in two registers,
//! and both have to be right wherever both are read.

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

fn check(params: &str, body: &str, args: &[Value], expected: Option<i64>) {
    let source = format!(
        r#"(module (global $g (mut i64) (i64.const 0xffffffff))
            (func (export "run") {params} (result i64) {body}))"#
    );
    let wasm = wat::parse_str(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        let result = instance.invoke("run", args).ok();
        let expected = expected.map(|value| [Value::I64(value)]);
        assert_eq!(
            result.as_deref(),
            expected.as_ref().map(|value| value.as_slice()),
            "{tier:?} {body}"
        );
    }
}

#[test]
fn select_reads_its_condition_for_both_halves() {
    const A: i64 = 0x1111_2222_3333_4444;
    const B: i64 = 0x5555_6666_7777_0000;
    for cond in [0, 1] {
        for a in ["(i64.const 0x1111222233334444)", "(local.get $a)"] {
            for b in ["(i64.const 0x5555666677770000)", "(local.get $b)"] {
                for c in ["(local.get $c)", "(i32.eqz (i32.eqz (local.get $c)))"] {
                    check(
                        "(param $a i64) (param $b i64) (param $c i32)",
                        &format!("(select {a} {b} {c})"),
                        &[Value::I64(A), Value::I64(B), Value::I32(cond)],
                        Some(if cond == 0 { B } else { A }),
                    );
                }
            }
        }
    }
}

#[test]
fn one_operand_ops_read_the_carry_of_a_sum() {
    // 0xffffffff + 1 has only bits that the carry sets.
    let sum = "(i64.add (global.get $g) (i64.const 1))";
    for (op, expected) in [
        ("popcnt", 1),
        ("clz", 31),
        ("ctz", 32),
        ("extend8_s", 0),
        ("extend16_s", 0),
        ("extend32_s", 0),
    ] {
        check("", &format!("(i64.{op} {sum})"), &[], Some(expected));
    }
    check(
        "",
        &format!("(i64.extend_i32_u (i32.wrap_i64 (i64.popcnt {sum})))"),
        &[],
        Some(1),
    );
}

#[test]
fn a_division_traps_although_nobody_reads_the_quotient() {
    for op in ["div_s", "div_u", "rem_s", "rem_u"] {
        for (x, expected) in [(1 << 40, None), (1 << 32 | 1, Some(5))] {
            check(
                "(param $x i64)",
                &format!(
                    "(drop (i64.{op} (i64.const 9) (i64.and (local.get $x) (i64.const 7)))) (i64.const 5)"
                ),
                &[Value::I64(x)],
                expected,
            );
        }
    }
}

#[test]
fn a_shift_by_zero_leaves_an_operand_alone() {
    for op in ["add", "sub", "and", "or", "xor"] {
        for shift in ["shl", "shr_s", "shr_u", "rotl", "rotr"] {
            let (x, y) = (-0x1234_5678_i32, 0x0fed_cba9_i32);
            let expected = match op {
                "add" => x.wrapping_add(y),
                "sub" => x.wrapping_sub(y),
                "and" => x & y,
                "or" => x | y,
                _ => x ^ y,
            };
            check(
                "(param $x i32) (param $y i32)",
                &format!(
                    "(i64.extend_i32_u (i32.{op} (local.get $x) (i32.{shift} (local.get $y) (i32.const 0))))"
                ),
                &[Value::I32(x), Value::I32(y)],
                Some(i64::from(expected as u32)),
            );
        }
    }
}
