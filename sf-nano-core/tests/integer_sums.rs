//! Exercise non-destructive arithmetic, wrapping, and branches on its result.
use sf_nano_core::{Config, Engine, Import, Instance, Value};

#[test]
fn sums_preserve_inputs_and_branch_on_wrapped_result() {
    for width in [32, 64] {
        let ty = format!("i{width}");
        let wasm = wat::parse_str(format!(
            r#"(module
                (func (export "sum") (param $a {ty}) (param $b {ty})
                    (result {ty} i32 {ty} {ty}) (local $s {ty})
                    (local.set $s ({ty}.add (local.get $a) (local.get $b)))
                    (local.get $s)
                    (block $zero (result i32)
                        (br_if $zero (i32.const 17) ({ty}.eqz (local.get $s)))
                        drop
                        (i32.const 29))
                    (local.get $a) (local.get $b))
                (func (export "add_min") (param $a {ty}) (result {ty} {ty})
                    ({ty}.add (local.get $a) ({ty}.const -2147483648))
                    (local.get $a))
                (func (export "sub_min") (param $a {ty}) (result {ty} {ty})
                    ({ty}.sub (local.get $a) ({ty}.const -2147483648))
                    (local.get $a))
                (func (export "sub_one") (param $a {ty}) (result {ty} {ty})
                    ({ty}.sub (local.get $a) ({ty}.const 1))
                    (local.get $a)))"#
        ))
        .unwrap();
        let engine = Engine::new(Config::new()).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        let value = |x: i64| {
            if width == 32 {
                Value::I32(x as i32)
            } else {
                Value::I64(x)
            }
        };
        let inputs = [
            0,
            1,
            -1,
            i32::MAX as i64,
            i32::MIN as i64,
            i64::MAX,
            i64::MIN,
        ];
        for a in inputs {
            for b in inputs {
                let sum = a.wrapping_add(b);
                let is_zero = if width == 32 {
                    sum as i32 == 0
                } else {
                    sum == 0
                };
                let result = instance.invoke("sum", &[value(a), value(b)]).unwrap();
                assert_eq!(
                    result.as_slice(),
                    &[
                        value(sum),
                        Value::I32(if is_zero { 17 } else { 29 }),
                        value(a),
                        value(b)
                    ],
                    "{ty}: {a} + {b}"
                );
            }
            for (name, expected) in [
                ("add_min", a.wrapping_add(i32::MIN as i64)),
                ("sub_min", a.wrapping_sub(i32::MIN as i64)),
                ("sub_one", a.wrapping_sub(1)),
            ] {
                let result = instance.invoke(name, &[value(a)]).unwrap();
                assert_eq!(
                    result.as_slice(),
                    &[value(expected), value(a)],
                    "{ty}: {name}({a})"
                );
            }
        }
    }
}

#[test]
fn scaled_operands_match_their_shift_and_keep_both_inputs() {
    // Left shifts by 1 to 3 fit one scaled address in an add; every other
    // shift, amount and operation has to compute the same value without it.
    let shifts = [("shl", 0), ("shl", 1), ("shl", 2), ("shl", 3), ("shl", 4)]
        .into_iter()
        .chain([("shr_u", 2), ("shr_s", 2)]);
    for width in [32, 64] {
        let ty = format!("i{width}");
        for (shift, amount) in shifts.clone() {
            for op in ["add", "sub"] {
                let shifted =
                    |reg: &str| format!("({ty}.{shift} (local.get {reg}) ({ty}.const {amount}))");
                let wasm = wat::parse_str(format!(
                    r#"(module
                        (func (export "fresh") (param $a {ty}) (param $b {ty})
                            (result {ty} {ty} {ty})
                            ({ty}.{op} (local.get $a) {b})
                            (local.get $a) (local.get $b))
                        (func (export "into_base") (param $a {ty}) (param $b {ty})
                            (result {ty} {ty})
                            (local.set $a ({ty}.{op} (local.get $a) {b}))
                            (local.get $a) (local.get $b))
                        (func (export "into_index") (param $a {ty}) (param $b {ty})
                            (result {ty} {ty})
                            (local.set $b ({ty}.{op} (local.get $a) {b}))
                            (local.get $a) (local.get $b))
                        (func (export "self") (param $a {ty}) (result {ty} {ty})
                            ({ty}.{op} (local.get $a) {a})
                            (local.get $a)))"#,
                    a = shifted("$a"),
                    b = shifted("$b"),
                ))
                .unwrap();
                let engine = Engine::new(Config::new()).unwrap();
                let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
                let value = |x: i64| {
                    if width == 32 {
                        Value::I32(x as i32)
                    } else {
                        Value::I64(x)
                    }
                };
                let eval = |a: i64, b: i64| {
                    let b = match (shift, width) {
                        ("shl", _) => b.wrapping_shl(amount),
                        ("shr_u", 32) => i64::from(b as u32 >> amount),
                        ("shr_u", _) => (b as u64 >> amount) as i64,
                        (_, 32) => i64::from(b as i32 >> amount),
                        _ => b >> amount,
                    };
                    value(if op == "add" {
                        a.wrapping_add(b)
                    } else {
                        a.wrapping_sub(b)
                    })
                };
                let inputs = [0, 1, -1, 0x4000_0001, i32::MIN as i64, i64::MAX, i64::MIN];
                for a in inputs {
                    for b in inputs {
                        let args = [value(a), value(b)];
                        for (name, expected) in [
                            ("fresh", vec![eval(a, b), value(a), value(b)]),
                            ("into_base", vec![eval(a, b), value(b)]),
                            ("into_index", vec![value(a), eval(a, b)]),
                        ] {
                            assert_eq!(
                                instance.invoke(name, &args).unwrap().as_slice(),
                                expected.as_slice(),
                                "{ty}.{op} {shift} {amount} {name}({a}, {b})"
                            );
                        }
                    }
                    assert_eq!(
                        instance.invoke("self", &[value(a)]).unwrap().as_slice(),
                        &[eval(a, a), value(a)],
                        "{ty}.{op} {shift} {amount} self({a})"
                    );
                }
            }
        }
    }
}

#[test]
fn sum_of_wrapped_i64_inputs_discards_high_halves() {
    let wasm = wat::parse_str(
        r#"(module
            (func (export "run") (param $a i64) (param $b i64) (result i64 i64 i64)
                (i64.extend_i32_u (i32.add
                    (i32.wrap_i64 (local.get $a))
                    (i32.wrap_i64 (local.get $b))))
                (local.get $a) (local.get $b)))"#,
    )
    .unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    for (a, b) in [(0x1234_5678_ffff_ffff, 1), (i64::MIN, i64::MAX), (-1, -1)] {
        let result = instance
            .invoke("run", &[Value::I64(a), Value::I64(b)])
            .unwrap();
        assert_eq!(
            result.as_slice(),
            &[
                Value::I64((a as u32).wrapping_add(b as u32) as i64),
                Value::I64(a),
                Value::I64(b),
            ]
        );
    }
}

#[test]
fn arithmetic_conditions_survive_stores_and_use_the_requested_width() {
    for width in [32, 64] {
        let ty = format!("i{width}");
        let mut module = String::from("(module (memory 1)");
        for op in ["add", "sub", "and", "or", "xor"] {
            for compare in ["eq", "ne", "lt_s", "lt_u", "gt_s", "gt_u"] {
                for zero_store in [false, true] {
                    let name = format!("{op}_{compare}_{zero_store}");
                    let stored = if zero_store {
                        format!("({ty}.const 0)")
                    } else {
                        "(local.get $c)".to_string()
                    };
                    module.push_str(&format!(
                        r#"(func (export "{name}") (param $a {ty}) (param $b {ty})
                            (result i32 {ty}) (local $c {ty})
                            (local.set $c ({ty}.{op} (local.get $a) (local.get $b)))
                            ({ty}.store (i32.const 0) {stored})
                            (if ({ty}.{compare} (local.get $c) ({ty}.const 0))
                                (then (i32.store (i32.const 16) (i32.const 17)))
                                (else (i32.store (i32.const 16) (i32.const 29))))
                            (i32.load (i32.const 16)) ({ty}.load (i32.const 0)))"#
                    ));
                }
            }
        }
        module.push(')');
        let wasm = wat::parse_str(module).unwrap();
        let engine = Engine::new(Config::new()).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        let value = |x: i64| {
            if width == 32 {
                Value::I32(x as i32)
            } else {
                Value::I64(x)
            }
        };
        let inputs = [
            0,
            1,
            -1,
            i32::MIN as i64,
            i32::MAX as i64,
            i64::MIN,
            i64::MAX,
        ];
        for a in inputs {
            for b in inputs {
                for (op, result) in [
                    ("add", a.wrapping_add(b)),
                    ("sub", a.wrapping_sub(b)),
                    ("and", a & b),
                    ("or", a | b),
                    ("xor", a ^ b),
                ] {
                    let result = if width == 32 {
                        result as i32 as i64
                    } else {
                        result
                    };
                    for (compare, condition) in [
                        ("eq", result == 0),
                        ("ne", result != 0),
                        ("lt_s", result < 0),
                        ("lt_u", false),
                        ("gt_s", result > 0),
                        ("gt_u", result != 0),
                    ] {
                        for zero_store in [false, true] {
                            let name = format!("{op}_{compare}_{zero_store}");
                            let actual = instance.invoke(&name, &[value(a), value(b)]).unwrap();
                            assert_eq!(
                                actual.as_slice(),
                                &[
                                    Value::I32(if condition { 17 } else { 29 }),
                                    value(if zero_store { 0 } else { result }),
                                ],
                                "{ty} {name}({a}, {b})"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn full_width_and_wrapped_conditions_distinguish_zero_low_halves() {
    let wasm = wat::parse_str(
        r#"(module (memory 1)
        (func (export "full") (param $a i64) (param $b i64) (result i32)
            (if (i64.eqz (i64.sub (local.get $a) (local.get $b)))
                (then (i32.store (i32.const 0) (i32.const 17)))
                (else (i32.store (i32.const 0) (i32.const 29))))
            (i32.load (i32.const 0)))
        (func (export "wrapped") (param $a i64) (param $b i64) (result i32)
            (if (i32.wrap_i64 (i64.sub (local.get $a) (local.get $b)))
                (then (i32.store (i32.const 0) (i32.const 29)))
                (else (i32.store (i32.const 0) (i32.const 17))))
            (i32.load (i32.const 0)))
        (func (export "shifted") (param $a i64) (param $b i64) (param $count i64) (result i32)
            (if (i64.eqz (i64.shl (i64.sub (local.get $a) (local.get $b)) (local.get $count)))
                (then (i32.store (i32.const 0) (i32.const 17)))
                (else (i32.store (i32.const 0) (i32.const 29))))
            (i32.load (i32.const 0))))"#,
    )
    .unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    let inputs = [0, 1, -1, 1i64 << 32, -(1i64 << 32), i64::MIN, i64::MAX];
    for a in inputs {
        for b in inputs {
            let difference = a.wrapping_sub(b);
            for (name, zero) in [
                ("full", difference == 0),
                ("wrapped", difference as u32 == 0),
            ] {
                let actual = instance
                    .invoke(name, &[Value::I64(a), Value::I64(b)])
                    .unwrap();
                assert_eq!(
                    actual.as_slice(),
                    &[Value::I32(if zero { 17 } else { 29 })],
                    "{name}({a}, {b})"
                );
            }
            for count in [0, 1, 31, 32, 63, 64, 65, 128, -1] {
                let expected = if difference.wrapping_shl(count as u32) == 0 {
                    17
                } else {
                    29
                };
                let actual = instance
                    .invoke(
                        "shifted",
                        &[Value::I64(a), Value::I64(b), Value::I64(count)],
                    )
                    .unwrap();
                assert_eq!(
                    actual.as_slice(),
                    &[Value::I32(expected)],
                    "shifted({a}, {b}, {count})"
                );
            }
        }
    }
}

#[test]
fn product_of_a_call_result_is_not_taken_for_its_sign_extended_argument() {
    // The i64 argument and the i64 result of `$h` use the same stack slot. A
    // 32-bit target may multiply two sign-extended i32s with one instruction,
    // but must not think so of a result that replaced such a value.
    let wasm = wat::parse_str(
        r#"(module
            (import "host" "k" (func $k (result i32)))
            (import "host" "h" (func $h (param i64) (result i64)))
            (func (export "run") (result i64) (local $y i64)
                (local.set $y (call $h (i64.extend_i32_s (call $k))))
                (i64.mul (local.get $y) (local.get $y))))"#,
    )
    .unwrap();
    const RESULT: i64 = (5 << 40) + 3;
    let k = Import::func("host", "k", |_, _, results| {
        results[0] = Value::I32(-7);
        Ok(())
    });
    let h = Import::func("host", "h", |_, args, results| {
        assert_eq!(args[0], Value::I64(-7));
        results[0] = Value::I64(RESULT);
        Ok(())
    });
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[k, h]).unwrap();
    assert_eq!(
        instance.invoke("run", &[]).unwrap().as_slice(),
        &[Value::I64(RESULT.wrapping_mul(RESULT))]
    );
}
