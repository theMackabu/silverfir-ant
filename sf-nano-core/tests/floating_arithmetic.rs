//! Scalar arithmetic must preserve live inputs, signed zero and subnormals
//! when the backend reuses either operand's register for the result.
use sf_nano_core::{Config, Engine, Instance, Value};

#[test]
fn scalar_arithmetic_preserves_live_operands_and_ieee_results() {
    for width in [32, 64] {
        let ty = format!("f{width}");
        let bits_ty = format!("i{width}");
        let mut module = String::from("(module");
        for op in ["add", "sub", "mul", "div"] {
            for live in ["a", "b"] {
                module.push_str(&format!(
                    r#"(func (export "{op}_{live}") (param $a {ty}) (param $b {ty})
                        (result {bits_ty} {bits_ty})
                        ({bits_ty}.reinterpret_{ty} ({ty}.{op} (local.get $a) (local.get $b)))
                        ({bits_ty}.reinterpret_{ty} (local.get ${live})))"#
                ));
            }
        }
        module.push(')');
        let wasm = wat::parse_str(module).unwrap();
        let engine = Engine::new(Config::new()).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        let ordinary = [0.0, -0.0, 1.5, -3.25, f64::INFINITY, f64::NEG_INFINITY];
        let mut inputs: Vec<u64> = ordinary
            .into_iter()
            .map(|x| {
                if width == 32 {
                    (x as f32).to_bits() as u64
                } else {
                    x.to_bits()
                }
            })
            .collect();
        inputs.extend(if width == 32 {
            [1, 0x8000_0001, 0x7fc0_1234, 0x7f80_1234]
        } else {
            [
                1,
                0x8000_0000_0000_0001,
                0x7ff8_0000_0000_1234,
                0x7ff0_0000_0000_1234,
            ]
        });
        let value = |x: u64| {
            if width == 32 {
                Value::F32(f32::from_bits(x as u32))
            } else {
                Value::F64(f64::from_bits(x))
            }
        };
        let bits_value = |x: u64| {
            if width == 32 {
                Value::I32(x as i32)
            } else {
                Value::I64(x as i64)
            }
        };
        for &a_bits in &inputs {
            for &b_bits in &inputs {
                for op in ["add", "sub", "mul", "div"] {
                    let expected = if width == 32 {
                        let (a, b) = (f32::from_bits(a_bits as u32), f32::from_bits(b_bits as u32));
                        (match op {
                            "add" => a + b,
                            "sub" => a - b,
                            "mul" => a * b,
                            "div" => a / b,
                            _ => unreachable!(),
                        }) as f64
                    } else {
                        let (a, b) = (f64::from_bits(a_bits), f64::from_bits(b_bits));
                        match op {
                            "add" => a + b,
                            "sub" => a - b,
                            "mul" => a * b,
                            "div" => a / b,
                            _ => unreachable!(),
                        }
                    };
                    for live in ["a", "b"] {
                        let result = instance
                            .invoke(&format!("{op}_{live}"), &[value(a_bits), value(b_bits)])
                            .unwrap();
                        if expected.is_nan() {
                            match result[0] {
                                Value::I32(x) => assert!(
                                    f32::from_bits(x as u32).is_nan() && x & 0x0040_0000 != 0
                                ),
                                Value::I64(x) => assert!(
                                    f64::from_bits(x as u64).is_nan()
                                        && x & 0x0008_0000_0000_0000 != 0
                                ),
                                _ => panic!("unexpected result type"),
                            }
                        } else {
                            let expected_bits = if width == 32 {
                                (expected as f32).to_bits() as u64
                            } else {
                                expected.to_bits()
                            };
                            assert_eq!(
                                result[0],
                                bits_value(expected_bits),
                                "{ty}.{op}({a_bits:x}, {b_bits:x})"
                            );
                        }
                        assert_eq!(
                            result[1],
                            bits_value(if live == "a" { a_bits } else { b_bits })
                        );
                    }
                }
            }
        }
    }
}

/// Nested expressions keep their exact value whatever order their terms are
/// computed in, a local written midway is read at the right time, and an
/// out-of-bounds load still traps.
#[test]
fn nested_expressions_keep_their_value_and_side_effects() {
    let wasm = wat::parse_str(
        r#"(module
            (memory (export "m") 1)
            (func (export "nested") (param $a f64) (param $b f64) (param $c f64) (param $d f64)
                (result f64)
                (f64.add (f64.mul (local.get $a) (local.get $a))
                    (f64.add (f64.mul (local.get $b) (local.get $c))
                        (f64.sub (f64.mul (local.get $c) (local.get $d))
                            (f64.add (local.get $a)
                                (f64.mul (local.get $d)
                                    (f64.sub (local.get $a) (local.get $b))))))))
            (func (export "written") (param $a f64) (param $b f64) (result f64)
                (f64.add (local.get $a)
                    (f64.mul (local.tee $a (local.get $b))
                        (f64.add (local.get $a) (local.get $b)))))
            (func (export "loaded") (param $a f64) (param $p i32) (result f64)
                (f64.add (local.get $a)
                    (f64.mul (f64.load (local.get $p)) (local.get $a)))))"#,
    )
    .unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    let values = [0.1, -0.0, 1e300, -3.7, f64::MIN_POSITIVE, 1e16];
    for a in values {
        for b in values {
            for (c, d) in [(0.3, 7.0), (1e16, -1.0), (-0.0, 0.0)] {
                let args = [a, b, c, d].map(Value::F64);
                let expected = a * a + (b * c + (c * d - (a + d * (a - b))));
                assert_eq!(
                    instance.invoke("nested", &args).unwrap(),
                    [Value::F64(expected)]
                );
            }
            assert_eq!(
                instance
                    .invoke("written", &[Value::F64(a), Value::F64(b)])
                    .unwrap(),
                [Value::F64(a + b * (b + b))]
            );
        }
        assert_eq!(
            instance
                .invoke("loaded", &[Value::F64(a), Value::I32(8)])
                .unwrap(),
            [Value::F64(a + 0.0 * a)]
        );
    }
    assert!(instance
        .invoke("loaded", &[Value::F64(1.0), Value::I32(-8)])
        .is_err());
}

/// Every integer-to-float conversion rounds as Rust's does, whatever the
/// result register held before. The unsigned 64-bit ones halve large inputs.
#[test]
fn integer_conversions_round_correctly_over_a_stale_register() {
    let mut module = String::from("(module");
    for float in ["f32", "f64"] {
        for int in ["i32", "i64"] {
            for sign in ["s", "u"] {
                module.push_str(&format!(
                    r#"(func (export "{float}_{int}_{sign}") (param $x {int}) (param $y {float})
                        (result {float} {float})
                        ({float}.div (local.get $y) (local.get $y))
                        ({float}.convert_{int}_{sign} (local.get $x)))"#
                ));
            }
        }
    }
    module.push(')');
    let wasm = wat::parse_str(module).unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    let mut call = |name: &str, x: Value| {
        let stale = if name.starts_with("f32") {
            Value::F32(3.0)
        } else {
            Value::F64(3.0)
        };
        instance.invoke(name, &[x, stale]).unwrap()[1].clone()
    };
    let mut inputs = vec![0u64, 1, 0x0100_0001, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
    for shift in [24, 53, 63] {
        let edge = 1u64 << shift;
        inputs.extend([
            edge - 1,
            edge,
            edge + 1,
            edge | edge >> 24,
            edge | edge >> 53,
        ]);
    }
    // Halfway cases of the halving path, where a lost low bit rounds wrongly.
    inputs.extend([0x8000_0080_0000_0001, 0x8000_0000_0000_0401, u64::MAX]);
    for bits in inputs {
        let (x32, x64) = (Value::I32(bits as i32), Value::I64(bits as i64));
        assert_eq!(
            call("f32_i32_s", x32.clone()),
            Value::F32(bits as i32 as f32)
        );
        assert_eq!(
            call("f32_i32_u", x32.clone()),
            Value::F32(bits as u32 as f32)
        );
        assert_eq!(
            call("f64_i32_s", x32.clone()),
            Value::F64(bits as i32 as f64)
        );
        assert_eq!(call("f64_i32_u", x32), Value::F64(bits as u32 as f64));
        assert_eq!(
            call("f32_i64_s", x64.clone()),
            Value::F32(bits as i64 as f32)
        );
        assert_eq!(call("f32_i64_u", x64.clone()), Value::F32(bits as f32));
        assert_eq!(
            call("f64_i64_s", x64.clone()),
            Value::F64(bits as i64 as f64)
        );
        assert_eq!(call("f64_i64_u", x64), Value::F64(bits as f64));
    }
}

/// The sign operand may share a register with the result or with the magnitude.
#[test]
fn copysign_keeps_the_sign_of_a_computed_operand() {
    for (ty, bits) in [("f32", 32), ("f64", 64)] {
        let source = format!(
            r#"(module
                (func (export "computed_sign") (param {ty}) (result {ty})
                    ({ty}.copysign ({ty}.const 1.5) ({ty}.add (local.get 0) ({ty}.const 1))))
                (func (export "both_computed") (param {ty}) (result {ty})
                    ({ty}.copysign
                        ({ty}.mul (local.get 0) ({ty}.const 2))
                        ({ty}.add (local.get 0) ({ty}.const 1))))
                (func (export "same_operand") (param {ty}) (result {ty})
                    (local.set 0 ({ty}.add (local.get 0) ({ty}.const 1)))
                    (local.set 0 ({ty}.copysign (local.get 0) (local.get 0)))
                    (local.get 0)))"#
        );
        let wasm = wat::parse_str(source).unwrap();
        let value = |x: f64| {
            if bits == 32 {
                Value::F32(x as f32)
            } else {
                Value::F64(x)
            }
        };
        for &tier in sf_nano_core::Tier::ALL {
            let engine = Engine::new(Config::new().tier(tier)).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
            for x in [-5.0, 5.0] {
                let sign = if x < 0.0 { -1.0 } else { 1.0 };
                for (name, expected) in [
                    ("computed_sign", 1.5 * sign),
                    ("both_computed", 10.0 * sign),
                    ("same_operand", x + 1.0),
                ] {
                    let result = instance.invoke(name, &[value(x)]).unwrap();
                    assert_eq!(result, [value(expected)], "{tier:?} {ty} {name}({x})");
                }
            }
        }
    }
}

/// The first value past each integer range traps, also when it is a constant.
#[test]
fn truncating_a_constant_just_out_of_range_traps() {
    for (int, limit) in [
        ("i32.trunc_{f}_s", 2147483648.0f64),
        ("i32.trunc_{f}_u", 4294967296.0),
        ("i64.trunc_{f}_s", 9223372036854775808.0),
        ("i64.trunc_{f}_u", 18446744073709551616.0),
    ] {
        for float in ["f32", "f64"] {
            let op = int.replace("{f}", float);
            let result = &op[..3];
            let below = if float == "f32" {
                f64::from((limit as f32).next_down())
            } else {
                limit.next_down()
            };
            let source = format!(
                r#"(module
                    (func (export "in_range") (result {result}) ({op} ({float}.const {below})))
                    (func (export "limit") (result {result}) ({op} ({float}.const {limit}))))"#
            );
            let wasm = wat::parse_str(source).unwrap();
            for &tier in sf_nano_core::Tier::ALL {
                let engine = Engine::new(Config::new().tier(tier)).unwrap();
                let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
                assert!(
                    instance.invoke("in_range", &[]).is_ok(),
                    "{tier:?} {op}({below})"
                );
                assert!(
                    instance.invoke("limit", &[]).is_err(),
                    "{tier:?} {op}({limit})"
                );
            }
        }
    }
}
