//! Scalar shifts preserve modulo-width counts and still-live input values.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

#[test]
fn shifts_and_rotates_match_scalar_widths_with_live_inputs() {
    for width in [32, 64] {
        let ty = format!("i{width}");
        let mut wat = String::from("(module");
        for op in ["shl", "shr_u", "shr_s"] {
            wat.push_str(&format!(
                r#"
                (func (export "{op}") (param {ty} {ty}) (result {ty} {ty} {ty})
                    ({ty}.{op} (local.get 0) (local.get 1))
                    (local.get 0) (local.get 1))"#
            ));
        }
        for op in ["rotl", "rotr"] {
            for amount in [0, 1, 7, 31, 32, 33, 63, 64, 65, 255] {
                wat.push_str(&format!(
                    r#"
                    (func (export "{op}{amount}") (param {ty}) (result {ty} {ty})
                        ({ty}.{op} (local.get 0) ({ty}.const {amount})) (local.get 0))"#
                ));
            }
        }
        wat.push(')');
        let wasm = wat::parse_str(&wat).unwrap();
        let engine = Engine::new(Config::new()).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        let value = |raw| {
            if width == 32 {
                Value::I32(raw as i32)
            } else {
                Value::I64(raw as i64)
            }
        };
        for raw in [
            0u64,
            1,
            u64::MAX,
            1 << 31,
            1 << 32,
            1 << 63,
            0x1234_5678_9abc_def0,
        ] {
            for amount in [
                0u64,
                1,
                7,
                31,
                32,
                33,
                63,
                64,
                65,
                255,
                0x8123_4567_89ab_cde0,
            ] {
                let n = amount as u32;
                for op in ["shl", "shr_u", "shr_s"] {
                    let expected = if width == 64 {
                        match op {
                            "shl" => raw.wrapping_shl(n),
                            "shr_u" => raw.wrapping_shr(n),
                            "shr_s" => (raw as i64).wrapping_shr(n) as u64,
                            _ => unreachable!(),
                        }
                    } else {
                        let raw = raw as u32;
                        u64::from(match op {
                            "shl" => raw.wrapping_shl(n),
                            "shr_u" => raw.wrapping_shr(n),
                            "shr_s" => (raw as i32).wrapping_shr(n) as u32,
                            _ => unreachable!(),
                        })
                    };
                    let result = instance.invoke(op, &[value(raw), value(amount)]).unwrap();
                    assert_eq!(
                        result.as_slice(),
                        [value(expected), value(raw), value(amount)],
                        "{ty}.{op}({raw:x}, {amount:x})"
                    );
                }
            }
            for amount in [0, 1, 7, 31, 32, 33, 63, 64, 65, 255] {
                for op in ["rotl", "rotr"] {
                    let expected = if width == 64 {
                        if op == "rotl" {
                            raw.rotate_left(amount)
                        } else {
                            raw.rotate_right(amount)
                        }
                    } else {
                        let raw = raw as u32;
                        u64::from(if op == "rotl" {
                            raw.rotate_left(amount)
                        } else {
                            raw.rotate_right(amount)
                        })
                    };
                    let result = instance
                        .invoke(&format!("{op}{amount}"), &[value(raw)])
                        .unwrap();
                    assert_eq!(
                        result.as_slice(),
                        [value(expected), value(raw)],
                        "{ty}.{op}({raw:x}, {amount})"
                    );
                }
            }
        }
    }
}

/// Shifts by a constant, where 0 and multiples of the width change nothing.
#[test]
fn constant_shift_counts_wrap_at_the_width() {
    let mut functions = String::new();
    let mut expected = Vec::new();
    const X: i64 = 0x8123_4567_89ab_cdef_u64 as i64;
    for count in [0, 1, 31, 32, 33, 63, 64, 65] {
        for op in ["shl", "shr_s", "shr_u", "rotl", "rotr"] {
            let (x, n) = (X as i32, count as u32);
            let narrow = match op {
                "shl" => x.wrapping_shl(n),
                "shr_s" => x.wrapping_shr(n),
                "shr_u" => (x as u32).wrapping_shr(n) as i32,
                "rotl" => x.rotate_left(n % 32),
                _ => x.rotate_right(n % 32),
            };
            let wide = match op {
                "shl" => X.wrapping_shl(n),
                "shr_s" => X.wrapping_shr(n),
                "shr_u" => (X as u64).wrapping_shr(n) as i64,
                "rotl" => X.rotate_left(n % 64),
                _ => X.rotate_right(n % 64),
            };
            for (ty, x, result) in [
                ("i32", Value::I32(x), Value::I32(narrow)),
                ("i64", Value::I64(X), Value::I64(wide)),
            ] {
                let name = format!("{ty}.{op} {count}");
                functions += &format!(
                    "(func (export \"{name}\") (param {ty}) (result {ty})
                        ({ty}.{op} (local.get 0) ({ty}.const {count})))\n"
                );
                expected.push((name, x, result));
            }
        }
    }
    let wasm = wat::parse_str(format!("(module {functions})")).unwrap();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        for (name, x, result) in &expected {
            let actual = instance.invoke(name, core::slice::from_ref(x)).unwrap();
            assert_eq!(
                actual.as_slice(),
                core::slice::from_ref(result),
                "{tier:?} {name}"
            );
        }
    }
}
