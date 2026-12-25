//! Lane-wise vector operations against their scalar definitions.
#![cfg(all(sf_jit, any(target_arch = "x86_64", target_arch = "aarch64")))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const F64S: [f64; 9] = [
    0.0,
    -0.0,
    1.5,
    -1.5,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE / 4.0,
    f64::from_bits(0x7ff8_0000_0000_0001),
    f64::from_bits(0xfff0_0000_0000_0123),
];

/// `pmin` and `pmax` return one of their inputs unchanged, and the first when
/// neither is smaller. That includes zeros of either sign and NaN bits. The
/// result goes to the register of either input or to a third one.
#[test]
fn pseudo_minimum_and_maximum_pick_whole_lanes() {
    let ops: [(&str, fn(f64, f64) -> f64); 2] = [
        ("pmin", |a, b| if b < a { b } else { a }),
        ("pmax", |a, b| if a < b { b } else { a }),
    ];
    for (op, model) in ops {
        for keep in [
            "",
            "(local.get $a)",
            "(local.get $b)",
            "(local.get $a) (local.get $b)",
        ] {
            // Using an input again afterwards stops the result from taking its register.
            let kept = keep.matches("get").count();
            let sink = "(global.set $sink)".repeat(kept);
            let wasm = wat::parse_str(format!(
                r#"(module (global $sink (mut v128) (v128.const i64x2 0 0))
                (func (export "f64") (param i64 i64) (result i64) (local $a v128) (local $b v128) (local $r v128)
                    (local.set $a (i64x2.splat (local.get 0))) (local.set $b (i64x2.splat (local.get 1)))
                    (local.set $r (f64x2.{op} (local.get $a) (local.get $b)))
                    {keep} {sink} (i64x2.extract_lane 1 (local.get $r)))
                (func (export "f32") (param i32 i32) (result i32) (local $a v128) (local $b v128) (local $r v128)
                    (local.set $a (i32x4.splat (local.get 0))) (local.set $b (i32x4.splat (local.get 1)))
                    (local.set $r (f32x4.{op} (local.get $a) (local.get $b)))
                    {keep} {sink} (i32x4.extract_lane 3 (local.get $r))))"#
            ))
            .unwrap();
            let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
            for a in F64S {
                for b in F64S {
                    let args = [a, b].map(|x| Value::I64(x.to_bits() as i64));
                    let want = Value::I64(model(a, b).to_bits() as i64);
                    let got = instance.invoke("f64", &args).unwrap();
                    assert_eq!(got, [want], "f64x2.{op}({a:?}, {b:?}) keeping {keep:?}");

                    let (a, b) = (a as f32, b as f32);
                    let args = [a, b].map(|x| Value::I32(x.to_bits() as i32));
                    let want = if op == "pmin" {
                        if b < a {
                            b
                        } else {
                            a
                        }
                    } else if a < b {
                        b
                    } else {
                        a
                    };
                    let got = instance.invoke("f32", &args).unwrap();
                    let want = [Value::I32(want.to_bits() as i32)];
                    assert_eq!(got, want, "f32x4.{op}({a:?}, {b:?}) keeping {keep:?}");
                }
            }
        }
    }
}
