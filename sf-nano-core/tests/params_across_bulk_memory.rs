//! Parameters that stay in the registers they arrived in across
//! `memory.copy` and `memory.fill`.
#![cfg(all(sf_jit, sf_interp))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const ARGS: [i64; 12] = [
    0x1_2345_6789,
    -2,
    3 << 40,
    -4,
    5 << 50,
    -6,
    7 << 33,
    -8,
    9 << 44,
    -10,
    11 << 35,
    -12,
];

#[test]
fn parameters_keep_their_values() {
    for (int, float) in [(true, false), (false, true), (true, true)] {
        for count in 1..=ARGS.len() {
            // Even parameters are floats in the mixed case.
            let ty = |n: usize| {
                if float && !(int && n % 2 == 1) {
                    "f64"
                } else {
                    "i64"
                }
            };
            let params: String = (0..count).map(|n| format!("(param {}) ", ty(n))).collect();
            let total: String = (0..count)
                .map(|n| {
                    let bits = if ty(n) == "f64" {
                        "i64.reinterpret_f64"
                    } else {
                        "i64.add (i64.const 0)"
                    };
                    format!("(i64.mul (i64.const 31)) (i64.add ({bits} (local.get {n})))\n")
                })
                .collect();
            for op in [
                "(memory.copy (i32.const 64) (i32.const 512) (i32.const 10))",
                "(memory.copy (i32.const 64) (i32.const 512) (global.get $length))",
                "(memory.fill (i32.const 64) (i32.const 1) (i32.const 10))",
                "(memory.fill (i32.const 64) (i32.const 1) (global.get $length))",
            ] {
                let wasm = wat::parse_str(format!(
                    r#"(module (memory 1) (global $length (mut i32) (i32.const 700))
                        (func (export "run") {params} (result i64)
                            {op}
                            (i64.const 1)
                            {total}))"#
                ))
                .unwrap();
                let args: Vec<Value> = (0..count)
                    .map(|n| match ty(n) {
                        "f64" => Value::F64(ARGS[n] as f64),
                        _ => Value::I64(ARGS[n]),
                    })
                    .collect();
                let run = |tier| {
                    let engine = Engine::new(Config::new().tier(tier)).unwrap();
                    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
                    instance.invoke("run", &args).unwrap()
                };
                assert_eq!(run(Tier::Jit), run(Tier::Interp), "{params}around {op}");
            }
        }
    }
}
