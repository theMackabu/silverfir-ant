//! Parameters that stay in the registers they arrived in across
//! `memory.copy`, `memory.fill` and ops that call a helper of the runtime.
#![cfg(sf_jit)]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const OPS: [&str; 9] = [
    "(memory.copy (i32.const 64) (i32.const 512) (i32.const 10))",
    "(memory.copy (i32.const 64) (i32.const 512) (global.get $length))",
    "(memory.fill (i32.const 64) (i32.const 1) (i32.const 10))",
    "(memory.fill (i32.const 64) (i32.const 1) (global.get $length))",
    "(memory.init $bytes (i32.const 64) (i32.const 0) (i32.const 3))",
    "(drop (memory.grow (i32.const 1)))",
    "(drop (table.grow $table (ref.null func) (i32.const 1)))",
    "(table.fill $table (i32.const 0) (ref.null func) (i32.const 2))",
    "(drop (ref.is_null (ref.func $leaf)))",
];

/// Call a function that runs `op` and then folds its parameters into an i64.
fn fold(types: &[&str], op: &str) -> Vec<Value> {
    let mut params = String::new();
    let mut args = String::new();
    let mut total = String::new();
    for (n, ty) in types.iter().enumerate() {
        params += &format!("(param {ty}) ");
        let arg = (n as i64 + 1) * 0x0123_4567_89ab;
        args += &match *ty {
            "v128" => format!("(v128.const i64x2 {arg} {}) ", -arg),
            "i32" => format!("(i32.const {}) ", arg as i32),
            _ => format!("({ty}.const {arg}) "),
        };
        let get = format!("(local.get {n})");
        let bits = match *ty {
            "v128" => {
                format!("(i64.xor (i64x2.extract_lane 0 {get}) (i64x2.extract_lane 1 {get}))")
            }
            "f64" => format!("(i64.reinterpret_f64 {get})"),
            "f32" => format!("(i64.extend_i32_u (i32.reinterpret_f32 {get}))"),
            "i32" => format!("(i64.extend_i32_u {get})"),
            _ => get,
        };
        total += &format!("(i64.mul (i64.const 31)) (i64.add {bits})\n");
    }
    let wasm = wat::parse_str(format!(
        r#"(module
            (memory 1)
            (table $table 9 funcref)
            (global $length (mut i32) (i32.const 700))
            (data $bytes "abc")
            (elem declare func $leaf)
            (func $leaf)
            (func $fold {params} (result i64)
                {op}
                (i64.const 1)
                {total})
            (func (export "run") (result i64) (call $fold {args})))"#
    ))
    .unwrap();
    let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    instance.invoke("run", &[]).unwrap()
}

#[test]
fn parameters_keep_their_values() {
    let mut mixes = vec![
        vec!["i32"],
        vec!["i64"],
        vec!["f32"],
        vec!["f64"],
        vec!["i64", "f64"],
        vec!["f32", "i32", "f64"],
    ];
    if cfg!(sf_has_simd) {
        mixes.push(vec!["v128"]);
        mixes.push(vec!["v128", "i32", "f64"]);
    }
    for mix in mixes {
        for count in 1..=12 {
            let types: Vec<&str> = mix.iter().copied().cycle().take(count).collect();
            let expected = fold(&types, "");
            for op in OPS {
                assert_eq!(fold(&types, op), expected, "{types:?} around {op}");
            }
        }
    }
}

/// Two bulk ops in a row that share a parameter. The second may skip a range
/// check only for the range the first one checked.
#[test]
fn a_bulk_op_checks_its_own_ranges_after_another_one() {
    const SIZE: i64 = 65536;
    for ty in ["i32", "i64"] {
        let run = |first: &str, second: &str, p: i64, n: i64, s: i64| {
            let memory = if ty == "i64" { "i64 1" } else { "1" };
            let wasm = wat::parse_str(format!(
                r#"(module
                    (memory {memory})
                    (data ({ty}.const 1000) "abcdefgh")
                    (func (export "run") (param $p {ty}) (param $n {ty}) (param $s {ty})
                        {first} {second})
                    (func (export "read") (param $at {ty}) (result i32)
                        (i32.load8_u (local.get $at))))"#
            ))
            .unwrap();
            let value = |x: i64| match ty {
                "i64" => Value::I64(x),
                _ => Value::I32(x as i32),
            };
            let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
            let done = instance.invoke("run", &[value(p), value(n), value(s)]);
            let bytes: Vec<Value> = [p, p + n - 1]
                .into_iter()
                .map(|at| instance.invoke("read", &[value(at)]).unwrap()[0].clone())
                .collect();
            (done.is_ok(), bytes)
        };
        let fill = "(memory.fill (local.get $p) (i32.const 7) (local.get $n))";
        let copy_to_p = "(memory.copy (local.get $p) (local.get $s) (local.get $n))";
        let copy_from_p = "(memory.copy (local.get $s) (local.get $p) (local.get $n))";
        let fill_s = "(memory.fill (local.get $s) (i32.const 9) (local.get $n))";
        let sevens = vec![Value::I32(7), Value::I32(7)];
        let letters = vec![Value::I32(i32::from(b'a')), Value::I32(i32::from(b'h'))];
        assert_eq!(run(fill, copy_to_p, 64, 8, 1000), (true, letters), "{ty}");
        assert_eq!(
            run(fill, copy_from_p, 64, 8, SIZE - 8),
            (true, sevens.clone()),
            "{ty}"
        );
        assert_eq!(
            run(fill, fill_s, 64, 8, SIZE - 8),
            (true, sevens.clone()),
            "{ty}"
        );
        for second in [copy_to_p, copy_from_p, fill_s] {
            for s in [SIZE - 7, SIZE, -1, -8] {
                let result = run(fill, second, 64, 8, s);
                assert_eq!(result, (false, sevens.clone()), "{ty} {second} at {s}");
            }
        }
    }
}
