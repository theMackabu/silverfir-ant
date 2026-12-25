//! Branches, loops and `if`s may carry more values than there are registers.
//! Each function returns the values it carried, so that a lost or misplaced
//! one shows.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// `below` values lie under the carried ones and are dropped by the branch.
/// `$x` selects the way through and `$l0`.. are locals that want registers.
fn module(shape: &str, types: &[&str], below: usize) -> String {
    let all = types.join(" ");
    let result = format!("(result {all})");
    let push = |from: usize| -> String {
        let push = |(i, ty): (usize, &&str)| format!("({ty}.const {}) ", from + i);
        types.iter().enumerate().map(push).collect()
    };
    let under: String = (0..below)
        .map(|i| format!("(i64.const {}) ", 900 + i))
        .collect();
    let locals: String = (0..12).map(|i| format!("(local $l{i} i32) ")).collect();
    let set: String = (0..12)
        .map(|i| format!("(local.set $l{i} (i32.add (local.get $x) (i32.const {i}))) "))
        .collect();
    let sum = (0..12).fold("(i32.const 0)".into(), |sum: String, i| {
        format!("(i32.add {sum} (local.get $l{i}))")
    });
    let (one, two) = (push(1), push(101));
    // Drops the values that a branch not taken leaves, and pushes others.
    let other = format!("{} {two}", "(drop) ".repeat(types.len() + below));
    let body = match shape {
        "br" => format!("(block $o {result} {under} {one} (br $o))"),
        "br_if" => format!("(block $o {result} {under} {one} (br_if $o (local.get $x)) {other})"),
        "br_table" => format!(
            "(block $o {result} {under} (block $i {result} (i32.const 7) {one}
                (br_table $o $i $o (local.get $x))) {other})"
        ),
        "loop" => format!(
            "{one} (loop $l (param {all}) {result}
                (local.set $n (i32.add (local.get $n) (i32.const 1)))
                (br_if $l (i32.lt_s (local.get $n) (local.get $x))))"
        ),
        "loop restarted" => format!(
            "{one} (loop $l (param {all}) {result}
                (local.set $n (i32.add (local.get $n) (i32.const 1)))
                (if (i32.lt_s (local.get $n) (local.get $x)) (then {under} {two} (br $l))))"
        ),
        "if" => format!("(if {result} (local.get $x) (then {one}) (else {two}))"),
        "if param" => {
            format!("{one} (if (param {all}) {result} (local.get $x) (then) (else {other}))")
        }
        "return" => format!("{under} {one} (br_if 0 (local.get $x)) {other}"),
        "throw" => format!(
            "(block $o {result} {under} (try_table {result} (catch $t $o) {one} (throw $t)) (return))"
        ),
        _ => unreachable!(),
    };
    let other = if shape == "if param" && below > 0 {
        // Nothing lies below there.
        return module(shape, types, 0);
    } else {
        body
    };
    format!(
        "(module (tag $t (param {all})) (global $g (mut i32) (i32.const 0))
            (func (export \"locals\") (result i32) (global.get $g))
            (func (export \"f\") (param $x i32) {result} (local $n i32) {locals}
                {set} {other} (global.set $g {sum})))"
    )
}

#[test]
fn branches_carry_more_values_than_registers() {
    let shapes = [
        "br",
        "br_if",
        "br_table",
        "loop",
        "loop restarted",
        "if",
        "if param",
        "return",
        "throw",
    ];
    for types in [&["i32", "i64"][..], &["f64"], &["i64", "f32", "i32", "f64"]] {
        for shape in shapes {
            for count in [8, 9, 10, 11, 13, 14, 15, 17, 30] {
                for below in [0, 1, 3, 20] {
                    let types: Vec<&str> = types.iter().copied().cycle().take(count).collect();
                    check(shape, &types, below);
                }
            }
        }
    }
}

fn check(shape: &str, types: &[&str], below: usize) {
    let wasm = wat::parse_str(module(shape, types, below)).unwrap();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let name = format!("{tier:?} {shape}, {} values, {below} below", types.len());
        let mut instance =
            Instance::new(&engine, &wasm, &[]).unwrap_or_else(|err| panic!("{name}: {err:?}"));
        for x in [0, 1, 3] {
            let first = match (shape, x) {
                ("br_if" | "br_table" | "if" | "if param" | "return", 0) => 101,
                ("loop restarted", 2..) => 101,
                _ => 1,
            };
            // Entry 0 of the table is the outer block.
            let first = match (shape, x) {
                ("br_table", 1) => 101,
                ("br_table", _) => 1,
                _ => first,
            };
            let expected: Vec<Value> = (first..)
                .zip(types)
                .map(|(value, ty)| match *ty {
                    "i32" => Value::I32(value),
                    "i64" => Value::I64(value as i64),
                    "f32" => Value::F32(value as f32),
                    _ => Value::F64(value as f64),
                })
                .collect();
            let result = instance.invoke("f", &[Value::I32(x)]);
            let result = result.unwrap_or_else(|err| panic!("{name}, x {x}: {err:?}"));
            assert_eq!(result[..], expected[..], "{name}, x {x}");
            if shape != "return" || x == 0 {
                let locals = instance.invoke("locals", &[]).unwrap();
                assert_eq!(locals[..], [Value::I32(12 * x + 66)], "{name}, x {x}");
            }
        }
    }
}
