//! Blocks in code that is never reached. Their parameters need not be on the
//! stack, and they must not touch the values of the blocks around them, which
//! the live code behind still uses.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// Dead blocks of all kinds with `params` parameters and `results` results.
fn blocks(params: usize, results: usize) -> Vec<String> {
    let signature = format!(
        "(param {}) (result {})",
        "i32 ".repeat(params),
        "i64 ".repeat(results)
    );
    let body = "drop ".repeat(params) + &"(i64.const 1) ".repeat(results);
    let behind = "drop ".repeat(results);
    [
        format!("(block {signature} {body})"),
        format!("(loop {signature} {body})"),
        format!("(if {signature} (then {body}) (else {body}))"),
        format!("(if {signature} (then (return (i32.const 1))) (else {body}))"),
        format!("(if {signature} (then {body}) (else (unreachable)))"),
        format!("(try_table {signature} {body})"),
        format!("(block {signature} (unreachable) {body})"),
        format!("(block {signature} (unreachable) (block {signature} {body}))"),
    ]
    .into_iter()
    .chain((params == 0 && results == 0).then(|| "(if (then (return (i32.const 1))))".into()))
    .map(|block| format!("{block} {behind}"))
    .collect()
}

#[test]
fn values_below_a_dead_block_survive() {
    // What the live code behind does with the 7.5, 5 and 2.5 on the stack.
    let uses = [
        "",
        "(call $nothing)",
        "(block $h (try_table (catch $t $h) (call $nothing)))",
        "(block $h (try_table (catch $t $h) (throw $t)))",
        "(loop $l (br_if $l (local.tee 0 (i32.sub (local.get 0) (i32.const 1)))))",
        "(f64.const 2) f64.mul (f64.const 0.5) f64.mul",
    ];
    for dead in [
        "(unreachable)",
        "(br 0)",
        "(return (i32.const 3))",
        "(br_table 0 0 (i32.const 1))",
    ] {
        for (params, results) in [(0, 0), (1, 0), (3, 0), (0, 2), (2, 1), (5, 3)] {
            for block in blocks(params, results) {
                for live in uses {
                    let wat = format!(
                        r#"(module (tag $t) (func $nothing)
                            (func (export "run") (param i32) (result i32)
                              (f64.const 7.5) (i64.const 5) (f64.const 2.5)
                              (block (br_if 0 (local.get 0)) {dead} {block})
                              {live}
                              i32.trunc_f64_s (i32.const 100) i32.mul
                              (local.set 0) i32.wrap_i64 (local.get 0) i32.add
                              (local.set 0) i32.trunc_f64_s (local.get 0) i32.add))"#
                    );
                    let wasm = wat::parse_str(&wat).unwrap_or_else(|error| panic!("{error}"));
                    for tier in Tier::ALL.iter().copied() {
                        let engine = Engine::new(Config::new().tier(tier)).unwrap();
                        let result = Instance::new(&engine, &wasm, &[])
                            .and_then(|mut instance| instance.invoke("run", &[Value::I32(3)]));
                        // 2 * 100 + 5 + 7
                        let values = result.unwrap_or_else(|error| {
                            panic!("{tier:?} {dead} {block} {live}: {error:?}")
                        });
                        assert_eq!(values[0], Value::I32(212), "{tier:?} {dead} {block} {live}");
                    }
                }
            }
        }
    }
}
