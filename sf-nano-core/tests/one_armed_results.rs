//! An `if` with a result whose arm leaves the function has one value left, and
//! the code behind it joins the arm that stays. Everything that can use such a
//! value has to use the one of that arm.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// What can take an i32 `$v`, and leaves an i32.
const CONSUMERS: &[&str] = &[
    "$v",
    "(i32.add $v (i32.const 1))",
    "(call $twice $v)",
    "(call $far $v)",
    "(call $pair (i32.const 7) $v)",
    "(call $pair $v (i32.const 7))",
    "(call $pair $v $v)",
    "(call $imported $v)",
    "(call_indirect (type $o) $v (i32.const 0))",
    "(call_indirect (type $two) (i32.const 7) $v (i32.const 1))",
    "(call_indirect (type $two) $v $v (i32.const 1))",
    "(call_indirect (type $o) (i32.const 30) (i32.and $v (i32.const 0)))",
    "(call_indirect (type $o) (i32.const 30) (i32.sub $v (i32.const 5)))",
    "(call_ref $o $v (ref.func $far))",
    "(return_call $far $v)",
    "(return_call_indirect (type $o) $v (i32.const 0))",
    "(return_call_ref $o $v (ref.func $far))",
    "(select $v (i32.const 8) (local.get 0))",
    "(select (i32.const 8) (i32.const 9) $v)",
    "(i32.store (i32.const 0) $v) (i32.load (i32.const 0))",
    "(i32.store $v (i32.const 3)) (i32.load (i32.const 5))",
    "(global.set $g $v) (global.get $g)",
    "(local.set 1 $v) (call $nothing) (local.get 1)",
    "(memory.fill (i32.const 0) $v (i32.const 4)) (i32.load (i32.const 0))",
    "(memory.fill (i32.const 0) (i32.const 1) $v) (i32.load (i32.const 4))",
    "(block $a (block $b (block $c (br_table $a $b $c $v)) (return (i32.const 1)))
       (return (i32.const 2))) (i32.const 3)",
    "(block $a (result i32) (br_if $a (i32.const 4) $v) (drop) (i32.const 6))",
    "(if (result i32) $v (then (i32.const 10)) (else (i32.const 20)))",
    "(loop (result i32) (call $far $v))",
    "(i32.wrap_i64 (call_indirect (type $wide) (i64.extend_i32_u $v) (i32.const 3)))",
    "(i32.trunc_f64_s (call_indirect (type $float) (f64.convert_i32_u $v) (i32.const 4)))",
];

/// Ways to make `$v`: the value 5 if parameter 0 is 0, and else the function
/// returns 9, traps, or goes on with 5 as well.
const PRODUCERS: &[&str] = &[
    "(if (result i32) (local.get 0) (then (return (i32.const 9))) (else (i32.const 5)))",
    "(if (result i32) (i32.eqz (local.get 0)) (then (i32.const 5)) (else (return (i32.const 9))))",
    "(if (result i32) (local.get 0) (then (unreachable)) (else (i32.const 5)))",
    "(if (result i32) (local.get 0) (then (return (i32.const 9))) (else (call $far (i32.const 5))))",
    "(if (result i32) (local.get 0) (then (i32.const 5)) (else (i32.const 5)))",
    "(block $x (result i32) (if (local.get 0) (then (return (i32.const 9)))) (br $x (i32.const 5)))",
    "(block $x (result i32) (br $x (i32.const 5)))",
    // Both arms leave, so nothing behind this runs.
    "(if (result i32) (local.get 0) (then (return (i32.const 9))) (else (return (i32.const 5))))",
];

fn run(tier: Tier, wasm: &[u8], argument: i32) -> Result<Vec<Value>, String> {
    let engine = Engine::new(Config::new().tier(tier)).unwrap();
    let imported = sf_nano_core::Import::func("", "f", |_, arguments, results| {
        results[0] = arguments[0];
        Ok(())
    });
    let mut instance = Instance::new(&engine, wasm, &[imported])
        .unwrap_or_else(|error| panic!("{tier:?} refuses: {error:?}"));
    instance
        .invoke("run", &[Value::I32(argument)])
        .map(|values| values.to_vec())
        .map_err(|error| format!("{error:?}"))
}

#[test]
fn every_consumer_gets_the_value_of_the_arm_that_stays() {
    for producer in PRODUCERS {
        for consumer in CONSUMERS {
            let body = consumer.replace("$v", producer);
            let wat = format!(
                r#"(module
                    (type $o (func (param i32) (result i32)))
                    (type $two (func (param i32 i32) (result i32)))
                    (type $wide (func (param i64) (result i64)))
                    (type $float (func (param f64) (result f64)))
                    (import "" "f" (func $imported (type $o)))
                    (memory 1) (global $g (mut i32) (i32.const 0))
                    (table funcref (elem $far $pair $far $far64 $farf))
                    (func $nothing)
                    (func $twice (type $o) (i32.mul (local.get 0) (i32.const 2)))
                    ;; calls itself, so that nobody puts it in line
                    (func $far (type $o)
                      (if (result i32) (i32.gt_u (local.get 0) (i32.const 100))
                        (then (call $far (i32.sub (local.get 0) (i32.const 100))))
                        (else (i32.add (local.get 0) (i32.const 1)))))
                    (func $pair (type $two)
                      (call $nothing)
                      (i32.add (i32.mul (local.get 0) (i32.const 10)) (call $far (local.get 1))))
                    (func $far64 (type $wide) (i64.add (local.get 0) (i64.const 1)))
                    (func $farf (type $float) (f64.add (local.get 0) (f64.const 1)))
                    (func (export "run") (param i32) (result i32) (local i32) {body}))"#
            );
            let wasm = wat::parse_str(&wat).unwrap_or_else(|error| panic!("{error}"));
            for argument in [0, 1] {
                let results: Vec<_> = Tier::ALL
                    .iter()
                    .map(|&tier| {
                        let result = run(tier, &wasm, argument);
                        // A trap has its own words in each engine.
                        result.map_err(|error| error.contains("Trap"))
                    })
                    .collect();
                assert!(
                    results.windows(2).all(|pair| pair[0] == pair[1]),
                    "{results:?} for {argument}, {body}"
                );
            }
        }
    }
}
