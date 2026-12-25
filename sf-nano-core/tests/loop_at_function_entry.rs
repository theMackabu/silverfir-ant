//! A function whose body starts with a loop sets itself up once, not once per
//! iteration.
#![cfg(all(sf_jit, sf_interp))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const ITERATIONS: i32 = 5;

/// Loops `ITERATIONS` times over a body with `stacked` live values, which is
/// enough to keep locals out of registers at the loop header. A tick count in
/// memory traps soon after a loop fails to end, so a bug cannot hang the test.
fn module(params: &str, locals: &str, step: &str, done: &str, stacked: usize) -> Vec<u8> {
    let push = (0..stacked)
        .map(|n| format!("(i32.mul (local.get $i) (i32.const {}))\n", 2 * n + 3))
        .collect::<String>();
    let fold = "i32.add\n".repeat(stacked);
    wat::parse_str(format!(
        r#"(module
            (memory 1)
            (type $one (func (param i32) (result i32)))
            (table 1 funcref)
            (elem (i32.const 0) $tick)
            (func $tick (type $one)
                (i32.store (i32.const 0) (i32.add (i32.load (i32.const 0)) (i32.const 1)))
                (if (i32.gt_u (i32.load (i32.const 0)) (i32.const 100)) (then unreachable))
                (local.get 0))
            (func (export "run") {params} (result i32) {locals}
                (loop $again
                    (local.set $sum (i32.add (local.get $sum)
                        (call_indirect (type $one) (local.get $i) (i32.const 0))))
                    {push}
                    (call_indirect (type $one) (local.get $sum) (i32.const 0))
                    {fold}
                    (local.set $sum)
                    (local.set $i (i32.add (local.get $i) (i32.const {step})))
                    (br_if $again (i32.ne (local.get $i) (i32.const {done}))))
                (local.get $sum)))"#
    ))
    .expect("valid module")
}

fn run(tier: Tier, wasm: &[u8], args: &[Value]) -> Vec<Value> {
    let engine = Engine::new(Config::new().tier(tier)).expect("engine");
    let mut instance = Instance::new(&engine, wasm, &[]).expect("instance");
    instance.invoke("run", args).expect("the loop ends")
}

fn check(params: &str, locals: &str, step: i32, done: i32, args: &[i32]) {
    let args = args.iter().copied().map(Value::I32).collect::<Vec<_>>();
    for stacked in 0..12 {
        let wasm = module(
            params,
            locals,
            &step.to_string(),
            &done.to_string(),
            stacked,
        );
        assert_eq!(
            run(Tier::Jit, &wasm, &args),
            run(Tier::Interp, &wasm, &args),
            "{stacked} stacked values"
        );
    }
}

#[test]
fn parameters_are_stored_once() {
    check(
        "(param $i i32) (param $sum i32)",
        "",
        -1,
        0,
        &[ITERATIONS, 70],
    );
}

#[test]
fn parameters_make_way_for_the_locals_of_a_loop() {
    // The parameters are read only after the call, so they are still in the
    // registers they arrived in when the locals are loaded for the loop.
    for locals in 0..12 {
        let each = |f: &dyn Fn(usize) -> String| (0..locals).map(f).collect::<String>();
        let declare = each(&|n| format!("(local $l{n} i32) "));
        let store = each(&|n| {
            format!(
                "(i32.store offset={} (i32.const 0) (local.get $l{n}))\n",
                4 * n
            )
        });
        let total = (1..8)
            .map(|n| format!("(i32.add (i32.mul (i32.const 3)) (local.get {n}))\n"))
            .collect::<String>();
        let wasm = wat::parse_str(format!(
            r#"(module
                (memory 1)
                (func $seven (result i32) (i32.const 7))
                (func (export "run") (param i32 i32 i32 i32 i32 i32 i32 i32) (result i32)
                    (local $i i32) (local $j i32) {declare}
                    (block $done
                        (loop $outer
                            (br_if $done (i32.ge_s (local.get $i) (i32.const 8)))
                            (local.set $j (i32.const 0))
                            (block $next
                                (loop $inner
                                    (br_if $next (i32.ge_s (local.get $j) (i32.const 8)))
                                    {store}
                                    (local.set $j (i32.add (local.get $j) (i32.const 1)))
                                    (br $inner)))
                            (local.set $i (i32.add (local.get $i) (i32.const 4)))
                            (br $outer)))
                    (i32.mul (call $seven) (local.get 0))
                    {total}))"#
        ))
        .expect("valid module");
        let args = [1, 4, 7, 10, 13, 16, 19, 22].map(Value::I32);
        assert_eq!(
            run(Tier::Jit, &wasm, &args),
            run(Tier::Interp, &wasm, &args),
            "{locals} locals"
        );
    }
}

#[test]
fn locals_are_zeroed_once() {
    check("", "(local $i i32) (local $sum i32)", 1, ITERATIONS, &[]);
}

#[test]
fn parameters_and_locals_together() {
    check("(param $i i32)", "(local $sum i32)", -1, 0, &[ITERATIONS]);
}
