//! A function whose body starts with a loop sets itself up once, not once per
//! iteration.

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
fn locals_are_zeroed_once() {
    check("", "(local $i i32) (local $sum i32)", 1, ITERATIONS, &[]);
}

#[test]
fn parameters_and_locals_together() {
    check("(param $i i32)", "(local $sum i32)", -1, 0, &[ITERATIONS]);
}
