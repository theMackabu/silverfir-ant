//! Locals in registers around ops that call a helper of the runtime.
#![cfg(all(sf_jit, sf_interp))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// A loop that uses `locals` counters in every iteration, so as many of them as
/// fit stay in registers, around `op`.
fn module(op: &str, locals: usize) -> Vec<u8> {
    let each = |f: &dyn Fn(usize) -> String| (0..locals).map(f).collect::<String>();
    let declare = each(&|n| format!("(local $l{n} i32) "));
    let update = each(&|n| {
        format!(
            "(local.set $l{n} (i32.add (local.get $l{n}) (i32.xor (local.get $i) (i32.const {}))))\n",
            n + 1
        )
    });
    let total = each(&|n| format!("(i32.add (local.get $l{n}))\n"));
    wat::parse_str(format!(
        r#"(module
            (memory 1)
            (func (export "run") (param $i i32) (result i32) (local $sum i32) {declare}
                (loop $again
                    {update}
                    {op}
                    (br_if $again (local.tee $i (i32.sub (local.get $i) (i32.const 1)))))
                (local.get $sum)
                {total}))"#
    ))
    .expect("valid module")
}

fn run(tier: Tier, wasm: &[u8]) -> Vec<Value> {
    let engine = Engine::new(Config::new().tier(tier)).expect("engine");
    let mut instance = Instance::new(&engine, wasm, &[]).expect("instance");
    instance.invoke("run", &[Value::I32(8)]).expect("run")
}

#[test]
fn locals_keep_their_values() {
    for op in [
        "(memory.copy (i32.const 64) (local.get $i) (i32.add (local.get $i) (i32.const 40)))",
        "(memory.fill (i32.const 64) (local.get $i) (i32.add (local.get $i) (i32.const 40)))",
        "(local.set $sum (i32.add (local.get $sum) (memory.grow (i32.const 1))))",
    ] {
        for locals in 0..24 {
            let wasm = module(op, locals);
            assert_eq!(
                run(Tier::Jit, &wasm),
                run(Tier::Interp, &wasm),
                "{locals} locals around {op}"
            );
        }
    }
}
