//! Ops that need registers of their own while locals fill all the others.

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
            (memory $far 1)
            (data (memory $far) (i32.const 0) "\05\06\07\08\09\0a\0b\0c\0d\0e\0f\10")
            (table $table 9 funcref)
            (global $ref (mut funcref) (ref.null func))
            (elem declare func $leaf)
            (func $leaf)
            (func (export "run") (param $i i32) (result i32) (local $sum i32) {declare}
                (loop $again
                    {update}
                    {op}
                    (br_if $again (local.tee $i (i32.sub (local.get $i) (i32.const 1)))))
                (local.get $sum)
                {total}
                (i32.add (i32.load $far (i32.const 16)))
                (i32.add (ref.is_null (global.get $ref)))
                (i32.add (ref.is_null (table.get $table (i32.const 3)))))) "#
    ))
    .expect("valid module")
}

fn run(tier: Tier, wasm: &[u8]) -> Vec<Value> {
    let engine = Engine::new(Config::new().tier(tier)).expect("engine");
    let mut instance = Instance::new(&engine, wasm, &[]).expect("instance");
    instance.invoke("run", &[Value::I32(8)]).expect("run")
}

fn check(op: &str) {
    for locals in 0..16 {
        let wasm = module(op, locals);
        assert_eq!(
            run(Tier::Jit, &wasm),
            run(Tier::Interp, &wasm),
            "{locals} locals around {op}"
        );
    }
}

#[test]
fn second_memory_load() {
    check("(local.set $sum (i32.add (local.get $sum) (i32.load $far (local.get $i))))");
    check("(local.set $sum (i32.add (local.get $sum) (i32.trunc_f32_s (f32.load $far offset=64 (local.get $i)))))");
}

#[test]
fn second_memory_store() {
    check("(i32.store $far offset=8 (local.get $i) (local.get $sum))");
    check("(i64.store $far offset=8 (local.get $i) (i64.extend_i32_u (local.get $sum)))");
}

#[test]
fn reference_table_and_global() {
    check("(table.set $table (local.get $i) (ref.func $leaf))");
    check("(global.set $ref (ref.func $leaf))");
}
