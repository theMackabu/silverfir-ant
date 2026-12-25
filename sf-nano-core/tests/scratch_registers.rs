//! Ops that need registers of their own while locals fill all the others.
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

fn run(tier: Tier, wasm: &[u8], args: &[i32]) -> Vec<Value> {
    let engine = Engine::new(Config::new().tier(tier)).expect("engine");
    let mut instance = Instance::new(&engine, wasm, &[]).expect("instance");
    let args = args.iter().copied().map(Value::I32).collect::<Vec<_>>();
    instance.invoke("run", &args).expect("run")
}

fn check(op: &str) {
    for locals in 0..16 {
        let wasm = module(op, locals);
        assert_eq!(
            run(Tier::Jit, &wasm, &[8]),
            run(Tier::Interp, &wasm, &[8]),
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

#[test]
fn memory_and_table_helpers() {
    check("(memory.copy (i32.const 64) (local.get $i) (i32.add (local.get $i) (i32.const 40)))");
    check("(memory.fill (i32.const 64) (local.get $i) (i32.add (local.get $i) (i32.const 40)))");
    check("(local.set $sum (i32.add (local.get $sum) (memory.grow (i32.const 1))))");
    check("(local.set $sum (i32.add (local.get $sum) (table.grow $table (ref.null func) (i32.const 1))))");
}

#[test]
fn borrowing_leaves_the_operands_alone() {
    // Parameters that are still in the registers they arrived in fill what the
    // locals leave. A register borrowed now must not be an operand's.
    for op in [
        "(global.set $ref (ref.func $leaf))",
        "(global.set $size (memory.size))",
        "(table.set $table (i32.add (local.get $l0) (i32.const 3)) (ref.func $leaf))",
        "(i32.store $far (i32.add (local.get $l0) (i32.const 4)) (memory.size))",
    ] {
        for locals in 1..10 {
            let each = |f: &dyn Fn(usize) -> String| (0..locals).map(f).collect::<String>();
            let declare = each(&|n| format!("(local $l{n} i32) "));
            let update = each(&|n| {
                format!("(local.set $l{n} (i32.add (local.get $l{n}) (i32.const {n})))\n")
            });
            let total = each(&|n| format!("(i32.add (local.get $l{n}))\n"));
            let wasm = wat::parse_str(format!(
                r#"(module
                    (memory 3)
                    (memory $far 1)
                    (table $table 9 funcref)
                    (global $ref (mut funcref) (ref.null func))
                    (global $size (mut i32) (i32.const 0))
                    (elem declare func $leaf)
                    (func $leaf)
                    (func $seven (result i32) (i32.const 7))
                    (func (export "run") (param $a i32) (param $b i32) (param $c i32) (param $i i32)
                        (result i32) {declare} (local $n i32)
                        {op}
                        (loop $again
                            {update}
                            (br_if $again (i32.lt_u
                                (local.tee $n (i32.add (local.get $n) (i32.const 1)))
                                (i32.const 5))))
                        (i32.mul (call $seven) (local.get $a))
                        (i32.add (i32.mul (local.get $b) (local.get $c)))
                        (i32.add (local.get $i))
                        {total}
                        (i32.add (global.get $size))
                        (i32.add (i32.load $far (i32.const 4)))
                        (i32.add (ref.is_null (global.get $ref)))
                        (i32.add (ref.is_null (table.get $table (i32.const 3))))))"#
            ))
            .expect("valid module");
            assert_eq!(
                run(Tier::Jit, &wasm, &[100, 7, 30, 4]),
                run(Tier::Interp, &wasm, &[100, 7, 30, 4]),
                "{locals} locals after {op}"
            );
        }
    }
}

/// Floats and vectors stay in registers around ops that call a helper, too.
#[test]
fn helpers_leave_float_and_vector_locals_alone() {
    // `total` folds one local into an i64. The interpreter has no vectors and
    // adds up i64 locals in their place.
    let module = |ty: &str, locals: usize, op: &str| {
        let (add, value, bits) = match ty {
            "f64" => ("f64.add", "f64.convert_i32_u", "i64.reinterpret_f64"),
            "f32" => (
                "f32.add",
                "f32.convert_i32_u",
                "i64.extend_i32_u (i32.reinterpret_f32",
            ),
            "i64" => ("i64.add", "i64.extend_i32_u", "i64.add (i64.const 0)"),
            "v128" => (
                "i64x2.add",
                "i64x2.splat (i64.extend_i32_u",
                "i64x2.extract_lane 1",
            ),
            _ => unreachable!("not a type of this test: {ty}"),
        };
        let value = format!(
            "({value} (local.get $i)){}",
            if ty == "v128" { ")" } else { "" }
        );
        let close = if ty == "f32" { ")" } else { "" };
        let mut declare = String::new();
        let mut update = String::new();
        let mut total = String::new();
        for n in 0..locals {
            declare += &format!("(local $l{n} {ty}) ");
            update +=
                &format!("(local.set $l{n} ({add} ({add} {value} (local.get $l{n})) {value}))\n");
            total +=
                &format!("(i64.mul (i64.const 31)) (i64.add ({bits} (local.get $l{n}){close}))\n");
        }
        wat::parse_str(format!(
            r#"(module
                (memory 1)
                (table $table 9 funcref)
                (elem declare func $leaf)
                (func $leaf)
                (func (export "run") (param $i i32) (result i64) {declare}
                    (loop $again
                        {update}
                        {op}
                        (br_if $again (local.tee $i (i32.sub (local.get $i) (i32.const 1)))))
                    (i64.const 1)
                    {total}))"#
        ))
        .expect("valid module")
    };
    for op in [
        "(memory.copy (i32.const 64) (i32.const 512) (i32.add (local.get $i) (i32.const 40)))",
        "(memory.fill (i32.const 64) (i32.const 1) (i32.add (local.get $i) (i32.const 40)))",
        "(drop (memory.grow (i32.const 1)))",
        "(drop (table.grow $table (ref.null func) (i32.const 1)))",
        "(table.set $table (i32.const 1) (ref.func $leaf))",
    ] {
        for ty in ["f64", "f32", "v128"] {
            if ty == "v128" && !cfg!(sf_has_simd) {
                continue;
            }
            let reference = if ty == "v128" { "i64" } else { ty };
            for locals in (1..34).step_by(4) {
                assert_eq!(
                    run(Tier::Jit, &module(ty, locals, op), &[8]),
                    run(Tier::Interp, &module(reference, locals, op), &[8]),
                    "{locals} {ty} locals around {op}"
                );
            }
        }
    }
}
