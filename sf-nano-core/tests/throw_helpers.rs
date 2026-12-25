//! A function that does nothing but throw may be compiled into its callers.
//! What it throws must not change.

use sf_nano_core::{Config, Engine, Import, Module, RuntimeWorld, Tier, Value};

/// Calls `run` of `modules`' last one, which may import from the others as
/// "m0", "m1" and so on.
fn run(tier: Tier, modules: &[&str]) -> Vec<Value> {
    let engine = Engine::new(Config::new().tier(tier)).unwrap();
    let mut world = RuntimeWorld::new();
    let mut imports = Vec::new();
    let mut last = None;
    for (index, source) in modules.iter().enumerate() {
        let wasm = wat::parse_str(source).unwrap_or_else(|error| panic!("{error}\n{source}"));
        let module = Module::new("m", &wasm).unwrap();
        let id = world.instantiate(&engine, module, &imports).unwrap();
        let exports = world.instance(id).unwrap().exports().unwrap();
        let name = format!("m{index}");
        imports.extend(
            exports
                .into_iter()
                .map(|(export, value)| Import::new(&name, &export, value)),
        );
        last = Some(id);
    }
    world.invoke(last.unwrap(), "run", &[]).unwrap()
}

/// `helper` has the locals `$a` and `$b`, which are 7 and 9.
fn check(payload: &str, helper: &str, expected: &[i32]) {
    let expected: Vec<_> = expected.iter().copied().map(Value::I32).collect();
    let results = "i32 ".repeat(expected.len());
    let throw = format!("(func $throw {{}} (param $a i32) (param $b i32) {helper} throw $e)");
    let caller = |clause: &str, drop: &str, reference: &str| {
        format!(
            r#"(func (export "run") (result {results})
            (block $h (result {results} {reference})
                (try_table ({clause} $e $h) (call $throw (i32.const 7) (i32.const 9)))
                unreachable)
            {drop})"#
        )
    };
    for &tier in Tier::ALL {
        for run_code in [
            caller("catch", "", ""),
            caller("catch_ref", "drop", "exnref"),
        ] {
            let throw = |export: &str| throw.replace("{}", export);
            let alone = format!(
                "(module (tag $e (param {payload})) {} {run_code})",
                throw("")
            );
            assert_eq!(run(tier, &[&alone]), expected, "{tier:?}\n{alone}");
            let thrower = format!(
                r#"(module (tag $e (export "e") (param {payload})) {})"#,
                throw(r#"(export "throw")"#)
            );
            let catcher = format!(
                r#"(module (import "m0" "e" (tag $e (param {payload})))
                (import "m0" "throw" (func $throw (param i32 i32))) {run_code})"#
            );
            let results = run(tier, &[&thrower, &catcher]);
            assert_eq!(results, expected, "{tier:?}\n{thrower}\n{catcher}");
        }
    }
}

#[test]
fn the_payload_has_the_order_of_the_helper() {
    check("i32 i32", "local.get $a local.get $b", &[7, 9]);
    check("i32 i32", "local.get $b local.get $a", &[9, 7]);
    check(
        "i32 i32 i32",
        "local.get $a local.get $b i32.const 42",
        &[7, 9, 42],
    );
    check(
        "i32 i32 i32",
        "i32.const 42 local.get $a local.get $b",
        &[42, 7, 9],
    );
    check(
        "i32 i32 i32",
        "local.get $a i32.const 42 local.get $b",
        &[7, 42, 9],
    );
}

#[test]
fn the_helper_need_not_throw_all_its_parameters() {
    check("i32", "local.get $a", &[7]);
    check("i32", "local.get $b", &[9]);
    check("i32", "i32.const 42", &[42]);
    check("i32 i32", "local.get $a i32.const 42", &[7, 42]);
    check("i32 i32", "local.get $a local.get $a", &[7, 7]);
}

/// Function 0 of the module that throws is another one than that of the module
/// that catches.
#[test]
fn a_function_in_the_payload_belongs_to_the_module_of_the_helper() {
    const THROWER: &str = r#"(module
        (type $f (func (result i32)))
        (tag $e (export "e") (param funcref))
        (func $mine (type $f) (i32.const 1))
        (elem declare func $mine)
        (func (export "throw") (throw $e (ref.func $mine))))"#;
    const CATCHER: &str = r#"(module
        (type $f (func (result i32)))
        (import "m0" "throw" (func $throw))
        (import "m0" "e" (tag $e (param funcref)))
        (table 1 funcref)
        (func (type $f) (i32.const 2))
        (func (export "run") (result i32)
            (table.set (i32.const 0)
                (block $h (result funcref)
                    (try_table (catch $e $h) (call $throw)) unreachable))
            (call_indirect (type $f) (i32.const 0))))"#;
    for &tier in Tier::ALL {
        assert_eq!(run(tier, &[THROWER, CATCHER]), [Value::I32(1)], "{tier:?}");
    }
}
