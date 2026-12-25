//! An embedder with a garbage collector keeps an object alive only while
//! `visit_host_refs` reports it, so every place that stores a host reference
//! between calls has to be visited, on either engine.
use sf_nano_core::value_type::{RefType, ValueType};
use sf_nano_core::{
    Config, Engine, Import, Instance, InstanceId, Limits, Module, RefValue, RuntimeWorld, Tier,
    Value,
};

fn host(label: usize) -> Value {
    Value::Ref(RefValue::externref(label), RefType::externref())
}

fn labels(instance: &Instance) -> Vec<usize> {
    let mut found = Vec::new();
    instance.visit_host_refs(|label| found.push(label));
    found.sort_unstable();
    found.dedup();
    found
}

fn instantiate(tier: Tier, wat: &str, imports: &[Import]) -> (RuntimeWorld, Instance) {
    let engine = Engine::new(Config::new().tier(tier)).unwrap();
    let module = Module::new("references", &wat::parse_str(wat).unwrap()).unwrap();
    let world = RuntimeWorld::new();
    let (_, instance) = world.instantiate_owned(&engine, module, imports).unwrap();
    (world, instance)
}

const STORES: &str = r#"(module
    (import "host" "fixed" (global $fixed externref))
    (table $own 2 4 externref)
    (table $seen (export "seen") 2 externref)
    (global $cell (mut externref) (ref.null extern))
    (global $seen_cell (export "seen_cell") (mut externref) (ref.null extern))
    (global (export "number") (mut i64) (i64.const -2))
    (table $functions 1 funcref)
    (elem (table $functions) (i32.const 0) func $clear)
    (func (export "store") (param externref externref externref externref)
        (table.set $own (i32.const 1) (local.get 0))
        (table.set $seen (i32.const 1) (local.get 1))
        (global.set $cell (local.get 2))
        (global.set $seen_cell (local.get 3)))
    (func (export "grow") (param externref)
        (drop (table.grow $own (local.get 0) (i32.const 2))))
    (func $clear (export "clear")
        (table.set $own (i32.const 1) (ref.null extern))
        (global.set $cell (ref.null extern))))"#;

#[test]
fn stored_references_are_reported_until_they_are_overwritten() {
    for &tier in Tier::ALL {
        let fixed = Import::global("host", "fixed", host(7), false);
        let (_world, mut instance) = instantiate(tier, STORES, &[fixed]);
        assert_eq!(labels(&instance), [7], "{tier:?}");
        instance
            .invoke("store", &[host(0), host(11), host(12), host(13)])
            .unwrap();
        assert_eq!(labels(&instance), [0, 7, 11, 12, 13], "{tier:?}");
        instance.invoke("grow", &[host(21)]).unwrap();
        assert_eq!(labels(&instance), [0, 7, 11, 12, 13, 21], "{tier:?}");
        instance.invoke("clear", &[]).unwrap();
        assert_eq!(labels(&instance), [7, 11, 13, 21], "{tier:?}");
    }
}

#[test]
fn references_in_imported_tables_are_reported() {
    let wat = r#"(module
        (import "" "" (table 2 externref))
        (func (export "store") (param externref)
            (table.set (i32.const 1) (local.get 0))))"#;
    for &tier in Tier::ALL {
        let table =
            Import::host_table(Limits::new(2, None).unwrap(), ValueType::externref()).unwrap();
        let (_world, mut instance) = instantiate(tier, wat, &[table.clone()]);
        instance.invoke("store", &[host(5)]).unwrap();
        assert_eq!(labels(&instance), [5], "{tier:?}");
        let mut seen = Vec::new();
        table.visit_host_refs(|label| seen.push(label));
        assert_eq!(seen, [5], "{tier:?}");
    }
}

#[test]
fn references_carried_by_an_exception_are_reported() {
    let wat = r#"(module
        (tag $tag (param externref))
        (func (export "throw") (param externref) (throw $tag (local.get 0))))"#;
    for &tier in Tier::ALL {
        let (_world, mut instance) = instantiate(tier, wat, &[]);
        assert!(instance.invoke("throw", &[host(9)]).is_err(), "{tier:?}");
        assert_eq!(labels(&instance), [9], "{tier:?}");
    }
}

/// Module `a` throws, and `b` calls it with and without a handler.
fn two_modules(tier: Tier) -> (RuntimeWorld, InstanceId, InstanceId) {
    let engine = Engine::new(Config::new().tier(tier)).unwrap();
    let mut world = RuntimeWorld::new();
    let load = |wat| Module::new("references", &wat::parse_str(wat).unwrap()).unwrap();
    let a = r#"(module
        (tag $tag (export "tag") (param externref))
        (func (export "throw") (param externref)
            (loop (br_if 0 (i32.const 0)))
            (throw $tag (local.get 0))))"#;
    let a = world.instantiate(&engine, load(a), &[]).unwrap();
    let exports = world.instance(a).unwrap().exports().unwrap();
    let imports: Vec<_> = exports
        .into_iter()
        .map(|(name, export)| Import::new("a", &name, export))
        .collect();
    let b = r#"(module
        (import "a" "throw" (func $throw (param externref)))
        (import "a" "tag" (tag $tag (param externref)))
        (func (export "uncaught") (param externref) (call $throw (local.get 0)))
        (func (export "catch_all") (param externref)
            (block $h
                (try_table (catch_all $h) (call $throw (local.get 0)))
                unreachable))
        (func (export "catch") (param externref) (result externref)
            (block $h (result externref)
                (try_table (catch $tag $h) (call $throw (local.get 0)))
                unreachable))
        (func (export "catch_ref") (param externref) (result externref)
            (block $h (result externref exnref)
                (try_table (catch_ref $tag $h) (call $throw (local.get 0)))
                unreachable)
            drop))"#;
    let b = world.instantiate(&engine, load(b), &imports).unwrap();
    (world, a, b)
}

#[test]
fn an_exception_that_another_instance_caught_is_not_kept() {
    for &tier in Tier::ALL {
        let (mut world, _, b) = two_modules(tier);
        for label in 1..=5 {
            assert_eq!(world.invoke(b, "catch_all", &[host(label)]).unwrap(), []);
            let payload = world.invoke(b, "catch", &[host(label + 10)]).unwrap();
            assert_eq!(payload, [host(label + 10)], "{tier:?}");
        }
        assert_eq!(labels(world.instance(b).unwrap()), [], "{tier:?}");
        world.invoke(b, "catch_ref", &[host(31)]).unwrap();
        world.invoke(b, "catch_all", &[host(32)]).unwrap();
        assert_eq!(labels(world.instance(b).unwrap()), [31], "{tier:?}");
    }
}

/// Every way in which the host can call gives it an exception that stays.
#[test]
fn an_exception_that_the_host_got_keeps_its_payload() {
    let argument = Value::Ref(RefValue::externref(8), RefType::externref());
    for &tier in Tier::ALL {
        let (mut world, a, b) = two_modules(tier);
        let access = world.handle();
        let function =
            |world: &RuntimeWorld, id, name| world.instance(id).unwrap().get_func(name).unwrap();
        let throw = function(&world, a, "throw");
        let index = 0;
        let errors = [
            world.invoke(b, "uncaught", &[argument]).unwrap_err(),
            access.invoke(a, index, &[argument]).unwrap_err(),
            access.call(a, index, &[argument], &mut []).unwrap_err(),
            world
                .instance_mut(a)
                .unwrap()
                .call(&throw, &[argument], &mut [])
                .unwrap_err(),
            world
                .instance_mut(a)
                .unwrap()
                .invoke_function_index(index, &[argument])
                .unwrap_err(),
        ];
        for label in 1..=5 {
            world.invoke(b, "catch_all", &[host(label)]).unwrap();
        }
        let instance = world.instance(b).unwrap();
        for error in &errors {
            let fields = instance.exception_fields(error.exception().unwrap());
            assert_eq!(fields.unwrap().as_slice(), [argument], "{tier:?}");
        }
        assert_eq!(labels(instance), [8], "{tier:?}");
    }
}

#[test]
fn an_exception_from_a_start_function_keeps_its_payload() {
    let throws = r#"(module
        (import "host" "cell" (global $cell externref))
        (tag $tag (param externref))
        (func $start (throw $tag (global.get $cell)))
        (start $start))"#;
    for &tier in Tier::ALL {
        let (mut world, _, b) = two_modules(tier);
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let module = Module::new("start", &wat::parse_str(throws).unwrap()).unwrap();
        let cell = Import::global("host", "cell", host(6), false);
        let error = world.instantiate(&engine, module, &[cell]).unwrap_err();
        world.invoke(b, "catch_all", &[host(1)]).unwrap();
        let exception = error.error().exception().unwrap();
        let fields = world.instance(b).unwrap().exception_fields(exception);
        assert_eq!(fields.unwrap().as_slice(), [host(6)], "{tier:?}");
    }
}

#[test]
fn a_memory_that_is_too_large_is_an_error() {
    for pages in [65_537, usize::MAX / 65_536 + 1, usize::MAX] {
        let limits = Limits::new_64(pages, None).unwrap();
        assert!(Import::host_memory(limits).is_err(), "{pages}");
    }
}

#[test]
fn a_table_that_is_too_large_is_an_error() {
    for size in [10_000_001, u32::MAX as usize] {
        let limits = Limits::new(size, None).unwrap();
        assert!(Import::host_table(limits, ValueType::funcref()).is_err());
    }
}
