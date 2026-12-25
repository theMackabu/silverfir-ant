//! An embedder with a garbage collector keeps an object alive only while
//! `visit_host_refs` reports it, so every place that stores a host reference
//! between calls has to be visited, on either engine.
use sf_nano_core::value_type::{RefType, ValueType};
use sf_nano_core::{
    Config, Engine, Import, Instance, Limits, Module, RefValue, RuntimeWorld, Tier, Value,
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
