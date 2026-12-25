//! Code sees a memory at its new address and size after every `memory.grow`,
//! in the function that grew it and in its callers.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

#[test]
fn accesses_after_repeated_growth_use_the_new_memory() {
    let source = r#"(module
        (memory $a (export "memory") 1 8) (memory $b 1 8)
        (type $grow (func (param i32) (result i32)))
        (table 1 funcref) (elem (i32.const 0) $twice)
        (func $twice (type $grow)
            (i32.add (memory.grow (local.get 0)) (memory.grow (local.get 0))))
        (func (export "caller") (param i32) (result i32)
            (drop (call_indirect (type $grow) (local.get 0) (i32.const 0)))
            (i32.store (i32.const 196604) (i32.const 7))
            (i32.load (i32.const 196604)))
        (func (export "itself") (param i32) (result i32)
            (drop (memory.grow (local.get 0)))
            (drop (memory.grow (local.get 0)))
            (i32.store (i32.const 196604) (i32.const 7))
            (i32.load (i32.const 196604)))
        (func (export "second") (param i32) (result i32)
            (drop (i32.load $b (i32.const 8)))
            (drop (memory.grow $b (local.get 0)))
            (drop (memory.grow $b (local.get 0)))
            (i32.store $b (i32.const 196604) (i32.const 7))
            (i32.load $b (i32.const 196604))))"#;
    let wasm = wat::parse_str(source).unwrap();
    for &tier in Tier::ALL {
        for name in ["caller", "itself", "second"] {
            let engine = Engine::new(Config::new().tier(tier)).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
            let result = instance.invoke(name, &[Value::I32(1)]);
            assert_eq!(result.unwrap(), [Value::I32(7)], "{tier:?} {name}");
        }
    }
}
