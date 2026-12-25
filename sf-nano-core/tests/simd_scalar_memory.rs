//! Scalar loads see what a vector store wrote, whatever was known about the
//! address before it.
#![cfg(all(sf_jit, any(target_arch = "x86_64", target_arch = "aarch64")))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

fn run(body: &str) -> Value {
    let wasm = wat::parse_str(format!(
        "(module (memory 1) (func (export \"f\") (param i32) (result i32) (local i32) {body}))"
    ))
    .unwrap();
    let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    instance.invoke("f", &[Value::I32(64)]).unwrap()[0].clone()
}

#[test]
fn scalar_loads_see_vector_stores() {
    let nines = "(v128.const i32x4 9 9 9 9)";
    for address in ["(i32.const 64)", "(local.get 0)"] {
        for store in [
            format!("(v128.store {address} {nines})"),
            format!("(v128.store32_lane 0 {address} {nines})"),
        ] {
            let after_load = format!(
                "(local.set 1 (i32.load {address})) {store}
                 (i32.add (local.get 1) (i32.load {address}))"
            );
            assert_eq!(run(&after_load), Value::I32(9), "{after_load}");
            let after_store =
                format!("(i32.store {address} (i32.const 5)) {store} (i32.load {address})");
            assert_eq!(run(&after_store), Value::I32(9), "{after_store}");
        }
        let last_lane = format!(
            "(local.set 1 (i32.load offset=12 {address})) (v128.store {address} {nines})
             (i32.add (local.get 1) (i32.load offset=12 {address}))"
        );
        assert_eq!(run(&last_lane), Value::I32(9), "{last_lane}");
    }
}
