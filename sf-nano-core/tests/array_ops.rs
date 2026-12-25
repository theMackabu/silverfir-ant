//! Regression tests for array GC ops.
// The interpreter has no GC objects.
#![cfg(sf_jit)]

use sf_nano_core::{Instance, Value, WasmError};

fn compile(wat_src: &str) -> Vec<u8> {
    wat::parse_str(wat_src).expect("wat parse failed")
}

fn expect_trap<T: core::fmt::Debug>(result: Result<T, WasmError>, needle: &str) {
    let err = result.expect_err("expected trap, got success");
    let msg = err.message();
    assert!(
        msg.contains(needle),
        "expected trap containing {:?}, got {:?}",
        needle,
        msg
    );
}

fn expect_values(values: impl AsRef<[Value]>, expected: &[Value]) {
    assert_eq!(values.as_ref(), expected);
}

#[test]
fn array_get_oob_traps() {
    let wasm = compile(
        r#"
        (module
          (type $vec (array f32))
          (func (export "get") (param $i i32) (result f32)
            (array.get $vec
              (array.new_default $vec (i32.const 3))
              (local.get $i))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    let ok = instance
        .invoke("get", &[Value::I32(0)])
        .expect("in-bounds get");
    expect_values(ok, &[Value::F32(0.0)]);
    let err = instance.invoke("get", &[Value::I32(10)]);
    expect_trap(err, "out of bounds");
}

#[test]
fn array_get_oob_traps_via_param_ref() {
    // Passing the ref via parameter works correctly.
    let wasm = compile(
        r#"
        (module
          (type $vec (array f32))
          (func (export "mk") (result (ref $vec))
            (array.new_default $vec (i32.const 3)))
          (func (export "get2") (param $v (ref $vec)) (param $i i32) (result f32)
            (array.get $vec (local.get $v) (local.get $i))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    let mk = instance.invoke("mk", &[]).expect("mk");
    let v = mk.into_iter().next().unwrap();
    expect_values(
        instance
            .invoke("get2", &[v.clone(), Value::I32(0)])
            .expect("get2(0)"),
        &[Value::F32(0.0)],
    );
    expect_trap(
        instance.invoke("get2", &[v, Value::I32(10)]),
        "out of bounds",
    );
}

#[test]
fn array_get_oob_traps_after_unrelated_call() {
    let wasm = compile(
        r#"
        (module
          (type $vec (array f32))
          (func $side_effect)
          (func (export "get") (param $i i32) (result f32)
            (call $side_effect)
            (array.get $vec
              (array.new_default $vec (i32.const 3))
              (local.get $i))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    expect_values(
        instance.invoke("get", &[Value::I32(0)]).expect("get0"),
        &[Value::F32(0.0)],
    );
    expect_trap(instance.invoke("get", &[Value::I32(10)]), "out of bounds");
}

#[test]
fn array_get_oob_traps_via_call() {
    // Smaller repro: the OOB-triggering function has a parameter `ref $vec`
    // and calls into it. The original spec test uses `(call $new)` returning
    // the ref. Tests the via-call path vs inline construction.
    let wasm = compile(
        r#"
        (module
          (type $vec (array f32))
          (func $new (result (ref $vec))
            (array.new_default $vec (i32.const 3)))
          (func $get (param $i i32) (param $v (ref $vec)) (result f32)
            (array.get $vec (local.get $v) (local.get $i)))
          (func (export "get") (param $i i32) (result f32)
            (call $get (local.get $i) (call $new))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    expect_values(
        instance.invoke("get", &[Value::I32(0)]).expect("get0"),
        &[Value::F32(0.0)],
    );
    expect_trap(instance.invoke("get", &[Value::I32(10)]), "out of bounds");
}

#[test]
fn array_get_oob_traps_after_many_allocations() {
    // Mirror the spectest scenario: many allocations before the OOB call.
    let wasm = compile(
        r#"
        (module
          (type $vec (array f32))
          (type $mvec (array (mut f32)))

          (global (ref $vec) (array.new $vec (f32.const 1) (i32.const 3)))
          (global (ref $vec) (array.new_default $vec (i32.const 3)))

          (func $new (export "new") (result (ref $vec))
            (array.new_default $vec (i32.const 3)))

          (func $get (param $i i32) (param $v (ref $vec)) (result f32)
            (array.get $vec (local.get $v) (local.get $i)))
          (func (export "get") (param $i i32) (result f32)
            (call $get (local.get $i) (call $new)))

          (func $set_get (param $i i32) (param $v (ref $mvec)) (param $y f32) (result f32)
            (array.set $mvec (local.get $v) (local.get $i) (local.get $y))
            (array.get $mvec (local.get $v) (local.get $i)))
          (func (export "set_get") (param $i i32) (param $y f32) (result f32)
            (call $set_get (local.get $i)
              (array.new_default $mvec (i32.const 3))
              (local.get $y)))

          (func (export "len") (result i32)
            (array.len (call $new))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    let _ = instance.invoke("new", &[]).expect("new");
    let _ = instance.invoke("new", &[]).expect("new");
    expect_values(
        instance.invoke("get", &[Value::I32(0)]).expect("get0"),
        &[Value::F32(0.0)],
    );
    expect_values(
        instance
            .invoke("set_get", &[Value::I32(1), Value::F32(7.0)])
            .expect("set_get"),
        &[Value::F32(7.0)],
    );
    expect_values(instance.invoke("len", &[]).expect("len"), &[Value::I32(3)]);
    expect_trap(instance.invoke("get", &[Value::I32(10)]), "out of bounds");
    expect_trap(
        instance.invoke("set_get", &[Value::I32(10), Value::F32(7.0)]),
        "out of bounds",
    );
}

#[test]
fn array_set_roundtrip() {
    let wasm = compile(
        r#"
        (module
          (type $mvec (array (mut f32)))
          (func (export "set_get") (param $i i32) (param $y f32) (result f32)
            (local $v (ref $mvec))
            (local.set $v (array.new_default $mvec (i32.const 3)))
            (array.set $mvec (local.get $v) (local.get $i) (local.get $y))
            (array.get $mvec (local.get $v) (local.get $i))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    let r = instance
        .invoke("set_get", &[Value::I32(1), Value::F32(7.0)])
        .expect("invoke");
    expect_values(r, &[Value::F32(7.0)]);
}

#[test]
fn array_get_s_u_packed() {
    let wasm = compile(
        r#"
        (module
          (type $v (array i8))
          (data $d "\00\01\02\ff\04")
          (func (export "gets") (param $i i32) (result i32)
            (array.get_s $v (array.new_data $v $d (i32.const 0) (i32.const 5)) (local.get $i)))
          (func (export "getu") (param $i i32) (result i32)
            (array.get_u $v (array.new_data $v $d (i32.const 0) (i32.const 5)) (local.get $i))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    let r = instance.invoke("gets", &[Value::I32(3)]).expect("gets");
    expect_values(r, &[Value::I32(-1)]);
    let r = instance.invoke("getu", &[Value::I32(3)]).expect("getu");
    expect_values(r, &[Value::I32(0xff)]);
}

#[test]
fn array_len_returns_length() {
    let wasm = compile(
        r#"
        (module
          (type $v (array f32))
          (func (export "len") (result i32)
            (array.len (array.new_default $v (i32.const 42)))))
        "#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).expect("instantiation failed");
    let r = instance.invoke("len", &[]).expect("invoke");
    expect_values(r, &[Value::I32(42)]);
}

/// One engine on this target's defaults, for the tests in this file.
fn engine() -> sf_nano_core::Engine {
    sf_nano_core::Engine::with_defaults()
}

#[test]
fn fill_writes_values_that_are_not_i32() {
    let wasm = compile(
        r#"(module (type $a (array (mut i64))) (type $r (array (mut (ref null $a))))
        (func (export "numbers") (result i64) (local $a (ref $a))
            (local.set $a (array.new_default $a (i32.const 4)))
            (array.fill $a (local.get $a) (i32.const 1) (i64.const 0x100000007) (i32.const 2))
            (i64.add (array.get $a (local.get $a) (i32.const 0))
                (i64.add (array.get $a (local.get $a) (i32.const 2)) (array.get $a (local.get $a) (i32.const 3)))))
        (func (export "references") (result i64) (local $r (ref $r))
            (local.set $r (array.new_default $r (i32.const 4)))
            (array.fill $r (local.get $r) (i32.const 1) (array.new $a (i64.const 9) (i32.const 1)) (i32.const 3))
            (array.get $a (array.get $r (local.get $r) (i32.const 3)) (i32.const 0))))"#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).unwrap();
    assert_eq!(
        instance.invoke("numbers", &[]).unwrap().as_slice(),
        [Value::I64(0x1_0000_0007)]
    );
    assert_eq!(
        instance.invoke("references", &[]).unwrap().as_slice(),
        [Value::I64(9)]
    );
}

#[test]
fn constants_convert_nulls_and_hold_objects_of_a_subtype() {
    let wasm = compile(
        r#"(module (type $base (sub (struct (field i32))))
        (type $more (sub $base (struct (field i32) (field i64)))) (type $list (array (ref null $base)))
        (global $a anyref (any.convert_extern (ref.null noextern)))
        (global $e externref (extern.convert_any (ref.null none)))
        (global $l (ref $list) (array.new_fixed $list 2
            (struct.new $more (i32.const 7) (i64.const 8)) (ref.null $more)))
        (func (export "nulls") (result i32)
            (i32.add (ref.is_null (global.get $a)) (ref.is_null (global.get $e))))
        (func (export "field") (result i32)
            (struct.get $base 0 (array.get $list (global.get $l) (i32.const 0)))))"#,
    );
    let mut instance = Instance::new(&engine(), &wasm, &[]).unwrap();
    expect_values(instance.invoke("nulls", &[]).unwrap(), &[Value::I32(2)]);
    expect_values(instance.invoke("field", &[]).unwrap(), &[Value::I32(7)]);
}
