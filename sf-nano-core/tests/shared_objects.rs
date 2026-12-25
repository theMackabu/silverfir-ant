//! Objects that one instance makes and another uses. Each module numbers its
//! types in its own way.
#![cfg(sf_jit)]

use sf_nano_core::{Config, Engine, Module, RuntimeWorld, Tier, Value};

const MAKER: &str = r#"(module
  (type $point (sub (struct (field (mut i32)) (field (mut i64)))))
  (type $pixel (sub $point (struct (field (mut i32)) (field (mut i64)) (field i32))))
  (type $list (array (mut i32)))
  (type $longs (array (mut i64)))
  (func (export "point") (result anyref) (struct.new $point (i32.const 7) (i64.const 8)))
  (func (export "pixel") (result anyref)
    (struct.new $pixel (i32.const 17) (i64.const 18) (i32.const 19)))
  (func (export "list") (result anyref) (array.new $list (i32.const 5) (i32.const 3)))
  (func (export "longs") (result anyref) (array.new $longs (i64.const 5) (i32.const 3))))"#;

const USER: &str = r#"(module
  (type (func)) (type (array i8))
  (type $list (array (mut i32)))
  (type (struct))
  (type $point (sub (struct (field (mut i32)) (field (mut i64)))))
  (func (export "point") (param anyref) (result i32) (local $p (ref null $point))
    (local.set $p (ref.cast (ref $point) (local.get 0)))
    (struct.set $point 0 (local.get $p)
      (i32.add (struct.get $point 0 (local.get $p)) (i32.const 100)))
    (i32.add (struct.get $point 0 (local.get $p))
      (i32.wrap_i64 (struct.get $point 1 (local.get $p)))))
  (func (export "list") (param anyref) (result i32) (local $l (ref null $list))
    (local.set $l (ref.cast (ref $list) (local.get 0)))
    (array.set $list (local.get $l) (i32.const 1) (i32.const 40))
    (array.copy $list $list (local.get $l) (i32.const 2) (local.get $l) (i32.const 1) (i32.const 1))
    (i32.add (array.get $list (local.get $l) (i32.const 2)) (array.len (local.get $l)))))"#;

#[test]
fn objects_of_another_instance_work_where_their_type_fits() {
    let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
    let mut world = RuntimeWorld::new();
    let load = |wat| Module::new("objects", &wat::parse_str(wat).unwrap()).unwrap();
    let maker = world.instantiate(&engine, load(MAKER), &[]).unwrap();
    let user = world.instantiate(&engine, load(USER), &[]).unwrap();
    for (object, function, expected) in [
        ("point", "point", Some(115)),
        ("pixel", "point", Some(135)),
        ("list", "list", Some(43)),
        ("longs", "list", None),
        ("list", "point", None),
        ("point", "list", None),
    ] {
        let made = world.invoke(maker, object, &[]).unwrap();
        let result = world.invoke(user, function, &made);
        match expected {
            Some(value) => assert_eq!(result.unwrap(), [Value::I32(value)], "{object}"),
            None => assert!(result.is_err(), "{object} as {function}"),
        }
    }
}
