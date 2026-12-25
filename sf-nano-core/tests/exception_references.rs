//! An `exnref` names the exception that was caught, payload included, wherever
//! it goes.

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// What a call returns, or the payload of the exception it lets out.
#[derive(Debug, PartialEq)]
enum Outcome {
    Returned(Vec<Value>),
    Threw(Vec<Value>),
}

fn run(tier: Tier, source: &str, args: &[Value]) -> Outcome {
    let wasm = wat::parse_str(source).expect("valid module");
    let engine = Engine::new(Config::new().tier(tier)).expect("engine");
    let mut instance = Instance::new(&engine, &wasm, &[]).expect("instance");
    match instance.invoke("run", args) {
        Ok(results) => Outcome::Returned(results.iter().cloned().collect()),
        Err(error) => {
            let exception = error.exception().expect("an exception, not a trap");
            let fields = instance.exception_fields(exception).expect("its payload");
            Outcome::Threw(fields.iter().cloned().collect())
        }
    }
}

/// Catches `(throw $e 7 8.5)` by reference in `$exn` and goes on with `rest`.
fn module(rest: &str) -> String {
    format!(
        r#"(module
            (tag $e (param i32 f64))
            (table $table 2 exnref)
            (global $global (mut exnref) (ref.null exn))
            (func $rethrow (param exnref) (throw_ref (local.get 0)))
            (func (export "run") (param $x i32) (result i32) (local $exn exnref)
                (block $caught (result i32 f64 exnref)
                    (try_table (catch_ref $e $caught)
                        (throw $e (local.get $x) (f64.const 8.5)))
                    unreachable)
                (local.set $exn)
                drop
                (local.set $x)
                {rest}))"#
    )
}

fn check(rest: &str, expected: Outcome) {
    let source = module(rest);
    for &tier in Tier::ALL {
        let outcome = run(tier, &source, &[Value::I32(7)]);
        assert_eq!(outcome, expected, "{tier:?}: {rest}");
    }
}

#[test]
fn a_caught_exception_is_not_null() {
    let expected = Outcome::Returned(vec![Value::I32(700)]);
    check(
        "(i32.add (i32.mul (local.get $x) (i32.const 100)) (ref.is_null (local.get $exn)))",
        expected,
    );
}

#[test]
fn throwing_it_again_keeps_the_payload() {
    let thrown = || Outcome::Threw(vec![Value::I32(7), Value::F64(8.5)]);
    check("(throw_ref (local.get $exn))", thrown());
    check("(call $rethrow (local.get $exn)) unreachable", thrown());
    check(
        "(global.set $global (local.get $exn)) (call $rethrow (global.get $global)) unreachable",
        thrown(),
    );
    check(
        "(table.set $table (i32.const 1) (local.get $exn))
         (call $rethrow (table.get $table (i32.const 1))) unreachable",
        thrown(),
    );
}

/// The payload is gone from the operand stack when `throw_ref` runs. The JIT
/// does not catch the exception in the same function yet, but it must not
/// catch it with other values in place of the payload.
#[test]
fn throwing_it_again_never_catches_a_wrong_payload() {
    let source = module(
        "(i32.const 1000)
         (block $again (result i32 f64)
            (i32.const 55) (f64.const 1.5)
            (try_table (catch $e $again) (throw_ref (local.get $exn)))
            unreachable)
         drop
         i32.add",
    );
    let caught = Outcome::Returned(vec![Value::I32(1007)]);
    let thrown = Outcome::Threw(vec![Value::I32(7), Value::F64(8.5)]);
    for &tier in Tier::ALL {
        let outcome = run(tier, &source, &[Value::I32(7)]);
        assert!(
            outcome == caught || outcome == thrown,
            "{tier:?}: {outcome:?}"
        );
    }
    assert_eq!(run(Tier::Interp, &source, &[Value::I32(7)]), caught);
}
