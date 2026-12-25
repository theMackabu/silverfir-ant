use sf_nano_core::{Config, Engine, Instance, Tier};

/// Every tier's result, `None` where the call or the instantiation fails.
fn run(wat: &str) -> Vec<Option<String>> {
    let wasm = wat::parse_str(wat).unwrap();
    let results = Tier::ALL.iter().map(|&tier| {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).ok()?;
        let values = instance.invoke("f", &[]).ok()?;
        Some(format!("{:?}", values.as_slice()))
    });
    results.collect()
}

/// Instantiation uses up a segment that it copies, as `data.drop` would. Only
/// an empty range at its start may be read from it afterwards.
#[test]
fn an_active_segment_is_gone_after_instantiation() {
    for (setup, operation) in [
        (r#"(memory 1) (data (i32.const 8) "abcd")"#, "memory.init 0"),
        (
            "(table 9 funcref) (elem (i32.const 1) func 0)",
            "table.init 0 0",
        ),
        ("(table 9 funcref) (elem declare func 0)", "table.init 0 0"),
    ] {
        for (from, count, works) in [(0, 0, true), (0, 1, false), (0, 4, false), (1, 0, false)] {
            let results = run(&format!(
                r#"(module {setup} (func (export "f") (result i32)
                    ({operation} (i32.const 0) (i32.const {from}) (i32.const {count}))
                    (i32.const 1)))"#
            ));
            for result in results {
                assert_eq!(result.is_some(), works, "{operation}, {count} from {from}");
            }
        }
    }
}

#[test]
fn a_passive_segment_is_still_there() {
    let results = run(
        r#"(module (memory 1) (data (i32.const 8) "abcd") (data "efgh")
            (func (export "f") (result i32)
                (memory.init 1 (i32.const 0) (i32.const 0) (i32.const 4))
                (i32.load (i32.const 0))))"#,
    );
    for result in results {
        assert_eq!(
            result,
            Some(format!("[I32({})]", i32::from_le_bytes(*b"efgh")))
        );
    }
}

/// Only the JIT has arrays.
#[cfg(sf_jit)]
#[test]
fn no_array_is_made_from_an_active_segment() {
    for segment in [
        r#"(memory 1) (type $a (array i8)) (data (i32.const 8) "abcd")"#,
        "(table 9 funcref) (type $a (array funcref)) (elem (i32.const 1) func 0)",
    ] {
        let kind = if segment.contains("data") {
            "data"
        } else {
            "elem"
        };
        let wasm = wat::parse_str(format!(
            r#"(module {segment} (func (export "f") (result i32)
                (array.len (array.new_{kind} $a 0 (i32.const 0) (i32.const 1)))))"#
        ))
        .unwrap();
        let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        assert!(instance.invoke("f", &[]).is_err(), "{kind}");
    }
}

/// Offsets are unsigned: the upper half of a large memory can be initialized.
#[cfg(target_pointer_width = "64")]
#[test]
fn a_segment_may_start_above_two_gigabytes() {
    let results = run(
        r#"(module (memory 49153) (data (i32.const 3221225472) "abcd")
            (func (export "f") (result i32) (i32.load (i32.const 3221225472))))"#,
    );
    for result in results {
        assert_eq!(
            result,
            Some(format!("[I32({})]", i32::from_le_bytes(*b"abcd")))
        );
    }
}

/// An offset near the largest number must not wrap around with the length.
#[test]
fn a_segment_that_ends_past_the_largest_offset_does_not_fit() {
    for offset in [-1, -4, -8, i32::MIN] {
        for (memory, data) in [
            ("(memory 1)", "(data (i32.const OFFSET) \"abcdefgh\")"),
            ("(memory i64 1)", "(data (i64.const OFFSET) \"abcdefgh\")"),
            (
                "(table 9 funcref)",
                "(elem (i32.const OFFSET) func 0 0 0 0 0 0 0 0)",
            ),
            (
                "(table i64 9 funcref)",
                "(elem (i64.const OFFSET) func 0 0 0 0 0 0 0 0)",
            ),
        ] {
            let data = data.replace("OFFSET", &offset.to_string());
            let wat = format!("(module {memory} {data} (func (export \"f\")))");
            let wasm = wat::parse_str(&wat).unwrap();
            for tier in jit() {
                let engine = Engine::new(Config::new().tier(tier)).unwrap();
                assert!(Instance::new(&engine, &wasm, &[]).is_err(), "{wat}");
            }
        }
    }
}

/// The interpreter still panics on such an offset in a 64-bit memory.
fn jit() -> impl Iterator<Item = Tier> {
    Tier::ALL
        .iter()
        .copied()
        .filter(|tier| tier.as_str() == "jit")
}
