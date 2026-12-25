//! Reads of one parameter share its register until something else needs it.
//! After the parameter is overwritten, the first of those reads to die must
//! not hand the register on while another read still holds the old value.
use sf_nano_core::{Config, Engine, Instance, Value};

/// Runs `body` on parameter 0, which it leaves on the stack unchanged, and
/// returns what it left. The call cannot be inlined, so the parameter is not
/// worth caching and lives in its ABI register until it is overwritten.
fn run(ty: &str, body: &str, argument: Value) -> Value {
    let wasm = wat::parse_str(format!(
        r#"(module
            (memory 1)
            (func $spin (param i32)
              (if (local.get 0) (then
                (call $spin (i32.sub (local.get 0) (i32.const 1)))
                (call $spin (i32.const 0)))))
            (func (export "run") (param {ty}) (local $left {ty})
              {body}
              (local.set $left)
              (call $spin (i32.const 2))
              ({ty}.store (i32.const 0) (local.get $left)))
            (func (export "left") (result {ty}) ({ty}.load (i32.const 0))))"#
    ))
    .unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    instance.invoke("run", &[argument]).unwrap();
    instance.invoke("left", &[]).unwrap()[0].clone()
}

#[test]
fn a_read_survives_the_death_of_another_read_of_the_same_param() {
    for (ty, old) in [
        ("i32", Value::I32(77)),
        ("i64", Value::I64(0x7654_3210_ffff_eeee)),
        ("f32", Value::F32(77.5)),
        ("f64", Value::F64(77.25)),
    ] {
        let compare = if ty.starts_with('i') { "gt_s" } else { "gt" };
        for consume in [
            // The compare takes over the register of the read it consumes.
            format!("(i32.store (i32.const 8) ({ty}.{compare}))"),
            format!("({ty}.store (i32.const 8) ({ty}.sub))"),
        ] {
            let consume = consume
                .replace(
                    &format!("({ty}.{compare})"),
                    &format!("({ty}.{compare} (local.get 0) (local.tee 0 ({ty}.const 3)))"),
                )
                .replace(
                    &format!("({ty}.sub)"),
                    &format!("({ty}.sub (local.get 0) (local.tee 0 ({ty}.const 3)))"),
                );
            let body = format!("(local.get 0) {consume}");
            assert_eq!(run(ty, &body, old.clone()), old, "{body}");
        }
        // The old value crosses to both arms of the branch it decides.
        let body = format!(
            r#"(local.get 0)
               ({ty}.{compare} (local.get 0) (local.tee 0 ({ty}.const 3)))
               (if (param {ty}) (result {ty}) (then) (else))"#
        );
        assert_eq!(run(ty, &body, old.clone()), old, "{body}");
    }
}

/// Reads `parameter`, puts `pressure` temporaries on the stack and runs `op`,
/// which uses up another read of it as its address and leaves an `i32`.
/// Returns the sum of all that and what it should be.
fn address_beside_another_read(
    params: usize,
    parameter: usize,
    pressure: usize,
    op: &str,
) -> (Value, Value) {
    let address = |index: usize| 16 + 8 * index as i32;
    let loads: String = (0..pressure)
        .map(|index| format!("(i32.load offset={} (i32.const 256))", 4 * index))
        .collect();
    let adds = "i32.add ".repeat(pressure + 1);
    let numbers: String = (1..=16).map(|n| format!("\\{n:02x}\\00\\00\\00")).collect();
    let wasm = wat::parse_str(format!(
        r#"(module
            (memory 1) (table 128 funcref) (data (i32.const 256) "{numbers}")
            (func (export "run") (param {}) (result i32)
              (local.get {parameter}) {loads} (local.get {parameter}) {op} {adds}))"#,
        "i32 ".repeat(params)
    ))
    .unwrap();
    let mut instance = Instance::new(&Engine::new(Config::new()).unwrap(), &wasm, &[])
        .unwrap_or_else(|error| panic!("{op}, {params} parameters, {pressure} loads: {error:?}"));
    let arguments: Vec<Value> = (0..params).map(|n| Value::I32(address(n))).collect();
    let sum = address(parameter) + (1..=pressure as i32).sum::<i32>() + 5;
    let result = instance.invoke("run", &arguments).unwrap()[0].clone();
    (result, Value::I32(sum))
}

/// An op may compute its effective address in the register of an address that
/// dies there. With more and more registers in use, the parameter is stored to
/// the frame at some point, and its register is then an ordinary one that both
/// reads still share.
#[test]
fn an_address_is_not_computed_over_another_read_of_the_same_param() {
    for op in [
        "(i32.const 7) i32.store (i32.const 5)",
        "(i64.const 7) i64.store (i32.const 5)",
        "(f64.const 7) f64.store (i32.const 5)",
        "f32.load i32.trunc_f32_s (i32.const 5) i32.add",
        "f64.load i32.trunc_f64_s (i32.const 5) i32.add",
        "i64.load i32.wrap_i64 (i32.const 5) i32.add",
        "table.get 0 ref.is_null (i32.const 4) i32.add",
        #[cfg(all(sf_jit, sf_has_simd))]
        "v128.load i32x4.extract_lane 0 (i32.const 5) i32.add",
        #[cfg(all(sf_jit, sf_has_simd))]
        "(v128.const i64x2 7 7) v128.store (i32.const 5)",
        #[cfg(all(sf_jit, sf_has_simd))]
        "(v128.const i64x2 7 7) v128.load32_lane 0 i32x4.extract_lane 0 (i32.const 5) i32.add",
        #[cfg(all(sf_jit, sf_has_simd))]
        "(v128.const i64x2 7 7) v128.store32_lane 0 (i32.const 5)",
    ] {
        for params in 1..=4 {
            for parameter in 0..params {
                for pressure in 0..=14 {
                    let (result, sum) =
                        address_beside_another_read(params, parameter, pressure, op);
                    assert_eq!(
                        result, sum,
                        "{op}, parameter {parameter} of {params}, {pressure} loads"
                    );
                }
            }
        }
    }
}
