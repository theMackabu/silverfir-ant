//! Functions whose machine code is larger than some branches reach.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const FACTOR: i64 = 0x1234_5678_9abc_def1;
const TERM: i64 = 0x0fed_cba9_8765_4321;

/// Enough steps for a loop body of more than a megabyte.
const STEPS: usize = 40_000;

fn wasm() -> Vec<u8> {
    let step = format!(
        "(local.set $x (i64.add (i64.mul (local.get $x) (i64.const {FACTOR})) (i64.const {TERM})))"
    );
    // The division traps, the first branch skips the body, and the last one
    // repeats it. Constants are read at both ends.
    let wat = format!(
        r#"(module (func (export "run") (param $by i32) (param $times i32) (result f64)
            (local $x i64) (local $y f64)
            (local.set $y (f64.add (f64.const 0.123) (f64.convert_i32_u
                (i32.div_u (i32.const 100) (local.get $by)))))
            (block $end (loop $again
                (br_if $end (i32.eqz (local.get $times)))
                {}
                (local.set $y (f64.add (f64.mul (local.get $y) (f64.const 1.7))
                    (f64.convert_i64_s (local.get $x))))
                (local.set $times (i32.sub (local.get $times) (i32.const 1)))
                (br_if $again (i32.gt_s (local.get $times) (i32.const 0)))))
            (f64.sub (local.get $y) (f64.const 0.77))))"#,
        step.repeat(STEPS)
    );
    wat::parse_str(wat).unwrap()
}

fn expected(by: i32, times: i32) -> f64 {
    let (mut x, mut y) = (0i64, 0.123 + f64::from(100 / by));
    for _ in 0..times {
        for _ in 0..STEPS {
            x = x.wrapping_mul(FACTOR).wrapping_add(TERM);
        }
        y = y * 1.7 + x as f64;
    }
    y - 0.77
}

#[test]
fn branches_cross_more_than_a_megabyte_of_code() {
    let wasm = wasm();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        for (by, times) in [(7, 0), (3, 1), (9, 3)] {
            let result = instance.invoke("run", &[Value::I32(by), Value::I32(times)]);
            assert_eq!(
                result.unwrap(),
                [Value::F64(expected(by, times))],
                "{tier:?}"
            );
        }
        let trap = instance.invoke("run", &[Value::I32(0), Value::I32(1)]);
        let trap = format!("{:?}", trap.unwrap_err());
        assert!(trap.contains("divide by zero"), "{tier:?}: {trap}");
    }
}
