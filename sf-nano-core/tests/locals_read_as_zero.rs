//! A local that nothing wrote reads as zero, also if a branch skipped the
//! write on the way out of several blocks, loops and ifs.
use sf_nano_core::{Config, Engine, Instance, Value};

#[test]
fn a_branch_out_of_nested_frames_can_skip_a_write() {
    let open = ["(block ", "(loop ", "(if (i32.const 1) (then "];
    let close = [")", ")", "))"];
    let waiting = "(i32.or (local.get 0) (i32.const 0x55550000)) ".repeat(12);
    let adds = "i32.add ".repeat(12);
    let unused = "i32 ".repeat(30);
    for depth in 1..=4 {
        for shape in 0..open.len().pow(depth as u32) {
            // The outermost frame first.
            let kinds: Vec<usize> = (0..depth)
                .map(|level| shape / open.len().pow(level as u32) % open.len())
                .collect();
            for label in 0..depth {
                if kinds[depth - 1 - label] == 1 {
                    continue; // This branch would start the loop again.
                }
                // The write is the last thing in the frame that the branch
                // leaves, behind the ends of the frames further in, and the
                // only read is where the branch lands.
                let mut body = format!("(br_if {label} (local.get 0))");
                for level in (0..depth).rev() {
                    let (open, close) = (open[kinds[level]], close[kinds[level]]);
                    body = match level + label + 1 == depth {
                        true => format!(
                            "{open}{body} (local.set $x (i32.const 1)){close} (local.set $y (local.get $x))"
                        ),
                        false => format!("{open}{body}{close}"),
                    };
                }
                // `fill` leaves values that are not zero all over the stack:
                // each of its frames has some waiting across a call. The
                // unused locals move `$x` to where those frames have been.
                let wasm = wat::parse_str(format!(
                    r#"(module
                        (func $fill (export "fill") (param i32) (result i32)
                          {waiting}
                          (if (result i32) (local.get 0)
                            (then (call $fill (i32.sub (local.get 0) (i32.const 1))))
                            (else (i32.const 7)))
                          {adds})
                        (func (export "run") (param i32) (result i32)
                          (local {unused}) (local $x i32) (local $y i32)
                          {body} (local.get $y)))"#
                ))
                .unwrap();
                let engine = Engine::new(Config::new()).unwrap();
                let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
                for (taken, expected) in [(1, 0), (0, 1)] {
                    instance.invoke("fill", &[Value::I32(9)]).unwrap();
                    let result = instance.invoke("run", &[Value::I32(taken)]).unwrap();
                    assert_eq!(result[0], Value::I32(expected), "taken: {taken}, {body}");
                }
            }
        }
    }
}
