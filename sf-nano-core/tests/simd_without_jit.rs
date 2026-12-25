//! A build whose only engine has no SIMD says so when it parses a module, so an
//! embedder can ask before it commits to one.
#![cfg(not(sf_jit))]

use sf_nano_core::{target_has_simd, Module};

#[test]
fn modules_with_vectors_are_refused_when_parsed() {
    assert!(!target_has_simd());
    for wat in [
        "(module (func (drop (i8x16.splat (i32.const 0)))))",
        "(module (memory 1) (func (drop (v128.load (i32.const 0)))))",
        "(module (func (local v128)))",
        "(module (type (func (param v128))))",
        "(module (global v128 (v128.const i64x2 0 0)))",
    ] {
        let error = Module::new("vectors", &wat::parse_str(wat).unwrap()).err();
        let message = error.map(|error| error.to_string()).unwrap_or_default();
        assert!(
            message.contains("SIMD is not supported"),
            "{wat}: {message}"
        );
    }
    let plain = wat::parse_str("(module (func (local i64)))").unwrap();
    assert!(Module::new("plain", &plain).is_ok());
}
