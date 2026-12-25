use sf_nano_core::{Config, Engine, Instance, Module, RuntimeWorld, Tier, Value};

#[test]
fn each_function_has_independent_validation_state() {
    for (name, wat) in [
        ("previous results", "(module (func (result i32) i32.const 7) (func (result i32)))"),
        ("previous unreachable", "(module (func unreachable) (func i32.add drop))"),
        ("previous locals", "(module (func (param i32 i32) local.get 1 drop) (func local.get 1 drop))"),
        ("previous parameter type", "(module (func (param i32) local.get 0 drop) (func (param f32) (result i32) local.get 0))"),
        ("previous initialization", "(module (type $t (func)) (func (param (ref $t)) (local (ref $t)) local.get 0 local.set 1) (func (local (ref $t)) local.get 0 drop))"),
    ] {
        let bytes = wat::parse_str(wat).expect("encodable fixture");
        assert!(Module::new(name, &bytes).is_err(), "{name}");
    }
    let bytes = wat::parse_str(
        "(module (func (param i32) (result i32) local.get 0)
         (func (param f64) (result f64) local.get 0)
         (func) (func (result i64) i64.const 9))",
    )
    .unwrap();
    Module::new("independent signatures", &bytes).expect("each function is valid");
}

#[test]
fn safe_loading_rejects_invalid_code_before_instantiation() {
    let cases = [
        ("wrong result", "(module (func (result i32) f32.const 1))"),
        ("missing operand", "(module (func i32.add drop))"),
        ("unknown local", "(module (func local.get 0 drop))"),
        ("final supertype", "(module (type $f (func)) (type (sub $f (func))))"),
        ("function equality", "(module (type $f (func)) (func (param (ref null $f)) local.get 0 local.get 0 ref.eq drop))"),
        ("function equality after bottom", "(module (type $f (func)) (func (param (ref null $f)) unreachable local.get 0 ref.eq drop))"),
        ("invalid constant", "(module (global i32 (f32.const 0)))"),
    ];
    for (name, wat) in cases {
        // WAT encoding deliberately does not establish semantic validity.
        let bytes = wat::parse_str(wat).expect("encodable fixture");
        assert!(Module::new(name, &bytes).is_err(), "{name}");
        for &tier in Tier::ALL {
            let engine = Engine::new(Config::new().tier(tier)).unwrap();
            assert!(
                Instance::new(&engine, &bytes, &[]).is_err(),
                "{tier:?}: {name}"
            );
        }
    }
}

/// Whether the function body `body` is valid in a module with a few types,
/// `$a` and `$b` being arrays that differ in their elements, and `$sub` a
/// subtype of `$a`.
fn accepts(body: &str) -> bool {
    let wat = format!(
        "(module
          (type $a (sub (array (mut i32)))) (type $b (array (mut i64)))
          (type $sub (sub $a (array (mut i32))))
          (type $s (struct (field (mut i32)))) (type $f (func))
          (func (param $a (ref null $a)) (param $b (ref null $b)) (param $sub (ref null $sub))
            (param $s (ref null $s)) (param $f (ref null $f)) (param $any anyref)
            {body}))"
    );
    let bytes = wat::parse_str(wat).expect("encodable fixture");
    Module::new("operands", &bytes).is_ok()
}

#[test]
fn array_set_checks_all_its_operands() {
    for body in [
        "(array.set $a (local.get $a) (i32.const 0) (i32.const 1))",
        "(array.set $a (local.get $sub) (i32.const 0) (i32.const 1))",
        "(array.set $a (ref.null none) (i32.const 0) (i32.const 1))",
        "unreachable array.set $a",
        "unreachable (i32.const 1) array.set $a",
    ] {
        assert!(accepts(body), "{body}");
    }
    for body in [
        "(array.set $a (local.get $b) (i32.const 0) (i32.const 1))",
        "(array.set $b (local.get $a) (i32.const 0) (i64.const 1))",
        "(array.set $sub (local.get $a) (i32.const 0) (i32.const 1))",
        "(array.set $a (local.get $s) (i32.const 0) (i32.const 1))",
        "(array.set $a (local.get $f) (i32.const 0) (i32.const 1))",
        "(array.set $a (local.get $any) (i32.const 0) (i32.const 1))",
        "(array.set $a (i32.const 0) (i32.const 0) (i32.const 1))",
        "(array.set $a (local.get $a) (i64.const 0) (i32.const 1))",
        "(array.set $a (local.get $a) (i32.const 0) (i64.const 1))",
        "unreachable (local.get $b) (i32.const 0) (i32.const 1) array.set $a",
    ] {
        assert!(!accepts(body), "{body}");
    }
}

#[test]
fn array_fill_takes_the_value_before_the_count() {
    for body in [
        "(array.fill $a (local.get $a) (i32.const 0) (i32.const 1) (i32.const 2))",
        "(array.fill $b (local.get $b) (i32.const 0) (i64.const 1) (i32.const 2))",
        "unreachable (i64.const 1) (i32.const 2) array.fill $b",
    ] {
        assert!(accepts(body), "{body}");
    }
    for body in [
        "(array.fill $b (local.get $b) (i32.const 0) (i32.const 1) (i64.const 2))",
        "(array.fill $b (local.get $b) (i64.const 0) (i64.const 1) (i32.const 2))",
        "(array.fill $b (local.get $a) (i32.const 0) (i64.const 1) (i32.const 2))",
        "unreachable (i32.const 1) (i64.const 2) array.fill $b",
    ] {
        assert!(!accepts(body), "{body}");
    }
}

#[test]
fn casts_and_tests_stay_within_a_hierarchy() {
    for (operand, target, valid) in [
        ("$a", "(ref $sub)", true),
        ("$any", "(ref $s)", true),
        ("$s", "(ref $a)", true),
        ("$a", "(ref null i31)", true),
        ("$f", "(ref $f)", true),
        ("$f", "(ref null nofunc)", true),
        ("$f", "(ref $s)", false),
        ("$f", "(ref null any)", false),
        ("$s", "(ref $f)", false),
        ("$any", "(ref null func)", false),
        ("$s", "(ref extern)", false),
        ("$f", "(ref null 99)", false),
    ] {
        for op in ["ref.test", "ref.cast"] {
            let body = format!("(drop ({op} {target} (local.get {operand})))");
            assert_eq!(accepts(&body), valid, "{body}");
        }
    }
}

#[test]
fn conversions_take_only_their_own_side_and_keep_nullability() {
    for (body, valid) in [
        ("(drop (extern.convert_any (local.get $any)))", true),
        ("(drop (extern.convert_any (local.get $s)))", true),
        ("(drop (any.convert_extern (extern.convert_any (local.get $s))))", true),
        ("(drop (extern.convert_any (local.get $f)))", false),
        ("(drop (any.convert_extern (local.get $s)))", false),
        ("(drop (any.convert_extern (local.get $any)))", false),
        ("(local $x (ref extern)) (local.set $x (extern.convert_any (ref.i31 (i32.const 1))))", true),
        ("(local $x (ref extern)) (local.set $x (extern.convert_any (local.get $any)))", false),
        ("(local $x (ref any)) (local.set $x (any.convert_extern (extern.convert_any (ref.i31 (i32.const 1)))))", true),
        ("(local $x (ref any)) unreachable any.convert_extern local.set $x", true),
    ] {
        assert_eq!(accepts(body), valid, "{body}");
    }
}

#[test]
fn types_named_in_a_body_must_exist() {
    for body in [
        "(drop (ref.null 99))",
        "unreachable (select (result (ref null 99))) drop",
        "(drop (block (result anyref) (br_on_cast 0 anyref (ref null 99) (local.get $any))))",
        "(drop (block (result anyref) (br_on_cast_fail 0 anyref (ref null 99) (local.get $any))))",
    ] {
        assert!(!accepts(body), "{body}");
    }
    assert!(!is_valid("(global anyref (ref.null 99))"));
    let select = "(drop (select (result (ref $s)) (ref.as_non_null (local.get $s))
        (ref.as_non_null (local.get $s)) (i32.const 0)))";
    assert!(accepts(select), "{select}");
}

#[test]
fn packed_fields_are_read_with_a_sign() {
    for (field, get, valid) in [
        ("i32", "struct.get", true),
        ("i32", "struct.get_s", false),
        ("i32", "struct.get_u", false),
        ("i8", "struct.get", false),
        ("i8", "struct.get_s", true),
        ("i16", "struct.get_u", true),
    ] {
        let fields = format!(
            "(type $s (struct (field {field})))
             (func (param (ref $s)) (result i32) ({get} $s 0 (local.get 0)))"
        );
        assert_eq!(is_valid(&fields), valid, "{fields}");
    }
}

/// Whether the module with these fields is valid.
fn is_valid(fields: &str) -> bool {
    let bytes = wat::parse_str(format!("(module {fields})")).expect("encodable fixture");
    Module::new("fields", &bytes).is_ok()
}

#[test]
fn call_indirect_needs_a_table_of_functions() {
    for op in ["call_indirect", "return_call_indirect"] {
        let through = |table: &str| {
            is_valid(&format!(
                "(type $f (func)) (type $s (struct)) (type $a (array i32))
                 (table 1 {table}) (func ({op} (type $f) (i32.const 0)))"
            ))
        };
        assert!(through("funcref"));
        assert!(through("(ref null $f)"));
        assert!(through("nullfuncref"));
        for table in ["(ref null $s)", "(ref null $a)", "externref", "anyref"] {
            assert!(!through(table), "{op} {table}");
        }
    }
}

#[test]
fn only_types_with_defaults_can_be_made_from_defaults() {
    for (types, defaults) in [
        (
            "(type $s (struct (field i32 i8 f64 anyref))) (type $a (array funcref))",
            true,
        ),
        ("(type $s (struct)) (type $a (array i16))", true),
        (
            "(type $s (struct (field i32 (ref any)))) (type $a (array (ref func)))",
            false,
        ),
    ] {
        for (ty, make) in [
            ("$s", "(struct.new_default $s)"),
            ("$a", "(array.new_default $a (i32.const 1))"),
        ] {
            let body = format!("{types} (func (drop {make}))");
            let global = format!("{types} (global (ref {ty}) {make})");
            assert_eq!(is_valid(&body), defaults, "{body}");
            assert_eq!(is_valid(&global), defaults, "{global}");
        }
    }
}

#[test]
fn reference_equality_accepts_gc_types_and_polymorphic_stack() {
    for wat in [
        "(module (type $s (struct)) (func (param (ref null $s)) (result i32) local.get 0 local.get 0 ref.eq))",
        "(module (type $a (array i32)) (func (param (ref null $a)) (result i32) local.get 0 local.get 0 ref.eq))",
        "(module (func (result i32) unreachable ref.eq))",
    ] {
        let bytes = wat::parse_str(wat).unwrap();
        Module::new("valid equality", &bytes).expect("valid reference equality");
    }
}

#[test]
fn prevalidated_loading_owns_input_and_keeps_link_checks() {
    let mut bytes = wat::parse_str(
        r#"(module
            (import "host" "required" (func))
            (func (export "answer") (result i32) i32.const 42))"#,
    )
    .unwrap();
    Module::new("validate", &bytes).expect("establish validity of these exact bytes");
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        // SAFETY: Module::new validated these same bytes above. They have not
        // been modified, and semantic validity does not depend on the engine.
        let module = unsafe { Module::new_unchecked("trusted", &bytes) }.unwrap();
        let mut world = RuntimeWorld::new();
        let error = world.instantiate(&engine, module, &[]).unwrap_err();
        assert!(error.error().is_unlinkable());
    }

    bytes =
        wat::parse_str("(module (func (export \"answer\") (result i32) i32.const 42))").unwrap();
    let module = Module::new("owned input", &bytes).unwrap();
    bytes.fill(0);
    drop(bytes);
    let mut instance = Instance::from_module(&Engine::with_defaults(), module, &[]).unwrap();
    assert_eq!(
        instance.invoke("answer", &[]).unwrap(),
        vec![Value::I32(42)]
    );
}

/// A module large enough to be validated on several threads reports the error
/// that validating it in order finds first.
#[test]
fn large_modules_report_the_first_error_in_function_order() {
    const FUNCTIONS: usize = 400;
    const FAULTS: [&str; 3] = [
        "local.get 9 drop",
        "i32.const 1 f32.const 1 i32.add drop",
        "global.get 7 drop",
    ];
    // Long enough that later faults are reached before the first one is.
    let body = "(local.set 0 (i32.add (local.get 0) (i32.const 77)))".repeat(60);
    let module = |faults: &[(usize, &str)], other: &str| {
        let functions: String = (0..FUNCTIONS)
            .map(|index| {
                let fault = faults.iter().find(|&&(at, _)| at == index);
                let fault = fault.map_or("", |&(_, code)| code);
                format!("(func (param i32) {body} {fault})")
            })
            .collect();
        wat::parse_str(format!("(module {functions} {other})")).unwrap()
    };
    let mut messages = std::collections::BTreeSet::new();
    let mut check = |faults: &[(usize, &str)], other: &str| {
        let bytes = module(faults, other);
        assert!(bytes.len() > 100_000);
        let expected = Module::new("main", &bytes).err();
        messages.insert(expected.as_ref().map(|error| error.to_string()));
        for &tier in Tier::ALL {
            for parallel in [true, false] {
                let config = Config::new().tier(tier).parallel_compilation(parallel);
                let engine = Engine::new(config).unwrap();
                let actual = Instance::new(&engine, &bytes, &[]).err();
                assert_eq!(actual, expected, "{tier:?} {parallel} {faults:?} {other}");
            }
        }
    };
    check(&[], "");
    for first in [0, 1, 7, FUNCTIONS / 2, FUNCTIONS - 2] {
        for rotation in 0..FAULTS.len() {
            let faults: Vec<_> = (0..FAULTS.len())
                .map(|n| (first + n * 3, FAULTS[(rotation + n) % FAULTS.len()]))
                .filter(|&(at, _)| at < FUNCTIONS)
                .collect();
            check(&faults, "");
        }
    }
    // Faults outside the bodies: before them in the order of checks, and after.
    check(&[(5, FAULTS[0])], "(type $f (func)) (type (sub $f (func)))");
    check(&[(5, FAULTS[0])], "(global i32 (f32.const 0))");
    check(&[], "(global i32 (f32.const 0))");
    assert!(messages.len() > FAULTS.len(), "{messages:?}");
}

/// Every kind of export shares one set of names.
#[test]
fn an_export_name_is_used_once() {
    let kinds = [
        "(func 0)",
        "(table 0)",
        "(memory 0)",
        "(global 0)",
        "(tag 0)",
    ];
    let module = |exports: String| {
        let wat = format!(
            "(module (func) (table 1 funcref) (memory 1) (global i32 (i32.const 0)) (tag) {exports})"
        );
        Module::new("exports", &wat::parse_str(wat).unwrap())
    };
    for first in kinds {
        for second in kinds {
            let exports = |name| format!(r#"(export "a" {first}) (export "{name}" {second})"#);
            assert!(module(exports("b")).is_ok(), "{first} {second}");
            assert!(module(exports("a")).is_err(), "{first} {second}");
        }
    }
}
