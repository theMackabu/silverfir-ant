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
        #[cfg(sf_has_std)]
        {
            let parallel = Module::new_parallel("main", &bytes).err();
            assert_eq!(parallel, expected, "{faults:?} {other}");
        }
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

#[test]
fn constant_expressions_follow_the_subtype_rules() {
    let types = "(type $base (sub (struct (field i32)))) (type $more (sub $base (struct (field i32) (field i64))))
        (type $link (struct (field (ref null $base)))) (type $list (array (ref null $base)))
        (type $strict (array (ref func))) (func $f)";
    for (ty, expression, valid) in [
        (
            "(ref $link)",
            "(struct.new $link (struct.new_default $more))",
            true,
        ),
        ("(ref $link)", "(struct.new $link (ref.null none))", true),
        ("(ref $link)", "(struct.new $link (ref.null $link))", false),
        (
            "(ref $list)",
            "(array.new $list (struct.new_default $more) (i32.const 2))",
            true,
        ),
        (
            "(ref $list)",
            "(array.new $list (i32.const 2) (struct.new_default $more))",
            false,
        ),
        (
            "(ref $strict)",
            "(array.new_fixed $strict 1 (ref.func $f))",
            true,
        ),
        (
            "(ref $strict)",
            "(array.new_fixed $strict 1 (ref.null func))",
            false,
        ),
        (
            "(ref extern)",
            "(extern.convert_any (ref.i31 (i32.const 1)))",
            true,
        ),
        ("(ref extern)", "(extern.convert_any (ref.func $f))", false),
        (
            "(ref i31)",
            "(ref.i31 (i32.add (i32.const 1) (i32.const 2)))",
            true,
        ),
    ] {
        for place in [
            format!("(global {ty} {expression})"),
            format!("(elem {ty} (item {expression}))"),
        ] {
            assert_eq!(is_valid(&format!("{types} {place}")), valid, "{place}");
        }
    }
}

#[test]
fn segments_fit_an_existing_table() {
    for (fields, valid) in [
        ("(table 1 (ref func) (ref.func $f)) (elem (i32.const 0) func $f)", true),
        ("(table 1 (ref func) (ref.func $f)) (elem $e func $f) (func (table.init $e (i32.const 0) (i32.const 0) (i32.const 1)))", true),
        ("(table 1 (ref func) (ref.func $f)) (elem $e funcref (ref.func $f)) (func (table.init $e (i32.const 0) (i32.const 0) (i32.const 1)))", false),
        ("(elem (table 0) (i32.const 0) func)", false),
        ("(table 1 funcref) (elem (table 1) (i32.const 0) funcref)", false),
    ] {
        assert_eq!(is_valid(&format!("(func $f) {fields}")), valid, "{fields}");
    }
}

#[test]
fn equal_types_match_in_mutable_fields() {
    let declare = |second: &str| {
        is_valid(&format!(
            "(type $p (struct)) (type $q (struct)) (type $r (struct (field i32)))
             (type $a (sub (array (mut (ref null $p)))))
             (type (sub $a (array (mut (ref null {second})))))"
        ))
    };
    assert!(declare("$p"));
    assert!(declare("$q"));
    assert!(!declare("$r"));
    assert!(!declare("none"));
}

/// A module of these sections, each an id and its content.
fn sections(sections: &[(u8, &[u8])]) -> Vec<u8> {
    let mut bytes = b"\0asm\x01\0\0\0".to_vec();
    for (id, content) in sections {
        bytes.extend([*id, content.len() as u8]);
        bytes.extend(*content);
    }
    bytes
}

const TYPE: (u8, &[u8]) = (1, &[1, 0x60, 0, 0]);
const FUNCTION: (u8, &[u8]) = (3, &[1, 0]);
const DATA_COUNT: (u8, &[u8]) = (12, &[0]);
const CODE: (u8, &[u8]) = (10, &[1, 2, 0, 0x0b]);
const DATA: (u8, &[u8]) = (11, &[0]);

#[test]
fn the_data_count_comes_before_the_code() {
    let accepts = |list: &[(u8, &[u8])]| Module::new("sections", &sections(list)).is_ok();
    assert!(accepts(&[TYPE, FUNCTION, DATA_COUNT, CODE, DATA]));
    assert!(accepts(&[TYPE, FUNCTION, CODE, DATA]));
    assert!(!accepts(&[TYPE, FUNCTION, CODE, DATA_COUNT, DATA]));
    assert!(!accepts(&[TYPE, FUNCTION, CODE, DATA, DATA_COUNT]));
    assert!(!accepts(&[TYPE, FUNCTION, CODE, DATA_COUNT, CODE]));
    assert!(!accepts(&[TYPE, FUNCTION, DATA_COUNT, DATA, CODE]));
}

#[test]
fn array_data_needs_the_data_count() {
    // array.new_data 1 0 on an array of i8, dropped.
    let types: (u8, &[u8]) = (1, &[2, 0x60, 0, 0, 0x5e, 0x78, 0]);
    let code: (u8, &[u8]) = (10, &[1, 11, 0, 0x41, 0, 0x41, 0, 0xfb, 9, 1, 0, 0x1a, 0x0b]);
    let data: (u8, &[u8]) = (11, &[1, 1, 0]);
    let count: (u8, &[u8]) = (12, &[1]);
    let accepts = |list: &[(u8, &[u8])]| Module::new("data", &sections(list)).is_ok();
    assert!(accepts(&[types, FUNCTION, count, code, data]));
    assert!(!accepts(&[types, FUNCTION, code, data]));
}

#[test]
fn a_body_ends_with_its_last_end() {
    for (body, valid) in [
        (&[2, 0, 0x0b][..], true),
        (&[3, 0, 0x0b, 0x0b], false),
        (&[5, 0, 0x0b, 0x02, 0x40, 0x0b], false),
        (&[4, 0, 0x0b, 0x01, 0x0b], false),
    ] {
        let code = [&[1][..], body].concat();
        let bytes = sections(&[TYPE, FUNCTION, (10, &code)]);
        assert_eq!(Module::new("body", &bytes).is_ok(), valid, "{body:?}");
    }
}

#[test]
fn a_local_has_an_existing_type() {
    for (count, ty, valid) in [(1, 0, true), (0, 0, true), (1, 1, false), (0, 1, false)] {
        // One group of `count` locals of type (ref null `ty`).
        let code = [1, 5, 1, count, 0x63, ty, 0x0b];
        let bytes = sections(&[TYPE, FUNCTION, (10, &code)]);
        assert_eq!(
            Module::new("locals", &bytes).is_ok(),
            valid,
            "{count} of {ty}"
        );
    }
}

#[test]
fn a_segment_flag_is_compared_as_a_whole() {
    let table: (u8, &[u8]) = (4, &[1, 0x70, 0, 1]);
    for (flag, valid) in [
        (&[0][..], true),
        (&[0x80, 0x00], true),
        (&[0x80, 0x02], false),
    ] {
        let element = [&[1][..], flag, &[0x41, 0, 0x0b, 0]].concat();
        let bytes = sections(&[table, (9, &element)]);
        assert_eq!(Module::new("flag", &bytes).is_ok(), valid, "{flag:?}");
    }
}
