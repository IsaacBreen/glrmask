//! Contracts settled for 1.0: rules that can never finish, grammars that match
//! nothing, exact strategies and the checked save envelope.
use glrmask::{CompileOptions, Constraint, ErrorKind, Expr, Grammar, MaskStrategy, Module, Vocab};

/// One token per byte value, so token ID = byte.
fn byte_vocab() -> Vocab {
    Vocab::new((0u32..256).map(|byte| (byte, vec![byte as u8]))).unwrap()
}

fn strategies() -> [MaskStrategy; 3] {
    [MaskStrategy::AUTO, MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE]
}

fn with(strategy: &MaskStrategy) -> CompileOptions {
    CompileOptions::default().mask_strategy(strategy.clone())
}

fn allowed(mask: &[u32], id: u32) -> bool {
    mask.get(id as usize / 32).is_some_and(|word| word >> (id % 32) & 1 == 1)
}

fn compile_error(grammar: &Grammar, strategy: &MaskStrategy) -> glrmask::Error {
    match grammar.compile_with(&byte_vocab(), with(strategy)) {
        Ok(_) => panic!("{strategy:?} compiled a grammar that should fail"),
        Err(error) => error,
    }
}

const GLRM_DEAD_RULE: &str = "start s\nnt s = \"a\" dead | \"b\"\nnt dead = \"x\" dead\n";

#[test]
fn glrm_rule_that_can_never_finish_fails_under_every_strategy() {
    let grammar = Grammar::from_glrm(GLRM_DEAD_RULE).unwrap();
    for strategy in strategies() {
        let error = compile_error(&grammar, &strategy);
        assert_eq!(error.kind(), ErrorKind::Compilation, "{strategy:?}: {error}");
        let message = error.to_string();
        assert!(
            message.contains("`dead`") && message.contains("can never finish"),
            "{strategy:?}: {message}"
        );
    }
}

#[test]
fn lark_rule_that_can_never_finish_fails() {
    let grammar = Grammar::from_lark("start: \"a\" dead | \"b\"\ndead: \"x\" dead\n").unwrap();
    for strategy in strategies() {
        let error = compile_error(&grammar, &strategy);
        assert_eq!(error.kind(), ErrorKind::Compilation, "{strategy:?}: {error}");
        assert!(error.to_string().contains("can never finish"), "{strategy:?}: {error}");
    }
}

#[test]
fn precompile_rejects_a_rule_that_can_never_finish() {
    let mut module = Module::new(&Grammar::from_glrm(GLRM_DEAD_RULE).unwrap());
    let error = module.precompile(&byte_vocab()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Compilation, "{error}");
}

#[test]
fn a_start_rule_that_can_never_finish_fails() {
    let grammar = Grammar::from_glrm("start s\nnt s = \"a\" s\n").unwrap();
    for strategy in strategies() {
        let error = compile_error(&grammar, &strategy);
        assert_eq!(error.kind(), ErrorKind::Compilation, "{strategy:?}: {error}");
        assert!(error.to_string().contains("can never finish"), "{strategy:?}: {error}");
    }
}

#[test]
fn a_rule_that_needs_itself_in_a_list_can_never_finish() {
    let error = |body: &str| {
        let source = format!("start s\nnt s = \"b\" | x\nnt x = \"a\" ({body})\n");
        Grammar::from_glrm(&source).unwrap().compile_with(&byte_vocab(), CompileOptions::default()).err().map(|error| error.to_string())
    };
    for body in ["\"c\" ~ (x)", "\"c\" ~ (\"b\" x)", "\"c\" ~ (x x*)", "\"c\" ~ (\"b\"{1,2} x{1,2})", "\"c\" ~+ (x)", "\"c\" ~+ (x*)", "\"c\" ~+ (x? x*)"] {
        assert!(error(body).is_some_and(|error| error.contains("rule `x` can never finish")), "{body}: {:?}", error(body));
    }
    for body in ["\"c\" ~ (x*)", "\"c\" ~ (x? x*)", "\"c\" ~ (\"b\" x*)", "\"c\" ~ (x? \"b\")", "\"c\" ~+ (x* \"b\"?)"] {
        assert_eq!(error(body), None, "{body}");
    }
}

fn assert_accepts_nothing(constraint: &Constraint, what: &str) {
    let state = constraint.start();
    assert!(state.mask().iter().all(|&word| word == 0), "{what}: mask not empty");
    assert!(!state.is_accepting(), "{what}: accepting");
}

#[test]
fn grammars_that_match_nothing_compile_and_accept_nothing() {
    let vocab = byte_vocab();
    let schema = Grammar::from_json_schema("false").unwrap();
    let empty = Grammar::from_expr(&Expr::choice(Vec::<Expr>::new())).unwrap();
    for (name, grammar) in [("schema false", schema), ("empty choice", empty)] {
        for strategy in strategies() {
            let constraint = grammar.compile_with(&vocab, with(&strategy)).unwrap();
            assert_accepts_nothing(&constraint, &format!("{name} {strategy:?}"));
        }
    }
    // A whole grammar bound to nothing through an extern slot.
    for strategy in strategies() {
        let mut module = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
        module.bind("E", Expr::choice(Vec::<Expr>::new())).unwrap();
        let constraint = module.compile_with(&vocab, with(&strategy)).unwrap();
        assert_accepts_nothing(&constraint, &format!("extern slot {strategy:?}"));
    }
}

#[test]
fn an_extern_slot_bound_to_an_empty_choice_is_a_dead_branch() {
    let vocab = byte_vocab();
    for strategy in strategies() {
        let mut module = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = \"x\" | E \"y\";").unwrap());
        module.bind("E", Expr::choice(Vec::<Expr>::new())).unwrap();
        let constraint = module.compile_with(&vocab, with(&strategy)).unwrap();
        let mut state = constraint.start();
        let mask = state.mask();
        assert!(allowed(&mask, u32::from(b'x')), "{strategy:?}");
        assert_eq!(mask.iter().map(|word| word.count_ones()).sum::<u32>(), 1, "{strategy:?}: only `x` allowed");
        assert!(!state.is_accepting(), "{strategy:?}");
        assert!(state.commit_token(u32::from(b'x')), "{strategy:?}");
        assert!(state.is_accepting(), "{strategy:?}");
        assert!(state.mask().iter().all(|&word| word == 0), "{strategy:?}: nothing after `x`");
    }
}

/// `loop` requires `x`, which is another `loop`: no finite instance. The schema
/// still matches booleans, and no strategy may allow an object to start.
const SCHEMA_DEAD_BRANCH: &str = r##"{
  "anyOf": [{"$ref": "#/$defs/loop"}, {"type": "boolean"}],
  "$defs": {"loop": {"type": "object", "properties": {"x": {"$ref": "#/$defs/loop"}},
                     "required": ["x"], "additionalProperties": false}}
}"##;

#[test]
fn json_schema_branch_with_no_finite_instance_is_pruned_with_the_same_masks() {
    let vocab = byte_vocab();
    let grammar = Grammar::from_json_schema(SCHEMA_DEAD_BRANCH).unwrap();
    let constraints: Vec<(MaskStrategy, Constraint)> = strategies()
        .into_iter()
        .map(|strategy| {
            let constraint = grammar.compile_with(&vocab, with(&strategy)).unwrap();
            (strategy, constraint)
        })
        .collect();
    for (strategy, constraint) in &constraints {
        let mask = constraint.start().mask();
        assert!(!allowed(&mask, b'{' as u32), "{strategy:?} allows an object that can never finish");
        assert!(allowed(&mask, b't' as u32) && allowed(&mask, b'f' as u32), "{strategy:?}");
    }
    let mut states: Vec<_> = constraints.iter().map(|(_, constraint)| constraint.start()).collect();
    for byte in b"true" {
        let first = states[0].mask();
        for (state, (strategy, _)) in states.iter().zip(&constraints) {
            assert_eq!(state.mask(), first, "{strategy:?} differs before {:?}", *byte as char);
        }
        for state in &mut states {
            assert!(state.commit_token(*byte as u32));
        }
    }
    assert!(states.iter().all(|state| state.is_accepting()));
}

#[test]
fn from_glrm_rejects_an_undefined_rule_at_once() {
    let error = Grammar::from_glrm("start s\nnt s = \"a\" missing\n").unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Syntax, "{error}");
    assert!(error.to_string().contains("`missing`"), "{error}");
}

#[test]
fn unsupported_but_valid_input_is_a_compilation_error() {
    // Valid JSON Schema that GLRMask doesn't support.
    let unique = Grammar::from_json_schema(r#"{"type":"array","uniqueItems":true}"#)
        .and_then(|grammar| grammar.compile(&byte_vocab()).map(|_| ()))
        .unwrap_err();
    assert_eq!(unique.kind(), ErrorKind::Compilation, "{unique}");
    // Malformed input stays `Syntax`.
    let malformed = Grammar::from_json_schema(r#"{"type":"array","uniqueItems":"yes"}"#)
        .and_then(|grammar| grammar.compile(&byte_vocab()).map(|_| ()))
        .unwrap_err();
    assert_eq!(malformed.kind(), ErrorKind::Syntax, "{malformed}");
    let broken = Grammar::from_json_schema("{").unwrap_err();
    assert_eq!(broken.kind(), ErrorKind::Syntax, "{broken}");
}

#[test]
fn explicit_strategies_never_switch() {
    // A grammar AUTO compiles; each explicit strategy either compiles it or
    // fails with `StrategyUnsupported`, never with another kind.
    for source in ["start s\nnt s = \"a\" s \"b\" | \"\"\n", "start s\nnt s = a | \"x\"\nnt a = s\n"] {
        let grammar = Grammar::from_glrm(source).unwrap();
        grammar.compile_with(&byte_vocab(), with(&MaskStrategy::AUTO)).unwrap();
        for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
            if let Err(error) = grammar.compile_with(&byte_vocab(), with(&strategy)) {
                assert_eq!(error.kind(), ErrorKind::StrategyUnsupported, "{strategy:?}: {error}");
            }
        }
    }
}

#[test]
fn saved_bytes_carry_a_checked_envelope() {
    let vocab = byte_vocab();
    let constraint = Grammar::from_glrm("start s\nnt s = \"ab\" | \"b\"\n").unwrap().compile(&vocab).unwrap();
    let bytes = constraint.save();
    assert!(bytes.starts_with(b"GLRMSK01"));
    let loaded = Constraint::load(&bytes, &vocab).unwrap();
    assert_eq!(loaded.start().mask(), constraint.start().mask());

    // Every single-byte change and every truncation is rejected before parsing.
    for index in 0..bytes.len() {
        let mut damaged = bytes.clone();
        damaged[index] ^= 0x10;
        let error = Constraint::load(&damaged, &vocab).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Serialization, "flip at {index}: {error}");
    }
    for length in 0..bytes.len() {
        let error = Constraint::load(&bytes[..length], &vocab).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Serialization, "truncated to {length}: {error}");
    }
    let mut extended = bytes.clone();
    extended.push(0);
    assert_eq!(Constraint::load(&extended, &vocab).unwrap_err().kind(), ErrorKind::Serialization);

    let module = Module::new(&Grammar::from_glrm("start s\nnt s = \"ab\"\n").unwrap());
    let module_bytes = module.save();
    assert!(module_bytes.starts_with(b"GLRMSK01"));
    assert!(Module::load(&module_bytes, Some(&vocab)).is_ok());
    // A constraint is not a module, and the other way round.
    assert_eq!(Module::load(&bytes, Some(&vocab)).unwrap_err().kind(), ErrorKind::Serialization);
    assert_eq!(Constraint::load(&module_bytes, &vocab).unwrap_err().kind(), ErrorKind::Serialization);
    for index in (0..module_bytes.len()).step_by(3) {
        let mut damaged = module_bytes.clone();
        damaged[index] ^= 0x01;
        assert_eq!(
            Module::load(&damaged, Some(&vocab)).unwrap_err().kind(),
            ErrorKind::Serialization,
            "module flip at {index}"
        );
    }
}
