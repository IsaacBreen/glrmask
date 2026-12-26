use glrmask::{CompileOptions, ErrorKind, Expr, Grammar, MaskStrategy, Module, Vocab};

#[test]
fn syntax_error_message_has_location() {
    let e = Grammar::from_glrm("start s nt s = )").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Syntax);
    assert!(e.to_string().contains("line 1, column"));
}

#[test]
fn caller_errors_are_invalid_input() {
    let grammar = Grammar::from_glrm("start s extern token E nt s = E").unwrap();
    assert_eq!(Module::new(&grammar).bind("missing", glrmask::TokenSet::new([0u32])).unwrap_err().kind(), ErrorKind::InvalidInput);
    let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
    assert_eq!(grammar.compile(&vocab).unwrap_err().kind(), ErrorKind::InvalidInput);
    let mut grammar = Module::new(&grammar);
    grammar.bind("E", glrmask::TokenSet::new([0u32])).unwrap();
    assert_eq!(grammar.bind("E", glrmask::TokenSet::new([0u32])).unwrap_err().kind(), ErrorKind::InvalidInput);
}

#[test]
fn nested_expression_is_a_resource_limit() {
    let mut expr = Expr::literal("a");
    for _ in 0..70 { expr = Expr::sequence([expr]); }
    assert_eq!(Grammar::from_expr(&expr).unwrap_err().kind(), ErrorKind::ResourceLimit);
}

#[test]
fn an_expression_of_any_size_can_be_bound_and_dropped() {
    let grammar = Grammar::from_glrm("start s extern grammar child nt s = child").unwrap();
    let x = Expr::literal("x");
    let deep = (0..200_000).fold(x.clone(), |inner, _| Expr::sequence([x.clone(), inner]));
    // 2^60 literals, 61 parts.
    let shared = (0..60).fold(x, |inner, _| Expr::choice([inner.clone(), inner]));
    for expr in [deep, shared] {
        assert_eq!(Grammar::from_expr(&expr).unwrap_err().kind(), ErrorKind::ResourceLimit);
        assert_eq!(Module::new(&grammar).bind("child", expr).unwrap_err().kind(), ErrorKind::ResourceLimit);
    }
}

#[test]
fn a_source_that_is_nested_too_deep_is_a_resource_limit() {
    let nested = |open: &str, inner: &str, close: &str, levels| open.repeat(levels) + inner + &close.repeat(levels);
    let grammars = |levels| {
        let (parens, regex) = (nested("(", "\"x\"", ")", levels), nested("(", "x", ")", levels));
        let schema = nested(r#"{"items": "#, "{}", "}", levels);
        [
            Grammar::from_glrm(&format!("start s nt s = {parens}")),
            Grammar::from_glrm(&format!("start s t s = {parens}")),
            Grammar::from_glrm(&format!("start s t s = /{regex}/")),
            Grammar::from_glrm(&nested("start s grammar g { ", "start s nt s = \"x\"", " } nt s = g", levels)),
            Grammar::from_lark(&format!("start: {parens}")),
            Grammar::from_lark(&format!("start: /{regex}/")),
            Grammar::from_lark(&format!("start: %json {schema}")),
            Grammar::from_json_schema(&schema),
            Grammar::from_json_schema(&format!(r#"{{"pattern": "{regex}"}}"#)),
        ]
    };
    for (i, grammar) in grammars(20).into_iter().enumerate() {
        assert!(grammar.is_ok(), "source {i}: {}", grammar.unwrap_err());
    }
    for (i, grammar) in grammars(2000).into_iter().enumerate() {
        let error = grammar.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit, "source {i}: {error}");
    }
}

#[test]
fn invalid_saved_bytes_are_serialization_error() {
    assert_eq!(Module::load(&[1, 2, 3]).unwrap_err().kind(), ErrorKind::Serialization);
}

#[test]
fn error_kind_is_copy_and_hash() {
    let kind = ErrorKind::Syntax;
    let set = std::collections::HashSet::from([kind]);
    assert!(set.contains(&kind));
}

#[test]
fn an_extern_that_cannot_be_linked_points_to_fast_compile() {
    let vocab = Vocab::new([(0, b"a".to_vec()), (1, b"n".to_vec())]).unwrap();
    let list = Grammar::from_glrm(r#"extern grammar X start s nt s = i | s i nt i = "a" | "a" X | X"#).unwrap();
    let mut module = Module::new(&list);
    module.bind("X", Grammar::from_glrm(r#"start s nt s = "n""#).unwrap()).unwrap();
    let inline = Grammar::from_lark("start: item+\nitem: \"a\" | \"a\" j | j\nj: %json {\"enum\": [1]}\n").unwrap();
    for (module, name) in [(module, "extern \"X\""), (Module::new(&inline), "an inline %json schema")] {
        for strategy in [MaskStrategy::AUTO, MaskStrategy::FAST_MASKS] {
            let error = module.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::StrategyUnsupported, "{error}");
            assert!(error.to_string().contains(name) && error.to_string().contains("MaskStrategy::FAST_COMPILE takes it"), "{error}");
        }
        module.compile_with(&vocab, CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE)).unwrap();
    }
}
