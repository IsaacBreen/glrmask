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
    let mut grammar = Module::new(&grammar);
    grammar.bind("E", glrmask::TokenSet::new([0u32])).unwrap();
    assert_eq!(grammar.bind("E", glrmask::TokenSet::new([0u32])).unwrap_err().kind(), ErrorKind::InvalidInput);
}

#[test]
fn compiling_with_an_unbound_extern_has_its_own_kind() {
    let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
    for strategy in [MaskStrategy::AUTO, MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let options = CompileOptions::default().mask_strategy(strategy.clone());
        for kind in ["token", "grammar"] {
            let grammar = Grammar::from_glrm(&format!("start s extern {kind} E nt s = E")).unwrap();
            let module = Module::new(&grammar);
            let mut precompiled = module.clone();
            precompiled.precompile_with(&vocab, options.clone()).unwrap();
            for error in [
                grammar.compile_with(&vocab, options.clone()).unwrap_err(),
                module.compile_with(&vocab, options.clone()).unwrap_err(),
                precompiled.compile_with(&vocab, options.clone()).unwrap_err(),
            ] {
                assert_eq!(error.kind(), ErrorKind::UnboundExtern, "{strategy:?} {kind}: {error}");
                assert!(error.to_string().starts_with("extern \"E\" is unbound"), "{error}");
            }
        }
    }
}

#[test]
fn an_error_names_the_externs_around_the_part_that_failed() {
    let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
    let host = |name: &str| Module::new(&Grammar::from_glrm(&format!("start s extern grammar {name} nt s = \"a\" {name}")).unwrap());
    let dead = Grammar::from_glrm("start s nt s = \"a\" s").unwrap();
    let mut inner = host("inner");
    inner.bind("inner", Expr::sequence([Expr::literal("a"), Expr::from(&dead)])).unwrap();
    let mut outer = host("outer");
    outer.bind("outer", &inner).unwrap();
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let options = CompileOptions::default().mask_strategy(strategy.clone());
        for (mut module, place) in [
            (Module::new(&dead), None),
            (inner.clone(), Some("(in the part bound to extern \"inner\")")),
            (outer.clone(), Some("(in the part bound to extern \"outer\" > \"inner\")")),
        ] {
            for error in [
                module.compile_with(&vocab, options.clone()).unwrap_err(),
                module.precompile_with(&vocab, options.clone()).unwrap_err(),
            ] {
                let message = error.to_string();
                assert_eq!(error.kind(), ErrorKind::Compilation, "{message}");
                match place {
                    Some(place) => assert!(message.ends_with(place), "{strategy:?}: {message}"),
                    None => assert!(!message.contains("bound to extern"), "{strategy:?}: {message}"),
                }
            }
        }
    }
}

#[test]
fn a_constraint_that_cannot_be_a_part_says_what_to_bind_instead() {
    let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec())]).unwrap();
    let host = Grammar::from_glrm("start root extern grammar child nt root = child").unwrap();
    let compile = |part: Expr, options: &CompileOptions| {
        let mut module = Module::new(&host);
        module.bind("child", part).unwrap();
        module.compile_with(&vocab, options.clone())
    };
    // The reductions of `s` run in a circle.
    let grammar = Grammar::from_glrm("start s nt s = s s \"b\"? | \"a\"").unwrap();
    let strategies = [MaskStrategy::AUTO, MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE]
        .map(|strategy| CompileOptions::default().mask_strategy(strategy));
    let [static_part, _, dynamic_part] = strategies.clone().map(|options| grammar.compile_with(&vocab, options).unwrap());
    for options in strategies {
        let error = compile(Expr::from(&dynamic_part), &options).unwrap_err();
        let message = error.to_string();
        assert_eq!(error.kind(), ErrorKind::StrategyUnsupported, "{message}");
        assert!(message.contains("bind its grammar instead, or compile it with the default strategy"), "{message}");
        assert!(message.ends_with("(in the part bound to extern \"child\")"), "{message}");
        assert!(!message.contains("; try "), "{message}");
        for value in [Expr::from(&grammar), Expr::from(&static_part)] {
            let mut state = compile(value, &options).unwrap().start();
            assert!([0, 0, 1].into_iter().all(|id| state.commit_token(id)) && state.is_accepting());
        }
    }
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
    assert_eq!(Module::load(&[1, 2, 3], None).unwrap_err().kind(), ErrorKind::Serialization);
}

#[test]
fn error_kind_is_copy_and_hash() {
    let kind = ErrorKind::Syntax;
    let set = std::collections::HashSet::from([kind]);
    assert!(set.contains(&kind));
}
