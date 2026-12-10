use glrmask::{ErrorKind, Expr, Grammar, Module, Vocab};

#[test]
fn syntax_error_message_has_location() {
    let e = Grammar::from_glrm("start s nt s = )").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Syntax);
    assert!(e.to_string().contains("line 1, column"));
}

#[test]
fn caller_errors_are_invalid_input() {
    let grammar = Grammar::from_glrm("start s extern token E nt s = E").unwrap();
    assert_eq!(Module::new(&grammar, &Vocab::new(vec![(0, b"a".to_vec())]).unwrap()).bind("missing", glrmask::TokenSet::new([0u32])).unwrap_err().kind(), ErrorKind::InvalidInput);
    let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
    assert_eq!(grammar.compile(&vocab).unwrap_err().kind(), ErrorKind::InvalidInput);
    let mut grammar = Module::new(&grammar, &vocab);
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
fn invalid_saved_bytes_are_serialization_error() {
    assert_eq!(Module::load(&[1, 2, 3], &Vocab::new(vec![(0, b"a".to_vec())]).unwrap()).unwrap_err().kind(), ErrorKind::Serialization);
}

#[test]
fn error_kind_is_copy_and_hash() {
    let kind = ErrorKind::Syntax;
    let set = std::collections::HashSet::from([kind]);
    assert!(set.contains(&kind));
}
