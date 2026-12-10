//! A Module is created for one vocabulary. Public API only.
use glrmask::{CompileOptions, ErrorKind, Expr, Grammar, MaskStrategy, Module, TokenSet, Vocab};

const HOST: &str = "glrm 1; start s; extern grammar child; nt s = \"a\" child;";

fn vocab() -> Vocab {
    Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec()), (2, b"ab".to_vec())]).unwrap()
}

// Same IDs, one token's bytes differ.
fn other_vocab() -> Vocab {
    Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec()), (2, b"ba".to_vec())]).unwrap()
}

fn host(vocab: &Vocab) -> Module {
    Module::new(&Grammar::from_glrm(HOST).unwrap(), vocab)
}

fn child() -> Grammar {
    Grammar::from_ebnf("start ::= \"b\"").unwrap()
}

#[test]
fn bind_rejects_a_constraint_for_another_vocabulary() {
    let constraint = child().compile(&other_vocab()).unwrap();
    let error = host(&vocab()).bind("child", &constraint).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::VocabMismatch);
    assert!(error.to_string().contains("\"child\""), "{error}");
}

#[test]
fn bind_rejects_a_constraint_for_another_vocabulary_inside_an_expr() {
    let constraint = child().compile(&other_vocab()).unwrap();
    let expr = Expr::sequence([Expr::literal("b"), Expr::from(&constraint)]);
    let error = host(&vocab()).bind("child", expr).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::VocabMismatch);
    assert!(error.to_string().contains("\"child\""), "{error}");
}

#[test]
fn bind_rejects_a_module_for_another_vocabulary() {
    let other = Module::new(&child(), &other_vocab());
    let error = host(&vocab()).bind("child", &other).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::VocabMismatch);

    let expr = Expr::choice([Expr::from(&other), Expr::literal("b")]);
    let error = host(&vocab()).bind("child", expr).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::VocabMismatch);
}

#[test]
fn bind_accepts_parts_for_an_equal_vocabulary() {
    // Two Vocab values with the same tokens are the same vocabulary.
    let constraint = child().compile(&vocab()).unwrap();
    let mut module = host(&vocab());
    module.bind("child", &constraint).unwrap();
    let mut precompiled = Module::new(&child(), &vocab());
    precompiled.precompile().unwrap();
    let mut other = host(&vocab());
    other.bind("child", Expr::sequence([Expr::from(&precompiled)])).unwrap();
    assert_eq!(
        module.compile().unwrap().start().mask(),
        other.compile().unwrap().start().mask(),
    );
}

#[test]
fn token_sets_are_not_checked_against_the_vocabulary() {
    let grammar = Grammar::from_glrm("glrm 1; start s; extern token end; nt s = \"a\" end;").unwrap();
    let mut module = Module::new(&grammar, &vocab());
    module.bind("end", TokenSet::new([7])).unwrap();
}

#[test]
fn load_rejects_another_vocabulary() {
    let mut module = host(&vocab());
    module.bind("child", child()).unwrap();
    module.precompile().unwrap();
    let error = Module::load(&module.save(), &other_vocab()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::VocabMismatch);
}

#[test]
fn save_without_precompile_records_the_vocabulary() {
    let module = host(&vocab());
    let bytes = module.save();
    assert_eq!(Module::load(&bytes, &other_vocab()).unwrap_err().kind(), ErrorKind::VocabMismatch);
    let mut loaded = Module::load(&bytes, &vocab()).unwrap();
    loaded.bind("child", child()).unwrap();
    loaded.compile().unwrap();
}

#[test]
fn load_then_compile_matches_the_saved_module() {
    let mut module = host(&vocab());
    module.bind("child", child()).unwrap();
    module.precompile().unwrap();
    let loaded = Module::load(&module.save(), &vocab()).unwrap();
    assert_eq!(
        loaded.compile().unwrap().start().mask(),
        module.compile().unwrap().start().mask(),
    );
}

#[test]
fn a_copy_keeps_the_vocabulary() {
    let mut base = host(&vocab());
    base.precompile().unwrap();
    let mut copy = base.clone();
    let error = copy.bind("child", child().compile(&other_vocab()).unwrap()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::VocabMismatch);
    copy.bind("child", child()).unwrap();
    assert_eq!(
        copy.compile().unwrap().start().mask(),
        Grammar::from_glrm("glrm 1; start s; nt s = \"a\" \"b\";").unwrap().compile(&vocab()).unwrap().start().mask(),
    );
}

#[test]
fn grammar_compile_equals_module_compile() {
    let grammar = child();
    assert_eq!(
        grammar.compile(&vocab()).unwrap().start().mask(),
        Module::new(&grammar, &vocab()).compile().unwrap().start().mask(),
    );
}

#[test]
fn precompiling_one_module_leaves_others_from_the_same_grammar_untouched() {
    let grammar = Grammar::from_glrm(HOST).unwrap();
    let mut a = Module::new(&grammar, &vocab());
    let b = Module::new(&grammar, &other_vocab());
    let (b_before, plain) = (b.save(), Module::new(&grammar, &vocab()).save());
    a.precompile_with(CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS)).unwrap();
    assert_ne!(a.save(), plain);
    assert_eq!(b.save(), b_before);
    assert_eq!(Module::new(&grammar, &vocab()).save(), plain);
    assert_eq!(Module::load(&b.save(), &vocab()).unwrap_err().kind(), ErrorKind::VocabMismatch);
    let mut b = Module::load(&b.save(), &other_vocab()).unwrap();
    b.bind("child", child()).unwrap();
    b.compile().unwrap();
}

#[test]
fn one_grammar_serves_two_vocabularies() {
    // A grammar's module snapshot must not leak one vocabulary into another module.
    let grammar = child();
    let a = Module::new(&grammar, &vocab());
    let b = Module::new(&grammar, &other_vocab());
    assert_eq!(
        Module::load(&a.save(), &other_vocab()).unwrap_err().kind(),
        ErrorKind::VocabMismatch,
    );
    Module::load(&b.save(), &other_vocab()).unwrap();
    let mut host_b = host(&other_vocab());
    host_b.bind("child", &grammar).unwrap();
    host_b.compile().unwrap();
}
