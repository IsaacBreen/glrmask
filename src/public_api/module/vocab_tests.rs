//! Loading decodes the precompiled work, and compile reuses it.
use super::*;

fn vocab() -> Vocab {
    Vocab::from_entries_unchecked(vec![
        (0, b"x".to_vec()), (1, b"a".to_vec()), (2, b"b".to_vec()),
        (3, b"y".to_vec()), (4, b"xay".to_vec()), (5, b"ab".to_vec()),
    ])
}

#[test]
fn load_then_compile_builds_nothing() {
    let vocab = vocab();
    let options = CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::ParserDwa);
    let mut module = Module::new(&Grammar::from_ebnf(r#"start ::= "a" "b""#).unwrap(), &vocab);
    module.precompile_with(options.clone()).unwrap();
    assert_eq!(static_build_probe::builds(&module), 1);

    let loaded = Module::load(&module.save(), &vocab).unwrap();
    assert!(loaded.node.prepared.contains_key(&Engine::ParserDwa.key()));
    let compiled = loaded.compile_inner_with(options).unwrap();
    assert!(!compiled.uses_dynamic_runtime(), "the loaded static work must be used");
    for engine in [Engine::ParserDwa, Engine::MergedTokenTrie, Engine::TokenTrie] {
        assert_eq!(static_build_probe::builds_for(&loaded, engine), 0, "{engine:?} was built again after load");
    }
}

#[test]
fn a_loaded_child_keeps_the_module_vocabulary() {
    let vocab = vocab();
    let mut child = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap(), &vocab);
    child.precompile().unwrap();
    let mut host = Module::new(
        &Grammar::from_glrm("glrm 1; start start; extern grammar child; nt start = \"x\" child \"y\";").unwrap(),
        &vocab,
    );
    host.bind("child", child).unwrap();
    let loaded = Module::load(&host.save(), &vocab).unwrap();
    for part in loaded.index().unwrap() {
        assert!(same_vocab(&part.vocab, &vocab));
    }
}
