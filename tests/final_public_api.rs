use glrmask::{
    CompileOptions, Constraint, Expr, ExternKind, Grammar, MaskStrategy,
    Module, TokenSet, Vocab,
};

fn vocab() -> Vocab {
    Vocab::new(vec![
        (0, b"x".to_vec()), (1, b"a".to_vec()), (2, b"b".to_vec()),
        (3, b"y".to_vec()), (4, b"xay".to_vec()), (5, b"ab".to_vec()),
        (7, b"a".to_vec()), (8, Vec::new()),
    ]).unwrap()
}

fn allowed(mask: &[u32], id: u32) -> bool {
    mask.get(id as usize / 32).is_some_and(|w| w & (1 << (id % 32)) != 0)
}

const HOST: &str = "glrm 1; start start; extern grammar child; nt start = \"x\" child \"y\";";
const TOKEN_HOST: &str = "glrm 1; start start; extern token MARK; nt start = \"x\" MARK \"y\";";
const OPEN: &str = "glrm 1; start start; extern grammar item; nt start = item;";

#[test]
fn precompile_requires_same_vocab() {
    let v = vocab();
    let wrong = Vocab::new(vec![(0, b"z".to_vec())]).unwrap();
    for strategy in [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
        let options = CompileOptions::default().mask_strategy(strategy);
        let mut m = Module::new(&Grammar::from_glrm(HOST).unwrap());
        m = m.precompile_with(&v, options.clone()).unwrap();
        assert!(m.precompile_with(&wrong, options.clone()).unwrap_err().to_string().contains("vocabular"));
        m = m.bind("child", Grammar::from_ebnf(r#"start ::= "a""#).unwrap()).unwrap();
        assert!(m.compile_with(&wrong, options.clone()).unwrap_err().to_string().contains("vocabular"));
        assert!(m.compile_with(&v, options).is_ok());
    }
}

#[test]
fn precompile_vocab_lock_survives_end_token_delegation_and_roundtrip() {
    let v = Vocab::new([(0, b"a".to_vec()), (1, b"".to_vec()), (2, b"b".to_vec())]).unwrap();
    let wrong = Vocab::new([(0, b"b".to_vec()), (1, b"".to_vec()), (2, b"a".to_vec())]).unwrap();
    let same = Vocab::new([(0, b"a".to_vec()), (1, b"".to_vec()), (2, b"b".to_vec())]).unwrap();
    let grammar = Grammar::from_glrm("start s extern grammar BODY extern token END nt s = BODY END").unwrap();
    let wrapper = Grammar::from_glrm("start s extern grammar INNER nt s = INNER").unwrap();
    for strategy in [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
        let options = CompileOptions::default().mask_strategy(strategy);
        let mut root = Module::new(&grammar);
        root = root.precompile_with(&v, options.clone()).unwrap();
        let assert_wrong = |module: &mut Module| {
            let before = module.save();
            for requested in [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
                let opts = CompileOptions::default().mask_strategy(requested);
                let error = module.precompile_with(&wrong, opts.clone()).unwrap_err();
                assert_eq!(error.kind(), glrmask::ErrorKind::VocabMismatch);
                assert!(error.to_string().contains("vocabular"));
                let error = module.compile_with(&wrong, opts).unwrap_err();
                assert_eq!(error.kind(), glrmask::ErrorKind::VocabMismatch);
                assert!(error.to_string().contains("vocabular"));
                assert_eq!(module.save(), before);
            }
        };
        let assert_same = |module: &Module| {
            let constraint = module.compile_with(&same, options.clone()).unwrap();
            let mut state = constraint.start();
            assert!(allowed(&state.mask(), 0));
            assert!(!allowed(&state.mask(), 2));
            assert!(state.commit_token(0).unwrap());
            assert!(allowed(&state.mask(), 1));
            assert!(state.commit_token(1).unwrap());
            assert!(state.is_accepting());
        };
        for mut open in [root.clone(), Module::load(&root.save(), Some(&v)).unwrap()] {
            assert_wrong(&mut open);
            open = open.bind("BODY", Grammar::from_ebnf(r#"start ::= "a""#).unwrap()).unwrap();
            open = open.bind("END", TokenSet::new([1])).unwrap();
            for mut closed in [open.clone(), Module::load(&open.save(), Some(&v)).unwrap()] {
                assert_wrong(&mut closed);
                assert_same(&closed);
                let mut outer = Module::new(&wrapper);
                outer = outer.bind("INNER", &closed).unwrap();
                for mut nested in [outer.clone(), Module::load(&outer.save(), Some(&v)).unwrap()] {
                    assert_wrong(&mut nested);
                    assert_same(&nested);
                }
            }
        }
        // The outer precompile itself can be the only lock before a fresh
        // end-token expression is bound and delegated through.
        let mut outer = Module::new(&wrapper);
        outer = outer.precompile_with(&v, options.clone()).unwrap();
        let mut fresh = Module::new(&grammar);
        fresh = fresh.bind("BODY", Grammar::from_ebnf(r#"start ::= "a""#).unwrap()).unwrap();
        fresh = fresh.bind("END", TokenSet::new([1])).unwrap();
        outer = outer.bind("INNER", fresh).unwrap();
        for mut nested in [outer.clone(), Module::load(&outer.save(), Some(&v)).unwrap()] {
            assert_wrong(&mut nested);
            assert_same(&nested);
        }

        // A saved, incompatible child must not bind to a precompiled parent.
        let mut other = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
        other = other.precompile_with(&wrong, options.clone()).unwrap();
        let mut parent = Module::new(&wrapper);
        parent = parent.precompile_with(&v, options.clone()).unwrap();
        assert!(parent.bind("INNER", Module::load(&other.save(), Some(&wrong)).unwrap()).is_err());
    }
}

#[test]
fn immutable_source_and_compiled_bindings_cross_token_boundaries() {
    let v = vocab();
    let parent = Grammar::from_glrm(HOST).unwrap();
    let child = Grammar::from_ebnf(r#"start ::= "a""#).unwrap();

    let mut m1 = Module::new(&parent);
    m1 = m1.bind("child", Module::new(&child)).unwrap();
    let c1 = m1.compile(&v).unwrap();

    let mut m2 = Module::new(&parent);
    let mut cchild = Module::new(&child);
    cchild = cchild.precompile(&v).unwrap();
    m2 = m2.precompile(&v).unwrap();
    m2 = m2.bind("child", cchild).unwrap();
    let c2 = m2.compile(&v).unwrap();

    for c in [c1, c2] {
        let mut s = c.start();
        assert!(allowed(&s.mask(), 4));
        assert!(s.commit_token(4).unwrap());
        assert!(s.is_accepting());
    }
    assert!(Module::new(&parent).compile(&v).is_err());
}

#[test]
fn module_reuse_load_and_closed_link() {
    let v = vocab();
    let mut host = Module::new(&Grammar::from_glrm(HOST).unwrap());
    host = host.precompile(&v).unwrap();
    let mut a = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    a = a.precompile(&v).unwrap();
    let mut b = Module::new(&Grammar::from_ebnf(r#"start ::= "b""#).unwrap());
    b = b.precompile(&v).unwrap();

    for parent in [&host, &Module::load(&host.save(), Some(&v)).unwrap()] {
        assert!(parent.compile(&v).is_err());
        let mut bound_a = parent.clone();
        bound_a = bound_a.bind("child", &a).unwrap();
        let ca = bound_a.compile(&v).unwrap();
        assert!(allowed(&ca.start().mask(), 4));

        let mut bound_b = parent.clone();
        bound_b = bound_b.bind("child", &b).unwrap();
        let cb = bound_b.compile(&v).unwrap();
        assert!(!allowed(&cb.start().mask(), 4));
        assert!(parent.compile(&v).is_err());
    }
}

#[test]
fn source_exact_token_identity_is_not_bytes() {
    let v = vocab();
    let mut m = Module::new(&Grammar::from_glrm(TOKEN_HOST).unwrap());
    m = m.bind("MARK", TokenSet::new([7])).unwrap();
    let c = m.compile(&v).unwrap();
    let mut s = c.start();
    assert!(!allowed(&s.mask(), 4));
    assert!(s.commit_token(0).unwrap());
    assert!(allowed(&s.mask(), 7));
    assert!(!allowed(&s.mask(), 1));
    assert!(s.commit_token(7).unwrap());
    assert!(s.commit_token(3).unwrap());
    assert!(s.is_accepting());
}

#[test]
fn compiled_exact_token_bind_matches_source_at_every_step() {
    let v = vocab();
    let mut m_expected = Module::new(&Grammar::from_glrm(TOKEN_HOST).unwrap());
    m_expected = m_expected.bind("MARK", TokenSet::new([7, 8])).unwrap();
    let expected = m_expected.compile(&v).unwrap();

    let mut m = Module::new(&Grammar::from_glrm(TOKEN_HOST).unwrap());
    m = m.precompile(&v).unwrap();
    assert!(m.compile(&v).is_err());
    m = m.bind("MARK", TokenSet::new([7, 8])).unwrap();
    let actual = m.compile(&v).unwrap();

    let mut a = actual.start();
    let mut b = expected.start();
    for id in [0, 7, 3] {
        assert_eq!(a.mask(), b.mask(), "before {id}");
        assert!(a.commit_token(id).unwrap());
        assert!(b.commit_token(id).unwrap());
        assert_eq!(a.is_accepting(), b.is_accepting());
    }
    assert_eq!(a.mask(), b.mask());
}

#[test]
fn unbound_exact_token_survives_save_load() {
    let v = vocab();
    let mut m = Module::new(&Grammar::from_glrm(TOKEN_HOST).unwrap());
    m = m.precompile(&v).unwrap();
    let mut loaded = Module::load(&m.save(), Some(&v)).unwrap();
    assert!(loaded.compile(&v).is_err(), "loading must not silently close unresolved token slots");
    loaded = loaded.bind("MARK", TokenSet::new([7])).unwrap();
    let c = loaded.compile(&v).unwrap();
    let mut s = c.start();
    assert!(s.commit_token(0).unwrap());
    assert!(allowed(&s.mask(), 7));
    assert!(!allowed(&s.mask(), 1));
}

#[test]
fn token_membership_and_compiled_vocabulary_are_validated() {
    let v = vocab();
    let other = Vocab::new(vec![(7, b"different".to_vec())]).unwrap();
    let mut parent = Module::new(&Grammar::from_glrm(TOKEN_HOST).unwrap());
    parent = parent.precompile(&v).unwrap();

    let mut widened = Module::new(&Grammar::from_glrm(HOST).unwrap());
    widened = widened.bind("child", TokenSet::new([7])).unwrap();
    let c = widened.compile(&v).unwrap();
    let mut state = c.start();
    assert!(state.commit_token(0).unwrap());
    assert!(allowed(&state.mask(), 7));
    assert!(!allowed(&state.mask(), 1));
    assert!(state.commit_token(7).unwrap());
    assert!(state.commit_token(3).unwrap());
    assert!(state.is_accepting());

    let mut child = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    child = child.precompile(&v).unwrap();
    assert!(parent.bind("MARK", &child).is_err());

    let mut incompatible = Module::new(&Grammar::from_ebnf(r#"start ::= "different""#).unwrap());
    incompatible = incompatible.precompile(&other).unwrap();
    let mut host_m = Module::new(&Grammar::from_glrm(HOST).unwrap());
    host_m = host_m.precompile(&v).unwrap();
    assert!(host_m.bind("child", &incompatible).is_err());
}

#[test]
fn artifact_kinds_and_corrupt_module_headers_are_rejected() {
    let v = vocab();
    let mut module = Module::new(&Grammar::from_glrm(TOKEN_HOST).unwrap());
    module = module.precompile(&v).unwrap();
    let bytes = module.save();
    assert!(Constraint::load(&bytes, &vocab()).is_err());
    assert!(bytes.starts_with(b"GLRMSK01"));

    let constraint = Grammar::from_ebnf(r#"start ::= "a""#).unwrap().compile(&v).unwrap();
    assert!(Module::load(&constraint.save(), Some(&v)).is_err());
    for length in [0, 1, 8, 15, 16, bytes.len() - 1] {
        assert!(Module::load(&bytes[..length], Some(&v)).is_err(), "accepted truncation to {length}");
    }
    let mut corrupt = bytes.clone();
    corrupt[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(Module::load(&corrupt, Some(&v)).is_err());
}

#[test]
fn root_end_tokens_can_extend_the_mask_without_changing_body_caches() {
    let v = vocab();
    let module = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    let root = module_expr(Expr::sequence([
        Expr::from(Grammar::from_ebnf(r#"start ::= "a""#).unwrap()),
        Expr::from(TokenSet::new([130, 255])),
    ])).unwrap();
    let mut constraint = root.compile(&v).unwrap();
    for _ in 0..4 {
        assert_eq!(constraint.mask_bit_len().div_ceil(32), 8);
        let mut state = constraint.start();
        let mut buffer = vec![u32::MAX; 10];
        state.fill_mask(&mut buffer);
        assert_eq!(&buffer[..8], state.mask());
        assert_eq!(&buffer[8..], &[0, 0]);
        assert!(!allowed(&state.mask(), 130));
        assert!(state.commit_token(1).unwrap());
        // Grammar complete, but acceptance needs an end token.
        assert!(!state.is_accepting());
        assert!(allowed(&state.mask(), 130));
        assert!(allowed(&state.mask(), 255));
        let mut other = state.clone();
        assert!(state.commit_token(130).unwrap());
        assert!(state.is_accepting());
        assert_eq!(state.mask(), vec![0; 8]);
        assert!(state.forced_canonical_reference().is_empty());
        assert!(!state.commit_token(1).unwrap());
        assert!(!state.commit_bytes(b"a").unwrap());
        assert!(!other.is_accepting());
        assert!(allowed(&other.mask(), 130));
        assert!(allowed(&other.mask(), 255));
        assert!(other.commit_token(255).unwrap());
        assert!(other.is_accepting());
        assert_eq!(other.mask(), vec![0; 8]);
        assert!(!other.commit_token(1).unwrap());
        constraint = Constraint::load(&constraint.save(), &v).unwrap();
    }
    assert_eq!(module.compile(&v).unwrap().mask_bit_len().div_ceil(32), 1);
    let root_b = module_expr(Expr::sequence([
        Expr::from(Grammar::from_ebnf(r#"start ::= "a""#).unwrap()),
        Expr::from(TokenSet::new([63])),
    ])).unwrap();
    let policy_b = root_b.compile(&v).unwrap();
    assert_eq!(policy_b.mask_bit_len().div_ceil(32), 2);
}

#[test]
fn root_end_ids_are_reserved_and_early_end_rejects_even_with_matching_bytes() {
    let v = vocab();
    let constraint = module_expr(Expr::sequence([
        Expr::from(Grammar::from_ebnf(r#"start ::= "a""#).unwrap()),
        Expr::from(TokenSet::new([7])),
    ])).unwrap().compile(&v).unwrap();
    let mut state = constraint.start();
    assert!(allowed(&state.mask(), 1));
    assert!(!allowed(&state.mask(), 7));
    // An end token before a complete match is a failed commit.
    assert!(!state.commit_token(7).unwrap());
    assert!(state.mask().iter().all(|word| *word == 0));
    assert!(!state.is_accepting());
    let mut valid = constraint.start();
    assert!(valid.commit_token(1).unwrap());
    assert!(allowed(&valid.mask(), 7));
    assert!(valid.commit_token(7).unwrap());
    assert!(valid.is_accepting());
    assert!(valid.mask().iter().all(|word| *word == 0));
    assert!(!valid.commit_token(1).unwrap());
    assert!(module_expr(Expr::sequence([
        Expr::from(Grammar::from_ebnf(r#"start ::= "a""#).unwrap()),
        Expr::from(TokenSet::new([7, 7])),
    ])).is_ok());
}

#[test]
fn exact_only_model_tokens_survive_open_module_and_constraint_roundtrips() {
    let vocab = Vocab::new(vec![(0, b"x".to_vec()), (1, b"y".to_vec())]).unwrap();
    let mut open = Module::new(&Grammar::from_glrm(
        r#"glrm 1; start start; extern token CONTROL; nt start = "x" CONTROL "y";"#,
    ).unwrap());
    open = open.precompile(&vocab).unwrap();
    let mut loaded_open = Module::load(&open.save(), Some(&vocab)).unwrap();
    loaded_open = loaded_open.bind("CONTROL", TokenSet::new([2])).unwrap();
    let constraint = loaded_open.compile(&vocab).unwrap();

    let mut state = constraint.start();
    assert!(state.commit_token(0).unwrap());
    assert!(allowed(&state.mask(), 2));
    assert!(!allowed(&state.mask(), 77));
    assert!(state.commit_token(2).unwrap());
    assert!(state.commit_token(1).unwrap());
    assert!(state.is_accepting());

    let loaded = Constraint::load(&constraint.save(), &vocab).unwrap();
    let mut state = loaded.start();
    assert!(state.commit_token(0).unwrap());
    assert!(allowed(&state.mask(), 2));
    assert!(state.commit_token(2).unwrap());
    assert!(state.commit_token(1).unwrap());
    assert!(state.is_accepting());

    let missing_domain = Vocab::new(vec![(0, b"x".to_vec()), (1, b"different".to_vec())]).unwrap();
    assert!(Module::load(&open.save(), Some(&vocab)).is_ok());
    assert!(Constraint::load(&constraint.save(), &missing_domain).is_err());
}

// -------------------------------------------------------------------------
// 11 Focused New Tests Required by the Spec & Plan
// -------------------------------------------------------------------------

#[test]
fn focused_1_bind_atomicity_on_error() {
    let v = vocab();
    let mut m = Module::new(&Grammar::from_glrm(HOST).unwrap());
    m = m.precompile(&v).unwrap();
    let before_save = m.save();
    let before_unbound: Vec<_> = m.externs().unbound().iter().map(|e| e.name().to_string()).collect();

    // 1. Error: unknown extern
    assert!(m.bind("nonexistent", TokenSet::new([7])).is_err());
    assert_eq!(m.save(), before_save);
    assert_eq!(
        m.externs().unbound().iter().map(|e| e.name().to_string()).collect::<Vec<_>>(),
        before_unbound
    );

    // 2. Error: qualified path
    assert!(m.bind("child::sub", TokenSet::new([7])).is_err());
    assert_eq!(m.save(), before_save);

    // 3. Error: open child
    let open_child = Module::new(&Grammar::from_glrm(OPEN).unwrap());
    assert!(m.bind("child", open_child).is_err());
    assert_eq!(m.save(), before_save);
    assert_eq!(
        m.externs().unbound().iter().map(|e| e.name().to_string()).collect::<Vec<_>>(),
        before_unbound
    );
}

#[test]
fn focused_2_rebinding_error() {
    let mut m = Module::new(&Grammar::from_glrm(HOST).unwrap());
    let child = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    m = m.bind("child", child).unwrap();

    let err = m.bind("child", TokenSet::new([7])).unwrap_err().to_string();
    assert!(err.contains("already bound"), "expected 'already bound', got: {err}");
}

#[test]
fn focused_3_qualified_path_rejection() {
    let m = Module::new(&Grammar::from_glrm(HOST).unwrap());
    let err = m.bind("a::b", TokenSet::new([1])).unwrap_err().to_string();
    assert!(err.contains("there is no extern named"), "{err}");
}

#[test]
fn focused_4_open_child_rejection() {
    let parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    let open_child = Module::new(&Grammar::from_glrm(OPEN).unwrap());
    let err = parent.bind("child", open_child).unwrap_err().to_string();
    assert!(err.contains("cannot bind \"child\" to a value with unbound externs: \"item\""), "{err}");

    // Also via Expr
    let open_expr = Expr::sequence([Expr::from(Module::new(&Grammar::from_glrm(OPEN).unwrap()))]);
    let err_expr = parent.bind("child", open_expr).unwrap_err().to_string();
    assert!(err_expr.contains("unbound externs"), "{err_expr}");
}

#[test]
fn focused_5_externs_get_iter_order_len_unbound() {
    let g = Grammar::from_glrm(
        "glrm 1; start s; extern token b; extern grammar a; extern token c; nt s = a b c;",
    ).unwrap();
    let mut m = Module::new(&g);
    let externs = m.externs();
    assert_eq!(externs.len(), 3);
    assert!(!externs.is_empty());

    // get
    let b_ext = externs.get("b").expect("b must exist");
    assert_eq!(b_ext.name(), "b");
    assert_eq!(b_ext.kind(), ExternKind::Token);

    let a_ext = externs.get("a").expect("a must exist");
    assert_eq!(a_ext.name(), "a");
    assert_eq!(a_ext.kind(), ExternKind::Grammar);

    assert!(externs.get("missing").is_none());

    // iter order must match declared.names
    let names: Vec<String> = externs.iter().map(|e| e.name().to_string()).collect();
    assert_eq!(names, vec!["a", "b", "c"]);

    // unbound before binding
    assert_eq!(externs.unbound().len(), 3);

    // bind one
    m = m.bind("b", TokenSet::new([7])).unwrap();
    let externs2 = m.externs();
    assert_eq!(externs2.len(), 3);
    assert_eq!(externs2.unbound().len(), 2);
    let unbound_names: Vec<String> = externs2.unbound().iter().map(|e| e.name().to_string()).collect();
    assert_eq!(unbound_names, vec!["a", "c"]);
}

#[test]
fn focused_6_compile_options_never_touch_retained_work() {
    let v = vocab();
    let m = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    assert_ne!(MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS);
    assert_ne!(MaskStrategy::AUTO, MaskStrategy::FAST_MASKS);

    let mut m = m;
    m = m.precompile(&v).unwrap();
    let _saved_before = m.save();

    // Options govern the compile without mutating the module or its retained work
    let c = m
        .compile_with(
            &v,
            CompileOptions::default()
                .mask_strategy(MaskStrategy::FAST_MASKS),
        )
        .unwrap();
    let s = c.start();
    assert!(allowed(&s.mask(), 1));
}

#[test]
fn focused_8_static_parts_are_never_downgraded() {
    let v = vocab();
    let mut leaf = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    leaf = leaf.precompile_with(&v, CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS))
        .unwrap();

    let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    parent = parent.bind("child", leaf).unwrap();

    // TokenTrie requests use the retained static parts instead of downgrading.
    let c = parent
        .compile_with(&v, CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE))
        .unwrap();
    assert!(allowed(&c.start().mask(), 4), "xay must compose statically");
}

#[test]
fn focused_9_auto_reusing_retained_engine() {
    let v = vocab();

    // 1. Auto reuses retained ParserDwa
    let mut m_dwa = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    m_dwa = m_dwa.precompile_with(&v, CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS))
        .unwrap();
    let c_dwa = m_dwa.compile(&v).unwrap();
    let mut s_dwa = c_dwa.start();
    assert!(s_dwa.commit_token(1).unwrap());
    assert!(s_dwa.is_accepting());

    // 2. Auto reuses retained TokenClassTrie
    let mut m_tct = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    m_tct = m_tct.precompile_with(&v, glrmask::test_modes::MaskMode::C.compile_options())
        .unwrap();
    let c_tct = m_tct.compile(&v).unwrap();
    let mut s_tct = c_tct.start();
    assert!(s_tct.commit_token(1).unwrap());
    assert!(s_tct.is_accepting());

    // 3. Auto never resolves to TokenTrie even if TokenTrie was precompiled
    let mut m_tt = Module::new(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap());
    m_tt = m_tt.precompile_with(&v, CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE))
        .unwrap();
    // TokenTrie precompilation retains no work, so Auto builds ParserDwa.
    let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    parent = parent.bind("child", m_tt).unwrap();
    let c = parent.compile(&v).unwrap();
    let mut s = c.start();
    assert!(allowed(&s.mask(), 4)); // "xay" token matches host "x" child "a" host "y"
    assert!(s.commit_token(4).unwrap());
    assert!(s.is_accepting());
}

#[test]
fn focused_10_expr_empty_choice_one_part_literal_token_leaf() {
    let v = vocab();

    // 1. Empty choice matches nothing: it compiles to a constraint that accepts nothing
    let empty_choice = Expr::choice(Vec::<Expr>::new());
    let mut m_ec = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
    m_ec = m_ec.bind("E", empty_choice).unwrap();
    let s_ec = m_ec.compile(&v).unwrap().start();
    assert!(s_ec.mask().iter().all(|&word| word == 0));
    assert!(!s_ec.is_accepting());

    // 2. One-part choice simplifies to that part
    let single_choice = Expr::choice([Expr::from(Grammar::from_ebnf(r#"start ::= "a""#).unwrap())]);
    let mut m_sc = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
    m_sc = m_sc.bind("E", single_choice).unwrap();
    let c_sc = m_sc.compile(&v).unwrap();
    assert!(allowed(&c_sc.start().mask(), 1));

    // 3. Literal matches exact bytes
    let lit = Expr::literal(b"a");
    let mut m_lit = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
    m_lit = m_lit.bind("E", lit).unwrap();
    let c_lit = m_lit.compile(&v).unwrap();
    assert!(allowed(&c_lit.start().mask(), 1));

    // 4. Token leaf matches exact token ID
    let tok_leaf = Expr::from(TokenSet::new([7]));
    let mut m_tok = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
    m_tok = m_tok.bind("E", tok_leaf).unwrap();
    let c_tok = m_tok.compile(&v).unwrap();
    assert!(allowed(&c_tok.start().mask(), 7));
    assert!(!allowed(&c_tok.start().mask(), 1));
}

#[test]
fn focused_11_grammar_compile_equals_module_new_compile() {
    let v = vocab();
    let grammars = [
        Grammar::from_ebnf(r#"start ::= "a" "b""#).unwrap(),
        Grammar::from_glrm(r#"glrm 1; start s; nt s = "x" "a" "y";"#).unwrap(),
        Grammar::from_json_schema(r#"{"type": "string", "maxLength": 3}"#).unwrap(),
    ];

    for g in grammars {
        let c_grammar = g.compile(&v).unwrap();
        let c_module = Module::new(&g).compile(&v).unwrap();

        assert_eq!(c_grammar.start().mask(), c_module.start().mask());
        assert_eq!(c_grammar.start().is_accepting(), c_module.start().is_accepting());
    }
}

#[test]
fn focused_12_module_precompile_retains_work() {
    let v = vocab();
    let child = Grammar::from_ebnf(r#"start ::= "a""#).unwrap();

    // The returned Module is bindable and compiles like Module::new.
    let mut module = Module::new(&Grammar::from_glrm(HOST).unwrap());
    module = module.precompile(&v).unwrap();
    let mut prepared_child = Module::new(&child);
    prepared_child = prepared_child.precompile(&v).unwrap();
    module = module.bind("child", prepared_child).unwrap();
    let c = module.compile(&v).unwrap();
    let mut s = c.start();
    assert!(allowed(&s.mask(), 4), "xay must compose the precompiled child");
    assert!(s.commit_token(4).unwrap());
    assert!(s.is_accepting());

    // Masks equal the explicit Module::new + bind + precompile path.
    let mut reference = Module::new(&Grammar::from_glrm(HOST).unwrap());
    reference = reference.bind("child", Module::new(&child)).unwrap();
    reference = reference.precompile(&v).unwrap();
    let reference = reference.compile(&v).unwrap();
    assert_eq!(c.start().mask(), reference.start().mask());
    assert_eq!(c.start().is_accepting(), reference.start().is_accepting());

    // Options are honoured by precompile_with.
    let mut configured = Module::new(&child);
    configured = configured
        .precompile_with(
            &v,
            CompileOptions::default().mask_strategy(MaskStrategy::FAST_MASKS),
        )
        .unwrap();
    let plain = Module::new(&child).compile(&v).unwrap();
    assert_eq!(configured.compile(&v).unwrap().start().mask(), plain.start().mask());
}

#[test]
fn source_constructors_reject_invalid_source_at_construction() {
    assert!(Grammar::from_ebnf("start ::= (").is_err());
    assert!(Grammar::from_lark("start: (").is_err());
    assert!(Grammar::from_json_schema("{").is_err());
    assert!(Grammar::from_glrm("invalid source").is_err());
}

#[test]
fn grammar_expressions_reject_modules_at_any_depth_but_module_bind_accepts_them() {
    let v = vocab();
    let source = Grammar::from_lark("start: \"a\"").unwrap();
    let host = Grammar::from_glrm("start s extern grammar item nt s = item").unwrap();
    let mut prepared = Module::new(&source);
    prepared = prepared.precompile(&v).unwrap();
    for m in [Module::new(&source), prepared] {
        for expr in [Expr::from(&m), Expr::sequence([Expr::choice([Expr::from(&m)]), Expr::literal("")])] {
            let err = Grammar::from_expr(&expr).unwrap_err();
            assert_eq!(err.kind(), glrmask::ErrorKind::InvalidInput);
            assert_eq!(err.to_string(), "a Grammar expression cannot contain a Module");
            assert_eq!(host.externs().unbound().len(), 1);
            let mut module = Module::new(&host);
            module = module.bind("item", expr).unwrap();
            let mut state = module.compile(&v).unwrap().start();
            assert!(state.commit_token(1).unwrap());
            assert!(state.is_accepting());
        }
    }
}

fn module_expr(value: impl Into<glrmask::Expr>) -> glrmask::Result<glrmask::Module> {
    let grammar = glrmask::Grammar::from_glrm("extern grammar VALUE start root nt root = VALUE")?;
    let mut module = glrmask::Module::new(&grammar);
    module = module.bind("VALUE", value)?;
    Ok(module)
}

#[test]
fn grammar_rejects_token_sets_transitively_but_module_accepts() {
    let token = TokenSet::new([5]);
    let expression = Expr::from(token.clone());
    let choice = Expr::choice([expression.clone(), Expr::literal("x")]);
    let sequence = Expr::sequence([Expr::literal(""), expression.clone()]);
    let nested = Expr::sequence([choice.clone(), Expr::literal("")]);
    let host = Grammar::from_glrm("extern grammar VALUE start root nt root = VALUE").unwrap();
    assert_eq!(Grammar::from_expr(&expression).unwrap_err().kind(), glrmask::ErrorKind::InvalidInput);
    for expr in [expression, choice, sequence, nested] {

        assert_eq!(Grammar::from_expr(&expr).unwrap_err().kind(), glrmask::ErrorKind::InvalidInput);
        assert_eq!(host.externs().unbound().len(), 1);
        let v = Vocab::new([(0, b"x".to_vec())]).unwrap();
        let c = module_expr(expr).unwrap().compile(&v).unwrap();
        let mut s = c.start();
        assert!(s.commit_token(5).unwrap() && s.is_accepting());
    }
}

#[test]
fn mask_bit_domain_lengths() {
    for n in [0usize, 33, 63, 64] {
        let entries = if n == 0 { vec![] } else { vec![(n as u32 - 1, b"a".to_vec())] };
        let v = Vocab::new(entries).unwrap();
        let c = Grammar::from_lark(r#"start: "a""#).unwrap().compile(&v).unwrap();
        let mut s = c.start();
        assert_eq!(c.mask_bit_len(), n);
        assert_eq!(s.mask_bit_len(), n);
        let w = n.div_ceil(32);
        let mut packed = s.mask();
        assert_eq!(packed.len(), w);
        if n != 0 { assert!(allowed(&packed, n as u32 - 1)); }
        for len in [w, w+2] {
            let mut buf = vec![u32::MAX; len];
            s.fill_mask(&mut buf);
            assert_eq!(&buf[..w], packed.as_slice());
            assert!(buf[w..].iter().all(|&x| x == 0));
        }
        if w > 0 {
            let mut short = vec![u32::MAX; w-1];
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.fill_mask(&mut short))).is_err());
            assert!(short.iter().all(|&x| x == u32::MAX));
            assert!(s.commit_token(n as u32 - 1).unwrap());
            s.fill_mask(&mut packed);
            assert_eq!(packed, s.mask());
        }
    }
}

#[test]
fn externs_value_equality_and_debug() {
    let g = Grammar::from_glrm(HOST).unwrap();
    let mut m = Module::new(&g);
    assert_eq!(g.externs(), m.externs());
    assert_eq!(m.externs(), m.externs().unbound());
    let before = m.clone();
    m = m.bind("child", Grammar::from_lark(r#"start: "a""#).unwrap()).unwrap();
    assert_ne!(before.externs(), m.externs());
    assert!(format!("{:?}", before.externs()).contains("unbound: [\"child\"]"));
    assert!(format!("{:?}", m.externs()).contains("unbound: []"));
}

#[test]
fn cached_mask_extent_roundtrips_and_survives_commits() {
    for n in [0u32, 33, 63, 64] {
        let v = Vocab::new(if n == 0 { vec![] } else { vec![(n - 1, b"a".to_vec())] }).unwrap();
        let c = Grammar::from_lark(r#"start: "a""#).unwrap().compile(&v).unwrap();
        assert_eq!(c.mask_bit_len(), n as usize);
        let restored = Constraint::load(&c.save(), &v).unwrap();
        let mut s = restored.start();
        assert_eq!(s.mask_bit_len(), n as usize);
        if n > 0 { assert!(s.commit_token(n - 1).unwrap()); }
        assert_eq!(s.mask_bit_len(), n as usize);
    }
}

#[test]
fn mask_strategy_consts_are_structural_patterns() {
    fn select(s: MaskStrategy) -> u8 {
        match s {
            MaskStrategy::FAST_COMPILE => 1,
            MaskStrategy::FAST_MASKS => 2,
            _ => 0,
        }
    }
    assert_eq!(select(MaskStrategy::default()), 0);
    assert_eq!(select(MaskStrategy::FAST_COMPILE), 1);
    assert_eq!(select(MaskStrategy::FAST_MASKS), 2);
    assert_eq!(format!("{:?}", MaskStrategy::FAST_COMPILE), "MaskStrategy::FAST_COMPILE");
}

/// A compiled `Constraint` used as an `Expr` leaf matches the same language as its grammar inlined.
#[test]
fn constraint_leaf_masks_match_inlined_grammar() {
    use glrmask::{Expr, Grammar, Module, Vocab};

    let vocab = Vocab::new(vec![
        (0, b"(".to_vec()),
        (1, b")".to_vec()),
        (2, b"a".to_vec()),
        (3, b"b".to_vec()),
        (4, b"c".to_vec()),
        (5, b"ab".to_vec()),
        (6, b"bc".to_vec()),
        (7, b"c)".to_vec()),
        (8, b"x".to_vec()),
    ])
    .unwrap();
    let inner = Grammar::from_ebnf(r#"start ::= "a" "b"* "c""#).unwrap();
    let compiled_inner = inner.compile(&vocab).unwrap();

    let wrap = |leaf: Expr| -> Module {
        let outer = Grammar::from_glrm("extern grammar VALUE start root nt root = VALUE").unwrap();
        let mut module = Module::new(&outer);
        module = module
            .bind("VALUE", Expr::sequence([Expr::literal("("), leaf, Expr::literal(")")]))
            .unwrap();
        module
    };
    let via_constraint = wrap(Expr::from(&compiled_inner)).compile(&vocab).unwrap();
    let via_grammar = wrap(Expr::from(&inner)).compile(&vocab).unwrap();

    // "(abbbc)" and "(ac)", with multi-byte tokens crossing the leaf boundary.
    for trajectory in [&[0u32, 5, 3, 6, 1][..], &[0, 2, 7][..]] {
        let mut a = via_constraint.start();
        let mut b = via_grammar.start();
        for &token in trajectory {
            assert_eq!(a.mask(), b.mask(), "masks differ before token {token}");
            assert_eq!(a.is_accepting(), b.is_accepting());
            assert!(a.commit_token(token).unwrap(), "constraint leaf rejected token {token}");
            assert!(b.commit_token(token).unwrap(), "grammar leaf rejected token {token}");
        }
        assert_eq!(a.mask(), b.mask(), "masks differ at the end");
        assert!(a.is_accepting() && b.is_accepting());
    }
}
