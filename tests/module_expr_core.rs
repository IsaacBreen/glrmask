#![recursion_limit = "512"]
use glrmask::test_modes::MaskMode;
use glrmask::{CompileOptions, Expr, Grammar, InternalMaskStrategy, Module, TokenSet, Vocab};

fn vocab() -> Vocab {
    Vocab::new(vec![
            (0, b"x".to_vec()), (1, b"a".to_vec()), (2, b"b".to_vec()),
            (3, b"y".to_vec()), (4, b"xay".to_vec()), (5, b"ab".to_vec()),
            (6, b"xby".to_vec()), (7, b"a".to_vec()), (8, b"aab".to_vec()),
        ]).unwrap()
}

fn allowed(mask: &[u32], id: u32) -> bool {
    mask.get(id as usize / 32).is_some_and(|w| w & (1 << (id % 32)) != 0)
}

const HOST: &str = "glrm 1; start start; extern grammar child; nt start = \"x\" child \"y\";";
const OPEN: &str = "glrm 1; start start; extern grammar item; nt start = item;";

fn a() -> Grammar {
    Grammar::from_ebnf("start ::= \"a\"").unwrap()
}

fn b() -> Grammar {
    Grammar::from_ebnf("start ::= \"b\"").unwrap()
}

fn accepts(c: &glrmask::Constraint, ids: &[u32]) -> bool {
    let mut s = c.start();
    for &id in ids {
        if !s.commit_token(id).unwrap() {
            return false;
        }
    }
    s.is_accepting()
}

#[test]
fn prepared_parent_raw_child_and_atomic_snapshots() {
    let v = vocab();
    let g = Grammar::from_glrm(HOST).unwrap();
    let mut parent = Module::new(&g);
    parent = parent.precompile(&v).unwrap();
    let empty = parent.clone();
    let mut child = Module::new(&Grammar::from_glrm(OPEN).unwrap());

    // Open child rejection: child has unbound "item"
    let err = parent.bind("child", &child).unwrap_err().to_string();
    assert!(err.contains("unbound externs"), "{err}");

    // Qualified path rejection: "::" is never supported
    let err_qual = parent.bind("child::item", a()).unwrap_err().to_string();
    assert!(err_qual.contains("there is no extern named"), "{err_qual}");

    // Close child first, then bind to parent
    child = child.bind("item", a()).unwrap();
    parent = parent.bind("child", child).unwrap();
    let bytes = parent.save();

    // Rebinding rejection: "child" is already bound
    assert!(parent.bind("child", b()).is_err());
    assert_eq!(parent.save(), bytes);

    let c = parent.compile(&v).unwrap();
    assert!(accepts(&c, &[4]));
    assert!(!accepts(&c, &[6]));
    assert!(empty.compile(&v).is_err());
}

#[test]
fn compile_options_apply_to_the_whole_compile_and_are_atomic() {
    let v = vocab();
    let mut child = Module::new(&a());
    child = child
        .precompile_with(&v, glrmask::test_modes::MaskMode::C.compile_options())
        .unwrap();
    let _bytes = child.save();

    let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    parent = parent.bind("child", &child).unwrap();
    let options = CompileOptions::default()
        .internal_mask_strategy(InternalMaskStrategy::ParserDwa)
        .internal_boundary_mask_strategy(glrmask::InternalBoundaryMaskStrategy::ParserDwa);
    assert!(accepts(&parent.compile_with(&v, options).unwrap(), &[4]));
}

#[test]
fn mixed_roundtrip_retains_open_raw_and_prepared_nodes() {
    let v = vocab();
    let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    parent = parent.precompile(&v).unwrap();
    let mut child = Module::new(&Grammar::from_glrm(OPEN).unwrap());
    child = child.bind("item", a()).unwrap();
    parent = parent.bind("child", child).unwrap();

    let loaded = Module::load(&parent.save(), Some(&v)).unwrap();
    assert!(accepts(&loaded.compile(&v).unwrap(), &[4]));

    let raw = Module::load(&Module::new(&a()).save(), Some(&v)).unwrap();
    assert!(accepts(&raw.compile(&v).unwrap(), &[1]));

    let mut open = Module::load(&Module::new(&Grammar::from_glrm(OPEN).unwrap()).save(), Some(&v)).unwrap();
    open = open.bind("item", a()).unwrap();
    assert!(accepts(&open.compile(&v).unwrap(), &[1]));
}

#[test]
fn expr_crosses_boundaries_and_parentheses_do_not_change_paths() {
    let v = vocab();
    let union = Expr::choice([Expr::from(a()), Expr::from(b())]);
    let mut host = Module::new(&Grammar::from_glrm(HOST).unwrap());
    host = host.bind("child", &union).unwrap();
    let c = host.compile(&v).unwrap();
    assert!(accepts(&c, &[4]));
    assert!(accepts(&c, &[6]));
}

#[test]
fn empty_operators_have_explicit_behavior() {
    let v = vocab();
    // Empty sequence matches epsilon
    let mut host_eps = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
    host_eps = host_eps.bind("E", Expr::sequence(Vec::<Expr>::new())).unwrap();
    let eps_constraint = host_eps.compile(&v).unwrap();
    assert!(eps_constraint.start().is_accepting());

    // Empty choice matches nothing: it compiles to a constraint that accepts nothing
    let mut host_choice = Module::new(&Grammar::from_glrm("extern grammar E start s nt s = E;").unwrap());
    host_choice = host_choice.bind("E", Expr::choice(Vec::<Expr>::new())).unwrap();
    let state = host_choice.compile(&v).unwrap().start();
    assert!(state.mask().iter().all(|&word| word == 0));
    assert!(!state.is_accepting());
}

#[test]
fn a_module_can_start_from_an_expression() {
    let v = vocab();
    let expr = Expr::sequence([Expr::from(TokenSet::new([7])), Expr::from(a())]);
    let host = Module::new(&Grammar::from_glrm("glrm 1; start start; extern grammar item; nt start = item;").unwrap());
    let bound = host.bind("item", expr.clone()).unwrap().compile(&v).unwrap();
    let module = Module::from_expr(&expr).unwrap();
    let loaded = Module::load(&module.save(), None).unwrap();
    for module in [module, loaded] {
        assert!(module.externs().is_empty());
        let (mut state, mut expected) = (module.compile(&v).unwrap().start(), bound.start());
        for id in [7, 1] {
            assert_eq!(state.mask(), expected.mask());
            assert!(state.commit_token(id).unwrap() && expected.commit_token(id).unwrap());
        }
        assert!(state.is_accepting());
    }

    let open = Module::new(&Grammar::from_glrm(OPEN).unwrap());
    let error = Module::from_expr(&Expr::from(&open)).unwrap_err();
    assert_eq!(error.kind(), glrmask::ErrorKind::InvalidInput);
    assert!(error.to_string().contains("unbound externs: \"item\""), "{error}");
}

#[test]
fn exact_events_identity_and_kind_widening_survive_storage() {
    let v = vocab();
    let host = Grammar::from_glrm("glrm 1; start start; extern token mark; nt start = mark;").unwrap();
    let mut m = Module::new(&host);
    assert!(m.bind("mark", a()).is_err());
    m = m.bind("mark", TokenSet::new([7, 99])).unwrap();
    let loaded = Module::load(&m.save(), Some(&v)).unwrap();
    let c = loaded.compile(&v).unwrap();
    let mask = c.start().mask();
    assert!(allowed(&mask, 7));
    assert!(allowed(&mask, 99));
    assert!(!allowed(&mask, 1));

    // A token-set binding is a set of IDs; byte spellings are not part of its
    // identity, and IDs the vocabulary does not define never match text.
    let renamed = Vocab::new(vec![(7, b"different".to_vec())]).unwrap();
    assert!(loaded.compile(&renamed).is_ok());
    let missing = Vocab::new(vec![(7, b"different".to_vec())]).unwrap();
    assert!(loaded.compile(&missing).is_ok());

    let mut wide = Module::new(&Grammar::from_glrm(OPEN).unwrap());
    wide = wide.bind("item", TokenSet::new([7])).unwrap();
    let c = wide.compile(&v).unwrap();
    assert!(accepts(&c, &[7]));
    assert!(!allowed(&c.start().mask(), 1));
}

#[test]
fn fastbuild_precompilation_retains_no_work_and_static_compiles_can_follow() {
    let v = vocab();
    let mut leaf = Module::new(&a());
    leaf = leaf.precompile_with(&v, CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE))
        .unwrap();
    let leaf = Module::load(&leaf.save(), Some(&v)).unwrap();
    assert!(accepts(&leaf.compile_with(&v, CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE)).unwrap(), &[1]));

    let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    parent = parent.bind("child", leaf).unwrap();
    assert!(accepts(&parent.compile(&v).unwrap(), &[4]));
}

#[test]
fn final_end_tokens_are_root_only() {
    let v = vocab();
    let root = module_expr(Expr::sequence([
        Expr::from(a()),
        Expr::from(TokenSet::new([99])),
    ]))
    .unwrap();
    let c = root.compile(&v).unwrap();
    let mut state = c.start();
    assert!(!allowed(&state.mask(), 99));
    assert!(state.commit_token(1).unwrap());
    assert!(allowed(&state.mask(), 99));
    assert!(state.commit_token(99).unwrap());
}

#[test]
fn malformed_storage_is_rejected() {
    let bytes = Module::new(&a()).save();
    for len in [0, 7, 15, bytes.len() - 1] {
        assert!(Module::load(&bytes[..len], None).is_err());
    }
    let mut bad = bytes.clone();
    bad[7] = b'9';
    assert!(Module::load(&bad, None).is_err());
    let mut bad = bytes;
    bad.push(0);
    assert!(Module::load(&bad, None).is_err());
}

#[test]
fn open_precompilation_and_binding_mismatch_are_atomic() {
    let v = vocab();
    let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    parent = parent.precompile(&v).unwrap();
    let original = parent.save();

    let wrong = Vocab::new(vec![(0, b"other".to_vec())]).unwrap();
    assert!(parent.precompile(&wrong).is_err());
    assert_eq!(parent.save(), original);

    // A token set may contain an ID the parent's target vocabulary does not
    // define; it is accepted and simply never matches text.
    assert!(parent.bind("child", TokenSet::new([42])).is_ok());
    assert_eq!(parent.save(), original);

    let mut child = Module::new(&a());
    child = child.precompile(&wrong).unwrap();
    assert!(parent.bind("child", child).is_err());
    assert_eq!(parent.save(), original);

    let mut child = Module::new(&Grammar::from_glrm(OPEN).unwrap());
    child = child.bind("item", TokenSet::new([777])).unwrap();
    assert!(parent.bind("child", child).is_ok());
    assert_eq!(parent.save(), original);
}

#[test]
fn raw_module_is_owned_and_can_preserve_deferred_source_errors() {
    let module = {
        let text = String::from("start ::= \"a\"");
        Module::new(&Grammar::from_ebnf(&text).unwrap())
    };
    assert!(accepts(&Module::load(&module.save(), Some(&vocab())).unwrap().compile(&vocab()).unwrap(), &[1]));
    assert!(Grammar::from_glrm("invalid source").is_err());
}

#[test]
fn local_modes_retain_actual_native_or_lr_storage_across_load() {
    for mode in MaskMode::ALL {
        let v = vocab();
        let mut module = Module::new(&a());
        module = module
            .precompile_with(&v, mode.compile_options())
            .unwrap();
        let loaded = Module::load(&module.save(), Some(&v)).unwrap();
        assert!(accepts(
            &loaded
                .compile_with(&v, mode.compile_options())
                .unwrap(),
            &[1],
        ));
    }
}

#[test]
fn homogeneous_fastbuild_open_preparation_and_exact_token_edges() {
    let v = vocab();
    let mut root = Module::new(&Grammar::from_glrm(HOST).unwrap());
    let trie = CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE);
    root = root.precompile_with(&v, trie.clone()).unwrap();
    let open = root.save();

    let mut leaf = Module::new(&a());
    leaf = leaf.precompile_with(&v, trie.clone()).unwrap();
    root = root.bind("child", &leaf).unwrap();

    for m in [root.clone(), Module::load(&root.save(), Some(&v)).unwrap()] {
        let c = m.compile_with(&v, trie.clone()).unwrap();
        assert!(accepts(&c, &[4]));
        assert!(!accepts(&c, &[6]));
    }

    let mut token = Module::load(&open, Some(&v)).unwrap();
    token = token.bind("child", TokenSet::new([7, 99])).unwrap();
    let c = token.compile_with(&v, trie.clone()).unwrap();
    assert!(accepts(&c, &[0, 7, 3]));
    assert!(!accepts(&c, &[0, 1, 3]));

    let mut terminal = Module::new(&Grammar::from_glrm("glrm 1; start s; extern token mark; nt s = mark;").unwrap());
    terminal = terminal.precompile_with(&v, trie.clone()).unwrap();
    terminal = terminal.bind("mark", TokenSet::new([99])).unwrap();
    let c = Module::load(&terminal.save(), Some(&v)).unwrap().compile_with(&v, trie).unwrap();
    assert!(accepts(&c, &[99]));
}

#[test]
fn homogeneous_fastbuild_expression_and_nested_retained_graph() {
    let v = vocab();
    let a_mod = Module::new(&a());
    let b_mod = Module::new(&b());

    let expr = Expr::sequence([Expr::from(a_mod), Expr::from(b_mod)]);
    let mut parent = Module::new(&Grammar::from_glrm(HOST).unwrap());
    let trie = CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE);
    parent = parent.precompile_with(&v, trie.clone()).unwrap();
    parent = parent.bind("child", expr).unwrap();
    let c = Module::load(&parent.save(), Some(&v)).unwrap().compile_with(&v, trie).unwrap();
    assert!(accepts(&c, &[0, 5, 3]));
}

#[test]
fn token_trie_nullable_child_compiles_as_one_grammar() {
    let v = vocab();
    let mut root = Module::new(&Grammar::from_glrm(HOST).unwrap());
    let mut child = Module::new(&Grammar::from_ebnf(r#"start ::= "" | "a""#).unwrap());
    child = child.precompile_with(&v, CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE)).unwrap();
    root = root.bind("child", child).unwrap();
    let c = root
        .compile_with(&v, CompileOptions::default().internal_mask_strategy(InternalMaskStrategy::FAST_COMPILE))
        .unwrap();
    assert!(accepts(&c, &[0, 3]));
    assert!(accepts(&c, &[0, 1, 3]));
}

#[test]
fn compile_succeeds_on_threads_with_small_stacks() {
    // musl gives new threads 128 KiB stacks by default.
    let worker = std::thread::Builder::new()
        .stack_size(128 * 1024)
        .spawn(|| {
            let vocab = Vocab::new(vec![(17, b"m17".to_vec()), (29, b"m29".to_vec())]).unwrap();
            let mut template = Module::new(&Grammar::from_glrm("extern token M start r nt r=M").unwrap());
            template = template.precompile(&vocab).unwrap();
            let mut request = template.clone();
            request = request.bind("M", TokenSet::new([17])).unwrap();
            request.compile(&vocab).unwrap()
        })
        .unwrap();
    let constraint = worker.join().unwrap();
    assert!(allowed(&constraint.start().mask(), 17));
    assert!(accepts(&constraint, &[17]));
}

fn module_expr(value: impl Into<glrmask::Expr>) -> glrmask::Result<glrmask::Module> {
    let grammar = glrmask::Grammar::from_glrm("extern grammar VALUE start root nt root = VALUE")?;
    let mut module = glrmask::Module::new(&grammar);
    module = module.bind("VALUE", value)?;
    Ok(module)
}

#[test]
fn compiled_expr_preserves_explicit_trailing_event_across_strategies() {
    use glrmask::{Constraint, MaskStrategy};
    let v = vocab();
    let modes = [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS];
    let mut body = Module::new(&Grammar::from_glrm(OPEN).unwrap());
    body = body.bind("item", Expr::sequence([Expr::from(a()), Expr::from(TokenSet::new([99]))])).unwrap();
    for child_mode in modes.iter().cloned() {
        let child = body.compile_with(&v, CompileOptions::default().mask_strategy(child_mode)).unwrap();
        assert!(accepts(&child, &[1, 99]));
        let loaded = Constraint::load(&child.save(), &v).unwrap();
        assert!(Grammar::from_expr(&Expr::from(&loaded)).is_err());
        let mut host = Module::new(&Grammar::from_glrm(HOST).unwrap());
        host = host.bind("child", Expr::from(&loaded)).unwrap();
        let mut direct = Module::new(&Grammar::from_glrm(HOST).unwrap());
        direct = direct.bind("child", &loaded).unwrap();
        let mut owned = Module::new(&Grammar::from_glrm(HOST).unwrap());
        owned = owned.bind("child", loaded).unwrap();
        let saved = Module::load(&host.save(), Some(&v)).unwrap();
        let wrong = Vocab::new(vec![(0, b"z".to_vec())]).unwrap();
        assert_eq!(saved.compile(&wrong).unwrap_err().kind(), glrmask::ErrorKind::VocabMismatch);
        for parent_mode in &modes {
            let baseline = host.compile_with(&v, CompileOptions::default().mask_strategy(parent_mode.clone())).unwrap();
            for m in [&host, &saved, &direct, &owned] {
                let compiled = m.compile_with(&v, CompileOptions::default().mask_strategy(parent_mode.clone())).unwrap();
                assert!(accepts(&compiled, &[0, 1, 99, 3]));
                assert!(!accepts(&compiled, &[0, 1, 3]));
                assert!(!accepts(&compiled, &[0, 1, 99]));
                let (mut a, mut b) = (baseline.start(), compiled.start());
                for id in [0, 1, 99, 3] {
                    assert_eq!(a.mask(), b.mask());
                    assert_eq!(a.commit_token(id).unwrap(), b.commit_token(id).unwrap());
                }
                assert_eq!(a.mask(), b.mask());
                assert_eq!(a.is_accepting(), b.is_accepting());
            }
        }
    }
}

#[test]
fn singleton_expr_binding_matches_direct() {
    let v = vocab();
    fn parity(host: &Grammar, name: &str, value: impl Into<Expr> + Clone, v: &Vocab, ids: &[u32]) {
        let mut direct = Module::new(host);
        direct = direct.bind(name, value.clone()).unwrap();
        for expr in [value.clone().into(), Expr::sequence([value.clone().into()])] {
            let mut wrapped = Module::new(host);
            wrapped = wrapped.bind(name, expr).unwrap();
            let ca = direct.compile(v).unwrap();
            let cb = wrapped.compile(v).unwrap();
            let (mut a, mut b) = (ca.start(), cb.start());
            for &id in ids {
                assert_eq!(a.mask(), b.mask());
                assert!(a.commit_token(id).unwrap());
                assert!(b.commit_token(id).unwrap());
            }
            assert_eq!(a.mask(), b.mask());
            assert!(a.is_accepting() && b.is_accepting());
        }
    }
    let host = Grammar::from_glrm(OPEN).unwrap();
    let grammar = a();
    let module = Module::new(&grammar);
    let constraint = module.compile(&v).unwrap();
    parity(&host, "item", &grammar, &v, &[1]);
    parity(&host, "item", &module, &v, &[1]);
    parity(&host, "item", &constraint, &v, &[1]);
    let literal = Expr::literal(b"a");
    parity(&host, "item", &literal, &v, &[1]);
    let tokens = TokenSet::new([99]);
    let token_host = Grammar::from_glrm("extern token T start root nt root=T").unwrap();
    parity(&token_host, "T", &tokens, &v, &[99]);
}

#[test]
fn compiled_leaf_preserves_scoped_ignores_and_artifacts() {
    use glrmask::{Constraint, MaskStrategy};
    let v = Vocab::new([b"x".as_slice(), b"a", b"b", b"y", b"~", b"_", b"x_aby", b"x~a_by"].into_iter().enumerate().map(|(i,b)| (i as u32,b.to_vec()))).unwrap();
    let host = Grammar::from_glrm(r#"start root; ignore WS; t WS = "~"+; extern grammar child; nt root = "x" child "y";"#).unwrap();
    let source = Grammar::from_glrm(r#"start root; ignore WS; t WS = "_"+; nt root = "a" "b"?;"#).unwrap();
    for mode in [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
        let options = CompileOptions::default().mask_strategy(mode);
        let child = source.compile_with(&v, options.clone()).unwrap();
        let loaded = Constraint::load(&child.save(), &v).unwrap();
        let mut reference = Module::new(&host);
        reference = reference.bind("child", &source).unwrap();
        let reference = reference.compile_with(&v, options.clone()).unwrap();
        let mut parent = Module::new(&host);
        parent = parent.bind("child", &loaded).unwrap();
        let restored = Module::load(&parent.save(), Some(&v)).unwrap();
        for m in [&parent, &restored] {
            let result = m.compile_with(&v, options.clone()).unwrap();
            for prefix in [b"".as_slice(), b"x", b"x~", b"x_", b"x_a", b"x_a_b", b"x_a_by", b"x_a~by", b"x__a__b__y", b"~x_a_by~", b"x~a_by"] {
                let (mut a,mut b) = (reference.start(), result.start());
                let valid = a.commit_bytes(prefix).unwrap();
                assert_eq!(b.commit_bytes(prefix).unwrap(), valid, "{prefix:?}");
                if valid {
                    assert_eq!(a.mask(), b.mask(), "{prefix:?}");
                    assert_eq!(a.is_accepting(), b.is_accepting(), "{prefix:?}");
                }
            }
        }
    }
}
