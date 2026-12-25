use glrmask_vocab::__private::VocabExt as _;
use glrmask::test_modes::MaskMode;
use glrmask::{
    ConstraintInner as Constraint, ConstraintState, DynamicConstraint, Expr, Grammar,
    Module, TokenSet, Vocab};

const STRATEGIES: [MaskMode; 2] = [MaskMode::ParserDwa, MaskMode::A];

fn compile(grammar: &Grammar, vocab: &Vocab, strategy: MaskMode) -> Constraint {
    grammar
        .compile_with(vocab, strategy.compile_options())
        .unwrap().__into_inner()
}

fn with_end_token(body: &Grammar, id: u32) -> Module {
    module_expr(Expr::sequence([
        Expr::from(body),
        Expr::from(TokenSet::new([id])),
    ]))
    .expect("end-token root expression")
}

fn allowed(mask: &[u32], id: u32) -> bool {
    mask.get(id as usize / 32)
        .is_some_and(|word| word & (1 << (id % 32)) != 0)
}

/// Independent oracle: can any input still commit? A clone per probe keeps the
/// inspected state untouched.
fn oracle_terminated(state: &ConstraintState, vocab: &Vocab, special: &[u32]) -> bool {
    for byte in 0..=u8::MAX {
        let mut probe = state.clone();
        if probe.commit_bytes(&[byte]).unwrap() {
            return false;
        }
    }
    for (id, _) in vocab.iter() {
        let mut probe = state.clone();
        if probe.commit_token(id).unwrap() {
            return false;
        }
    }
    for &id in special {
        let mut probe = state.clone();
        if probe.commit_token(id).unwrap() {
            return false;
        }
    }
    true
}

fn assert_oracle(
    constraint: &Constraint,
    vocab: &Vocab,
    special: &[u32],
    accepted: &[u8],
    label: &str,
) {
    let mut state = constraint.start();
    assert_eq!(
        state.is_terminated(),
        oracle_terminated(&state, vocab, special),
        "{label}: prefix 0"
    );
    for (index, &byte) in accepted.iter().enumerate() {
        assert!(state.commit_bytes(&[byte]).unwrap(), "{label}: commit byte {index}");
        assert_eq!(
            state.is_terminated(),
            oracle_terminated(&state, vocab, special),
            "{label}: prefix {} ({})",
            index + 1,
            String::from_utf8_lossy(&accepted[..=index])
        );
    }
}

#[test]
fn complete_match_terminates_and_a_rejected_commit_stays_terminated() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
        let constraint = compile(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap(), &vocab, strategy);
        let mut state = constraint.start();
        assert!(!state.is_accepting());
        assert!(!state.is_terminated());

        assert!(state.commit_bytes(b"a").unwrap());
        assert!(state.is_accepting());
        assert!(state.is_terminated());
        assert!(state.mask().iter().all(|word| *word == 0));

        assert!(!state.commit_bytes(b"a").unwrap());
        assert!(state.is_terminated());
        assert!(!state.is_accepting());
    }
}

#[test]
fn ignore_lexeme_keeps_an_accepting_state_live() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b" ".to_vec())]).unwrap();
        let grammar = Grammar::from_lark("start: \"a\"\n%ignore /[ ]+/").unwrap();
        let constraint = compile(&grammar, &vocab, strategy);

        let mut state = constraint.start();
        assert!(!state.is_terminated());
        assert!(state.commit_token(0).unwrap());
        assert!(state.is_accepting());
        assert!(!state.is_terminated());
        assert!(state.commit_bytes(b" ").unwrap());
        assert!(!state.is_terminated());
    }
}

#[test]
fn partial_lexeme_is_not_terminated() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b"ab".to_vec())]).unwrap();
        let constraint = compile(&Grammar::from_ebnf(r#"start ::= "ab""#).unwrap(), &vocab, strategy);
        let mut state = constraint.start();
        assert!(state.commit_bytes(b"a").unwrap());
        assert!(!state.is_accepting());
        assert!(!state.is_terminated());
        assert!(state.commit_bytes(b"b").unwrap());
        assert!(state.is_accepting());
        assert!(state.is_terminated());
    }
}

#[test]
fn repetition_keeps_an_accepting_state_live() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
        let constraint = compile(&Grammar::from_ebnf(r#"start ::= "a"+"#).unwrap(), &vocab, strategy);
        let mut state = constraint.start();
        assert!(state.commit_token(0).unwrap());
        assert!(state.is_accepting());
        assert!(!state.is_terminated());
        assert!(state.commit_token(0).unwrap());
        assert!(state.is_accepting());
        assert!(!state.is_terminated());
    }
}

#[test]
fn end_token_root_terminates_only_after_the_end_token() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
        let grammar = with_end_token(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap(), 99);
        let constraint = grammar.compile_with(&vocab, strategy.compile_options()).unwrap();

        let mut state = constraint.start();
        assert!(!state.is_terminated());
        assert!(state.commit_token(0).unwrap());
        assert!(!state.is_accepting());
        assert!(!state.is_terminated());
        assert!(allowed(&state.mask(), 99));

        assert!(state.commit_token(99).unwrap());
        assert!(state.is_accepting());
        assert!(state.is_terminated());
        assert!(state.mask().iter().all(|word| *word == 0));
    }
}

#[test]
fn special_token_on_the_normal_path_keeps_the_state_live() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
        let grammar = Grammar::from_glrm(
            "glrm 1; start root; extern token eos; nt root = \"a\" eos;",
        ).unwrap();
        let mut module = Module::new(&grammar);
        module = module.bind("eos", TokenSet::new([99])).unwrap();
        let constraint = module
            .compile_with(&vocab, strategy.compile_options())
            .unwrap();

        let mut state = constraint.start();
        assert!(!state.is_terminated());
        assert!(state.commit_token(0).unwrap());
        assert!(!state.is_accepting());
        // The only remaining input is the zero-width special token; probe on a
        // clone because a rejected commit kills the state.
        assert!(!state.clone().commit_bytes(b"a").unwrap());
        assert!(!state.is_terminated());
        assert!(state.commit_token(99).unwrap());
        assert!(state.is_accepting());
        assert!(state.is_terminated());
    }
}

#[test]
fn ignored_root_with_a_special_token_stays_live() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b" ".to_vec())]).unwrap();
        let grammar = Grammar::from_glrm(
            r#"
                glrm 1;
                start root;
                ignore WS;
                t WS = " "+;
                extern token eos;
                nt root = "a" eos;
            "#,
        ).unwrap();
        let mut module = Module::new(&grammar);
        module = module.bind("eos", TokenSet::new([99])).unwrap();
        let constraint = module
            .compile_with(&vocab, strategy.compile_options())
            .unwrap();

        let mut state = constraint.start();
        assert!(state.commit_token(0).unwrap());
        assert!(!state.is_terminated());
        assert!(state.commit_token(99).unwrap());
        assert!(state.is_accepting());
        // Trailing ignore is still committable after the grammar completes.
        assert!(!state.is_terminated());
        assert!(state.commit_bytes(b" ").unwrap());
    }
}

#[test]
fn oracle_agrees_with_commit_for_every_prefix() {
    let vocab_a = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
    let json_vocab = Vocab::new(vec![
        (0, b"{".to_vec()),
        (1, b"}".to_vec()),
        (2, b",".to_vec()),
        (3, b":".to_vec()),
        (4, b"\"k\"".to_vec()),
        (5, b"0".to_vec()),
        (6, b"1".to_vec()),
        (7, b" ".to_vec()),
    ]).unwrap();
    let plain_vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();

    let json_body = Grammar::from_lark(
        "start: \"{\" pair (\",\" pair)* \"}\"\npair: \"\\\"k\\\"\" \":\" (\"0\"|\"1\")\n%ignore /[ ]+/",
    ).unwrap();
    let json_root = with_end_token(&json_body, 99);
    let ignore_body = Grammar::from_lark("start: \"a\"\n%ignore /[ ]+/").unwrap();

    for strategy in STRATEGIES {
        assert_oracle(
            &compile(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap(), &plain_vocab, strategy),
            &plain_vocab,
            &[],
            b"a",
            "plain a",
        );
        assert_oracle(
            &compile(&Grammar::from_ebnf(r#"start ::= "a"+"#).unwrap(), &plain_vocab, strategy),
            &plain_vocab,
            &[],
            b"aaa",
            "repetition",
        );
        assert_oracle(
            &compile(&ignore_body, &vocab_a, strategy),
            &vocab_a,
            &[],
            b"a",
            "ignore",
        );
        assert_oracle(
            &json_root.compile_with(&json_vocab, strategy.compile_options()).unwrap().__into_inner(),
            &json_vocab,
            &[99],
            br#"{"k":0,"k":1}"#,
            "json with end token",
        );
    }
}

#[test]
fn dynamic_runtime_oracle_agrees_with_commit_for_every_prefix() {
    let plain_vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
    let ignore_vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b" ".to_vec())]).unwrap();

    let plain = Grammar::from_ebnf(r#"start ::= "a""#).unwrap();
    let repetition = Grammar::from_ebnf(r#"start ::= "a"+"#).unwrap();
    let ignore = Grammar::from_lark("start: \"a\"\n%ignore /[ ]+/").unwrap();
    let cases: [(&str, &Grammar, &Vocab, &[u8]); 3] = [
        ("plain a", &plain, &plain_vocab, b"a"),
        ("repetition", &repetition, &plain_vocab, b"aaa"),
        ("ignore", &ignore, &ignore_vocab, b"a"),
    ];

    for (label, grammar, vocab, accepted) in cases {
        let constraint = DynamicConstraint::compile(grammar.clone(), vocab).unwrap();
        let mut state = constraint.start();
        assert_eq!(
            state.is_terminated(),
            dynamic_oracle(&state, vocab),
            "{label}: prefix 0"
        );
        for (index, &byte) in accepted.iter().enumerate() {
            assert!(state.commit_bytes(&[byte]).unwrap(), "{label}: byte {index}");
            assert_eq!(
                state.is_terminated(),
                dynamic_oracle(&state, vocab),
                "{label}: prefix {}",
                index + 1
            );
        }
    }
}

fn dynamic_oracle(state: &glrmask::DynamicConstraintState, vocab: &Vocab) -> bool {
    for byte in 0..=u8::MAX {
        let mut probe = state.clone();
        if probe.commit_bytes(&[byte]).unwrap() {
            return false;
        }
    }
    for (id, _) in vocab.iter() {
        let mut probe = state.clone();
        if probe.commit_token(id).unwrap() {
            return false;
        }
    }
    true
}

#[test]
fn empty_commits_preserve_state() {
    for strategy in STRATEGIES {
        let vocab = Vocab::new(vec![(0, b"a".to_vec())]).unwrap();
        let constraint = compile(&Grammar::from_ebnf(r#"start ::= "a""#).unwrap(), &vocab, strategy);

        // Fresh state: empty byte commits return true; zero tokens committed
        let mut fresh = constraint.start();
        assert!(!fresh.is_terminated());
        assert!(!fresh.is_accepting());
        assert!(fresh.commit_bytes(b"").unwrap());


        // Finished state (terminated and accepting): empty byte commits return true; zero tokens committed
        let mut finished = constraint.start();
        assert!(finished.commit_bytes(b"a").unwrap());
        assert!(finished.is_accepting());
        assert!(finished.is_terminated());
        assert!(finished.commit_bytes(b"").unwrap());


        // Failed state: committing a disallowed token
        let mut failed = constraint.start();
        assert!(!failed.commit_token(999).unwrap());
        assert!(failed.is_terminated());
        assert!(!failed.is_accepting());
        assert!(!failed.commit_bytes(b"").unwrap());
        assert!(failed.is_terminated());
        assert!(!failed.is_accepting());

        assert!(failed.is_terminated());
        assert!(!failed.is_accepting());
    }
}


fn module_expr(value: impl Into<glrmask::Expr>) -> glrmask::Result<glrmask::Module> {
    let grammar = glrmask::Grammar::from_glrm("extern grammar VALUE start root nt root = VALUE")?;
    let mut module = glrmask::Module::new(&grammar);
    module = module.bind("VALUE", value)?;
    Ok(module)
}

#[test]
fn rejected_commits_terminate_live_state() {
    use glrmask::{CompileOptions, MaskStrategy};
    let vocab = Vocab::new(vec![(0, b"a".to_vec()), (1, b"b".to_vec()), (2, b"z".to_vec())]).unwrap();
    let grammar = Grammar::from_lark(r#"start: "a" "b""#).unwrap();
    for strategy in [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
        let c = grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap();
        for rejection in 0..3 {
            let mut s = c.start();
            assert!(!s.is_terminated());
            match rejection {
                0 => assert!(!s.commit_token(2).unwrap()),
                1 => { assert!(s.commit_token(0).unwrap()); assert!(!s.commit_token(2).unwrap()); },
                _ => assert!(!s.commit_bytes(b"az").unwrap()),
            }
            assert!(s.is_terminated());
            assert!(!s.is_accepting());
            assert!(s.mask().iter().all(|&w| w == 0));
            assert!(s.forced_bytes().is_empty());
            assert!(!s.commit_token(1).unwrap());
        }
    }
}

#[test]
fn byte_commit_outcome_is_independent_of_chunking() {
    let vocab = Vocab::new((0..256u32).map(|id| (id, vec![id as u8]))).unwrap();
    let grammar = Grammar::from_lark(r#"start: ("a" | "ab" | "é") "b"?"#).unwrap();
    use glrmask::{CompileOptions, MaskStrategy};
    for strategy in [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
        let constraint = grammar.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy)).unwrap();
        let mut inputs = vec![Vec::new(), "é".as_bytes().to_vec(), "éb".as_bytes().to_vec(),
            vec![0xc3], vec![0xc3, b'x']];
        for len in 1..=4 {
            for word in 0..3usize.pow(len) {
                let mut n = word;
                inputs.push((0..len).map(|_| { let b = b"abz"[n % 3]; n /= 3; b }).collect());
            }
        }
        for bytes in inputs {
            let mut whole = constraint.start();
            let expected = whole.commit_bytes(&bytes).unwrap();
            assert_eq!(expected, !whole.is_terminated() || whole.is_accepting());
            let expected_state = (whole.is_accepting(), whole.is_terminated(), whole.mask(), whole.forced_bytes());
            for cuts in 0..(1usize << bytes.len().saturating_sub(1)) {
                let mut split = constraint.start();
                let mut accepted = true;
                let mut start = 0;
                for end in 1..bytes.len() {
                    if cuts & (1 << (end - 1)) != 0 {
                        let result = split.commit_bytes(&bytes[start..end]).unwrap();
                        assert_eq!(result, !split.is_terminated() || split.is_accepting());
                        accepted &= result;
                        start = end;
                    }
                }
                let result = split.commit_bytes(&bytes[start..]).unwrap();
                assert_eq!(result, !split.is_terminated() || split.is_accepting());
                accepted &= result;
                assert_eq!(accepted, expected, "{bytes:?}, cuts={cuts:b}");
                assert_eq!((split.is_accepting(), split.is_terminated(), split.mask(), split.forced_bytes()),
                    expected_state, "{bytes:?}, cuts={cuts:b}");
            }
        }
    }
}

#[test]
fn commit_outcome_reports_post_state_viability() {
    use glrmask::{CompileOptions, MaskStrategy};
    let vocab = Vocab::new([(0, b"a".to_vec()), (1, b"b".to_vec()),
        (2, b"z".to_vec()), (3, Vec::new())]).unwrap();
    let ordinary = Module::new(&Grammar::from_lark(r#"start: "a" "b""#).unwrap());
    let mut empty = Module::new(&Grammar::from_glrm("extern token T start root nt root=T").unwrap());
    empty = empty.bind("T", TokenSet::new([])).unwrap();
    for strategy in [MaskStrategy::AUTO, MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS] {
        for (module, is_empty) in [(&ordinary, false), (&empty, true)] {
            let c = module.compile_with(&vocab, CompileOptions::default().mask_strategy(strategy.clone())).unwrap();
            assert_eq!(c.start().is_terminated(), is_empty);
            for prefix in [b"".as_slice(), b"a", b"ab", b"z"] {
                for id in [0, 1, 2, 3, 999, u32::MAX] {
                    let mut s = c.start();
                    let _ = s.commit_bytes(prefix).unwrap();
                    let result = s.commit_token(id).unwrap();
                    assert_eq!(result, !s.is_terminated() || s.is_accepting(), "{prefix:?} token={id}");
                }
                for bytes in [b"".as_slice(), b"a", b"b", b"z", b"ab"] {
                    let mut s = c.start();
                    let _ = s.commit_bytes(prefix).unwrap();
                    let result = s.commit_bytes(bytes).unwrap();
                    assert_eq!(result, !s.is_terminated() || s.is_accepting(), "{prefix:?} bytes={bytes:?}");
                }
            }
        }
    }
}
