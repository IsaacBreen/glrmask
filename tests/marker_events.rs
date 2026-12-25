//! Public marker integration gates. The engine reports observations, not captures.
use glrmask::test_modes::MaskMode;
use glrmask::{BuildOptions, ConstraintInner as Constraint, Grammar, PreparedGrammar, Vocab};

fn modes() -> [MaskMode; 6] {
    MaskMode::ALL
}
fn options(mode: MaskMode) -> BuildOptions { mode.build_options() }
fn vocabulary() -> Vocab {
    Vocab::new(vec![(0,b"a".to_vec()), (1,b"b".to_vec()), (2,b"ab".to_vec()),
        (3,b"x".to_vec()), (4,b"y".to_vec()), (5,b"xab y".to_vec()),
        (6,b"xaby".to_vec()), (7,b"pxabyq".to_vec()), (8,b"p".to_vec()),
        (9,b"q".to_vec()), (10,Vec::new()), (11,b"<event>".to_vec())]).unwrap()
}
fn annotated() -> Grammar {
    glrmask::__private::grammar_from_glrm_with_markers(r#"glrm 1; start root; nt root = @mark(10) "a" @mark(20) "b" @mark(30);"#).unwrap()
}
fn equivalent_replay(a: &Constraint, b: &Constraint, tokens: &[u32]) {
    let compare_events = a.marker_ids() == b.marker_ids();
    let mut a = a.start(); let mut b = b.start();
    assert_eq!(a.mask(), b.mask());
    if compare_events { assert_eq!(a.marker_events(), b.marker_events()); }
    for &token in tokens {
        assert_eq!(a.commit_token(token).unwrap(), b.commit_token(token).unwrap());
        assert_eq!(a.mask(), b.mask());
        assert_eq!(a.is_accepting(), b.is_accepting());
        assert_eq!((a.mask().iter().all(|word| *word == 0)), (b.mask().iter().all(|word| *word == 0)));
        if compare_events { assert_eq!(a.marker_events(), b.marker_events()); }
    }
}

#[test]
fn marker_inventory_roundtrips_every_public_mode_and_vocabulary_form() {
    let vocab = vocabulary();
    for mode in modes() {
        let fresh = annotated().compile_with_build_options(&vocab, options(mode)).unwrap();
        assert_eq!(fresh.marker_ids().len(), 3, "{mode:?}");
        assert_eq!(fresh.marker_ids(), &[10, 20, 30]);
        assert_eq!(batch(&fresh.start()), vec![(10, 0)]);
        let bytes = fresh.save();
        let marker=&bytes[40..]; assert!(marker.starts_with(b"GLRMARK1"));
        let owned = Constraint::load(bytes.clone(), &vocab).unwrap();
        let borrowed = Constraint::load(bytes.as_slice(), &vocab).unwrap();
        let bound = Constraint::load(bytes.clone(), &vocab).unwrap();
        let external = fresh.save();
        let external = Constraint::load(external, &vocab).unwrap();
        for loaded in [&owned, &borrowed, &bound, &external] {
            assert_eq!(fresh.marker_ids(), loaded.marker_ids(), "{mode:?}");
            for input in [&[0,1][..], &[2][..]] { equivalent_replay(&fresh, loaded, input); }
            let twice = Constraint::load(loaded.save(), &vocab).unwrap();
            assert_eq!(fresh.marker_ids(), twice.marker_ids());
        }
        let plain = Grammar::from_ebnf(r#"start ::= "a" "b""#).unwrap().compile_with_build_options(&vocab, options(mode)).unwrap();
        assert!(plain.marker_ids().is_empty());
        assert!(!plain.save()[40..].starts_with(b"GLRMARK1"));
        equivalent_replay(&plain, &fresh, &[0,1]);
        equivalent_replay(&plain, &fresh, &[2]);
    }
}

#[test]
fn prepared_and_nested_compiled_children_keep_typed_marker_inventory() {
    let vocab = vocabulary();
    let host = glrmask::__private::grammar_from_glrm_with_markers(r#"glrm 1; start root; extern grammar child; nt root = @mark(40) "x" child "y" @mark(50);"#).unwrap()
        .prepare(&vocab).unwrap();
    let host = PreparedGrammar::load(host.save(), &vocab).unwrap();
    for child_mode in modes() {
        let child = annotated().compile_with_build_options(&vocab, options(child_mode)).unwrap();
        let child = Constraint::load(child.save(), &vocab).unwrap();
        let mut bound = host.clone();
        bound.bind("child", &child).unwrap();
        let bound = PreparedGrammar::load(bound.save(), &vocab).unwrap();
        for mode in MaskMode::ALL {
            let linked = bound.link_with(options(mode)).unwrap();
            assert_eq!(linked.marker_ids().len(), 5, "child={child_mode:?} link={mode:?}");
            let loaded = Constraint::load(linked.save(), &vocab).unwrap();
            let external = Constraint::load(linked.save(), &vocab).unwrap();
            for value in [&linked,&loaded,&external] {
                assert_eq!(value.marker_ids(), linked.marker_ids());
                equivalent_replay(&linked,value,&[6]);
                let mut state=value.start();assert!(state.commit_token(6).unwrap());assert!(state.is_accepting());
                assert_eq!(batch(&state), vec![(10, 1), (20, 2), (30, 3), (50, 4)],
                    "child={child_mode:?} link={mode:?}");
            }
            let mut outer = glrmask::__private::grammar_from_glrm_with_markers(r#"glrm 1; start root; extern grammar child; nt root = @mark(60) "p" child "q" @mark(70);"#).unwrap()
                .prepare(&vocab).unwrap();
            outer.bind("child", &loaded).unwrap();
            let outer=outer.link_with(options(mode)).unwrap();
            assert_eq!(outer.marker_ids().len(),7);
            let outer = Constraint::load(outer.save(), &vocab).unwrap();
            assert_eq!(outer.marker_ids().len(),7);
            let mut state=outer.start();assert!(state.commit_token(7).unwrap());assert!(state.is_accepting());
            assert_eq!(batch(&state), vec![(40, 1), (10, 2), (20, 3), (30, 4), (50, 5), (70, 6)]);
        }
    }
}

#[test]
fn malformed_marker_envelopes_fail_without_panics() {
    let vocab=vocabulary();
    let bytes=annotated().compile_with_build_options(&vocab,options(MaskMode::C)).unwrap().save();
    let mut malformed=Vec::new();
    for length in [0,1,7,8,12,19,20,27,28,bytes.len()-1] {malformed.push(bytes[..length].to_vec());}
    for count in [0,u32::MAX] {let mut v=bytes.clone();v[40+8..40+12].copy_from_slice(&count.to_le_bytes());malformed.push(v);}
    for length in [0,u64::MAX] {let mut v=bytes.clone();v[40+12..40+20].copy_from_slice(&length.to_le_bytes());malformed.push(v);}
    let mut duplicate=bytes.clone();let first=duplicate[40+20..40+24].to_vec();duplicate[40+28..40+32].copy_from_slice(&first);malformed.push(duplicate);
    let mut invalid=bytes.clone();invalid[40+20..40+24].copy_from_slice(&u32::MAX.to_le_bytes());malformed.push(invalid);
    // Terminal 1 is the ordinary "a" lexer terminal, not an observation probe.
    // It is in range and correctly ordered, but must still be rejected.
    let mut input_bound=bytes.clone();input_bound[40+20..40+24].copy_from_slice(&1u32.to_le_bytes());malformed.push(input_bound);
    let mut future=bytes.clone();future[40+7]=b'2';malformed.push(future);
    for (case,bytes) in malformed.into_iter().enumerate() {
        let result=std::panic::catch_unwind(|| Constraint::load(bytes, &vocab));
        assert!(result.is_ok(),"malformed case {case} panicked");
        assert!(result.unwrap().is_err(),"malformed case {case} was accepted");
    }
}

fn batch(state: &glrmask::ConstraintState) -> Vec<(u32, u64)> {
    state.marker_events().iter().map(|event| (event.id, event.byte_offset)).collect()
}

#[test]
fn ignored_terminal_boundaries_remain_observable_inside_model_tokens() {
    let vocab = Vocab::new(vec![(0,b"a".to_vec()),(1,b" ".to_vec()),
        (2,b"b".to_vec()),(3,b"a  b".to_vec())]).unwrap();
    let grammar = glrmask::__private::grammar_from_glrm_with_markers(r#"glrm 1; start root; ignore WS; t WS=" "; nt root="a" @mark(1) "b";"#).unwrap();
    for mode in modes() {
        let constraint = grammar.compile_with_build_options(&vocab,options(mode)).unwrap();
        for tokens in [&[0,1,1,2][..], &[3][..]] {
            let mut state = constraint.start();
            let mut events = batch(&state);
            for &token in tokens { assert!(state.commit_token(token).unwrap()); events.extend(batch(&state)); }
            assert_eq!(events, vec![(1,1),(1,2),(1,3)], "{mode:?} {tokens:?}");
            assert!(state.is_accepting());
        }
    }
}

#[test]
fn nullable_marker_only_cycles_are_observations_not_runtime_transitions() {
    let vocab = Vocab::new(vec![(0,b"a".to_vec())]).unwrap();
    for mode in modes() {
        let empty = glrmask::__private::grammar_from_glrm_with_markers("glrm 1; start root; nt root=@mark(7);").unwrap()
            .compile_with_build_options(&vocab,options(mode)).unwrap();
        let state = empty.start();
        assert!(state.is_accepting());
        assert_eq!(batch(&state), vec![(7,0)]);
        let repeat = glrmask::__private::grammar_from_glrm_with_markers(r#"glrm 1; start root; nt root=@mark(7)* "a";"#).unwrap()
            .compile_with_build_options(&vocab,options(mode)).unwrap();
        let repeat = Constraint::load(repeat.save(), &vocab).unwrap();
        let mut state = repeat.start();
        assert_eq!(batch(&state), vec![(7,0)]);
        assert!(state.commit_token(0).unwrap());
        assert!(state.is_accepting());
        assert!(state.marker_events().is_empty());
    }
}

#[test]
fn recursive_and_repeated_components_keep_positions_without_capture_pairing() {
    let vocab = Vocab::new(vec![(0,b"a".to_vec()),(1,b"b".to_vec()),(2,b"aabb".to_vec())]).unwrap();
    let grammar = glrmask::__private::grammar_from_glrm_with_markers(r#"glrm 1; start root; nt root="a" @mark(1) root? "b" @mark(2);"#).unwrap();
    for mode in modes() {
        let constraint = grammar.compile_with_build_options(&vocab,options(mode)).unwrap();
        for tokens in [&[0,0,1,1][..], &[2][..]] {
            let mut state = constraint.start(); let mut events=batch(&state);
            for &token in tokens { assert!(state.commit_token(token).unwrap()); events.extend(batch(&state)); }
            assert_eq!(events, vec![(1,1),(1,2),(2,3),(2,4)], "{mode:?} {tokens:?}");
            assert!(state.is_accepting());
        }
    }
}
