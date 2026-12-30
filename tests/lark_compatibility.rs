use glrmask::test_modes::MaskMode;
use glrmask::{ConstraintInner as Constraint,Grammar,Module,PreparedGrammar,TokenSet,Vocab};
const MODES: [MaskMode; 6] = MaskMode::ALL;
fn allowed(mask:&[u32],id:u32)->bool{mask.get(id as usize/32).is_some_and(|w|w&(1<<(id%32))!=0)}
fn accepts(c:&Constraint,ids:&[u32])->bool {let mut s=c.start();for &id in ids {if !allowed(&s.mask(),id) || !s.commit_token(id){return false;}}s.is_accepting()}
fn words(words:&[&str])->Vocab{Vocab::new(words.iter().enumerate().map(|(i,w)|(i as u32,w.as_bytes().to_vec())).collect::<Vec<_>>()).unwrap()}
fn lark(source:&str)->Grammar{Grammar::from_lark(source).unwrap()}
#[test]
fn source_token_id_atoms_are_rejected() {
    for source in ["start: <[1]>", "start: <[1,3-8]>", "start: <[]>", "start: <[^0]>", "start: <[*]>", "start: @token(7)"] {
        let err=Grammar::from_lark(source).unwrap_err().to_string();
        assert!(err.contains("token IDs can't appear in grammar source"),"{source}: {err}");
    }
}
#[test]
fn explicit_module_sets_use_actual_id_domain() {
    let v=Vocab::new(vec![(0,b"a".to_vec()),(1,b"a".to_vec()),(3,vec![])]).unwrap();
    for expected in [vec![1],vec![0,1],vec![3],vec![7],vec![]] {
        for mode in MODES {
            let mut m=Module::new(&lark("start: <|event|>"));
            m.bind("event",TokenSet::new(expected.clone())).unwrap();
            let c=m.compile_with(&v,mode.compile_options()).unwrap().__into_inner();
            assert_eq!((0..=10).filter(|&id|allowed(&c.start().mask(),id)).collect::<Vec<_>>(),expected,"{mode:?}");
            for &id in &expected {assert!(accepts(&c,&[id]));}
            let loaded=Constraint::load(c.save(),&v).unwrap();
            assert_eq!(loaded.start().mask(),c.start().mask());
        }
    }
    let c=module_expr(TokenSet::new([7])).unwrap().compile(&v).unwrap().__into_inner();
    assert_eq!((0..=10).filter(|&id|allowed(&c.start().mask(),id)).collect::<Vec<_>>(),vec![7]);
}
#[test]
fn empty_event_set_is_not_epsilon() {
    let v=words(&["x","xx"]);
    for mode in MODES {
        let mut m=Module::new(&lark("start: <|event|> | \"x\""));
        m.bind("event",TokenSet::new([])).unwrap();
        let c=m.compile_with(&v,mode.compile_options()).unwrap().__into_inner();
        assert!(!c.start().is_accepting());assert!(accepts(&c,&[0]));assert!(!accepts(&c,&[1]));
    }
}
#[test]
fn named_tokens_are_token_externs_and_preserve_alias_identity() {
    let v=Vocab::new(vec![(0,b"<|end|>".to_vec()),(1,b"<|end|>".to_vec())]).unwrap();
    let g=lark("start: <|end|>");
    assert!(g.compile(&v).is_err());
    let externs=g.externs();
    assert_eq!(externs.len(),1);
    assert_eq!(externs.get("end").unwrap().kind(),glrmask::ExternKind::Token);
    for mode in MODES {
        let mut m=Module::new(&g);
        m.bind("end",TokenSet::new([1,4])).unwrap();
        let c=m.compile_with(&v,mode.compile_options()).unwrap().__into_inner();
        assert!(!allowed(&c.start().mask(),0));assert!(allowed(&c.start().mask(),1));assert!(allowed(&c.start().mask(),4));
    }
}
#[test]
fn imported_grammars_share_binding_api_and_do_not_collide_with_rules() {
    let v=words(&["x","y","xy"]);
    let g=lark("start: payload @payload\npayload: \"x\"");
    assert_eq!(g.requirements().unwrap()[0].name(),"payload");
    let widened=g.bind_snapshot("payload",TokenSet::new([0])).unwrap();
    for mode in MODES {
        let c=widened.compile_with_build_options(&v,mode.build_options()).unwrap();
        assert!(accepts(&c,&[0,0]));assert!(!accepts(&c,&[2]));
    }
    assert_eq!(g.requirements().unwrap().len(),1);
    let child=Grammar::from_glrm("start root nt root=\"y\"").unwrap();
    let p=g.prepare(&v).unwrap().bind_snapshot("payload",child.prepare(&v).unwrap()).unwrap();
    let loaded=PreparedGrammar::load(p.save(), &v).unwrap();
    for mode in MODES {
        let c=g.bind_snapshot("payload",&child).unwrap().compile_with_build_options(&v,mode.build_options()).unwrap();
        assert!(accepts(&c,&[2]));assert!(accepts(&loaded.link_with(mode.build_options()).unwrap(),&[2]));
    }
}
#[test]
fn inline_json_is_equivalent_to_host_bound_isolated_schema() {
    let source=r#"%ignore /[ ]+/
start: "<" %json {"type":"string","const":"a b"} ">""#;
    let schema=r#"{"type":"string","const":"a b"}"#;
    let v=words(&["<",">","\"a b\"","<\"a b\">","< \"a b\" >","\"ab\"","<\"ab\">"]);
    let host=lark("%ignore /[ ]+/\nstart: \"<\" @payload \">\"").bind_snapshot("payload",Grammar::from_json_schema(schema).unwrap()).unwrap();
    for mode in MODES{
        let options=mode.build_options();
        let a=lark(source).compile_with_build_options(&v,options.clone()).unwrap();let b=host.compile_with_build_options(&v,options).unwrap();
        assert_eq!(a.start().mask(),b.start().mask());
        assert!(accepts(&a,&[3]));assert!(!accepts(&a,&[6]));
    }
}
#[test]
fn lazy_regular_body_and_casefold_flags_have_exact_effects() {
    let v=words(&["a!","aa!","ABC","abc","a\nb"]);
    for mode in MODES{
        let c=lark("start: word \"!\"\nword[lazy]: /a+/").compile_with_build_options(&v,mode.build_options()).unwrap();
        assert!(accepts(&c,&[0]));assert!(!accepts(&c,&[1]));
        let c=Grammar::from_lark("start: \"abc\"i | /a.b/s").unwrap().compile_with_build_options(&v,mode.build_options()).unwrap();
        for id in [2,3,4]{assert!(accepts(&c,&[id]));}
    }
    assert!(Grammar::from_lark("start[lazy]: /a+/").unwrap().compile(&v).is_ok());
    assert!(Grammar::from_lark("start: /a+?/").is_err());
}

/// The escapes of a string that Lark reads. It keeps the backslash of any other.
#[test]
fn string_escapes_mean_what_they_mean_in_lark() {
    let texts = ["\n", "\t", "\r", "\u{c}", "\\", "\"", "\\f", "\\v", "\\d", "\\\\", "f", "v", "d"];
    let cases = [(r"\n", "\n"), (r"\t", "\t"), (r"\r", "\r"), (r"\f", "\u{c}"), (r"\x0c", "\u{c}"), (r"\u000c", "\u{c}"),
        (r"\\", "\\"), (r#"\""#, "\""), (r"\\f", "\\f"), (r"\v", "\\v"), (r"\d", "\\d")];
    let v = words(&texts);
    for (escape, meaning) in cases {
        for mode in MODES {
            let c = lark(&format!("start: \"{escape}\"")).compile_with_build_options(&v, mode.build_options()).unwrap();
            let right: Vec<&str> = (0..).zip(texts).filter(|&(id, _)| accepts(&c, &[id])).map(|(_, text)| text).collect();
            assert_eq!(right, [meaning], "{escape} {mode:?}");
        }
    }
}

#[test]
fn ignored_terminals_remain_distinct_under_maximal_munch() {
    let v=words(&["ab","abb","b","a","<ab>","<abb>"]);
    let native=Grammar::from_glrm("ignore A ignore AB start root t A=\"a\" t AB=\"ab\" nt root=\"b\"").unwrap();
    let lark=Grammar::from_lark("%ignore \"a\"\n%ignore \"ab\"\nstart: \"b\"").unwrap();
    let union=Grammar::from_glrm("ignore ALL start root t ALL=\"a\" | \"ab\" nt root=\"b\"").unwrap();
    let nested=Grammar::from_glrm("start root grammar child{ignore A ignore AB start x t A=\"a\" t AB=\"ab\" nt x=\"b\"} nt root=\"<\" child \">\"").unwrap();
    for mode in MODES {
        let opts=mode.build_options();
        let a=native.compile_with_build_options(&v,opts.clone()).unwrap();let b=lark.compile_with_build_options(&v,opts.clone()).unwrap();
        for id in [0,1,2]{assert!(accepts(&a,&[id]),"native {mode:?} id{id}");assert!(accepts(&b,&[id]),"Lark {mode:?} id{id}");}
        assert!(!accepts(&union.compile_with_build_options(&v,opts.clone()).unwrap(),&[0]),"union must not be silently substituted");
        let c=nested.compile_with_build_options(&v,opts).unwrap();for id in [4,5]{assert!(accepts(&c,&[id]));}
    }
    for bad in ["ignore A ignore EMPTY start r t A=\"a\" t EMPTY=/b*/ nt r=\"c\"",
                "ignore A ignore X start r t A=\"a\" nt X=\"b\" nt r=\"c\""]{
        assert!(Grammar::from_glrm(bad).and_then(|g|g.compile(&v).map(|_|())).is_err());
    }
    assert!(Grammar::from_lark("%ignore \"a\"\n%ignore /b*/\nstart: \"b\"").unwrap().compile(&v).is_err());
}

/// Lark's ignored terminals become one here, those of GLRM stay two or three.
#[test]
fn merged_ignored_terminals_keep_the_masks() {
    let merged = lark(
        "start: \"let\" NAME \"=\" NAME\nNAME: /[a-z]+/\nNOTE: /\\/\\*[^*]*\\*\\//\n\
         LINE: /\\/\\/[^\\n]*/\n%ignore /[ \\n]+/\n%ignore LINE\n%ignore NOTE\n",
    );
    let separate = Grammar::from_glrm(
        "start start\nnt start = \"let\" NAME \"=\" NAME\nt NAME = /[a-z]+/\n\
         t NOTE = /\\/\\*[^*]*\\*\\//\nt LINE = /\\/\\/[^\\n]*/\nt GAP = /[ \\n]+/\n\
         ignore GAP\nignore LINE\nignore NOTE\n",
    ).unwrap();
    let several = [" /", "//", "*/", " // a\n", "/* let */ ", "let a", "= b"];
    let v = Vocab::new((0u32..).zip(
        (0..=127u8).map(|byte| vec![byte]).chain(several.map(|text| text.as_bytes().to_vec())),
    )).unwrap();
    let texts = ["let a=b", "/* n */let a = b", "// n\nlet /* n */ a//=\n\n = /**/ b // n", "/ let a = b", "let a /* = b"];
    for mode in MODES {
        let compile = |grammar: &Grammar| grammar.compile_with_build_options(&v, mode.build_options()).unwrap();
        let (merged, separate) = (compile(&merged), compile(&separate));
        for text in texts {
            let (mut one, mut other) = (merged.start(), separate.start());
            for byte in text.bytes() {
                assert_eq!(one.mask(), other.mask(), "{text} {mode:?}");
                let taken = one.commit_token(u32::from(byte));
                assert_eq!(taken, other.commit_token(u32::from(byte)), "{text} {mode:?}");
                if !taken {
                    break;
                }
            }
            assert_eq!(one.is_accepting(), other.is_accepting(), "{text} {mode:?}");
        }
    }
}

// The example under "Externs" in docs/lark-dialect.md, and the same grammar in GLRM.
const CALL: &str = r#"start: <|begin_call|> "<" @payload ">""#;
const GLRM_CALL: &str = r#"
    extern token begin_call;
    extern grammar payload;
    start start;
    nt start = begin_call "<" payload ">";
"#;
const BEGIN_CALL: u32 = 9;
fn call_vocab() -> Vocab {
    let words = ["<", ">", "null", "nu", "ll", "<null>", "n", "x", "l>"];
    let mut entries = words.iter().enumerate().map(|(id, word)| (id as u32, word.as_bytes().to_vec())).collect::<Vec<_>>();
    entries.push((BEGIN_CALL, b"<|begin_call|>".to_vec()));
    Vocab::new(entries).unwrap()
}
fn null_schema() -> Grammar { Grammar::from_json_schema(r#"{"type": "null"}"#).unwrap() }
fn strategies() -> [glrmask::CompileOptions; 3] {
    use glrmask::{CompileOptions, MaskStrategy};
    [MaskStrategy::AUTO, MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE]
        .map(|strategy| CompileOptions::default().mask_strategy(strategy))
}
/// Every mask on the way through each of `texts`, and whether each text is accepted.
fn transcript(c: &Constraint, texts: &[&[u32]]) -> Vec<(Vec<u32>, bool)> {
    let mut out = Vec::new();
    for ids in texts {
        let mut state = c.start();
        for step in 0..=ids.len() {
            let mask = state.mask();
            out.push(((0..=10).filter(|&id| allowed(&mask, id)).collect(), state.is_accepting()));
            if step < ids.len() && !state.commit_token(ids[step]) { break; }
        }
    }
    out
}
const CALLS: [&[u32]; 5] = [&[9, 0, 2, 1], &[9, 0, 3, 4, 1], &[9, 5], &[9, 0, 7], &[0]];

#[test]
fn a_token_extern_beside_a_grammar_extern_compiles_as_in_glrm() {
    let v = call_vocab();
    let bind = |source: &Grammar, token_first: bool| {
        let mut call = Module::new(source);
        if token_first { call.bind("begin_call", TokenSet::new([BEGIN_CALL])).unwrap(); }
        call.bind("payload", null_schema()).unwrap();
        if !token_first { call.bind("begin_call", TokenSet::new([BEGIN_CALL])).unwrap(); }
        call
    };
    let glrm = Grammar::from_glrm(GLRM_CALL).unwrap();
    for (index, options) in strategies().into_iter().enumerate() {
        let expected = bind(&glrm, true).compile_with(&v, options.clone()).unwrap().__into_inner();
        for call in [[9, 0, 2, 1].as_slice(), &[9, 5], &[9, 0, 3, 4, 1]] { assert!(accepts(&expected, call)); }
        for token_first in [true, false] {
            let module = bind(&lark(CALL), token_first);
            assert!(module.externs().unbound().iter().next().is_none());
            let c = module.compile_with(&v, options.clone())
                .unwrap_or_else(|error| panic!("strategy {index}, token first {token_first}: {error}")).__into_inner();
            assert_eq!(transcript(&c, &CALLS), transcript(&expected, &CALLS), "strategy {index}");
            let loaded = Constraint::load(c.save(), &v).unwrap();
            assert_eq!(transcript(&loaded, &CALLS), transcript(&expected, &CALLS), "strategy {index}, loaded");
        }
    }
}

#[test]
fn both_kinds_of_extern_can_be_bound_around_precompiling_and_saving() {
    let v = call_vocab();
    let bind = |call: &mut Module, name: &str| match name {
        "begin_call" => call.bind(name, TokenSet::new([BEGIN_CALL])).unwrap(),
        _ => call.bind(name, null_schema()).unwrap(),
    };
    for options in strategies() {
        let mut expected = Module::new(&lark(CALL));
        expected.precompile(&v).unwrap();
        for name in ["begin_call", "payload"] { bind(&mut expected, name); }
        let expected = transcript(&expected.compile(&v).unwrap().__into_inner(), &CALLS);
        // How many of the externs are bound before the module is precompiled.
        for names in [["begin_call", "payload"], ["payload", "begin_call"]] {
            for before in 0..=2 {
                let mut call = Module::new(&lark(CALL));
                for name in &names[..before] { bind(&mut call, name); }
                call.precompile_with(&v, options.clone()).unwrap();
                let mut loaded = Module::load(&call.save(), Some(&v))
                    .unwrap_or_else(|error| panic!("{names:?}, {before} bound first: {error}"));
                for call in [&mut call, &mut loaded] {
                    for name in &names[before..] { bind(call, name); }
                    let c = call.compile_with(&v, options.clone())
                        .unwrap_or_else(|error| panic!("{names:?}, {before} bound first: {error}")).__into_inner();
                    assert_eq!(transcript(&c, &CALLS), expected, "{names:?}, {before} bound first");
                }
            }
        }
    }
}

#[test]
fn a_precompiled_lark_module_can_bind_different_tokens() {
    let v = call_vocab();
    let mut open = Module::new(&lark(CALL));
    open.precompile(&v).unwrap();
    // Two bindings of one precompiled module must not see each other's tokens.
    let compiled = [BEGIN_CALL, 7].map(|id| {
        let mut call = open.clone();
        call.bind("begin_call", TokenSet::new([id])).unwrap();
        call.bind("payload", null_schema()).unwrap();
        call
    });
    let mut both = Module::new(&lark("start: @first | @second"));
    both.bind("first", &compiled[0]).unwrap();
    both.bind("second", &compiled[1]).unwrap();
    for options in strategies() {
        for (index, id) in [BEGIN_CALL, 7].into_iter().enumerate() {
            let c = compiled[index].compile_with(&v, options.clone()).unwrap().__into_inner();
            assert_eq!(transcript(&c, &[&[]]), [(vec![id], false)]);
            assert!(accepts(&c, &[id, 5]));
        }
        let c = both.compile_with(&v, options).unwrap().__into_inner();
        assert_eq!(transcript(&c, &[&[]]), [(vec![7, BEGIN_CALL], false)]);
        assert!(accepts(&c, &[7, 5]) && accepts(&c, &[BEGIN_CALL, 0, 2, 1]));
    }
}

#[test]
fn lark_externs_compose_with_inline_schemas_and_compiled_constraints() {
    let v = call_vocab();
    let expected = {
        let mut call = Module::new(&Grammar::from_glrm(GLRM_CALL).unwrap());
        call.bind("begin_call", TokenSet::new([BEGIN_CALL])).unwrap();
        call.bind("payload", null_schema()).unwrap();
        transcript(&call.compile(&v).unwrap().__into_inner(), &CALLS)
    };
    let check = |module: &Module, what: &str| {
        for (index, options) in strategies().into_iter().enumerate() {
            let c = module.compile_with(&v, options.clone())
                .unwrap_or_else(|error| panic!("{what}, strategy {index}: {error}")).__into_inner();
            assert_eq!(transcript(&c, &CALLS), expected, "{what}, strategy {index}");
            let mut early = module.clone();
            early.precompile_with(&v, options.clone()).unwrap();
            let loaded = Module::load(&early.save(), Some(&v)).unwrap_or_else(|error| panic!("{what}, strategy {index}: {error}"));
            for module in [early, loaded] {
                let c = module.compile_with(&v, options.clone())
                    .unwrap_or_else(|error| panic!("{what}, strategy {index}, precompiled: {error}")).__into_inner();
                assert_eq!(transcript(&c, &CALLS), expected, "{what}, strategy {index}, precompiled");
            }
        }
    };
    // A compiled constraint in the grammar extern.
    for options in strategies() {
        let mut call = Module::new(&lark(CALL));
        call.bind("begin_call", TokenSet::new([BEGIN_CALL])).unwrap();
        call.bind("payload", null_schema().compile_with(&v, options).unwrap()).unwrap();
        check(&call, "compiled payload");
    }
    // An inline schema beside externs of either kind, and beside both.
    let mut call = Module::new(&lark(r#"start: <|begin_call|> "<" %json {"type": "null"} ">""#));
    call.bind("begin_call", TokenSet::new([BEGIN_CALL])).unwrap();
    check(&call, "inline schema and a token");
    let mut call = Module::new(&lark(r#"start: @begin "<" %json {"type": "null"} ">""#));
    call.bind("begin", TokenSet::new([BEGIN_CALL])).unwrap();
    check(&call, "inline schema and a token in a grammar extern");
    let mut call = Module::new(&lark("start: <|begin_call|> \"<\" (%json {\"type\": \"null\"} | @payload) \">\""));
    call.bind("begin_call", TokenSet::new([BEGIN_CALL])).unwrap();
    let mut with_compiled = call.clone();
    let nu_ll = Grammar::from_glrm("start s; nt s = \"nu\" \"ll\";").unwrap();
    with_compiled.bind("payload", nu_ll.compile(&v).unwrap()).unwrap();
    check(&with_compiled, "inline schema, a token and a compiled payload");
    call.bind("payload", nu_ll).unwrap();
    check(&call, "inline schema and both externs");
    // The whole call as a part of another grammar.
    let mut inner = Module::new(&lark(CALL));
    inner.bind("begin_call", TokenSet::new([BEGIN_CALL])).unwrap();
    inner.bind("payload", null_schema()).unwrap();
    let mut outer = Module::new(&lark("start: @call"));
    outer.bind("call", &inner).unwrap();
    check(&outer, "nested");
}

fn module_expr(value: impl Into<glrmask::Expr>) -> glrmask::Result<glrmask::Module> {
    let grammar = glrmask::Grammar::from_glrm("extern grammar VALUE start root nt root = VALUE")?;
    let mut module = glrmask::Module::new(&grammar);
    module.bind("VALUE", value)?;
    Ok(module)
}
