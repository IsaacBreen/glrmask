//! Where an extern may stand: linked grammars have the masks of the same grammar written in one piece.

use glrmask::{CompileOptions, Constraint, Grammar, MaskStrategy, Module, Vocab};

static FAST: [MaskStrategy; 2] = [MaskStrategy::FAST_COMPILE, MaskStrategy::FAST_MASKS];

fn options(strategy: &MaskStrategy) -> CompileOptions {
    CompileOptions::default().mask_strategy(strategy.clone())
}

/// `parent` with `X` bound to `child`; the strategies of the parts say which were compiled before.
fn linked(
    (parent, child): (&str, &str), vocab: &Vocab,
    outer: Option<&MaskStrategy>, inner: Option<&MaskStrategy>, last: &MaskStrategy,
) -> glrmask::Result<Constraint> {
    let mut module = Module::new(&Grammar::from_glrm(&format!("extern grammar X {parent}"))?);
    if let Some(strategy) = outer { module.precompile_with(vocab, options(strategy))?; }
    let child = Grammar::from_glrm(child)?;
    match inner {
        Some(strategy) => module.bind("X", &child.compile_with(vocab, options(strategy))?)?,
        None => module.bind("X", &child)?,
    }
    module.compile_with(vocab, options(last))
}

/// Compares every mask after every text of at most `length` letters that `flat` allows.
fn assert_same_masks(linked: &Constraint, flat: &Constraint, letters: &[u8], length: usize, name: &str) {
    let mut texts = vec![Vec::new()];
    let mut compared = 0;
    while let Some(text) = texts.pop() {
        let (mut left, mut right) = (linked.start(), flat.start());
        assert_eq!(left.commit_bytes(&text), right.commit_bytes(&text), "{name}: {text:?}");
        let (mask, expected) = (left.mask(), right.mask());
        assert_eq!(mask, expected, "{name}: mask after {:?}", String::from_utf8_lossy(&text));
        assert_eq!(left.is_accepting(), right.is_accepting(), "{name}: end after {text:?}");
        compared += 1;
        if text.len() < length {
            for &letter in letters {
                if expected[letter as usize / 32] >> (letter % 32) & 1 != 0 {
                    texts.push([&text[..], &[letter]].concat());
                }
            }
        }
    }
    assert!(compared > 2 * length, "{name}: only {compared} texts");
}

/// Every byte, and tokens that end and begin the letters' items and children more than once.
fn letters() -> Vocab {
    let long: [&[u8]; 14] = [
        b"xa", b"ax", b"xx", b"xb", b"bx", b"axax", b"xax", b"axb", b"xy", b"yx", b"yxa", b"axyx", b"xxx", b"xxy",
    ];
    Vocab::new((0..256u32).map(|byte| (byte, vec![byte as u8])).chain((300..).zip(long.map(<[u8]>::to_vec)))).unwrap()
}

#[test]
fn an_extern_can_end_one_item_and_begin_the_next() {
    let vocab = letters();
    // The slot is spelled `X`; the flat grammar puts the child's rule there.
    let parents = [
        r#"start s nt s = i | s i nt i = "a" | "a" X | X"#,
        r#"start s nt s = i | s i nt i = "a" | "a" X | X "b""#,
        r#"start s nt s = i | s i nt i = "a" X? | X "b" | X X"#,
        r#"start s nt s = i | s i nt i = N | N X | X t N = /ab?/"#,
        r#"start s nt s = u X "b" | "a" X nt u = "a" | "a" u"#,
        r#"start s nt s = i | i s nt i = "a" i "b" | "a" X | X"#,
        r#"start s nt s = l | s "b" l nt l = "a"? | "a"? X l?"#,
    ];
    let children = [r#""x""#, r#""x" "y"?"#, r#""x" | c "x""#, r#""x" c? "y""#, r#""x"?"#];
    for parent in parents {
        for child in children {
            let source = format!("start c nt c = {child}");
            let flat = Grammar::from_glrm(&format!("{} nt c = {child}", parent.replace('X', "c"))).unwrap()
                .compile_with(&vocab, options(&FAST[0])).unwrap();
            for outer in [None, Some(&FAST[0]), Some(&FAST[1])] {
                for inner in [None, Some(&FAST[0]), Some(&FAST[1])] {
                    for last in &FAST {
                        let name = format!("{parent} with {child}, {outer:?} {inner:?} {last:?}");
                        let linked = linked((parent, &source), &vocab, outer, inner, last)
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        assert_same_masks(&linked, &flat, b"abxy", 5, &name);
                        let loaded = Constraint::load(&linked.save(), &vocab).unwrap();
                        assert_same_masks(&loaded, &flat, b"abxy", 3, &name);
                    }
                }
            }
        }
    }
}

#[test]
fn externs_of_an_extern_and_two_externs_can_stand_there_too() {
    let vocab = letters();
    let grammar = |source: &str| Grammar::from_glrm(source).unwrap();
    let bound = |parent: &str, parts: Vec<(&str, Module)>, before: Option<&MaskStrategy>| {
        let mut module = Module::new(&grammar(parent));
        if let Some(strategy) = before {
            module.precompile_with(&vocab, options(strategy)).unwrap();
            module = Module::load(&module.save(), Some(&vocab)).unwrap();
        }
        for (name, part) in parts { module.bind(name, part).unwrap(); }
        module
    };
    let middles = [r#""x" | "x" Y | Y"#, r#"m nt m = "x" | m Y | Y "x""#];
    let parents = [r#""a" | "a" X | X"#, r#""a" | "a" X | X "b""#, r#""a" X? | X "b" | X X"#];
    for before in [None, Some(&FAST[0]), Some(&FAST[1])] {
        for last in &FAST {
            for middle in middles {
                for parent in parents {
                    let name = format!("{parent} with {middle}, {before:?} {last:?}");
                    let flat = grammar(&format!(
                        "start s nt s = i | s i nt i = {} nt c = {} nt d = \"y\"",
                        parent.replace('X', "c"), middle.replace('Y', "d"),
                    )).compile_with(&vocab, options(&FAST[0])).unwrap();
                    let inner = Module::new(&grammar(r#"start d nt d = "y""#));
                    let middle = bound(&format!("extern grammar Y start c nt c = {middle}"), vec![("Y", inner)], before);
                    let linked = bound(&format!("extern grammar X start s nt s = i | s i nt i = {parent}"), vec![("X", middle)], before)
                        .compile_with(&vocab, options(last)).unwrap_or_else(|error| panic!("{name}: {error}"));
                    assert_same_masks(&linked, &flat, b"abxy", 5, &name);
                }
            }
            // Both children begin with the same letter.
            let two = r#"start s nt s = i | s i nt i = "a" | "a" X | X | Y"#;
            let flat = grammar(&format!("{} nt c = \"x\" nt d = \"x\" \"y\"?", two.replace('X', "c").replace('Y', "d")))
                .compile_with(&vocab, options(&FAST[0])).unwrap();
            let parts = vec![
                ("X", Module::new(&grammar(r#"start c nt c = "x""#))),
                ("Y", Module::new(&grammar(r#"start d nt d = "x" "y"?"#))),
            ];
            let name = format!("two externs, {before:?} {last:?}");
            let linked = bound(&format!("extern grammar X extern grammar Y {two}"), parts, before)
                .compile_with(&vocab, options(last)).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_same_masks(&linked, &flat, b"abxy", 5, &name);
        }
    }
}

#[test]
fn a_call_can_be_a_javascript_expression_or_line_of_its_own() {
    let source = include_str!("../src/programmatic_js/javascript.glrm").replace("\r\n", "\n");
    let child = r#"start c nt c = "@f(" ( "1" | "[" "2" "]" ) ")""#;
    let long: [&[u8]; 8] = [b"@f(", b")\n", b"\n@", b";\n@f(", b")\n@f(1", b"a\n@", b" @f", b"))"];
    let vocab = Vocab::new((0..256u32).map(|byte| (byte, vec![byte as u8]))
        .chain((300..).zip(long.map(<[u8]>::to_vec)))).unwrap();
    let texts: [&[u8]; 4] = [
        b"@f(1)\n@f([2]);\na = @f(1)\n",
        b"a\n@f(1)\nif (a) @f(1)\nelse { @f([2]) }\n",
        b"let a = @f(1) + 1;\nfor (;;) @f(1)\n",
        b"(@f(1));\nreturn_1\n@f(1)\nb",
    ];
    for (place, slot) in [("nt primary_expression =\n", "    X |\n"), ("nt expression_statement =\n", "    X ( ';' | ASI_LINE ) |\n")] {
        assert_eq!(source.matches(place).count(), 1);
        let parent = source.replace(place, &format!("{place}{slot}"));
        // One terminal: JavaScript's white space and comments don't belong inside the child.
        let flat = Grammar::from_glrm(&format!(
            "{}\nt CALL_OF_ITS_OWN = {} ;\n", source.replace(place, &format!("{place}{}", slot.replace('X', "CALL_OF_ITS_OWN"))),
            child.split_once("c = ").unwrap().1,
        )).unwrap().compile_with(&vocab, options(&FAST[0])).unwrap();
        for last in &FAST {
            let linked = linked((&parent, child), &vocab, None, None, last).unwrap();
            let mut calls = 0;
            for text in texts {
                let (mut left, mut right) = (linked.start(), flat.start());
                for (at, &byte) in text.iter().enumerate() {
                    assert_eq!(left.mask(), right.mask(), "{slot:?} {last:?}: {:?}", String::from_utf8_lossy(&text[..at]));
                    assert_eq!(left.is_accepting(), right.is_accepting());
                    let taken = right.commit_bytes(&[byte]);
                    assert_eq!(left.commit_bytes(&[byte]), taken);
                    if !taken { break; }
                    calls += usize::from(byte == b'@');
                }
                assert_eq!(left.mask(), right.mask());
            }
            assert!(calls >= 4, "only {calls} calls were read");
        }
    }
}

#[test]
fn an_extern_between_two_literals_links_as_in_the_docs() {
    let vocab = Vocab::new((0..256u32).map(|byte| (byte, vec![byte as u8]))
        .chain([(300, b"r>{\"".to_vec()), (301, b"\"}</".to_vec())])).unwrap();
    let schema = r#"{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}"#;
    let weather = Grammar::from_json_schema(schema).unwrap();
    let parent = Grammar::from_glrm(r#"extern grammar ARGS start call nt call = "<weather>" ARGS "</weather>""#).unwrap();
    let flat = Grammar::from_lark(&format!("start: \"<weather>\" args \"</weather>\"\nargs: %json {schema}\n")).unwrap()
        .compile_with(&vocab, options(&FAST[0])).unwrap();
    for strategy in &FAST {
        let mut call = Module::new(&parent);
        call.bind("ARGS", weather.compile_with(&vocab, options(strategy)).unwrap()).unwrap();
        let linked = call.compile_with(&vocab, options(strategy)).unwrap();
        let (mut left, mut right) = (linked.start(), flat.start());
        for &byte in b"<weather>{\"city\": \"Perth\"}</weather>" {
            assert_eq!(left.mask(), right.mask());
            assert!(left.commit_bytes(&[byte]) && right.commit_bytes(&[byte]));
        }
        assert!(left.is_accepting() && right.is_accepting());
    }
}
