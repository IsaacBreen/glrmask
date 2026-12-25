//! A terminal ends at its longest match, also if the bytes that would make it
//! longer belong to another grammar. After the "a" of a linked `t T = /ab?/`, the
//! host's "bc" can't follow: the "b" is part of T. The static mask of linked
//! grammars offered it, and `commit_token` refused it.
use glrmask::{CompileOptions, Constraint, ConstraintState, Grammar, MaskStrategy, Module, Vocab};

struct Case {
    /// Each grammar with the names of its externs. The first is the outermost one.
    linked: &'static [(&'static str, &'static str)],
    /// The same rules in one grammar.
    one: &'static str,
    /// Texts that can go on or end, and texts that can't.
    possible: &'static [&'static str],
    impossible: &'static [&'static str],
}

const CASES: [Case; 10] = [
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nnt r = c \"bc\"\n"),
            ("c", "start i\nnt i = T\nt T = /ab?/\n"),
        ],
        one: "start r\nnt r = T \"bc\"\nt T = /ab?/\n",
        possible: &["a", "ab", "abb", "abbc"],
        impossible: &["abc", "ac"],
    },
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nnt r = T c\nt T = /a+/\n"),
            ("c", "start i\nnt i = \"ab\" | \"b\" \"c\"\n"),
        ],
        one: "start r\nnt r = T (\"ab\" | \"b\" \"c\")\nt T = /a+/\n",
        possible: &["a", "aab", "aabc"],
        impossible: &["ac", "aba"],
    },
    // Two links apart.
    Case {
        linked: &[
            ("", "start r\nextern grammar m\nnt r = m \"bc\"\n"),
            ("m", "start m\nextern grammar c\nnt m = c | \"c\" m\n"),
            ("c", "start i\nnt i = T\nt T = /ab?/\n"),
        ],
        one: "start r\nnt r = m \"bc\"\nnt m = T | \"c\" m\nt T = /ab?/\n",
        possible: &["ca", "cab", "ccabbc"],
        impossible: &["cabc", "cac"],
    },
    // Three readings with the same stack, each with a restriction of its own.
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nnt r = c /[abc]/ /[abc]/\n"),
            ("c", "start i\nnt i = T | U | V\nt T = /a(bc)?/\nt U = /a(bb)?/\nt V = /a(ba)?/\n"),
        ],
        one: "start r\nnt r = p /[abc]/ /[abc]/\nnt p = T | U | V\nt T = /a(bc)?/\nt U = /a(bb)?/\nt V = /a(ba)?/\n",
        possible: &["abc", "abb", "aba", "abcab"],
        impossible: &["abcabc"],
    },
    // Two readings with different stacks.
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nextern grammar d\nnt r = c \"bbc\" | d \"b\" \"cc\"\n"),
            ("c", "start i\nnt i = T\nt T = /a(bb)?/\n"),
            ("d", "start i\nnt i = T\nt T = /a(bc)?/\n"),
        ],
        one: "start r\nnt r = T \"bbc\" | U \"b\" \"cc\"\nt T = /a(bb)?/\nt U = /a(bc)?/\n",
        possible: &["abbbbc", "abcbcc"],
        impossible: &["abbc", "abcc"],
    },
    // Text that the host ignores.
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nnt r = \"c\" c \"b\"\nt GAP = / +/\nignore GAP\n"),
            ("c", "start i\nnt i = T\nt T = /a( b)?/\n"),
        ],
        one: "start r\nnt r = \"c\" T \"b\"\nt T = /a( b)?/\nt GAP = / +/\nignore GAP\n",
        possible: &["c a b", "ca b b", "cab", "ca  b"],
        impossible: &["ca bb b", "cabb"],
    },
    // The child twice, without anything between.
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nnt r = c | c c \" \"\n"),
            ("c", "start i\nnt i = T\nt T = /[bc][ab]?/\n"),
        ],
        one: "start r\nnt r = T | T T \" \"\nt T = /[bc][ab]?/\n",
        possible: &["b", "bbba ", "cbbb "],
        impossible: &["bba", "ba "],
    },
    // The same with a grammar between the host and the child.
    Case {
        linked: &[
            ("", "start r\nextern grammar m\nnt r = m | m m \" \"\n"),
            ("m", "start j\nextern grammar c\nnt j = c\n"),
            ("c", "start i\nnt i = T\nt T = /[bc][ab]?/\n"),
        ],
        one: "start r\nnt r = T | T T \" \"\nt T = /[bc][ab]?/\n",
        possible: &["b", "bbba ", "cbbb "],
        impossible: &["bba", "ba "],
    },
    // Two children with the same terminal, one after the other.
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nextern grammar d\nnt r = c | c d \" \"\n"),
            ("c", "start i\nnt i = T\nt T = /[bc][ab]?/\n"),
            ("d", "start j\nnt j = U\nt U = /[bc][ab]?/\n"),
        ],
        one: "start r\nnt r = T | T U \" \"\nt T = /[bc][ab]?/\nt U = /[bc][ab]?/\n",
        possible: &["b", "bbba ", "cbbb "],
        impossible: &["bba", "ba "],
    },
    // The child twice, with a terminal of the host between.
    Case {
        linked: &[
            ("", "start r\nextern grammar c\nnt r = c T c\nt T = /b+c?/\n"),
            ("c", "start i\nnt i = U\nt U = /[ac]b?/\n"),
        ],
        one: "start r\nnt r = U T U\nt T = /b+c?/\nt U = /[ac]b?/\n",
        possible: &["abbcc", "cbba", "abbca"],
        impossible: &["aba", "abc"],
    },
];

const LETTERS: [u8; 4] = *b"abc ";

/// Every text of one or two letters, and some of three.
fn tokens() -> Vec<Vec<u8>> {
    let mut tokens = LETTERS.map(|letter| vec![letter]).to_vec();
    for first in LETTERS {
        tokens.extend(LETTERS.map(|second| vec![first, second]));
    }
    tokens.extend([b"bbc", b"abc", b"abb", b"bcc", b" bb", b"cab", b"bca"].map(|token| token.to_vec()));
    tokens
}

fn allows(state: &ConstraintState, token: usize) -> bool {
    state.mask()[token / 32] >> (token % 32) & 1 == 1
}

/// Compare the masks with those of one grammar and with what `commit_token` takes.
fn compare(
    linked: &ConstraintState,
    one: &ConstraintState,
    tokens: &[Vec<u8>],
    text: &mut Vec<u8>,
    depth: usize,
    wrong: &mut Vec<String>,
) {
    assert_eq!(linked.is_accepting(), one.is_accepting(), "after {:?}", String::from_utf8_lossy(text));
    for (id, token) in tokens.iter().enumerate() {
        let (mut next, mut next_one) = (linked.clone(), one.clone());
        let (offered, expected) = (allows(linked, id), allows(one, id));
        let taken = next.commit_token(id as u32);
        if (offered, taken) != (expected, expected) {
            wrong.push(format!(
                "after {:?}, {:?} is offered: {offered}, taken: {taken}, right: {expected}",
                String::from_utf8_lossy(text),
                String::from_utf8_lossy(token),
            ));
        }
        if next_one.commit_token(id as u32) && taken && depth > 0 {
            text.extend(token);
            compare(&next, &next_one, tokens, text, depth - 1, wrong);
            text.truncate(text.len() - token.len());
        }
    }
}

/// Link the grammars, the outermost with `outer` and the others with `inner`.
fn link(
    grammars: &[(&str, impl AsRef<str>)],
    vocab: &Vocab,
    outer: &MaskStrategy,
    inner: Option<&MaskStrategy>,
) -> Constraint {
    let options = |strategy: &MaskStrategy| CompileOptions::default().mask_strategy(strategy.clone());
    let mut modules = Vec::<(&str, Module)>::new();
    for (name, source) in grammars.iter().rev() {
        let source: &str = source.as_ref();
        let mut module = Module::new(&Grammar::from_glrm(source).unwrap());
        for (child, linked) in modules.extract_if(.., |(child, _)| source.contains(&format!("extern grammar {child}\n"))) {
            match inner {
                Some(strategy) => module.bind(child, linked.compile_with(vocab, options(strategy)).unwrap()),
                None => module.bind(child, &linked),
            }
            .unwrap();
        }
        modules.push((name, module));
    }
    modules.pop().unwrap().1.compile_with(vocab, options(outer)).unwrap()
}

#[test]
fn a_terminal_of_another_grammar_takes_its_longest_match() {
    let tokens = tokens();
    let vocab = Vocab::new((0u32..).zip(tokens.iter().cloned())).unwrap();
    let mut all = String::new();
    for case in &CASES {
        let one = Grammar::from_glrm(case.one).unwrap().compile(&vocab).unwrap();
        for (texts, right) in [(case.possible, true), (case.impossible, false)] {
            for text in texts {
                let mut state = one.start();
                assert_eq!(state.commit_bytes(text.as_bytes()), right, "{text:?} in {}", case.one);
            }
        }
        for outer in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
            for inner in [None, Some(MaskStrategy::FAST_MASKS), Some(MaskStrategy::FAST_COMPILE)] {
                let linked = link(case.linked, &vocab, &outer, inner.as_ref());
                let loaded = Constraint::load(&linked.save(), &vocab).unwrap();
                for (what, constraint) in [("linked", &linked), ("loaded", &loaded)] {
                    let mut wrong = Vec::new();
                    compare(&constraint.start(), &one.start(), &tokens, &mut Vec::new(), 3, &mut wrong);
                    if !wrong.is_empty() {
                        wrong.sort_by_key(String::len);
                        let first = wrong[..wrong.len().min(4)].join("; ");
                        all += &format!(
                            "{what}, {outer:?}, parts {inner:?}, {:?}: {} wrong: {first}\n",
                            case.one,
                            wrong.len(),
                        );
                    }
                }
            }
        }
    }
    assert!(all.is_empty(), "It should be so, and is not:\n{all}");
}

/// The terminals of the items "a " and "ab". Eight items later, the "c" of a "ca" or the
/// "b" of a "ba" makes them longer, and then the "a" can't follow.
const T: &str = "t T = /a( ([abc][ ab]){7}c)?/\n";
const U: &str = "t U = /a( ([abc][ ab]){7}b)?/\n";
const V: &str = "t V = /a(b([abc][ ab]){7}c)?/\n";

/// Every "a " can be T or U, and both leave the same stack. Eight of them have 256
/// readings, each with exclusions of its own.
#[test]
fn many_readings_are_the_same_in_linked_grammars() {
    let items = "nt r = i | r i\nnt i";
    let one = format!("start r\n{items} = T \" \" | U \" \" | V \"b\" | \"ba\" | \"ca\"\n{T}{U}{V}");
    let linked = [
        // All three terminals in the child.
        vec![
            ("", format!("start r\nextern grammar c\n{items} = c | \"ba\" | \"ca\"\n")),
            ("c", format!("start i\nnt i = T \" \" | U \" \" | V \"b\"\n{T}{U}{V}")),
        ],
        // One in the host, so that no reading belongs to one of them alone.
        vec![
            ("", format!("start r\nextern grammar c\n{items} = c | U \" \" | \"ba\" | \"ca\"\n{U}")),
            ("c", format!("start i\nnt i = T \" \" | V \"b\"\n{T}{V}")),
        ],
        // Three children, the first with nothing but T.
        vec![
            (
                "",
                format!(
                    "start r\nextern grammar c\nextern grammar d\nextern grammar e\n{items} = c \" \" | d | e\n"
                ),
            ),
            ("c", format!("start i\nnt i = T\n{T}")),
            ("d", format!("start i\nnt i = U \" \" | V \"b\"\n{U}{V}")),
            ("e", "start i\nnt i = \"b\" \"a\" | \"c\" \"a\"\n".to_owned()),
        ],
        // Two links apart.
        vec![
            ("", "start r\nextern grammar m\nnt r = m | r m\n".to_owned()),
            (
                "m",
                format!(
                    "start i\nextern grammar c\nnt i = c \" \" | U \" \" | V \"b\" | \"ba\" | \"ca\"\n{U}{V}"
                ),
            ),
            ("c", format!("start i\nnt i = T\n{T}")),
        ],
    ];
    let texts = [
        ("a a a a a a a a cabacacababacaba", true),
        // V takes the last "c", so only a "b" can follow it.
        ("a a a aba a a a cabacacb", true),
        ("a a a aba a a a cabacaca", false),
    ];
    compare_along_texts(&one, &linked, &texts);
}

/// Open over the eleven items that follow it. A "b" after them makes it longer, and then
/// only a space can follow.
const W: &str = "t W = /c( ([abc][ ab]){11}b)?/\n";

/// Every reading has the exclusion of the host's W, and beside it those of the child,
/// which are different for each.
#[test]
fn readings_that_share_an_exclusion_of_the_host_are_the_same() {
    let items = "T \" \" | U \" \" | V \"b\" | \"ba\" | \"ca\"";
    let one = format!("start s\nnt s = W \" \" r\nnt r = i | r i\nnt i = {items}\n{T}{U}{V}{W}");
    let linked = [
        vec![
            (
                "",
                format!(
                    "start s\nextern grammar c\nnt s = W \" \" r\nnt r = i | r i\nnt i = c | \"ba\" | \"ca\"\n{W}"
                ),
            ),
            ("c", format!("start i\nnt i = T \" \" | U \" \" | V \"b\"\n{T}{U}{V}")),
        ],
        // All items in the child.
        vec![
            ("", format!("start s\nextern grammar c\nnt s = W \" \" c\n{W}")),
            ("c", format!("start r\nnt r = i | r i\nnt i = {items}\n{T}{U}{V}")),
        ],
    ];
    let texts = [
        ("c a a a a a a a a cacaa ca", true),
        ("c a a a a a a a a cacaa ba", false),
        ("c a a a aba a a a cacacaa a ", true),
        ("c a a a aba a a a cacacaba", false),
        // V takes the last "c", as above.
        ("c a a a aba a a a cacacacba ", true),
        ("c a a a aba a a a cacacaca", false),
    ];
    compare_along_texts(&one, &linked, &texts);
}

/// The same with up to 63 stacks at once that have several readings. The first items can
/// stay on the stack as p or q, and each of those takes a "bb" at the end.
#[test]
fn many_stacks_that_share_an_exclusion_of_the_host_are_the_same() {
    let child = format!(
        "nt r = m | p r \"bb\" | q r \"bb\"\nnt p = T \" \"\nnt q = U \" \"\nnt m = i | m i\n\
         nt i = T \" \" | U \" \" | V \"b\" | \"ba\" | \"ca\"\n{T}{U}{V}"
    );
    let one = format!("start s\nnt s = W \" \" r\n{child}{W}");
    let linked = [vec![
        ("", format!("start s\nextern grammar c\nnt s = W \" \" c\n{W}")),
        ("c", format!("start r\n{child}")),
    ]];
    let texts = [
        ("c a a a a a a cabbbbbbbb", true),
        ("c a a a a a a cacabbbbbb", true),
        // The seventh "b" stands after eleven items, so W takes it.
        ("c a a a a a a cacabbbbbbbb", false),
        ("c a a a aba a cacabbbbbb", true),
    ];
    compare_along_texts(&one, &linked, &texts);
}

/// Compare the masks of linked grammars with those of `one` along each text. If it is
/// wrong, its last letter is refused.
fn compare_along_texts(one: &str, linked: &[Vec<(&str, String)>], texts: &[(&str, bool)]) {
    let vocab = Vocab::new((0u32..).zip(tokens())).unwrap();
    let one = Grammar::from_glrm(one).unwrap().compile(&vocab).unwrap();
    for &(text, right) in texts {
        assert_eq!(one.start().commit_bytes(text.as_bytes()), right, "{text:?}");
    }
    for grammars in linked {
        for outer in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
            for inner in [None, Some(MaskStrategy::FAST_MASKS), Some(MaskStrategy::FAST_COMPILE)] {
                let constraint = link(grammars, &vocab, &outer, inner.as_ref());
                for &(text, right) in texts {
                    let (mut state, mut state_of_one) = (constraint.start(), one.start());
                    for at in 0..text.len() {
                        let place = || format!("{outer:?}, parts {inner:?}, {grammars:?}, after {:?}", &text[..at]);
                        assert_eq!(state.mask(), state_of_one.mask(), "{}", place());
                        let letter = &text.as_bytes()[at..=at];
                        let taken = right || at + 1 < text.len();
                        assert_eq!(state.commit_bytes(letter), taken, "{}", place());
                        assert_eq!(state_of_one.commit_bytes(letter), taken, "{}", place());
                    }
                    assert_eq!(state.is_accepting(), right, "{outer:?}, parts {inner:?}, {grammars:?}, {text:?}");
                }
            }
        }
    }
}
