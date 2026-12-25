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
        let taken = next.commit_token(id as u32).unwrap();
        if (offered, taken) != (expected, expected) {
            wrong.push(format!(
                "after {:?}, {:?} is offered: {offered}, taken: {taken}, right: {expected}",
                String::from_utf8_lossy(text),
                String::from_utf8_lossy(token),
            ));
        }
        if next_one.commit_token(id as u32).unwrap() && taken && depth > 0 {
            text.extend(token);
            compare(&next, &next_one, tokens, text, depth - 1, wrong);
            text.truncate(text.len() - token.len());
        }
    }
}

/// Link the grammars, the outermost with `outer` and the others with `inner`.
fn link(case: &Case, vocab: &Vocab, outer: &MaskStrategy, inner: Option<&MaskStrategy>) -> Constraint {
    let options = |strategy: &MaskStrategy| CompileOptions::default().mask_strategy(strategy.clone());
    let mut modules = Vec::<(&str, Module)>::new();
    for (name, source) in case.linked.iter().rev() {
        let mut module = Module::new(&Grammar::from_glrm(source).unwrap());
        for (child, linked) in modules.extract_if(.., |(child, _)| source.contains(&format!("extern grammar {child}\n"))) {
            module = match inner {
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
                assert_eq!(state.commit_bytes(text.as_bytes()).unwrap(), right, "{text:?} in {}", case.one);
            }
        }
        for outer in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
            for inner in [None, Some(MaskStrategy::FAST_MASKS), Some(MaskStrategy::FAST_COMPILE)] {
                let linked = link(case, &vocab, &outer, inner.as_ref());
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
