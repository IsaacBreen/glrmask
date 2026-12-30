//! What may follow a text, and whether it is complete, where one terminal can be
//! read in several ways. Random grammars found these; the expected answers come
//! from a recognizer that shares no code with this library.
use glrmask::test_modes::MaskMode;
use glrmask::{Grammar, Vocab};

struct Case {
    source: &'static str,
    text: &'static str,
    complete: bool,
    allowed: &'static [&'static str],
    refused: &'static [&'static str],
}

fn check(cases: &[Case]) {
    for Case { source, text, complete, allowed, refused } in cases {
        // Every byte, then the tokens.
        let words = (0..128u8).map(|byte| vec![byte]).chain(allowed.iter().chain(*refused).map(|word| word.as_bytes().to_vec()));
        let vocab = Vocab::new((0u32..).zip(words)).unwrap();
        for mode in MaskMode::ALL {
            let constraint = Grammar::from_glrm(source).unwrap()
                .compile_with_build_options(&vocab, mode.build_options()).unwrap();
            let mut state = constraint.start();
            for byte in text.bytes() {
                assert!(state.commit_token(u32::from(byte)), "{mode:?}: {source}{text:?} is refused");
            }
            assert_eq!(state.is_accepting(), *complete, "{mode:?}: {source}{text:?} complete");
            let mask = state.mask();
            for (at, word) in allowed.iter().chain(*refused).enumerate() {
                let (id, expected) = (128 + at, at < allowed.len());
                assert_eq!(mask[id / 32] >> (id % 32) & 1 == 1, expected, "{mode:?}: {source}{word:?} after {text:?}");
                assert_eq!(state.clone().commit_token(id as u32), expected, "{mode:?}: {source}{word:?} committed after {text:?}");
            }
        }
    }
}

/// A repeat that is one of several alternatives went on after the others too.
#[test]
fn a_repeat_among_alternatives_goes_on_only_after_itself() {
    check(&[
        Case { source: "start s\nnt s = (\"a\"* | \"b\") eps\n", text: "", complete: true, allowed: &["a", "aa", "b"], refused: &["ba", "ab"] },
        Case { source: "start s\nnt s = (\"a\"+ | \"b\") eps\n", text: "b", complete: true, allowed: &[], refused: &["a", "b"] },
        Case { source: "start s\nnt s = \"a\" (\"c\"* | \"a\")\n", text: "a", complete: true, allowed: &["a", "c", "cc"], refused: &["ac"] },
        Case { source: "start s\nnt s = \"b\" ~ (x*)\nnt x = \"b\" | \"a\"*\n", text: "", complete: true, allowed: &["aa", "aba", "bbb"], refused: &["abba"] },
    ]);
}

/// After the first bytes of a terminal that starts with a loop, the text was called complete.
#[test]
fn the_start_of_a_terminal_is_not_a_complete_text() {
    check(&[
        Case { source: "start s\nnt s = eps | /b*a/\n", text: "b", complete: false, allowed: &["a", "b", "ba"], refused: &[] },
        Case { source: "start s\nnt s = /b*a/*\n", text: "b", complete: false, allowed: &["a", "ab", "b"], refused: &[] },
    ]);
}

/// Of two readings that end a terminal at different places, one was lost.
#[test]
fn both_readings_of_a_terminal_go_on() {
    check(&[
        Case { source: "start s\nnt s = /(ab)+/ /b*a/\n", text: "a", complete: false, allowed: &["b", "ba", "bab", "babb", "babba"], refused: &[] },
        Case { source: "start s\nnt s = \"a\" /(ab)+/ /b*a/\n", text: "aa", complete: false, allowed: &["b", "bab", "babb", "babba"], refused: &[] },
        Case { source: "start s\nt T = /a+b?/\nnt s = x T | /[ab]{2}/\nnt x = eps | s+ \"(\"\n", text: "aabbb", complete: false, allowed: &["(", "abb", "abb("], refused: &[] },
        Case { source: "start s\nnt s = \")\" | s /[ab]{2}/ (\"c\" ~ (\"a\"*))\n", text: ")abaaaa", complete: true, allowed: &["b", "ba", "bac"], refused: &[] },
        Case { source: "start s\nt GAP = \" \"\nignore GAP\nnt s = \"(\" x*\nnt x = /[ab]{2}/ | \"a\"\n", text: "(bbbbabb", complete: true, allowed: &["b", "ba ", "bab "], refused: &[] },
        Case { source: "start s\nnt s = x\nnt x = x+ \"b\" | \"a\" | /(ab)+/\n", text: "aabab", complete: true, allowed: &["a", "ab", "b"], refused: &[] },
    ]);
}

/// A text of ignored bytes alone is complete if the empty text is, also when they could begin a terminal.
#[test]
fn ignored_text_alone_is_as_complete_as_no_text() {
    check(&[Case { source: "start s\nt GAP = /c+/\nignore GAP\nnt s = eps | \"c\" \"a\"\n", text: "c", complete: true, allowed: &["a", "c", "ca"], refused: &[] }]);
}
