//! An ignored terminal that looks like something the rules use. GLRMask used to
//! give both one number, so `"a" T "b"` with `t T = / +/`, `t GAP = / +/` and
//! `ignore GAP` refused "a b". A literal spelled like the name of the ignored
//! terminal was ignored in its place.
use glrmask::test_modes::MaskMode;
use glrmask::{Grammar, Vocab};

struct Case {
    grammar: fn() -> glrmask::Result<Grammar>,
    /// Texts, and whether each is one of the language.
    texts: &'static [(&'static str, bool)],
}

const CASES: [Case; 6] = [
    Case {
        grammar: || Grammar::from_glrm("start s\nnt s = \"a\" T \"b\"\nt T = / +/\nt GAP = / +/\nignore GAP\n"),
        texts: &[("a b", true), ("a  b", true), (" a b ", true), ("ab", false), ("a", false)],
    },
    // The ignored one comes first here.
    Case {
        grammar: || Grammar::from_glrm("ignore GAP\nt GAP = / +/\nt T = / +/\nstart s\nnt s = \"a\" T \"b\"\n"),
        texts: &[("a b", true), ("a  b", true), (" a b ", true), ("ab", false), ("a", false)],
    },
    // Every "x" is T or ignored, but one of them must be T.
    Case {
        grammar: || Grammar::from_glrm("start s\nnt s = \"a\" T \"b\"\nt T = \"x\"\nt GAP = \"x\"\nignore GAP\n"),
        texts: &[("axb", true), ("axxb", true), ("xaxxxbx", true), ("ab", false), ("xab", false)],
    },
    Case {
        grammar: || Grammar::from_lark("start: \"a\" WS \"b\"\nWS: / +/\n%ignore WS\n"),
        texts: &[("a b", true), ("a  b", true), (" a b ", true), ("ab", false), ("a", false)],
    },
    Case {
        grammar: || Grammar::from_glrm("start s\nnt s = \"a\" u\nt GAP = / +/\nnt u = \"GAP\"\nignore GAP\n"),
        texts: &[("aGAP", true), ("a GAP", true), (" a  GAP ", true), ("a", false), ("aGAPGAP", false)],
    },
    Case {
        grammar: || Grammar::from_glrm("start s\nnt s = \"GAP\" T\nt T = \"GAP\"\nt GAP = / +/\nignore GAP\n"),
        texts: &[("GAPGAP", true), ("GAP GAP ", true), ("GAP", false), ("GAPGAPGAP", false)],
    },
];

#[test]
fn an_ignored_terminal_is_no_other() {
    for (number, case) in CASES.iter().enumerate() {
        let texts = case.texts.iter().map(|(text, _)| text.as_bytes().to_vec());
        let vocab = Vocab::new((0u32..).zip((0..=255u8).map(|byte| vec![byte]).chain(texts))).unwrap();
        for mode in MaskMode::ALL {
            let constraint =
                (case.grammar)().unwrap().compile_with_build_options(&vocab, mode.build_options()).unwrap();
            for (token, &(text, expected)) in (256u32..).zip(case.texts) {
                let mut state = constraint.start();
                let committed = text.bytes().all(|byte| {
                    let offered = state.mask()[usize::from(byte) / 32] >> (byte % 32) & 1 == 1;
                    let committed = state.commit_token(u32::from(byte)).unwrap();
                    assert_eq!(offered, committed, "grammar {number}, {mode:?}: {:?} in {text:?}", byte as char);
                    committed
                });
                assert_eq!(committed && state.is_accepting(), expected, "grammar {number}, {mode:?}: {text:?}");
                let mut state = constraint.start();
                let offered = state.mask()[token as usize / 32] >> (token % 32) & 1 == 1;
                assert_eq!(offered, state.commit_token(token).unwrap(), "grammar {number}, {mode:?}: {text:?} as one token");
                assert_eq!(offered && state.is_accepting(), expected, "grammar {number}, {mode:?}: {text:?} as one token");
            }
        }
    }
}
