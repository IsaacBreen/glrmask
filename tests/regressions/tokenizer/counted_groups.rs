//! A counted group whose copies can have different lengths, followed by
//! something else: `/(b+){2}a/` used to allow nothing at all, because "bb" was
//! only ever read as one long copy. Every pattern here must behave like the
//! same pattern written out, from GLRM, Lark and JSON Schema, in every mode.
use glrmask::test_modes::MaskMode;
use glrmask::{ConstraintState, Grammar, Vocab};

const TOKENS: [&str; 13] =
    ["a", "b", "c", "\"", "bb", "ba", "bba", "bbb", "ab", "ca", "\"b", "a\"", "bc"];

fn vocab() -> Vocab {
    Vocab::new(TOKENS.iter().zip(0u32..).map(|(text, id)| (id, text.as_bytes().to_vec()))).unwrap()
}

fn compile(source: &str, kind: &str, mode: MaskMode, vocab: &Vocab) -> glrmask::ConstraintInner {
    let grammar = match kind {
        "glrm" => Grammar::from_glrm(source),
        "lark" => Grammar::from_lark(source),
        "json" => Grammar::from_json_schema(source),
        _ => unreachable!(),
    };
    grammar.unwrap().compile_with_build_options(vocab, mode.build_options()).unwrap()
}

fn write_pattern(pattern: &str, kind: &str) -> String {
    match kind {
        "glrm" => format!("start s\nnt s = /{pattern}/\n"),
        "lark" => format!("start: /{pattern}/\n"),
        "json" => {
            serde_json::json!({"type": "string", "pattern": format!("^(?:{pattern})$")}).to_string()
        }
        _ => unreachable!(),
    }
}

/// Every sequence of up to `depth` tokens, in both at once. Counts the complete
/// texts, so that two empty languages don't pass for a success.
fn compare(left: &ConstraintState, right: &ConstraintState, depth: usize, path: &str) -> usize {
    assert_eq!(left.mask(), right.mask(), "mask after {path:?}");
    assert_eq!(left.is_accepting(), right.is_accepting(), "end after {path:?}");
    let mut complete = usize::from(left.is_accepting());
    if depth == 0 {
        return complete;
    }
    for (text, id) in TOKENS.iter().zip(0u32..) {
        if left.mask()[id as usize / 32] >> (id % 32) & 1 == 0 {
            continue;
        }
        let (mut left, mut right) = (left.clone(), right.clone());
        assert!(left.commit_token(id).unwrap() && right.commit_token(id).unwrap(), "{text:?} after {path:?}");
        complete += compare(&left, &right, depth - 1, &format!("{path}{text}"));
    }
    complete
}

/// Counted, and the same written out.
const PAIRS: [(&str, &str); 14] = [
    ("(b+){2}a", "b+b+a"),
    ("(b+){3}a", "b+b+b+a"),
    ("(b|bb){2}a", "(b|bb)(b|bb)a"),
    ("(b+c?){2}a", "b+c?b+c?a"),
    ("([bc]b*){2}a", "[bc]b*[bc]b*a"),
    ("(b+){1,2}a", "(b+|b+b+)a"),
    ("(b+){2,3}a", "(b+b+|b+b+b+)a"),
    ("(b|bb){2,3}a", "((b|bb)(b|bb)|(b|bb)(b|bb)(b|bb))a"),
    ("(b|bb|bc){1,2}a", "((b|bb|bc)|(b|bb|bc)(b|bb|bc))a"),
    ("(b|bb){0,2}a", "(|(b|bb)|(b|bb)(b|bb))a"),
    ("(b|ba|ab){0,2}c", "(|(b|ba|ab)|(b|ba|ab)(b|ba|ab))c"),
    ("(b+){2,}a", "b+b+(b+)*a"),
    ("(a|ab|bc){2}c", "(a|ab|bc)(a|ab|bc)c"),
    ("a(b|bb){2}(a|c)", "a(b|bb)(b|bb)(a|c)"),
];

#[test]
fn a_counted_group_is_the_same_as_written_out() {
    let vocab = vocab();
    for kind in ["glrm", "lark", "json"] {
        for (counted, written) in PAIRS {
            for mode in MaskMode::ALL {
                let left = compile(&write_pattern(counted, kind), kind, mode, &vocab);
                let right = compile(&write_pattern(written, kind), kind, mode, &vocab);
                let complete = compare(&left.start(), &right.start(), 5, "");
                assert!(complete > 0, "{kind} {counted}: no text can be finished");
            }
        }
    }
}

#[test]
fn two_capitalised_parts_in_a_json_string() {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
    for (pattern, right, wrong) in [
        (r"^([A-Z]\w*){2}$", ["AbCd", "AB", "ABCD"], "Abcd"),
        (r"^(\w+\s?){2,5}$", ["one two", "ab", "a b c d e"], "a"),
        (r"^([a-z]+-?){2,4}$", ["ab-cd", "ab", "a-b-c-d-"], "a-"),
    ] {
        let schema = serde_json::json!({"type": "string", "pattern": pattern}).to_string();
        for mode in MaskMode::ALL {
            let constraint = compile(&schema, "json", mode, &vocab);
            let accepts = |text: &str| {
                let mut state = constraint.start();
                format!("\"{text}\"").bytes().all(|byte| {
                    let offered = state.mask()[usize::from(byte) / 32] >> (byte % 32) & 1 == 1;
                    assert_eq!(offered, state.clone().commit_token(u32::from(byte)).unwrap());
                    offered && state.commit_token(u32::from(byte)).unwrap()
                }) && state.is_accepting()
            };
            for text in right {
                assert!(accepts(text), "{pattern} refuses {text:?}");
            }
            assert!(!accepts(wrong), "{pattern} accepts {wrong:?}");
        }
    }
}
