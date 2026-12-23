//! A repeat inside a choice, or next to a bounded repeat of the same thing,
//! repeats only itself.
//!
//! `"a" ("b" | "c"*)` once accepted `abc`, and `"b" "a"{2,} | "c" "a"?` once
//! accepted `caa`. Both let too much through in every import format, for static
//! and dynamic masks alike. `glrmask-grammar` checks the lowered rules of many
//! more expressions (`language_tests.rs`); this follows the masks.

use std::collections::BTreeSet;

use glrmask::{CompileOptions, Constraint, Grammar, MaskStrategy, Vocab};

const LETTERS: [&str; 3] = ["a", "b", "c"];
const LONGEST: usize = 5;

/// Every string the masks let through, one letter at a time, that may end there.
fn accepted(constraint: &Constraint) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut open = vec![String::new()];
    while let Some(text) = open.pop() {
        let mut state = constraint.start();
        for letter in text.bytes() {
            assert!(state.commit_token(u32::from(letter - b'a')));
        }
        if state.is_accepting() {
            found.insert(text.clone());
        }
        if text.len() == LONGEST {
            continue;
        }
        let mask = state.mask();
        for (id, letter) in LETTERS.iter().enumerate() {
            if mask[0] >> id & 1 != 0 {
                open.push(format!("{text}{letter}"));
            }
        }
    }
    found
}

fn check(source: &str, grammar: Grammar, expected: &[&str]) {
    let vocab = Vocab::new(LETTERS.iter().enumerate().map(|(id, letter)| (id as u32, letter.as_bytes().to_vec()))).unwrap();
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let options = CompileOptions::default().mask_strategy(strategy.clone());
        let constraint = grammar.compile_with(&vocab, options).unwrap();
        let expected = expected.iter().map(|text| text.to_string()).collect::<BTreeSet<_>>();
        assert_eq!(accepted(&constraint), expected, "{strategy:?}: {source}");
    }
}

fn lark(source: &str, expected: &[&str]) {
    check(source, Grammar::from_lark(source).unwrap(), expected);
}

fn glrm(source: &str, expected: &[&str]) {
    check(source, Grammar::from_glrm(source).unwrap(), expected);
}

fn ebnf(source: &str, expected: &[&str]) {
    check(source, Grammar::from_ebnf(source).unwrap(), expected);
}

const STAR: [&str; 6] = ["a", "ab", "ac", "acc", "accc", "acccc"];
const PLUS: [&str; 5] = ["ab", "ac", "acc", "accc", "acccc"];

#[test]
fn a_repeat_in_a_choice_goes_on_only_after_itself() {
    lark(r#"start: "a" ("b" | "c"*)"#, &STAR);
    lark(r#"start: "a" ("c"* | "b")"#, &STAR);
    lark(r#"start: "a" ["b" | "c"*]"#, &STAR);
    lark(r#"start: "a" ["b" | "c"+]"#, &STAR);
    lark(r#"start: "a" ("b" | "c"+)"#, &PLUS);
    glrm("start s; nt s = 'a' ('b' | 'c'*);", &STAR);
    glrm("start s; nt s = 'a' ('b' | 'c'+);", &PLUS);
    glrm("start s; nt s = 'a' ('b' | 'c'+)?;", &STAR);
    ebnf(r#"start ::= "a" ("b" | "c"*)"#, &STAR);
    ebnf(r#"start ::= "a" ("b" | "c"+)"#, &PLUS);
}

#[test]
fn it_was_right_without_a_neighbour_or_as_its_own_rule() {
    lark(r#"start: "b" | "c"*"#, &["", "b", "c", "cc", "ccc", "cccc", "ccccc"]);
    lark("start: \"a\" x\nx: \"b\" | \"c\"*", &STAR);
}

#[test]
fn an_open_repeat_does_not_open_a_bounded_one() {
    let glrm_source = "start s; nt s = 'b' 'a'{2,} | 'c' 'a'{0,1};";
    let expected = ["baa", "baaa", "baaaa", "c", "ca"];
    glrm(glrm_source, &expected);
}

#[test]
fn counted_items_of_a_list_keep_their_count() {
    // `~+` lists have at least one item, and an item is never empty.
    glrm("start s; nt s = 'b' ~+ ((('a'?){0,}));", &["a", "aa", "aaa", "aaaa", "aaaaa"]);
    glrm("start s; nt s = 'b' ~+ ((('a'?){2,3}));", &["a", "aa", "aaa"]);
}
