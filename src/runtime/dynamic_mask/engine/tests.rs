//! Masks against the commit itself, on grammars small enough to try everything.

use super::*;
use crate::compiler::glr::parser::advance_stacks;
use crate::{CompileOptions, Grammar, MaskStrategy, Vocab};

const CALLS: &str = r#"glrm 1; start root; ignore WS;
    t WS = /[ \n]+/;
    t NAME = /[a-z][a-z0-9]*/;
    t NUMBER = /[0-9]+(\.[0-9]+)?/;
    t STRING = /"([^"\\]|\\.)*"/;
    nt root = statement+;
    nt statement = "if" "(" value ")" statement | NAME "=" value ";" | value ";";
    nt value = NAME | NUMBER | STRING | value "(" values? ")" | value "+" value
        | value "++" | "[" values? "]";
    nt values = value ("," value)*;"#;

/// Every string is read in many ways at once, by the lexer and the parser.
const AMBIGUOUS: &str = r#"glrm 1; start root;
    t A = "a"; t AS = "a"+; t AB = /a+b?/; t B = "b"; t C = /[^ab]/;
    nt root = item*;
    nt item = A | AS | AB | pair | "(" root ")";
    nt pair = item B | A item C;"#;

const TEXT: &str = r##"glrm 1; start root;
    t WORD = /[^ .\n]{1,12}/; t GAP = " "; t STOP = "." " "?; t LINE = /[^\n]*\n/;
    nt root = (sentence | "#" LINE)+;
    nt sentence = WORD (GAP WORD)* STOP;"##;

/// Strings with limits, near which every character counts.
const LIMITS: &str = r##"glrm 1; start root; ignore WS;
    t WS = /[ \n]+/;
    t SHORT = /"([^"\\\x00-\x1f]|\\["\\n]){0,24}"/;
    t LONG = /'([^'\\\x00-\x1f]|\\['\\n]){3,200}'/;
    t WORDS = /<([^ >]+ ){0,20}[^ >]+>/;
    t HASH = /`[^`]*[0-9a-f]{16}[^`]*`/;
    t DIGITS = /[0-9]{1,40}/;
    nt root = item ("," item)*;
    nt item = SHORT | LONG | WORDS | HASH | DIGITS | DIGITS "." DIGITS | "[" root "]";"##;

fn tokens() -> Vec<Vec<u8>> {
    let mut tokens = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
    for text in [
        "if", "if(", "if (x", "a1", "ab", "aa", "aab", "aaab", "abab", "ba", "bb", "++", "+++", "+ +",
        "();", "()(", "[]", "[[", "],", "\"a", "\"\\\"", "\\\"\"", "\"\";", "12", "1.", ".5", "1.5;",
        " x", "  ", " \n", "\n\n", "x=1;", "=1;if", ";;", "a(b,c);", "aXb", "(a", "(ab)", ")b", "é",
        "日本", "日", " é", "é.", ". ", ". a", "a. ", "word", " word", " longer words.", "#x\n", "# a. b\n",
        "abcdefghijkl", "abcdefghijklm", "\u{1f600}", "'", "`", "<", ">", "' '", "\\n", "é日本é", "deadbeef",
        "0123456789abcdef", "0123456789abcdef0", "00000000", "a b c d e f g h", "the quick brown fox jumps",
    ] {
        tokens.push(text.as_bytes().to_vec());
    }
    tokens.extend([vec![0xe6, 0x97], vec![0xa5], vec![0x97, 0xa5], vec![0xf0, 0x9f], vec![0xff, b'a']]);
    // Enough tokens below one prefix for subtrees to be skipped.
    for first in "abcdefghij".chars() {
        for second in "abcxyz019.; ".chars() {
            for third in "abz1 \"".chars() {
                tokens.push(format!("a{first}{second}{third}").into_bytes());
                tokens.push(format!("\"{first}{second}{third}").into_bytes());
            }
        }
    }
    // Plain text of many lengths, in characters of one to four bytes.
    for characters in 1..=30 {
        for letters in ["x", "é", "日", "z\u{1f600}", "w w"] {
            tokens.push(letters.chars().cycle().take(characters).collect::<String>().into_bytes());
        }
    }
    tokens.sort();
    tokens.dedup();
    tokens
}

fn compile(source: &str) -> Constraint {
    let vocab = Vocab::new((0u32..).zip(tokens())).unwrap();
    Grammar::from_glrm(source)
        .unwrap()
        .compile_inner_with(
            &vocab,
            CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE),
        )
        .unwrap()
}

/// Follow some dozens of states, chosen by a fixed rule, and call `f` with each.
fn walk_states(constraint: &Constraint, mut f: impl FnMut(&ConstraintState) -> Vec<u32>) {
    let mut random = 0x9e37_79b9u32;
    for _ in 0..6 {
        let mut state = constraint.start_dynamic();
        for _ in 0..12 {
            let allowed = f(&state);
            if allowed.is_empty() {
                break;
            }
            random = random.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
            let token = allowed[(random >> 8) as usize % allowed.len()];
            assert!(state.commit_token(token));
        }
    }
}

#[test]
fn masks_allow_exactly_what_commits() {
    for source in [CALLS, AMBIGUOUS, TEXT, LIMITS] {
        let constraint = compile(source);
        assert_eq!(constraint.dynamic_engine_plan().err(), None, "{source}");
        let vocab = constraint.dynamic_mask_vocab_for_runtime();
        let tokens = tokens();
        text::USES.set(0);
        walk_states(&constraint, |state| {
            let mut mask = vec![0; constraint.mask_bit_len().div_ceil(32)];
            assert!(try_fill(state, vocab, None, &mut mask).unwrap());
            let mut allowed = Vec::new();
            for (id, token) in (0u32..).zip(&tokens) {
                let commits = state.clone().commit_token(id);
                let masked = mask[id as usize / 32] >> (id % 32) & 1 != 0;
                assert_eq!(masked, commits, "{:?} in\n{source}", String::from_utf8_lossy(token));
                if commits {
                    allowed.push(id);
                }
            }
            allowed
        });
        // Only strings with limits need the vocabulary sorted by length.
        assert!(text::USES.get() > 0 || source != LIMITS);
    }
}

#[test]
fn sets_of_stacks_advance_like_the_parser() {
    for source in [CALLS, AMBIGUOUS, TEXT, LIMITS] {
        let constraint = compile(source);
        let table: &GLRTable = &constraint.table;
        let mut stacks = Stacks::new();
        let mut compared = 0;
        walk_states(&constraint, |state| {
            stacks.clear(table);
            let mut known = FxHashMap::default();
            let mut set = |stacks: &mut Stacks, gss: &ParserGSS| {
                let parts = gss.partition_by_accumulator();
                assert!(parts.len() <= 1, "these states have one set of guards each");
                parts.first().map_or(NOTHING, |(part, _)| stacks.import(part, &mut known))
            };
            for (_, gss) in &state.state {
                if gss.partition_by_accumulator().len() != 1 {
                    continue;
                }
                let before = set(&mut stacks, gss);
                stacks.prepare(table, before);
                for terminal in 0..table.num_terminals {
                    let after = set(&mut stacks, &advance_stacks(table, gss, terminal));
                    assert_eq!(stacks.advance(table, before, terminal), after, "{terminal} in\n{source}");
                    assert!(after == NOTHING || has(stacks.may(table, before), terminal));
                    assert_eq!(stacks.admits(table, before, terminal), after != NOTHING);
                    let mut only = vec![0; stacks.may(table, before).len()];
                    only[terminal as usize / 64] |= 1 << (terminal % 64);
                    assert_eq!(stacks.admits_any(table, before, &only), after != NOTHING);
                    compared += usize::from(after != NOTHING);
                }
            }
            let mask = state.mask();
            (0..tokens().len() as u32).filter(|&id| mask[id as usize / 32] >> (id % 32) & 1 != 0).collect()
        });
        assert!(compared > 50);
    }
}
