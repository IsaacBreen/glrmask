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
    compile_for(source, tokens())
}

fn compile_for(source: &str, tokens: Vec<Vec<u8>>) -> Constraint {
    let vocab = Vocab::new((0u32..).zip(tokens)).unwrap();
    Grammar::from_glrm(source)
        .unwrap()
        .compile_inner_with(
            &vocab,
            CompileOptions::default().mask_strategy(MaskStrategy::FAST_COMPILE),
        )
        .unwrap()
}

/// Follow some dozens of states, chosen by a fixed rule, and call `f` with each.
fn walk_states(constraint: &Constraint, steps: usize, mut f: impl FnMut(&ConstraintState) -> Vec<u32>) {
    let mut random = 0x9e37_79b9u32;
    for _ in 0..6 {
        let mut state = constraint.start_dynamic();
        for _ in 0..steps {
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
        walk_states(&constraint, 12, |state| {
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

/// A run of one character that can be cut into terminals in very many ways,
/// each with a stack of its own.
#[test]
fn long_runs_are_read_in_all_ways_at_once() {
    for rules in [
        r#"nt root = "x" | "-" root | "--" root;"#,
        r#"nt root = "x" | root "-" root | "-" root | "--" root;"#,
        r#"nt root = "x" | "-" root "y" | "--" root "yy";"#,
        r#"nt root = item*; nt item = "-" | "--" | "---" | "x" | "-" item "y";"#,
        r#"t RUN = "-"+; nt root = "x" | "-" root | "--" root "y" | RUN "y" root;"#,
    ] {
        // The short runs come first: they are too many ways already to pass
        // unnoticed, but not to wait for.
        for (longest, steps) in [(20, 6), (128, 2)] {
            let mut tokens = vec![b"x".to_vec(), b"y".to_vec(), b"-x".to_vec(), b"-y".to_vec()];
            for length in [1, 2, 3, 7, 16, longest - 1, longest] {
                for end in ["", "x", "xy", "y"] {
                    tokens.push([&vec![b'-'; length], end.as_bytes()].concat());
                }
                tokens.push(vec![b'y'; length]);
            }
            tokens.sort();
            tokens.dedup();
            let constraint = compile_for(&format!("glrm 1; start root; {rules}"), tokens.clone());
            let vocab = constraint.dynamic_mask_vocab_for_runtime();
            walk_states(&constraint, steps, |state| {
                let mut mask = vec![0; constraint.mask_bit_len().div_ceil(32)];
                assert!(try_fill(state, vocab, None, &mut mask).unwrap());
                let memory = MEMORY.take().unwrap();
                let (branches, bytes) = (memory.branches.len(), tokens.concat().len());
                assert!(branches < 40 * bytes, "{branches} branches for {bytes} bytes in {rules}");
                MEMORY.set(Some(memory));
                (0..tokens.len() as u32)
                    .filter(|&id| {
                        let commits = state.clone().commit_token(id);
                        let masked = mask[id as usize / 32] >> (id % 32) & 1 != 0;
                        assert_eq!(masked, commits, "{:?} in {rules}", tokens[id as usize]);
                        commits
                    })
                    .collect()
            });
        }
    }
}

#[test]
fn sets_of_stacks_advance_like_the_parser() {
    for source in [CALLS, AMBIGUOUS, TEXT, LIMITS] {
        let constraint = compile(source);
        let table: &GLRTable = &constraint.table;
        let mut stacks = Stacks::new();
        let mut compared = 0;
        walk_states(&constraint, 12, |state| {
            stacks.clear(table);
            let set = |stacks: &mut Stacks, gss: &ParserGSS| {
                let parts = stacks.import(gss, &mut FxHashMap::default());
                assert!(parts.len() <= 1, "these states have one set of guards each");
                parts.first().map_or(NOTHING, |&(_, set)| set)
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
