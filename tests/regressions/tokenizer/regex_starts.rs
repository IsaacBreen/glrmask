//! The start of a regex means "nothing read yet", also when a loop comes back
//! to it. `/a(b*c)?/` took "ab" for complete, because the way out of the optional
//! group was open again after every "b". `/[a-z]*g/`, alone in its grammar, took
//! "dogs" for complete, because the lexer was then in its start state again and
//! seemed to be between two terminals.
use glrmask::test_modes::MaskMode;
use glrmask::{ConstraintState, Grammar, Vocab};
use std::collections::BTreeSet;

const LETTERS: &[u8] = b"abc";

#[derive(Clone)]
enum Part {
    Text(&'static str),
    Class(&'static str),
    Star(Box<Part>),
    /// So many copies at least and at most.
    Copies(Vec<Part>, usize, usize),
}

use Part::{Class, Copies, Star, Text};

fn write(parts: &[Part]) -> String {
    parts
        .iter()
        .map(|part| match part {
            Text(text) => (*text).to_string(),
            Class(letters) => format!("[{letters}]"),
            Star(inner) => format!("({})*", write(std::slice::from_ref(inner))),
            Copies(inner, 0, 1) => format!("({})?", write(inner)),
            Copies(inner, min, max) => format!("({}){{{min},{max}}}", write(inner)),
        })
        .collect()
}

/// Every place where these parts can end, if they begin at one of `starts`.
fn ends(parts: &[Part], text: &[u8], starts: BTreeSet<usize>) -> BTreeSet<usize> {
    parts.iter().fold(starts, |starts, part| match part {
        Text(wanted) => starts
            .into_iter()
            .filter(|&at| text[at..].starts_with(wanted.as_bytes()))
            .map(|at| at + wanted.len())
            .collect(),
        Class(letters) => starts
            .into_iter()
            .filter(|&at| text.get(at).is_some_and(|byte| letters.as_bytes().contains(byte)))
            .map(|at| at + 1)
            .collect(),
        Star(inner) => {
            let mut all = starts.clone();
            let mut latest = starts;
            while !latest.is_empty() {
                latest = ends(std::slice::from_ref(inner), text, latest);
                latest.retain(|&at| all.insert(at));
            }
            all
        }
        Copies(inner, min, max) => {
            let mut all = BTreeSet::new();
            let mut latest = starts;
            for copies in 0..=*max {
                if copies >= *min {
                    all.extend(&latest);
                }
                latest = ends(inner, text, latest);
            }
            all
        }
    })
}

/// Compares every text up to `depth` more letters. Counts the complete ones.
fn check(pattern: &[Part], state: Option<&ConstraintState>, text: &mut Vec<u8>, depth: usize, what: &str) -> usize {
    let complete = ends(pattern, text, BTreeSet::from([0])).contains(&text.len());
    assert_eq!(
        state.is_some_and(ConstraintState::is_accepting),
        complete,
        "{what}: is {:?} complete?",
        String::from_utf8_lossy(text),
    );
    let mut count = usize::from(complete);
    if depth > 0 {
        for (&letter, id) in LETTERS.iter().zip(0u32..) {
            let next = state.and_then(|state| {
                let offered = state.mask()[0] >> id & 1 == 1;
                let mut state = state.clone();
                assert_eq!(offered, state.commit_token(id).unwrap(), "{what}: {:?}", letter as char);
                offered.then_some(state)
            });
            text.push(letter);
            count += check(pattern, next.as_ref(), text, depth - 1, what);
            text.pop();
        }
    }
    count
}

#[test]
fn a_loop_at_the_start_does_not_finish_a_regex() {
    let vocab = Vocab::new(LETTERS.iter().zip(0u32..).map(|(&byte, id)| (id, vec![byte]))).unwrap();
    let mut patterns = Vec::new();
    for looped in [Text("b"), Text("bc"), Class("bc"), Class("abc")] {
        for last in [Text("a"), Text("b"), Text("cb"), Class("ac")] {
            let body = vec![Star(Box::new(looped.clone())), last.clone()];
            for before in [vec![], vec![Text("a")], vec![Text("ab")], vec![Class("ab")]] {
                for after in [vec![], vec![Text("c")], vec![Text("ab")]] {
                    let whole = |middle: Vec<Part>| [before.clone(), middle, after.clone()].concat();
                    patterns.push(whole(body.clone()));
                    patterns.push(whole(vec![Copies(body.clone(), 0, 1)]));
                    patterns.push(whole(vec![Copies(body.clone(), 0, 2)]));
                    if matches!((&looped, &last), (Text("b"), Text("a"))) {
                        patterns.push(whole(vec![Copies(body.clone(), 1, 2)]));
                        patterns.push(whole(vec![Copies(body.clone(), 0, 40)]));
                    }
                }
            }
        }
    }
    let mut complete = 0;
    for pattern in patterns {
        // A text of no letters needs a terminal that can be empty.
        if ends(&pattern, b"", BTreeSet::from([0])).contains(&0) {
            continue;
        }
        let source = format!("start s\nnt s = /{}/\n", write(&pattern));
        for mode in MaskMode::ALL {
            let constraint = Grammar::from_glrm(&source)
                .unwrap()
                .compile_with_build_options(&vocab, mode.build_options())
                .unwrap();
            let what = format!("{source}{mode:?}");
            complete += check(&pattern, Some(&constraint.start()), &mut Vec::new(), 5, &what);
        }
    }
    assert!(complete > 0, "no text is complete");
}

#[test]
fn what_follows_an_unfinished_optional_group_is_kept() {
    let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
    let schema = r#"{"type": "string", "pattern": "^v([0-9]*[.])?$"}"#;
    let glrm = "start s\nnt s = T (\"b\" \"c\")?\nt T = /a(b*d)?/\n";
    for mode in MaskMode::ALL {
        for (grammar, right, wrong) in [
            (Grammar::from_glrm(glrm), ["a", "abc", "abbd", "adbc"], ["ab", "abb"]),
            (Grammar::from_json_schema(schema), ["\"v\"", "\"v.\"", "\"v1.\"", "\"v12.\""], ["\"v1\"", "\"v12\""]),
        ] {
            let constraint = grammar.unwrap().compile_with_build_options(&vocab, mode.build_options()).unwrap();
            let accepts = |text: &str| {
                let mut state = constraint.start();
                text.bytes().all(|byte| state.commit_token(u32::from(byte)).unwrap()) && state.is_accepting()
            };
            for text in right {
                assert!(accepts(text), "{mode:?} refuses {text:?}");
            }
            for text in wrong {
                assert!(!accepts(text), "{mode:?} takes {text:?}");
            }
        }
    }
}
