//! A token that holds a long run of one terminal, with another terminal behind
//! it. FastMasks used to shorten every such run once each length of it could be
//! read, also where the length decides what may come next: with
//! `nt a = ("b" a "b")*` it refused "bbc" at the start and allowed it after "b",
//! but only when the vocabulary had a run of eight or more.
use glrmask::test_modes::MaskMode;
use glrmask::{ConstraintState, Grammar, Vocab};

const RUN: &str = "bbbbbbbb";

fn tokens() -> Vec<String> {
    let mut tokens = ["b", "c", "d", "t", "bb", "bbb", "bbc", "bbbc", "bbd", "bbbd", "tbbt", "btb"]
        .map(String::from)
        .to_vec();
    for run in [RUN.to_string(), format!("{RUN}b"), format!("t{RUN}")] {
        for end in ["", "c", "d", "t", "tb", "tbc"] {
            tokens.push(format!("{run}{end}"));
        }
    }
    tokens
}

/// What `text` can be: (the start of a complete text, a complete text).
type Judge = fn(&str) -> (bool, bool);

/// `body` and then exactly one `end`, where `fits` judges the finished body.
fn judge(text: &str, letters: &str, ends: &[(char, fn(&str) -> bool)]) -> (bool, bool) {
    let body = text.trim_end_matches(|c| !letters.contains(c));
    if !body.chars().all(|c| letters.contains(c)) {
        return (false, false);
    }
    match text[body.len()..].chars().collect::<Vec<_>>()[..] {
        [] => (true, false),
        [end] => {
            let good = ends.iter().any(|(c, fits)| *c == end && fits(body));
            (good, good)
        }
        _ => (false, false),
    }
}

fn count(text: &str) -> usize {
    text.matches('b').count()
}

const CASES: [(&str, Judge); 5] = [
    ("start s\nnt s = a \"c\"\nnt a = (\"b\" a \"b\")*\n", |text| {
        judge(text, "b", &[('c', |body| count(body).is_multiple_of(2))])
    }),
    ("start s\nnt s = a \"c\"\nnt a = (\"t\" | \"b\" a \"b\")*\n", |text| {
        judge(text, "bt", &[('c', |body| count(body).is_multiple_of(2))])
    }),
    ("start s\nnt s = a \"c\"\nnt a = \"b\" a \"b\" a | eps\n", |text| {
        judge(text, "b", &[('c', |body| count(body).is_multiple_of(2))])
    }),
    ("start s\nnt s = x \"c\" | y \"d\"\nnt x = \"b\" x | eps\nnt y = \"b\" \"b\" y | eps\n", |text| {
        judge(text, "b", &[('c', |_| true), ('d', |body| count(body).is_multiple_of(2))])
    }),
    ("start s\nnt s = x \"c\" | y \"d\"\nnt x = \"b\" x \"b\" | \"b\"\nnt y = y \"b\" \"b\" \"b\" | eps\n", |text| {
        judge(text, "b", &[
            ('c', |body| count(body) % 2 == 1),
            ('d', |body| count(body).is_multiple_of(3)),
        ])
    }),
];

fn check(state: &ConstraintState, tokens: &[String], text: &str, depth: usize, judge: Judge, name: &str) -> usize {
    assert_eq!(state.is_accepting(), judge(text).1, "{name}: end after {text:?}");
    let mask = state.mask();
    let mut allowed = 0;
    for (id, token) in tokens.iter().enumerate() {
        let next = format!("{text}{token}");
        let inside = mask[id / 32] >> (id % 32) & 1 == 1;
        assert_eq!(inside, judge(&next).0, "{name}: {token:?} after {text:?}");
        if inside {
            allowed += 1;
            if depth > 0 {
                let mut state = state.clone();
                assert!(state.commit_token(id as u32).unwrap(), "{name}: commit {token:?} after {text:?}");
                allowed += check(&state, tokens, &next, depth - 1, judge, name);
            }
        }
    }
    allowed
}

#[test]
fn a_run_inside_a_token_keeps_its_length() {
    let tokens = tokens();
    let vocab = Vocab::new((0..).zip(tokens.iter().map(|token| token.as_bytes().to_vec()))).unwrap();
    for (source, judge) in CASES {
        for mode in MaskMode::ALL {
            let constraint = Grammar::from_glrm(source)
                .unwrap()
                .compile_with_build_options(&vocab, mode.build_options())
                .unwrap();
            let allowed = check(&constraint.start(), &tokens, "", 2, judge, &format!("{source} {mode:?}"));
            assert!(allowed > 0, "{source}: nothing is allowed");
        }
    }
}

/// Bold text in Markdown, which is where this turned up.
#[test]
fn bold_inside_bold() {
    let tokens = ["*", "**", "a", "\n", "****\n", "**\n", "***\n", "a**\n", "****************", "****************\n"];
    let vocab = Vocab::new((0..).zip(tokens.map(|token| token.as_bytes().to_vec()))).unwrap();
    let source = "start s\nnt s = (inline \"\\n\")+\nnt inline = (TEXT | \"**\" inline \"**\")*\nt TEXT = /[^*\\n]/\n";
    for mode in MaskMode::ALL {
        let constraint = Grammar::from_glrm(source)
            .unwrap()
            .compile_with_build_options(&vocab, mode.build_options())
            .unwrap();
        let offered = |state: &ConstraintState| {
            let mask = state.mask();
            (0..tokens.len()).filter(|id| mask[0] >> id & 1 == 1).map(|id| tokens[id]).collect::<Vec<_>>()
        };
        let mut state = constraint.start();
        assert_eq!(
            offered(&state),
            ["*", "**", "a", "\n", "****\n", "****************", "****************\n"],
            "{mode:?} at the start",
        );
        assert!(state.commit_token(1).unwrap());
        assert_eq!(
            offered(&state),
            ["*", "**", "a", "**\n", "a**\n", "****************"],
            "{mode:?} after **",
        );
    }
}
