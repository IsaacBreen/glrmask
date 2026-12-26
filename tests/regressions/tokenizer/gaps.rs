//! The ignored terminal takes its longest match like any other, also when a
//! token ends in the middle of it. In `a(a#)` the comment goes on past the
//! "#", so the text is not complete. GLRMask took the comment for over at the
//! end of each token, and let what followed end the text.
use glrmask::test_modes::MaskMode;
use glrmask::{CompileOptions, Constraint, ConstraintInner, ConstraintState, Grammar, MaskStrategy, Module, Vocab};

struct Case {
    source: &'static str,
    /// The first ones are single bytes.
    tokens: &'static [&'static str],
    /// Whether a text can go on or end, and whether it can end.
    judge: fn(&str) -> (bool, bool),
    depth: usize,
}

/// A line comment goes up to the line break: only what is outside counts.
fn words(text: &str, wanted: &str) -> (bool, bool) {
    let mut words = String::new();
    let mut comment = false;
    for byte in text.chars() {
        comment = byte != '\n' && (comment || byte == '#');
        if !comment && !matches!(byte, ' ' | '\n') {
            words.push(byte);
        }
    }
    (wanted.starts_with(&words), words == wanted)
}

fn call(text: &str) -> (bool, bool) {
    words(text, "a(a)")
}

fn call_in_another_grammar(text: &str) -> (bool, bool) {
    words(text, "xa(a)y")
}

/// Whether `text` is "a", some spaces and "b", with `fits` for their number.
/// While the gap after "a" runs the text is alive, even if nothing can follow
/// that gap: GLRMask does not look ahead that far for any terminal.
fn spaced(text: &str, fits: fn(usize) -> bool) -> (bool, bool) {
    let text = text.trim_start_matches(' ');
    let Some(rest) = text.strip_prefix('a') else {
        return (text.is_empty(), false);
    };
    let rest = rest.trim_end_matches(' ');
    let ends = rest.strip_suffix('b').is_some_and(|gap| gap.bytes().all(|b| b == b' ') && fits(gap.len()));
    (ends || rest.is_empty(), ends)
}

/// All the spaces are one gap, which leaves " b" without its own.
fn one_space(text: &str) -> (bool, bool) {
    spaced(text, |spaces| spaces == 1)
}

/// Each three spaces are a gap, and one more begins " b".
fn one_space_after_gaps_of_three(text: &str) -> (bool, bool) {
    spaced(text, |spaces| spaces % 3 == 1)
}

const CASES: [Case; 4] = [
    Case {
        source: "start s\nnt s = \"a\" \"(\" \"a\" \")\"\nt GAP = /[ \\n]+|#[^\\n]*/\nignore GAP\n",
        tokens: &["a", "(", ")", "#", " ", "\n", "#a", "a)", " #", "#\n)", ")#"],
        judge: call,
        depth: 5,
    },
    // The same with one gap for all that comes together.
    Case {
        source: "start s\nnt s = \"a\" \"(\" \"a\" \")\"\nt GAP = /([ \\n]|#[^\\n]*)+/\nignore GAP\n",
        tokens: &["a", "(", ")", "#", " ", "\n", "#a", "a)", " #", "#\n)", ")#"],
        judge: call,
        depth: 5,
    },
    // A word that begins like a gap.
    Case {
        source: "start s\nnt s = \"a\" T\nt T = / b/\nt GAP = / +/\nignore GAP\n",
        tokens: &["a", "b", " ", "  ", " b", "a ", "  b"],
        judge: one_space,
        depth: 6,
    },
    Case {
        source: "start s\nnt s = \"a\" T\nt T = / b/\nt GAP = / {1,3}/\nignore GAP\n",
        tokens: &["a", "b", " ", "  ", " b", "a ", "  b"],
        judge: one_space_after_gaps_of_three,
        depth: 6,
    },
];

/// Adds to `wrong` what differs in `text` and after it; returns how many texts end.
fn check(case: &Case, state: &ConstraintState, text: &mut String, depth: usize, wrong: &mut Vec<String>) -> usize {
    let (_, ends) = (case.judge)(text);
    if state.is_accepting() != ends {
        wrong.push(format!("{text:?} can {}end", if ends { "" } else { "not " }));
    }
    let mask = state.mask();
    let mut count = usize::from(ends);
    for (id, token) in (0u32..).zip(case.tokens) {
        let len = text.len();
        text.push_str(token);
        let (goes_on, _) = (case.judge)(text);
        let not = if goes_on { "" } else { "not " };
        if (mask[0] >> id & 1 == 1) != goes_on {
            wrong.push(format!("{token:?} is {not}in the mask before the end of {text:?}"));
        }
        if depth > 0 {
            let mut next = state.clone();
            if next.commit_token(id) != goes_on {
                wrong.push(format!("{text:?} is {not}possible, by {token:?}"));
            } else if goes_on {
                count += check(case, &next, text, depth - 1, wrong);
            }
        }
        text.truncate(len);
    }
    count
}

#[test]
fn a_gap_goes_on_after_the_end_of_a_token() {
    let mut all = String::new();
    for case in &CASES {
        let tokens = (0u32..).zip(case.tokens.iter().map(|token| token.as_bytes().to_vec()));
        let vocab = Vocab::new(tokens).unwrap();
        for mode in MaskMode::ALL {
            let constraint = Grammar::from_glrm(case.source)
                .unwrap()
                .compile_with_build_options(&vocab, mode.build_options())
                .unwrap();
            let mut wrong = Vec::new();
            let count = check(case, &constraint.start(), &mut String::new(), case.depth, &mut wrong);
            assert!(count > 0, "{}: no text can end", case.source);
            let loaded = ConstraintInner::load(constraint.save(), &vocab).unwrap();
            check(case, &loaded.start(), &mut String::new(), case.depth - 1, &mut wrong);
            if !wrong.is_empty() {
                wrong.sort_by_key(String::len);
                let first = wrong[..wrong.len().min(8)].join("; ");
                all += &format!("{mode:?}, {:?}: {} wrong: {first}\n", case.source, wrong.len());
            }
        }
    }
    assert!(all.is_empty(), "It should be so, and is not:\n{all}");
}

/// Long tokens take a shorter way through the commit when there is one lexer state with
/// several stacks: here "ab" is one word or two. No terminal begins with a digit, so a
/// comment that is over too early shows only there.
#[test]
fn a_long_token_goes_on_with_a_gap_on_several_stacks() {
    let grammar = |gap: &str| {
        Grammar::from_glrm(&format!(
            "start s; ignore GAP; nt s = ONE TWO call | BOTH call; nt call = '(' WORD* ')'; \
             t ONE = 'a'; t TWO = 'b'; t BOTH = 'ab'; t WORD = /[a-z]+/; t GAP = {gap};"
        ))
        .unwrap()
    };
    let cases: [(&str, &[&str]); 6] = [
        (r"/([ \n]|\/\/[^\n]*)+/", &["ab(\n/", "/ do it this way,", "\nx)"]),
        (r"/([ \n]|\/\/[^\n]*)+/", &["ab(", "\n// 0123456789 0123456789", "0\nx)"]),
        (r"/([ \n]|\/\/[0-9]*)+/", &["ab(\n/", "/01234567890123456789", "0\nx)"]),
        (r"/([ \n]|\/\/[0-9]*)+/", &["ab(\n/", "/0123456789012345\n//01", "2 xxxxxxxxxxxxxxxxx //012"]),
        (r"/([ \n]|\/\*[0-9]*\*\/)+/", &["ab( ", "/*01234567890123456", "789*/xxxxxxxxxxxxx /*0", "1*/)"]),
        (r"/:+(-[0-9]{16})?/", &["ab(:", ":-0123456789012345x", "xxxxxxxxxxxxxxxxxxx:", "-0123456789012345)"]),
    ];
    let mut all = String::new();
    for (gap, tokens) in cases {
        let bytes = (0..=u8::MAX).map(|byte| (u32::from(byte), vec![byte]));
        let long = (256u32..).zip(tokens.iter().map(|token| token.as_bytes().to_vec()));
        let vocab = Vocab::new(bytes.chain(long)).unwrap();
        for mode in MaskMode::ALL {
            let constraint = grammar(gap).compile_with_build_options(&vocab, mode.build_options()).unwrap();
            let (mut whole, mut single) = (constraint.start(), constraint.start());
            for (id, token) in (256usize..).zip(tokens) {
                let offered = whole.mask()[id / 32] >> (id % 32) & 1 == 1;
                let taken = whole.commit_token(id as u32);
                let right = token.bytes().all(|byte| single.commit_token(u32::from(byte)));
                assert!(right, "{gap}: {token:?} is part of a right text");
                if (offered, taken) != (true, true) || whole.is_accepting() != single.is_accepting() {
                    all += &format!("{mode:?}, {gap}, {token:?}: offered {offered}, taken {taken}\n");
                    break;
                }
                let bytes = |state: &ConstraintState| state.mask()[..8].to_vec();
                if bytes(&whole) != bytes(&single) {
                    all += &format!("{mode:?}, {gap}: other masks after {token:?}\n");
                }
            }
        }
    }
    assert!(all.is_empty(), "{all}");
}

/// The same between grammars that were compiled apart, each with its own gaps.
#[test]
fn a_gap_goes_on_in_linked_grammars() {
    let case = Case {
        source: "start s\nextern grammar call\nnt s = \"x\" call \"y\"\nt GAP = /[ \\n]+|#[^\\n]*/\nignore GAP\n",
        tokens: &["x", "y", "a", "(", ")", "#", " ", "\n", "xa(", "a)", " #", "#\n)", ")#", ")y"],
        judge: call_in_another_grammar,
        depth: 6,
    };
    let tokens = (0u32..).zip(case.tokens.iter().map(|token| token.as_bytes().to_vec()));
    let vocab = Vocab::new(tokens).unwrap();
    let inner = Grammar::from_glrm(CASES[0].source).unwrap();
    let mut all = String::new();
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let options = CompileOptions::default().mask_strategy(strategy.clone());
        let compiled = inner.compile_with(&vocab, options.clone()).unwrap();
        for apart in [false, true] {
            let mut module = Module::new(&Grammar::from_glrm(case.source).unwrap());
            if apart {
                module.bind("call", &compiled).unwrap();
            } else {
                module.bind("call", &inner).unwrap();
            }
            let constraint = module.compile_with(&vocab, options.clone()).unwrap();
            let mut wrong = Vec::new();
            let count = check(&case, &constraint.start(), &mut String::new(), case.depth, &mut wrong);
            assert!(count > 0, "no text can end");
            let loaded = Constraint::load(&constraint.save(), &vocab).unwrap();
            check(&case, &loaded.start(), &mut String::new(), case.depth - 1, &mut wrong);
            if !wrong.is_empty() {
                wrong.sort_by_key(String::len);
                let first = wrong[..wrong.len().min(8)].join("; ");
                all += &format!("{strategy:?}, compiled apart: {apart}: {} wrong: {first}\n", wrong.len());
            }
        }
    }
    assert!(all.is_empty(), "It should be so, and is not:\n{all}");
}
