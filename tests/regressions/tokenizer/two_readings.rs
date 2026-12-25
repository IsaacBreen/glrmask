//! Two readings of the same bytes that leave the same parser stack, where only
//! one of them says "this terminal could still get longer". The text stays
//! possible while either reading does. GLRMask used to keep the restrictions of
//! both, so `t T = /[^a]b?/`, `t W = / /`, `ignore W`, `nt s = T "b" T` refused "  bc":
//! two spaces are T and a gap, or a gap and a T that a "b" would make longer.
//! In `SPLIT` every reading has a restriction of its own, and any two of them
//! together would refuse what the third allows.
use glrmask::test_modes::MaskMode;
use glrmask::{ConstraintState, Grammar, Vocab};

const LETTERS: &[u8] = b"ab c";

/// The token of two of the letters.
fn pair(first: usize, second: usize) -> usize {
    256 + first * LETTERS.len() + second
}

fn allows(state: &ConstraintState, token: usize) -> bool {
    state.mask()[token / 32] >> (token % 32) & 1 == 1
}

/// Where the longest match of a terminal at the start of these bytes ends.
type Longest = fn(&[u8]) -> Option<usize>;

struct Case {
    source: &'static str,
    /// The alternatives of each part of the text.
    parts: &'static [&'static [Longest]],
    gaps: bool,
    text: &'static str,
}

/// `/([a ]b)+/`
fn pairs(text: &[u8]) -> Option<usize> {
    let mut end = 0;
    while let [b'a' | b' ', b'b', ..] = text[end..] {
        end += 2;
    }
    (end > 0).then_some(end)
}

/// `/[^a]b/`
fn other_b(text: &[u8]) -> Option<usize> {
    (text.len() > 1 && text[0] != b'a' && text[1] == b'b').then_some(2)
}

/// `/[^a]b?/`
fn other_maybe_b(text: &[u8]) -> Option<usize> {
    (*text.first()? != b'a').then(|| other_b(text).unwrap_or(1))
}

/// `/[bc][bc]?/`
fn one_or_two(text: &[u8]) -> Option<usize> {
    let count = text.iter().take(2).take_while(|byte| b"bc".contains(byte)).count();
    (count > 0).then_some(count)
}

fn a(text: &[u8]) -> Option<usize> {
    text.starts_with(b"a").then_some(1)
}

fn b(text: &[u8]) -> Option<usize> {
    text.starts_with(b"b").then_some(1)
}

/// An "a", with two more letters if they are these.
fn a_maybe(text: &[u8], more: &[u8]) -> Option<usize> {
    a(text).map(|end| if text[end..].starts_with(more) { end + more.len() } else { end })
}

fn letter(text: &[u8]) -> Option<usize> {
    (!text.is_empty() && text[0] != b' ').then_some(1)
}

fn space(text: &[u8]) -> Option<usize> {
    text.starts_with(b" ").then_some(1)
}

const SPLIT: Case = Case {
    source: "start s\nnt s = p /[abc]/ /[abc]/\nnt p = T | U | V\nt T = /a(bc)?/\nt U = /a(bb)?/\nt V = /a(ba)?/\n",
    parts: &[&[|text| a_maybe(text, b"bc"), |text| a_maybe(text, b"bb"), |text| a_maybe(text, b"ba")], &[letter], &[letter]],
    gaps: false,
    text: "aba",
};

/// The token "c " after "ab" is right for `U` and `V`, and not for the longer `T`.
const SPLIT_AND_SPACE: Case = Case {
    source: "start s\nnt s = p /[abc]/ /[abc]/ \" \"\nnt p = T | U | V\nt T = /a(bc)?/\nt U = /a(bb)?/\nt V = /a(ba)?/\n",
    parts: &[SPLIT.parts[0], &[letter], &[letter], &[space]],
    gaps: false,
    text: "abc ",
};

const CASES: [Case; 5] = [
    SPLIT,
    SPLIT_AND_SPACE,
    Case {
        source: "start s\nnt s = (T | U) \"a\" U\nt T = /([a ]b)+/\nt U = /[^a]b/\n",
        parts: &[&[pairs, other_b], &[a], &[other_b]],
        gaps: false,
        text: " babb",
    },
    Case {
        source: "start s\nnt s = T \"b\" T\nt T = /[^a]b?/\nt GAP = / /\nignore GAP\n",
        parts: &[&[other_maybe_b], &[b], &[other_maybe_b]],
        gaps: true,
        text: "  bc",
    },
    Case {
        source: "start s\nnt s = (Q \"b\" | \"b\") (Q \"b\" | \"b\") Q \"b\"\nt Q = /[bc][bc]?/\n",
        parts: &[&[q_then_b, b], &[q_then_b, b], &[q_then_b]],
        gaps: false,
        text: "bbcbcbb",
    },
];

/// `Q "b"`, as one part.
fn q_then_b(text: &[u8]) -> Option<usize> {
    let end = one_or_two(text)?;
    b(&text[end..]).map(|length| end + length)
}

/// Each terminal ends at its own longest match, and nothing else decides.
fn complete(case: &Case, parts: &[&[Longest]], text: &[u8]) -> bool {
    if case.gaps && text.starts_with(b" ") && complete(case, parts, &text[1..]) {
        return true;
    }
    match parts {
        [] => text.is_empty(),
        [first, rest @ ..] => first
            .iter()
            .any(|longest| longest(text).is_some_and(|end| complete(case, rest, &text[end..]))),
    }
}

/// Compare every text up to `depth` more letters. Returns how many can end.
fn check(case: &Case, state: Option<&ConstraintState>, text: &mut Vec<u8>, depth: usize, mode: MaskMode) -> usize {
    let expected = complete(case, case.parts, text);
    let shown = String::from_utf8_lossy(text).into_owned();
    assert_eq!(
        state.is_some_and(ConstraintState::is_accepting),
        expected,
        "{} {mode:?}: can {shown:?} end?",
        case.source,
    );
    let mut count = usize::from(expected);
    if depth > 0 {
        for (first, &letter) in LETTERS.iter().enumerate() {
            let next = state.and_then(|state| {
                let mut next = state.clone();
                let committed = next.commit_token(u32::from(letter)).unwrap();
                assert_eq!(
                    allows(state, usize::from(letter)),
                    committed,
                    "{} {mode:?}: {:?} after {shown:?}",
                    case.source,
                    letter as char,
                );
                let next = committed.then_some(next);
                // Merging equivalent tokens forgets restrictions: a fault of its own.
                let merged = mode.merge_equivalent_tokens();
                for (second, &other) in LETTERS.iter().enumerate().filter(|_| !merged) {
                    assert_eq!(
                        allows(state, pair(first, second)),
                        next.as_ref().is_some_and(|next| allows(next, usize::from(other))),
                        "{} {mode:?}: {:?} in one token after {shown:?}",
                        case.source,
                        [letter as char, other as char],
                    );
                }
                next
            });
            text.push(letter);
            count += check(case, next.as_ref(), text, depth - 1, mode);
            text.pop();
        }
    }
    count
}

#[test]
fn a_text_is_possible_while_one_reading_is() {
    let pairs = LETTERS.iter().flat_map(|&first| LETTERS.iter().map(move |&second| vec![first, second]));
    let vocab = Vocab::new((0u32..).zip((0..=255u8).map(|byte| vec![byte]).chain(pairs))).unwrap();
    for case in &CASES {
        for mode in MaskMode::ALL {
            let constraint = Grammar::from_glrm(case.source)
                .unwrap()
                .compile_with_build_options(&vocab, mode.build_options())
                .unwrap();
            let mut state = constraint.start();
            for byte in case.text.bytes() {
                assert!(state.commit_token(u32::from(byte)).unwrap(), "{} {mode:?} refuses {:?}", case.source, case.text);
            }
            assert!(state.is_accepting(), "{} {mode:?}: {:?} can end", case.source, case.text);
            let count = check(case, Some(&constraint.start()), &mut Vec::new(), 7, mode);
            assert!(count > 0, "{}: no text can end", case.source);
        }
    }
}

/// From CommonMark's raw HTML. Every text is possible here and can end, so every
/// token is allowed at every point. After "<a<?<?<" GLRMask refused "?>".
#[test]
fn a_grammar_of_all_texts_allows_every_token() {
    const TOKENS: [&[u8]; 7] = [b"<", b"?", b"a", b">", b"?>", b"<?", b"a?>"];
    fn check(state: &ConstraintState, text: &mut Vec<u8>, depth: usize, mode: MaskMode) {
        let shown = String::from_utf8_lossy(text).into_owned();
        assert!(state.is_accepting(), "{mode:?}: {shown:?} can end");
        assert_eq!(state.mask()[0], (1 << TOKENS.len()) - 1, "{mode:?}: every token fits after {shown:?}");
        for (id, token) in (0u32..).zip(&TOKENS[..4]) {
            if depth > 0 {
                let mut state = state.clone();
                assert!(state.commit_token(id).unwrap(), "{mode:?}: {:?} after {shown:?}", token[0] as char);
                text.push(token[0]);
                check(&state, text, depth - 1, mode);
                text.pop();
            }
        }
    }
    let vocab = Vocab::new((0u32..).zip(TOKENS.map(<[u8]>::to_vec))).unwrap();
    let source = "start s\nnt s = (/[^<]/ | L)*\nt L = \"<\" | /<\\?[^\\n]*\\?>/\n";
    for mode in MaskMode::ALL {
        let constraint = Grammar::from_glrm(source)
            .unwrap()
            .compile_with_build_options(&vocab, mode.build_options())
            .unwrap();
        check(&constraint.start(), &mut Vec::new(), 7, mode);
    }
}
