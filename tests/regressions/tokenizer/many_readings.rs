//! Texts with many readings of the same bytes that leave the same parser stack, each
//! with a restriction of its own. In `t T = /a(x([abc][xy]){7}c)?/`,
//! `t U = /a(x([abc][xy]){7}b)?/`, `nt i = T "x" | U "x" | "by" | "cy"`, an "a" can be T
//! or U until a "c" or "b" eight items later would make one of them longer. Eight of
//! them in a row have 256 readings, and the next eight items need one each. GLRMask
//! used to keep 64 and refused half of these texts.
//!
//! Everything is compared with a small reader: each terminal ends at its longest match
//! in the whole text, and nothing else decides.
use glrmask::test_modes::MaskMode;
use glrmask::{CompileOptions, ConstraintInner as Constraint, ConstraintState, Grammar, MaskStrategy, Vocab};
use std::collections::HashMap;

/// The letters come first.
const TOKENS: [&str; 17] = [
    "a", "b", "c", "x", "y", "z", ".", "ax", "az", "by", "cy", "cx", "cz", "yc", "y.", "bc", "cb",
];
const LETTERS: usize = 7;

fn vocab() -> Vocab {
    Vocab::new((0u32..).zip(TOKENS.map(|token| token.as_bytes().to_vec()))).unwrap()
}

/// One letter out of each, in this order.
type Letters = Vec<&'static str>;

fn starts_with(text: &[u8], letters: &[&str]) -> bool {
    text.len() >= letters.len()
        && letters.iter().zip(text).all(|(of, letter)| of.as_bytes().contains(letter))
}

/// What a text is made of.
struct Item {
    /// For `/a(...)?/`, the letters that make the "a" longer.
    longer: Option<Letters>,
    after: Letters,
}

impl Item {
    /// Where the item ends that begins this text.
    fn end(&self, text: &[u8]) -> Option<usize> {
        let mut end = 0;
        if let Some(longer) = &self.longer {
            if text.first() != Some(&b'a') {
                return None;
            }
            end = if starts_with(&text[1..], longer) { 1 + longer.len() } else { 1 };
        }
        starts_with(&text[end..], &self.after).then_some(end + self.after.len())
    }
}

struct Reader {
    source: String,
    items: Vec<Item>,
    /// A "." ends the text. Without it, the number of items must be even.
    dot: bool,
    /// A text that can become right does so with one of these.
    endings: Vec<String>,
    known: HashMap<Vec<u8>, bool>,
}

impl Reader {
    /// The grammar from above. With `third`, an "az" is a third terminal V, which a "c"
    /// makes longer as it does T. No other reading helps then, so that "c" is refused.
    fn items(count: usize, third: bool) -> Self {
        let second = if third { "xyz" } else { "xy" };
        let terminal = |first: &'static str, last: &'static str| {
            let mut longer = vec![first];
            for _ in 1..count {
                longer.extend(["abc", second]);
            }
            longer.push(last);
            Item { longer: Some(longer), after: vec![first] }
        };
        let mut items = vec![
            terminal("x", "c"),
            terminal("x", "b"),
            Item { longer: None, after: vec!["b", "y"] },
            Item { longer: None, after: vec!["c", "y"] },
        ];
        let between = format!("([abc][{second}]){{{}}}", count - 1);
        let mut source = format!(
            "start s\nnt i = T \"x\" | U \"x\" | \"by\" | \"cy\"{}\nnt r = i | r i\nnt s = r \".\"\n\
             t T = /a(x{between}c)?/\nt U = /a(x{between}b)?/\n",
            if third { " | V \"z\"" } else { "" },
        );
        if third {
            items.push(terminal("z", "c"));
            source += &format!("t V = /a(z{between}c)?/\n");
        }
        let mut endings = Vec::new();
        for half in ["", "x", "y", "z"] {
            for more in 0..count {
                for last in ["", "bx", "cx", "cz"] {
                    endings.push(format!("{half}{}{last}.", "ax".repeat(more)));
                }
            }
        }
        Self { source, items, dot: true, endings, known: HashMap::new() }
    }

    /// `(A | B | L)*` with an even number of them.
    fn letters(count: usize) -> Self {
        let longer = |last| {
            let mut longer = vec!["abc"; count - 1];
            longer.push(last);
            Item { longer: Some(longer), after: Vec::new() }
        };
        let between = format!("[abc]{{{}}}", count - 1);
        Self {
            source: format!(
                "start s\nnt s = (i i)*\nnt i = A | B | L\n\
                 t A = /a({between}c)?/\nt B = /a({between}b)?/\nt L = /[bc]/\n",
            ),
            items: vec![longer("c"), longer("b"), Item { longer: None, after: vec!["bc"] }],
            dot: false,
            endings: ["", "a", "b", "c"].map(String::from).to_vec(),
            known: HashMap::new(),
        }
    }

    fn is_right(&self, text: &[u8]) -> bool {
        let text = match text {
            [items @ .., b'.'] if self.dot => items,
            _ if self.dot => return false,
            _ => text,
        };
        // Whether an even and an odd number of items can end at each place.
        let mut ends = vec![[false; 2]; text.len() + 1];
        ends[0][0] = true;
        for place in 0..text.len() {
            let [even, odd] = ends[place];
            if even || odd {
                for length in self.items.iter().filter_map(|item| item.end(&text[place..])) {
                    ends[place + length][0] |= odd;
                    ends[place + length][1] |= even;
                }
            }
        }
        let [even, odd] = ends[text.len()];
        if self.dot { !text.is_empty() && (even || odd) } else { even }
    }

    /// Whether anything makes this text right.
    fn goes_on(&mut self, text: &[u8]) -> bool {
        if let Some(&known) = self.known.get(text) {
            return known;
        }
        let before = text.is_empty() || self.goes_on(&text[..text.len() - 1]);
        let answer = before
            && self.endings.iter().any(|ending| self.is_right(&[text, ending.as_bytes()].concat()))
            || self.is_right(text);
        self.known.insert(text.to_vec(), answer);
        answer
    }

    fn compile(&self, mode: MaskMode) -> Constraint {
        Grammar::from_glrm(&self.source)
            .unwrap()
            .compile_with_build_options(&vocab(), mode.build_options())
            .unwrap()
    }
}

/// Compare the end, the mask and the commit of each letter at one point.
fn compare(reader: &mut Reader, state: &ConstraintState, text: &[u8], mode: MaskMode) {
    let shown = String::from_utf8_lossy(text);
    assert_eq!(state.is_accepting(), reader.is_right(text), "{mode:?}: can {shown:?} end?\n{}", reader.source);
    let mask = state.mask();
    for (id, token) in (0u32..).zip(TOKENS) {
        let possible = reader.goes_on(&[text, token.as_bytes()].concat());
        assert_eq!(mask[0] >> id & 1 == 1, possible, "{mode:?}: mask of {token:?} after {shown:?}\n{}", reader.source);
        if (id as usize) < LETTERS {
            let taken = state.clone().commit_token(id);
            assert_eq!(taken, possible, "{mode:?}: commit of {token:?} after {shown:?}\n{}", reader.source);
        }
    }
}

fn commit(state: &mut ConstraintState, letter: u8) -> bool {
    let id = TOKENS.iter().position(|token| token.as_bytes() == [letter]).unwrap();
    state.commit_token(id as u32)
}

/// Compare every text with one of these letters in each step. Returns how many are right.
fn check(
    reader: &mut Reader, state: &ConstraintState, text: &mut Vec<u8>, steps: &[&str], mode: MaskMode,
) -> usize {
    compare(reader, state, text, mode);
    let [step, rest @ ..] = steps else {
        return usize::from(reader.is_right(text));
    };
    let mut right = 0;
    for letter in step.bytes() {
        let mut next = state.clone();
        if commit(&mut next, letter) {
            text.push(letter);
            right += check(reader, &next, text, rest, mode);
            text.pop();
        }
    }
    right
}

const MODES: [MaskMode; 3] = [MaskMode::ParserDwa, MaskMode::A, MaskMode::B];

/// These eight items, then "by" or "cy" eight times, then ".".
fn steps(first: &'static str) -> Vec<&'static str> {
    let mut steps = (0..first.len()).map(|at| &first[at..=at]).collect::<Vec<_>>();
    for _ in 0..8 {
        steps.extend(["bc", "y"]);
    }
    steps.push(".");
    steps
}

#[test]
fn all_texts_with_256_readings_are_right() {
    let mut reader = Reader::items(8, false);
    for mode in MODES {
        let start = reader.compile(mode).start();
        let right = check(&mut reader, &start, &mut Vec::new(), &steps("axaxaxaxaxaxaxax"), mode);
        assert_eq!(right, 256, "{mode:?}");
    }
}

/// The "cy" eight items after an "az" is refused, whatever the others are.
#[test]
fn what_no_reading_allows_is_refused() {
    let mut reader = Reader::items(8, true);
    for mode in MODES {
        let start = reader.compile(mode).start();
        for (first, count) in [("axaxazaxaxaxaxax", 128), ("azaxaxaxaxazaxax", 64)] {
            let right = check(&mut reader, &start, &mut Vec::new(), &steps(first), mode);
            assert_eq!(right, count, "{mode:?} after {first:?}");
        }
    }
}

/// Every text goes on here. GLRMask took all letters and then said that a right text
/// can't end.
#[test]
fn the_end_counts_every_reading() {
    let mut reader = Reader::letters(9);
    for mode in MODES {
        let start = reader.compile(mode).start();
        let steps = [["a"; 9], ["bc"; 9]].concat();
        let right = check(&mut reader, &start, &mut Vec::new(), &steps, mode);
        assert_eq!(right, 512, "{mode:?}");
    }
}

#[test]
fn random_texts_are_read_the_same_way() {
    let mut random = 5u64;
    let mut below = |limit: usize| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random as usize % limit
    };
    for mut reader in [Reader::items(3, false), Reader::items(4, true), Reader::items(8, true), Reader::letters(5)] {
        let constraints = MODES.map(|mode| (mode, reader.compile(mode)));
        for _ in 0..4 {
            let mut states = constraints.each_ref().map(|(mode, constraint)| (*mode, constraint.start()));
            let mut text = Vec::new();
            for _ in 0..40 {
                for (mode, state) in &states {
                    compare(&mut reader, state, &text, *mode);
                }
                // An "a" more often, for many readings, and no end.
                let possible = b"aaabcxxxyz"
                    .iter()
                    .copied()
                    .filter(|&letter| reader.goes_on(&[&text[..], &[letter]].concat()))
                    .collect::<Vec<_>>();
                let letter = possible[below(possible.len())];
                for (_, state) in &mut states {
                    assert!(commit(state, letter));
                }
                text.push(letter);
            }
        }
    }
}

/// 4,096 readings.
#[test]
fn twelve_in_a_row_are_right_too() {
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        for third in [false, true] {
            let reader = Reader::items(12, third);
            let constraint = Grammar::from_glrm(&reader.source)
                .unwrap()
                .compile_with(&vocab(), CompileOptions::default().mask_strategy(strategy.clone()))
                .unwrap();
            let mut first = constraint.start();
            for at in 0..12 {
                for letter in if third && at == 4 { *b"az" } else { *b"ax" } {
                    assert!(commit(&mut first, letter));
                }
            }
            for cs in [0u32, 0xfff, 0x555, 0xaaa, 0x3a6, 0xc18] {
                let mut state = first.clone();
                for at in 0..12 {
                    let letter = if cs >> at & 1 == 1 { b'c' } else { b'b' };
                    // Only the third terminal goes on after its "c", not a "cy".
                    let right = !(third && at == 4 && letter == b'c');
                    assert!(commit(&mut state, letter), "{strategy:?}: {cs:x} at {at}");
                    assert_eq!(state.mask()[0] >> 4 & 1 == 1, right, "{strategy:?}: {cs:x} at {at}");
                    assert_eq!(commit(&mut state, b'y'), right, "{strategy:?}: {cs:x} at {at}");
                    if !right {
                        break;
                    }
                    if at == 11 {
                        assert!(commit(&mut state, b'.') && state.is_accepting(), "{strategy:?}: {cs:x}");
                    }
                }
            }
        }
    }
}

/// More than 4,096 readings end in a panic that says why, and the state takes nothing
/// afterwards. One token can be enough.
#[test]
fn too_many_readings_are_reported() {
    let long = "a".repeat(20);
    let vocab = Vocab::new([(0, b"a".to_vec()), (1, long.into_bytes())]).unwrap();
    let reader = Reader::letters(30);
    for strategy in [MaskStrategy::FAST_MASKS, MaskStrategy::FAST_COMPILE] {
        let constraint = Grammar::from_glrm(&reader.source)
            .unwrap()
            .compile_with(&vocab, CompileOptions::default().mask_strategy(strategy.clone()))
            .unwrap();
        for token in [0, 1] {
            let mut state = constraint.start();
            let mut taken = 0;
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while taken < 20 && state.commit_token(token) {
                    taken += 1;
                }
            }))
            .expect_err("a step with too many readings");
            let message = panic.downcast_ref::<String>().expect("a message");
            assert!(message.contains("more than 4096 readings"), "{strategy:?}: {message}");
            // Twelve letters have 4,096 readings. Some parser tables take one letter more
            // before its readings are counted.
            let right = if token == 0 { 12..=13 } else { 0..=0 };
            assert!(right.contains(&taken), "{strategy:?}: {taken}");
            assert!(!state.is_accepting() && !state.commit_token(0), "{strategy:?}");
        }
    }
}
