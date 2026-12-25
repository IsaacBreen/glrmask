//! The vocabulary by the shapes of its tokens.
//!
//! Most lexer states do the same with every small letter, and with every capital,
//! every digit and nearly every character of another script. There, ` cat` and
//! ` dog` get the same answer. So each of these kinds is one symbol here, a class,
//! and the walk goes over the strings of symbols that tokens have: 18,480 edges
//! instead of 274,520 for a vocabulary of 128,000 tokens.
//!
//! Which bytes share a class is only a guess at what lexers don't tell apart. The
//! walk has to check it wherever it uses a class. Bytes that often stand for
//! something of their own stay single: punctuation, white space of any script,
//! escapes, and all that follows a `"`, where a key may stand.

use rustc_hash::FxHashMap;

use super::*;

pub(crate) const CLASSES: usize = 15;

const LOWER: u8 = 0;
const UPPER: u8 = 1;
const DIGIT: u8 = 2;
/// Lead bytes of characters of two, three and four bytes.
const LEAD_2: u8 = 3;
const LEAD_3: u8 = 4;
const LEAD_4: u8 = 5;
/// Any byte after the first in a character that began with one of those.
const REST: u8 = 6;
/// The second byte after each lead that stays single, without those that lead on to
/// white space or that must not follow it.
const AFTER_E0: u8 = 7;
const AFTER_E1: u8 = 8;
const AFTER_E2: u8 = 9;
const AFTER_E3: u8 = 10;
const AFTER_ED: u8 = 11;
const AFTER_EF: u8 = 12;
const AFTER_F0: u8 = 13;
const AFTER_F4: u8 = 14;

/// The bytes of each class.
pub(crate) const CLASS_BYTES: [[u64; 4]; CLASSES] = [
    bytes(b'a', b'z', &[]),
    bytes(b'A', b'Z', &[]),
    bytes(b'0', b'9', &[]),
    bytes(0xC3, 0xDF, &[]),
    bytes(0xE4, 0xEC, &[]),
    bytes(0xF1, 0xF3, &[]),
    bytes(0x80, 0xBF, &[]),
    bytes(0xA0, 0xBF, &[]),
    bytes(0x80, 0xBF, &[0x9A, 0xA0]),
    bytes(0x82, 0xBF, &[]),
    bytes(0x81, 0xBF, &[]),
    bytes(0x80, 0x9F, &[]),
    bytes(0x80, 0xBF, &[0xBB]),
    bytes(0x90, 0xBF, &[]),
    bytes(0x80, 0x8F, &[]),
];

/// The bytes from `low` to `high`, but not those in `but`.
const fn bytes(low: u8, high: u8, but: &[u8]) -> [u64; 4] {
    let mut bytes = [0u64; 4];
    let mut byte = low as usize;
    while byte <= high as usize {
        bytes[byte / 64] |= 1 << (byte % 64);
        byte += 1;
    }
    let mut index = 0;
    while index < but.len() {
        bytes[but[index] as usize / 64] &= !(1 << (but[index] as u32 % 64));
        index += 1;
    }
    bytes
}

/// What the bytes before say about the next one.
#[derive(Clone, Copy)]
enum Next {
    Any,
    /// The byte after a backslash.
    Escaped,
    /// The second byte after this lead, which is not in a class.
    After(u8),
    /// This many more bytes of a character.
    Rest(u8),
    /// This many bytes stay single.
    Single(u8),
    /// All others stay single.
    Singles,
}

/// The class of a byte, `None` when it stays single, and what that says about the
/// next one.
fn classify(next: Next, byte: u8) -> (Option<u8>, Next) {
    let more = |left: u8, kind: fn(u8) -> Next| if left > 1 { kind(left - 1) } else { Next::Any };
    match (next, byte) {
        (Next::Singles, _) => return (None, Next::Singles),
        (Next::Single(left), _) => return (None, more(left, Next::Single)),
        (Next::Escaped, b'u') => return (None, Next::Single(4)),
        (Next::Escaped, _) => return (None, Next::Any),
        (Next::Rest(left), 0x80..=0xBF) => return (Some(REST), more(left, Next::Rest)),
        (Next::After(lead), 0x80..=0xBF) => {
            let class = match lead {
                0xE0 => AFTER_E0,
                0xE1 => AFTER_E1,
                0xE2 => AFTER_E2,
                0xE3 => AFTER_E3,
                0xED => AFTER_ED,
                0xEF => AFTER_EF,
                0xF0 => AFTER_F0,
                _ => AFTER_F4,
            };
            let left = if lead < 0xF0 { 1 } else { 2 };
            let bytes = CLASS_BYTES[usize::from(class)];
            return if bytes[usize::from(byte / 64)] >> (byte % 64) & 1 != 0 {
                (Some(class), Next::Rest(left))
            } else {
                (None, Next::Single(left))
            };
        }
        _ => {}
    }
    match byte {
        b'a'..=b'z' => (Some(LOWER), Next::Any),
        b'A'..=b'Z' => (Some(UPPER), Next::Any),
        b'0'..=b'9' => (Some(DIGIT), Next::Any),
        b'\\' => (None, Next::Escaped),
        b'"' => (None, Next::Singles),
        0xC2 => (None, Next::Single(1)),
        0xC3..=0xDF => (Some(LEAD_2), Next::Rest(1)),
        0xE4..=0xEC => (Some(LEAD_3), Next::Rest(2)),
        // Lexers may have a state of their own after this one.
        0xEE => (None, Next::Rest(2)),
        0xF1..=0xF3 => (Some(LEAD_4), Next::Rest(3)),
        0xE0..=0xE3 | 0xED | 0xEF | 0xF0 | 0xF4 => (None, Next::After(byte)),
        _ => (None, Next::Any),
    }
}

/// Smaller vocabularies are walked fast enough as they are.
const MIN_EDGES: usize = if cfg!(test) { 256 } else { 65_536 };
/// The shapes must have this many times fewer edges.
const MIN_GAIN: usize = if cfg!(test) { 1 } else { 4 };

/// The start of one or more shapes.
struct Prefix {
    /// The last edge of the prefix. It ends a token when a token has just this shape.
    edge: Edge,
    /// The prefix one symbol longer that was met last, and the one with the same
    /// start as this that was met before it. 0 for none.
    child: u32,
    sibling: u32,
    /// The tokens of just this shape, and later where they begin.
    tokens: u32,
}

#[derive(Debug)]
pub(crate) struct Shapes {
    /// The walk over the shapes: its edges can have classes for bytes, and each of
    /// its token ends is one shape.
    pub(crate) walk: CompactWalk,
    /// The words of `walk` for the classes that shapes begin with.
    pub(crate) first_classes: Box<[u32]>,
    /// Where the tokens of each shape begin in `tokens`, and the end of the last.
    starts: Box<[u32]>,
    /// All tokens, by their number in the walk over the tokens themselves.
    tokens: Box<[u32]>,
}

impl Shapes {
    /// `None` when the shapes save too little.
    pub(crate) fn build(trie: &DynamicMaskTrie) -> Option<Self> {
        let Edges { edges, starts, longest } = Edges::of(trie)?;
        if edges.len() < MIN_EDGES || !matches!(starts[..], [(None, 0)]) {
            return None;
        }
        let none = Edge { byte: 0, class: false, depth: 0, token: false, phase: 0, need: 0 };
        let mut prefixes = vec![Prefix { edge: none, child: 0, sibling: 0, tokens: 0 }];
        let mut known = FxHashMap::<(u32, bool, u8), u32>::default();
        // The prefix at each depth of the current path.
        let mut at = vec![(0u32, Next::Any); longest + 1];
        // The shape of each token.
        let mut shape_of = Vec::<u32>::new();
        for edge in &edges {
            let depth = edge.depth as usize;
            let (parent, next) = at[depth];
            let (class, next) = classify(next, edge.byte);
            let byte = class.unwrap_or(edge.byte);
            let prefix = *known.entry((parent, class.is_some(), byte)).or_insert_with(|| {
                let prefix = prefixes.len() as u32;
                let sibling = std::mem::replace(&mut prefixes[parent as usize].child, prefix);
                let edge = Edge { byte, class: class.is_some(), token: false, ..*edge };
                prefixes.push(Prefix { edge, child: 0, sibling, tokens: 0 });
                prefix
            });
            at[depth + 1] = (prefix, next);
            let found = &mut prefixes[prefix as usize];
            // The needs of a subtree say how far into a character it begins.
            if found.edge.phase != edge.phase {
                return None;
            }
            found.edge.need |= edge.need;
            if edge.token {
                found.edge.token = true;
                found.tokens += 1;
                shape_of.push(prefix);
            }
        }
        if prefixes.len() * MIN_GAIN > edges.len() {
            return None;
        }

        // Depth first, and in the order they were met.
        let mut edges = Vec::with_capacity(prefixes.len());
        let (mut starts, mut count) = (Vec::new(), 0u32);
        let mut open = vec![0u32];
        while let Some(prefix) = open.pop() {
            let found = &mut prefixes[prefix as usize];
            if prefix != 0 {
                edges.push(found.edge);
            }
            if found.edge.token {
                starts.push(count);
                count += std::mem::replace(&mut found.tokens, count);
            }
            let mut child = found.child;
            while child != 0 {
                open.push(child);
                child = prefixes[child as usize].sibling;
            }
        }
        starts.push(count);
        let mut tokens = vec![0u32; shape_of.len()];
        for (token, &shape) in (0u32..).zip(&shape_of) {
            let place = &mut prefixes[shape as usize].tokens;
            tokens[*place as usize] = token;
            *place += 1;
        }
        let walk = CompactWalk::lay_out(Edges { edges, starts: vec![(None, 0)], longest });
        let (mut first_classes, mut at) = (Vec::new(), 0);
        while let Some(&word) = walk.words.get(at) {
            at += if word & BIG != 0 { 1 + HEADER } else { 1 };
            if depth(word) == 0 && word & CLASS != 0 {
                first_classes.push(word);
            }
        }
        Some(Self {
            walk,
            first_classes: first_classes.into_boxed_slice(),
            starts: starts.into_boxed_slice(),
            tokens: tokens.into_boxed_slice(),
        })
    }

    /// The tokens of a shape.
    #[inline]
    pub(crate) fn tokens(&self, shape: usize) -> &[u32] {
        &self.tokens[self.starts[shape] as usize..self.starts[shape + 1] as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ds::vocab_prefix_tree::VocabPrefixTree;

    #[test]
    fn shapes_spell_every_token() {
        const PIECES: [&str; 20] = [
            "a", "q", "Z", "7", " ", "-", "é", "ж", "日", "ก", "\u{a0}", "\u{1680}", "\u{2003}",
            "\u{3000}", "\u{fffd}", "\u{1f600}", "\u{10ffff}", "\\n", "\\u00e9", "\"k",
        ];
        let mut tokens = (0..=255u8).map(|byte| vec![byte]).collect::<Vec<_>>();
        for first in PIECES {
            for second in PIECES {
                tokens.extend(PIECES.map(|third| [first, second, third].concat().into_bytes()));
            }
        }
        // Characters cut off at either end.
        let cut = |token: &Vec<u8>| [token[1..].to_vec(), token[..token.len() - 1].to_vec()];
        tokens.extend(tokens.iter().filter(|token| token.len() > 2).flat_map(cut).collect::<Vec<_>>());
        tokens.sort();
        tokens.dedup();
        let entries = tokens.iter().cloned().enumerate().collect::<Vec<_>>();
        let trie = DynamicMaskTrie::from_vocab_prefix_tree(&VocabPrefixTree::build(&entries));
        let shapes = Shapes::build(&trie).expect("the vocabulary has shapes");
        assert!(shapes.walk.words.len() < CompactWalk::build(&trie).unwrap().words.len());

        let (mut at, mut path, mut shape) = (0, Vec::new(), 0);
        let mut seen = vec![false; tokens.len()];
        while at < shapes.walk.words.len() {
            let word = shapes.walk.words[at];
            at += if word & BIG != 0 { 1 + HEADER } else { 1 };
            path.truncate(depth(word));
            path.push(if word & CLASS != 0 {
                CLASS_BYTES[usize::from(word as u8)]
            } else {
                bytes(word as u8, word as u8, &[])
            });
            if word & TOKEN == 0 {
                continue;
            }
            assert!(!shapes.tokens(shape).is_empty());
            for &token in shapes.tokens(shape) {
                let spelling = &tokens[token as usize];
                assert!(!std::mem::replace(&mut seen[token as usize], true));
                assert_eq!(spelling.len(), path.len());
                for (&byte, bytes) in spelling.iter().zip(&path) {
                    assert_ne!(bytes[usize::from(byte / 64)] >> (byte % 64) & 1, 0, "{spelling:?}");
                }
            }
            shape += 1;
        }
        assert_eq!(shape, shapes.walk.tokens);
        let first_classes = shapes.first_classes.iter().map(|&word| (depth(word), word as u8));
        assert_eq!(first_classes.collect::<Vec<_>>(),
            [DIGIT, UPPER, LOWER, LEAD_2, LEAD_3, LEAD_4].map(|class| (0, class)));
        assert!(seen.iter().all(|&seen| seen));
    }
}
