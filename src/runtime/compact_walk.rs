//! The vocabulary trie laid out for the dynamic mask's walk
//! (`dynamic_mask::engine`).
//!
//! One word per byte edge, depth first. An edge with a sizeable subtree below
//! it carries what a walk needs to skip that subtree whole: its length, its
//! token count, and which kinds of bytes occur in it.

mod shapes;

use super::artifact::DynamicMaskTrie;
pub(crate) use shapes::{CLASS_BYTES, CLASSES, Shapes};

// An edge's word: its byte, its depth, and the four marks below.
const DEPTH_SHIFT: u32 = 8;
const MAX_DEPTH: u32 = (1 << 20) - 1;
/// The edge stands for all bytes of a class, and its byte is the number of the
/// class. Only in the walk over [`Shapes`].
pub(crate) const CLASS: u32 = 1 << 28;
/// The edge's child ends a token.
pub(crate) const TOKEN: u32 = 1 << 29;
/// [`HEADER`] words about the subtree below follow this edge's word.
pub(crate) const BIG: u32 = 1 << 30;
/// No edge follows below this one.
pub(crate) const LEAF: u32 = 1 << 31;

/// How many bytes come before the one of this edge.
#[inline(always)]
pub(crate) fn depth(word: u32) -> usize {
    (word >> DEPTH_SHIFT & MAX_DEPTH) as usize
}

/// Words below the edge, token ends below it, then its [needs](`needs_depth`)
/// as two words, low half first.
pub(crate) const HEADER: usize = 4;
/// Smaller subtrees are cheaper to walk than to test.
const MIN_BIG_EDGES: usize = 8;

// The needs of a subtree, one bit each:
//   0..ASCII_GROUPS   an ASCII byte of that group occurs
//   MULTIBYTE         a complete or trailing partial multi-byte character occurs
//   BROKEN            bytes occur that are not UTF-8
//   PHASE + p         the subtree starts in phase `p` of a character
//   SPACES            a multi-byte white space character ends
// and the longest path below, in bytes, in the top eight bits: 255 stands for
// that or more.
pub(crate) const ASCII_GROUPS: usize = 44;
pub(crate) const MULTIBYTE: u32 = 44;
const BROKEN: u32 = 45;
pub(crate) const PHASE: u32 = 46;
const SPACES: u32 = 54;
const DEPTH: u32 = 56;
/// What a subtree with any multi-byte characters may need. White space is apart:
/// `\S` and `.` take every other multi-byte character, but not all of it.
pub(crate) const MULTIBYTES: u64 = 1 << MULTIBYTE | 1 << SPACES;
/// Every need except the depth.
pub(crate) const NEEDS: u64 = (1 << DEPTH) - 1;

#[inline(always)]
pub(crate) fn needs_depth(needs: u64) -> u8 {
    (needs >> DEPTH) as u8
}

/// Which group each ASCII byte belongs to. Bytes that lexers rarely tell apart
/// share one; every punctuation mark has its own.
pub(crate) const ASCII_GROUP: [u8; 128] = {
    let mut group = [0u8; 128];
    let mut next = 12u8;
    let mut byte = 0usize;
    while byte < 128 {
        group[byte] = match byte as u8 {
            b'\t' => 1,
            b'\n' => 2,
            b'\r' => 3,
            0..=31 => 0,
            b' ' => 4,
            b'0' => 5,
            b'1'..=b'9' => 6,
            b'a'..=b'f' => 7,
            b'g'..=b'z' => 8,
            b'A'..=b'F' => 9,
            b'G'..=b'Z' => 10,
            127 => 11,
            _ => {
                next += 1;
                next - 1
            }
        };
        byte += 1;
    }
    assert!(next as usize == ASCII_GROUPS);
    group
};

/// What the rest of a multi-byte character looks like: the range of its next
/// byte, and the phase after it. Phase 0 is a character boundary.
pub(crate) const fn phase_rest(phase: u8) -> (u8, u8, u8) {
    match phase {
        1 => (0x80, 0xBF, 0),
        2 => (0x80, 0xBF, 1),
        3 => (0x80, 0xBF, 2),
        4 => (0xA0, 0xBF, 1), // after E0
        5 => (0x80, 0x9F, 1), // after ED
        6 => (0x90, 0xBF, 2), // after F0
        _ => (0x80, 0x8F, 2), // after F4
    }
}

/// The phase after a lead byte; `None` for bytes that cannot start a
/// multi-byte character.
pub(crate) const fn lead_phase(byte: u8) -> Option<u8> {
    match byte {
        0xC2..=0xDF => Some(1),
        0xE0 => Some(4),
        0xED => Some(5),
        0xE1..=0xEF => Some(2),
        0xF0 => Some(6),
        0xF1..=0xF3 => Some(3),
        0xF4 => Some(7),
        _ => None,
    }
}

/// Whether a multi-byte white space character ends with the last of these bytes.
pub(crate) const fn ends_space(last: [u8; 3]) -> bool {
    matches!(
        last,
        [_, 0xC2, 0x85 | 0xA0]
            | [0xE1, 0x9A, 0x80]
            | [0xE2, 0x80, 0x80..=0x8A | 0xA8 | 0xA9 | 0xAF]
            | [0xE2, 0x81, 0x9F]
            | [0xE3, 0x80, 0x80]
    )
}

/// The phase after `byte`, and the need it adds to every subtree holding it.
fn advance_phase(phase: u8, byte: u8) -> (u8, u64) {
    let mut need = 0;
    if phase != 0 {
        let (low, high, next) = phase_rest(phase);
        if (low..=high).contains(&byte) {
            return (next, 0);
        }
        need = 1 << BROKEN;
    }
    if byte < 0x80 {
        (0, need | 1 << ASCII_GROUP[byte as usize])
    } else if let Some(next) = lead_phase(byte) {
        (next, need | 1 << MULTIBYTE)
    } else {
        (0, 1 << BROKEN)
    }
}

/// The edges below one structural root class, or below the root itself.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompactPart {
    pub(crate) class: Option<u16>,
    pub(crate) start: u32,
    pub(crate) end: u32,
    pub(crate) first_token: u32,
    pub(crate) end_token: u32,
}

#[derive(Debug)]
pub(crate) struct CompactWalk {
    /// A word per edge, with a header after a BIG one.
    pub(crate) words: Box<[u32]>,
    /// The length of the longest token.
    pub(crate) longest: usize,
    pub(crate) parts: Box<[CompactPart]>,
    pub(crate) tokens: usize,
}

#[derive(Clone, Copy)]
struct Edge {
    byte: u8,
    /// Whether `byte` is the number of a class.
    class: bool,
    depth: u32,
    token: bool,
    phase: u8,
    need: u64,
}

/// The edges of a trie, depth first.
struct Edges {
    edges: Vec<Edge>,
    /// The class and the first edge of each part.
    starts: Vec<(Option<u16>, usize)>,
    longest: usize,
}

impl Edges {
    /// `None` when the trie has a shape the walk does not take: an empty
    /// token, or a token of a megabyte.
    fn of(trie: &DynamicMaskTrie) -> Option<Self> {
        if trie.node(0).token_id.is_some() {
            return None;
        }
        let ops = trie.full_walk_ops();
        let mut edges = Vec::<Edge>::with_capacity(ops.len());
        let mut starts = Vec::<(Option<u16>, usize)>::new();
        // Byte depth and character phase at each radix depth of the current path.
        let mut at = vec![(0usize, 0u8); usize::from(trie.full_walk_max_parent_depth()) + 2];
        let (mut depth, mut phase) = (0usize, 0u8);
        let mut longest = 0;
        // The bytes up to the current edge.
        let mut path = Vec::<u8>::new();
        for op in ops {
            let parent = usize::from(op.parent_depth());
            if op.starts_edge() {
                (depth, phase) = at[parent];
            }
            if op.consumes_byte() {
                if starts.is_empty() {
                    starts.push((None, 0));
                }
                let (next_phase, need) = advance_phase(phase, op.byte());
                path.truncate(depth);
                let before = |back: usize| path.len().checked_sub(back).map_or(0, |at| path[at]);
                let space = ends_space([before(2), before(1), op.byte()]);
                path.push(op.byte());
                edges.push(Edge {
                    byte: op.byte(),
                    class: false,
                    depth: u32::try_from(depth).ok().filter(|&depth| depth <= MAX_DEPTH)?,
                    token: op.ends_edge() && op.child_is_token(),
                    phase: next_phase,
                    need: need | u64::from(space) << SPACES,
                });
                phase = next_phase;
                depth += 1;
                longest = longest.max(depth);
            } else {
                // Only a structural class directly below the root is empty.
                if parent != 0 || op.child_is_token() {
                    return None;
                }
                let class = trie.root_layout_class(starts.len())?;
                starts.push((Some(class), edges.len()));
            }
            if op.ends_edge() {
                at[parent + 1] = (depth, phase);
            }
        }
        Some(Self { edges, starts, longest })
    }
}

impl CompactWalk {
    /// `None` when the trie has a shape the walk does not take.
    pub(crate) fn build(trie: &DynamicMaskTrie) -> Option<Self> {
        Edges::of(trie).map(Self::lay_out)
    }

    fn lay_out(edges: Edges) -> Self {
        let Edges { edges, starts, longest } = edges;
        // What is below each edge, from the back: `below[d]` gathers the needs, the
        // longest path and the number of edges seen at depth `d` or more since the
        // last edge at a smaller depth.
        let mut below = vec![(0u64, 0u8, 0usize); longest + 1];
        let mut needs = vec![0u64; edges.len()];
        // The first edge after the subtree below each.
        let mut ends = vec![0usize; edges.len()];
        for (index, edge) in edges.iter().enumerate().rev() {
            let depth = edge.depth as usize;
            let (need, longest, count) = std::mem::take(&mut below[depth + 1]);
            needs[index] = need
                | 1 << (PHASE + u32::from(edge.phase))
                | u64::from(longest) << DEPTH;
            ends[index] = index + 1 + count;
            below[depth].0 |= need | edge.need;
            below[depth].1 = below[depth].1.max(longest.saturating_add(1));
            below[depth].2 += 1 + count;
        }

        let is_big = |index: usize| ends[index] - index > MIN_BIG_EDGES;
        let mut word_at = Vec::with_capacity(edges.len() + 1);
        let mut token_at = Vec::with_capacity(edges.len() + 1);
        let (mut words_len, mut tokens) = (0usize, 0u32);
        for (index, edge) in edges.iter().enumerate() {
            word_at.push(words_len as u32);
            token_at.push(tokens);
            words_len += if is_big(index) { 1 + HEADER } else { 1 };
            tokens += u32::from(edge.token);
        }
        word_at.push(words_len as u32);
        token_at.push(tokens);

        let mut words = Vec::with_capacity(words_len);
        for (index, edge) in edges.iter().enumerate() {
            let big = is_big(index);
            words.push(
                u32::from(edge.byte)
                    | edge.depth << DEPTH_SHIFT
                    | if edge.class { CLASS } else { 0 }
                    | if edge.token { TOKEN } else { 0 }
                    | if big { BIG } else { 0 }
                    | if ends[index] == index + 1 { LEAF } else { 0 },
            );
            if big {
                let end = ends[index];
                words.extend([
                    word_at[end] - words.len() as u32 - HEADER as u32,
                    token_at[end] - token_at[index + 1],
                    needs[index] as u32,
                    (needs[index] >> 32) as u32,
                ]);
            }
        }
        debug_assert_eq!(words.len(), words_len);

        let part = |class, start: usize, end: usize| CompactPart {
            class,
            start: word_at[start],
            end: word_at[end],
            first_token: token_at[start],
            end_token: token_at[end],
        };
        let parts = starts
            .iter()
            .enumerate()
            .map(|(index, &(class, start))| {
                part(class, start, starts.get(index + 1).map_or(edges.len(), |next| next.1))
            })
            .collect::<Box<[_]>>();
        Self {
            words: words.into_boxed_slice(),
            longest,
            parts,
            tokens: tokens as usize,
        }
    }

    /// Each first byte in `part`, with all that begins with it as a part of its own.
    pub(crate) fn by_first_byte(&self, part: CompactPart) -> impl Iterator<Item = (u8, CompactPart)> + '_ {
        let words = &self.words[..part.end as usize];
        let (mut at, mut token) = (part.start as usize, part.first_token);
        std::iter::from_fn(move || {
            let first = *words.get(at)?;
            let (start, first_token) = (at as u32, token);
            loop {
                let word = words[at];
                at += 1;
                token += u32::from(word & TOKEN != 0);
                if word & BIG != 0 {
                    token += words[at + 1];
                    at += HEADER + words[at] as usize;
                }
                if words.get(at).is_none_or(|&word| depth(word) == 0) {
                    break;
                }
            }
            let part = CompactPart {
                class: part.class,
                start,
                end: at as u32,
                first_token,
                end_token: token,
            };
            Some((first as u8, part))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk(tokens: &[&[u8]]) -> CompactWalk {
        let entries = tokens
            .iter()
            .enumerate()
            .map(|(id, &bytes)| (0u16, id, bytes))
            .collect::<Vec<_>>();
        CompactWalk::build(&DynamicMaskTrie::from_partitioned_token_refs(&entries))
            .expect("the vocabulary has a compact walk")
    }

    /// Every token spelled by the words, in order, and every header checked
    /// against the edges below it.
    fn spelled(walk: &CompactWalk) -> Vec<Vec<u8>> {
        let (mut at, mut path, mut found) = (0, Vec::new(), Vec::new());
        let mut open = Vec::<(usize, usize)>::new();
        while at < walk.words.len() {
            open.retain(|&(end, tokens)| {
                if end == at {
                    assert_eq!(tokens, found.len(), "token count of a closed subtree");
                }
                end > at
            });
            let word = walk.words[at];
            at += 1;
            path.truncate(depth(word));
            path.push(word as u8);
            if word & TOKEN != 0 {
                found.push(path.clone());
            }
            if word & BIG != 0 {
                let (len, below) = (walk.words[at] as usize, walk.words[at + 1] as usize);
                at += HEADER;
                open.push((at + len, found.len() + below));
            }
        }
        assert_eq!(walk.tokens, found.len());
        assert_eq!(walk.longest, found.iter().map(Vec::len).max().unwrap_or(0));
        found
    }

    #[test]
    fn words_spell_the_vocabulary_in_order() {
        let mut tokens = vec![b"a".to_vec(), "é".as_bytes().to_vec(), b"\xff\x80".to_vec()];
        for first in b'a'..=b'm' {
            for second in b'0'..=b'9' {
                tokens.push(vec![b'x', first, second]);
                tokens.push(vec![b'x', first, second, 0xE4, 0xB8]);
            }
        }
        tokens.extend([254, 255, 256, 257, 5_000].map(|length| vec![b' '; length]));
        tokens.sort();
        let refs = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
        assert_eq!(spelled(&walk(&refs)), tokens);
    }

    #[test]
    fn needs_name_the_bytes_below_an_edge() {
        let mut tokens = (b'a'..=b'j').map(|byte| vec![b'x', byte]).collect::<Vec<_>>();
        tokens.push(b"x \xE4\xB8\xAD".to_vec());
        tokens.sort();
        let refs = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let walk = walk(&refs);
        assert_ne!(walk.words[0] & BIG, 0);
        let needs = u64::from(walk.words[3]) | u64::from(walk.words[4]) << 32;
        let groups = (*b" ag").map(|byte| 1u64 << ASCII_GROUP[usize::from(byte)]);
        assert_eq!(
            needs & NEEDS,
            groups.iter().sum::<u64>() | 1 << MULTIBYTE | 1 << PHASE
        );
        assert_eq!(needs_depth(needs), 4);
    }

    #[test]
    fn white_space_has_a_need_of_its_own() {
        for space in (0..=u32::from(char::MAX)).filter_map(char::from_u32) {
            let text = format!("\0\0{space}");
            let last = text.as_bytes().last_chunk().expect("three bytes or more");
            let wide = space.len_utf8() > 1 && space.is_whitespace();
            assert_eq!(ends_space(*last), wide, "{space:?}");
        }
        for (text, wide, spaces) in [
            ("é日本\u{1f600}", true, false),
            ("é\u{a0}日", true, true),
            ("日\u{3000}", true, true),
            ("a b", false, false),
        ] {
            let mut tokens = (b'a'..=b'j').map(|byte| vec![b'x', byte]).collect::<Vec<_>>();
            tokens.push([b"x", text.as_bytes()].concat());
            tokens.sort();
            let refs = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let walk = walk(&refs);
            let needs = u64::from(walk.words[3]) | u64::from(walk.words[4]) << 32;
            assert_eq!(needs >> MULTIBYTE & 1 != 0, wide, "{text:?}");
            assert_eq!(needs >> SPACES & 1 != 0, spaces, "{text:?}");
        }
    }

    #[test]
    fn long_paths_count_as_255() {
        for length in [200usize, 255, 256, 257, 600] {
            let token = vec![b' '; length];
            let walk = walk(&[&token]);
            assert_ne!(walk.words[0] & BIG, 0);
            let needs = u64::from(walk.words[4]) << 32;
            assert_eq!(usize::from(needs_depth(needs)), (length - 1).min(255));
        }
    }

    #[test]
    fn broken_characters_are_marked() {
        assert_eq!(advance_phase(0, 0x80), (0, 1 << BROKEN));
        assert_eq!(advance_phase(0, 0xE0), (4, 1 << MULTIBYTE));
        assert_eq!(advance_phase(4, 0x80), (0, 1 << BROKEN));
        assert_eq!(advance_phase(4, 0xA0), (1, 0));
        assert_eq!(advance_phase(1, b'0'), (0, 1 << BROKEN | 1 << 5));
        assert_eq!(advance_phase(1, 0xC3), (1, 1 << BROKEN | 1 << MULTIBYTE));
    }
}
