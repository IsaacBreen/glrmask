//! Groups tokens that no lexer state can tell apart, before any other stage looks at them.
//!
//! Two tokens share a group when, from every lexer state, their bytes lead through the same states
//! one byte at a time, including the fresh starts after a match. Every later stage only sees tokens
//! through those paths, so it can work on one token of each group.

use std::sync::Arc;

use glrmask_vocab::__private::VocabExt as _;
use rustc_hash::FxHashMap;

use super::types::TerminalDwaFamilies;
use crate::automata::lexer::tokenizer::Tokenizer;
use crate::automata::lexer::Lexer;
use crate::compiler::stages::equiv_types::{InternalIdMap, MappedArtifact};
use crate::Vocab;

const DEAD: u32 = u32::MAX;
const UNSEEN: u32 = u32::MAX - 1;
/// Below this many tokens or lexer states the stages are quick enough without groups.
const MIN_TOKENS: usize = 512;
const MIN_STATES: u32 = 700;
/// Larger lexers nearly always reach a limit below before they have groups.
const MAX_STATES: u32 = 1 << 16;
/// After this many tokens, the walk only goes on if a token reaches at least so many lexer states
/// at once on average, whatever state it began in. With fewer the later stages are quick, as for
/// names and literals; with more they are slow, as for strings of limited length.
const TOKENS_BEFORE_CHECK: usize = 4096;
const MIN_STATES_PER_SET: usize = 12;
/// The most lexer states that all sets together may list, 64 MB.
const MAX_LISTED: usize = 16 << 20;
/// The same for the first eighth of the tokens: lexers past this one reach the other in the end.
const MAX_LISTED_EARLY: usize = 1 << 20;

/// The tokens of a vocabulary in byte order, with the number of bytes each shares with the one before.
struct TokensInByteOrder {
    ids: Vec<u32>,
    ends: Vec<u32>,
    shared: Vec<u32>,
    bytes: Vec<u8>,
}

impl crate::vocab::VocabDerivedArtifact for TokensInByteOrder {}

impl TokensInByteOrder {
    fn of(vocab: &Vocab) -> Arc<Self> {
        if let Some(cached) = vocab.vocab_derived_cache_get::<Self>() {
            return cached;
        }
        let mut tokens = vocab.iter().collect::<Vec<_>>();
        tokens.sort_unstable_by(|left, right| left.1.cmp(right.1).then(left.0.cmp(&right.0)));
        let mut order = Self { ids: Vec::new(), ends: Vec::new(), shared: Vec::new(), bytes: Vec::new() };
        let mut previous: &[u8] = &[];
        for (id, bytes) in tokens {
            order.ids.push(id);
            order.shared.push(previous.iter().zip(bytes).take_while(|(a, b)| a == b).count() as u32);
            order.bytes.extend_from_slice(bytes);
            order.ends.push(order.bytes.len() as u32);
            previous = bytes;
        }
        let order = Arc::new(order);
        vocab.vocab_derived_cache_set(Arc::clone(&order));
        order
    }
}

/// One token for each group, and the group of every token.
pub struct TokenGroups {
    /// The vocabulary of the first token (lowest ID) of each group.
    pub vocab: Vocab,
    /// For each token ID, the first token of its group; `u32::MAX` if there is no such token.
    first: Vec<u32>,
}

/// Which bytes a set of lexer states treats alike: a class for each byte, and a byte of each class.
struct ByteClasses {
    class_of: [u8; 256],
    byte_of: Vec<u8>,
}

impl ByteClasses {
    fn new(key: impl Fn(usize) -> u64) -> Self {
        let mut classes = Self { class_of: [0; 256], byte_of: Vec::new() };
        let mut seen = FxHashMap::<u64, u8>::default();
        let mut last = None;
        for byte in 0..256 {
            let key = key(byte);
            let class = match last {
                Some((last_key, class)) if last_key == key => class,
                _ => *seen.entry(key).or_insert_with(|| {
                    classes.byte_of.push(byte as u8);
                    (classes.byte_of.len() - 1) as u8
                }),
            };
            last = Some((key, class));
            classes.class_of[byte] = class;
        }
        classes
    }
}

/// The lexer states that a token can be in after some of its bytes, whatever state it began in.
struct Reached {
    states: Arc<[u32]>,
    classes: Arc<ByteClasses>,
    /// For each byte class, the states after it; `UNSEEN` until a token asks.
    next: Vec<u32>,
}

struct Walker<'a> {
    tokenizer: &'a Tokenizer,
    transitions: &'a [u32],
    /// For each byte class of all states together, the target of every state; empty until a step asks.
    targets: Vec<Vec<u32>>,
    /// Lexer states as bits: those with an edge that takes no byte, those that end a match,
    /// those of a fresh start, and the set being put together.
    epsilon: Vec<u64>,
    matching: Vec<u64>,
    start: Vec<u64>,
    set: Vec<u64>,
    /// For each lexer state, which bytes it treats alike.
    kind_of_state: Vec<u32>,
    kinds: Vec<Arc<ByteClasses>>,
    classes_by_kinds: FxHashMap<Vec<u32>, Arc<ByteClasses>>,
    reached: Vec<Reached>,
    ids: FxHashMap<Arc<[u32]>, u32>,
    /// How many states the sets in `reached` list together.
    listed: usize,
}

fn bits(count: usize, is_in: impl Fn(u32) -> bool) -> Vec<u64> {
    let mut words = vec![0u64; count.div_ceil(64)];
    for state in (0..count as u32).filter(|&state| is_in(state)) {
        words[state as usize / 64] |= 1 << (state % 64);
    }
    words
}

impl<'a> Walker<'a> {
    fn new(tokenizer: &'a Tokenizer, transitions: &'a [u32]) -> Self {
        let mut kinds = Vec::new();
        let mut kind_ids = FxHashMap::<[u8; 256], u32>::default();
        let kind_of_state = transitions.as_chunks::<256>().0.iter().map(|row| {
            let classes = ByteClasses::new(|byte| u64::from(row[byte]));
            *kind_ids.entry(classes.class_of).or_insert_with(|| {
                kinds.push(Arc::new(classes));
                kinds.len() as u32 - 1
            })
        }).collect::<Vec<_>>();
        let mut walker = Self {
            tokenizer,
            transitions,
            targets: Vec::new(),
            epsilon: bits(kind_of_state.len(), |state| tokenizer.state_has_epsilon_transitions(state)),
            matching: bits(kind_of_state.len(), |state| !tokenizer.matched_terminals_slice(state).is_empty()),
            start: vec![0; kind_of_state.len().div_ceil(64)],
            set: bits(kind_of_state.len(), |state| state == tokenizer.initial_state()),
            kind_of_state,
            kinds,
            classes_by_kinds: FxHashMap::default(),
            reached: Vec::new(),
            ids: FxHashMap::default(),
            listed: 0,
        };
        // Nothing is in `start` yet, so a match in the initial state adds nothing here.
        let start = walker.close();
        walker.start = bits(walker.kind_of_state.len(), |state| start.binary_search(&state).is_ok());
        walker
    }

    /// Adds to `set` what is reached without a byte and, after a match, the fresh start.
    /// Empties `set` and returns its states in order.
    fn close(&mut self) -> Vec<u32> {
        for word in 0..self.set.len() {
            let mut epsilon = self.set[word] & self.epsilon[word];
            while epsilon != 0 {
                let state = word as u32 * 64 + epsilon.trailing_zeros();
                epsilon &= epsilon - 1;
                for &state in &self.tokenizer.singleton_epsilon_closure(state) {
                    self.set[state as usize / 64] |= 1 << (state % 64);
                }
            }
        }
        if self.set.iter().zip(&self.matching).any(|(set, matching)| set & matching != 0) {
            self.set.iter_mut().zip(&self.start).for_each(|(set, start)| *set |= start);
        }
        let mut states = Vec::with_capacity(self.set.iter().map(|word| word.count_ones() as usize).sum());
        for (index, word) in self.set.iter_mut().enumerate() {
            let mut left = std::mem::take(word);
            while left != 0 {
                states.push(index as u32 * 64 + left.trailing_zeros());
                left &= left - 1;
            }
        }
        states
    }

    fn intern(&mut self, states: Vec<u32>) -> u32 {
        if let Some(&id) = self.ids.get(&states[..]) {
            return id;
        }
        self.listed += states.len();
        let states = Arc::<[u32]>::from(states);
        let mut used = vec![false; self.kinds.len()];
        for &state in states.iter() {
            used[self.kind_of_state[state as usize] as usize] = true;
        }
        let kinds = (0..used.len() as u32).filter(|&kind| used[kind as usize]).collect::<Vec<_>>();
        let classes = match self.classes_by_kinds.get(&kinds) {
            Some(classes) => Arc::clone(classes),
            None => {
                let mut common = [0u8; 256];
                for &kind in &kinds {
                    let other = &self.kinds[kind as usize].class_of;
                    common = ByteClasses::new(|byte| u64::from(common[byte]) << 8 | u64::from(other[byte])).class_of;
                }
                let classes = Arc::new(ByteClasses::new(|byte| u64::from(common[byte])));
                self.classes_by_kinds.insert(kinds, Arc::clone(&classes));
                classes
            }
        };
        let id = self.reached.len() as u32;
        let next = vec![UNSEEN; classes.byte_of.len()];
        self.reached.push(Reached { states: Arc::clone(&states), classes, next });
        self.ids.insert(states, id);
        id
    }

    /// The states after one byte of `class`; `DEAD` if none are left. The first set is that of all states.
    fn step(&mut self, from: u32, class: u8) -> u32 {
        let reached = &self.reached[from as usize];
        let known = reached.next[class as usize];
        if known != UNSEEN {
            return known;
        }
        let byte = reached.classes.byte_of[class as usize] as usize;
        let all = &self.reached[0].classes;
        self.targets.resize_with(all.byte_of.len(), Vec::new);
        let targets = &mut self.targets[all.class_of[byte] as usize];
        if targets.is_empty() {
            targets.extend(self.transitions.as_chunks::<256>().0.iter().map(|row| row[byte]));
        }
        let mut any = false;
        for &state in reached.states.iter() {
            let target = targets[state as usize];
            if target != DEAD {
                self.set[target as usize / 64] |= 1 << (target % 64);
                any = true;
            }
        }
        let next = if any {
            let states = self.close();
            self.intern(states)
        } else {
            DEAD
        };
        self.reached[from as usize].next[class as usize] = next;
        next
    }
}

/// A run of byte classes that some token begins with.
struct Prefix {
    reached: u32,
    /// Where its children stand, one for each byte class; `UNSEEN` until a token asks.
    children: u32,
}

impl TokenGroups {
    /// `None` when groups would cost more than they save: few tokens, few or very many lexer states,
    /// small sets of states or too large ones, or less than half of the tokens saved.
    pub fn new(tokenizer: &Tokenizer, vocab: &Vocab, transitions: &[u32]) -> Option<Self> {
        if vocab.len() < MIN_TOKENS || !(MIN_STATES..=MAX_STATES).contains(&tokenizer.num_states())
            || transitions.len() != tokenizer.num_states() as usize * 256
        {
            return None;
        }
        let order = TokensInByteOrder::of(vocab);
        let mut walker = Walker::new(tokenizer, transitions);
        let all = (0..tokenizer.num_states()).collect::<Vec<_>>();
        let root = walker.intern(all);
        let mut prefixes = vec![Prefix { reached: root, children: UNSEEN }];
        let mut children = Vec::<u32>::new();
        // The prefix after each byte of the last token.
        let mut path = vec![0u32];
        let mut first_of_prefix = vec![DEAD];
        let mut prefix_of_token = Vec::with_capacity(order.ids.len());
        let mut groups = 0;
        let mut begin = 0;
        for index in 0..order.ids.len() {
            let end = order.ends[index] as usize;
            let bytes = &order.bytes[begin..end];
            begin = end;
            path.truncate(order.shared[index] as usize + 1);
            for &byte in &bytes[path.len() - 1..] {
                let at = path[path.len() - 1] as usize;
                let reached = prefixes[at].reached;
                // Nothing tells tokens apart once no state is left.
                if reached == DEAD {
                    path.push(at as u32);
                    continue;
                }
                let classes = &walker.reached[reached as usize].classes;
                let class = classes.class_of[byte as usize];
                if prefixes[at].children == UNSEEN {
                    prefixes[at].children = children.len() as u32;
                    children.resize(children.len() + classes.byte_of.len(), UNSEEN);
                }
                let slot = prefixes[at].children as usize + class as usize;
                if children[slot] == UNSEEN {
                    children[slot] = prefixes.len() as u32;
                    prefixes.push(Prefix { reached: walker.step(reached, class), children: UNSEEN });
                    first_of_prefix.push(DEAD);
                }
                path.push(children[slot]);
            }
            let prefix = path[path.len() - 1];
            prefix_of_token.push(prefix);
            let first = &mut first_of_prefix[prefix as usize];
            groups += usize::from(*first == DEAD);
            *first = (*first).min(order.ids[index]);
            let seen = index + 1;
            // Tokens in byte order show early that they stay apart.
            let useless = groups * 2 > vocab.len() || seen * 4 > vocab.len() && groups * 20 > seen * 11;
            let max_listed = if seen * 8 < vocab.len() { MAX_LISTED_EARLY } else { MAX_LISTED };
            // The first set is that of all states and says nothing about the tokens.
            let small_sets = seen == TOKENS_BEFORE_CHECK
                && walker.listed - (tokenizer.num_states() as usize) < (walker.reached.len() - 1) * MIN_STATES_PER_SET;
            if useless || small_sets || walker.listed > max_listed {
                return None;
            }
        }

        let mut first = vec![DEAD; vocab.max_token_id() as usize + 1];
        for (&id, &prefix) in order.ids.iter().zip(&prefix_of_token) {
            first[id as usize] = first_of_prefix[prefix as usize];
        }
        let firsts = first_of_prefix.into_iter().filter(|&id| id != DEAD).collect::<Vec<_>>();
        if super::types::compile_profile_enabled() {
            eprintln!(
                "[glrmask/profile][token_groups] tokens={} groups={} states={} state_sets={} prefixes={} listed={}",
                vocab.len(), firsts.len(), tokenizer.num_states(), walker.reached.len(), prefixes.len(), walker.listed,
            );
        }
        let entries = firsts.iter().map(|&id| (id, vocab.get(id).expect("a token of this vocabulary").to_vec()));
        Some(Self { vocab: Vocab::from_entries_unchecked(entries.collect()), first })
    }

    /// Gives every token what the first token of its group got.
    fn expand_id_map(&self, id_map: &mut InternalIdMap) {
        id_map.materialize_deferred_vocab_singletons();
        let tokens = &mut id_map.vocab_tokens;
        let mut internal_to_originals = vec![Vec::new(); tokens.internal_to_originals.len()];
        let original_to_internal = self.first.iter().enumerate().map(|(id, &first)| {
            let internal = tokens.original_to_internal.get(first as usize).copied().unwrap_or(DEAD);
            if let Some(originals) = internal_to_originals.get_mut(internal as usize) {
                originals.push(id as u32);
            }
            internal
        }).collect();
        tokens.original_to_internal = original_to_internal;
        tokens.internal_to_originals = internal_to_originals;
    }

    pub fn expand(&self, families: &mut TerminalDwaFamilies) {
        for family in [&mut families.l1, &mut families.l2p, &mut families.special] {
            if let Some(mapped) = family.take() {
                let (automaton, mut id_map) = mapped.into_parts();
                self.expand_id_map(&mut id_map);
                *family = Some(MappedArtifact::new(automaton, id_map));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::automata::lexer::ast::Expr;
    use crate::automata::lexer::compile::build_regex;
    use crate::ds::u8set::U8Set;

    fn letters(max: usize) -> Expr {
        Expr::Repeat { expr: Box::new(Expr::U8Class(U8Set::from_range(b'a', b'z'))), min: 1, max: Some(max) }
    }

    /// The states after each byte of `token` from `state`, with a fresh start after a match.
    fn walk(tokenizer: &Tokenizer, transitions: &[u32], state: u32, token: &[u8]) -> Vec<Vec<u32>> {
        let close = |states: Vec<u32>| {
            let closed = |states: Vec<u32>| states.iter()
                .flat_map(|&state| tokenizer.singleton_epsilon_closure(state).into_vec()).collect::<Vec<_>>();
            let mut states = closed(states);
            if states.iter().any(|&state| !tokenizer.matched_terminals_slice(state).is_empty()) {
                states.extend(closed(vec![tokenizer.initial_state()]));
            }
            states.sort_unstable();
            states.dedup();
            states
        };
        let mut states = close(vec![state]);
        token.iter().map(|&byte| {
            let next = states.iter().map(|&state| transitions[state as usize * 256 + byte as usize])
                .filter(|&state| state != DEAD).collect();
            states = close(next);
            states.clone()
        }).take_while(|states| !states.is_empty()).collect()
    }

    fn vocab(tokens: u32) -> Vocab {
        let mut seed = 1u64;
        Vocab::from_entries_unchecked((0..tokens).map(|id| {
            let bytes = (0..1 + id % 9).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"abcxyz\"\", 1"[(seed >> 40) as usize % 11]
            }).collect();
            (id, bytes)
        }).collect())
    }

    #[test]
    fn tokens_of_a_group_lead_through_the_same_states() {
        let exprs = vec![letters(MIN_STATES as usize + 20), Expr::U8Seq(b"\"abc\"".to_vec()), Expr::U8Seq(b", ".to_vec())];
        let tokenizer = build_regex(&exprs).into_tokenizer(3, Some(Arc::from(exprs)));
        let transitions = super::super::l1::build_flat_transition_table(&tokenizer);
        let vocab = vocab(2_000);
        let groups = TokenGroups::new(&tokenizer, &vocab, &transitions).expect("groups for a large lexer");
        assert!(groups.vocab.len() * 2 <= vocab.len());
        for id in 0..vocab.len() as u32 {
            let first = groups.first[id as usize];
            if first == id { continue; }
            let (token, first) = (vocab.get(id).unwrap(), vocab.get(first).unwrap());
            for state in (0..tokenizer.num_states()).step_by(7).chain([tokenizer.initial_state()]) {
                assert_eq!(walk(&tokenizer, &transitions, state, token), walk(&tokenizer, &transitions, state, first),
                    "{token:?} and {first:?} from state {state}");
            }
        }
    }

    #[test]
    fn few_states_or_few_saved_tokens_give_no_groups() {
        let small = vec![letters(20)];
        let small = build_regex(&small).into_tokenizer(1, Some(Arc::from(small)));
        let transitions = super::super::l1::build_flat_transition_table(&small);
        assert!(TokenGroups::new(&small, &vocab(2_000), &transitions).is_none());
    }

    #[test]
    fn small_sets_of_states_give_no_groups() {
        // Only the first letter of these 800 names occurs in tokens, and it leads to one state.
        let names = (0..800).map(|name| {
            Expr::U8Seq(format!("a{name:04}").bytes().map(|byte| if byte == b'a' { byte } else { byte + 16 }).collect())
        }).collect::<Vec<_>>();
        let tokenizer = build_regex(&names).into_tokenizer(names.len() as u32, Some(Arc::from(names)));
        assert!(tokenizer.num_states() >= MIN_STATES);
        let transitions = super::super::l1::build_flat_transition_table(&tokenizer);
        let tokens = TOKENS_BEFORE_CHECK as u32;
        assert!(TokenGroups::new(&tokenizer, &vocab(tokens - 1), &transitions).is_some());
        assert!(TokenGroups::new(&tokenizer, &vocab(tokens), &transitions).is_none());
    }
}
