//! Where a gap that may be over has to be remembered.
//!
//! The ignored terminal takes its longest match like any other. After a token
//! that ends in `# no` the comment may be over or go on, but it is over only if
//! the text ends there or a line break comes: with `te` next, it was not. So the
//! reading in which it is over must not let the comment match again from there.
//!
//! For most gaps that says nothing new. When a run of spaces ends too early, the
//! next space only begins another gap, and both ways end in the same places.
//! [`OpenGaps`] knows, from the lexer alone, for which gaps it does matter.

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::{SmallVec, smallvec};

use crate::automata::lexer::tokenizer::{Lexer, Tokenizer, TokenizerStateSet};
use crate::ds::bitset::BitSet;
use crate::ds::u8set::U8Set;

/// With more states than this in the ignored terminal, every gap matters.
const MAX_STATES: usize = 256;
/// The same for the places in two readings that are compared.
const MAX_PLACES: usize = 1024;
/// More terminals than this that begin like a gap are not looked at one by one.
const MAX_ALIKE: usize = 16;
/// The terminal cannot match any more.
const OVER: usize = usize::MAX;
/// A gap is over and the next may begin.
const BETWEEN: usize = usize::MAX - 1;

/// The gaps that may end too early where it matters.
#[derive(Clone, Debug, Default)]
pub(crate) struct OpenGaps {
    /// There are any.
    any: bool,
    /// Take every gap for one of them.
    all: bool,
    /// The bytes that such a gap can begin with.
    first: U8Set,
    /// The lexer states that such an end can come after, in order.
    before: Box<[u32]>,
    /// The lexer states in which such a gap can still go on, in order.
    after: Box<[u32]>,
}

impl OpenGaps {
    /// For a lexer and its ignored terminal, or for all those of linked grammars.
    pub(crate) fn new(lexers: &[(&Tokenizer, Option<u32>)]) -> Self {
        let every = Self { any: true, all: true, ..Self::default() };
        let find = |&(tokenizer, ignored): &(&Tokenizer, Option<u32>)| match ignored {
            None => Some(Self::default()),
            Some(ignored) => Alone::new(tokenizer, ignored)?.open_gaps(lexers),
        };
        match lexers {
            [lexer] => find(lexer).unwrap_or(every),
            // The states of linked lexers have numbers of their own.
            _ if lexers.iter().any(|lexer| find(lexer).is_none_or(|gaps| gaps.any)) => every,
            _ => Self::default(),
        }
    }

    pub(crate) fn any(&self) -> bool {
        self.any
    }

    /// Whether such a gap can end in `bytes`, read from any of `states`.
    pub(crate) fn may_end(&self, mut states: impl Iterator<Item = u32>, bytes: &[u8]) -> bool {
        self.any
            && (self.all
                || bytes.iter().any(|&byte| self.first.contains(byte))
                || states.any(|state| self.before.binary_search(&state).is_ok()))
    }

    /// Whether a gap that may be over can go on from `state` where it matters.
    pub(crate) fn goes_on(&self, state: u32) -> bool {
        self.any && (self.all || self.after.binary_search(&state).is_ok())
    }
}

/// The lexer as far as one terminal goes. Number 0 is its start.
struct Alone<'a> {
    tokenizer: &'a Tokenizer,
    terminal: u32,
    states: Vec<TokenizerStateSet>,
    /// The terminal can end here.
    ends: Vec<bool>,
    next: Vec<[usize; 256]>,
}

/// A reading of what a gap and a terminal after it have taken: the terminal
/// itself from where the gap began, and all the gaps that may follow its end.
type Instead = (usize, Option<SmallVec<[usize; 4]>>);

impl<'a> Alone<'a> {
    /// `None` when it has too many states.
    fn new(tokenizer: &'a Tokenizer, terminal: u32) -> Option<Self> {
        let mut alone =
            Self { tokenizer, terminal, states: Vec::new(), ends: Vec::new(), next: Vec::new() };
        let first: TokenizerStateSet = tokenizer
            .singleton_epsilon_closure(tokenizer.start_state())
            .iter().copied().filter(|&state| alone.is_alive(state)).collect();
        let mut numbers = FxHashMap::from_iter([(first.clone(), 0)]);
        alone.states.push(first);
        while alone.next.len() < alone.states.len() {
            let from = alone.states[alone.next.len()].clone();
            let mut next = [OVER; 256];
            for byte in 0..=u8::MAX {
                let mut to = tokenizer.step_all(&from, byte);
                to.retain(|state| alone.is_alive(*state));
                if to.is_empty() {
                    continue;
                }
                let count = alone.states.len();
                next[usize::from(byte)] = *numbers.entry(to).or_insert_with_key(|to| {
                    alone.states.push(to.clone());
                    count
                });
            }
            if alone.states.len() > MAX_STATES {
                return None;
            }
            alone.next.push(next);
        }
        alone.ends = alone.states.iter()
            .map(|states| states.iter().any(|&state| alone.matches(state)))
            .collect();
        Some(alone)
    }

    fn matches(&self, state: u32) -> bool {
        self.tokenizer.matched_terminal_bitset(state).contains(self.terminal as usize)
    }

    fn is_alive(&self, state: u32) -> bool {
        self.matches(state)
            || self.tokenizer.possible_future_terminals(state).contains(self.terminal as usize)
    }

    fn step(&self, state: usize, byte: u8) -> usize {
        match state {
            OVER => OVER,
            BETWEEN => self.next[0][usize::from(byte)],
            _ => self.next[state][usize::from(byte)],
        }
    }

    /// The bytes with which it goes on from `state`.
    fn bytes(&self, state: usize) -> U8Set {
        U8Set::from_predicate(|byte| self.next[state][usize::from(byte)] != OVER)
    }

    /// Whether it matters that a gap which can end in `end` goes on.
    ///
    /// Compares the two ways to read on: the gap goes on, or it was over and
    /// something new begins. It does not matter if the second way never gets
    /// anywhere that the first does not. `None` when that takes too long.
    fn matters(&self, end: usize, others: &[U8Set]) -> Option<bool> {
        // Where the first way is, and the second.
        let mut pairs = Vec::new();
        for byte in self.bytes(end).iter() {
            if others[end].contains(byte) {
                return Some(true);
            }
            let new = self.step(0, byte);
            if new != OVER {
                pairs.push((self.step(end, byte), new));
            }
        }
        let mut known = pairs.iter().copied().collect::<FxHashSet<_>>();
        while let Some((one, other)) = pairs.pop() {
            if self.ends[other] && !self.ends[one] {
                return Some(true);
            }
            for byte in 0..=u8::MAX {
                let new = self.step(0, byte);
                // The first way reads on, or its gap is over as well.
                let (on, went_on) = match self.step(one, byte) {
                    OVER if self.ends[one] => (new, false),
                    on => (on, true),
                };
                let mut seconds = [self.step(other, byte), OVER];
                if self.ends[other] && went_on {
                    if others[one].contains(byte) {
                        return Some(true);
                    }
                    seconds[1] = new;
                }
                for second in seconds {
                    if second == OVER {
                        continue;
                    }
                    if on == OVER {
                        return Some(true);
                    }
                    if on != second && known.insert((on, second)) {
                        pairs.push((on, second));
                    }
                }
            }
            if known.len() > MAX_PLACES {
                return None;
            }
        }
        Some(false)
    }

    /// For each state in which the gap can end: the bytes with which it goes on,
    /// and another terminal can begin that has no business there.
    fn others(&self, lexers: &[(&Tokenizer, Option<u32>)], ends: &[usize]) -> Vec<U8Set> {
        let goes_on = ends.iter().fold(U8Set::empty(), |all, &end| all.union(&self.bytes(end)));
        let mut others = vec![U8Set::empty(); self.states.len()];
        // If the gaps alone make a difference, there is no need to be exact.
        let exact = ends.iter().all(|&end| self.matters(end, &others) == Some(false));
        let mut every = U8Set::empty();
        let mut alike = Vec::new();
        for &(tokenizer, _) in lexers {
            let start = tokenizer.singleton_epsilon_closure(tokenizer.start_state());
            let begin_with = |byte: u8| {
                let mut terminals = BitSet::new(tokenizer.num_terminals() as usize);
                for state in tokenizer.step_all(&start, byte) {
                    terminals.union_with(tokenizer.matched_terminal_bitset(state));
                    terminals.union_with(tokenizer.possible_future_terminals(state));
                }
                if std::ptr::eq(tokenizer, self.tokenizer) {
                    terminals.clear(self.terminal as usize);
                }
                terminals
            };
            // Only what begins like a gap can take the place of one.
            let mut like_a_gap = BitSet::new(tokenizer.num_terminals() as usize);
            if exact {
                for byte in self.bytes(0).iter() {
                    like_a_gap.union_with(&begin_with(byte));
                }
            }
            let mut wanted = BitSet::new(tokenizer.num_terminals() as usize);
            for byte in goes_on.iter() {
                let terminals = begin_with(byte);
                if !terminals.is_subset(&like_a_gap) {
                    every.insert(byte);
                }
                wanted.union_with(&terminals);
            }
            alike.extend(wanted.intersection(&like_a_gap).iter().map(|terminal| (tokenizer, terminal as u32)));
        }
        if alike.len() > MAX_ALIKE {
            every = goes_on;
            alike.clear();
        }
        for (tokenizer, terminal) in alike {
            let early = Alone::new(tokenizer, terminal).and_then(|other| self.too_early(&other, ends));
            match early {
                Some(early) => {
                    for (state, early) in early {
                        others[state].insert(early);
                    }
                }
                None => every = goes_on,
            }
        }
        others.iter().map(|bytes| bytes.union(&every)).collect()
    }

    /// Where and with which byte `other` can begin too early after a gap, and that
    /// makes a difference. It makes none if `other` could as well have begun where
    /// the gap did, with gaps after it: a line end of `/ *\n/` between two spaces
    /// and a line break is also the line end of both.
    fn too_early(&self, other: &Alone<'_>, ends: &[usize]) -> Option<FxHashSet<(usize, u8)>> {
        let mut found = FxHashSet::default();
        let mut fine = FxHashSet::default();
        let mut places = vec![(0, (0, None))];
        let mut known = places.iter().cloned().collect::<FxHashSet<(usize, Instead)>>();
        while let Some((gap, instead)) = places.pop() {
            for byte in self.bytes(gap).iter() {
                let instead = self.read_instead(other, &instead, byte);
                let begun = other.step(0, byte);
                if begun != OVER
                    && ends.contains(&gap)
                    && !found.contains(&(gap, byte))
                    && !self.is_the_same(other, begun, &instead, &mut fine)?
                {
                    found.insert((gap, byte));
                }
                let place = (self.step(gap, byte), instead);
                if known.insert(place.clone()) {
                    places.push(place);
                }
            }
            if known.len() > MAX_PLACES {
                return None;
            }
        }
        Some(found)
    }

    fn read_instead(&self, other: &Alone<'_>, (state, gaps): &Instead, byte: u8) -> Instead {
        let state = other.step(*state, byte);
        if state != OVER && other.ends[state] {
            return (state, Some(smallvec![BETWEEN]));
        }
        let gaps = gaps.as_ref().map(|gaps| {
            let mut next = SmallVec::new();
            for &gap in gaps {
                let to = self.step(gap, byte);
                if to != OVER {
                    next.push(to);
                    if self.ends[to] {
                        next.push(BETWEEN);
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            next
        });
        (state, gaps)
    }

    /// Whether `instead` always gets to where `other` does, which is now in the
    /// state `late`: it is over when `other` is, and was not longer itself.
    fn is_the_same(
        &self,
        other: &Alone<'_>,
        late: usize,
        instead: &Instead,
        fine: &mut FxHashSet<(usize, bool, Instead)>,
    ) -> Option<bool> {
        let mut places = vec![(late, false, instead.clone())];
        let mut known = places.iter().cloned().collect::<FxHashSet<_>>();
        while let Some((late, ended, instead)) = places.pop() {
            let ends = other.ends[late];
            let (early, gaps) = &instead;
            let gaps = gaps.as_deref().unwrap_or(&[]);
            if (ends && !gaps.contains(&BETWEEN))
                || (ended && !ends && *early != OVER && other.ends[*early])
                || (*early == OVER && gaps.is_empty())
            {
                return Some(false);
            }
            let ended = ended || ends;
            for byte in 0..=u8::MAX {
                let to = other.step(late, byte);
                if to == OVER {
                    if ended && other.step(*early, byte) != OVER {
                        return Some(false);
                    }
                    continue;
                }
                let place = (to, ended, self.read_instead(other, &instead, byte));
                if !fine.contains(&place) && known.insert(place.clone()) {
                    places.push(place);
                }
            }
            if known.len() > MAX_PLACES {
                return None;
            }
        }
        fine.extend(known);
        Some(true)
    }

    fn open_gaps(&self, lexers: &[(&Tokenizer, Option<u32>)]) -> Option<OpenGaps> {
        let ends = (0..self.states.len())
            .filter(|&state| self.ends[state] && !self.bytes(state).is_empty())
            .collect::<Vec<_>>();
        if ends.is_empty() {
            return Some(OpenGaps::default());
        }
        let others = self.others(lexers, &ends);
        // From here on such a gap can go on.
        let mut after = vec![false; self.states.len()];
        for &end in &ends {
            after[end] = self.matters(end, &others)?;
        }
        if !after.contains(&true) {
            return Some(OpenGaps::default());
        }
        // Before here such an end can come, or it is here.
        let mut before = after.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for state in 0..self.states.len() {
                for &to in self.next[state].iter().filter(|&&to| to != OVER) {
                    changed |= (after[state] && !after[to]) || (before[to] && !before[state]);
                    after[to] |= after[state];
                    before[state] |= before[to];
                }
            }
        }
        let first = U8Set::from_predicate(|byte| {
            let to = self.step(0, byte);
            to != OVER && before[to]
        });
        let states = |wanted: &[bool]| {
            let mut states = (1..self.states.len())
                .filter(|&state| wanted[state] && !self.bytes(state).is_empty())
                .flat_map(|state| self.states[state].iter().copied())
                .collect::<Vec<_>>();
            states.sort_unstable();
            states.dedup();
            states.into_boxed_slice()
        };
        Some(OpenGaps { any: true, all: false, first, before: states(&before), after: states(&after) })
    }
}

#[cfg(test)]
mod tests {
    use super::OpenGaps;
    use crate::public_api::{BuildOptions, InternalMaskStrategy};
    use crate::{Grammar, Vocab};

    fn open_gaps(source: &str) -> OpenGaps {
        let vocab = Vocab::new((0..=255u8).map(|byte| (u32::from(byte), vec![byte]))).unwrap();
        let constraint = Grammar::from_glrm(source)
            .unwrap()
            .compile_with_build_options(
                &vocab,
                BuildOptions::default().optimization(InternalMaskStrategy::FAST_COMPILE),
            )
            .unwrap();
        constraint.open_gaps.clone()
    }

    #[test]
    fn only_gaps_that_go_on_differently_matter() {
        for (gap, other, expected) in [
            // Another space only begins another gap.
            (r"[ \n]+", "b", false),
            (r" ", "b", false),
            (r"[ \n]+|#[^\n]*\n", "b", false),
            (r"[ \n]+|\/\*([^*]|\*+[^*\/])*\*+\/", "b", false),
            // But a word may begin with one, and not in a comment.
            (r"[ \n]+", " b", true),
            (r"[ \n]+|#[^\n]*", "b", true),
            (r"([ \n]|#[^\n]*)+", "b", true),
            // A word that can take the whole gap might as well have done so.
            (r" +", " *b", false),
            (r"[ \n]+", "[ \\n]*b", false),
            (r"[ \n]+", " *\\n", false),
            (r"[ \n]+", " *\\n *", false),
            (r"[ \n]+", " *(\\nb?)", true),
            (r"[ \n]+", " ? ?b", true),
            (r"[ \n]+", " *\\nb", true),
        ] {
            let gaps = open_gaps(&format!(
                "start s\nnt s = \"a\" T\nt T = /{other}/\nt GAP = /{gap}/\nignore GAP\n"
            ));
            assert_eq!(gaps.any(), expected, "ignore /{gap}/ beside /{other}/: {gaps:?}");
        }
    }

    /// Only a line comment matters, between the two bytes of its line break: the
    /// line feed alone could end the statement. All else goes the usual way.
    #[test]
    fn in_javascript_only_line_comments_matter() {
        let gaps = open_gaps(include_str!("../programmatic_js/javascript.glrm"));
        assert!(gaps.any() && !gaps.all, "{gaps:?}");
        assert_eq!(gaps.first.iter().collect::<Vec<_>>(), b"/");
        assert_eq!(gaps.after.len(), 1, "{gaps:?}");
    }
}
